from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import psycopg
import yaml


_PG_KEY_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class PgChunkConfigError(ValueError):
    pass


class PgChunkConnectionError(RuntimeError):
    pass


def _validate_identifier(value: str, *, label: str) -> str:
    candidate = value.strip()
    if not candidate:
        raise PgChunkConfigError(f"{label} must be a non-empty identifier")
    parts = candidate.split(".")
    if len(parts) > 2:
        raise PgChunkConfigError(
            f"{label}='{candidate}' has more than one dot; expected '[schema.]table'"
        )
    for part in parts:
        if not _PG_KEY_PATTERN.match(part):
            raise PgChunkConfigError(
                f"{label}='{candidate}' contains invalid identifier segment '{part}'"
            )
    return candidate


def load_pg_chunk_config(config_path: str | Path = "er_paths.yaml") -> dict[str, dict[str, str]]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle) or {}

    section = raw.get("pg_chunk_sources")
    if section is None:
        return {}
    if not isinstance(section, dict) or not section:
        raise PgChunkConfigError(
            f"Config {config_path} has a 'pg_chunk_sources' block but it is empty or malformed"
        )

    resolved: dict[str, dict[str, str]] = {}
    for model_name, payload in section.items():
        if not isinstance(payload, dict):
            raise PgChunkConfigError(
                f"pg_chunk_sources entry for '{model_name}' must be a mapping of column names"
            )

        table = _validate_identifier(str(payload.get("table", "")), label=f"{model_name}.table")
        id_column = _validate_identifier(
            str(payload.get("id_column", "chunk_id")), label=f"{model_name}.id_column"
        )
        text_column = _validate_identifier(
            str(payload.get("text_column", "")), label=f"{model_name}.text_column"
        )

        if "." in table:
            schema_name, table_name = table.split(".", 1)
        else:
            schema_name = str(payload.get("schema", os.environ.get("PG_SCHEMA_DEFAULT", "public"))).strip()
            table_name = table

        schema_name = _validate_identifier(schema_name, label=f"{model_name}.schema")
        table_name = _validate_identifier(table_name, label=f"{model_name}.table")

        resolved[str(model_name)] = {
            "schema": schema_name,
            "table": table_name,
            "qualified_table": f"{schema_name}.{table_name}",
            "id_column": id_column,
            "text_column": text_column,
        }

    return resolved


def resolve_dsn(explicit_dsn: str | None = None) -> str:
    dsn = (explicit_dsn or os.environ.get("PG_DSN", "")).strip()
    if not dsn:
        raise PgChunkConnectionError(
            "PG_DSN is not set. Add it to .env or pass dsn=... to PgChunkSource()."
        )
    return dsn


class PgChunkSource:
    def __init__(
        self,
        dsn: str | None = None,
        *,
        pool_min_size: int = 1,
        pool_max_size: int | None = None,
        connect_timeout: float = 10.0,
    ) -> None:
        self._dsn = resolve_dsn(dsn)
        size_env = os.environ.get("PG_POOL_MAX_SIZE", "").strip()
        if pool_max_size is None:
            pool_max_size = int(size_env) if size_env.isdigit() else 4
        self._pool_min_size = max(1, pool_min_size)
        self._pool_max_size = max(self._pool_min_size, pool_max_size)
        self._connect_timeout = connect_timeout
        self._pool: psycopg_pool.ConnectionPool | None = None
        self._missing_warned: set[str] = set()

    def _get_pool(self) -> psycopg_pool.ConnectionPool:
        if self._pool is None:
            from psycopg_pool import ConnectionPool

            self._pool = ConnectionPool(
                conninfo=self._dsn,
                min_size=self._pool_min_size,
                max_size=self._pool_max_size,
                timeout=self._connect_timeout,
                open=False,
                kwargs={"autocommit": True},
            )
            try:
                self._pool.open(wait=True, timeout=self._connect_timeout)
            except psycopg.Error as error:
                self._pool = None
                raise PgChunkConnectionError(
                    f"Postgres pool init failed: {error}"
                ) from error
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "PgChunkSource":
        self._get_pool()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def validate_schema(self, cfg: dict[str, str]) -> None:
        sql = (
            "SELECT 1 FROM information_schema.columns "
            "WHERE table_schema = %s AND table_name = %s "
            "AND column_name IN (%s, %s) "
            "GROUP BY 1 HAVING COUNT(DISTINCT column_name) = 2"
        )
        try:
            with self._get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        sql,
                        (cfg["schema"], cfg["table"], cfg["id_column"], cfg["text_column"]),
                    )
                    row = cur.fetchone()
        except PgChunkConnectionError:
            raise
        except psycopg.Error as error:
            raise PgChunkConnectionError(
                f"Postgres schema check failed for {cfg['qualified_table']}: {error}"
            ) from error
        if row is None:
            raise PgChunkConnectionError(
                f"Postgres schema check failed for {cfg['qualified_table']}: "
                f"columns ({cfg['id_column']}, {cfg['text_column']}) not both present"
            )

    def fetch_chunks(
        self,
        cfg: dict[str, str],
        chunk_ids: list[str],
    ) -> dict[str, str]:
        if not chunk_ids:
            return {}

        unique_ids = list(dict.fromkeys(chunk_ids))
        sql = (
            f"SELECT {cfg['id_column']}, {cfg['text_column']} "
            f"FROM {cfg['qualified_table']} "
            f"WHERE {cfg['id_column']} = ANY(%s)"
        )
        try:
            with self._get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (unique_ids,))
                    rows = cur.fetchall()
        except psycopg.Error as error:
            raise PgChunkConnectionError(
                f"Postgres fetch failed for {cfg['qualified_table']}: {error}"
            ) from error

        results: dict[str, str] = {}
        for chunk_id, text in rows:
            if text is None:
                continue
            results[str(chunk_id)] = str(text)

        missing = [cid for cid in unique_ids if cid not in results]
        for cid in missing:
            if cid not in self._missing_warned:
                self._missing_warned.add(cid)
                print(
                    f"[pg_chunk_source] WARNING: chunk_id='{cid}' not found in {cfg['qualified_table']}",
                    flush=True,
                )
        return results

    def fetch_for_models(
        self,
        configs: dict[str, dict[str, str]],
        chunk_ids_by_model: dict[str, list[str]],
    ) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for model_name, cfg in configs.items():
            chunk_ids = chunk_ids_by_model.get(model_name, [])
            self.validate_schema(cfg)
            out[model_name] = self.fetch_chunks(cfg, chunk_ids)
        return out


def attach_pg_chunks(
    records_by_model: dict[str, dict[str, dict[str, Any]]],
    chunk_ids: list[str],
    config_path: str | Path = "er_paths.yaml",
    *,
    source: PgChunkSource | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    cfg = load_pg_chunk_config(config_path)
    if not cfg:
        return records_by_model

    owns_source = source is None
    if source is None:
        source = PgChunkSource()
    try:
        for model_name, model_records in records_by_model.items():
            if model_name not in cfg:
                print(
                    f"[pg_chunk_source] WARNING: no pg_chunk_sources entry for model '{model_name}'; "
                    "leaving source_text at its legacy regex value.",
                    flush=True,
                )
                continue
            cfg_for_model = cfg[model_name]
            source.validate_schema(cfg_for_model)
            fetched = source.fetch_chunks(cfg_for_model, chunk_ids)
            for chunk_id in chunk_ids:
                if chunk_id not in model_records:
                    continue
                record = model_records[chunk_id]
                record["source_text_legacy"] = record.get("source_text", "")
                if chunk_id in fetched:
                    record["source_text"] = fetched[chunk_id]
                    record["source_origin"] = "postgres"
                    record["source_table"] = cfg_for_model["qualified_table"]
                else:
                    record["source_origin"] = "missing_in_pg"
    finally:
        if owns_source:
            source.close()
    return records_by_model
