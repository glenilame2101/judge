from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import psycopg
import yaml

from .loader import (
    EntityExtractionConfigError,
    EntityExtractionConnectionError,
    load_entity_extraction_config,
)


def load_entity_extraction_pg_chunk_config(
    config_path: str | Path = "er_paths.yaml",
) -> dict[str, dict[str, str]]:
    """Load pg_chunk_sources section from entity_extraction config file.

    Mirrors ``load_pg_chunk_config`` from ``pg_chunk_source`` but reads from
    the entity extraction yaml (which may live under a different config path).
    """
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle) or {}

    section = raw.get("pg_chunk_sources")
    if section is None:
        return {}
    if not isinstance(section, dict) or not section:
        raise EntityExtractionConfigError(
            f"Config {config_path} has a 'pg_chunk_sources' block but it is empty or malformed"
        )

    resolved: dict[str, dict[str, str]] = {}
    for model_name, payload in section.items():
        if not isinstance(payload, dict):
            raise EntityExtractionConfigError(
                f"pg_chunk_sources entry for '{model_name}' must be a mapping of column names"
            )

        table = str(payload.get("table", "polarion_parent")).strip()
        id_column = str(payload.get("id_column", "id")).strip()
        text_column = str(payload.get("text_column", "document")).strip()
        schema_name = str(payload.get("schema", "rag_collectors")).strip()

        resolved[str(model_name)] = {
            "schema": schema_name,
            "table": table,
            "qualified_table": f"{schema_name}.{table}",
            "id_column": id_column,
            "text_column": text_column,
        }

    return resolved


def resolve_entity_extraction_dsn(explicit_dsn: str | None = None) -> str:
    dsn = (explicit_dsn or os.environ.get("PG_DSN", "")).strip()
    if not dsn:
        raise EntityExtractionConnectionError(
            "PG_DSN is not set. Add it to .env or pass dsn=... to EntityExtractionChunkSource()."
        )
    return dsn


class EntityExtractionChunkSource:
    def __init__(
        self,
        dsn: str | None = None,
        *,
        pool_min_size: int = 1,
        pool_max_size: int | None = None,
        connect_timeout: float = 10.0,
    ) -> None:
        self._dsn = resolve_entity_extraction_dsn(dsn)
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
                raise EntityExtractionConnectionError(
                    f"Postgres pool init failed: {error}"
                ) from error
        return self._pool

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool = None

    def __enter__(self) -> "EntityExtractionChunkSource":
        self._get_pool()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def fetch_chunks(
        self,
        cfg: dict[str, Any],
        chunk_ids: list[str],
    ) -> dict[str, str]:
        if not chunk_ids:
            return {}

        schema = cfg.get("schema", "rag_collectors")
        source_table = cfg.get("source_table", "polarion_parent")
        id_column = cfg.get("id_column", "id")
        text_column = cfg.get("text_column", "document")

        unique_ids = list(dict.fromkeys(chunk_ids))
        sql = (
            f"SELECT {id_column}, {text_column} "
            f"FROM {schema}.{source_table} "
            f"WHERE {id_column} = ANY(%s)"
        )
        try:
            with self._get_pool().connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, (unique_ids,))
                    rows = cur.fetchall()
        except psycopg.Error as error:
            raise EntityExtractionConnectionError(
                f"Postgres fetch failed for {schema}.{source_table}: {error}"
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
                    f"[entity_extraction_pg_source] WARNING: chunk_id='{cid}' not found in {schema}.{source_table}",
                    flush=True,
                )
        return results


def attach_entity_extraction_source_text(
    records_by_model: dict[str, dict[str, dict[str, Any]]],
    chunk_ids: list[str],
    config_path: str | Path = "er_paths.yaml",
    *,
    source: EntityExtractionChunkSource | None = None,
) -> dict[str, dict[str, dict[str, Any]]]:
    config = load_entity_extraction_config(config_path)
    if not config:
        return records_by_model

    owns_source = source is None
    if source is None:
        source = EntityExtractionChunkSource()
    try:
        for model_name, model_records in records_by_model.items():
            if model_name not in config:
                continue
            cfg_for_model = config[model_name]
            source_table = cfg_for_model.get("source_table")
            if not source_table:
                continue

            fetched = source.fetch_chunks(cfg_for_model, chunk_ids)
            for chunk_id in chunk_ids:
                if chunk_id not in model_records:
                    continue
                record = model_records[chunk_id]
                if chunk_id in fetched:
                    record["source_text"] = fetched[chunk_id]
                    record["source_origin"] = "postgres"
                    record["source_table"] = f"{cfg_for_model['schema']}.{source_table}"
                else:
                    record["source_origin"] = "missing_in_pg"
                    record["source_text"] = ""
    finally:
        if owns_source:
            source.close()
    return records_by_model
