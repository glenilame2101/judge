from __future__ import annotations

from pathlib import Path
from typing import Any

import psycopg
import yaml


COMPLETION_MARKER = "<|COMPLETE|>"


class EntityExtractionConfigError(ValueError):
    pass


class EntityExtractionConnectionError(RuntimeError):
    pass


def load_entity_extraction_config(
    config_path: str | Path = "er_paths.yaml",
) -> dict[str, dict[str, Any]]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle) or {}

    section = raw.get("entity_extraction_collections")
    if not isinstance(section, dict) or not section:
        raise EntityExtractionConfigError(
            f"Config {config_path} must define a 'entity_extraction_collections' mapping"
        )

    resolved: dict[str, dict[str, Any]] = {}
    for model_name, cfg in section.items():
        if not isinstance(cfg, dict):
            raise EntityExtractionConfigError(
                f"entity_extraction_collections entry for '{model_name}' must be a mapping"
            )
        resolved[str(model_name)] = {
            "schema": cfg.get("schema", "rag_collectors"),
            "extractions_table": cfg["extractions_table"],
            "source_table": cfg.get("source_table", "polarion_parent"),
            "id_column": cfg.get("id_column", "id"),
            "text_column": cfg.get("text_column", "document"),
            "chunk_mapping_table": cfg.get("chunk_mapping_table"),
            "model_name_filter": cfg.get("model_name_filter"),
        }
    return resolved


def _resolve_dsn(explicit_dsn: str | None = None) -> str:
    import os
    dsn = (explicit_dsn or os.environ.get("PG_DSN", "")).strip()
    if not dsn:
        raise EntityExtractionConnectionError(
            "PG_DSN is not set. Add it to .env or pass dsn=... to load_entity_extraction_records()."
        )
    return dsn


def _is_valid_raw_response(raw_response: Any) -> bool:
    """Return True only when a raw_response carries real extraction content.

    Many rows store a raw_response that is empty/NULL or contains nothing but the
    ``<|COMPLETE|>`` completion marker. Those rows are not meaningful to compare,
    so they are skipped at load time.
    """
    if raw_response is None:
        return False
    text = str(raw_response).strip()
    if not text:
        return False
    # Strip the completion marker(s); if nothing substantive remains, it is junk.
    text = text.replace(COMPLETION_MARKER, "").strip()
    return bool(text)


def load_entity_extraction_records(
    model_name: str,
    config_path: str | Path = "er_paths.yaml",
    *,
    dsn: str | None = None,
) -> dict[str, dict[str, Any]]:
    """Load each model's raw entity-extraction responses, keyed by chunk id.

    Reads the ``raw_response`` column (the verbatim model output) — not the
    post-processed ``extraction_result`` — and skips rows whose raw_response is
    empty or only the ``<|COMPLETE|>`` marker (see :func:`_is_valid_raw_response`).
    """
    config = load_entity_extraction_config(config_path)
    if model_name not in config:
        raise KeyError(
            f"Model '{model_name}' not found in {config_path}. Available: {sorted(config)}"
        )

    cfg = config[model_name]
    dsn = _resolve_dsn(dsn)
    schema = cfg["schema"]
    extractions_table = cfg["extractions_table"]

    records: dict[str, dict[str, Any]] = {}
    skipped_invalid = 0

    try:
        with psycopg.connect(dsn) as conn:
            query = f"""
                SELECT remote_chunk_id, raw_response, model_name
                FROM {schema}.{extractions_table}
                WHERE validation_succeeded = TRUE
            """
            params: list[Any] = []
            if cfg.get("model_name_filter"):
                query += " AND model_name = %s"
                params.append(cfg["model_name_filter"])

            with conn.cursor() as cur:
                cur.execute(query, params)
                rows = cur.fetchall()

            for remote_chunk_id, raw_response, model_name_actual in rows:
                if not _is_valid_raw_response(raw_response):
                    skipped_invalid += 1
                    continue

                records[str(remote_chunk_id)] = {
                    "chunk_id": str(remote_chunk_id),
                    "raw_response": str(raw_response).strip(),
                    "model_name": str(model_name_actual),
                    "source_origin": "postgres",
                    "source_table": f"{schema}.{extractions_table}",
                }

    except psycopg.Error as error:
        raise EntityExtractionConnectionError(
            f"Failed to load entity extraction records for model '{model_name}': {error}"
        ) from error

    if skipped_invalid:
        print(
            f"[entity_extraction_loader] {model_name}: loaded {len(records)} valid "
            f"raw_response rows, skipped {skipped_invalid} empty/<|COMPLETE|>-only rows.",
            flush=True,
        )

    return records


def intersect_entity_extraction_chunks(
    records_by_model: dict[str, dict[str, dict[str, Any]]],
) -> list[str]:
    if not records_by_model:
        return []
    sets = [set(records) for records in records_by_model.values()]
    return sorted(set.intersection(*sets))


def list_unique_entity_extraction_chunk_counts(
    records_by_model: dict[str, dict[str, dict[str, Any]]],
) -> dict[str, int]:
    if not records_by_model:
        return {}
    all_ids: set[str] = set()
    per_model: dict[str, set[str]] = {}
    for model_name, records in records_by_model.items():
        ids = set(records)
        per_model[model_name] = ids
        all_ids |= ids

    union = all_ids
    intersection = set.intersection(*per_model.values()) if per_model else set()

    return {
        "union": len(union),
        "intersection": len(intersection),
        "unique_to_one_model": len(union) - len(intersection),
    }
