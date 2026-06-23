from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import psycopg
import yaml


class RagLoaderConfigError(ValueError):
    pass


class RagLoaderConnectionError(RuntimeError):
    pass


def load_rag_config(config_path: str | Path = "rag_paths.yaml") -> dict[str, dict[str, Any]]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle) or {}

    section = raw.get("rag_collections")
    if not isinstance(section, dict) or not section:
        raise RagLoaderConfigError(
            f"Config {config_path} must define a 'rag_collections' mapping of model_label -> table config"
        )

    resolved: dict[str, dict[str, Any]] = {}
    for model_name, cfg in section.items():
        if not isinstance(cfg, dict):
            raise RagLoaderConfigError(
                f"rag_collections entry for '{model_name}' must be a mapping"
            )
        resolved[str(model_name)] = {
            "schema": cfg.get("schema", "rag_collectors"),
            "prefix": cfg["prefix"],
            "extractions_table": cfg.get("extractions_table"),
            "entities_table": cfg.get("entities_table"),
            "relationships_table": cfg.get("relationships_table"),
            "chunk_mapping_table": cfg.get("chunk_mapping_table"),
            "model_name_filter": cfg.get("model_name_filter"),
        }
    return resolved


def _resolve_dsn(explicit_dsn: str | None = None) -> str:
    import os
    dsn = (explicit_dsn or os.environ.get("RAG_PG_DSN", "")).strip()
    if not dsn:
        raise RagLoaderConnectionError(
            "RAG_PG_DSN is not set. Add it to .env or pass dsn=... to load_rag_records()."
        )
    return dsn


def _get_table_names(cfg: dict[str, Any]) -> dict[str, str]:
    prefix = cfg["prefix"]
    return {
        "extractions": cfg.get("extractions_table") or f"{prefix}_extractions",
        "entities": cfg.get("entities_table") or f"{prefix}_entities",
        "relationships": cfg.get("relationships_table") or f"{prefix}_relationships",
        "chunk_mapping": cfg.get("chunk_mapping_table") or f"{prefix}_chunk_mapping",
    }


def load_rag_records(
    model_name: str,
    config_path: str | Path = "rag_paths.yaml",
    *,
    dsn: str | None = None,
) -> dict[str, dict[str, Any]]:
    config = load_rag_config(config_path)
    if model_name not in config:
        raise KeyError(
            f"Model '{model_name}' not found in {config_path}. Available: {sorted(config)}"
        )

    cfg = config[model_name]
    dsn = _resolve_dsn(dsn)
    tables = _get_table_names(cfg)

    records: dict[str, dict[str, Any]] = {}

    try:
        with psycopg.connect(dsn) as conn:
            extractions_table = tables["extractions"]
            schema = cfg["schema"]

            query = f"""
                SELECT remote_chunk_id, extraction_result, model_name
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

            for remote_chunk_id, extraction_result, model_name_actual in rows:
                if extraction_result is None:
                    continue

                try:
                    extraction_data = json.loads(extraction_result)
                except (json.JSONDecodeError, TypeError):
                    continue

                entities = extraction_data.get("entities", [])
                relations = extraction_data.get("relations", [])

                first_pass = _format_extraction_as_text(entities, relations)

                records[str(remote_chunk_id)] = {
                    "chunk_id": str(remote_chunk_id),
                    "first_pass": first_pass,
                    "entities": entities,
                    "relations": relations,
                    "model_name": str(model_name_actual),
                    "source_origin": "postgres",
                    "source_table": f"{schema}.{extractions_table}",
                }

    except psycopg.Error as error:
        raise RagLoaderConnectionError(
            f"Failed to load RAG records for model '{model_name}': {error}"
        ) from error

    return records


def _format_extraction_as_text(
    entities: list[dict[str, Any]],
    relations: list[dict[str, Any]],
) -> str:
    lines: list[str] = []

    for ent in entities:
        ent_name = ent.get("entity_name", ent.get("name", "Unknown"))
        ent_type = ent.get("entity_type", ent.get("type", "Other"))
        ent_desc = ent.get("description", "")
        lines.append(f"ENTITY: {ent_name} | TYPE: {ent_type} | {ent_desc}")

    for rel in relations:
        source = rel.get("source", rel.get("source_name", "Unknown"))
        target = rel.get("target", rel.get("target_name", "Unknown"))
        keywords = rel.get("keywords", rel.get("relation_type", ""))
        desc = rel.get("description", "")
        lines.append(f"RELATION: {source} -> {target} | {keywords} | {desc}")

    lines.append("<|COMPLETE|>")
    return "\n".join(lines)


def intersect_rag_chunks(records_by_model: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    if not records_by_model:
        return []
    sets = [set(records) for records in records_by_model.values()]
    return sorted(set.intersection(*sets))


def list_unique_rag_chunk_counts(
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
