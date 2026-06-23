from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml


_SOURCE_TEXT_PATTERN = re.compile(r"Text:\s*```\s*\n(.*?)\n```", re.DOTALL)

_source_text_warning_emitted: bool = False


def load_er_config(config_path: str | Path = "er_paths.yaml") -> dict[str, Path]:
    config_path = Path(config_path)
    with config_path.open("r", encoding="utf-8") as file_handle:
        raw = yaml.safe_load(file_handle) or {}

    section = raw.get("er_models")
    if not isinstance(section, dict) or not section:
        raise ValueError(
            f"Config {config_path} must define an 'er_models' mapping of model_label -> directory"
        )

    resolved: dict[str, Path] = {}
    for model_name, directory in section.items():
        resolved[str(model_name)] = Path(directory)
    return resolved


def resolve_er_dir(model_name: str, config_path: str | Path = "er_paths.yaml") -> Path:
    config = load_er_config(config_path)
    if model_name not in config:
        raise KeyError(
            f"Model '{model_name}' not found in {config_path}. Available: {sorted(config)}"
        )
    directory = config[model_name]
    if not directory.exists() or not directory.is_dir():
        raise FileNotFoundError(f"Configured ER directory not found: {directory}")
    return directory


def _extract_source_text(system_prompt: str) -> str:
    global _source_text_warning_emitted
    if not system_prompt:
        return ""
    match = _SOURCE_TEXT_PATTERN.search(system_prompt)
    if match is None:
        if not _source_text_warning_emitted:
            print(
                "[er_loader] Source-text fence not found in system_prompt; falling back to empty.",
                flush=True,
            )
            _source_text_warning_emitted = True
        return ""
    return match.group(1).strip()


def parse_er_record(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object, got {type(data).__name__}")

    chunk_id = data.get("chunk_id")
    first_pass = data.get("first_pass")
    system_prompt = data.get("system_prompt", "")
    user_prompt = data.get("user_prompt", "")

    if not isinstance(chunk_id, str) or not chunk_id:
        raise ValueError(f"{path}: missing or invalid 'chunk_id'")
    if not isinstance(first_pass, str):
        raise ValueError(f"{path}: missing or invalid 'first_pass'")
    if not isinstance(system_prompt, str):
        raise ValueError(f"{path}: 'system_prompt' must be a string")
    if not isinstance(user_prompt, str):
        raise ValueError(f"{path}: 'user_prompt' must be a string")

    source_text = _extract_source_text(system_prompt)

    return {
        "chunk_id": chunk_id,
        "first_pass": first_pass,
        "source_text": source_text,
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "source_file": path.name,
    }


def load_er_records(
    model_name: str,
    config_path: str | Path = "er_paths.yaml",
) -> dict[str, dict[str, Any]]:
    directory = resolve_er_dir(model_name, config_path)
    records: dict[str, dict[str, Any]] = {}

    for path in sorted(directory.glob("*.json")):
        record = parse_er_record(path)
        chunk_id = record["chunk_id"]
        if chunk_id in records:
            raise ValueError(
                f"Duplicate chunk_id '{chunk_id}' in {directory} "
                f"({records[chunk_id]['source_file']} and {record['source_file']})"
            )
        records[chunk_id] = record

    return records


def intersect_er_chunks(records_by_model: dict[str, dict[str, dict[str, Any]]]) -> list[str]:
    if not records_by_model:
        return []
    sets = [set(records) for records in records_by_model.values()]
    return sorted(set.intersection(*sets))


def list_unique_chunk_counts(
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
