from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

from judge_common import extract_structured

from .loader import (
    EntityExtractionConfigError,
    EntityExtractionConnectionError,
    intersect_entity_extraction_chunks,
    list_unique_entity_extraction_chunk_counts,
    load_entity_extraction_config,
    load_entity_extraction_records,
)
from .pg_source import (
    EntityExtractionChunkSource,
    attach_entity_extraction_source_text,
    load_entity_extraction_pg_chunk_config,
)
from .prompts import BASE_SYSTEM_PROMPT_ENTITY_EXTRACTION, build_entity_extraction_user_prompt
from .schemas import EntityExtractionJudgeState, EntityExtractionJudgmentResult, EntityExtractionMatchedItem


EE_SCHEMA_VERSION = 2

CHUNK_SOFT_WARN_CHARS = 12_000


def _match_model(label: Any, models: list[str]) -> str | None:
    """Resolve an LLM-declared label to a known model name, "tie", or None."""
    text = str(label or "").strip()
    if not text:
        return None
    if text in models:
        return text
    lowered = text.lower()
    if lowered == "tie":
        return "tie"
    for model_name in models:
        if model_name.lower() == lowered:
            return model_name
    return None


def _resolve_outcome(
    *,
    declared_winner: Any,
    declared_loser: Any,
    models: list[str],
) -> tuple[str, str]:
    """Normalize the LLM's (winner, loser) into known labels.

    Returns ``("tie", "tie")`` when the verdict is a tie or cannot be resolved
    to two distinct models. When a winner is clear but the loser is missing and
    exactly two models are compared, the loser is inferred as the other model.
    """
    winner = _match_model(declared_winner, models)
    loser = _match_model(declared_loser, models)

    if winner is None or winner == "tie":
        return "tie", "tie"

    others = [m for m in models if m != winner]
    if loser is None or loser == "tie" or loser == winner:
        loser = others[0] if len(others) == 1 else "tie"

    return winner, loser


def _utcnow_iso() -> str:
    return f"{datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')}"


def _build_judge_model() -> ChatOpenAI:
    base_url = os.environ.get("JUDGE_BASE_URL")
    api_key = os.environ.get("JUDGE_API_KEY")
    model = os.environ.get("JUDGE_MODEL")
    verify_ssl = os.environ.get("JUDGE_VERIFY_SSL")
    ca_bundle = os.environ.get("JUDGE_CA_BUNDLE", "").strip()
    verify_config: bool | str = ca_bundle if verify_ssl and ca_bundle else verify_ssl

    request_timeout = float(os.environ.get("JUDGE_REQUEST_TIMEOUT", "300"))
    http_client = httpx.Client(verify=verify_config, timeout=httpx.Timeout(request_timeout))
    return ChatOpenAI(
        model=model,
        base_url=base_url,
        api_key=api_key,
        temperature=0,
        http_client=http_client,
    )


def _normalize_models(raw_models: list[str] | None) -> list[str]:
    if not raw_models:
        return []
    return list(dict.fromkeys(m for m in raw_models if m and m.strip()))


def _truncate(text: str, max_chars: int) -> str:
    if not text:
        return ""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


def _item_key(item: EntityExtractionMatchedItem) -> str:
    return str(item["chunk_id"])


def _judgment_key(judgment: dict[str, Any]) -> str:
    return str(judgment.get("chunk_id", ""))


def _build_run_descriptor(
    *,
    models: list[str],
    config_path: str,
    limit: int | None,
    matched_items: list[EntityExtractionMatchedItem],
    include_source_text: bool,
    source_excerpt_chars: int,
    include_prompts: bool,
    use_pg_chunks: bool,
) -> dict[str, Any]:
    return {
        "judge_schema_version": EE_SCHEMA_VERSION,
        "benchmark_kind": "entity_extraction",
        "models": models,
        "config_path": config_path,
        "limit": limit,
        "include_source_text": include_source_text,
        "source_excerpt_chars": source_excerpt_chars,
        "include_prompts": include_prompts,
        "use_pg_chunks": use_pg_chunks,
        "matched_chunk_ids": [_item_key(item) for item in matched_items],
    }


def _load_checkpoint(
    *,
    checkpoint_path: Path,
    expected_run: dict[str, Any],
) -> list[dict[str, Any]]:
    if not checkpoint_path.exists():
        return []

    try:
        data = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return []

    checkpoint_run = data.get("run")
    if not isinstance(checkpoint_run, dict) or checkpoint_run != expected_run:
        return []

    judgments = data.get("judgments")
    if not isinstance(judgments, list):
        return []

    return [entry for entry in judgments if isinstance(entry, dict)]


def _write_checkpoint(
    *,
    checkpoint_path: Path,
    run_descriptor: dict[str, Any],
    judgments: list[dict[str, Any]],
) -> None:
    payload = {
        "updated": _utcnow_iso(),
        "run": run_descriptor,
        "judgments": judgments,
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _render_report(
    *,
    models: list[str],
    selected_candidates: int,
    skipped_unique_to_one_model: int,
    union_chunks: int,
    judgments: list[dict[str, Any]],
    include_source_text: bool,
    source_excerpt_chars: int,
    use_pg_chunks: bool,
    pg_source_summary: dict[str, str],
    in_progress: bool,
    progress_label: str | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# Entity Extraction Judge Report")
    lines.append("")
    lines.append(f"Generated: {_utcnow_iso()}")
    lines.append(f"Status: {'in-progress' if in_progress else 'completed'}")
    if progress_label:
        lines.append(f"Progress: {progress_label}")
    lines.append(f"Models: {', '.join(models)}")
    lines.append(f"Include source text: {include_source_text} (max {source_excerpt_chars} chars)")
    lines.append(f"Postgres-grounded source: {'on' if use_pg_chunks else 'off'}")
    if pg_source_summary:
        for model_name, origin_summary in sorted(pg_source_summary.items()):
            lines.append(f"  - {model_name}: {origin_summary}")
    lines.append(f"Union chunks: {union_chunks}")
    lines.append(f"Candidate chunks (intersection): {selected_candidates}")
    lines.append(f"Unique to one model: {skipped_unique_to_one_model}")
    lines.append(f"Compared chunks: {len(judgments)}")
    lines.append("")
    lines.append("## Per-Chunk Results")
    lines.append("")

    for result in judgments:
        chunk_id = result.get("chunk_id", "unknown")
        lines.append(f"### {chunk_id}")
        lines.append("")
        lines.append(f"- Winner: {result.get('winner', 'tie')}")
        lines.append(f"- Loser: {result.get('loser', 'tie')}")
        lines.append(f"- Reasoning: {result.get('reasoning', '')}")
        lines.append("")

    return "\n".join(lines)


def _build_winner_payload(
    *,
    models: list[str],
    selected_candidates: int,
    skipped_unique_to_one_model: int,
    union_chunks: int,
    judgments: list[dict[str, Any]],
    include_source_text: bool,
    source_excerpt_chars: int,
    use_pg_chunks: bool,
    pg_source_summary: dict[str, str],
    in_progress: bool,
    progress_label: str | None = None,
) -> dict[str, Any]:
    winner_counts = {m: 0 for m in models}
    winner_counts["tie"] = 0

    per_chunk: list[dict[str, Any]] = []
    for result in judgments:
        winner, loser = _resolve_outcome(
            declared_winner=result.get("winner"),
            declared_loser=result.get("loser"),
            models=models,
        )
        if winner not in winner_counts:
            winner_counts[winner] = 0
        winner_counts[winner] += 1

        entry: dict[str, Any] = {
            "chunk_id": str(result.get("chunk_id", "unknown")),
            "winner": winner,
            "loser": loser,
            "reasoning": str(result.get("reasoning", "")),
            "source_origin": str(result.get("source_origin", "unknown")),
        }
        if include_source_text:
            entry["source_excerpt"] = str(result.get("source_excerpt", ""))
        per_chunk.append(entry)

    payload: dict[str, Any] = {
        "benchmark_kind": "entity_extraction",
        "generated": _utcnow_iso(),
        "status": "in-progress" if in_progress else "completed",
        "progress": progress_label,
        "models": models,
        "union_chunks": union_chunks,
        "selected_candidates": selected_candidates,
        "skipped_unique_to_one_model": skipped_unique_to_one_model,
        "compared_chunks": len(judgments),
        "include_source_text": include_source_text,
        "source_excerpt_chars": source_excerpt_chars,
        "use_pg_chunks": use_pg_chunks,
        "pg_source_summary": pg_source_summary,
        "winner_summary": winner_counts,
        "per_chunk": per_chunk,
    }
    return payload


def collect_entity_extraction_chunks(state: EntityExtractionJudgeState) -> EntityExtractionJudgeState:
    print("[ee_judge] Collecting matched chunks from PostgreSQL...", flush=True)
    config_path = state.get("config_path", "er_paths.yaml")
    raw_models = _normalize_models(state.get("models"))
    if len(raw_models) < 2:
        raise ValueError("At least 2 models are required for entity extraction comparison")

    available = load_entity_extraction_config(config_path)
    missing = [m for m in raw_models if m not in available]
    if missing:
        raise KeyError(
            f"Models not declared in {config_path}: {missing}. Available: {sorted(available)}"
        )

    records_by_model: dict[str, dict[str, dict[str, Any]]] = {
        m: load_entity_extraction_records(m, config_path) for m in raw_models
    }
    matched_ids = intersect_entity_extraction_chunks(records_by_model)
    counts = list_unique_entity_extraction_chunk_counts(records_by_model)

    raw_limit = state.get("limit")
    limit = raw_limit if isinstance(raw_limit, int) and raw_limit > 0 else None
    raw_offset = state.get("offset")
    offset = raw_offset if isinstance(raw_offset, int) and raw_offset > 0 else 0

    sliced = matched_ids[offset:]
    if limit is not None:
        sliced = sliced[:limit]

    matched_items: list[EntityExtractionMatchedItem] = [
        {
            "chunk_id": cid,
            "records": {m: records_by_model[m][cid] for m in raw_models},
        }
        for cid in sliced
    ]

    use_pg_chunks = bool(state.get("use_pg_chunks", True))
    pg_source_summary = _attach_pg_chunks_for_chunks(
        records_by_model=records_by_model,
        chunk_ids=sliced,
        config_path=config_path,
        use_pg_chunks=use_pg_chunks,
    )

    print(
        f"[ee_judge] Models: {', '.join(raw_models)} | Union: {counts['union']} | Intersection: {counts['intersection']} | Unique-to-one: {counts['unique_to_one_model']} | To compare: {len(matched_items)}",
        flush=True,
    )

    return {
        "models": raw_models,
        "union_chunks": counts["union"],
        "selected_candidates": counts["intersection"],
        "skipped_unique_to_one_model": counts["unique_to_one_model"],
        "use_pg_chunks": use_pg_chunks,
        "pg_source_summary": pg_source_summary,
        "matched_items": matched_items,
    }


def _attach_pg_chunks_for_chunks(
    *,
    records_by_model: dict[str, dict[str, dict[str, Any]]],
    chunk_ids: list[str],
    config_path: str,
    use_pg_chunks: bool,
) -> dict[str, str]:
    if not use_pg_chunks or not chunk_ids:
        return {}

    try:
        pg_cfg = load_entity_extraction_pg_chunk_config(config_path)
    except EntityExtractionConfigError as error:
        print(f"[ee_judge] pg_chunk_sources config error: {error}", flush=True)
        return {}

    if not pg_cfg:
        print(
            "[ee_judge] pg_chunk_sources not configured; falling back to embedded source text.",
            flush=True,
        )
        return {}

    try:
        pg_source = EntityExtractionChunkSource()
    except EntityExtractionConnectionError as error:
        print(
            f"[ee_judge] Postgres DSN unavailable ({error}); falling back to embedded source text.",
            flush=True,
        )
        return {}

    summary: dict[str, str] = {}

    try:
        try:
            attach_entity_extraction_source_text(
                records_by_model, chunk_ids, config_path=config_path, source=pg_source
            )
        except EntityExtractionConnectionError as error:
            print(
                f"[ee_judge] Postgres connection failed ({error}); "
                "falling back to embedded source text.",
                flush=True,
            )
            return {}

        for model_name, model_records in records_by_model.items():
            if model_name not in pg_cfg:
                continue
            origins = {rec.get("source_origin", "embedded") for rec in model_records.values()}
            if not origins:
                continue
            summary[model_name] = ",".join(sorted(origins))
            if "missing_in_pg" in origins:
                print(
                    f"[ee_judge] WARNING: model '{model_name}' has chunks missing in Postgres; "
                    "those judgments are graded against the embedded source text.",
                    flush=True,
                )
    finally:
        pg_source.close()

    return summary


def judge_entity_extraction_chunks(state: EntityExtractionJudgeState) -> EntityExtractionJudgeState:
    print("[ee_judge] Starting LLM evaluation...", flush=True)
    config_path = state.get("config_path", "er_paths.yaml")
    models = _normalize_models(state.get("models"))
    matched_items = state.get("matched_items", [])
    judge_model = _build_judge_model()
    judgments: list[dict[str, Any]] = []

    report_path = Path(state.get("report_path", "ee_output/ee_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "ee_output/ee_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "ee_output/ee_checkpoint.json"))

    include_source_text = bool(state.get("include_source_text", True))
    source_excerpt_chars = int(state.get("source_excerpt_chars", 0))
    include_prompts = bool(state.get("include_prompts", False))
    use_pg_chunks = bool(state.get("use_pg_chunks", True))
    pg_source_summary = dict(state.get("pg_source_summary", {}))

    selected_candidates = state.get("selected_candidates", 0)
    skipped_unique_to_one_model = state.get("skipped_unique_to_one_model", 0)
    union_chunks = state.get("union_chunks", 0)

    run_descriptor = _build_run_descriptor(
        models=models,
        config_path=config_path,
        limit=state.get("limit") if isinstance(state.get("limit"), int) and state.get("limit") > 0 else None,
        matched_items=matched_items,
        include_source_text=include_source_text,
        source_excerpt_chars=source_excerpt_chars,
        include_prompts=include_prompts,
        use_pg_chunks=use_pg_chunks,
    )

    resumed = _load_checkpoint(checkpoint_path=checkpoint_path, expected_run=run_descriptor)
    if resumed:
        judgments = resumed
        print(f"[ee_judge] Resuming from checkpoint: {len(judgments)} completed chunk(s).", flush=True)

    completed_keys = {_judgment_key(j) for j in judgments}
    pending = [item for item in matched_items if _item_key(item) not in completed_keys]

    total = len(matched_items)
    for item in pending:
        current_index = len(judgments) + 1
        chunk_id = item["chunk_id"]
        print(f"[ee_judge] Processing {current_index}/{total}: {chunk_id}", flush=True)

        records = item["records"]
        first_record = records[models[0]]
        source_text = first_record.get("source_text", "") if include_source_text else ""
        source_origin = first_record.get("source_origin", "embedded")
        source_table = first_record.get("source_table")

        model_extractions = {m: records[m]["raw_response"] for m in models}
        model_prompts: dict[str, dict[str, str]] | None = None
        if include_prompts:
            model_prompts = {
                m: {
                    "system_prompt": records[m].get("system_prompt", ""),
                    "user_prompt": records[m].get("user_prompt", ""),
                }
                for m in models
            }

        effective_chars = source_excerpt_chars
        if source_origin == "postgres" and source_excerpt_chars > CHUNK_SOFT_WARN_CHARS:
            print(
                f"[ee_judge] WARNING: chunk {chunk_id} is {len(source_text)} chars "
                f"(>{CHUNK_SOFT_WARN_CHARS}); this is large but allowed.",
                flush=True,
            )

        user_prompt = build_entity_extraction_user_prompt(
            chunk_id=chunk_id,
            source_text=_truncate(source_text, effective_chars),
            model_extractions=model_extractions,
            include_source_text=include_source_text,
            include_prompts=include_prompts,
            model_prompts=model_prompts,
            source_origin=source_origin if use_pg_chunks else None,
            source_table=source_table if use_pg_chunks else None,
        )

        parsed = extract_structured(
            llm=judge_model,
            schema=EntityExtractionJudgmentResult,
            messages=[
                SystemMessage(content=BASE_SYSTEM_PROMPT_ENTITY_EXTRACTION),
                HumanMessage(content=user_prompt),
            ],
        )
        judgment = parsed.model_dump()
        judgment["chunk_id"] = chunk_id
        judgment["source_origin"] = source_origin
        judgment["source_excerpt"] = _truncate(source_text, effective_chars) if include_source_text else ""
        winner, loser = _resolve_outcome(
            declared_winner=judgment.get("winner"),
            declared_loser=judgment.get("loser"),
            models=models,
        )
        judgment["winner"] = winner
        judgment["loser"] = loser
        judgments.append(judgment)

        _write_checkpoint(
            checkpoint_path=checkpoint_path,
            run_descriptor=run_descriptor,
            judgments=judgments,
        )

        partial_report = _render_report(
            models=models,
            selected_candidates=selected_candidates,
            skipped_unique_to_one_model=skipped_unique_to_one_model,
            union_chunks=union_chunks,
            judgments=judgments,
            include_source_text=include_source_text,
            source_excerpt_chars=source_excerpt_chars,
            use_pg_chunks=use_pg_chunks,
            pg_source_summary=pg_source_summary,
            in_progress=(len(judgments) < total),
            progress_label=f"{len(judgments)}/{total}",
        )
        report_path.write_text(partial_report, encoding="utf-8")

        partial_payload = _build_winner_payload(
            models=models,
            selected_candidates=selected_candidates,
            skipped_unique_to_one_model=skipped_unique_to_one_model,
            union_chunks=union_chunks,
            judgments=judgments,
            include_source_text=include_source_text,
            source_excerpt_chars=source_excerpt_chars,
            use_pg_chunks=use_pg_chunks,
            pg_source_summary=pg_source_summary,
            in_progress=(len(judgments) < total),
            progress_label=f"{len(judgments)}/{total}",
        )
        winner_json_path.write_text(
            json.dumps(partial_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[ee_judge] Partial report updated ({len(judgments)}/{total}).", flush=True)

    print(f"[ee_judge] Completed evaluation for {len(judgments)} chunks.", flush=True)
    return {"judgments": judgments}


def build_entity_extraction_report(state: EntityExtractionJudgeState) -> EntityExtractionJudgeState:
    print("[ee_judge] Building markdown report...", flush=True)
    models = _normalize_models(state.get("models"))
    judgments = state.get("judgments", [])
    selected_candidates = state.get("selected_candidates", 0)
    skipped_unique_to_one_model = state.get("skipped_unique_to_one_model", 0)
    union_chunks = state.get("union_chunks", 0)
    include_source_text = bool(state.get("include_source_text", True))
    source_excerpt_chars = int(state.get("source_excerpt_chars", 0))
    use_pg_chunks = bool(state.get("use_pg_chunks", True))
    pg_source_summary = dict(state.get("pg_source_summary", {}))

    report_markdown = _render_report(
        models=models,
        selected_candidates=selected_candidates,
        skipped_unique_to_one_model=skipped_unique_to_one_model,
        union_chunks=union_chunks,
        judgments=judgments,
        include_source_text=include_source_text,
        source_excerpt_chars=source_excerpt_chars,
        use_pg_chunks=use_pg_chunks,
        pg_source_summary=pg_source_summary,
        in_progress=False,
    )

    winner_payload = _build_winner_payload(
        models=models,
        selected_candidates=selected_candidates,
        skipped_unique_to_one_model=skipped_unique_to_one_model,
        union_chunks=union_chunks,
        judgments=judgments,
        include_source_text=include_source_text,
        source_excerpt_chars=source_excerpt_chars,
        use_pg_chunks=use_pg_chunks,
        pg_source_summary=pg_source_summary,
        in_progress=False,
        progress_label=None,
    )
    print("[ee_judge] Report content ready.", flush=True)
    return {"report_markdown": report_markdown, "winner_payload": winner_payload}


def write_entity_extraction_report(state: EntityExtractionJudgeState) -> EntityExtractionJudgeState:
    report_path = Path(state.get("report_path", "ee_output/ee_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "ee_output/ee_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "ee_output/ee_checkpoint.json"))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    winner_json_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(state.get("report_markdown", ""), encoding="utf-8")
    winner_json_path.write_text(
        json.dumps(state.get("winner_payload", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[ee_judge] Report written: {report_path}", flush=True)
    print(f"[ee_judge] Winner JSON written: {winner_json_path}", flush=True)
    print(f"[ee_judge] Checkpoint kept: {checkpoint_path}", flush=True)
    return {}
