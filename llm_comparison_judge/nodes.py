from __future__ import annotations

import hashlib
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from judge_common import extract_structured

from .loader import (
    intersect_er_chunks,
    list_unique_chunk_counts,
    load_er_config,
    load_er_records,
)
from .pg_chunk_source import (
    PgChunkConfigError,
    PgChunkConnectionError,
    PgChunkSource,
    attach_pg_chunks,
    load_pg_chunk_config,
)
from .prompts import BASE_SYSTEM_PROMPT_ER, build_er_user_prompt
from .schemas import ERJudgeState, ERJudgmentResult, ERMatchedItem


ER_SCHEMA_VERSION = 2

CHUNK_SOFT_WARN_CHARS = 12_000


_GRADE_ORDER = {
    "1. Excellent": 1,
    "2. Very Good": 2,
    "3. Good": 3,
    "4. Bad": 4,
    "5. Very Bad": 5,
    "Excellent": 1,
    "Very Good": 2,
    "Good": 3,
    "Bad": 4,
    "Very Bad": 5,
    "1": 1,
    "2": 2,
    "3": 3,
    "4": 4,
    "5": 5,
}


def _grade_rank(grade: Any) -> int | None:
    """Map a Q4 grade (str or ResultGrader) to its numeric rank (lower = better)."""
    if grade is None:
        return None
    value = getattr(grade, "value", grade)
    text = str(value).strip()
    if text in _GRADE_ORDER:
        return _GRADE_ORDER[text]
    match = re.match(r"^\s*([1-5])", text)
    if match:
        return int(match.group(1))
    return None


def _resolve_winner(
    *,
    declared_winner: Any,
    question_4: Any,
    models: list[str],
) -> str:
    """Compute the winner deterministically from Q4 grades.

    Lower grade number wins. When Q4 grades are unavailable, the LLM-declared
    ``winner`` is honored. The declared winner is otherwise ignored so that the
    winner field never contradicts the grades.
    """
    grades: dict[str, int] = {}
    if isinstance(question_4, dict):
        for model_name, grade in question_4.items():
            rank = _grade_rank(grade)
            if rank is not None:
                grades[str(model_name)] = rank

    if not grades:
        declared = str(declared_winner).strip() if declared_winner else ""
        if declared in models or declared == "tie":
            return declared
        declared_lower = declared.lower()
        for m in models:
            if m.lower() == declared_lower:
                return m
        return "tie"

    best_rank = min(grades.values())
    winners = [m for m, r in grades.items() if r == best_rank]
    known = {m for m in models}
    winners = [m for m in winners if m in known]

    if not winners:
        return "tie"
    if len(winners) == 1:
        return winners[0]
    return "tie"


def _utcnow_iso() -> str:
    return f"{datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')}"


def _build_judge_model() -> ChatOpenAI:
    base_url = os.environ.get("JUDGE_BASE_URL")
    api_key = os.environ.get("JUDGE_API_KEY")
    model = os.environ.get("JUDGE_MODEL")
    verify_ssl = os.environ.get("JUDGE_VERIFY_SSL")
    ca_bundle = os.environ.get("JUDGE_CA_BUNDLE", "").strip()
    verify_config: bool | str = ca_bundle if verify_ssl and ca_bundle else verify_ssl

    http_client = httpx.Client(verify=verify_config)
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


def _item_key(item: ERMatchedItem) -> str:
    return str(item["chunk_id"])


def _judgment_key(judgment: dict[str, Any]) -> str:
    return str(judgment.get("chunk_id", ""))


def _file_signature(directory: Path) -> str:
    hasher = hashlib.sha256()
    for path in sorted(directory.glob("*.json")):
        stat = path.stat()
        hasher.update(path.name.encode("utf-8"))
        hasher.update(str(stat.st_mtime_ns).encode("utf-8"))
        hasher.update(str(stat.st_size).encode("utf-8"))
    return hasher.hexdigest()


def _build_run_descriptor(
    *,
    models: list[str],
    config_path: str,
    limit: int | None,
    matched_items: list[ERMatchedItem],
    include_source_text: bool,
    source_excerpt_chars: int,
    include_prompts: bool,
    use_pg_chunks: bool,
) -> dict[str, Any]:
    config = load_er_config(config_path)
    source_dirs = {m: str(config[m]) for m in models if m in config}
    source_sigs = {
        m: _file_signature(config[m]) for m in models if m in config
    }
    hasher = hashlib.sha256()
    for m in models:
        hasher.update(m.encode("utf-8"))
        hasher.update(b"|")
        hasher.update(source_sigs.get(m, "").encode("utf-8"))
        hasher.update(b";")

    descriptor: dict[str, Any] = {
        "judge_schema_version": ER_SCHEMA_VERSION,
        "benchmark_kind": "er_extraction",
        "models": models,
        "config_path": config_path,
        "limit": limit,
        "include_source_text": include_source_text,
        "source_excerpt_chars": source_excerpt_chars,
        "include_prompts": include_prompts,
        "use_pg_chunks": use_pg_chunks,
        "source_dirs": source_dirs,
        "source_mtime_sha256": hasher.hexdigest(),
        "matched_chunk_ids": [_item_key(item) for item in matched_items],
    }
    return descriptor


def _attach_pg_chunks_for_items(
    *,
    records_by_model: dict[str, dict[str, dict[str, Any]]],
    matched_items: list[ERMatchedItem],
    config_path: str,
    use_pg_chunks: bool,
) -> dict[str, str]:
    if not use_pg_chunks:
        return {}

    try:
        pg_cfg = load_pg_chunk_config(config_path)
    except PgChunkConfigError as error:
        print(f"[er_judge] pg_chunk_sources config error: {error}", flush=True)
        return {}

    if not pg_cfg:
        print(
            "[er_judge] pg_chunk_sources not configured; falling back to regex source text.",
            flush=True,
        )
        return {}

    try:
        pg_source = PgChunkSource()
    except PgChunkConnectionError as error:
        print(
            f"[er_judge] Postgres DSN unavailable ({error}); falling back to regex source text.",
            flush=True,
        )
        return {}

    chunk_ids = [_item_key(item) for item in matched_items]
    summary: dict[str, str] = {}

    try:
        try:
            attach_pg_chunks(
                records_by_model, chunk_ids, config_path=config_path, source=pg_source
            )
        except PgChunkConnectionError as error:
            print(
                f"[er_judge] Postgres connection failed ({error}); "
                "falling back to regex source text.",
                flush=True,
            )
            return {}

        for model_name, model_records in records_by_model.items():
            if model_name not in pg_cfg:
                continue
            origins = {rec.get("source_origin", "regex") for rec in model_records.values()}
            if not origins:
                continue
            summary[model_name] = ",".join(sorted(origins))
            if "missing_in_pg" in origins:
                print(
                    f"[er_judge] WARNING: model '{model_name}' has chunks missing in Postgres; "
                    "those judgments are graded against the legacy regex source text.",
                    flush=True,
                )
    finally:
        pg_source.close()

    return summary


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
    lines.append("# ER Extraction Judge Report")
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

        q1 = result.get("question_1", {})
        q2 = result.get("question_2", {})
        q3 = result.get("question_3", {})
        q4 = result.get("question_4", {})

        lines.append(f"- Q1: {q1.get('answer', '')}")
        lines.append(f"  - Evidence: {q1.get('evidence', '')}")

        lines.append(f"- Q2: {q2.get('answer', '')}")
        lines.append(f"  - Evidence: {q2.get('evidence', '')}")

        lines.append(f"- Q3: {q3.get('answer', '')}")
        lines.append(f"  - Evidence: {q3.get('evidence', '')}")

        if isinstance(q4, dict):
            lines.append("- Q4:")
            seen: set[str] = set()
            for model_name in models:
                if model_name in q4:
                    lines.append(f"  - {model_name}: {q4.get(model_name, '')}")
                    seen.add(model_name)
            for model_name, grade in sorted(q4.items()):
                if model_name in seen:
                    continue
                lines.append(f"  - {model_name}: {grade}")
        else:
            lines.append(f"- Q4: {q4}")

        lines.append(f"- Winner: {result.get('winner', 'tie')}")
        lines.append(f"  - Reason: {result.get('winner_reason', '')}")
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
        winner = _resolve_winner(
            declared_winner=result.get("winner"),
            question_4=result.get("question_4"),
            models=models,
        )
        if winner not in winner_counts:
            winner_counts[winner] = 0
        winner_counts[winner] += 1

        q4 = result.get("question_4", {})
        if isinstance(q4, dict):
            q4_grades = {str(k): str(v) for k, v in q4.items()}
        else:
            q4_grades = {"overall": str(q4)}

        entry: dict[str, Any] = {
            "chunk_id": str(result.get("chunk_id", "unknown")),
            "question_4_grades": q4_grades,
            "winner": winner,
            "winner_reason": str(result.get("winner_reason", "")),
            "source_origin": str(result.get("source_origin", "unknown")),
        }
        if include_source_text:
            entry["source_excerpt"] = str(result.get("source_excerpt", ""))
        per_chunk.append(entry)

    payload: dict[str, Any] = {
        "benchmark_kind": "er_extraction",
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


def collect_er_chunks(state: ERJudgeState) -> ERJudgeState:
    print("[er_judge] Collecting matched chunks...", flush=True)
    config_path = state.get("config_path", "er_paths.yaml")
    raw_models = _normalize_models(state.get("models"))
    if len(raw_models) < 2:
        raise ValueError("At least 2 models are required for ER comparison")

    available = load_er_config(config_path)
    missing = [m for m in raw_models if m not in available]
    if missing:
        raise KeyError(
            f"Models not declared in {config_path}: {missing}. Available: {sorted(available)}"
        )

    records_by_model: dict[str, dict[str, dict[str, Any]]] = {
        m: load_er_records(m, config_path) for m in raw_models
    }
    matched_ids = intersect_er_chunks(records_by_model)
    counts = list_unique_chunk_counts(records_by_model)

    raw_limit = state.get("limit")
    limit = raw_limit if isinstance(raw_limit, int) and raw_limit > 0 else None
    raw_offset = state.get("offset")
    offset = raw_offset if isinstance(raw_offset, int) and raw_offset > 0 else 0

    sliced = matched_ids[offset:]
    if limit is not None:
        sliced = sliced[:limit]

    matched_items: list[ERMatchedItem] = [
        {
            "chunk_id": cid,
            "records": {m: records_by_model[m][cid] for m in raw_models},
        }
        for cid in sliced
    ]

    use_pg_chunks = bool(state.get("use_pg_chunks", True))
    pg_source_summary = _attach_pg_chunks_for_items(
        records_by_model=records_by_model,
        matched_items=matched_items,
        config_path=config_path,
        use_pg_chunks=use_pg_chunks,
    )

    print(
        f"[er_judge] Models: {', '.join(raw_models)} | Union: {counts['union']} | Intersection: {counts['intersection']} | Unique-to-one: {counts['unique_to_one_model']} | To compare: {len(matched_items)}",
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


def judge_er_chunks(state: ERJudgeState) -> ERJudgeState:
    print("[er_judge] Starting LLM evaluation...", flush=True)
    config_path = state.get("config_path", "er_paths.yaml")
    models = _normalize_models(state.get("models"))
    matched_items = state.get("matched_items", [])
    judge_model = _build_judge_model()
    judgments: list[dict[str, Any]] = []

    report_path = Path(state.get("report_path", "er_output/er_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "er_output/er_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "er_output/er_checkpoint.json"))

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
        print(f"[er_judge] Resuming from checkpoint: {len(judgments)} completed chunk(s).", flush=True)

    completed_keys = {_judgment_key(j) for j in judgments}
    pending = [item for item in matched_items if _item_key(item) not in completed_keys]

    total = len(matched_items)
    for item in pending:
        current_index = len(judgments) + 1
        chunk_id = item["chunk_id"]
        print(f"[er_judge] Processing {current_index}/{total}: {chunk_id}", flush=True)

        records = item["records"]
        first_record = records[models[0]]
        source_text = first_record.get("source_text", "") if include_source_text else ""
        source_origin = first_record.get("source_origin", "regex")
        source_table = first_record.get("source_table")

        model_extractions = {m: records[m]["first_pass"] for m in models}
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
                f"[er_judge] WARNING: chunk {chunk_id} is {len(source_text)} chars "
                f"(>{CHUNK_SOFT_WARN_CHARS}); this is large but allowed.",
                flush=True,
            )

        user_prompt = build_er_user_prompt(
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
            schema=ERJudgmentResult,
            messages=[
                SystemMessage(content=BASE_SYSTEM_PROMPT_ER),
                HumanMessage(content=user_prompt),
            ],
        )
        judgment = parsed.model_dump()
        judgment["chunk_id"] = chunk_id
        judgment["source_origin"] = source_origin
        judgment["source_excerpt"] = _truncate(source_text, effective_chars) if include_source_text else ""
        judgment["winner"] = _resolve_winner(
            declared_winner=judgment.get("winner"),
            question_4=judgment.get("question_4"),
            models=models,
        )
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
        print(f"[er_judge] Partial report updated ({len(judgments)}/{total}).", flush=True)

    print(f"[er_judge] Completed evaluation for {len(judgments)} chunks.", flush=True)
    return {"judgments": judgments}


def build_er_report(state: ERJudgeState) -> ERJudgeState:
    print("[er_judge] Building markdown report...", flush=True)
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
    print("[er_judge] Report content ready.", flush=True)
    return {"report_markdown": report_markdown, "winner_payload": winner_payload}


def write_er_report(state: ERJudgeState) -> ERJudgeState:
    report_path = Path(state.get("report_path", "er_output/er_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "er_output/er_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "er_output/er_checkpoint.json"))

    report_path.parent.mkdir(parents=True, exist_ok=True)
    winner_json_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(state.get("report_markdown", ""), encoding="utf-8")
    winner_json_path.write_text(
        json.dumps(state.get("winner_payload", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[er_judge] Report written: {report_path}", flush=True)
    print(f"[er_judge] Winner JSON written: {winner_json_path}", flush=True)
    print(f"[er_judge] Checkpoint kept: {checkpoint_path}", flush=True)
    return {}
