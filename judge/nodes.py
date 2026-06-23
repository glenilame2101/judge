import os
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
load_dotenv()  # Load environment variables from .env file

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from judge_common import extract_structured

from .markdown_loader import get_markdown_paths
from .prompts import BASE_SYSTEM_PROMPT, build_user_prompt
from .schemas import JudgeState, JudgmentResult, MatchedItem

REASONING_WEIGHT = 0.4
SPEC_WEIGHT = 0.6
ALLOWED_MODELS = {"gpt", "lightrag", "qwen"}
JUDGE_SCHEMA_VERSION = 4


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


def _normalize_compare_models(raw_models: list[str] | None) -> list[str]:
    if not raw_models:
        return ["qwen", "lightrag"]

    models = [model_name.strip().lower() for model_name in raw_models if model_name and model_name.strip()]
    models = list(dict.fromkeys(models))

    if len(models) < 2:
        raise ValueError("compare_models must contain at least 2 models")

    unknown = [model_name for model_name in models if model_name not in ALLOWED_MODELS]
    if unknown:
        raise ValueError(f"Unknown models: {unknown}. Allowed: {sorted(ALLOWED_MODELS)}")

    return models


def _paths_by_name(
    *,
    section: str,
    config_path: str,
    compare_models: list[str],
) -> dict[str, dict[str, Path]]:
    return {
        model_name: {
            path.name: path
            for path in get_markdown_paths(model_name, section=section, config_path=config_path)
        }
        for model_name in compare_models
    }


def _is_same_file(path_a: Path, path_b: Path) -> bool:
    try:
        return path_a.samefile(path_b)
    except (FileNotFoundError, OSError):
        try:
            return path_a.resolve(strict=False) == path_b.resolve(strict=False)
        except OSError:
            return False


def _matches_artifact(filename: str, artifact_kind: str) -> bool:
    if not filename.endswith(".md"):
        return False

    if artifact_kind == "reasoning":
        return filename.endswith("_reasoning.md")
    if artifact_kind == "spec":
        return filename.endswith("_spec.md")
    if artifact_kind == "final":
        return not filename.endswith("_reasoning.md") and not filename.endswith("_spec.md")
    if artifact_kind == "all":
        return True
    if artifact_kind == "both":
        return filename.endswith("_reasoning.md") or filename.endswith("_spec.md")

    raise ValueError("artifact_kind must be one of: reasoning, spec, final, all, both")


def _split_artifact_filename(filename: str) -> tuple[str, str] | None:
    if filename.endswith("_reasoning.md"):
        return filename[: -len("_reasoning.md")], "reasoning"
    if filename.endswith("_spec.md"):
        return filename[: -len("_spec.md")], "spec"
    if filename.endswith(".md"):
        return filename[: -len(".md")], "final"
    return None


def _build_bundle_items(
    *,
    path_maps: dict[str, dict[str, Path]],
    compare_models: list[str],
    offset: int = 0,
    limit: int | None,
) -> list[MatchedItem]:
    required_kinds = ("reasoning", "spec")

    def build_index(path_map: dict[str, Path]) -> dict[tuple[str, str], Path]:
        index: dict[tuple[str, str], Path] = {}
        for filename, path in path_map.items():
            parsed = _split_artifact_filename(filename)
            if parsed is None:
                continue
            base_name, kind = parsed
            index[(base_name, kind)] = path
        return index

    model_indexes = {model_name: build_index(path_maps[model_name]) for model_name in compare_models}

    candidate_base_sets = [
        {
            base_name
            for base_name, kind in model_indexes[model_name]
            if kind in required_kinds
        }
        for model_name in compare_models
    ]
    candidate_bases = sorted(set.intersection(*candidate_base_sets)) if candidate_base_sets else []

    valid_bases: list[str] = []
    for base_name in candidate_bases:
        has_all = all(
            all((base_name, kind) in model_indexes[model_name] for model_name in compare_models)
            for kind in required_kinds
        )
        if has_all:
            valid_bases.append(base_name)

    if offset:
        valid_bases = valid_bases[offset:]
    if limit is not None:
        valid_bases = valid_bases[:limit]

    items: list[MatchedItem] = []
    for base_name in valid_bases:
        for kind in required_kinds:
            filename = f"{base_name}_{kind}.md"
            outputs = {
                model_name: model_indexes[model_name][(base_name, kind)]
                for model_name in compare_models
            }
            items.append(
                {
                    "base_name": base_name,
                    "artifact_kind": kind,
                    "filename": filename,
                    "outputs": outputs,
                }
            )

    return items


def collect_matched_files(state: JudgeState) -> JudgeState:
    print("[judge] Collecting matched files...", flush=True)
    section = state.get("section", "class")
    artifact_kind = state.get("artifact_kind", "reasoning")
    compare_models = _normalize_compare_models(state.get("compare_models"))
    config_path = state.get("config_path", "paths.yaml")
    raw_limit = state.get("limit")
    limit = raw_limit if isinstance(raw_limit, int) and raw_limit > 0 else None
    raw_offset = state.get("offset")
    offset = raw_offset if isinstance(raw_offset, int) and raw_offset > 0 else 0

    path_maps = _paths_by_name(section=section, config_path=config_path, compare_models=compare_models)

    if artifact_kind == "both":
        candidate_items = _build_bundle_items(
            path_maps=path_maps,
            compare_models=compare_models,
            offset=offset,
            limit=limit,
        )
    else:
        common_names = sorted(set.intersection(*(set(path_maps[model_name]) for model_name in compare_models)))
        common_names = [name for name in common_names if _matches_artifact(name, artifact_kind)]
        if offset:
            common_names = common_names[offset:]
        if limit is not None:
            common_names = common_names[:limit]
        candidate_items = [
            {
                "base_name": _split_artifact_filename(name)[0] if _split_artifact_filename(name) else name,
                "artifact_kind": _split_artifact_filename(name)[1] if _split_artifact_filename(name) else "unknown",
                "filename": name,
                "outputs": {model_name: path_maps[model_name][name] for model_name in compare_models},
            }
            for name in common_names
        ]

    matched_items: list[MatchedItem] = []
    skipped_same_file = 0
    for item in candidate_items:
        output_paths = list(item["outputs"].values())
        has_self_comparison = any(
            _is_same_file(output_paths[left], output_paths[right])
            for left in range(len(output_paths))
            for right in range(left + 1, len(output_paths))
        )
        if has_self_comparison:
            skipped_same_file += 1
            continue

        matched_items.append(item)

    print(
        f"[judge] Models: {', '.join(compare_models)} | Artifact: {artifact_kind} | Candidate triplets: {len(candidate_items)} | Skipped same-file: {skipped_same_file} | To compare: {len(matched_items)}",
        flush=True,
    )

    return {
        "compare_models": compare_models,
        "selected_candidates": len(candidate_items),
        "skipped_same_file": skipped_same_file,
        "matched_items": matched_items,
    }


def _aggregate_both_mode(
    judgments: list[dict],
    compare_models: list[str],
) -> tuple[dict[str, int], list[dict[str, str | float]]]:
    winners = [*compare_models, "tie"]
    summary = {winner: 0 for winner in winners}

    grouped: dict[str, dict[str, dict]] = {}
    for judgment in judgments:
        base_name = str(judgment.get("base_name", ""))
        artifact_kind = str(judgment.get("artifact_kind", ""))
        if not base_name or artifact_kind not in {"reasoning", "spec"}:
            continue
        grouped.setdefault(base_name, {})[artifact_kind] = judgment

    combined_rows: list[dict[str, str | float]] = []
    for base_name in sorted(grouped):
        parts = grouped[base_name]
        reasoning_winner = str(parts.get("reasoning", {}).get("winner", "tie")).lower()
        spec_winner = str(parts.get("spec", {}).get("winner", "tie")).lower()

        scores = {model_name: 0.0 for model_name in compare_models}
        if reasoning_winner in scores:
            scores[reasoning_winner] += REASONING_WEIGHT
        if spec_winner in scores:
            scores[spec_winner] += SPEC_WEIGHT

        sorted_scores = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        top_model, top_score = sorted_scores[0]
        second_score = sorted_scores[1][1]
        if top_score == 0 or abs(top_score - second_score) < 1e-9:
            final_winner = "tie"
        else:
            final_winner = top_model

        summary[final_winner] += 1
        combined_rows.append(
            {
                "base_name": base_name,
                "reasoning_winner": reasoning_winner,
                "spec_winner": spec_winner,
                "final_winner": final_winner,
            }
        )

    return summary, combined_rows


def _item_key(item: MatchedItem) -> str:
    return f"{item['base_name']}|{item['artifact_kind']}|{item['filename']}"


def _judgment_key(judgment: dict[str, Any]) -> str:
    return f"{judgment.get('base_name', '')}|{judgment.get('artifact_kind', '')}|{judgment.get('filename', '')}"


def _build_run_descriptor(
    *,
    section: str,
    artifact_kind: str,
    compare_models: list[str],
    config_path: str,
    limit: int | None,
    matched_items: list[MatchedItem],
) -> dict[str, Any]:
    return {
        "judge_schema_version": JUDGE_SCHEMA_VERSION,
        "section": section,
        "artifact_kind": artifact_kind,
        "models": compare_models,
        "config_path": config_path,
        "limit": limit,
        "matched_keys": [_item_key(item) for item in matched_items],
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

    filtered: list[dict[str, Any]] = []
    for entry in judgments:
        if isinstance(entry, dict):
            filtered.append(entry)
    return filtered


def _write_checkpoint(
    *,
    checkpoint_path: Path,
    run_descriptor: dict[str, Any],
    judgments: list[dict[str, Any]],
) -> None:
    payload = {
        "updated": f"{datetime.utcnow().isoformat()}Z",
        "run": run_descriptor,
        "judgments": judgments,
    }
    checkpoint_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _render_report(
    *,
    section: str,
    artifact_kind: str,
    compare_models: list[str],
    selected_candidates: int,
    skipped_same_file: int,
    judgments: list[dict],
    in_progress: bool,
    progress_label: str | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# LLM Judge Report")
    lines.append("")
    lines.append(f"Generated: {datetime.utcnow().isoformat()}Z")
    lines.append(f"Status: {'in-progress' if in_progress else 'completed'}")
    if progress_label:
        lines.append(f"Progress: {progress_label}")
    lines.append(f"Section: {section}")
    lines.append(f"Artifact kind: {artifact_kind}")
    lines.append(f"Models: {', '.join(compare_models)}")
    lines.append(f"Selected candidates: {selected_candidates}")
    lines.append(f"Skipped same-file triplets: {skipped_same_file}")
    lines.append(f"Compared files: {len(judgments)}")

    lines.append("")
    lines.append("## Per-File Results")
    lines.append("")

    for result in judgments:
        
        lines.append(f"### {result.get('filename', 'unknown')}")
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
            seen_models: set[str] = set()
            for model_name in compare_models:
                if model_name in q4:
                    lines.append(f"  - {model_name}: {q4.get(model_name, '')}")
                    seen_models.add(model_name)
            for model_name, grade in sorted(q4.items()):
                if model_name in seen_models:
                    continue
                lines.append(f"  - {model_name}: {grade}")
        else:
            lines.append(f"- Q4: {q4}")
        lines.append("")

    return "\n".join(lines)


def _build_winner_payload(
    *,
    section: str,
    artifact_kind: str,
    compare_models: list[str],
    selected_candidates: int,
    skipped_same_file: int,
    judgments: list[dict],
    in_progress: bool,
    progress_label: str | None = None,
) -> dict:
    winner_counts = {model_name: 0 for model_name in compare_models}
    winner_counts["tie"] = 0
    per_file: list[dict[str, Any]] = []

    for result in judgments:
        winner = str(result.get("winner", "tie")).lower()
        if winner not in winner_counts:
            winner = "tie"
        winner_counts[winner] += 1

        q4 = result.get("question_4", {})
        if isinstance(q4, dict):
            q4_grades = {str(model_name): str(grade) for model_name, grade in q4.items()}
        else:
            q4_grades = {"overall": str(q4)}

        per_file.append(
            {
                "filename": str(result.get("filename", "unknown")),
                "artifact_kind": str(result.get("artifact_kind", "unknown")),
                "base_name": str(result.get("base_name", "")),
                "question_4_grades": q4_grades,
                "winner": winner,
                "winner_reason": str(result.get("winner_reason", "")),
            }
        )

    payload: dict[str, object] = {
        "generated": f"{datetime.utcnow().isoformat()}Z",
        "status": "in-progress" if in_progress else "completed",
        "progress": progress_label,
        "section": section,
        "artifact_kind": artifact_kind,
        "models": compare_models,
        "selected_candidates": selected_candidates,
        "skipped_same_file": skipped_same_file,
        "compared_files": len(judgments),
        "winner_summary": winner_counts,
        "per_file": per_file,
    }

    if artifact_kind == "both":
        combined_summary, combined_rows = _aggregate_both_mode(judgments, compare_models)
        payload["combined"] = {
            "winner_summary": combined_summary,
            "per_base": combined_rows,
        }

    return payload


def judge_files(state: JudgeState) -> JudgeState:
    print("[judge] Starting LLM evaluation...", flush=True)
    section = state.get("section", "class")
    compare_models = _normalize_compare_models(state.get("compare_models"))
    matched_items = state.get("matched_items", [])
    judge_model = _build_judge_model()
    judgments: list[dict[str, Any]] = []
    report_path = Path(state.get("report_path", "judge_output/judge_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "judge_output/judge_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "judge_output/judge_checkpoint.json"))
    artifact_kind = state.get("artifact_kind", "reasoning")
    config_path = state.get("config_path", "paths.yaml")
    raw_limit = state.get("limit")
    limit = raw_limit if isinstance(raw_limit, int) and raw_limit > 0 else None
    selected_candidates = state.get("selected_candidates", 0)
    skipped_same_file = state.get("skipped_same_file", 0)

    run_descriptor = _build_run_descriptor(
        section=section,
        artifact_kind=artifact_kind,
        compare_models=compare_models,
        config_path=config_path,
        limit=limit,
        matched_items=matched_items,
    )
    resumed_judgments = _load_checkpoint(
        checkpoint_path=checkpoint_path,
        expected_run=run_descriptor,
    )
    if resumed_judgments:
        judgments = resumed_judgments
        print(f"[judge] Resuming from checkpoint: {len(judgments)} completed item(s).", flush=True)

    completed_keys = {_judgment_key(judgment) for judgment in judgments}
    pending_items = [item for item in matched_items if _item_key(item) not in completed_keys]

    total = len(matched_items)
    for item in pending_items:
        current_index = len(judgments) + 1
        filename = item["filename"]
        print(f"[judge] Processing {current_index}/{total}: {filename}", flush=True)
        model_outputs = {
            model_name: item["outputs"][model_name].read_text(encoding="utf-8")
            for model_name in compare_models
        }

        user_prompt = build_user_prompt(
            filename=filename,
            section=section,
            model_outputs=model_outputs,
        )

        parsed = extract_structured(
            llm=judge_model,
            schema=JudgmentResult,
            messages=[
                SystemMessage(content=BASE_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ],
        )
        judgment = parsed.model_dump()
        judgment["artifact_kind"] = item["artifact_kind"]
        judgment["base_name"] = item["base_name"]
        judgments.append(judgment)
        _write_checkpoint(
            checkpoint_path=checkpoint_path,
            run_descriptor=run_descriptor,
            judgments=judgments,
        )

        partial_report = _render_report(
            section=section,
            artifact_kind=artifact_kind,
            compare_models=compare_models,
            selected_candidates=selected_candidates,
            skipped_same_file=skipped_same_file,
            judgments=judgments,
            in_progress=(len(judgments) < total),
            progress_label=f"{len(judgments)}/{total}",
        )
        report_path.write_text(partial_report, encoding="utf-8")

        partial_winner_payload = _build_winner_payload(
            section=section,
            artifact_kind=artifact_kind,
            compare_models=compare_models,
            selected_candidates=selected_candidates,
            skipped_same_file=skipped_same_file,
            judgments=judgments,
            in_progress=(len(judgments) < total),
            progress_label=f"{len(judgments)}/{total}",
        )
        winner_json_path.write_text(
            json.dumps(partial_winner_payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[judge] Partial report updated ({len(judgments)}/{total}).", flush=True)

    print(f"[judge] Completed evaluation for {len(judgments)} files.", flush=True)
    return {"judgments": judgments}


def build_report(state: JudgeState) -> JudgeState:
    print("[judge] Building markdown report...", flush=True)
    section = state.get("section", "class")
    artifact_kind = state.get("artifact_kind", "reasoning")
    compare_models = _normalize_compare_models(state.get("compare_models"))
    judgments = state.get("judgments", [])
    selected_candidates = state.get("selected_candidates", 0)
    skipped_same_file = state.get("skipped_same_file", 0)

    report_markdown = _render_report(
        section=section,
        artifact_kind=artifact_kind,
        compare_models=compare_models,
        selected_candidates=selected_candidates,
        skipped_same_file=skipped_same_file,
        judgments=judgments,
        in_progress=False,
    )

    winner_payload = _build_winner_payload(
        section=section,
        artifact_kind=artifact_kind,
        compare_models=compare_models,
        selected_candidates=selected_candidates,
        skipped_same_file=skipped_same_file,
        judgments=judgments,
        in_progress=False,
        progress_label=None,
    )
    print("[judge] Report content ready.", flush=True)
    return {"report_markdown": report_markdown, "winner_payload": winner_payload}


def write_report(state: JudgeState) -> JudgeState:
    report_path = Path(state.get("report_path", "judge_output/judge_report.md"))
    winner_json_path = Path(state.get("winner_json_path", "judge_output/judge_winners.json"))
    checkpoint_path = Path(state.get("checkpoint_path", "judge_output/judge_checkpoint.json"))
    report_path.write_text(state.get("report_markdown", ""), encoding="utf-8")
    winner_json_path.write_text(
        json.dumps(state.get("winner_payload", {}), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[judge] Report written: {report_path}", flush=True)
    print(f"[judge] Winner JSON written: {winner_json_path}", flush=True)
    print(f"[judge] Checkpoint kept: {checkpoint_path}", flush=True)
    return {}
