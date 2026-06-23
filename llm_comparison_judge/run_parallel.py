"""
Launch N parallel ER-judge workers, each processing a different slice of chunks,
then merge their winner JSONs and reports into a single output.

Usage:
    python -m llm_comparison_judge.run_parallel --models "qwen3.5,minimax M3" --limit 800 --workers 4

Worker logic is unchanged; each worker runs ``python -m llm_comparison_judge.run``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv

from .nodes import _resolve_winner


def _utcnow_iso() -> str:
    return f"{datetime.now(timezone.utc).isoformat(timespec='seconds').replace('+00:00', 'Z')}"


def _merge_winner_jsons(worker_paths: list[Path], dest: Path) -> None:
    all_per_chunk: list[dict] = []
    merged_meta: dict | None = None

    for path in worker_paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        all_per_chunk.extend(data.get("per_chunk", []))
        if merged_meta is None:
            merged_meta = {
                k: v
                for k, v in data.items()
                if k
                not in (
                    "per_chunk",
                    "winner_summary",
                    "compared_chunks",
                    "generated",
                    "status",
                    "progress",
                )
            }

    if merged_meta is None:
        merged_meta = {}

    models = merged_meta.get("models", [])
    winner_summary: dict[str, int] = {m: 0 for m in models}
    winner_summary["tie"] = 0

    for entry in all_per_chunk:
        resolved = _resolve_winner(
            declared_winner=entry.get("winner"),
            question_4=entry.get("question_4_grades", {}),
            models=models,
        )
        entry["winner"] = resolved
        winner_summary[resolved] = winner_summary.get(resolved, 0) + 1

    merged = {
        "generated": _utcnow_iso(),
        "status": "completed",
        "progress": None,
        **merged_meta,
        "compared_chunks": len(all_per_chunk),
        "winner_summary": winner_summary,
        "per_chunk": all_per_chunk,
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def _merge_reports(worker_paths: list[Path], dest: Path) -> None:
    sections: list[str] = []
    for i, path in enumerate(worker_paths):
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        if i == 0:
            sections.append(content)
        else:
            marker = "## Per-Chunk Results"
            idx = content.find(marker)
            if idx != -1:
                sections.append(content[idx:])
            else:
                sections.append(content)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n\n".join(sections), encoding="utf-8")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run ER LLM-Judge in parallel across N workers")
    parser.add_argument("--models", default="qwen3.5,minimax M3")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--config-path", default="er_paths.yaml")
    parser.add_argument("-o", "--output-dir", default=None,
                        help="Directory for report/winners/checkpoint (created if missing). "
                             "Equivalent to --report-path <dir>/er_report.md --winner-json-path <dir>/er_winners.json "
                             "--checkpoint-path <dir>/er_checkpoint.json")
    parser.add_argument("--report-path", default=None)
    parser.add_argument("--winner-json-path", default=None)
    parser.add_argument("--checkpoint-path", default=None)
    parser.add_argument(
        "--include-source-text",
        dest="include_source_text",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-include-source-text",
        dest="include_source_text",
        action="store_false",
    )
    parser.add_argument("--source-excerpt-chars", type=int, default=0)
    parser.add_argument(
        "--use-pg-chunks",
        dest="use_pg_chunks",
        action="store_true",
        default=True,
    )
    parser.add_argument(
        "--no-pg-chunks",
        dest="use_pg_chunks",
        action="store_false",
    )
    parser.add_argument("--include-prompts", action="store_true", default=False)
    parser.add_argument("--verify-ssl", action="store_true")
    parser.add_argument("--insecure", action="store_true")
    parser.add_argument("--ca-bundle", default="")
    args = parser.parse_args()

    if args.output_dir:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if args.report_path is None:
            args.report_path = str(out_dir / "er_report.md")
        if args.winner_json_path is None:
            args.winner_json_path = str(out_dir / "er_winners.json")
        if args.checkpoint_path is None:
            args.checkpoint_path = str(out_dir / "er_checkpoint.json")
    if args.report_path is None:
        args.report_path = "er_output/er_report.md"
    if args.winner_json_path is None:
        args.winner_json_path = "er_output/er_winners.json"
    if args.checkpoint_path is None:
        args.checkpoint_path = "er_output/er_checkpoint.json"

    n_workers = max(1, args.workers)

    total = args.limit if args.limit else 500
    chunk_size = (total + n_workers - 1) // n_workers

    report_base = Path(args.report_path)
    winner_base = Path(args.winner_json_path)
    checkpoint_base = Path(args.checkpoint_path)

    worker_reports: list[Path] = []
    worker_winners: list[Path] = []

    env = os.environ.copy()
    if args.verify_ssl:
        env["JUDGE_VERIFY_SSL"] = "true"
    if args.insecure:
        env["JUDGE_VERIFY_SSL"] = "false"
    if args.ca_bundle:
        env["JUDGE_CA_BUNDLE"] = args.ca_bundle

    processes: list[subprocess.Popen] = []

    print(
        f"[parallel_er] Launching {n_workers} workers (chunk_size={chunk_size}, total_cap={total})",
        flush=True,
    )

    for i in range(n_workers):
        offset = i * chunk_size
        if args.limit and offset >= args.limit:
            break

        worker_limit = chunk_size
        if args.limit:
            worker_limit = min(chunk_size, args.limit - offset)

        suffix = f"_w{i}"
        w_report = report_base.with_name(f"{report_base.stem}{suffix}{report_base.suffix}")
        w_winner = winner_base.with_name(f"{winner_base.stem}{suffix}{winner_base.suffix}")
        w_checkpoint = checkpoint_base.with_name(f"{checkpoint_base.stem}{suffix}{checkpoint_base.suffix}")

        worker_reports.append(w_report)
        worker_winners.append(w_winner)

        cmd = [
            sys.executable, "-m", "llm_comparison_judge.run",
            "--models", args.models,
            "--limit", str(worker_limit),
            "--offset", str(offset),
            "--config-path", args.config_path,
            "--report-path", str(w_report),
            "--winner-json-path", str(w_winner),
            "--checkpoint-path", str(w_checkpoint),
            "--source-excerpt-chars", str(args.source_excerpt_chars),
        ]
        if not args.include_source_text:
            cmd.append("--no-include-source-text")
        if not args.use_pg_chunks:
            cmd.append("--no-pg-chunks")
        if args.include_prompts:
            cmd.append("--include-prompts")

        print(f"[parallel_er] Worker {i}: offset={offset} limit={worker_limit}", flush=True)
        proc = subprocess.Popen(cmd, env=env)
        processes.append(proc)

    failures = 0
    for i, proc in enumerate(processes):
        rc = proc.wait()
        status = "OK" if rc == 0 else f"FAILED (exit {rc})"
        print(f"[parallel_er] Worker {i} finished: {status}", flush=True)
        if rc != 0:
            failures += 1

    if failures:
        print(f"[parallel_er] WARNING: {failures}/{len(processes)} worker(s) failed.", flush=True)

    print("[parallel_er] Merging results...", flush=True)
    _merge_winner_jsons(worker_winners, Path(args.winner_json_path))
    _merge_reports(worker_reports, Path(args.report_path))

    print(f"[parallel_er] Merged report: {args.report_path}", flush=True)
    print(f"[parallel_er] Merged winners: {args.winner_json_path}", flush=True)
    print(f"[parallel_er] Done. {len(processes)} workers, {failures} failed.", flush=True)


if __name__ == "__main__":
    main()
