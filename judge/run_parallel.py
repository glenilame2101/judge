"""
Launch N parallel judge workers, each processing a different slice of files,
then merge their winner JSONs and reports into a single output.

Usage:
    python -m judge.run_parallel --section class --artifact both --limit 100 --workers 4

Worker logic is unchanged; each worker runs ``python -m judge.run``.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv


def _merge_winner_jsons(worker_paths: list[Path], dest: Path) -> None:
    """Combine per-worker winner JSONs into one merged file."""
    all_per_file: list[dict] = []
    merged_meta: dict | None = None

    for path in worker_paths:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        all_per_file.extend(data.get("per_file", []))
        if merged_meta is None:
            merged_meta = {
                k: v
                for k, v in data.items()
                if k not in ("per_file", "winner_summary", "compared_files", "combined", "generated", "status", "progress")
            }

    if merged_meta is None:
        merged_meta = {}

    models = merged_meta.get("models", [])
    winner_summary: dict[str, int] = {m: 0 for m in models}
    winner_summary["tie"] = 0

    for entry in all_per_file:
        winner = str(entry.get("winner", "tie")).lower()
        if winner in winner_summary:
            winner_summary[winner] += 1
        else:
            winner_summary["tie"] += 1

    merged = {
        "generated": f"{datetime.utcnow().isoformat()}Z",
        "status": "completed",
        "progress": None,
        **merged_meta,
        "compared_files": len(all_per_file),
        "winner_summary": winner_summary,
        "per_file": all_per_file,
    }

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")


def _merge_reports(worker_paths: list[Path], dest: Path) -> None:
    """Concatenate per-worker markdown reports into one file."""
    sections: list[str] = []
    for i, path in enumerate(worker_paths):
        if not path.exists():
            continue
        content = path.read_text(encoding="utf-8")
        if i == 0:
            sections.append(content)
        else:
            # Skip the header from subsequent workers, keep only per-file results
            marker = "## Per-File Results"
            idx = content.find(marker)
            if idx != -1:
                sections.append(content[idx:])
            else:
                sections.append(content)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n\n".join(sections), encoding="utf-8")


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(
        description="Run LLM-Judge in parallel across N workers"
    )
    parser.add_argument("--section", default="class", choices=["class", "file", "process"])
    parser.add_argument("--artifact", default="reasoning", choices=["reasoning", "spec", "final", "all", "both"])
    parser.add_argument("--models", default="qwen,lightrag")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers (default: 4)")
    parser.add_argument("--config-path", default="paths.yaml")
    parser.add_argument("--report-path", default="judge_output/judge_report.md")
    parser.add_argument("--winner-json-path", default="judge_output/judge_winners.json")
    parser.add_argument("--checkpoint-path", default="judge_output/judge_checkpoint.json")
    parser.add_argument("--verify-ssl", action="store_true")
    parser.add_argument("--insecure", action="store_true")
    parser.add_argument("--ca-bundle", default="")
    args = parser.parse_args()

    n_workers = max(1, args.workers)

    # Figure out total count by doing a quick dry-run style calculation.
    # We pass a very large limit to a single worker call to discover total,
    # but simpler: just divide the user limit (or a generous fallback).
    total = args.limit if args.limit else 500  # generous upper bound
    chunk_size = (total + n_workers - 1) // n_workers  # ceiling division

    # Build per-worker output paths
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

    print(f"[parallel] Launching {n_workers} workers (chunk_size={chunk_size}, total_cap={total})", flush=True)

    for i in range(n_workers):
        offset = i * chunk_size
        if args.limit and offset >= args.limit:
            break

        worker_limit = chunk_size
        if args.limit:
            worker_limit = min(chunk_size, args.limit - offset)

        suffix = f"_w{i}"
        w_report = report_base.with_stem(report_base.stem + suffix)
        w_winner = winner_base.with_stem(winner_base.stem + suffix)
        w_checkpoint = checkpoint_base.with_stem(checkpoint_base.stem + suffix)

        worker_reports.append(w_report)
        worker_winners.append(w_winner)

        cmd = [
            sys.executable, "-m", "judge.run",
            "--section", args.section,
            "--artifact", args.artifact,
            "--models", args.models,
            "--limit", str(worker_limit),
            "--offset", str(offset),
            "--config-path", args.config_path,
            "--report-path", str(w_report),
            "--winner-json-path", str(w_winner),
            "--checkpoint-path", str(w_checkpoint),
        ]

        print(f"[parallel] Worker {i}: offset={offset} limit={worker_limit}", flush=True)
        proc = subprocess.Popen(cmd, env=env)
        processes.append(proc)

    # Wait for all workers
    failures = 0
    for i, proc in enumerate(processes):
        rc = proc.wait()
        status = "OK" if rc == 0 else f"FAILED (exit {rc})"
        print(f"[parallel] Worker {i} finished: {status}", flush=True)
        if rc != 0:
            failures += 1

    if failures:
        print(f"[parallel] WARNING: {failures}/{len(processes)} worker(s) failed.", flush=True)

    # Merge results
    print("[parallel] Merging results...", flush=True)
    _merge_winner_jsons(worker_winners, Path(args.winner_json_path))
    _merge_reports(worker_reports, Path(args.report_path))

    print(f"[parallel] Merged report: {args.report_path}", flush=True)
    print(f"[parallel] Merged winners: {args.winner_json_path}", flush=True)
    print(f"[parallel] Done. {len(processes)} workers, {failures} failed.", flush=True)


if __name__ == "__main__":
    main()
