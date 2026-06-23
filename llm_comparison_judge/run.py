from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from .graph import run_er_judge_workflow


def _contains_ssl_cert_error(error: Exception) -> bool:
    visited: set[int] = set()
    current: Exception | None = error

    while current is not None and id(current) not in visited:
        visited.add(id(current))
        text = f"{current} {current!r}".lower()
        if "certificate_verify_failed" in text or "certificate verify failed" in text:
            return True
        next_error = current.__cause__ or current.__context__
        current = next_error if isinstance(next_error, Exception) else None

    return False


def main() -> None:
    load_dotenv()

    parser = argparse.ArgumentParser(description="Run LLM-Judge on entity-relation extraction outputs")
    parser.add_argument(
        "--models",
        default="qwen3.5,minimax M3",
        help='Comma-separated model labels declared in er_paths.yaml (default: "qwen3.5,minimax M3")',
    )
    parser.add_argument("--limit", type=int, default=None, help="Max chunks to compare (default: all)")
    parser.add_argument("--offset", type=int, default=0, help="Skip first N matched chunks")
    parser.add_argument("--config-path", default="er_paths.yaml")
    parser.add_argument("--report-path", default="er_output/er_report.md")
    parser.add_argument("--winner-json-path", default="er_output/er_winners.json")
    parser.add_argument("--checkpoint-path", default="er_output/er_checkpoint.json")
    parser.add_argument(
        "--include-source-text",
        dest="include_source_text",
        action="store_true",
        default=True,
        help="Send source text to the judge (default: on)",
    )
    parser.add_argument(
        "--no-include-source-text",
        dest="include_source_text",
        action="store_false",
        help="Disable sending source text to the judge",
    )
    parser.add_argument(
        "--source-excerpt-chars",
        type=int,
        default=0,
        help="Truncate source excerpt to N characters (default: 0 = no truncation; full Postgres chunk is sent when grounding is on)",
    )
    parser.add_argument(
        "--use-pg-chunks",
        dest="use_pg_chunks",
        action="store_true",
        default=True,
        help="Fetch verbatim source chunks from Postgres (pg_chunk_sources in er_paths.yaml) for grounding (default: on)",
    )
    parser.add_argument(
        "--no-pg-chunks",
        dest="use_pg_chunks",
        action="store_false",
        help="Disable Postgres grounding and use the legacy regex-extracted source text from system_prompt",
    )
    parser.add_argument(
        "--include-prompts",
        action="store_true",
        default=False,
        help="Also include each model's system_prompt + user_prompt in the judge prompt",
    )
    parser.add_argument("--verify-ssl", action="store_true", help="Enable TLS certificate verification")
    parser.add_argument("--insecure", action="store_true", help="Disable TLS certificate verification")
    parser.add_argument("--ca-bundle", default="", help="Path to corporate CA bundle (PEM) for TLS verification")
    args = parser.parse_args()

    if args.verify_ssl:
        os.environ["JUDGE_VERIFY_SSL"] = "true"
    if args.insecure:
        os.environ["JUDGE_VERIFY_SSL"] = "false"
    if args.ca_bundle:
        os.environ["JUDGE_CA_BUNDLE"] = args.ca_bundle

    models = [m.strip() for m in args.models.split(",") if m.strip()]

    try:
        run_er_judge_workflow(
            models=models,
            limit=args.limit,
            offset=args.offset,
            config_path=args.config_path,
            report_path=args.report_path,
            winner_json_path=args.winner_json_path,
            checkpoint_path=args.checkpoint_path,
            include_source_text=args.include_source_text,
            source_excerpt_chars=args.source_excerpt_chars,
            include_prompts=args.include_prompts,
            use_pg_chunks=args.use_pg_chunks,
        )
    except Exception as error:
        if _contains_ssl_cert_error(error):
            print("SSL certificate verification failed.")
            print("Try one of these:")
            print("- Use --insecure (temporary, corporate cert not installed yet)")
            print("- Use --ca-bundle /path/to/corporate-ca.pem")
            print("- Keep default .env with JUDGE_VERIFY_SSL=false")
            raise SystemExit(2) from error
        raise

    print(f"Report written to: {args.report_path}")
    print(f"Winner JSON written to: {args.winner_json_path}")
    print(f"Checkpoint path: {args.checkpoint_path}")


if __name__ == "__main__":
    main()
