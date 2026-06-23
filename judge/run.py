import argparse
import os

from dotenv import load_dotenv

from .graph import run_judge_workflow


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

    parser = argparse.ArgumentParser(description="Run LangGraph LLM-Judge on markdown outputs")
    parser.add_argument("--section", default="class", choices=["class", "file", "process"])
    parser.add_argument("--artifact", default="reasoning", choices=["reasoning", "spec", "final", "all", "both"])
    parser.add_argument(
        "--models",
        default="qwen,lightrag",
        help="Comma-separated models to compare (default: qwen,lightrag)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum files to compare; omit to process all matched files",
    )
    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Skip the first N matched files (used for parallel slicing)",
    )
    parser.add_argument("--config-path", default="paths.yaml")
    parser.add_argument("--report-path", default="judge_output/judge_report.md")
    parser.add_argument(
        "--winner-json-path",
        default="judge_output/judge_winners.json",
        help="Winner output JSON path (default: judge_output/judge_winners.json)",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="judge_output/judge_checkpoint.json",
        help="Resume checkpoint path (default: judge_output/judge_checkpoint.json)",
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

    compare_models = [model_name.strip().lower() for model_name in args.models.split(",") if model_name.strip()]

    try:
        run_judge_workflow(
            section=args.section,
            artifact_kind=args.artifact,
            compare_models=compare_models,
            limit=args.limit,
            offset=args.offset,
            config_path=args.config_path,
            report_path=args.report_path,
            winner_json_path=args.winner_json_path,
            checkpoint_path=args.checkpoint_path,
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
