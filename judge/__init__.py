"""Code-analyzer judge.

Compares the markdown documentation (reasoning / technical-spec) that different
models produce when analyzing a codebase, and grades them (Q1-Q4 + winner).
"""

from .graph import run_judge_workflow

__all__ = ["run_judge_workflow"]
