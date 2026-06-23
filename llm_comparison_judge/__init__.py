"""LLM-comparison judge.

Compares the knowledge-graph / entity-relation extraction outputs of two
models for the same source-text chunk and grades them (Q1-Q4 + winner).
"""

from .graph import run_er_judge_workflow

__all__ = ["run_er_judge_workflow"]
