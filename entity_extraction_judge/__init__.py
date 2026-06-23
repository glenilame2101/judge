"""Entity-extraction judge.

Compares the raw entity-extraction responses of two models (read from
PostgreSQL) and returns a winner / loser / tie verdict with reasoning.
"""

from .graph import run_entity_extraction_judge_workflow

__all__ = ["run_entity_extraction_judge_workflow"]
