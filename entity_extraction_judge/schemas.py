from __future__ import annotations

from typing import Any, TypedDict

from pydantic import BaseModel, Field


class EntityExtractionMatchedItem(TypedDict):
    chunk_id: str
    records: dict[str, dict[str, Any]]


class EntityExtractionJudgeState(TypedDict, total=False):
    models: list[str]
    limit: int | None
    offset: int
    config_path: str
    report_path: str
    winner_json_path: str
    checkpoint_path: str
    include_source_text: bool
    source_excerpt_chars: int
    include_prompts: bool
    use_pg_chunks: bool
    selected_candidates: int
    skipped_unique_to_one_model: int
    union_chunks: int
    pg_source_summary: dict[str, str]
    matched_items: list[EntityExtractionMatchedItem]
    judgments: list[dict[str, Any]]
    report_markdown: str
    winner_payload: dict[str, Any]


class EntityExtractionJudgmentResult(BaseModel):
    """Pairwise verdict comparing two models' raw entity-extraction responses.

    The judge picks one of three outcomes:
    - a clear ``winner`` (better model) and ``loser`` (worse model), or
    - a ``tie`` (``winner`` and ``loser`` both set to ``"tie"``).

    ``reasoning`` is mandatory and must explain both what makes the winner
    better and what makes the loser worse.
    """

    chunk_id: str
    winner: str = Field(description='The better model\'s label, or "tie".')
    loser: str = Field(description='The worse model\'s label, or "tie" when the result is a tie.')
    reasoning: str = Field(
        description="Why the winner is better AND why the loser is worse, grounded in the source text."
    )
