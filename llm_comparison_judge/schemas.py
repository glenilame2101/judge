from __future__ import annotations

from enum import Enum
from typing import Any, TypedDict

from pydantic import BaseModel


class ResultGrader(str, Enum):
    EXCELLENT = "1. Excellent"
    VERY_GOOD = "2. Very Good"
    GOOD = "3. Good"
    BAD = "4. Bad"
    VERY_BAD = "5. Very Bad"


class ERQuestionResult(BaseModel):
    answer: str
    evidence: str


class ERMatchedItem(TypedDict):
    chunk_id: str
    records: dict[str, dict[str, Any]]


class ERJudgeState(TypedDict, total=False):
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
    matched_items: list[ERMatchedItem]
    judgments: list[dict[str, Any]]
    report_markdown: str
    winner_payload: dict[str, Any]


class ERJudgmentResult(BaseModel):
    chunk_id: str
    question_1: ERQuestionResult
    question_2: ERQuestionResult
    question_3: ERQuestionResult
    question_4: dict[str, ResultGrader]
    winner: str
    winner_reason: str
