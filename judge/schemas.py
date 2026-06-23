from pathlib import Path
from typing import Any, TypedDict
from enum import Enum

from pydantic import BaseModel


### State Schemas ###

class MatchedItem(TypedDict):
    base_name: str
    artifact_kind: str
    filename: str
    outputs: dict[str, Path]


class JudgeState(TypedDict, total=False):
    section: str
    artifact_kind: str
    compare_models: list[str]
    limit: int | None
    offset: int
    config_path: str
    report_path: str
    winner_json_path: str
    checkpoint_path: str
    selected_candidates: int
    skipped_same_file: int
    matched_items: list[MatchedItem]
    judgments: list[dict[str, Any]]
    report_markdown: str
    winner_payload: dict[str, Any]


class QuestionResult(BaseModel):
    answer: str
    evidence: str



class ResultGrader(str, Enum):
    EXCELLENT = "1. Excellent"
    VERY_GOOD = "2. Very Good"
    GOOD = "3. Good"
    BAD = "4. Bad"
    VERY_BAD = "5. Very Bad"




class JudgmentResult(BaseModel):
    filename: str
    section: str
    question_1: QuestionResult
    question_2: QuestionResult
    question_3: QuestionResult
    question_4: dict[str, ResultGrader]
    winner: str
    winner_reason: str
