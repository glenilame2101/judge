from __future__ import annotations


BASE_SYSTEM_PROMPT_ENTITY_EXTRACTION = """
You are an impartial LLM judge.

You are evaluating ENTITY EXTRACTION performed on source-text chunks. Each model
was given a chunk of source text and asked to extract entities and relationships
from it. You are comparing the RAW RESPONSE that each model produced for the SAME
chunk — this is the verbatim model output, not a post-processed or validated result.

The source text below is the VERBATIM chunk the models received during their
extraction step (fetched from the database). Use it as the single source of truth
when judging which raw response is more accurate, more complete, and free of
hallucinations.

Judge the raw responses on:
- Entity precision (no hallucinated entities) and recall (no important misses)
- Relationship accuracy and correct source/target entity references
- Correct entity-type and relationship-type labelling
- Structural validity and usefulness for downstream RAG retrieval

You MUST return exactly one of two outcomes:
- A clear winner and loser — one model's raw response is better than the other's, or
- A tie — only when the two raw responses are genuinely of equal quality.

Decision rules:
- "winner" is the label of the better model, or "tie".
- "loser" is the label of the worse model, or "tie" when the result is a tie.
- "winner" and "loser" must never be the same model. If it is not a tie, they must
  be two different model labels.
- "reasoning" is REQUIRED. It must explain BOTH what makes the winner better AND
  what makes the loser worse, grounded in the source text. Never leave it empty.
- Always ground every claim in the source text; never invent facts.
- Return valid JSON only.
""".strip()


VALID_ENTITY_TYPES = [
    "Person", "Organization", "Location", "Date", "Time", "Money", "Percent",
    "Quantity", "Product", "Event", "Document", "Concept", "Technology",
    "Process", "System", "Equipment", "Material", "Role", "Skill", "Task",
    "Metric", "Requirement", "Constraint", "Risk", "Opportunity", "Decision",
    "Action", "Outcome", "Cause", "Effect", "Problem", "Solution", "Other",
]


def build_entity_extraction_user_prompt(
    *,
    chunk_id: str,
    source_text: str,
    model_extractions: dict[str, str],
    include_source_text: bool = True,
    include_prompts: bool = False,
    model_prompts: dict[str, dict[str, str]] | None = None,
    source_origin: str | None = None,
    source_table: str | None = None,
) -> str:
    """Build the judge's user prompt for one chunk.

    ``model_extractions`` maps each model label to its verbatim raw response.
    """
    model_names = list(model_extractions)
    winner_choices = "|".join(model_names + ["tie"])
    loser_choices = "|".join(model_names + ["tie"])

    parts: list[str] = []
    parts.append(f"Compare the raw entity-extraction responses for chunk_id={chunk_id}.")
    parts.append("")
    parts.append(f"Valid entity types: [{', '.join(VALID_ENTITY_TYPES)}]")
    parts.append("")

    if include_source_text and source_text:
        char_count = len(source_text)
        if source_origin == "postgres" and source_table:
            header = f"Source text (Postgres-grounded, verbatim chunk from {source_table}, {char_count} chars):"
        elif source_origin == "missing_in_pg":
            header = (
                f"Source text (Postgres lookup failed for this chunk_id, "
                f"falling back to embedded text, {char_count} chars):"
            )
        elif source_origin:
            header = f"Source text (origin={source_origin}, {char_count} chars):"
        else:
            header = f"Source text ({char_count} chars):"
        parts.append(header)
        parts.append("---SOURCE---")
        parts.append(source_text)
        parts.append("---END SOURCE---")
        parts.append("")

    parts.append(
        "Decide which model produced the better raw extraction response for this "
        "chunk. Pick a winner and a loser, or declare a tie. Always explain your "
        "reasoning: what makes the winner better and what makes the loser worse."
    )
    parts.append("")
    parts.append("Return STRICT JSON with this schema:")
    parts.append("{")
    parts.append(f'  "chunk_id": "{chunk_id}",')
    parts.append(f'  "winner": "{winner_choices}",')
    parts.append(f'  "loser": "{loser_choices}",')
    parts.append('  "reasoning": "..."')
    parts.append("}")
    parts.append("")

    for model_name, extraction in model_extractions.items():
        parts.append(f"--- {model_name.upper()} RAW RESPONSE ---")
        parts.append(extraction)
        parts.append("")

        if include_prompts and model_prompts and model_name in model_prompts:
            prompts = model_prompts[model_name]
            parts.append(f"--- {model_name.upper()} SYSTEM PROMPT ---")
            parts.append(prompts.get("system_prompt", ""))
            parts.append("")
            parts.append(f"--- {model_name.upper()} USER PROMPT ---")
            parts.append(prompts.get("user_prompt", ""))
            parts.append("")

    return "\n".join(parts).strip()
