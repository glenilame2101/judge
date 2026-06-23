from __future__ import annotations


BASE_SYSTEM_PROMPT_ER = """
You are an impartial LLM judge.
Your task is to compare Knowledge Graph extraction outputs from multiple models
for the same source-text chunk. Each output is a sequence of
`entity<|#|>name<|#|>type<|#|>description` lines followed by
`relation<|#|>source<|#|>target<|#|>keywords<|#|>description` lines and a
final `<|COMPLETE|>` sentinel.

The source text below is the VERBATIM chunk the models received during their
extraction step (fetched from the project's canonical chunk store, not from
the model's own record). Use it as the single source of truth when grading
hallucinations.

Evaluate strictly using the questions provided.
Always ground claims in the source text below; never invent facts.
Always return valid JSON only.

Decision rules:
- The "winner" field MUST agree with your question_4 grades. The model with
  the LOWEST (best) numeric grade wins. If two or more models share the best
  grade, set "winner" to "tie".
- "winner_reason" MUST justify the chosen winner and reference the question_4
  grades. Never write a winner_reason that contradicts the grades or the
  declared winner.
""".strip()


ER_QUESTION_1 = (
    "Do the two outputs identify the same set of entities and relations, "
    "or do they disagree on what entities/relations exist in the source text?"
)


ER_QUESTION_2 = (
    "What critical entities or relations does one model extract that the other misses? "
    "Focus on items that would matter for a downstream knowledge graph "
    "(e.g. named resources, IDs, causal links, root causes, resolutions, tickets)."
)


ER_QUESTION_3 = (
    "For each output, list: "
    "(a) hallucinated entities or relations not actually present in the source text below; "
    "(b) wrong entity_type values (must be one of the allowed enum); "
    "(c) malformed lines, wrong field order, missing <|COMPLETE|>, duplicated entities, "
    "or dangling relations whose target entity was never extracted."
)


ER_QUESTION_4 = (
    "Grade the overall quality of each model output on three criteria: "
    "(1) strict adherence to the entity/relation line format and the <|COMPLETE|> sentinel; "
    "(2) entity precision (no hallucinations) and recall (no important misses); "
    "(3) relation precision/recall, including binary decomposition and consistency of entity_name references. "
    'Return one exact value per model using the model name as the key. '
    'Allowed values: "1. Excellent", "2. Very Good", "3. Good", "4. Bad", "5. Very Bad".'
)


ENTITY_TYPE_ENUM = [
    "Account", "Site", "Project", "System", "Subsystem", "Equipment", "Device",
    "Location", "Process", "MaterialFlow", "LoadUnit", "OrderOrTask", "DataObject",
    "Interface", "Configuration", "Version", "Ticket", "WorkItem", "Requirement",
    "Document", "Symptom", "AlarmOrError", "FailureMode", "RootCause", "Resolution",
    "TeamOrPerson", "Other",
]


def build_er_user_prompt(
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
    model_names = list(model_extractions)
    winner_choices = "|".join(model_names + ["tie"])
    q4_schema_entries = ", ".join(
        [
            f'"{model_name}": "1. Excellent|2. Very Good|3. Good|4. Bad|5. Very Bad"'
            for model_name in model_names
        ]
    )

    parts: list[str] = []
    parts.append(f"Compare model extractions for chunk_id={chunk_id}.")
    parts.append("")
    parts.append(f"Allowed entity_type values: [{', '.join(ENTITY_TYPE_ENUM)}]")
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

    parts.append("Questions to evaluate:")
    parts.append(f"1) {ER_QUESTION_1}")
    parts.append(f"2) {ER_QUESTION_2}")
    parts.append(f"3) {ER_QUESTION_3}")
    parts.append(f"4) {ER_QUESTION_4}")
    parts.append("")
    parts.append("Return STRICT JSON with this schema:")
    parts.append("{")
    parts.append(f'  "chunk_id": "{chunk_id}",')
    parts.append('  "question_1": {"answer": "...", "evidence": "..."},')
    parts.append('  "question_2": {"answer": "...", "evidence": "..."},')
    parts.append('  "question_3": {"answer": "...", "evidence": "..."},')
    parts.append(f'  "question_4": {{{q4_schema_entries}}},')
    parts.append(f'  "winner": "{winner_choices}",')
    parts.append('  "winner_reason": "..."')
    parts.append("}")
    parts.append("")

    for model_name, extraction in model_extractions.items():
        parts.append(f"--- {model_name.upper()} EXTRACTION ---")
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
