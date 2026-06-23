BASE_SYSTEM_PROMPT = """
You are an impartial LLM judge.
Your task is to compare markdown outputs from multiple models for the same filename.

Evaluate strictly using the questions provided.
Be precise, concise, and avoid speculation.
Always return valid JSON only.
""".strip()


QUESTION_1 = "Do the outputs say the same thing or conflict?"
QUESTION_2 = "What critical gaps exist across outputs (what one mentions and others miss)?"
QUESTION_3 = "Which claims are unsupported by source and look like model inference/hallucination?"
QUESTION_4 = (
    "Grade the overall quality of each model output based on two specific criteria: "
    "1) It reads like a clear, professional technical specification rather than raw code. "
    "2) The proposed logic makes practical sense in a logistics engineering context. "
    'Return one exact value per model using the model name as the key. '
    'Allowed values: "1. Excellent", "2. Very Good", "3. Good", "4. Bad", "5. Very Bad".'
)


def build_user_prompt(filename: str, section: str, model_outputs: dict[str, str]) -> str:
    model_names = list(model_outputs)
    winner_choices = "|".join(model_names + ["tie"])
    q4_schema_entries = ", ".join(
        [
            f'"{model_name}": "1. Excellent|2. Very Good|3. Good|4. Bad|5. Very Bad"'
            for model_name in model_names
        ]
    )
    output_blocks = "\n\n".join(
        [f"--- {model_name.upper()} OUTPUT ---\n{text}" for model_name, text in model_outputs.items()]
    )

    return f"""
Compare the following model outputs.

Section: {section}
Filename: {filename}
Models: {", ".join(model_names)}

Questions to evaluate:
1) {QUESTION_1}
2) {QUESTION_2}
3) {QUESTION_3}
4) {QUESTION_4}
Return STRICT JSON with this schema:
{{
  "filename": "{filename}",
  "section": "{section}",
  "question_1": {{"answer": "...", "evidence": "..."}},
  "question_2": {{"answer": "...", "evidence": "..."}},
  "question_3": {{"answer": "...", "evidence": "..."}},
  "question_4": {{{q4_schema_entries}}},
  "winner": "{winner_choices}",
  "winner_reason": "..."
}}

{output_blocks}
""".strip()
