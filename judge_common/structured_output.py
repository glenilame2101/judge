import json
import re
from typing import TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, ValidationError
from trustcall import create_extractor

SchemaT = TypeVar("SchemaT", bound=BaseModel)


def _extract_json_block(text: str) -> str:
    """Extract the first balanced JSON object that parses, handling optional ```json fences."""
    if not text:
        return ""

    def _try_parse(candidate: str) -> str | None:
        try:
            json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            return None
        return candidate

    # Try fenced code block first
    for match in re.finditer(r"```(?:json)?\s*\n?(.*?)```", text, re.DOTALL):
        candidate = match.group(1).strip()
        parsed = _try_parse(candidate)
        if parsed is not None:
            return parsed

    # Walk through every '{' and find the matching '}' with balanced braces;
    # return the first candidate that actually parses as JSON.
    for start in range(len(text)):
        if text[start] != "{":
            continue
        depth = 0
        in_string = False
        escape = False
        for end in range(start, len(text)):
            ch = text[end]
            if in_string:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start : end + 1].strip()
                    parsed = _try_parse(candidate)
                    if parsed is not None:
                        return parsed
                    break
    return text.strip()


def _prompt_based_extraction(
    *,
    llm,
    schema: type[SchemaT],
    messages: list[BaseMessage | tuple[str, str]],
) -> SchemaT:
    """Default extraction: ask the LLM for JSON, then parse with pydantic."""
    response = llm.invoke(messages)
    raw = response.content if hasattr(response, "content") else str(response)
    json_str = _extract_json_block(raw)
    try:
        data = json.loads(json_str)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM response is not valid JSON. Raw output:\n{raw[:500]}"
        ) from exc
    return schema.model_validate(data)


def _trustcall_extraction(
    *,
    llm,
    schema: type[SchemaT],
    messages: list[BaseMessage | tuple[str, str]],
) -> SchemaT:
    """Fallback: use trustcall's tool-calling extractor when prompt-based parsing fails."""
    extractor = create_extractor(
        llm,
        tools=[schema],
        tool_choice=getattr(schema, "name", schema.__name__),
    )
    try:
        result = extractor.invoke({"messages": messages})
    except Exception as error:
        message = str(error).lower()
        if "tool-call-parser" in message or "enable-auto-tool-choice" in message:
            raise RuntimeError(
                "trustcall requires a backend that supports OpenAI tool calling "
                "(tool-call-parser / enable-auto-tool-choice)."
            ) from error
        raise
    responses = result.get("responses", [])
    if not responses:
        raise RuntimeError("trustcall returned no structured responses")
    parsed = responses[0]
    if not isinstance(parsed, schema):
        raise TypeError(
            f"Expected response type {schema.__name__}, got {type(parsed).__name__}"
        )
    return parsed


def extract_structured(
    *,
    llm,
    schema: type[SchemaT],
    messages: list[BaseMessage | tuple[str, str]],
) -> SchemaT:
    """Default: prompt-based JSON extraction. Falls back to trustcall on failure."""
    try:
        return _prompt_based_extraction(llm=llm, schema=schema, messages=messages)
    except (ValueError, json.JSONDecodeError, ValidationError) as primary_error:
        print(
            "[structured_output] Prompt-based JSON extraction failed "
            f"({type(primary_error).__name__}: {primary_error}); "
            "retrying with trustcall tool-calling extractor.",
            flush=True,
        )
        try:
            return _trustcall_extraction(llm=llm, schema=schema, messages=messages)
        except Exception as fallback_error:
            raise RuntimeError(
                "Both prompt-based JSON extraction and trustcall failed. "
                f"Primary: {primary_error!r}; Fallback: {fallback_error!r}"
            ) from fallback_error
