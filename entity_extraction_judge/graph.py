from __future__ import annotations

from langgraph.graph import END, StateGraph

from .nodes import (
    build_entity_extraction_report,
    collect_entity_extraction_chunks,
    judge_entity_extraction_chunks,
    write_entity_extraction_report,
)
from .schemas import EntityExtractionJudgeState


def _build_entity_extraction_graph():
    graph = StateGraph(EntityExtractionJudgeState)
    graph.add_node("collect_entity_extraction_chunks", collect_entity_extraction_chunks)
    graph.add_node("judge_entity_extraction_chunks", judge_entity_extraction_chunks)
    graph.add_node("build_entity_extraction_report", build_entity_extraction_report)
    graph.add_node("write_entity_extraction_report", write_entity_extraction_report)

    graph.set_entry_point("collect_entity_extraction_chunks")
    graph.add_edge("collect_entity_extraction_chunks", "judge_entity_extraction_chunks")
    graph.add_edge("judge_entity_extraction_chunks", "build_entity_extraction_report")
    graph.add_edge("build_entity_extraction_report", "write_entity_extraction_report")
    graph.add_edge("write_entity_extraction_report", END)

    return graph.compile()


entity_extraction_graph = _build_entity_extraction_graph()


def run_entity_extraction_judge_workflow(
    models: list[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    config_path: str = "er_paths.yaml",
    report_path: str = "ee_output/ee_report.md",
    winner_json_path: str = "ee_output/ee_winners.json",
    checkpoint_path: str = "ee_output/ee_checkpoint.json",
    include_source_text: bool = True,
    source_excerpt_chars: int = 0,
    include_prompts: bool = False,
    use_pg_chunks: bool = True,
) -> dict[str, object]:
    return entity_extraction_graph.invoke(
        {
            "models": models or ["agents_k1_fp8_extraction", "qwen35_extraction"],
            "limit": limit,
            "offset": offset,
            "config_path": config_path,
            "report_path": report_path,
            "winner_json_path": winner_json_path,
            "checkpoint_path": checkpoint_path,
            "include_source_text": include_source_text,
            "source_excerpt_chars": source_excerpt_chars,
            "include_prompts": include_prompts,
            "use_pg_chunks": use_pg_chunks,
        }
    )
