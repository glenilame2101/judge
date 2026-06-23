from __future__ import annotations

from langgraph.graph import END, StateGraph

from .nodes import (
    build_er_report,
    collect_er_chunks,
    judge_er_chunks,
    write_er_report,
)
from .schemas import ERJudgeState


def _build_er_graph():
    graph = StateGraph(ERJudgeState)
    graph.add_node("collect_er_chunks", collect_er_chunks)
    graph.add_node("judge_er_chunks", judge_er_chunks)
    graph.add_node("build_er_report", build_er_report)
    graph.add_node("write_er_report", write_er_report)

    graph.set_entry_point("collect_er_chunks")
    graph.add_edge("collect_er_chunks", "judge_er_chunks")
    graph.add_edge("judge_er_chunks", "build_er_report")
    graph.add_edge("build_er_report", "write_er_report")
    graph.add_edge("write_er_report", END)

    return graph.compile()


er_graph = _build_er_graph()


def run_er_judge_workflow(
    models: list[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    config_path: str = "er_paths.yaml",
    report_path: str = "er_output/er_report.md",
    winner_json_path: str = "er_output/er_winners.json",
    checkpoint_path: str = "er_output/er_checkpoint.json",
    include_source_text: bool = True,
    source_excerpt_chars: int = 0,
    include_prompts: bool = False,
    use_pg_chunks: bool = True,
) -> dict[str, object]:
    return er_graph.invoke(
        {
            "models": models or ["qwen3.5", "minimax M3"],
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
