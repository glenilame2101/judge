from __future__ import annotations

from langgraph.graph import END, StateGraph

from .schemas import JudgeState
from .nodes import build_report, collect_matched_files, judge_files, write_report


def _build_graph():
    graph = StateGraph(JudgeState)
    graph.add_node("collect_matched_files", collect_matched_files)
    graph.add_node("judge_files", judge_files)
    graph.add_node("build_report", build_report)
    graph.add_node("write_report", write_report)

    graph.set_entry_point("collect_matched_files")
    graph.add_edge("collect_matched_files", "judge_files")
    graph.add_edge("judge_files", "build_report")
    graph.add_edge("build_report", "write_report")
    graph.add_edge("write_report", END)

    return graph.compile()


graph = _build_graph()


def run_judge_workflow(
    section: str = "class",
    artifact_kind: str = "reasoning",
    compare_models: list[str] | None = None,
    limit: int | None = None,
    offset: int = 0,
    config_path: str = "paths.yaml",
    report_path: str = "judge_output/judge_report.md",
    winner_json_path: str = "judge_output/judge_winners.json",
    checkpoint_path: str = "judge_output/judge_checkpoint.json",
) -> dict[str, object]:
    return graph.invoke(
        {
            "section": section,
            "artifact_kind": artifact_kind,
            "compare_models": compare_models or ["qwen", "lightrag"],
            "limit": limit,
            "offset": offset,
            "config_path": config_path,
            "report_path": report_path,
            "winner_json_path": winner_json_path,
            "checkpoint_path": checkpoint_path,
        }
    )
