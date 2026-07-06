"""
PlannerAgent — analyses the repository file tree and selects the top N files
for deep review, ordered by estimated bug probability.
"""

from __future__ import annotations

import time
from typing import Any

from langchain_core.output_parsers import JsonOutputParser
from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.prompts.planner_prompt import planner_prompt
from codesentinel.retrieval.parser import parse_file, detect_language


def _build_llm():
    """Instantiate the configured LLM (Ollama preferred, OpenAI fallback)."""
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    from langchain_ollama import ChatOllama  # noqa: PLC0415
    return ChatOllama(model=settings.LLM_MODEL, temperature=0.1, base_url=settings.OLLAMA_BASE_URL)


def _compute_complexity(file_info: dict[str, Any], repo_path: str) -> float:
    """
    Proxy for cyclomatic complexity: counts AST nodes in the file.
    Returns a float score in [0, 10].
    """
    from pathlib import Path
    try:
        abs_path = Path(repo_path) / file_info["path"]
        chunks = parse_file(abs_path, repo_root=repo_path)
        if not chunks:
            return 1.0
        total_lines = sum(c.end_line - c.start_line for c in chunks)
        num_functions = sum(1 for c in chunks if c.chunk_type == "function")
        # Simple proxy: normalise to 0-10 range
        raw = (total_lines / 50.0) + (num_functions * 0.5)
        return min(raw, 10.0)
    except Exception:
        return 1.0


def _format_file_tree_summary(file_tree: list[dict[str, Any]]) -> str:
    lines = []
    for f in file_tree[:100]:  # limit to avoid token overflow
        lines.append(
            f"{f['path']} | {f['language']} | {f['size']}B | {f.get('complexity_score', 0.0):.1f}"
        )
    return "\n".join(lines)


class PlannerAgent:
    """
    Analyses file_tree metadata and LLM reasoning to prioritise files for review.
    Stores the ordered work-list in state.task_graph.
    """

    def __init__(self) -> None:
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    def run(self, state: AgentState) -> AgentState:
        """
        Main entry point called by the LangGraph node.

        Reads: state.file_tree, state.repo_metadata, state.repo_local_path
        Writes: state.task_graph, state.agent_timings["planner"]
        """
        start = time.monotonic()
        logger.info("[PlannerAgent] Starting. Files to evaluate: {}", len(state.get("file_tree", [])))

        file_tree = state.get("file_tree", [])
        repo_metadata = state.get("repo_metadata", {})
        repo_local_path = state.get("repo_local_path", "")

        if not file_tree:
            logger.warning("[PlannerAgent] Empty file tree — skipping planning.")
            state["task_graph"] = []
            state["current_task_index"] = 0
            return state

        # Enrich file tree with complexity scores
        logger.info("[PlannerAgent] Computing complexity scores...")
        enriched_tree = []
        for f in file_tree:
            score = _compute_complexity(f, repo_local_path)
            enriched = dict(f)
            enriched["complexity_score"] = score
            enriched_tree.append(enriched)

        # Skip test files, migrations, and __init__.py
        SKIP_PATTERNS = {"test_", "_test.", "migration", "migrations/", "__init__"}
        filtered_tree = [
            f for f in enriched_tree
            if not any(pat in f["path"].lower() for pat in SKIP_PATTERNS)
        ]
        logger.info("[PlannerAgent] {} files after filtering test/migration files.", len(filtered_tree))

        max_files = settings.MAX_FILES_TO_REVIEW
        tree_summary = _format_file_tree_summary(filtered_tree)
        repo_meta_str = str(repo_metadata)

        try:
            llm = self._get_llm()
            chain = planner_prompt | llm | JsonOutputParser()
            raw_result = chain.invoke({
                "repo_metadata": repo_meta_str,
                "file_tree_summary": tree_summary,
                "max_files": max_files,
            })

            # raw_result should be a list of dicts
            if isinstance(raw_result, list):
                task_graph = raw_result
            elif isinstance(raw_result, dict) and "files" in raw_result:
                task_graph = raw_result["files"]
            else:
                task_graph = []

            # Sort by priority descending and take top N
            task_graph.sort(key=lambda x: x.get("priority", 0), reverse=True)
            task_graph = task_graph[:max_files]

            # Back-fill complexity_score from our computed values if LLM didn't set it
            path_to_complexity = {f["path"]: f["complexity_score"] for f in enriched_tree}
            for task in task_graph:
                if "complexity_score" not in task or task["complexity_score"] == 0:
                    task["complexity_score"] = path_to_complexity.get(task.get("file_path", ""), 0.0)

            logger.info(
                "[PlannerAgent] Selected {} files for review: {}",
                len(task_graph),
                [t.get("file_path") for t in task_graph],
            )
            state["task_graph"] = task_graph

        except Exception as exc:
            logger.error("[PlannerAgent] LLM call failed: {}", exc)
            # Fallback: sort by complexity score and take top N
            filtered_tree.sort(key=lambda x: x.get("complexity_score", 0), reverse=True)
            state["task_graph"] = [
                {
                    "file_path": f["path"],
                    "priority": 5,
                    "reason": "Fallback selection by complexity score",
                    "estimated_bugs": 1,
                    "complexity_score": f.get("complexity_score", 0),
                }
                for f in filtered_tree[:max_files]
            ]
            state["error"] = str(exc)

        state["current_task_index"] = 0
        duration = time.monotonic() - start
        timings = state.get("agent_timings", {})
        timings["planner"] = duration
        state["agent_timings"] = timings
        logger.info("[PlannerAgent] Done in {:.2f}s", duration)
        return state
