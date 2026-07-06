"""
LangGraph StateGraph builder for the CodeSentinel multi-agent pipeline.

Topology
--------
START → planner → code_analyzer → fix_generator → test_writer → critic
                                        ↑                           |
                                        └── (retry if below thresh) ┘
                                                                    ↓
                                                              pr_creator → END
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import StateGraph, START, END
from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.graph.checkpointer import get_checkpointer

# Agent imports (lazy to avoid circular import issues at module load time)
from codesentinel.agents.planner import PlannerAgent
from codesentinel.agents.code_analyzer import CodeAnalyzerAgent
from codesentinel.agents.fix_generator import FixGeneratorAgent
from codesentinel.agents.test_writer import TestWriterAgent
from codesentinel.agents.critic import CriticAgent
from codesentinel.tools.pr_creator import PRCreator
from codesentinel.tools.github_tool import GitHubTool


# ── Node wrapper that initialises repo before planning ────────────────────────

def _planner_node(state: AgentState) -> AgentState:
    """Clone repo, build file tree, then run PlannerAgent."""
    github_tool = GitHubTool()

    # Clone / update repo if not already done
    if not state.get("repo_local_path"):
        from pathlib import Path  # noqa: PLC0415
        try:
            local_path = github_tool.clone_repo(state["repo_url"])
            state["repo_local_path"] = str(local_path)
        except Exception as exc:
            logger.error("[planner_node] Clone failed: {}", exc)
            state["error"] = f"Clone failed: {exc}"
            state["task_graph"] = []
            state["current_task_index"] = 0
            return state

    # Fetch metadata + file tree
    if not state.get("repo_metadata"):
        state["repo_metadata"] = github_tool.get_repo_metadata(state["repo_url"])

    if not state.get("file_tree"):
        state["file_tree"] = github_tool.get_file_tree(state["repo_local_path"])

    # Initialise mutable counters if missing
    state.setdefault("retry_count", 0)
    state.setdefault("messages", [])
    state.setdefault("agent_timings", {})

    return PlannerAgent().run(state)


def _build_retriever(state: AgentState):
    """Build or load the FAISS+BM25 index and return a HybridRetriever."""
    from codesentinel.retrieval.indexer import get_or_build_index  # noqa: PLC0415
    from codesentinel.retrieval.retriever import HybridRetriever  # noqa: PLC0415

    try:
        index = get_or_build_index(state.get("repo_local_path"))
        return HybridRetriever(index, settings.EMBEDDING_MODEL)
    except Exception as exc:
        logger.warning("[builder] Could not build retriever ({}); continuing without RAG.", exc)
        return None


def _code_analyzer_node(state: AgentState) -> AgentState:
    retriever = _build_retriever(state)
    return CodeAnalyzerAgent(retriever=retriever).run(state)


def _fix_generator_node(state: AgentState) -> AgentState:
    retriever = _build_retriever(state)
    return FixGeneratorAgent(retriever=retriever).run(state)


def _test_writer_node(state: AgentState) -> AgentState:
    return TestWriterAgent().run(state)


def _critic_node(state: AgentState) -> AgentState:
    return CriticAgent().run(state)


def _pr_creator_node(state: AgentState) -> AgentState:
    return PRCreator().run(state)


# ── Conditional edge logic ────────────────────────────────────────────────────

def _should_retry_or_publish(state: AgentState) -> str:
    """
    After the critic runs, decide next step:

    - All fixes passed → go to pr_creator
    - Some failed AND retry_count < MAX_RETRIES → increment retry_count, re-run fix_generator
    - Retries exhausted → set low_confidence_flag, go to pr_creator
    """
    scores = state.get("critic_scores", [])
    retry_count = state.get("retry_count", 0)
    threshold = settings.CONFIDENCE_THRESHOLD

    all_passed = all(s.get("overall_score", 0) >= threshold for s in scores)

    if all_passed or not scores:
        logger.info("[graph] All fixes passed critic — proceeding to PR creation.")
        return "pr_creator"

    if retry_count < settings.MAX_RETRIES:
        new_retry = retry_count + 1
        state["retry_count"] = new_retry
        logger.info(
            "[graph] {} fix(es) below threshold — retrying (attempt {}/{})",
            sum(1 for s in scores if s.get("overall_score", 0) < threshold),
            new_retry,
            settings.MAX_RETRIES,
        )
        return "fix_generator"

    # Retries exhausted
    logger.warning("[graph] MAX_RETRIES reached — forcing PR with low_confidence_flag.")
    state["low_confidence_flag"] = True
    return "pr_creator"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    """
    Assemble and compile the CodeSentinel StateGraph.

    Returns:
        A compiled LangGraph application ready to invoke with an AgentState.
    """
    graph = StateGraph(AgentState)

    # Register nodes
    graph.add_node("planner", _planner_node)
    graph.add_node("code_analyzer", _code_analyzer_node)
    graph.add_node("fix_generator", _fix_generator_node)
    graph.add_node("test_writer", _test_writer_node)
    graph.add_node("critic", _critic_node)
    graph.add_node("pr_creator", _pr_creator_node)

    # Linear edges
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "code_analyzer")
    graph.add_edge("code_analyzer", "fix_generator")
    graph.add_edge("fix_generator", "test_writer")
    graph.add_edge("test_writer", "critic")

    # Conditional edge from critic
    graph.add_conditional_edges(
        "critic",
        _should_retry_or_publish,
        {
            "fix_generator": "fix_generator",
            "pr_creator": "pr_creator",
        },
    )

    graph.add_edge("pr_creator", END)

    checkpointer = get_checkpointer()
    compiled = graph.compile(checkpointer=checkpointer)
    logger.info("[graph] StateGraph compiled successfully.")
    return compiled


# Module-level compiled graph (lazy)
_compiled_graph = None


def get_graph():
    """Return the module-level compiled graph singleton."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph
