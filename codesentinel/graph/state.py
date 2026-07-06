"""
LangGraph shared state definition for the CodeSentinel multi-agent pipeline.

AgentState is the single source of truth that every agent node reads from
and writes to.  All fields are optional-friendly so the graph can start
with only repo_url populated and fill the rest incrementally.
"""

from __future__ import annotations

from typing import Any, Optional
from typing_extensions import TypedDict


class AgentState(TypedDict, total=False):
    """Shared mutable state threaded through every node in the LangGraph."""

    # ── Input ─────────────────────────────────────────────────────────────────
    repo_url: str
    """Public or private GitHub URL of the repository to review."""

    repo_local_path: str
    """Absolute path where the repo has been cloned on disk."""

    # ── Repository metadata ───────────────────────────────────────────────────
    repo_metadata: dict[str, Any]
    """
    Populated by GitHubTool.get_repo_metadata().
    Keys: name, description, stars, language, topics, default_branch.
    """

    file_tree: list[dict[str, Any]]
    """
    List of analysable source files.
    Each entry: {path, language, size, ast_nodes, complexity_score}.
    """

    # ── Planner output ────────────────────────────────────────────────────────
    task_graph: list[dict[str, Any]]
    """
    Ordered work-list produced by PlannerAgent.
    Each entry: {file_path, priority, reason, estimated_bugs, complexity_score}.
    """

    current_task_index: int
    """Index into task_graph indicating which file is being processed."""

    # ── Analysis output ───────────────────────────────────────────────────────
    detected_bugs: list[dict[str, Any]]
    """
    Bugs identified by CodeAnalyzerAgent.
    Each entry: {bug_id, file_path, line_start, line_end, bug_type, severity,
                 description, problematic_code, suggested_fix_hint}.
    """

    # ── Fix output ────────────────────────────────────────────────────────────
    proposed_fixes: list[dict[str, Any]]
    """
    Fixes proposed by FixGeneratorAgent.
    Each entry: {bug_id, original_code, patched_code, unified_diff,
                 reasoning, confidence_hint}.
    """

    # ── Test output ───────────────────────────────────────────────────────────
    generated_tests: list[dict[str, Any]]
    """
    Tests written by TestWriterAgent.
    Each entry: {fix_id, test_code, language, file_path, passed, test_output}.
    """

    # ── Critic output ─────────────────────────────────────────────────────────
    critic_scores: list[dict[str, Any]]
    """
    Structured scores produced by CriticAgent.
    Each entry: {fix_id, correctness, safety, style, test_quality,
                 overall_score, feedback, passed}.
    """

    # ── Control flow ─────────────────────────────────────────────────────────
    retry_count: int
    """Number of fix-regeneration cycles attempted so far."""

    low_confidence_flag: bool
    """Set True when MAX_RETRIES is exhausted but fixes still below threshold."""

    # ── Output ────────────────────────────────────────────────────────────────
    pr_url: Optional[str]
    """URL of the GitHub PR created by PRCreator (None until PR is open)."""

    error: Optional[str]
    """Non-fatal error message surfaced to the caller; does not halt the graph."""

    # ── Tracing ───────────────────────────────────────────────────────────────
    messages: list[Any]
    """LangChain message history accumulated across agent calls for tracing."""

    agent_timings: dict[str, float]
    """Wall-clock duration (seconds) for each agent node, keyed by agent name."""
