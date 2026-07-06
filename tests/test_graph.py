"""
Unit tests for the LangGraph state machine and checkpointer.
"""

from __future__ import annotations

import pytest

from codesentinel.graph.checkpointer import (
    get_checkpointer,
    make_thread_config,
    reset_checkpointer,
)
from codesentinel.graph.state import AgentState


# ── Checkpointer tests ────────────────────────────────────────────────────────

class TestCheckpointer:
    def setup_method(self):
        reset_checkpointer()

    def test_get_checkpointer_returns_instance(self):
        from langgraph.checkpoint.memory import MemorySaver  # noqa: PLC0415
        cp = get_checkpointer()
        assert isinstance(cp, MemorySaver)

    def test_get_checkpointer_singleton(self):
        cp1 = get_checkpointer()
        cp2 = get_checkpointer()
        assert cp1 is cp2

    def test_reset_creates_new_instance(self):
        cp1 = get_checkpointer()
        reset_checkpointer()
        cp2 = get_checkpointer()
        assert cp1 is not cp2


class TestThreadConfig:
    def test_make_thread_config_returns_dict(self):
        config = make_thread_config()
        assert isinstance(config, dict)
        assert "configurable" in config
        assert "thread_id" in config["configurable"]

    def test_make_thread_config_uses_provided_id(self):
        config = make_thread_config("my-thread-123")
        assert config["configurable"]["thread_id"] == "my-thread-123"

    def test_make_thread_config_auto_generates_unique_ids(self):
        id1 = make_thread_config()["configurable"]["thread_id"]
        id2 = make_thread_config()["configurable"]["thread_id"]
        assert id1 != id2


# ── State validation tests ────────────────────────────────────────────────────

class TestAgentStateDefaults:
    def test_minimal_valid_state(self):
        """AgentState TypedDict should accept partial initialization (total=False)."""
        state: AgentState = {
            "repo_url": "https://github.com/test/repo",
        }
        assert state["repo_url"] == "https://github.com/test/repo"

    def test_full_state_construction(self):
        state: AgentState = {
            "repo_url": "https://github.com/test/repo",
            "repo_local_path": "/tmp/repo",
            "repo_metadata": {"name": "test"},
            "file_tree": [{"path": "main.py", "language": "Python"}],
            "task_graph": [],
            "current_task_index": 0,
            "detected_bugs": [],
            "proposed_fixes": [],
            "generated_tests": [],
            "critic_scores": [],
            "retry_count": 0,
            "low_confidence_flag": False,
            "pr_url": None,
            "error": None,
            "messages": [],
            "agent_timings": {},
        }
        assert state["retry_count"] == 0
        assert state["pr_url"] is None
        assert isinstance(state["file_tree"], list)

    def test_state_bug_list_manipulation(self):
        state: AgentState = {"detected_bugs": []}
        state["detected_bugs"].append({
            "bug_id": "bug_0",
            "file_path": "auth.py",
            "line_start": 10,
            "bug_type": "security",
            "severity": "critical",
        })
        assert len(state["detected_bugs"]) == 1
        assert state["detected_bugs"][0]["bug_id"] == "bug_0"


# ── Prompt rendering tests ────────────────────────────────────────────────────

class TestPromptRendering:
    def test_planner_prompt_renders(self):
        from codesentinel.prompts.planner_prompt import planner_prompt  # noqa: PLC0415
        messages = planner_prompt.format_messages(
            repo_metadata="{}",
            file_tree_summary="main.py | Python | 1000B | 3.5",
            max_files=5,
        )
        assert len(messages) == 2
        # Human message should contain our variables
        human_text = messages[1].content
        assert "main.py" in human_text
        assert "5" in human_text

    def test_analyzer_prompt_renders(self):
        from codesentinel.prompts.analyzer_prompt import analyzer_prompt  # noqa: PLC0415
        messages = analyzer_prompt.format_messages(
            file_path="auth.py",
            file_content="def foo(): pass",
            function_names="foo",
            class_names="none",
            imports="none",
            retrieved_context="",
            file_slug="auth_py",
        )
        assert len(messages) == 2

    def test_critic_prompt_renders(self):
        from codesentinel.prompts.critic_prompt import critic_prompt  # noqa: PLC0415
        messages = critic_prompt.format_messages(
            bug_id="bug_0",
            bug_type="security",
            severity="critical",
            description="timing attack",
            problematic_code="a == b",
            reasoning="use compare_digest",
            unified_diff="--- a\n+++ b",
            patched_code="hmac.compare_digest(a, b)",
            test_code="def test_x(): pass",
            test_passed="True",
            test_output="1 passed",
            confidence_threshold=0.7,
        )
        assert len(messages) == 2


# ── Builder smoke test (no LLM) ───────────────────────────────────────────────

class TestGraphBuilder:
    def test_build_graph_returns_compiled(self):
        """Graph should compile without errors even without an LLM available."""
        from codesentinel.graph.builder import build_graph  # noqa: PLC0415
        graph = build_graph()
        assert graph is not None

    def test_get_graph_singleton(self):
        from codesentinel.graph.builder import get_graph  # noqa: PLC0415
        g1 = get_graph()
        g2 = get_graph()
        assert g1 is g2
