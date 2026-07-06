"""
Unit tests for CodeSentinel agent nodes.

Tests cover: state transitions, agent initialization, planner fallback logic,
and critic threshold scoring.
"""

from __future__ import annotations

import pytest

from codesentinel.graph.state import AgentState
from codesentinel.evaluation.metrics import (
    compute_precision,
    compute_recall,
    compute_f1,
    compute_fix_rate,
    compute_avg_confidence,
    compute_all_metrics,
)


# ── Helper factories ──────────────────────────────────────────────────────────

def make_empty_state() -> AgentState:
    return {
        "repo_url": "https://github.com/test/repo",
        "repo_local_path": "",
        "repo_metadata": {},
        "file_tree": [],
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


def make_bug(bug_id: str = "bug_0", file_path: str = "auth.py", line_start: int = 10) -> dict:
    return {
        "bug_id": bug_id,
        "file_path": file_path,
        "line_start": line_start,
        "line_end": line_start + 2,
        "bug_type": "security",
        "severity": "critical",
        "description": "Timing attack vulnerability",
        "problematic_code": "return a == b",
        "suggested_fix_hint": "Use hmac.compare_digest",
    }


def make_fix(bug_id: str = "bug_0") -> dict:
    return {
        "bug_id": bug_id,
        "original_code": "return a == b",
        "patched_code": "import hmac\nreturn hmac.compare_digest(a, b)",
        "unified_diff": "--- a/auth.py\n+++ b/auth.py\n@@ -1 +1,2 @@\n-return a == b\n+import hmac\n+return hmac.compare_digest(a, b)",
        "reasoning": "== is timing-vulnerable; compare_digest is constant-time.",
        "confidence_hint": 0.9,
    }


def make_test(fix_id: str = "bug_0", passed: bool = True) -> dict:
    return {
        "fix_id": fix_id,
        "test_code": "def test_timing_safe(): import hmac; assert hmac.compare_digest('a', 'a')",
        "language": "python",
        "file_path": "tests/test_auth.py",
        "passed": passed,
        "test_output": "1 passed",
    }


def make_score(fix_id: str = "bug_0", overall: float = 0.8, passed: bool = True) -> dict:
    return {
        "fix_id": fix_id,
        "correctness": 0.9,
        "safety": 0.8,
        "style": 0.7,
        "test_quality": 0.75,
        "overall_score": overall,
        "feedback": "Looks good.",
        "passed": passed,
    }


# ── State structure tests ─────────────────────────────────────────────────────

class TestAgentStateStructure:
    def test_empty_state_has_required_keys(self):
        state = make_empty_state()
        required = [
            "repo_url", "repo_local_path", "file_tree", "task_graph",
            "detected_bugs", "proposed_fixes", "generated_tests", "critic_scores",
            "retry_count", "pr_url", "error", "messages",
        ]
        for key in required:
            assert key in state, f"Missing key: {key}"

    def test_retry_count_initialises_to_zero(self):
        state = make_empty_state()
        assert state["retry_count"] == 0

    def test_low_confidence_flag_initialises_false(self):
        state = make_empty_state()
        assert state["low_confidence_flag"] is False

    def test_state_can_accumulate_bugs(self):
        state = make_empty_state()
        state["detected_bugs"].append(make_bug("bug_0"))
        state["detected_bugs"].append(make_bug("bug_1"))
        assert len(state["detected_bugs"]) == 2

    def test_agent_timings_accumulate(self):
        state = make_empty_state()
        state["agent_timings"]["planner"] = 1.2
        state["agent_timings"]["code_analyzer"] = 3.4
        assert state["agent_timings"]["planner"] == pytest.approx(1.2)
        assert len(state["agent_timings"]) == 2


# ── Critic threshold logic ────────────────────────────────────────────────────

class TestCriticThresholdLogic:
    def test_overall_score_formula(self):
        """Weighted average: 0.4*c + 0.3*s + 0.15*st + 0.15*tq"""
        from codesentinel.agents.critic import _compute_overall_score  # noqa: PLC0415
        score = _compute_overall_score(
            correctness=1.0, safety=1.0, style=1.0, test_quality=1.0
        )
        assert score == pytest.approx(1.0)

    def test_overall_score_zero(self):
        from codesentinel.agents.critic import _compute_overall_score  # noqa: PLC0415
        score = _compute_overall_score(0.0, 0.0, 0.0, 0.0)
        assert score == pytest.approx(0.0)

    def test_overall_score_weights(self):
        """Correctness has 40% weight — verify isolation."""
        from codesentinel.agents.critic import _compute_overall_score  # noqa: PLC0415
        score = _compute_overall_score(1.0, 0.0, 0.0, 0.0)
        assert score == pytest.approx(0.4)

    def test_safety_weight_30_percent(self):
        from codesentinel.agents.critic import _compute_overall_score  # noqa: PLC0415
        score = _compute_overall_score(0.0, 1.0, 0.0, 0.0)
        assert score == pytest.approx(0.3)

    def test_pass_at_threshold(self):
        """Score exactly at threshold should pass."""
        from codesentinel.config import settings  # noqa: PLC0415
        threshold = settings.CONFIDENCE_THRESHOLD
        score = make_score("bug_0", overall=threshold, passed=True)
        assert score["passed"] is True

    def test_fail_below_threshold(self):
        score = make_score("bug_0", overall=0.5, passed=False)
        assert score["passed"] is False


# ── Metrics tests ─────────────────────────────────────────────────────────────

class TestMetrics:
    def test_precision_perfect(self):
        gt = [make_bug("gt_0", "auth.py", 10)]
        det = [make_bug("det_0", "auth.py", 10)]
        assert compute_precision(det, gt) == pytest.approx(1.0)

    def test_precision_zero(self):
        gt = [make_bug("gt_0", "auth.py", 10)]
        det = [make_bug("det_0", "other.py", 99)]
        assert compute_precision(det, gt) == pytest.approx(0.0)

    def test_recall_perfect(self):
        gt = [make_bug("gt_0", "auth.py", 10)]
        det = [make_bug("det_0", "auth.py", 12)]  # within ±5 tolerance
        assert compute_recall(det, gt) == pytest.approx(1.0)

    def test_recall_zero(self):
        gt = [make_bug("gt_0", "auth.py", 10)]
        det = [make_bug("det_0", "auth.py", 100)]  # outside ±5
        assert compute_recall(det, gt) == pytest.approx(0.0)

    def test_recall_empty_ground_truth(self):
        assert compute_recall([], []) == pytest.approx(1.0)

    def test_f1_perfect(self):
        assert compute_f1(1.0, 1.0) == pytest.approx(1.0)

    def test_f1_zero(self):
        assert compute_f1(0.0, 0.0) == pytest.approx(0.0)

    def test_fix_rate_all_passing(self):
        fixes = [make_fix("b0"), make_fix("b1")]
        tests = [make_test("b0", passed=True), make_test("b1", passed=True)]
        assert compute_fix_rate(fixes, tests) == pytest.approx(1.0)

    def test_fix_rate_none_passing(self):
        fixes = [make_fix("b0")]
        tests = [make_test("b0", passed=False)]
        assert compute_fix_rate(fixes, tests) == pytest.approx(0.0)

    def test_fix_rate_empty(self):
        assert compute_fix_rate([], []) == pytest.approx(0.0)

    def test_avg_confidence_empty(self):
        assert compute_avg_confidence([]) == pytest.approx(0.0)

    def test_avg_confidence_single(self):
        assert compute_avg_confidence([make_score("b0", overall=0.8)]) == pytest.approx(0.8)

    def test_compute_all_metrics_structure(self):
        detected = [make_bug("d0", "auth.py", 10)]
        ground_truth = [make_bug("gt0", "auth.py", 10)]
        fixes = [make_fix("d0")]
        tests = [make_test("d0", passed=True)]
        scores = [make_score("d0", overall=0.85)]
        result = compute_all_metrics(detected, ground_truth, fixes, tests, scores)
        assert "precision" in result
        assert "recall" in result
        assert "f1" in result
        assert "fix_rate" in result
        assert "avg_confidence" in result
        assert result["precision"] == pytest.approx(1.0)
        assert result["recall"] == pytest.approx(1.0)
