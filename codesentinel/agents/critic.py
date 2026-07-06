"""
CriticAgent — scores each (fix, test) pair on a structured rubric and
decides whether fixes meet the confidence threshold.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.prompts.critic_prompt import critic_prompt


def _build_llm():
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.0)
    from langchain_ollama import ChatOllama  # noqa: PLC0415
    return ChatOllama(model=settings.LLM_MODEL, temperature=0.0, base_url=settings.OLLAMA_BASE_URL)


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _compute_overall_score(correctness: float, safety: float, style: float, test_quality: float) -> float:
    """Weighted average as defined in the spec."""
    return 0.4 * correctness + 0.3 * safety + 0.15 * style + 0.15 * test_quality


def _get_bug_by_id(bugs: list[dict], bug_id: str) -> dict:
    for b in bugs:
        if b.get("bug_id") == bug_id:
            return b
    return {}


def _get_test_by_fix_id(tests: list[dict], fix_id: str) -> dict:
    for t in tests:
        if t.get("fix_id") == fix_id:
            return t
    return {}


class CriticAgent:
    """
    Reviews each proposed fix and its tests, scoring correctness, safety,
    style, and test quality.  Writes scores to state.critic_scores.
    """

    def __init__(self) -> None:
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    def run(self, state: AgentState) -> AgentState:
        """
        Reads: state.proposed_fixes, state.generated_tests, state.detected_bugs
        Writes: state.critic_scores
        """
        start = time.monotonic()
        fixes = state.get("proposed_fixes", [])
        tests = state.get("generated_tests", [])
        bugs = state.get("detected_bugs", [])
        threshold = settings.CONFIDENCE_THRESHOLD

        logger.info("[CriticAgent] Scoring {} fixes with threshold={}", len(fixes), threshold)

        scores: list[dict[str, Any]] = []

        for fix in fixes:
            bug_id = fix.get("bug_id", "")
            bug = _get_bug_by_id(bugs, bug_id)
            test = _get_test_by_fix_id(tests, bug_id)

            score = self._score_fix(fix, bug, test, threshold)
            scores.append(score)
            logger.info(
                "[CriticAgent] {} → score={:.2f} passed={}",
                bug_id,
                score.get("overall_score", 0),
                score.get("passed"),
            )

        state["critic_scores"] = scores
        duration = time.monotonic() - start
        timings = state.get("agent_timings", {})
        timings["critic"] = duration
        state["agent_timings"] = timings

        passed_count = sum(1 for s in scores if s.get("passed"))
        logger.info(
            "[CriticAgent] {}/{} fixes passed. Done in {:.2f}s.",
            passed_count,
            len(scores),
            duration,
        )
        return state

    def _score_fix(
        self,
        fix: dict[str, Any],
        bug: dict[str, Any],
        test: dict[str, Any],
        threshold: float,
    ) -> dict[str, Any]:
        """Call LLM to score one fix/test pair."""
        bug_id = fix.get("bug_id", "")
        test_passed = test.get("passed", False) if test else False
        test_output = test.get("test_output", "No tests available.") if test else "No tests available."
        test_code = test.get("test_code", "No test code.") if test else "No test code."

        try:
            llm = self._get_llm()
            chain = critic_prompt | llm
            raw_response = chain.invoke({
                "bug_id": bug_id,
                "bug_type": bug.get("bug_type", "unknown"),
                "severity": bug.get("severity", "unknown"),
                "description": bug.get("description", ""),
                "problematic_code": bug.get("problematic_code", ""),
                "reasoning": fix.get("reasoning", ""),
                "unified_diff": fix.get("unified_diff", ""),
                "patched_code": fix.get("patched_code", "")[:2000],
                "test_code": test_code[:2000],
                "test_passed": str(test_passed),
                "test_output": test_output[:1000],
                "confidence_threshold": threshold,
            })
            content = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
            content = _strip_json_fences(content)
            result = json.loads(content)

            # Recompute overall_score from sub-scores to ensure formula is applied
            correctness = float(result.get("correctness", 0.5))
            safety = float(result.get("safety", 0.5))
            style = float(result.get("style", 0.5))
            test_quality = float(result.get("test_quality", 0.5))
            overall = _compute_overall_score(correctness, safety, style, test_quality)

            return {
                "fix_id": bug_id,
                "correctness": correctness,
                "safety": safety,
                "style": style,
                "test_quality": test_quality,
                "overall_score": overall,
                "feedback": result.get("feedback", ""),
                "passed": overall >= threshold,
            }

        except Exception as exc:
            logger.error("[CriticAgent] LLM scoring failed for {}: {}", bug_id, exc)
            # Conservative fallback: score 0.5 (below threshold) to trigger retry
            return {
                "fix_id": bug_id,
                "correctness": 0.5,
                "safety": 0.5,
                "style": 0.5,
                "test_quality": 0.0,
                "overall_score": 0.5,
                "feedback": f"Scoring failed: {exc}",
                "passed": False,
            }
