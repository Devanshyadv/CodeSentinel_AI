"""
TestWriterAgent — generates pytest test files for each proposed fix and
executes them to verify they pass with the patched code.
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from langchain_core.output_parsers import JsonOutputParser
from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.prompts.test_writer_prompt import test_writer_prompt
from codesentinel.tools.code_runner import run_tests


def _build_llm():
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    from langchain_ollama import ChatOllama  # noqa: PLC0415
    return ChatOllama(model=settings.LLM_MODEL, temperature=0.2, base_url=settings.OLLAMA_BASE_URL)


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _get_bug_by_id(bugs: list[dict], bug_id: str) -> dict:
    for b in bugs:
        if b.get("bug_id") == bug_id:
            return b
    return {}


class TestWriterAgent:
    """
    Writes pytest tests for each proposed fix and validates them by running
    the test suite. Retries once on test failure.
    """

    def __init__(self) -> None:
        self._llm = None

    def _get_llm(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    def run(self, state: AgentState) -> AgentState:
        """
        Reads: state.proposed_fixes, state.detected_bugs
        Writes: state.generated_tests
        """
        start = time.monotonic()
        fixes = state.get("proposed_fixes", [])
        bugs = state.get("detected_bugs", [])
        logger.info("[TestWriterAgent] Writing tests for {} fixes.", len(fixes))

        tests: list[dict[str, Any]] = []

        for fix in fixes:
            bug_id = fix.get("bug_id", "")
            bug = _get_bug_by_id(bugs, bug_id)

            if not bug:
                logger.warning("[TestWriterAgent] No bug found for fix {}", bug_id)
                continue

            # Build file slug for test file naming
            file_path = bug.get("file_path", "unknown.py")
            file_slug = (
                file_path.replace("/", "_").replace(".", "_").replace("\\", "_")
            )

            test_result = self._generate_and_run(fix, bug, file_slug)
            tests.append(test_result)

        state["generated_tests"] = tests
        duration = time.monotonic() - start
        timings = state.get("agent_timings", {})
        timings["test_writer"] = duration
        state["agent_timings"] = timings
        logger.info(
            "[TestWriterAgent] {} tests written, {} passed. Done in {:.2f}s.",
            len(tests),
            sum(1 for t in tests if t.get("passed")),
            duration,
        )
        return state

    def _generate_and_run(
        self, fix: dict[str, Any], bug: dict[str, Any], file_slug: str
    ) -> dict[str, Any]:
        """Generate test code via LLM, run it, and retry once on failure."""
        bug_id = fix.get("bug_id", "")
        patched_code = fix.get("patched_code", "")

        # First attempt
        test_code, raw_result = self._call_llm(fix, bug, file_slug)
        if not test_code:
            return {
                "fix_id": bug_id,
                "test_code": "",
                "language": "python",
                "file_path": f"tests/test_{file_slug}.py",
                "passed": False,
                "test_output": "LLM failed to generate test code.",
            }

        run_result = run_tests(test_code, patched_code)
        logger.debug("[TestWriterAgent] {} first run: passed={}", bug_id, run_result["passed"])

        # Retry once if tests fail
        if not run_result["passed"]:
            retry_code, _ = self._call_llm_retry(fix, bug, file_slug, run_result["errors"])
            if retry_code:
                retry_run = run_tests(retry_code, patched_code)
                if retry_run["passed"]:
                    test_code = retry_code
                    run_result = retry_run

        return {
            "fix_id": bug_id,
            "test_code": test_code,
            "language": "python",
            "file_path": raw_result.get("file_path", f"tests/test_{file_slug}.py"),
            "passed": run_result["passed"],
            "test_output": run_result["output"][:2000],
            "test_cases": raw_result.get("test_cases", []),
        }

    def _call_llm(
        self, fix: dict[str, Any], bug: dict[str, Any], file_slug: str
    ) -> tuple[str, dict]:
        """Call LLM and return (test_code_string, raw_parsed_dict)."""
        try:
            llm = self._get_llm()
            chain = test_writer_prompt | llm
            raw_response = chain.invoke({
                "bug_id": fix.get("bug_id", ""),
                "bug_type": bug.get("bug_type", ""),
                "description": bug.get("description", ""),
                "original_code": fix.get("original_code", ""),
                "patched_code": fix.get("patched_code", ""),
                "reasoning": fix.get("reasoning", ""),
                "file_slug": file_slug,
            })
            content = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
            content = _strip_json_fences(content)
            parsed = json.loads(content)
            test_code = parsed.get("test_code", "")
            # Unescape newlines if stored as literal \n
            if "\\n" in test_code and "\n" not in test_code:
                test_code = test_code.replace("\\n", "\n")
            return test_code, parsed
        except Exception as exc:
            logger.error("[TestWriterAgent] LLM error: {}", exc)
            return "", {}

    def _call_llm_retry(
        self,
        fix: dict[str, Any],
        bug: dict[str, Any],
        file_slug: str,
        error_msg: str,
    ) -> tuple[str, dict]:
        """Retry LLM with error feedback injected into the prompt."""
        from langchain_core.prompts import ChatPromptTemplate  # noqa: PLC0415
        retry_system = (
            "You are a senior QA engineer. Your previous test had errors. "
            "Fix the test code so it runs without import errors or syntax errors. "
            "Output ONLY valid JSON. No markdown fences, no explanation."
        )
        retry_human = (
            f"Previous test errors:\n{error_msg[:500]}\n\n"
            f"Bug: {bug.get('description', '')}\n"
            f"Patched code:\n{fix.get('patched_code', '')}\n\n"
            "Write a corrected, complete pytest file. Return JSON: "
            '{"fix_id": "...", "test_code": "...", "file_path": "...", "test_cases": []}'
        )
        retry_prompt = ChatPromptTemplate.from_messages([
            ("system", retry_system),
            ("human", retry_human),
        ])
        try:
            llm = self._get_llm()
            chain = retry_prompt | llm
            raw_response = chain.invoke({})
            content = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
            content = _strip_json_fences(content)
            parsed = json.loads(content)
            test_code = parsed.get("test_code", "")
            if "\\n" in test_code and "\n" not in test_code:
                test_code = test_code.replace("\\n", "\n")
            return test_code, parsed
        except Exception as exc:
            logger.debug("[TestWriterAgent] Retry LLM error: {}", exc)
            return "", {}
