"""
FixGeneratorAgent — generates a minimal, correct patch for each detected bug
as a unified diff, with chain-of-thought reasoning.
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import JsonOutputParser
from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.prompts.fix_gen_prompt import fix_gen_prompt, fix_gen_retry_prompt
from codesentinel.retrieval.parser import CodeChunk


def _build_llm():
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.2)
    from langchain_ollama import ChatOllama  # noqa: PLC0415
    return ChatOllama(model=settings.LLM_MODEL, temperature=0.2, base_url=settings.OLLAMA_BASE_URL)


def _get_surrounding_context(file_content: str, line_start: int, line_end: int, padding: int = 20) -> str:
    """Return ±padding lines around [line_start, line_end] with line numbers."""
    lines = file_content.splitlines()
    start = max(0, line_start - padding - 1)
    end = min(len(lines), line_end + padding)
    numbered = [f"{i + 1:4d} | {line}" for i, line in enumerate(lines[start:end], start=start)]
    return "\n".join(numbered)


def _format_retrieved(chunks: list[CodeChunk]) -> str:
    if not chunks:
        return "No similar patterns found."
    parts = []
    for c in chunks[:4]:
        parts.append(f"# {c.file_path}:{c.start_line}\n{c.code[:400]}")
    return "\n\n".join(parts)


def _validate_diff(unified_diff: str) -> bool:
    """Check that the unified diff has minimal required structure."""
    return "---" in unified_diff and "+++" in unified_diff


def _strip_json_fences(text: str) -> str:
    """Remove markdown code fences that some models add despite instructions."""
    text = text.strip()
    # Remove ```json ... ``` or ``` ... ```
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


class FixGeneratorAgent:
    """
    For each bug in detected_bugs, generates a unified diff fix with reasoning.
    Retries once with a stricter prompt on parse failure.
    """

    def __init__(self, retriever=None) -> None:
        self._llm = None
        self._retriever = retriever

    def _get_llm(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    def run(self, state: AgentState) -> AgentState:
        """
        Reads: state.detected_bugs, state.repo_local_path, state.proposed_fixes (existing)
        Writes: state.proposed_fixes
        """
        start = time.monotonic()
        bugs = state.get("detected_bugs", [])
        repo_path = state.get("repo_local_path", "")
        existing_fixes = state.get("proposed_fixes", [])
        retry_count = state.get("retry_count", 0)

        # On retry, only re-fix bugs whose previous fix did not pass critic
        passed_bug_ids: set[str] = set()
        if retry_count > 0:
            critic_scores = state.get("critic_scores", [])
            passed_bug_ids = {s["fix_id"] for s in critic_scores if s.get("passed")}

        logger.info(
            "[FixGeneratorAgent] Generating fixes for {} bugs (retry={})",
            len(bugs),
            retry_count,
        )

        fixes: list[dict[str, Any]] = list(existing_fixes)

        for bug in bugs:
            bug_id = bug.get("bug_id", "")

            # Skip already-passing fixes on retry
            if bug_id in passed_bug_ids:
                logger.debug("[FixGeneratorAgent] Skipping passed fix: {}", bug_id)
                continue

            # Remove stale fix for this bug so we regenerate
            fixes = [f for f in fixes if f.get("bug_id") != bug_id]

            file_path = bug.get("file_path", "")
            line_start = int(bug.get("line_start", 1))
            line_end = int(bug.get("line_end", line_start))

            abs_path = Path(repo_path) / file_path
            try:
                file_content = abs_path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("[FixGeneratorAgent] Cannot read {}: {}", file_path, exc)
                continue

            surrounding = _get_surrounding_context(file_content, line_start, line_end)

            # Retrieve similar fixed patterns
            retrieved_context = ""
            if self._retriever:
                try:
                    similar = self._retriever.retrieve_for_bug(
                        bug.get("description", ""), file_context=bug.get("problematic_code", "")
                    )
                    retrieved_context = _format_retrieved(similar)
                except Exception as exc:
                    logger.debug("[FixGeneratorAgent] Retrieval failed: {}", exc)

            invoke_data = {
                "bug_id": bug_id,
                "file_path": file_path,
                "line_start": line_start,
                "line_end": line_end,
                "bug_type": bug.get("bug_type", ""),
                "severity": bug.get("severity", ""),
                "description": bug.get("description", ""),
                "problematic_code": bug.get("problematic_code", ""),
                "suggested_fix_hint": bug.get("suggested_fix_hint", ""),
                "surrounding_context": surrounding,
                "retrieved_context": retrieved_context,
            }

            fix = self._call_llm_with_retry(invoke_data)
            if fix:
                fix["bug_id"] = bug_id  # ensure key consistency
                fixes.append(fix)
                logger.info("[FixGeneratorAgent] Fix generated for {}", bug_id)
            else:
                logger.warning("[FixGeneratorAgent] Failed to generate fix for {}", bug_id)

        state["proposed_fixes"] = fixes
        duration = time.monotonic() - start
        timings = state.get("agent_timings", {})
        timings["fix_generator"] = duration
        state["agent_timings"] = timings
        logger.info("[FixGeneratorAgent] {} fixes total. Done in {:.2f}s.", len(fixes), duration)
        return state

    def _call_llm_with_retry(self, data: dict[str, Any]) -> dict[str, Any] | None:
        """Call LLM with the fix prompt; retry once with stricter prompt on failure."""
        llm = self._get_llm()

        for attempt, prompt in enumerate([fix_gen_prompt, fix_gen_retry_prompt]):
            try:
                chain = prompt | llm
                raw_response = chain.invoke(data)
                content = raw_response.content if hasattr(raw_response, "content") else str(raw_response)
                content = _strip_json_fences(content)
                result = json.loads(content)

                if not isinstance(result, dict):
                    raise ValueError(f"Expected dict, got {type(result)}")

                # Validate diff
                if not _validate_diff(result.get("unified_diff", "")):
                    logger.debug("[FixGeneratorAgent] Invalid diff on attempt {}", attempt)
                    if attempt == 0:
                        continue

                return result

            except (json.JSONDecodeError, ValueError) as exc:
                logger.debug("[FixGeneratorAgent] Parse error attempt {}: {}", attempt, exc)
                if attempt == 1:
                    return None
            except Exception as exc:
                logger.error("[FixGeneratorAgent] LLM error: {}", exc)
                return None

        return None
