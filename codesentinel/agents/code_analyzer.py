"""
CodeAnalyzerAgent — performs deep AST + RAG-enhanced analysis of each
prioritised file to detect bugs with precise line numbers and severity.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from langchain_core.output_parsers import JsonOutputParser
from loguru import logger

from codesentinel.config import settings
from codesentinel.graph.state import AgentState
from codesentinel.prompts.analyzer_prompt import analyzer_prompt
from codesentinel.retrieval.parser import parse_file, CodeChunk


def _build_llm():
    if settings.OPENAI_API_KEY:
        from langchain_openai import ChatOpenAI  # noqa: PLC0415
        return ChatOpenAI(model="gpt-4o-mini", temperature=0.1)
    from langchain_ollama import ChatOllama  # noqa: PLC0415
    return ChatOllama(model=settings.LLM_MODEL, temperature=0.1, base_url=settings.OLLAMA_BASE_URL)


def _summarise_chunks(chunks: list[CodeChunk]) -> tuple[str, str, str]:
    """Extract function names, class names, and imports from chunk list."""
    functions = [c.name for c in chunks if c.chunk_type == "function" and c.name]
    classes = [c.name for c in chunks if c.chunk_type == "class" and c.name]
    imports = [c.code.strip() for c in chunks if c.chunk_type == "import"][:10]
    return (
        ", ".join(functions) or "none",
        ", ".join(classes) or "none",
        "\n".join(imports) or "none",
    )


def _format_retrieved_context(chunks: list[CodeChunk], max_chunks: int = 5) -> str:
    """Format retrieved chunks into a readable context string."""
    if not chunks:
        return "No similar code patterns found."
    parts = []
    for chunk in chunks[:max_chunks]:
        parts.append(
            f"--- {chunk.file_path}:{chunk.start_line}-{chunk.end_line} ({chunk.chunk_type}: {chunk.name}) ---\n"
            f"{chunk.code[:500]}"
        )
    return "\n\n".join(parts)


class CodeAnalyzerAgent:
    """
    For each file in task_graph, performs AST parsing + RAG retrieval,
    then calls LLM to identify bugs with structured output.
    """

    def __init__(self, retriever=None) -> None:
        self._llm = None
        self._retriever = retriever  # HybridRetriever, injected at runtime

    def _get_llm(self):
        if self._llm is None:
            self._llm = _build_llm()
        return self._llm

    def run(self, state: AgentState) -> AgentState:
        """
        Reads: state.task_graph, state.repo_local_path
        Writes: state.detected_bugs
        """
        start = time.monotonic()
        task_graph = state.get("task_graph", [])
        repo_path = state.get("repo_local_path", "")
        logger.info("[CodeAnalyzerAgent] Analyzing {} files.", len(task_graph))

        all_bugs: list[dict[str, Any]] = []

        for task in task_graph:
            file_path = task.get("file_path", "")
            abs_path = Path(repo_path) / file_path

            logger.info("[CodeAnalyzerAgent] Analyzing: {}", file_path)

            # Read file content
            try:
                file_content = abs_path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                logger.warning("[CodeAnalyzerAgent] Cannot read {}: {}", file_path, exc)
                continue

            # Parse AST chunks
            chunks = parse_file(abs_path, repo_root=repo_path)
            function_names, class_names, imports = _summarise_chunks(chunks)

            # Build retrieval query from function names and file description
            retrieval_query = f"{file_path} {function_names} {task.get('reason', '')}"

            # Retrieve similar code context
            retrieved_chunks: list[CodeChunk] = []
            if self._retriever:
                try:
                    retrieved_chunks = self._retriever.retrieve_for_bug(
                        retrieval_query, file_context=file_content[:300], k=5
                    )
                except Exception as exc:
                    logger.debug("[CodeAnalyzerAgent] Retrieval failed: {}", exc)

            retrieved_context = _format_retrieved_context(retrieved_chunks)

            # Truncate file content if too large (LLM context limit)
            if len(file_content) > 8000:
                file_content = file_content[:8000] + "\n... [truncated]"

            # Generate file slug for bug IDs
            file_slug = file_path.replace("/", "_").replace(".", "_").replace("\\", "_")

            # Call LLM
            try:
                llm = self._get_llm()
                chain = analyzer_prompt | llm | JsonOutputParser()
                raw = chain.invoke({
                    "file_path": file_path,
                    "file_content": file_content,
                    "function_names": function_names,
                    "class_names": class_names,
                    "imports": imports,
                    "retrieved_context": retrieved_context,
                    "file_slug": file_slug,
                })

                if isinstance(raw, list):
                    bugs = raw
                elif isinstance(raw, dict) and "bugs" in raw:
                    bugs = raw["bugs"]
                else:
                    bugs = []

                # Ensure bug_ids are unique
                for i, bug in enumerate(bugs):
                    if not bug.get("bug_id"):
                        bug["bug_id"] = f"bug_{file_slug}_{i}"
                    bug.setdefault("file_path", file_path)

                logger.info(
                    "[CodeAnalyzerAgent] {} bugs found in {}",
                    len(bugs),
                    file_path,
                )
                all_bugs.extend(bugs)

            except Exception as exc:
                logger.error("[CodeAnalyzerAgent] LLM failed for {}: {}", file_path, exc)
                state["error"] = str(exc)

        state["detected_bugs"] = all_bugs
        duration = time.monotonic() - start
        timings = state.get("agent_timings", {})
        timings["code_analyzer"] = duration
        state["agent_timings"] = timings
        logger.info("[CodeAnalyzerAgent] Total bugs detected: {}. Done in {:.2f}s.", len(all_bugs), duration)
        return state
