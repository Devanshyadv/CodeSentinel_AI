"""
Checkpointing utilities for the CodeSentinel LangGraph pipeline.

Wraps LangGraph's MemorySaver with a helper that constructs a consistent
thread config so callers don't need to know the internal key format.
"""

from __future__ import annotations

import uuid
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from loguru import logger


# Module-level singleton checkpointer
_checkpointer: MemorySaver | None = None


def get_checkpointer() -> MemorySaver:
    """Return the module-level MemorySaver singleton."""
    global _checkpointer
    if _checkpointer is None:
        _checkpointer = MemorySaver()
        logger.debug("MemorySaver checkpointer initialised.")
    return _checkpointer


def make_thread_config(thread_id: str | None = None) -> dict[str, Any]:
    """
    Build the config dict expected by LangGraph's compiled graph.

    Args:
        thread_id: Stable identifier for this pipeline run.
                   Auto-generated if not provided.

    Returns:
        Dict: {"configurable": {"thread_id": "<id>"}}
    """
    if thread_id is None:
        thread_id = str(uuid.uuid4())
    return {"configurable": {"thread_id": thread_id}}


def reset_checkpointer() -> None:
    """Discard the current checkpointer (useful in tests)."""
    global _checkpointer
    _checkpointer = None
    logger.debug("Checkpointer reset.")
