"""
FastAPI route definitions for CodeSentinel.

Exposes endpoints to submit analysis jobs, poll status, and fetch results.
Jobs run asynchronously in background threads.
"""

from __future__ import annotations

import threading
import time
import uuid
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, HttpUrl
from loguru import logger

from codesentinel.graph.builder import build_graph
from codesentinel.graph.checkpointer import make_thread_config
from codesentinel.graph.state import AgentState

router = APIRouter()

# In-memory job store (TODO: replace with Redis for production)
_jobs: dict[str, dict[str, Any]] = {}
_jobs_lock = threading.Lock()


# ── Request / Response schemas ────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    repo_url: str
    max_files: int = 5


class JobResponse(BaseModel):
    job_id: str
    status: str
    message: str = ""


class StatusResponse(BaseModel):
    job_id: str
    status: str  # pending | running | completed | failed
    progress: str
    current_agent: str
    elapsed_seconds: float


# ── Background job runner ─────────────────────────────────────────────────────

def _run_pipeline_job(job_id: str, repo_url: str, max_files: int) -> None:
    """Run the full LangGraph pipeline in a background thread."""
    from codesentinel.config import settings  # noqa: PLC0415

    start_time = time.monotonic()

    with _jobs_lock:
        _jobs[job_id]["status"] = "running"
        _jobs[job_id]["current_agent"] = "planner"

    initial_state: AgentState = {
        "repo_url": repo_url,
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

    # Override MAX_FILES from request
    settings.MAX_FILES_TO_REVIEW = max_files

    thread_config = make_thread_config(thread_id=job_id)
    final_state = dict(initial_state)

    AGENT_ORDER = ["planner", "code_analyzer", "fix_generator", "test_writer", "critic", "pr_creator"]
    agent_idx = 0

    try:
        graph = build_graph()

        for chunk in graph.stream(initial_state, config=thread_config):
            node_name = list(chunk.keys())[0] if chunk else "unknown"
            node_state = list(chunk.values())[0] if chunk else {}

            if isinstance(node_state, dict):
                final_state.update(node_state)

            if agent_idx < len(AGENT_ORDER):
                agent_idx += 1
            current_agent = AGENT_ORDER[min(agent_idx, len(AGENT_ORDER) - 1)]

            elapsed = time.monotonic() - start_time
            progress = f"{agent_idx}/{len(AGENT_ORDER)} agents completed"

            with _jobs_lock:
                _jobs[job_id].update({
                    "current_agent": current_agent,
                    "progress": progress,
                    "elapsed_seconds": elapsed,
                    "partial_state": final_state,
                })

        elapsed = time.monotonic() - start_time
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "completed",
                "current_agent": "done",
                "progress": "6/6 agents completed",
                "elapsed_seconds": elapsed,
                "final_state": final_state,
            })
        logger.info("[API] Job {} completed in {:.1f}s", job_id, elapsed)

    except Exception as exc:
        elapsed = time.monotonic() - start_time
        logger.error("[API] Job {} failed: {}", job_id, exc)
        with _jobs_lock:
            _jobs[job_id].update({
                "status": "failed",
                "error": str(exc),
                "elapsed_seconds": elapsed,
                "final_state": final_state,
            })


# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/analyze", response_model=JobResponse, status_code=202)
async def analyze(request: AnalyzeRequest) -> JobResponse:
    """
    Submit a repository for analysis.

    Returns a job_id to poll for status.
    """
    job_id = str(uuid.uuid4())

    with _jobs_lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "status": "pending",
            "repo_url": request.repo_url,
            "progress": "0/6 agents completed",
            "current_agent": "none",
            "elapsed_seconds": 0.0,
            "partial_state": None,
            "final_state": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_run_pipeline_job,
        args=(job_id, request.repo_url, request.max_files),
        daemon=True,
        name=f"cs-job-{job_id[:8]}",
    )
    thread.start()

    logger.info("[API] Job {} started for {}", job_id, request.repo_url)
    return JobResponse(job_id=job_id, status="pending", message="Analysis started.")


@router.get("/status/{job_id}", response_model=StatusResponse)
async def get_status(job_id: str) -> StatusResponse:
    """Poll the status of a running analysis job."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    return StatusResponse(
        job_id=job_id,
        status=job["status"],
        progress=job.get("progress", ""),
        current_agent=job.get("current_agent", ""),
        elapsed_seconds=job.get("elapsed_seconds", 0.0),
    )


@router.get("/results/{job_id}")
async def get_results(job_id: str) -> dict[str, Any]:
    """Retrieve the full AgentState for a completed job."""
    with _jobs_lock:
        job = _jobs.get(job_id)

    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")

    if job["status"] == "pending":
        raise HTTPException(status_code=202, detail="Job is still pending.")

    if job["status"] == "running":
        # Return partial state while still running
        return {
            "job_id": job_id,
            "status": "running",
            "partial_results": job.get("partial_state") or {},
        }

    state = job.get("final_state") or job.get("partial_state") or {}
    return {"job_id": job_id, "status": job["status"], "results": state}


@router.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@router.get("/jobs")
async def list_jobs() -> dict[str, Any]:
    """List all jobs (for debugging)."""
    with _jobs_lock:
        return {
            "total": len(_jobs),
            "jobs": [
                {
                    "job_id": j["job_id"],
                    "status": j["status"],
                    "repo_url": j.get("repo_url", ""),
                    "elapsed_seconds": j.get("elapsed_seconds", 0),
                }
                for j in _jobs.values()
            ],
        }
