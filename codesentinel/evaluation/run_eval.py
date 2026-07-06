"""
Evaluation runner for CodeSentinel.

Runs the full pipeline on the sample_buggy_repo benchmark and computes
precision, recall, and other metrics against the ground truth annotations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from loguru import logger

from codesentinel.evaluation.metrics import compute_all_metrics


BENCHMARK_DIR = Path(__file__).parent / "benchmarks" / "sample_buggy_repo"
GROUND_TRUTH_FILE = BENCHMARK_DIR / "ground_truth.json"


def _load_ground_truth() -> list[dict[str, Any]]:
    """Load ground truth bug annotations from the benchmark directory."""
    if not GROUND_TRUTH_FILE.exists():
        raise FileNotFoundError(f"Ground truth not found: {GROUND_TRUTH_FILE}")
    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get("bugs", [])


def run_evaluation(repo_path: str | None = None, use_real_pipeline: bool = True) -> dict[str, Any]:
    """
    Run CodeSentinel on the benchmark repo and compute metrics.

    Args:
        repo_path: Path to a local repository to evaluate.
                   Defaults to the bundled sample_buggy_repo.
        use_real_pipeline: If True, runs the full LangGraph pipeline.
                           If False, returns dummy results for testing.

    Returns:
        Dict with evaluation metrics.
    """
    if repo_path is None:
        repo_path = str(BENCHMARK_DIR)

    ground_truth = _load_ground_truth()
    logger.info("Loaded {} ground truth bugs from {}", len(ground_truth), GROUND_TRUTH_FILE)

    if not use_real_pipeline:
        # Return dummy metrics for testing / CI without LLM
        return {
            "repo_path": repo_path,
            "ground_truth_count": len(ground_truth),
            "metrics": {
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
                "fix_rate": 0.0,
                "avg_confidence": 0.0,
                "severity_distribution": {},
                "total_detected": 0,
                "total_ground_truth": len(ground_truth),
                "total_fixes": 0,
                "total_tests": 0,
                "passing_tests": 0,
            },
            "note": "Dry run — no LLM pipeline executed.",
        }

    # Run the full pipeline
    try:
        from codesentinel.graph.builder import build_graph  # noqa: PLC0415
        from codesentinel.graph.checkpointer import make_thread_config  # noqa: PLC0415
        from codesentinel.graph.state import AgentState  # noqa: PLC0415

        # We evaluate on a local path, not a GitHub URL
        # Fake a "local only" run by pre-setting repo_local_path
        initial_state: AgentState = {
            "repo_url": f"file://{repo_path}",
            "repo_local_path": repo_path,
            "repo_metadata": {
                "name": "sample_buggy_repo",
                "description": "Benchmark repository with intentional bugs",
                "stars": 0,
                "language": "Python",
                "topics": [],
                "default_branch": "main",
                "url": "",
            },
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

        graph = build_graph()
        thread_config = make_thread_config()
        final_state = dict(initial_state)

        for chunk in graph.stream(initial_state, config=thread_config):
            if chunk:
                node_state = list(chunk.values())[0]
                if isinstance(node_state, dict):
                    final_state.update(node_state)

        detected = final_state.get("detected_bugs", [])
        fixes = final_state.get("proposed_fixes", [])
        tests = final_state.get("generated_tests", [])
        scores = final_state.get("critic_scores", [])

        metrics = compute_all_metrics(detected, ground_truth, fixes, tests, scores)

        return {
            "repo_path": repo_path,
            "ground_truth_count": len(ground_truth),
            "metrics": metrics,
            "agent_timings": final_state.get("agent_timings", {}),
            "pr_url": final_state.get("pr_url"),
            "error": final_state.get("error"),
        }

    except Exception as exc:
        logger.error("Evaluation pipeline failed: {}", exc)
        return {
            "repo_path": repo_path,
            "error": str(exc),
            "metrics": {},
        }
