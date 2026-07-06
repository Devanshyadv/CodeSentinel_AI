"""
Evaluation metrics for CodeSentinel.

Computes precision, recall, fix rate, and average confidence by comparing
detected bugs against ground truth annotations.
"""

from __future__ import annotations

from typing import Any


def _bugs_match(detected: dict[str, Any], ground_truth: dict[str, Any], line_tolerance: int = 5) -> bool:
    """
    Return True if detected matches ground_truth within line_tolerance lines.

    Matching criteria:
    - Same file_path (normalised)
    - line_start within ±line_tolerance of ground truth line_start
    - bug_type matches (or either is 'other')
    """
    def _norm(p: str) -> str:
        return str(p).replace("\\", "/").lower().strip()

    if _norm(detected.get("file_path", "")) != _norm(ground_truth.get("file_path", "")):
        return False

    det_line = int(detected.get("line_start", 0))
    gt_line = int(ground_truth.get("line_start", 0))
    if abs(det_line - gt_line) > line_tolerance:
        return False

    det_type = detected.get("bug_type", "other")
    gt_type = ground_truth.get("bug_type", "other")
    if det_type != "other" and gt_type != "other" and det_type != gt_type:
        return False

    return True


def compute_precision(
    detected: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    line_tolerance: int = 5,
) -> float:
    """
    Precision = TP / (TP + FP)

    Among all detected bugs, what fraction are real bugs?
    """
    if not detected:
        return 0.0

    true_positives = 0
    for det in detected:
        if any(_bugs_match(det, gt, line_tolerance) for gt in ground_truth):
            true_positives += 1

    return true_positives / len(detected)


def compute_recall(
    detected: list[dict[str, Any]],
    ground_truth: list[dict[str, Any]],
    line_tolerance: int = 5,
) -> float:
    """
    Recall = TP / (TP + FN)

    Among all real bugs, what fraction did we detect?
    """
    if not ground_truth:
        return 1.0  # nothing to find → perfect recall by convention

    found = 0
    for gt in ground_truth:
        if any(_bugs_match(det, gt, line_tolerance) for det in detected):
            found += 1

    return found / len(ground_truth)


def compute_f1(precision: float, recall: float) -> float:
    """F1 = harmonic mean of precision and recall."""
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def compute_fix_rate(
    fixes: list[dict[str, Any]],
    test_results: list[dict[str, Any]],
) -> float:
    """
    Fix rate = number of fixes with passing tests / total fixes.

    Args:
        fixes: List of proposed_fix dicts.
        test_results: List of generated_test dicts with 'passed' field.

    Returns:
        Float in [0, 1].
    """
    if not fixes:
        return 0.0

    test_map = {t.get("fix_id"): t.get("passed", False) for t in test_results}
    passing = sum(1 for f in fixes if test_map.get(f.get("bug_id"), False))
    return passing / len(fixes)


def compute_avg_confidence(critic_scores: list[dict[str, Any]]) -> float:
    """
    Return the mean overall_score across all critic evaluations.

    Returns 0.0 if no scores are available.
    """
    if not critic_scores:
        return 0.0
    total = sum(s.get("overall_score", 0.0) for s in critic_scores)
    return total / len(critic_scores)


def compute_severity_distribution(bugs: list[dict[str, Any]]) -> dict[str, int]:
    """Count bugs by severity level."""
    dist: dict[str, int] = {"critical": 0, "high": 0, "medium": 0, "low": 0}
    for bug in bugs:
        sev = bug.get("severity", "low")
        if sev in dist:
            dist[sev] += 1
    return dist


def compute_all_metrics(
    detected_bugs: list[dict[str, Any]],
    ground_truth_bugs: list[dict[str, Any]],
    proposed_fixes: list[dict[str, Any]],
    generated_tests: list[dict[str, Any]],
    critic_scores: list[dict[str, Any]],
    line_tolerance: int = 5,
) -> dict[str, Any]:
    """
    Compute and return all evaluation metrics in a single dict.

    Returns:
        Dict with keys: precision, recall, f1, fix_rate, avg_confidence,
        severity_distribution, total_detected, total_ground_truth.
    """
    precision = compute_precision(detected_bugs, ground_truth_bugs, line_tolerance)
    recall = compute_recall(detected_bugs, ground_truth_bugs, line_tolerance)
    f1 = compute_f1(precision, recall)
    fix_rate = compute_fix_rate(proposed_fixes, generated_tests)
    avg_conf = compute_avg_confidence(critic_scores)
    sev_dist = compute_severity_distribution(detected_bugs)

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fix_rate": round(fix_rate, 4),
        "avg_confidence": round(avg_conf, 4),
        "severity_distribution": sev_dist,
        "total_detected": len(detected_bugs),
        "total_ground_truth": len(ground_truth_bugs),
        "total_fixes": len(proposed_fixes),
        "total_tests": len(generated_tests),
        "passing_tests": sum(1 for t in generated_tests if t.get("passed")),
    }
