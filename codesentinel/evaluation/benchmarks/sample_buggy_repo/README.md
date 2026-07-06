# Sample Buggy Repository

This directory contains intentionally buggy Python files used to benchmark
CodeSentinel's detection accuracy.

## Files

| File | Bugs | Types |
|------|------|-------|
| `calculator.py` | 3 | off_by_one, exception_handling, logic_error |
| `data_loader.py` | 2 | resource_leak, null_deref |
| `auth.py` | 2 | security (MD5, timing attack) |

## Ground Truth

`ground_truth.json` contains the expected bug annotations used to compute
precision and recall in `evaluation/metrics.py`.
