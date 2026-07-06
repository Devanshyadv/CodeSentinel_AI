"""
CodeRunner — executes generated pytest test files in an isolated subprocess
(or Docker container when available) and returns pass/fail results.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path
from typing import TypedDict

from loguru import logger


class RunResult(TypedDict):
    passed: bool
    output: str
    errors: str
    return_code: int


def _run_in_subprocess(test_code: str, extra_code: str = "") -> RunResult:
    """
    Write test code + extra code to a temp file and run pytest on it.
    Uses the current Python interpreter — no Docker required.
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        # Write the module under test if provided
        if extra_code.strip():
            module_file = tmp / "module_under_test.py"
            module_file.write_text(extra_code, encoding="utf-8")

        # Write the test file
        test_file = tmp / "test_generated.py"
        test_file.write_text(test_code, encoding="utf-8")

        cmd = [
            sys.executable, "-m", "pytest",
            str(test_file),
            "-v", "--tb=short", "--no-header",
            "-p", "no:cacheprovider",
            "--timeout=30",
        ]

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=60,
                cwd=tmpdir,
            )
            output = result.stdout or ""
            errors = result.stderr or ""
            passed = result.returncode == 0

            logger.debug(
                "[CodeRunner] Test run completed: passed={}, returncode={}",
                passed,
                result.returncode,
            )
            return RunResult(
                passed=passed,
                output=output[:3000],
                errors=errors[:1000],
                return_code=result.returncode,
            )

        except subprocess.TimeoutExpired:
            return RunResult(
                passed=False,
                output="",
                errors="Test execution timed out after 60 seconds.",
                return_code=-1,
            )
        except Exception as exc:
            return RunResult(
                passed=False,
                output="",
                errors=f"Runner error: {exc}",
                return_code=-2,
            )


def _run_in_docker(test_code: str, extra_code: str = "") -> RunResult:
    """
    Run tests inside a Docker container for stronger isolation.
    Falls back to subprocess if Docker is unavailable.
    """
    try:
        import docker  # noqa: PLC0415
        client = docker.from_env(timeout=10)
        client.ping()
    except Exception as exc:
        logger.debug("[CodeRunner] Docker unavailable ({}), using subprocess.", exc)
        return _run_in_subprocess(test_code, extra_code)

    import tempfile, os  # noqa: PLC0415,E401
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)

        if extra_code.strip():
            (tmp / "module_under_test.py").write_text(extra_code, encoding="utf-8")

        (tmp / "test_generated.py").write_text(test_code, encoding="utf-8")

        # Install pytest inside minimal python image and run
        pytest_script = textwrap.dedent("""\
            pip install pytest pytest-timeout -q > /dev/null 2>&1
            cd /tests
            python -m pytest test_generated.py -v --tb=short --no-header --timeout=30
        """)
        (tmp / "run.sh").write_text(pytest_script, encoding="utf-8")

        try:
            container = client.containers.run(
                image="python:3.11-slim",
                command="bash /tests/run.sh",
                volumes={str(tmp): {"bind": "/tests", "mode": "rw"}},
                remove=True,
                detach=False,
                stdout=True,
                stderr=True,
                mem_limit="256m",
            )
            output = container.decode("utf-8", errors="replace") if isinstance(container, bytes) else str(container)
            passed = "passed" in output.lower() and "failed" not in output.lower() and "error" not in output.lower()
            return RunResult(passed=passed, output=output[:3000], errors="", return_code=0 if passed else 1)

        except Exception as exc:
            logger.warning("[CodeRunner] Docker run failed: {}. Falling back to subprocess.", exc)
            return _run_in_subprocess(test_code, extra_code)


def run_tests(test_code: str, patched_code: str = "", use_docker: bool = False) -> RunResult:
    """
    Execute *test_code* against *patched_code* and return results.

    Args:
        test_code: Complete pytest file content as a string.
        patched_code: The patched module code to test against (optional).
        use_docker: Use Docker for isolation (falls back to subprocess).

    Returns:
        RunResult with passed, output, errors, return_code.
    """
    if not test_code.strip():
        return RunResult(passed=False, output="", errors="Empty test code.", return_code=-1)

    if use_docker:
        return _run_in_docker(test_code, patched_code)
    return _run_in_subprocess(test_code, patched_code)
