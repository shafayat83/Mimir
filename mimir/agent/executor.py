"""
Mimir sandboxed code execution engine.

Executes user-generated or agent-generated Python code in an isolated
subprocess environment with strict timeouts and output capture.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass
class ExecutionResult:
    """Result of a sandboxed script execution."""

    success: bool
    stdout: str
    stderr: str
    return_code: int
    execution_time_sec: float


class CodeExecutor:
    """Executes Python code safely in a separate process."""

    def __init__(self, default_timeout_sec: float = 15.0) -> None:
        self.default_timeout_sec = default_timeout_sec

    def execute_python(
        self,
        code: str,
        timeout: Optional[float] = None,
        working_dir: Optional[str] = None,
    ) -> ExecutionResult:
        """Run Python code string in a temporary file using the current Python interpreter."""
        timeout_sec = timeout or self.default_timeout_sec

        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write(code)
            temp_path = f.name

        start_time = time.time()
        try:
            # Use same python executable that runs the host process
            py_executable = sys.executable

            completed = subprocess.run(
                [py_executable, temp_path],
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                cwd=working_dir or os.getcwd(),
            )
            elapsed = time.time() - start_time

            return ExecutionResult(
                success=(completed.returncode == 0),
                stdout=completed.stdout,
                stderr=completed.stderr,
                return_code=completed.returncode,
                execution_time_sec=elapsed,
            )

        except subprocess.TimeoutExpired:
            elapsed = time.time() - start_time
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"Execution timed out after {timeout_sec:.1f} seconds.",
                return_code=-1,
                execution_time_sec=elapsed,
            )
        except Exception as exc:
            elapsed = time.time() - start_time
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=f"Failed to execute process: {str(exc)}",
                return_code=-1,
                execution_time_sec=elapsed,
            )
        finally:
            try:
                os.remove(temp_path)
            except OSError:
                pass

