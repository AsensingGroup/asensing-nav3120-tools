"""Shared subprocess execution and input protection for local tools."""

from __future__ import annotations

import subprocess
import time
from collections.abc import Sequence
from pathlib import Path

STDERR_EXCERPT_MAX_CHARS = 2000


def run_external_tool(
    command: list[str], timeout_s: float, *,
    max_stderr_chars: int = STDERR_EXCERPT_MAX_CHARS,
) -> tuple[int | None, float, str]:
    """Return the exit code (None on timeout), elapsed seconds and stderr excerpt."""
    started = time.monotonic()
    try:
        process = subprocess.run(
            command,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            check=False,
        )
        exit_code, stderr = process.returncode, process.stderr
    except subprocess.TimeoutExpired as exc:
        exit_code, stderr = None, exc.stderr
    elapsed_s = round(time.monotonic() - started, 3)
    if isinstance(stderr, bytes):
        stderr = stderr.decode("utf-8", errors="replace")
    stderr_excerpt = (stderr or "").strip()[:max_stderr_chars].rstrip()
    return exit_code, elapsed_s, stderr_excerpt


def check_input_collision(
    output_path: Path, input_paths: Sequence[Path], *,
    error_type: type[Exception] = ValueError,
) -> None:
    """Reject an output that resolves to an input or shares its file identity."""
    overwritten_file = "the input file" if len(input_paths) == 1 else "an input file"
    try:
        resolved_output = output_path.resolve()
        resolved_inputs = [(input_path, input_path.resolve()) for input_path in input_paths]
    except RuntimeError as exc:
        raise error_type(f"unable to resolve output path {output_path}: {exc}") from exc
    for input_path, resolved_input in resolved_inputs:
        if resolved_output == resolved_input or (
            output_path.exists() and output_path.samefile(input_path)
        ):
            raise error_type(f"output path would overwrite {overwritten_file}: {output_path}")
