"""Shared filesystem, and JSON helpers."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from math import isfinite
from pathlib import Path
from typing import Any

DEFAULT_GAP_FACTOR = 1.5
VALID_ORIGINS = ("field_log",)


class JobDirectoryError(ValueError):
    """The job directory path is occupied or already contains files."""


def prepare_job_dir(job_dir: Path, output_dir: Path) -> None:
    """Require an absent or empty job directory and create its output directory."""
    if job_dir.exists():
        if not job_dir.is_dir():
            raise JobDirectoryError(f"job directory path is not a directory: {job_dir}")
        if any(job_dir.iterdir()):
            raise JobDirectoryError(f"job directory already exists and is not empty: {job_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)


def prepare_output_paths(
    input_path: Path,
    output_dir: Path,
    *,
    prefix: str | None,
    outputs: Iterable[str],
    suffixes: Mapping[str, str],
    input_label: str,
) -> dict[str, Path]:
    """Validate converter paths and create the output directory.

    The first word of the input label names the converter in output errors.
    """
    if not input_path.is_file():
        raise ValueError(f"{input_label} input must be a regular file: {input_path}")
    kinds = dict.fromkeys(outputs)
    if invalid := kinds.keys() - suffixes.keys():
        output_label = input_label.partition(" ")[0]
        raise ValueError(f"unsupported {output_label} outputs: {', '.join(sorted(invalid))}")
    prefix = input_path.stem if prefix is None else prefix
    paths: dict[str, Path] = {}
    for kind in kinds:
        name = f"{prefix}{suffixes[kind]}"
        if Path(name).name != name or "\\" in name or "\x00" in name:
            raise ValueError("output prefix must be a filename prefix")
        path = output_dir / name
        if path.exists() and path.samefile(input_path):
            raise ValueError(f"output path would overwrite the input file: {path}")
        paths[kind] = path
    output_dir.mkdir(parents=True, exist_ok=True)
    return paths


def write_json_file(path: Path, payload: dict[str, object]) -> None:
    """Write stable, indented UTF-8 JSON terminated by a newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )


def as_dict(value: object) -> dict[str, Any]:
    """Return a report object or an empty dictionary for a non-object value."""
    return value if isinstance(value, dict) else {}


def as_finite_number(value: object) -> int | float | None:
    """Return a finite JSON number, excluding booleans."""
    if type(value) is int or (type(value) is float and isfinite(value)):
        return value
    return None


def parse_finite_float(value: str | None) -> float | None:
    """Parse a string into a finite float, returning None if missing or invalid."""
    if value is None:
        return None
    try:
        number = float(value)
    except ValueError:
        return None
    return number if isfinite(number) else None


def validate_sampling(expected_interval: float | None, gap_factor: float) -> None:
    """Require positive finite sampling settings; the expected interval may be omitted."""
    if expected_interval is not None and (
        not isfinite(expected_interval) or expected_interval <= 0
    ):
        raise ValueError("expected_interval must be finite and positive")
    if not isfinite(gap_factor) or gap_factor <= 0:
        raise ValueError("gap_factor must be finite and positive")
