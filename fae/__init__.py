"""Deterministic GNSS analysis tools for NAV3120SAA-P."""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import tomllib

_PACKAGE_NAME = "asensing-nav3120-tools"


def _resolve_version(pyproject_path: Path | None = None) -> str:
    """Resolve package version from local pyproject.toml or installed metadata."""
    candidate = (
        pyproject_path
        if pyproject_path is not None
        else Path(__file__).resolve().parents[1] / "pyproject.toml"
    )
    try:
        data = tomllib.loads(candidate.read_text(encoding="utf-8"))
        project = data.get("project")
        if (
            isinstance(project, dict)
            and project.get("name") == _PACKAGE_NAME
            and isinstance(project.get("version"), str)
            and project["version"].strip()
        ):
            return project["version"].strip()
    except (OSError, tomllib.TOMLDecodeError):
        pass

    try:
        return metadata.version(_PACKAGE_NAME)
    except metadata.PackageNotFoundError:
        return "0.0.0"


__version__ = _resolve_version()
