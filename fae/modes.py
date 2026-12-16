"""Positioning mode profiles."""

from __future__ import annotations

from dataclasses import dataclass

VALID_MODES = ("rtk", "ppp", "ort")


@dataclass(frozen=True)
class ModeProfile:
    """Analysis defaults for one positioning mode."""

    mode: str
    description: str
    default_error_threshold_m: float


_MODE_PROFILES = {
    "rtk": ModeProfile(
        mode="rtk",
        description="Real-time kinematic positioning.",
        default_error_threshold_m=0.5,
    ),
    "ppp": ModeProfile(
        mode="ppp",
        description="Precise point positioning with satellite corrections.",
        default_error_threshold_m=1.0,
    ),
    "ort": ModeProfile(
        mode="ort",
        description="Dual-antenna heading estimation.",
        default_error_threshold_m=1.0,
    ),
}


def get_mode_profile(mode: str) -> ModeProfile:
    """Return the profile for a valid mode name."""
    try:
        return _MODE_PROFILES[mode]
    except KeyError:
        raise ValueError(f"invalid mode {mode!r}; expected one of {', '.join(VALID_MODES)}") from None
