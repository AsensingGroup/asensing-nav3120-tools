"""Statistical helpers for deterministic analysis reports."""

from __future__ import annotations

import math
from collections.abc import Sequence

INTERVAL_BAND_KEYS = ("within_5pct", "fast_50_to_95pct", "slow_105_to_150pct", "other")


def _interpolate(
    ordered: Sequence[int | float], lower: int, fraction: float, digits: int | None,
    lower_weight: float | None,
) -> float:
    if fraction == 0.0:
        value = float(ordered[lower])
    else:
        upper = min(lower + 1, len(ordered) - 1)
        if lower_weight is None:
            value = ordered[lower] + (ordered[upper] - ordered[lower]) * fraction
        else:
            value = ordered[lower] * lower_weight + ordered[upper] * fraction
    return round(value, digits) if digits is not None else value


def _probability_percentile(
    ordered: Sequence[int | float], probability: float, digits: int | None, *, weighted: bool,
) -> float | None:
    if not ordered:
        return None
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    fraction = position - lower
    return _interpolate(ordered, lower, fraction, digits, 1.0 - fraction if weighted else None)


def _integer_percentile(
    ordered: Sequence[int | float], percent: int, digits: int | None, *, weighted: bool,
) -> float | None:
    if not ordered:
        return None
    lower, remainder = divmod(percent * (len(ordered) - 1), 100)
    return _interpolate(
        ordered, lower, remainder / 100, digits, (100 - remainder) / 100 if weighted else None,
    )


def percentile(
    ordered: Sequence[int | float], probability: float, *, digits: int | None = None,
) -> float | None:
    """Interpolate a probability in [0, 1] over ascending samples."""
    return _probability_percentile(ordered, probability, digits, weighted=False)


def percentile_percent(
    ordered: Sequence[int | float], percent: int, *, digits: int | None = None,
) -> float | None:
    """Interpolate an integer percent in [0, 100] over ascending samples."""
    return _integer_percentile(ordered, percent, digits, weighted=False)


def weighted_percentile(
    ordered: Sequence[int | float], probability: float, *, digits: int | None = None,
) -> float | None:
    """Interpolate a probability using the weighted sum of adjacent samples."""
    return _probability_percentile(ordered, probability, digits, weighted=True)


def weighted_percentile_percent(
    ordered: Sequence[int | float], percent: int, *, digits: int | None = None,
) -> float | None:
    """Interpolate an integer percent using weights derived from the exact rank."""
    return _integer_percentile(ordered, percent, digits, weighted=True)


def classify_interval_band(delta_s: float, expected_s: float) -> str:
    """Classify a positive interval; both durations must use the same units."""
    within_min = 95 * expected_s / 100
    within_max = 105 * expected_s / 100
    if within_min <= delta_s <= within_max:
        return "within_5pct"
    if 50 * expected_s / 100 <= delta_s < within_min:
        return "fast_50_to_95pct"
    if within_max < delta_s <= 150 * expected_s / 100:
        return "slow_105_to_150pct"
    return "other"
