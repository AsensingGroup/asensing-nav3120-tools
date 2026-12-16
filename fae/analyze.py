"""Deterministic GGA analysis: coverage, quality, observation metrics and gaps.

The output carries no absolute accuracy claim. Without a truth track or a
static PPP reference only the recorded observations are described.
"""

from __future__ import annotations

from pathlib import Path
from statistics import median

from .common import DEFAULT_GAP_FACTOR, validate_sampling
from .limitations import ANALYZE_LIMITATIONS as LIMITATIONS
from .nmea import (
    SECONDS_PER_DAY,
    AgstdParseResult,
    GgaEpoch,
    format_clock_time,
    parse_gga_file,
    quality_statistics,
)
from .stats import weighted_percentile_percent

SCHEMA_VERSION = "1.0"
GAP_TOLERANCE_S = 0.05


def infer_interval(epochs: list[GgaEpoch]) -> float | None:
    """Return the median interval between consecutive epochs in seconds."""
    differences = [
        later.time - earlier.time
        for earlier, later in zip(epochs, epochs[1:])
        if later.time > earlier.time
    ]
    if not differences:
        return None
    return round(median(differences), 3)


def find_gaps(
    epochs: list[GgaEpoch], interval: float | None, factor: float
) -> list[dict[str, object]]:
    """Return intervals longer than the gap threshold, in time order."""
    if not epochs:
        return []
    threshold = (
        max(interval * factor, interval + GAP_TOLERANCE_S) if interval else None
    )
    gaps: list[dict[str, object]] = []
    for earlier, later in zip(epochs, epochs[1:]):
        duration = later.time - earlier.time
        if threshold is not None and duration <= threshold:
            continue
        if interval is None:
            continue
        gaps.append(
            {
                "start_utc": format_clock_time(earlier.time),
                "end_utc": format_clock_time(later.time),
                "duration_s": round(duration, 3),
                "missing_epochs_estimate": max(
                    0, round(duration / interval) - 1
                ),
            }
        )
    return gaps


def coverage(epochs: list[GgaEpoch]) -> dict[str, object]:
    """Describe the recorded time range without inventing calendar dates."""
    if not epochs:
        return {
            "start_utc": None,
            "end_utc": None,
            "duration_s": 0.0,
            "day_rollovers": 0,
        }
    start = epochs[0].time
    end = epochs[-1].time
    return {
        "start_utc": format_clock_time(start),
        "end_utc": format_clock_time(end),
        "duration_s": round(end - start, 3),
        "day_rollovers": int(end // SECONDS_PER_DAY),
    }


def _metric_statistics(
    sorted_values: list[int] | list[float], total_epochs: int
) -> dict[str, object]:
    """Summarize present values and count epochs without an observation."""
    return {
        "count": len(sorted_values),
        "missing": total_epochs - len(sorted_values),
        "min": round(sorted_values[0], 3) if sorted_values else None,
        "median": weighted_percentile_percent(sorted_values, 50, digits=3),
        "max": round(sorted_values[-1], 3) if sorted_values else None,
    }


def _observation_metrics(epochs: list[GgaEpoch]) -> dict[str, object]:
    """Summarize the optional observations from accepted GGA epochs."""
    satellites = sorted(
        epoch.satellite_count for epoch in epochs if epoch.satellite_count is not None
    )
    hdop = sorted(epoch.hdop for epoch in epochs if epoch.hdop is not None)
    diff_ages = sorted(epoch.diff_age_s for epoch in epochs if epoch.diff_age_s is not None)

    total = len(epochs)
    diff_age = _metric_statistics(diff_ages, total)
    diff_age["negative_count"] = sum(age < 0 for age in diff_ages)
    diff_age["p95"] = weighted_percentile_percent(diff_ages, 95, digits=3)
    return {
        "satellites": {
            **_metric_statistics(satellites, total),
            "p05": weighted_percentile_percent(satellites, 5, digits=3),
        },
        "hdop": {
            **_metric_statistics(hdop, total),
            "p95": weighted_percentile_percent(hdop, 95, digits=3),
        },
        "diff_age_s": diff_age,
    }


def _agstd_metric(values: list[float], total_epochs: int) -> dict[str, object]:
    """Summarize one $AGSTD standard deviation, including its 95th percentile."""
    ordered = sorted(values)
    return {
        **_metric_statistics(ordered, total_epochs),
        "p95": weighted_percentile_percent(ordered, 95, digits=3),
    }


def agstd_summary(agstd: AgstdParseResult | None) -> dict[str, object] | None:
    """Summarize accepted $AGSTD epochs, or None when no $AGSTD sentence was seen."""
    if agstd is None or not agstd.agstd_sentences:
        return None
    epochs = sorted(agstd.epochs, key=lambda epoch: epoch.time)
    total = len(epochs)
    std_ind_counts = {"0": 0, "1": 0, "2": 0}
    for epoch in epochs:
        if epoch.std_ind is not None:
            key = str(epoch.std_ind)
            std_ind_counts[key] = std_ind_counts.get(key, 0) + 1

    def metric(name: str) -> dict[str, object]:
        values = [
            value for epoch in epochs if (value := getattr(epoch, name)) is not None
        ]
        return _agstd_metric(values, total)

    return {
        "sentences": agstd.agstd_sentences,
        "accepted_epochs": total,
        "checksum_failures": agstd.checksum_failures,
        "malformed_epochs": agstd.malformed_epochs,
        "duplicate_timestamps": agstd.duplicate_timestamps,
        "out_of_order_epochs": agstd.out_of_order_epochs,
        "std_ind_counts": std_ind_counts,
        "hor_std_m": metric("hor_std_m"),
        "alt_std_m": metric("alt_std_m"),
        "vel_3d_std_mps": metric("vel_3d_std_mps"),
        "track_angle_std_deg": metric("track_angle_std_deg"),
    }


def analyze_gga(
    path: Path,
    expected_interval: float | None = None,
    gap_factor: float = DEFAULT_GAP_FACTOR,
) -> dict[str, object]:
    """Analyse one log file and return the report described by the schema."""
    validate_sampling(expected_interval, gap_factor)
    parsed = parse_gga_file(path)
    epochs = parsed.epochs
    ordered = sorted(epochs, key=lambda epoch: epoch.time)

    interval = expected_interval
    source = "explicit"
    if interval is None:
        interval = infer_interval(ordered)
        source = "inferred" if interval else "unavailable"

    if not parsed.gga_sentences:
        status = "no_gga_found"
    elif not epochs:
        status = "all_epochs_rejected"
    else:
        status = "ok"

    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "input": {
            "path": str(path),
            "lines_total": parsed.lines_total,
            "gga_sentences": parsed.gga_sentences,
            "accepted_epochs": len(epochs),
            "checksum_failures": parsed.checksum_failures,
            "malformed_epochs": parsed.malformed_epochs,
            "duplicate_timestamps": parsed.duplicate_timestamps,
            "out_of_order_epochs": parsed.out_of_order_epochs,
        },
        "coverage": coverage(ordered),
        "quality": quality_statistics(ordered),
        "metrics": _observation_metrics(ordered),
        "agstd": agstd_summary(parsed.agstd),
        "sampling": {
            "interval_s": interval,
            "interval_source": source,
            "gap_threshold_factor": gap_factor,
        },
        "gaps": find_gaps(ordered, interval, gap_factor),
        "limitations": list(LIMITATIONS),
    }
