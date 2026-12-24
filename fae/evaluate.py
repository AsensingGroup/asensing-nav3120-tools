"""Build field-test evidence reports and compare two position tracks."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from pathlib import Path

from .accuracy import (
    AccuracyInputError,
    LoadedTruth,
    SceneWindow,
    error_summary,
    evaluate_accuracy,
    load_scenes,
    load_truth,
)
from .common import as_dict, as_finite_number
from .evaluate_render import (
    EVAL_REPORT_STYLES as EVAL_REPORT_STYLES,
    HORIZONTAL_PERCENTILES as _HORIZONTAL_PERCENTILES,
    EvaluateInputError as EvaluateInputError,
    fixed_rate as _fixed_rate,
    render_compare_markdown as render_compare_markdown,
    render_eval_csv as render_eval_csv,
    render_eval_markdown as render_eval_markdown,
    truth_metrics as _truth_metrics,
)
from .geo import relative_enu
from .modes import VALID_MODES
from .nmea import nearest_clock_day_offset_s
from .positioning import PositionEpoch, load_positions
from .signal import SignalInputError, analyze_signal

EVAL_SCHEMA_VERSION = "1.0"
COMPARE_SCHEMA_VERSION = "1.0"
DEFAULT_MIN_FIXED_RATE_PCT = 80.0


def validate_timing(leap_seconds: float, time_tolerance_s: float) -> None:
    if not math.isfinite(leap_seconds):
        raise EvaluateInputError("leap_seconds must be finite")
    if not math.isfinite(time_tolerance_s) or time_tolerance_s < 0:
        raise EvaluateInputError("time_tolerance_s must be finite and non-negative")


def validate_eval_thresholds(
    *,
    max_horizontal_rms_m: float | None,
    min_fixed_rate_pct: float,
) -> None:
    if max_horizontal_rms_m is not None and not (math.isfinite(max_horizontal_rms_m) and max_horizontal_rms_m >= 0):
        raise EvaluateInputError("max_horizontal_rms_m must be finite and non-negative")
    if not 0 <= min_fixed_rate_pct <= 100:
        raise EvaluateInputError("min_fixed_rate_pct must be in [0, 100]")


def preload_evaluation_reference(
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    mode: str | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
) -> tuple[LoadedTruth | None, Sequence[SceneWindow] | None]:
    """Load file-backed reference data not already supplied by the caller."""
    try:
        if preloaded_truth is None and truth_path is not None and static_lla is None:
            preloaded_truth = load_truth(
                truth_path,
                truth_format=truth_format,
                leap_seconds=leap_seconds,
                time_tolerance_s=time_tolerance_s,
                include_headings=(mode == "ort"),
            )
        if preloaded_scenes is None and scenes_path is not None:
            preloaded_scenes = load_scenes(scenes_path, leap_seconds=leap_seconds)
    except AccuracyInputError as exc:
        raise EvaluateInputError(str(exc)) from exc
    return preloaded_truth, preloaded_scenes


def _review_reasons(
    accuracy: dict[str, object],
    *,
    mode: str,
    max_horizontal_rms_m: float | None,
    min_fixed_rate_pct: float,
) -> list[str]:
    reasons = []
    if accuracy["status"] != "ok":
        reasons.append(f"定位结果无可用精度统计（{accuracy['status']}）。")
    horizontal = as_dict(as_dict(accuracy.get("overall")).get("horizontal_m"))
    rms = as_finite_number(horizontal.get("rms"))
    if max_horizontal_rms_m is not None and rms is not None and rms > max_horizontal_rms_m:
        reasons.append(f"水平 RMS {rms:g} m 超过 {max_horizontal_rms_m:g} m。")
    if mode == "rtk":
        fixed_rate = _fixed_rate(as_dict(accuracy.get("mode_metrics")))
        if fixed_rate is not None and fixed_rate < min_fixed_rate_pct:
            reasons.append(f"RTK 固定率 {fixed_rate:g}% 低于 {min_fixed_rate_pct:g}%。")
    return reasons


def evaluate_field_test(
    input_path: Path,
    *,
    mode: str = "rtk",
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    input_format: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    device_name: str | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    max_horizontal_rms_m: float | None = None,
    min_fixed_rate_pct: float = DEFAULT_MIN_FIXED_RATE_PCT,
) -> dict[str, object]:
    """Evaluate one field log against truth and flag results that need manual review."""
    if mode not in VALID_MODES:
        raise EvaluateInputError(f"Unsupported evaluation mode: {mode}")
    validate_timing(leap_seconds, time_tolerance_s)
    validate_eval_thresholds(max_horizontal_rms_m=max_horizontal_rms_m, min_fixed_rate_pct=min_fixed_rate_pct)

    signal = None
    try:
        accuracy = evaluate_accuracy(
            input_path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format,
            mode=mode, input_format=input_format, heading_path=heading_path,
            scenes_path=scenes_path, preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes,
            leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
        )
        if input_format in ("nmea", "auto"):
            signal_result = analyze_signal(input_path)
            signal = signal_result if signal_result["status"] == "ok" else None
    except (AccuracyInputError, SignalInputError) as exc:
        raise EvaluateInputError(str(exc)) from exc

    reasons = _review_reasons(
        accuracy, mode=mode, max_horizontal_rms_m=max_horizontal_rms_m, min_fixed_rate_pct=min_fixed_rate_pct,
    )
    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "status": accuracy["status"],
        "mode": mode,
        "device_name": input_path.stem if device_name is None else device_name,
        "accuracy": accuracy,
        "signal": signal,
        "review": {"needs_review": bool(reasons), "reasons": reasons},
    }


def evaluate_comparison(
    devices: Sequence[tuple[str, Path]],
    *,
    mode: str = "rtk",
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    input_format: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    max_horizontal_rms_m: float | None = None,
    min_fixed_rate_pct: float = DEFAULT_MIN_FIXED_RATE_PCT,
) -> dict[str, object]:
    """Evaluate named field logs against the same reference and scene windows."""
    if not devices:
        raise EvaluateInputError("Provide at least one device")
    if mode not in VALID_MODES:
        raise EvaluateInputError(f"Unsupported evaluation mode: {mode}")
    validate_timing(leap_seconds, time_tolerance_s)
    preloaded_truth, preloaded_scenes = preload_evaluation_reference(
        truth_path=truth_path, static_lla=static_lla, truth_format=truth_format, mode=mode,
        scenes_path=scenes_path, preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes,
        leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
    )
    reports = [
        evaluate_field_test(
            path, device_name=name, mode=mode, truth_path=truth_path, static_lla=static_lla,
            truth_format=truth_format, input_format=input_format, heading_path=heading_path,
            scenes_path=scenes_path, preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes,
            leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
            max_horizontal_rms_m=max_horizontal_rms_m, min_fixed_rate_pct=min_fixed_rate_pct,
        )
        for name, path in devices
    ]
    reasons = [
        f"{report['device_name']}：{reason}"
        for report in reports
        for reason in as_dict(report["review"])["reasons"]
    ]
    return {
        "schema_version": EVAL_SCHEMA_VERSION,
        "mode": mode,
        "scenes_path": str(scenes_path) if scenes_path is not None else None,
        "devices": reports,
        "review": {"needs_review": bool(reasons), "reasons": reasons},
    }


def nearest_target_epochs(
    reference: list[PositionEpoch], target: list[PositionEpoch], tolerance_s: float,
) -> Iterator[tuple[PositionEpoch, int]]:
    if not reference or not target:
        return
    day_shift_s = nearest_clock_day_offset_s(target[0].time, reference[0].time)
    target_times = [epoch.time + day_shift_s for epoch in target]
    for epoch in reference:
        index = bisect_left(target_times, epoch.time)
        before, after = max(index - 1, 0), min(index, len(target_times) - 1)
        nearest = min((before, after), key=lambda candidate: abs(target_times[candidate] - epoch.time))
        delta_s = abs(target_times[nearest] - epoch.time)
        if delta_s <= tolerance_s or math.isclose(delta_s, tolerance_s, rel_tol=0.0, abs_tol=1e-9):
            yield epoch, nearest


def error_statistics(
    values: list[float], percentiles: tuple[int, ...], *, rms_key: str = "rms",
) -> dict[str, int | float | None]:
    metrics = error_summary(values, percentiles=percentiles)
    return {rms_key: metrics["rms"], **{f"p{p}": metrics[f"p{p}"] for p in percentiles}, "max": metrics["max"]}


def track_differences(
    reference: list[PositionEpoch],
    target: list[PositionEpoch],
    time_tolerance_s: float,
    *,
    track_names: tuple[str, str] = ("primary", "secondary"),
) -> dict[str, object]:
    horizontal_m, vertical_abs_m = [], []
    matched_target = set()
    quality_matches = 0
    for reference_epoch, target_index in nearest_target_epochs(reference, target, time_tolerance_s):
        target_epoch = target[target_index]
        _, (east, north, up) = relative_enu([reference_epoch.point, target_epoch.point])
        horizontal_m.append(math.hypot(east, north))
        vertical_abs_m.append(abs(up))
        matched_target.add(target_index)
        quality_matches += reference_epoch.point["quality_label"] == target_epoch.point["quality_label"]
    matched_epochs = len(horizontal_m)
    reference_name, target_name = track_names
    return {
        "status": "ok" if matched_epochs else "no_matched_epochs",
        "matched_epochs": matched_epochs,
        f"{reference_name}_epochs": len(reference),
        f"{target_name}_epochs": len(target),
        f"unmatched_{reference_name}_epochs": len(reference) - matched_epochs,
        f"unmatched_{target_name}_epochs": len(target) - len(matched_target),
        "horizontal_m": error_statistics(horizontal_m, _HORIZONTAL_PERCENTILES),
        "vertical_m": error_statistics(vertical_abs_m, (95,), rms_key="abs_rms"),
        "quality_match_rate_pct": round(quality_matches * 100.0 / matched_epochs, 3) if matched_epochs else None,
    }


def truth_comparison(
    primary: dict[str, object],
    secondary: dict[str, object],
    *,
    keys: tuple[str, str] = ("primary", "secondary"),
) -> dict[str, object]:
    primary_metrics, secondary_metrics = _truth_metrics(primary), _truth_metrics(secondary)
    deltas = {}
    for key, primary_value in primary_metrics.items():
        secondary_value = secondary_metrics[key]
        if primary_value is not None and secondary_value is not None:
            deltas[key] = round(secondary_value - primary_value, 3)
        elif key != "fixed_rate_valid_pct":
            deltas[key] = None
    primary_key, secondary_key = keys
    return {primary_key: primary, secondary_key: secondary, "deltas": deltas}


def compare_tracks(
    primary_path: Path,
    secondary_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    mode: str | None = None,
    scenes_path: Path | None = None,
    primary_format: str = "auto",
    secondary_format: str = "auto",
    primary_label: str = "primary",
    secondary_label: str = "secondary",
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
) -> dict[str, object]:
    """Match each primary epoch to its nearest secondary epoch and optionally evaluate both against truth."""
    if mode is not None and mode not in VALID_MODES:
        raise EvaluateInputError(f"Unsupported comparison mode: {mode}")
    if truth_path is not None and static_lla is not None:
        raise EvaluateInputError("Provide at most one of truth_path and static_lla")
    validate_timing(leap_seconds, time_tolerance_s)

    try:
        shared_truth, shared_scenes = preload_evaluation_reference(
            truth_path=truth_path, static_lla=static_lla, truth_format=truth_format, mode=mode,
            scenes_path=scenes_path, leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
        )

        def accuracy_for(path: Path, input_format: str) -> dict[str, object]:
            return evaluate_accuracy(
                path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format, mode=mode,
                input_format=input_format, scenes_path=scenes_path, preloaded_truth=shared_truth,
                preloaded_scenes=shared_scenes, leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
            )

        resolved_primary, primary = load_positions(
            primary_path, input_format=primary_format, leap_seconds=leap_seconds,
        )
        resolved_secondary, secondary = load_positions(
            secondary_path, input_format=secondary_format, leap_seconds=leap_seconds,
        )
        truth_result = (
            truth_comparison(
                accuracy_for(primary_path, primary_format), accuracy_for(secondary_path, secondary_format),
            )
            if truth_path is not None or static_lla is not None else None
        )
    except EvaluateInputError:
        raise
    except (OSError, ValueError) as exc:
        raise EvaluateInputError(str(exc)) from exc

    return {
        "schema_version": COMPARE_SCHEMA_VERSION,
        "mode": mode,
        "primary_path": str(primary_path),
        "secondary_path": str(secondary_path),
        "primary_format": resolved_primary,
        "secondary_format": resolved_secondary,
        "primary_label": primary_label,
        "secondary_label": secondary_label,
        "time_tolerance_s": time_tolerance_s,
        **track_differences(primary, secondary, time_tolerance_s),
        "truth_comparison": truth_result,
    }
