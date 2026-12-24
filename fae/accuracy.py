"""Evaluate positioning fixes against a truth track or a static WGS84 position.

UTC times are unwrapped across midnight. Reference positions are interpolated
between nearby truth epochs. Errors use a local WGS84 ENU frame at each reference fix.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

from .common import as_dict
from .geo import TrackPoint, relative_enu
from .limitations import ACCURACY_NMEA_LIMITATIONS
from .modes import VALID_MODES
from .nmea import FIXED_QUALITY, QUALITY_LABELS, SECONDS_PER_DAY, format_clock_time, parse_nmea_time
from .positioning import (
    POSITIONING_FORMATS,
    VALID_STREAMS,
    HeadingEpoch,
    PositionEpoch,
    load_headings,
    load_positions,
)
from .stats import weighted_percentile
from .truth import (
    TRUTH_FORMATS,
    AccuracyInputError,
    LoadedTruth,
    headings_at_positions,
    load_truth as load_truth,
    match_truth_headings,
    match_truth_positions,
    reference_epoch,
    signed_angle_delta_deg,
)

_HORIZONTAL_PERCENTILES = (50, 68, 95, 99)
_VERTICAL_PERCENTILES = (50, 95)
_SIGMA_PROBABILITIES = (0.6827, 0.9544, 0.9974)
_SCENE_CLOCK = re.compile(r"(?:[0-9]{6}|[0-9]{2}:[0-9]{2}:[0-9]{2})(?:\.[0-9]+)?")
_CLOCK_ROUNDOFF_S = 1e-9
_FIXED_LABEL = QUALITY_LABELS[FIXED_QUALITY]


@dataclass(frozen=True)
class SceneWindow:
    """An inclusive scene interval expressed in UTC seconds of day."""

    name: str
    start_s: float
    end_s: float

    def contains(self, time_s: float) -> bool:
        time = time_s % SECONDS_PER_DAY
        after_start = time >= self.start_s - _CLOCK_ROUNDOFF_S
        before_end = time <= self.end_s + _CLOCK_ROUNDOFF_S
        if self.start_s <= self.end_s:
            return after_start and before_end
        return after_start or before_end


def _scene_clock_s(field: str) -> float:
    if _SCENE_CLOCK.fullmatch(field) is None:
        raise ValueError("expected HHMMSS or HH:MM:SS")
    clock = field.replace(":", "")
    if clock[4:6] == "60":
        raise ValueError("seconds must be below 60")
    return parse_nmea_time(clock)


def load_scenes(path: Path, *, leap_seconds: float = 18.0) -> list[SceneWindow]:
    """Load optional-ID scene rows in UTC or GPS time, in file order."""
    if not math.isfinite(leap_seconds):
        raise AccuracyInputError("leap_seconds must be finite")
    try:
        try:
            contents = path.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError:
            contents = path.read_text(encoding="gb18030")
    except (OSError, UnicodeError) as exc:
        raise AccuracyInputError(f"Cannot read scene file: {exc}") from exc

    scenes = []
    for line_number, line in enumerate(contents.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 5 and fields[0]:
            fields = fields[1:]
        try:
            time_system, start, end, name = fields
            time_system = time_system.lower()
            if time_system not in ("utc", "gpst") or not name:
                raise ValueError
            offset = leap_seconds if time_system == "gpst" else 0.0
            scenes.append(SceneWindow(
                name, (_scene_clock_s(start) - offset) % SECONDS_PER_DAY,
                (_scene_clock_s(end) - offset) % SECONDS_PER_DAY,
            ))
        except ValueError as exc:
            raise AccuracyInputError(f"Malformed scene row at line {line_number}") from exc
    return scenes


@dataclass(frozen=True)
class EpochError:
    """Position and motion errors for one matched epoch."""

    time: float
    quality: str
    horizontal_m: float
    vertical_m: float
    reference: TrackPoint
    speed_mps: float | None
    heading_deg: float | None
    along_track_m: float | None = None
    cross_track_m: float | None = None

    @property
    def abs_vertical_m(self) -> float:
        return abs(self.vertical_m)


def _shortest_angle_diff_deg(estimate: float, reference: float) -> float:
    return abs(signed_angle_delta_deg(reference, estimate))


def _position_error(
    epoch: PositionEpoch, reference: PositionEpoch, truth_is_orthometric: bool,
    estimate_heading: float | None,
) -> EpochError:
    origin = reference.point
    if truth_is_orthometric and epoch.geoid_m:
        origin = origin.copy()
        height = origin["alt_m"]
        assert height is not None
        origin["alt_m"] = height + epoch.geoid_m
    _, (east, north, up) = relative_enu([origin, epoch.point])
    speed_error = (
        abs(epoch.speed_mps - reference.speed_mps)
        if epoch.speed_mps is not None and reference.speed_mps is not None else None
    )
    heading_error = (
        _shortest_angle_diff_deg(estimate_heading, reference.heading_deg)
        if estimate_heading is not None and reference.heading_deg is not None else None
    )
    along_track = cross_track = None
    if reference.heading_deg is not None:
        heading_rad = math.radians(reference.heading_deg)
        sin_h, cos_h = math.sin(heading_rad), math.cos(heading_rad)
        along_track = abs(east * sin_h + north * cos_h)
        cross_track = abs(east * cos_h - north * sin_h)
    return EpochError(
        epoch.time, epoch.point["quality_label"], math.hypot(east, north), up, reference.point,
        speed_error if speed_error is not None and math.isfinite(speed_error) else None, heading_error,
        along_track, cross_track,
    )


def error_summary(
    values: Sequence[float], *, percentiles: Sequence[int] = (),
) -> dict[str, int | float | None]:
    """Summarize finite absolute errors with linearly interpolated percentiles."""
    ordered = sorted(values)
    count = len(ordered)
    metrics: dict[str, int | float | None] = {"count": count, "rms": None, "max": None}
    if count:
        rms = math.sqrt(sum(value * value for value in values) / count)
        if math.isinf(rms):
            scale = max(abs(ordered[0]), abs(ordered[-1]))
            rms = scale * math.sqrt(sum((value / scale) ** 2 for value in values) / count)
        metrics["rms"] = round(rms, 3)
        metrics["max"] = round(ordered[-1], 3)
    probabilities = {
        **{f"sigma{index}": probability for index, probability in enumerate(_SIGMA_PROBABILITIES, 1)},
        **{f"p{percentile}": percentile / 100.0 for percentile in percentiles},
    }
    metrics.update({
        name: weighted_percentile(ordered, probability, digits=3)
        for name, probability in probabilities.items()
    })
    return metrics


def _error_metrics(
    errors: list[EpochError], *, vertical_key: str = "vertical_m",
) -> dict[str, object]:
    speeds = [error.speed_mps for error in errors if error.speed_mps is not None]
    headings = [error.heading_deg for error in errors if error.heading_deg is not None]
    along_tracks = [error.along_track_m for error in errors if error.along_track_m is not None]
    cross_tracks = [error.cross_track_m for error in errors if error.cross_track_m is not None]
    return {
        "horizontal_m": error_summary(
            [error.horizontal_m for error in errors], percentiles=_HORIZONTAL_PERCENTILES,
        ),
        vertical_key: error_summary(
            [error.abs_vertical_m for error in errors], percentiles=_VERTICAL_PERCENTILES,
        ),
        "along_track_m": error_summary(along_tracks) if along_tracks else None,
        "cross_track_m": error_summary(cross_tracks) if cross_tracks else None,
        "speed_mps": error_summary(speeds) if speeds else None,
        "heading_deg": error_summary(headings) if headings else None,
    }


def _fixed_errors(errors: list[EpochError]) -> list[EpochError]:
    return [error for error in errors if error.quality == _FIXED_LABEL]


def _fixed_rate_valid_pct(fixed_count: int, matched_count: int) -> float | None:
    return round(fixed_count * 100.0 / matched_count, 3) if matched_count else None


def _scene_summary(scene: SceneWindow, errors: list[EpochError]) -> dict[str, object]:
    matched = [error for error in errors if scene.contains(error.time)]
    fixed = _fixed_errors(matched)
    return {
        "name": scene.name,
        "start_utc": format_clock_time(round(scene.start_s, 3)),
        "end_utc": format_clock_time(round(scene.end_s, 3)),
        "matched_epochs": len(matched),
        "fixed_rate_valid_pct": _fixed_rate_valid_pct(len(fixed), len(matched)),
        "all": _error_metrics(matched),
        "fixed": _error_metrics(fixed) if fixed else None,
    }


def _by_quality(errors: list[EpochError]) -> dict[str, dict[str, object]]:
    groups: dict[str, list[float]] = defaultdict(list)
    for error in errors:
        groups[error.quality].append(error.horizontal_m)
    result = {}
    for quality, values in sorted(groups.items()):
        metrics = error_summary(values, percentiles=(95,))
        result[quality] = {
            "count": metrics["count"],
            "h_rms_m": metrics["rms"],
            "h_p95_m": metrics["p95"],
            "h_max_m": metrics["max"],
        }
    return result


def error_spans(
    errors: Sequence[EpochError | None], predicate: Callable[[EpochError], bool],
) -> Iterator[list[EpochError]]:
    """Yield contiguous spans of matched epochs satisfying predicate."""
    span: list[EpochError] = []
    for error in chain(errors, (None,)):
        if error is not None and predicate(error):
            span.append(error)
        elif span:
            yield span
            span = []


def span_summary(span: Sequence[EpochError]) -> dict[str, object]:
    """Summarize the UTC time bounds and epoch count of a non-empty span."""
    return {
        "start_utc": format_clock_time(round(span[0].time, 3)),
        "end_utc": format_clock_time(round(span[-1].time, 3)),
        "duration_s": round(span[-1].time - span[0].time, 3),
        "epoch_count": len(span),
    }


def _excursions(
    errors: list[EpochError | None], threshold: float | None
) -> list[dict[str, object]]:
    if threshold is None:
        return []
    return [
        {
            **span_summary(span),
            "max_horizontal_m": round(max(epoch.horizontal_m for epoch in span), 3),
            "qualities": sorted({epoch.quality for epoch in span}),
        }
        for span in error_spans(errors, lambda error: error.horizontal_m > threshold)
    ]


def _ppp_metrics(
    errors: list[EpochError | None],
    start_time: float,
    convergence_threshold_m: float,
    convergence_window_s: float,
    step_jump_threshold_m: float,
) -> dict[str, object]:
    span_start = convergence_time = None
    previous = None
    step_jump_count = 0
    max_step_jump_m = None
    for current in errors:
        if current is None or current.horizontal_m > convergence_threshold_m:
            span_start = None
        elif convergence_time is None:
            if span_start is None:
                span_start = current.time
            if current.time - span_start >= convergence_window_s:
                convergence_time = round(span_start - start_time, 3)
        if previous is not None and current is not None:
            jump_m = abs(current.horizontal_m - previous.horizontal_m)
            if jump_m > step_jump_threshold_m:
                step_jump_count += 1
                max_step_jump_m = max(jump_m, max_step_jump_m or 0.0)
        previous = current
    return {
        "convergence_threshold_m": convergence_threshold_m,
        "convergence_window_s": convergence_window_s,
        "converged": convergence_time is not None,
        "convergence_time_s": convergence_time,
        "step_jump_threshold_m": step_jump_threshold_m,
        "step_jump_count": step_jump_count,
        "max_step_jump_m": round(max_step_jump_m, 3) if max_step_jump_m is not None else None,
    }


def _heading_metrics(
    estimate: Sequence[HeadingEpoch], truth: Sequence[HeadingEpoch], tolerance: float,
    matched_position_epochs: int,
) -> dict[str, object]:
    references = match_truth_headings((epoch.time_s for epoch in estimate), truth, tolerance)
    angular_errors = [
        _shortest_angle_diff_deg(epoch.heading_deg, reference.heading_deg)
        for epoch, reference in zip(estimate, references)
        if reference is not None
    ]
    metrics = error_summary(angular_errors, percentiles=(95,))
    return {
        "estimate_heading_epochs": len(estimate),
        "matched_heading_epochs": len(angular_errors),
        "heading_availability_pct": (
            round(len(angular_errors) / matched_position_epochs * 100.0, 2)
            if matched_position_epochs > 0 else None
        ),
        "heading_rms_deg": metrics["rms"],
        "heading_p95_deg": metrics["p95"],
        "heading_max_deg": metrics["max"],
    }


def evaluate_accuracy(
    nmea_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    error_threshold_m: float | None = None,
    input_format: str = "auto",
    stream: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    mode: str | None = None,
    convergence_threshold_m: float = 0.5,
    convergence_window_s: float = 30.0,
    step_jump_threshold_m: float = 0.5,
) -> dict[str, object]:
    """Return an accuracy report using a truth track or one static point.

    Position references interpolate across truth gaps of at most one second.
    Outside these intervals, the nearest truth epoch must be within tolerance.
    Static coordinates are latitude and longitude in degrees and ellipsoidal
    height in meters. An excursion ends at an unmatched or in-threshold fix.
    Scene and fixed-only statistics use matched position epochs. A heading
    file supplies estimate heading for matched epochs when provided.
    """
    report, _, _ = analyze_accuracy(
        nmea_path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format,
        leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
        error_threshold_m=error_threshold_m, input_format=input_format, stream=stream,
        heading_path=heading_path, scenes_path=scenes_path, preloaded_truth=preloaded_truth,
        preloaded_scenes=preloaded_scenes, mode=mode, convergence_threshold_m=convergence_threshold_m,
        convergence_window_s=convergence_window_s, step_jump_threshold_m=step_jump_threshold_m,
    )
    return report


@dataclass(frozen=True)
class _AccuracyOptions:
    truth_format: str
    leap_seconds: float
    time_tolerance_s: float
    error_threshold_m: float | None
    input_format: str
    stream: str
    mode: str | None
    convergence_threshold_m: float
    convergence_window_s: float
    step_jump_threshold_m: float


def _validate_accuracy_inputs(
    truth_path: Path | None,
    static_lla: tuple[float, float, float] | None,
    preloaded_truth: LoadedTruth | None,
    options: _AccuracyOptions,
    *,
    valid_formats: Sequence[str] = POSITIONING_FORMATS,
    valid_streams: Sequence[str] = VALID_STREAMS,
    valid_modes: Sequence[str] = VALID_MODES,
) -> PositionEpoch | None:
    has_truth = truth_path is not None or preloaded_truth is not None
    if has_truth == (static_lla is not None):
        raise AccuracyInputError("Provide exactly one of truth_path and static_lla")
    if preloaded_truth is None and truth_path is not None and options.truth_format not in TRUTH_FORMATS:
        raise AccuracyInputError(f"Unsupported truth format: {options.truth_format}")
    if preloaded_truth is not None and options.mode == "ort" and not preloaded_truth.includes_headings:
        raise AccuracyInputError("preloaded_truth must include headings for ort mode")
    if options.input_format not in valid_formats:
        raise AccuracyInputError(f"Unsupported input format: {options.input_format}")
    if options.stream not in valid_streams:
        raise AccuracyInputError(f"Unsupported positioning stream: {options.stream}")
    if options.mode is not None and options.mode not in valid_modes:
        raise AccuracyInputError(f"Unsupported accuracy mode: {options.mode}")
    if has_truth and not math.isfinite(options.leap_seconds):
        raise AccuracyInputError("leap_seconds must be finite")
    if not math.isfinite(options.time_tolerance_s) or options.time_tolerance_s < 0.0:
        raise AccuracyInputError("time_tolerance_s must be finite and non-negative")
    error_threshold_m = options.error_threshold_m
    if error_threshold_m is not None and (
        not math.isfinite(error_threshold_m) or error_threshold_m <= 0.0
    ):
        raise AccuracyInputError("error_threshold_m must be finite and positive")
    if options.mode == "ppp":
        for name, value in (
            ("convergence_threshold_m", options.convergence_threshold_m),
            ("convergence_window_s", options.convergence_window_s),
            ("step_jump_threshold_m", options.step_jump_threshold_m),
        ):
            if not math.isfinite(value) or value < 0.0:
                raise AccuracyInputError(f"{name} must be finite and non-negative")

    if static_lla is None:
        return None
    try:
        return reference_epoch(0.0, *static_lla)
    except (TypeError, ValueError) as exc:
        raise AccuracyInputError(f"Invalid static_lla: {exc}") from exc


def _load_accuracy_inputs(
    nmea_path: Path,
    *,
    truth_path: Path | None,
    heading_path: Path | None,
    scenes_path: Path | None,
    preloaded_truth: LoadedTruth | None,
    preloaded_scenes: Sequence[SceneWindow] | None,
    options: _AccuracyOptions,
    position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
    heading_loader: Callable[..., list[HeadingEpoch]] = load_headings,
) -> tuple[str, list[PositionEpoch], list[HeadingEpoch], LoadedTruth | None, Sequence[SceneWindow] | None]:
    leap_seconds = options.leap_seconds
    try:
        scenes = preloaded_scenes
        if scenes is None and scenes_path is not None:
            scenes = load_scenes(scenes_path, leap_seconds=leap_seconds)
        resolved_format, estimate = position_loader(
            nmea_path, input_format=options.input_format, leap_seconds=leap_seconds, stream=options.stream,
        )
        estimate_headings: list[HeadingEpoch] = []
        if heading_path is not None or options.mode == "ort":
            heading_source = heading_path if heading_path is not None else nmea_path
            try:
                estimate_headings = heading_loader(heading_source, leap_seconds=leap_seconds)
            except OSError as exc:
                if heading_path is not None:
                    raise AccuracyInputError(f"Cannot read heading input: {exc}") from exc
                raise
        if preloaded_truth is None and truth_path is not None:
            preloaded_truth = load_truth(
                truth_path,
                truth_format=options.truth_format,
                leap_seconds=leap_seconds,
                time_tolerance_s=options.time_tolerance_s,
                include_headings=options.mode == "ort",
            )
    except OSError as exc:
        raise AccuracyInputError(f"Cannot read accuracy input: {exc}") from exc
    except AccuracyInputError:
        raise
    except ValueError as exc:
        raise AccuracyInputError(str(exc)) from exc
    return resolved_format, estimate, estimate_headings, preloaded_truth, scenes


def _mode_metrics(
    mode: str | None,
    time_tolerance_s: float,
    convergence_threshold_m: float,
    convergence_window_s: float,
    step_jump_threshold_m: float,
    estimate: list[PositionEpoch],
    errors: list[EpochError | None],
    by_quality: dict[str, dict[str, object]],
    estimate_headings: Sequence[HeadingEpoch],
    truth_headings: Sequence[HeadingEpoch],
    matched_count: int,
) -> dict[str, object] | None:
    if mode == "rtk":
        fixed_epochs = sum(epoch.point["quality_label"] == _FIXED_LABEL for epoch in estimate)
        return {
            "fixed_epochs": fixed_epochs,
            "fixed_rate_pct": round(fixed_epochs * 100.0 / len(estimate), 3) if estimate else None,
            "fixed_h_p95_m": by_quality.get(_FIXED_LABEL, {}).get("h_p95_m"),
        }
    if mode == "ppp":
        return _ppp_metrics(
            errors, estimate[0].time if estimate else 0.0,
            convergence_threshold_m, convergence_window_s, step_jump_threshold_m,
        )
    if mode == "ort":
        return _heading_metrics(estimate_headings, truth_headings, time_tolerance_s, matched_count)
    return None


def evaluate_loaded_accuracy(
    nmea_path: Path,
    estimate: list[PositionEpoch],
    *,
    resolved_format: str,
    effective_stream: str,
    estimate_headings: Sequence[HeadingEpoch] = (),
    use_estimate_headings: bool = False,
    loaded_truth: LoadedTruth | None = None,
    static_lla: tuple[float, float, float] | None = None,
    static_epoch: PositionEpoch | None = None,
    reference_path: Path | None = None,
    scenes: Sequence[SceneWindow] | None = None,
    time_tolerance_s: float = 0.05,
    error_threshold_m: float | None = None,
    mode: str | None = None,
    convergence_threshold_m: float = 0.5,
    convergence_window_s: float = 30.0,
    step_jump_threshold_m: float = 0.5,
) -> tuple[dict[str, object], list[EpochError | None]]:
    """Compute the accuracy report and per-epoch errors from preloaded inputs."""
    if loaded_truth is not None:
        references = match_truth_positions((epoch.time for epoch in estimate), loaded_truth.epochs, time_tolerance_s)
    else:
        references = (static_epoch for _ in estimate)
    truth_is_orthometric = loaded_truth.is_orthometric if loaded_truth is not None else False

    headings = (
        headings_at_positions(estimate, estimate_headings, time_tolerance_s)
        if use_estimate_headings else (epoch.heading_deg for epoch in estimate)
    )
    errors = [
        _position_error(epoch, reference, truth_is_orthometric, heading) if reference is not None else None
        for epoch, reference, heading in zip(estimate, references, headings)
    ]
    matched = [error for error in errors if error is not None]
    fixed = _fixed_errors(matched)
    by_quality = _by_quality(matched)
    report: dict[str, object] = {
        "schema_version": "1.0",
        "status": "ok" if matched else "no_matched_epochs",
        "input_format": resolved_format,
        "mode": mode,
        "mode_metrics": _mode_metrics(
            mode, time_tolerance_s, convergence_threshold_m, convergence_window_s,
            step_jump_threshold_m, estimate, errors, by_quality, estimate_headings,
            loaded_truth.headings if loaded_truth is not None else (), len(matched),
        ),
        "reference": {
            "mode": "truth_track" if loaded_truth is not None else "static_point",
            "path": str(reference_path) if reference_path is not None else None,
            "format": loaded_truth.truth_format if loaded_truth is not None else None,
            "static_lla": list(static_lla) if static_lla is not None else None,
        },
        "input": {
            "nmea_path": str(nmea_path),
            "stream": effective_stream,
            "nmea_epochs": len(estimate),
            "truth_epochs": len(loaded_truth.epochs) if loaded_truth is not None else None,
            "matched_epochs": len(matched),
            "unmatched_nmea_epochs": len(estimate) - len(matched),
            "time_tolerance_s": time_tolerance_s,
        },
        "overall": _error_metrics(matched, vertical_key="vertical_abs_m"),
        "fixed_overall": {
            "matched_epochs": len(fixed),
            "fixed_rate_valid_pct": _fixed_rate_valid_pct(len(fixed), len(matched)),
            **_error_metrics(fixed),
        } if fixed else None,
        "scenes": [_scene_summary(scene, matched) for scene in scenes] if scenes is not None else None,
        "by_quality": by_quality,
        "excursions": _excursions(errors, error_threshold_m),
        "error_threshold_m": error_threshold_m,
        "limitations": list(ACCURACY_NMEA_LIMITATIONS),
    }
    return report, errors


def analyze_accuracy(
    nmea_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    error_threshold_m: float | None = None,
    input_format: str = "auto",
    stream: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    mode: str | None = None,
    convergence_threshold_m: float = 0.5,
    convergence_window_s: float = 30.0,
    step_jump_threshold_m: float = 0.5,
    valid_formats: Sequence[str] = POSITIONING_FORMATS,
    valid_streams: Sequence[str] = VALID_STREAMS,
    valid_modes: Sequence[str] = VALID_MODES,
    position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
    heading_loader: Callable[..., list[HeadingEpoch]] = load_headings,
    stream_resolver: Callable[[str, str | None, str], str] | None = None,
    mode_evaluator: Callable[[str | None], str | None] | None = None,
    limitations_for_format: Callable[[str], Sequence[str]] | None = None,
) -> tuple[dict[str, object], list[PositionEpoch], list[EpochError | None]]:
    """Validate inputs, load positioning/truth data, and compute accuracy results."""
    options = _AccuracyOptions(
        truth_format=truth_format, leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
        error_threshold_m=error_threshold_m, input_format=input_format, stream=stream, mode=mode,
        convergence_threshold_m=convergence_threshold_m, convergence_window_s=convergence_window_s,
        step_jump_threshold_m=step_jump_threshold_m,
    )
    static_epoch = _validate_accuracy_inputs(
        truth_path, static_lla, preloaded_truth, options,
        valid_formats=valid_formats, valid_streams=valid_streams, valid_modes=valid_modes,
    )
    reference_path = preloaded_truth.path if preloaded_truth is not None else truth_path
    resolved_format, estimate, estimate_headings, loaded_truth, scenes = _load_accuracy_inputs(
        nmea_path, truth_path=truth_path, heading_path=heading_path, scenes_path=scenes_path,
        preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes, options=options,
        position_loader=position_loader, heading_loader=heading_loader,
    )
    effective_stream = stream_resolver(stream, mode, input_format) if stream_resolver is not None else stream
    evaluated_mode = mode_evaluator(mode) if mode_evaluator is not None else mode
    report, errors = evaluate_loaded_accuracy(
        nmea_path,
        estimate,
        resolved_format=resolved_format,
        effective_stream=effective_stream,
        estimate_headings=estimate_headings,
        use_estimate_headings=heading_path is not None,
        loaded_truth=loaded_truth,
        static_lla=static_lla,
        static_epoch=static_epoch,
        reference_path=reference_path,
        scenes=scenes,
        time_tolerance_s=time_tolerance_s,
        error_threshold_m=error_threshold_m,
        mode=evaluated_mode,
        convergence_threshold_m=convergence_threshold_m,
        convergence_window_s=convergence_window_s,
        step_jump_threshold_m=step_jump_threshold_m,
    )
    if limitations_for_format is not None:
        report["limitations"] = list(limitations_for_format(resolved_format))
    return report, estimate, errors


def _enu_columns(
    points: list[TrackPoint], *, origin: TrackPoint | None = None,
) -> tuple[list[float], list[float]]:
    coordinates = relative_enu(points if origin is None else [origin, *points])
    if origin is not None:
        next(coordinates)
    east_m, north_m = [], []
    for east, north, _ in coordinates:
        east_m.append(round(east, 4))
        north_m.append(round(north, 4))
    return east_m, north_m


def position_series(
    points: list[TrackPoint], *, origin: TrackPoint | None = None,
) -> dict[str, object]:
    """Build aligned epoch and local ENU columns with optional reference fields."""
    east_m, north_m = _enu_columns(points, origin=origin)
    return {
        "time_s": [point["time_s"] for point in points],
        "utc": [point["utc"] for point in points],
        "quality": [point["quality_label"] for point in points],
        "satellite_count": [point["satellite_count"] for point in points],
        "diff_age_s": [point.get("diff_age_s") for point in points],
        "east_m": east_m,
        "north_m": north_m,
        "ref_east_m": None,
        "ref_north_m": None,
        "horizontal_m": None,
        "vertical_m": None,
        "along_track_m": None,
        "cross_track_m": None,
        "speed_mps": None,
        "heading_deg": None,
    }


def build_accuracy_series(
    report: dict[str, object],
    estimate: list[PositionEpoch],
    errors: list[EpochError | None],
    *,
    route_origin: TrackPoint | None = None,
) -> dict[str, object]:
    """Assemble aligned ENU series and report metadata from evaluated epochs."""
    points: list[TrackPoint] = []
    matched: list[EpochError] = []
    for epoch, error in zip(estimate, errors):
        if error is not None:
            points.append(epoch.point)
            matched.append(error)
    references = [error.reference for error in matched]
    series = position_series(points, origin=references[0] if references else None)
    ref_east_m, ref_north_m = _enu_columns(references)
    series.update(
        ref_east_m=ref_east_m,
        ref_north_m=ref_north_m,
        horizontal_m=[error.horizontal_m for error in matched],
        vertical_m=[error.vertical_m for error in matched],
        along_track_m=[error.along_track_m for error in matched],
        cross_track_m=[error.cross_track_m for error in matched],
        speed_mps=[error.speed_mps for error in matched],
        heading_deg=[error.heading_deg for error in matched],
    )
    input_meta = as_dict(report["input"])
    reference_meta = as_dict(report["reference"])
    result: dict[str, object] = {
        "schema_version": "1.0",
        "has_truth": True,
        "mode": report["mode"],
        "input_path": input_meta["nmea_path"],
        "reference_path": reference_meta["path"],
        "total_epochs": len(estimate),
        "matched_epochs": len(matched),
        "summary": report,
        "series": series,
    }
    if route_origin is not None:
        result["route"] = position_series([epoch.point for epoch in estimate], origin=route_origin)
    return result


def collect_accuracy_series(
    nmea_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    input_format: str = "auto",
    stream: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    mode: str | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    error_threshold_m: float | None = None,
    route_origin: TrackPoint | None = None,
) -> dict[str, object]:
    """Return all matched epochs in one ENU frame and the complete accuracy report."""
    summary, estimate, errors = analyze_accuracy(
        nmea_path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format,
        leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
        error_threshold_m=error_threshold_m, input_format=input_format, stream=stream,
        heading_path=heading_path, scenes_path=scenes_path, preloaded_truth=preloaded_truth,
        preloaded_scenes=preloaded_scenes, mode=mode,
    )
    return build_accuracy_series(summary, estimate, errors, route_origin=route_origin)
