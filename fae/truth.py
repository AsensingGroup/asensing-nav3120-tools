"""Load truth tracks and align their reference epochs to positioning times."""

from __future__ import annotations

import math
from bisect import bisect_left
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from typing import Generic, NamedTuple, TypeVar

from .geo import TrackPoint
from .nmea import (
    FIXED_QUALITY,
    QUALITY_LABELS,
    SECONDS_PER_DAY,
    format_clock_time,
    nearest_clock_day_offset_s,
    unwrap_time,
)
from .positioning import HeadingEpoch, PositionEpoch, horizontal_speed_mps, parse_nmea_measurements

TRUTH_FORMATS = ("auto", "nmea", "pos320", "100c", "ie")
_CLOCK_ROUNDOFF_S = 1e-9
_FIXED_LABEL = QUALITY_LABELS[FIXED_QUALITY]


class AccuracyInputError(ValueError):
    """The inputs do not define a supported accuracy comparison."""


@dataclass(frozen=True)
class LoadedTruth:
    """Preloaded reference track for repeated evaluations against one truth file."""

    path: Path
    truth_format: str
    epochs: tuple[PositionEpoch, ...]
    headings: tuple[HeadingEpoch, ...]
    is_orthometric: bool
    includes_headings: bool = False


def _numeric_fields(line: str) -> list[str] | None:
    fields = line.split()
    if not fields or not fields[0][0].isdigit():
        return None
    try:
        float(fields[0])
    except ValueError:
        return None
    return fields


def _detect_direct_format(fields: list[str]) -> str:
    if len(fields) < 11:
        raise ValueError("The first numeric truth row has too few fields")
    if len(fields) < 15:
        return "pos320"
    lat_deg, lat_min, lat_sec, lon_deg, lon_min, lon_sec = map(float, fields[1:7])
    looks_like_ie = (
        abs(lat_deg - round(lat_deg)) < 1e-9
        and abs(lat_min) < 60.0
        and abs(lat_sec) < 60.0
        and abs(lon_deg - round(lon_deg)) < 1e-9
        and abs(lon_min) < 60.0
        and abs(lon_sec) < 60.0
    )
    return "ie" if looks_like_ie else "pos320"


def _signed_dms(degrees: float, minutes: float, seconds: float) -> float:
    magnitude = abs(degrees) + abs(minutes) / 60.0 + abs(seconds) / 3600.0
    return math.copysign(magnitude, degrees)


def reference_epoch(
    time: float, latitude: float, longitude: float, altitude: float,
    *, speed_mps: float | None = None, heading_deg: float | None = None,
) -> PositionEpoch:
    """Build a fixed reference epoch from valid coordinates."""
    if not (
        -90.0 <= latitude <= 90.0
        and -180.0 <= longitude <= 180.0
        and math.isfinite(altitude)
    ):
        raise ValueError("Reference position must have valid latitude, longitude and height")
    return PositionEpoch({
        "time_s": time,
        "utc": format_clock_time(time),
        "lat_deg": latitude,
        "lon_deg": longitude,
        "alt_m": altitude,
        "quality": FIXED_QUALITY,
        "quality_label": _FIXED_LABEL,
        "satellite_count": None,
    }, source="reference", speed_mps=speed_mps, heading_deg=heading_deg)


def _direct_epoch(
    fields: list[str], truth_format: str, leap_seconds: float, previous_time: float | None,
    motion_columns: _TruthMotionColumns,
) -> PositionEpoch:
    utc = float(fields[0]) - leap_seconds
    if not math.isfinite(utc):
        raise ValueError("Truth time of week and UTC offset must yield a finite time")
    if truth_format == "ie":
        if len(fields) < 15:
            raise ValueError("An Inertial Explorer row has fewer than 15 fields")
        latitude = _signed_dms(*map(float, fields[1:4]))
        longitude = _signed_dms(*map(float, fields[4:7]))
        altitude = float(fields[7])
    else:
        if len(fields) < 11:
            raise ValueError("A POS320 row has fewer than 11 fields")
        latitude, longitude, altitude = map(float, fields[1:4])
    time = unwrap_time(utc % SECONDS_PER_DAY, previous_time)
    vn = _finite_field(fields, motion_columns.vnorth)
    ve = _finite_field(fields, motion_columns.veast)
    return reference_epoch(
        time, latitude, longitude, altitude,
        speed_mps=horizontal_speed_mps(vn, ve) if vn is not None and ve is not None else None,
        heading_deg=_finite_field(fields, motion_columns.heading),
    )


_MOTION_HEADER_NAMES = {
    alias: quantity
    for quantity, aliases in (
        ("heading", ("heading", "azimuth", "yaw")),
        ("vnorth", ("vnorth", "velnorth", "veln", "vn")),
        ("veast", ("veast", "veleast", "vele", "ve")),
    )
    for alias in aliases
}
_DMS_HEADER_NAMES = frozenset({"latitude", "lat", "longitude", "lon", "long"})
_ELLIPSOIDAL_HEIGHT_NAMES = frozenset({
    "hell", "ellheight", "heightell", "ellipsoidal", "ellipsoidalheight", "ellh",
})
_ORTHOMETRIC_HEIGHT_NAMES = frozenset({
    "hmsl", "hortho", "msl", "ortho", "orthometric", "orthometricheight", "altitude",
})


def _iter_header_columns(line: str, truth_format: str) -> Iterator[tuple[str, int, bool]]:
    offset = 0
    for token in line.split():
        name = token.partition("(")[0].lower().replace("-", "").replace("_", "")
        is_coordinate = name in _DMS_HEADER_NAMES
        yield name, offset, is_coordinate
        offset += 3 if truth_format == "ie" and is_coordinate else 1


def _truth_is_orthometric(header_lines: list[str], truth_format: str) -> bool:
    if truth_format != "ie":
        return False
    for line in header_lines:
        coordinate_columns = 0
        height_name = None
        for name, offset, is_coordinate in _iter_header_columns(line, truth_format):
            if offset == 7:
                height_name = name
            coordinate_columns += is_coordinate
        if coordinate_columns >= 2 and height_name is not None:
            if height_name in _ELLIPSOIDAL_HEIGHT_NAMES:
                return False
            if height_name in _ORTHOMETRIC_HEIGHT_NAMES:
                return True
    return True


@dataclass(frozen=True)
class _TruthMotionColumns:
    heading: int | None = None
    vnorth: int | None = None
    veast: int | None = None


def _truth_motion_columns(
    header_lines: list[str], truth_format: str, row_width: int,
) -> _TruthMotionColumns:
    motion_columns = None
    for line in header_lines:
        columns: dict[str, int] = {}
        coordinate_columns = 0
        for name, offset, is_coordinate in _iter_header_columns(line, truth_format):
            if (quantity := _MOTION_HEADER_NAMES.get(name)) is not None:
                columns.setdefault(quantity, offset)
            coordinate_columns += is_coordinate
        if coordinate_columns >= 2:
            return _TruthMotionColumns(**columns)
        if columns and motion_columns is None:
            motion_columns = _TruthMotionColumns(**columns)
    if motion_columns is not None:
        return motion_columns
    # The compact layouts place heading after the velocity columns.
    if truth_format == "ie":
        return _TruthMotionColumns(heading=14 if row_width == 15 else 8, vnorth=12, veast=13)
    return _TruthMotionColumns(heading=10 if row_width < 17 else 4, vnorth=8, veast=9)


def _finite_field(fields: list[str], column: int | None) -> float | None:
    if column is None or column >= len(fields):
        return None
    try:
        value = float(fields[column])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _nmea_truth(
    lines: Iterable[str], filename: str, leap_seconds: float, tolerance: float,
) -> tuple[str, list[PositionEpoch], list[HeadingEpoch], bool]:
    positions, headings = parse_nmea_measurements(lines, filename=filename, heading_leap_seconds=leap_seconds)
    if headings:
        positions = [
            replace(epoch, heading_deg=heading) if heading is not None else epoch
            for epoch, heading in zip(positions, headings_at_positions(positions, headings, tolerance))
        ]
    return "nmea", positions, headings, False


_Epoch = TypeVar("_Epoch", PositionEpoch, HeadingEpoch)


class _OrderedTimeSeries(Generic[_Epoch]):
    """Keep the first epoch per timestamp, with a fast path for ordered input."""

    def __init__(self, timestamp: Callable[[_Epoch], float]) -> None:
        self._timestamp = timestamp
        self._ordered: list[_Epoch] = []
        self._by_time: dict[float, _Epoch] | None = None
        self.latest_time: float | None = None

    def add(self, epoch: _Epoch) -> None:
        time = self._timestamp(epoch)
        previous = self.latest_time
        self.latest_time = time if previous is None else max(previous, time)
        if self._by_time is None:
            if previous is None or time > previous:
                self._ordered.append(epoch)
                return
            self._by_time = {self._timestamp(epoch): epoch for epoch in self._ordered}
            self._ordered.clear()
        self._by_time.setdefault(time, epoch)

    def sorted_epochs(self) -> list[_Epoch]:
        if self._by_time is None:
            return self._ordered
        return [self._by_time[time] for time in sorted(self._by_time)]


def _load_truth(
    path: Path, truth_format: str, leap_seconds: float, tolerance: float, *, include_headings: bool
) -> tuple[str, list[PositionEpoch], list[HeadingEpoch], bool]:
    selected = truth_format
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        if selected == "nmea":
            return _nmea_truth(stream, path.name, leap_seconds, tolerance)
        header_lines: list[str] = []
        first: list[str] | None = None
        for line in stream:
            if selected == "auto" and line.lstrip().startswith("$"):
                return _nmea_truth(
                    chain(header_lines, (line,), stream), path.name, leap_seconds, tolerance,
                )
            if (fields := _numeric_fields(line)) is not None:
                first = fields
                break
            if line.strip():
                header_lines.append(line)
        if first is None:
            if selected == "auto":
                raise AccuracyInputError("No supported truth records found")
            raise AccuracyInputError("No numeric truth rows were found")
        try:
            if selected == "auto":
                selected = _detect_direct_format(first)
            if selected == "100c":
                selected = "ie"
        except (OverflowError, ValueError) as exc:
            raise AccuracyInputError(f"Invalid first truth row: {exc}") from exc

        motion_columns = _truth_motion_columns(header_lines, selected, len(first))
        positions = _OrderedTimeSeries[PositionEpoch](lambda epoch: epoch.time)
        headings = _OrderedTimeSeries[HeadingEpoch](lambda epoch: epoch.time_s)

        def _record(epoch: PositionEpoch) -> None:
            positions.add(epoch)
            if include_headings and epoch.heading_deg is not None:
                headings.add(HeadingEpoch(epoch.time, epoch.heading_deg, source=selected))

        try:
            _record(_direct_epoch(first, selected, leap_seconds, None, motion_columns))
        except ValueError as exc:
            raise AccuracyInputError(f"Invalid first truth row: {exc}") from exc

        for line in stream:
            fields = line.split()
            if not fields or not fields[0][0].isdigit():
                continue
            try:
                epoch = _direct_epoch(fields, selected, leap_seconds, positions.latest_time, motion_columns)
            except ValueError:
                continue
            _record(epoch)

    return (
        selected, positions.sorted_epochs(), headings.sorted_epochs(),
        _truth_is_orthometric(header_lines, selected),
    )


def load_truth(
    path: Path,
    *,
    truth_format: str = "auto",
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    include_headings: bool = False,
) -> LoadedTruth:
    """Load and normalize a truth track once for reuse across multiple evaluations."""
    if truth_format not in TRUTH_FORMATS:
        raise AccuracyInputError(f"Unsupported truth format: {truth_format}")
    if not math.isfinite(leap_seconds):
        raise AccuracyInputError("leap_seconds must be finite")
    if not math.isfinite(time_tolerance_s) or time_tolerance_s < 0.0:
        raise AccuracyInputError("time_tolerance_s must be finite and non-negative")
    try:
        selected, epochs, headings, is_orthometric = _load_truth(
            path, truth_format, leap_seconds, time_tolerance_s, include_headings=include_headings,
        )
    except OSError as exc:
        raise AccuracyInputError(f"Cannot read accuracy input: {exc}") from exc
    except AccuracyInputError:
        raise
    except ValueError as exc:
        raise AccuracyInputError(str(exc)) from exc
    return LoadedTruth(
        path=path,
        truth_format=selected,
        epochs=tuple(epochs),
        headings=tuple(headings),
        is_orthometric=is_orthometric,
        includes_headings=include_headings,
    )


class _TruthMatch(NamedTuple):
    nearest_index: int
    delta_s: float
    bracket: tuple[int, float, float, float] | None


def _iter_nearest_truth(
    estimate_times: Iterable[float], truth: Sequence[_Epoch], timestamp: Callable[[_Epoch], float],
) -> Iterator[_TruthMatch | None]:
    if not truth:
        yield from (None for _ in estimate_times)
        return
    remaining = iter(estimate_times)
    first = next(remaining, None)
    if first is None:
        return
    shift = nearest_clock_day_offset_s(timestamp(truth[0]), first)
    truth_times = [timestamp(epoch) + shift for epoch in truth]
    for time in chain((first,), remaining):
        index = bisect_left(truth_times, time)
        before, after = max(index - 1, 0), min(index, len(truth_times) - 1)
        before_delta = abs(truth_times[before] - time)
        after_delta = abs(truth_times[after] - time)
        nearest, delta = (after, after_delta) if after_delta < before_delta else (before, before_delta)
        bracket = (
            (after, time - shift, time - truth_times[before], truth_times[after] - truth_times[before])
            if 0 < index < len(truth_times) else None
        )
        yield _TruthMatch(nearest, delta, bracket)


def match_truth_headings(
    estimate_times: Iterable[float],
    truth: Sequence[HeadingEpoch],
    tolerance: float,
) -> Iterator[HeadingEpoch | None]:
    """Find the nearest heading epoch within tolerance for each estimate time."""
    for match in _iter_nearest_truth(estimate_times, truth, lambda epoch: epoch.time_s):
        if match is None:
            yield None
            continue
        # Allow numerical roundoff in the subtraction of seconds-of-day values.
        within_tolerance = match.delta_s <= tolerance or math.isclose(
            match.delta_s, tolerance, rel_tol=0.0, abs_tol=_CLOCK_ROUNDOFF_S
        )
        yield truth[match.nearest_index] if within_tolerance else None


def signed_angle_delta_deg(a: float, b: float) -> float:
    """Return the signed angle from a to b in the range [-180, 180)."""
    return (b % 360.0 - a % 360.0 + 180.0) % 360.0 - 180.0


def _interpolate_angle_deg(a: float, b: float, alpha: float) -> float:
    return (a % 360.0 + alpha * signed_angle_delta_deg(a, b)) % 360.0


def _interpolate_truth_position(
    left: PositionEpoch, right: PositionEpoch, time: float, alpha: float,
) -> PositionEpoch:
    def linear(a: float, b: float) -> float:
        return a + alpha * (b - a)

    def optional_linear(a: float | None, b: float | None) -> float | None:
        return linear(a, b) if a is not None and b is not None else None

    point: TrackPoint = {
        **left.point,
        "time_s": time,
        "utc": format_clock_time(time),
        "lat_deg": linear(left.point["lat_deg"], right.point["lat_deg"]),
        "lon_deg": linear(left.point["lon_deg"], right.point["lon_deg"]),
        "alt_m": optional_linear(left.point["alt_m"], right.point["alt_m"]),
    }
    heading = (
        _interpolate_angle_deg(left.heading_deg, right.heading_deg, alpha)
        if left.heading_deg is not None and right.heading_deg is not None else None
    )
    return PositionEpoch(
        point, source="reference", speed_mps=optional_linear(left.speed_mps, right.speed_mps),
        heading_deg=heading,
    )


def match_truth_positions(
    estimate_times: Iterable[float],
    truth: Sequence[PositionEpoch],
    tolerance: float,
    max_gap_s: float = 1.0,
) -> Iterator[PositionEpoch | None]:
    """Interpolate across short truth gaps or match a nearby epoch within tolerance."""
    for match in _iter_nearest_truth(estimate_times, truth, lambda epoch: epoch.time):
        if match is None:
            yield None
            continue
        if match.delta_s <= _CLOCK_ROUNDOFF_S:
            yield truth[match.nearest_index]
            continue
        if match.bracket is not None:
            after, time, elapsed_s, gap_s = match.bracket
            if 0.0 < gap_s <= max_gap_s + _CLOCK_ROUNDOFF_S:
                yield _interpolate_truth_position(truth[after - 1], truth[after], time, elapsed_s / gap_s)
                continue
        yield truth[match.nearest_index] if match.delta_s <= tolerance + _CLOCK_ROUNDOFF_S else None


def headings_at_positions(
    positions: Iterable[PositionEpoch], headings: Sequence[HeadingEpoch], tolerance: float,
) -> Iterator[float | None]:
    """Return one matched heading angle or None per position."""
    references = match_truth_headings((epoch.time for epoch in positions), headings, tolerance)
    return (epoch.heading_deg if epoch is not None else None for epoch in references)
