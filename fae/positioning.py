"""Extract timestamped positions and headings from GNSS logs."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace
from math import hypot, isfinite
from pathlib import Path

from .geo import TrackPoint, parse_gga_position
from .nmea import (
    QUALITY_LABELS,
    SECONDS_PER_DAY,
    extract_nmea_sentences,
    format_clock_time,
    parse_nmea_time,
    split_sentence,
    unwrap_time,
    validated_nmea_fields,
)
from .protocols.rtcm import READ_SIZE, decode_rtcm_4074_receiver_info, rtcm_4074_subtype, rtcm_payloads

POSITIONING_FORMATS = ("auto", "nmea", "rtcm_4074")
VALID_STREAMS = ("auto", "gnss")

_KNOT_MPS = 0.514444
_NOVATEL_HEADING_TYPES = {"HEADINGA", "DUALANTENNAHEADINGA"}


class PositioningInputError(ValueError):
    """The requested positioning input format or stream is unsupported."""


@dataclass(frozen=True)
class PositionEpoch:
    """A positioning fix with ellipsoidal height and optional motion data."""

    point: TrackPoint
    geoid_m: float = 0.0
    source: str = "nmea_gga"
    speed_mps: float | None = None
    heading_deg: float | None = None

    @property
    def time(self) -> float:
        return self.point["time_s"]


@dataclass(frozen=True)
class HeadingEpoch:
    """A heading measurement on the unwrapped UTC timeline."""

    time_s: float
    heading_deg: float
    heading_std_deg: float | None = None
    source: str = "nmea_pashr"


def horizontal_speed_mps(vnorth_mps: float, veast_mps: float) -> float | None:
    """Return a finite horizontal speed from north and east velocities."""
    speed = hypot(vnorth_mps, veast_mps)
    return speed if isfinite(speed) else None


def parse_nmea_measurements(
    lines: Iterable[str], *, filename: str = "", heading_leap_seconds: float | None = None
) -> tuple[list[PositionEpoch], list[HeadingEpoch]]:
    """Read GGA and RMC in one pass, optionally collecting independent headings.

    GGA height is the antenna altitude plus the geoid separation. The filename
    is informational and does not affect parsing.
    """
    positions: dict[float, PositionEpoch] = {}
    speeds: dict[float, float] = {}
    headings: dict[float, HeadingEpoch] = {}
    previous_time = None
    previous_heading_time = None
    for line in lines:
        if heading_leap_seconds is None and "GGA," not in line and "RMC," not in line:
            continue
        sentence = line.strip()
        if heading_leap_seconds is not None:
            previous_heading_time = _record_heading(
                sentence, headings, heading_leap_seconds, previous_heading_time,
            )
        for nmea in extract_nmea_sentences(sentence):
            fields = validated_nmea_fields(nmea)
            if fields is None:
                continue
            kind = fields[0][-3:]
            if kind not in ("GGA", "RMC"):
                continue
            try:
                raw_time = parse_nmea_time(fields[1])
            except (IndexError, ValueError):
                continue
            if not (isfinite(raw_time) and raw_time >= 0.0):
                continue
            if kind == "RMC":
                if len(fields[0]) != 5:
                    continue
                try:
                    speed = float(fields[7]) * _KNOT_MPS
                except (IndexError, ValueError):
                    continue
                if isfinite(speed):
                    speeds.setdefault(unwrap_time(raw_time, previous_time), speed)
                continue
            try:
                geoid = float(fields[11] or 0.0) if len(fields) > 11 else 0.0
            except ValueError:
                continue
            if not isfinite(geoid):
                continue
            point = parse_gga_position(fields, raw_time, previous_time)
            if point is None or point["alt_m"] is None:
                continue
            altitude = point["alt_m"] + geoid
            if not isfinite(altitude):
                continue
            point["alt_m"] = altitude
            epoch = PositionEpoch(point, geoid)
            previous_time = epoch.time if previous_time is None else max(previous_time, epoch.time)
            positions.setdefault(epoch.time, epoch)
    return (
        [replace(positions[time], speed_mps=speeds[time]) if time in speeds else positions[time]
         for time in sorted(positions)],
        [headings[time] for time in sorted(headings)],
    )


def _load_nmea_positions(path: Path) -> list[PositionEpoch]:
    def _candidate_lines() -> Iterable[str]:
        with path.open("rb") as stream:
            for index, raw_line in enumerate(stream):
                if b"GGA," in raw_line or b"RMC," in raw_line:
                    encoding = "utf-8-sig" if index == 0 else "utf-8"
                    yield raw_line.decode(encoding, errors="replace")

    positions, _ = parse_nmea_measurements(_candidate_lines(), filename=path.name)
    return positions


def _gps_utc(time_ms: float, leap_seconds: float) -> float:
    if not isfinite(leap_seconds):
        raise ValueError("leap_seconds must be finite")
    return (time_ms * 1e-3 - leap_seconds) % SECONDS_PER_DAY


def _binary_position(
    raw_utc: float,
    previous_time: float | None,
    latitude: float,
    longitude: float,
    altitude: float,
    quality: tuple[int, str],
    source: str,
    geoid_m: float = 0.0,
    *,
    speed_mps: float | None = None,
    heading_deg: float | None = None,
    satellite_count: int | None = None,
    diff_age_s: float | None = None,
) -> PositionEpoch | None:
    if not (
        -90.0 <= latitude <= 90.0
        and -180.0 <= longitude <= 180.0
        and isfinite(geoid_m)
    ):
        return None
    time = unwrap_time(raw_utc, previous_time)
    quality_code, quality_label = quality
    return PositionEpoch({
        "time_s": time,
        "utc": format_clock_time(time),
        "lat_deg": latitude,
        "lon_deg": longitude,
        "alt_m": altitude,
        "quality": quality_code,
        "quality_label": quality_label,
        "satellite_count": satellite_count,
        "diff_age_s": diff_age_s,
    }, geoid_m=geoid_m, source=source, speed_mps=speed_mps, heading_deg=heading_deg)


def _load_rtcm_4074_positions(path: Path, leap_seconds: float) -> list[PositionEpoch]:
    positions: dict[float, PositionEpoch] = {}
    previous_time = None

    def _stream_chunks() -> Iterable[bytes]:
        with path.open("rb") as stream:
            yield from iter(lambda: stream.read(READ_SIZE), b"")

    for payload in rtcm_payloads(_stream_chunks()):
        if rtcm_4074_subtype(payload) != 0x0FF:
            continue
        rec = decode_rtcm_4074_receiver_info(payload)
        if rec is None or rec.lat_deg is None or rec.lon_deg is None or rec.hae_m is None:
            continue
        if (
            rec.utc_hour is not None and rec.utc_minute is not None and rec.utc_ms is not None
            and 0 <= rec.utc_hour < 24 and 0 <= rec.utc_minute < 60 and 0 <= rec.utc_ms < 61_000
        ):
            raw_utc = rec.utc_hour * 3600 + rec.utc_minute * 60 + rec.utc_ms * 1e-3
        elif rec.tow_ms is not None:
            raw_utc = _gps_utc(rec.tow_ms, leap_seconds)
        else:
            continue
        geoid_m = (rec.hae_m - rec.hmsl_m) if rec.hmsl_m is not None else 0.0
        quality_label = QUALITY_LABELS.get(rec.quality, f"code_{rec.quality}")
        epoch = _binary_position(
            raw_utc, previous_time, rec.lat_deg, rec.lon_deg, rec.hae_m,
            (rec.quality, quality_label), "rtcm_4074_receiver", geoid_m,
            speed_mps=rec.speed_mps, heading_deg=rec.heading_deg, satellite_count=rec.sat_num,
            diff_age_s=float(rec.diff_age_s) if rec.diff_age_s is not None else None,
        )
        if epoch is not None:
            previous_time = epoch.time if previous_time is None else max(previous_time, epoch.time)
            positions.setdefault(epoch.time, epoch)
    return [positions[time] for time in sorted(positions)]


def load_positions(
    path: Path, *, input_format: str = "auto", leap_seconds: float = 18.0, stream: str = "auto"
) -> tuple[str, list[PositionEpoch]]:
    """Load sorted, distinct fixes from one source; auto stays unresolved if none are found."""
    if input_format not in POSITIONING_FORMATS:
        raise PositioningInputError(f"Unsupported input format: {input_format}")
    if stream not in VALID_STREAMS:
        raise PositioningInputError(f"Unsupported positioning stream: {stream}")
    candidates = ("nmea", "rtcm_4074") if input_format == "auto" else (input_format,)
    for candidate in candidates:
        if candidate == "nmea":
            epochs = _load_nmea_positions(path)
        else:
            epochs = _load_rtcm_4074_positions(path, leap_seconds)
        if epochs:
            return candidate, epochs
    return input_format, []


def _novatel_heading(sentence: str, leap_seconds: float) -> HeadingEpoch | None:
    payload, given = split_sentence(sentence)
    if given is None or re.fullmatch(r"[0-9a-fA-F]{8}", given) is None:
        return None
    header_text, _, body_text = payload.partition(";")
    header, body = header_text.split(","), body_text.split(",")
    if header[0] not in _NOVATEL_HEADING_TYPES or body[0] != "SOL_COMPUTED":
        return None
    try:
        time = (float(header[6]) - leap_seconds) % SECONDS_PER_DAY
        heading = float(body[3])
    except (IndexError, ValueError):
        return None
    try:
        heading_std = float(body[6])
    except (IndexError, ValueError):
        heading_std = None
    if heading_std is not None and (not isfinite(heading_std) or heading_std < 0.0):
        heading_std = None
    return HeadingEpoch(time, heading, heading_std, f"novatel_{header[0].lower()}")


def _pashr_heading(sentence: str) -> HeadingEpoch | None:
    fields = validated_nmea_fields(sentence)
    if fields is None or fields[0] != "PASHR":
        return None
    try:
        return HeadingEpoch(parse_nmea_time(fields[1]), float(fields[2]))
    except (IndexError, ValueError):
        return None


def _tra_heading(sentence: str) -> HeadingEpoch | None:
    fields = validated_nmea_fields(sentence)
    if fields is None or len(fields) < 6 or not fields[0].endswith("TRA"):
        return None
    if fields[5].strip() in ("", "0"):
        return None
    try:
        return HeadingEpoch(parse_nmea_time(fields[1]), float(fields[2]), source="nmea_tra")
    except (IndexError, ValueError):
        return None


def _record_heading(
    sentence: str, headings: dict[float, HeadingEpoch], leap_seconds: float, previous_time: float | None
) -> float | None:
    if sentence.startswith("#"):
        return _store_heading(_novatel_heading(sentence, leap_seconds), headings, previous_time)
    for nmea in extract_nmea_sentences(sentence):
        if nmea.startswith("$PASHR,"):
            epoch = _pashr_heading(nmea)
        elif "TRA," in nmea[:10]:
            epoch = _tra_heading(nmea)
        else:
            continue
        previous_time = _store_heading(epoch, headings, previous_time)
    return previous_time


def _store_heading(
    epoch: HeadingEpoch | None, headings: dict[float, HeadingEpoch], previous_time: float | None
) -> float | None:
    if epoch is None or not (isfinite(epoch.time_s) and epoch.time_s >= 0.0 and isfinite(epoch.heading_deg)):
        return previous_time
    time = unwrap_time(epoch.time_s, previous_time)
    headings.setdefault(time, replace(epoch, time_s=time))
    return time if previous_time is None else max(previous_time, time)


def load_headings(path: Path, *, leap_seconds: float = 18.0) -> list[HeadingEpoch]:
    """Load sorted, distinct text headings."""
    if not isfinite(leap_seconds):
        raise ValueError("leap_seconds must be finite")
    headings: dict[float, HeadingEpoch] = {}
    previous_time = None
    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            previous_time = _record_heading(line.strip(), headings, leap_seconds, previous_time)
    return [headings[time] for time in sorted(headings)]
