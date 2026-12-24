"""NMEA GGA parsing and quality statistics.

Derived from ag-loc-engine, scripts/log_analysis_script/compare_trajectory.py at
commit 45ade97d4: parse_nmea_time, parse_nmea_coordinate, unwrap_time,
nmea_fields, rtk_statistics and format_clock_time. This version validates the
NMEA checksum, reports rejected lines instead of dropping them silently, and
counts epochs per quality indicator.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Iterable

SECONDS_PER_DAY = 86400.0
KNOTS_PER_MPS = 1.943844
_EMBEDDED_NMEA_RE = re.compile(
    r"\$([A-Z0-9]{3,16},[\x20-\x23\x25-\x29\x2b-\x7e]*)\*([0-9A-Fa-f]{2})(?![0-9A-Fa-f])"
)

# GGA quality indicator values defined by NMEA 0183.
QUALITY_LABELS = {
    0: "invalid",
    1: "single_point",
    2: "differential",
    3: "pps",
    4: "rtk_fixed",
    5: "rtk_float",
    6: "dead_reckoning",
    7: "manual",
    8: "simulation",
}
FIXED_QUALITY = 4


@dataclass(frozen=True)
class GgaEpoch:
    """One accepted GGA sentence."""

    time: float
    quality: int
    satellite_count: int | None
    hdop: float | None = None
    diff_age_s: float | None = None


@dataclass(frozen=True)
class AgstdEpoch:
    """One accepted $AGSTD sentence: standard deviations of the position solution."""

    time: float
    lat_std_m: float | None
    lon_std_m: float | None
    alt_std_m: float | None
    hor_std_m: float | None
    std_ind: int | None
    vel_e_std_mps: float | None
    vel_n_std_mps: float | None
    vel_u_std_mps: float | None
    vel_3d_std_mps: float | None
    track_angle_std_deg: float | None


@dataclass
class AgstdParseResult:
    """Accepted $AGSTD epochs and the reasons sentences were rejected."""

    agstd_sentences: int = 0
    checksum_failures: int = 0
    malformed_epochs: int = 0
    duplicate_timestamps: int = 0
    out_of_order_epochs: int = 0
    epochs: list[AgstdEpoch] = field(default_factory=list)


@dataclass
class GgaParseResult:
    """Accepted epochs and the reasons sentences were rejected."""

    lines_total: int = 0
    gga_sentences: int = 0
    checksum_failures: int = 0
    malformed_epochs: int = 0
    duplicate_timestamps: int = 0
    out_of_order_epochs: int = 0
    epochs: list[GgaEpoch] = field(default_factory=list)
    agstd: AgstdParseResult | None = None


def checksum(payload: str) -> str:
    """Return the NMEA checksum of a sentence payload without `$` and `*`."""
    value = 0
    for character in payload:
        value ^= ord(character)
    return f"{value:02X}"


def _format_nmea_coordinate(value: float, degree_digits: int) -> str:
    abs_v = abs(value)
    deg = int(abs_v)
    mins = f"{(abs_v - deg) * 60.0:011.8f}"
    if mins == "60.00000000":
        deg += 1
        mins = "00.00000000"
    return f"{deg:0{degree_digits}d}{mins}"


def format_nmea_lat(lat_deg: float) -> tuple[str, str]:
    """Return latitude as degrees and decimal minutes and its hemisphere."""
    return _format_nmea_coordinate(lat_deg, 2), "N" if lat_deg >= 0.0 else "S"


def format_nmea_lon(lon_deg: float) -> tuple[str, str]:
    """Return longitude as degrees and decimal minutes and its hemisphere."""
    return _format_nmea_coordinate(lon_deg, 3), "E" if lon_deg >= 0.0 else "W"


def format_gga_sentence(
    *,
    utc_hhmmss: str,
    lat_deg: float,
    lon_deg: float,
    quality: int,
    sv_used: int,
    hdop: float | None,
    msl_m: float,
    geoid_m: float,
    diff_age_s: float | None = None,
    base_id: str = "",
    talker: str = "GN",
) -> str:
    """Format a checksummed GGA sentence without a line terminator."""
    lat, ns = format_nmea_lat(lat_deg)
    lon, ew = format_nmea_lon(lon_deg)
    hdop_str = f"{hdop:.2f}" if hdop is not None and isfinite(hdop) else ""
    diff_age_str = f"{diff_age_s:.1f}" if diff_age_s is not None and isfinite(diff_age_s) else ""
    payload = (
        f"{talker}GGA,{utc_hhmmss},{lat},{ns},{lon},{ew},{quality},{sv_used:02d},"
        f"{hdop_str},{msl_m:.3f},M,{geoid_m:.4f},M,{diff_age_str},{base_id}"
    )
    return f"${payload}*{checksum(payload)}"


def format_rmc_sentence(
    *,
    utc_hhmmss: str,
    utc_ddmmyy: str,
    lat_deg: float,
    lon_deg: float,
    quality: int,
    speed_mps: float,
    track_deg: float,
    talker: str = "GN",
) -> str:
    """Format a checksummed RMC sentence without a line terminator."""
    lat, ns = format_nmea_lat(lat_deg)
    lon, ew = format_nmea_lon(lon_deg)
    status = "A" if quality > 0 else "V"
    mode = {4: "R", 5: "F", 2: "D", 1: "A"}.get(quality, "N")
    knots = speed_mps * KNOTS_PER_MPS if isfinite(speed_mps) and speed_mps >= 0.0 else 0.0
    track = track_deg % 360.0 if isfinite(track_deg) else 0.0
    payload = (
        f"{talker}RMC,{utc_hhmmss},{status},{lat},{ns},{lon},{ew},"
        f"{knots:.2f},{track:.2f},{utc_ddmmyy},,,{mode}"
    )
    return f"${payload}*{checksum(payload)}"


def split_sentence(sentence: str) -> tuple[str, str | None]:
    """Split a sentence into payload and checksum text, if a checksum exists."""
    body = sentence[1:]
    payload, separator, given = body.partition("*")
    if not separator:
        return body, None
    return payload, given.strip()


def validated_nmea_fields(sentence: str) -> list[str] | None:
    """Return fields of a dollar-prefixed NMEA sentence with a valid checksum."""
    if not sentence.startswith("$"):
        return None
    payload, given = split_sentence(sentence)
    if given is None or checksum(payload) != given.upper():
        return None
    return payload.split(",")


def extract_nmea_sentences(line: str) -> list[str]:
    """Return checksum-verified NMEA sentences embedded in a line, or a raw leading sentence."""
    sentence = line.strip()
    valid = [
        match.group(0)
        for match in _EMBEDDED_NMEA_RE.finditer(sentence)
        if checksum(match.group(1)) == match.group(2).upper()
    ]
    if valid:
        return valid
    if sentence.startswith("$"):
        return [sentence]
    return []


def extract_nmea_sentence(line: str) -> str | None:
    """Return the first extracted NMEA sentence on a line, if any."""
    sentences = extract_nmea_sentences(line)
    return sentences[0] if sentences else None


def parse_nmea_time(value: str) -> float:
    """Return seconds of day from an NMEA hhmmss.sss field.

    A leap second may appear as 60 or 60.999, so seconds below 61 are accepted.
    """
    if len(value) < 6:
        raise ValueError("NMEA UTC field is incomplete")
    hours = int(value[0:2])
    minutes = int(value[2:4])
    seconds = float(value[4:])
    if hours > 23 or minutes > 59 or seconds >= 61.0:
        raise ValueError(f"NMEA UTC field out of range: {value}")
    return hours * 3600.0 + minutes * 60.0 + seconds


def parse_nmea_coordinate(value: str, hemisphere: str) -> float:
    """Return signed decimal degrees from an NMEA ddmm.mmmm coordinate."""
    degree_width = 2 if hemisphere in ("N", "S") else 3
    degrees = float(value[:degree_width])
    minutes = float(value[degree_width:])
    coordinate = degrees + minutes / 60.0
    return -coordinate if hemisphere in ("S", "W") else coordinate


def unwrap_time(raw_time: float, previous_time: float | None) -> float:
    """Extend an NMEA time of day across midnight relative to the previous epoch."""
    time = raw_time
    if previous_time is not None:
        while time < previous_time - SECONDS_PER_DAY / 2.0:
            time += SECONDS_PER_DAY
    return time


def nearest_clock_day_offset_s(time_s: float, reference_s: float) -> float:
    """Return the whole-day shift that places a clock time nearest the reference."""
    return round((reference_s - time_s) / SECONDS_PER_DAY) * SECONDS_PER_DAY


def format_clock_time(time: float) -> str:
    """Format seconds of day as HH:MM:SS.sss; the day part is dropped."""
    time = time % SECONDS_PER_DAY
    hour = int(time // 3600.0)
    minute = int((time - hour * 3600.0) // 60.0)
    second = time - hour * 3600.0 - minute * 60.0
    return f"{hour:02d}:{minute:02d}:{second:06.3f}"


def nmea_fields(sentence: str) -> list[str] | None:
    """Return comma separated fields of a GGA sentence, or None for other lines."""
    if not sentence.startswith("$"):
        return None
    payload, _ = split_sentence(sentence)
    fields = payload.split(",")
    if not fields or not fields[0].endswith("GGA"):
        return None
    return fields


def parse_optional_float(fields: list[str], index: int) -> float | None:
    """Return a finite observation value, or None if unavailable."""
    try:
        value = float(fields[index])
    except (IndexError, ValueError):
        return None
    return value if isfinite(value) else None


AGSTD_MIN_FIELDS = 12


def parse_optional_nonnegative_int(fields: list[str], index: int) -> int | None:
    """Return a non-negative integer field, or None if absent or not such an integer."""
    try:
        value = int(fields[index])
    except (IndexError, ValueError):
        return None
    return value if value >= 0 else None


class _AgstdAccumulator:
    """Validate $AGSTD sentences and collect accepted epochs in one pass."""

    def __init__(self) -> None:
        self.result = AgstdParseResult()
        self._seen: set[float] = set()
        self._previous_time: float | None = None

    def add(self, payload: str, given: str | None) -> None:
        """Account for one $AGSTD sentence given its payload and checksum text."""
        result = self.result
        result.agstd_sentences += 1
        if given is None:
            result.malformed_epochs += 1
            return
        if checksum(payload) != given.upper():
            result.checksum_failures += 1
            return
        fields = payload.split(",")
        try:
            if len(fields) < AGSTD_MIN_FIELDS:
                raise ValueError("too few $AGSTD fields")
            raw_time = parse_nmea_time(fields[1])
        except ValueError:
            result.malformed_epochs += 1
            return

        time = unwrap_time(raw_time, self._previous_time)
        if self._previous_time is not None and time < self._previous_time:
            result.out_of_order_epochs += 1
        self._previous_time = (
            time if self._previous_time is None else max(self._previous_time, time)
        )
        if time in self._seen:
            result.duplicate_timestamps += 1
            return
        self._seen.add(time)
        result.epochs.append(
            AgstdEpoch(
                time,
                lat_std_m=parse_optional_float(fields, 2),
                lon_std_m=parse_optional_float(fields, 3),
                alt_std_m=parse_optional_float(fields, 4),
                hor_std_m=parse_optional_float(fields, 5),
                std_ind=parse_optional_nonnegative_int(fields, 6),
                vel_e_std_mps=parse_optional_float(fields, 7),
                vel_n_std_mps=parse_optional_float(fields, 8),
                vel_u_std_mps=parse_optional_float(fields, 9),
                vel_3d_std_mps=parse_optional_float(fields, 10),
                track_angle_std_deg=parse_optional_float(fields, 11),
            )
        )


def parse_agstd_lines(lines: Iterable[str]) -> AgstdParseResult:
    """Parse $AGSTD sentences, recording every rejected line by reason."""
    accumulator = _AgstdAccumulator()
    for raw in lines:
        for sentence in extract_nmea_sentences(raw):
            payload, given = split_sentence(sentence)
            if payload.split(",", 1)[0] == "AGSTD":
                accumulator.add(payload, given)
    return accumulator.result


def parse_gga_lines(lines: Iterable[str]) -> GgaParseResult:
    """Parse GGA sentences, recording every rejected line by reason.

    $AGSTD sentences in the same stream are accumulated in `result.agstd`,
    which stays None when none were seen.
    """
    result = GgaParseResult()
    agstd = _AgstdAccumulator()
    seen: set[float] = set()
    previous_time: float | None = None

    for raw in lines:
        result.lines_total += 1
        for sentence in extract_nmea_sentences(raw):
            payload, given = split_sentence(sentence)
            fields = payload.split(",")
            if fields[0] == "AGSTD":
                agstd.add(payload, given)
                continue
            if not fields[0].endswith("GGA"):
                continue
            result.gga_sentences += 1

            if given is None:
                result.malformed_epochs += 1
                continue
            if checksum(payload) != given.upper():
                result.checksum_failures += 1
                continue

            try:
                raw_time = parse_nmea_time(fields[1])
                quality = int(fields[6]) if fields[6] else 0
                satellites = int(fields[7]) if len(fields) > 7 and fields[7] else None
            except (IndexError, ValueError):
                result.malformed_epochs += 1
                continue

            time = unwrap_time(raw_time, previous_time)
            if previous_time is not None and time < previous_time:
                result.out_of_order_epochs += 1
            previous_time = time if previous_time is None else max(previous_time, time)

            if time in seen:
                result.duplicate_timestamps += 1
                continue
            seen.add(time)
            result.epochs.append(
                GgaEpoch(
                    time,
                    quality,
                    satellites,
                    hdop=parse_optional_float(fields, 8),
                    diff_age_s=parse_optional_float(fields, 13),
                )
            )

    if agstd.result.agstd_sentences:
        result.agstd = agstd.result
    return result


def parse_agstd_file(path: Path) -> AgstdParseResult:
    """Parse a text log and keep every $AGSTD sentence found in it."""
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        return parse_agstd_lines(stream)


def parse_gga_file(path: Path) -> GgaParseResult:
    """Parse a text log and keep every GGA sentence found in it.

    A byte order mark is skipped. Bytes that are not valid UTF-8 become
    replacement characters, so they break the checksum and are counted instead
    of being dropped silently.
    """
    with path.open("r", encoding="utf-8-sig", errors="replace") as stream:
        return parse_gga_lines(stream)


def quality_statistics(epochs: list[GgaEpoch]) -> dict[str, object]:
    """Count epochs per quality and compute both fixed rate denominators."""
    total = len(epochs)
    valid = sum(1 for epoch in epochs if epoch.quality > 0)
    fixed = sum(1 for epoch in epochs if epoch.quality == FIXED_QUALITY)
    counts = {str(code): 0 for code in QUALITY_LABELS}
    for epoch in epochs:
        key = str(epoch.quality)
        counts[key] = counts.get(key, 0) + 1
    return {
        "fixed_quality": FIXED_QUALITY,
        "total_epochs": total,
        "valid_epochs": valid,
        "fixed_epochs": fixed,
        "fixed_rate_all_percent": fixed * 100.0 / total if total else 0.0,
        "fixed_rate_valid_percent": fixed * 100.0 / valid if valid else 0.0,
        "quality_counts": counts,
    }
