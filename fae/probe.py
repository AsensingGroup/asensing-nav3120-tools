"""Probe GNSS input files for NMEA, RTCM3, and RINEX content."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .limitations import PROBE_LIMITATIONS
from .nmea import checksum
from .protocols.rtcm import (
    MESSAGE_TYPES,
    READ_SIZE,
    RTCM_4074_MESSAGE_TYPE,
    RTCM_888_IONO_SUBTYPES,
    RTCM_888_MESSAGE_TYPE,
    RTCM_888_NON_B2B_SUBTYPES,
    RTCM_888_SUBTYPE_NAMES,
    is_mixed_rtcm_stream,
    is_rtcm_888_b2b,
    rtcm_4074_subtype,
    rtcm_888_subtype,
    rtcm_message_category,
    rtcm_payloads,
    rtcm_station_id,
    rtcm_stream_role,
)

SCHEMA_VERSION = "1.0"
DEFAULT_MAX_SCAN_BYTES = 16 * 1024 * 1024
_TEXT_OVERLAP_BYTES = 4096
_NMEA_SENTENCE = re.compile(
    rb"\$([A-Z0-9]{3,}(?:,[\x20-\x23\x25-\x29\x2b-\x7e]*)?)\*([0-9A-Fa-f]{2})"
)
_RINEX_HEADER = b"RINEX VERSION / TYPE"
_CONTENT_SUMMARY_FIELDS = {
    "rtcm3": (
        "stream_role", "station_ids", "mixed_stream_hint", "content_types", "counts_by_type", "rtcm_888_subtypes",
        "rtcm_4074_subtypes",
    ),
    "rinex": ("rinex_type",),
    "nmea": ("sentence_types",),
}


class ProbeConfigError(ValueError):
    """The probe options are invalid."""


class _TextMatches:
    def __init__(self, pattern: re.Pattern[bytes], accept: Callable[[re.Match[bytes]], None]) -> None:
        self.pattern = pattern
        self.accept = accept
        self.overlap = b""

    def feed(self, chunk: bytes, *, final: bool = False) -> None:
        buffer = self.overlap + chunk
        cutoff = len(buffer) if final else max(0, len(buffer) - _TEXT_OVERLAP_BYTES)
        consumed = cutoff
        for match in self.pattern.finditer(buffer):
            if match.start() >= cutoff:
                break
            self.accept(match)
            consumed = max(consumed, match.end())
        self.overlap = buffer[consumed:]


def _rinex_type(first_chunk: bytes) -> str | None:
    before_label, marker, _ = first_chunk.partition(_RINEX_HEADER)
    if not marker:
        return None
    header = before_label.rsplit(b"\n", 1)[-1].upper()
    type_code = header[20:21]
    if type_code == b"O" or b"OBSERVATION" in header:
        return "observation"
    if type_code in (b"N", b"G", b"H", b"J", b"L") or b"NAVIGATION" in header:
        return "navigation"
    return "unknown"


def _rtcm_report(payloads: Iterator[bytes]) -> dict[str, Any]:
    valid_frames = 0
    counts_by_type: Counter[int] = Counter()
    rtcm_888_subtypes: Counter[int] = Counter()
    rtcm_4074_subtypes: Counter[int] = Counter()
    categories = dict.fromkeys(MESSAGE_TYPES, 0)
    arp_station_ids: set[int] = set()
    msm_station_ids: set[int] = set()
    has_b2b = False
    has_other_rtcm = False
    for payload in payloads:
        valid_frames += 1
        if len(payload) < 2:
            continue
        type_id = (payload[0] << 4) | (payload[1] >> 4)
        category = rtcm_message_category(type_id, payload)
        counts_by_type[type_id] += 1
        categories[category] += 1
        station_id = rtcm_station_id(payload)
        if station_id is not None:
            if category == "station_arp":
                arp_station_ids.add(station_id)
            elif category == "msm_obs":
                msm_station_ids.add(station_id)
        if type_id == RTCM_888_MESSAGE_TYPE:
            subtype = rtcm_888_subtype(payload)
            if subtype is not None:
                rtcm_888_subtypes[subtype] += 1
            if is_rtcm_888_b2b(payload):
                has_b2b = True
        elif type_id == RTCM_4074_MESSAGE_TYPE:
            sub_id = rtcm_4074_subtype(payload)
            if sub_id is not None:
                rtcm_4074_subtypes[sub_id] += 1
        if category == "station_antenna" or (
            category == "other" and type_id not in (RTCM_888_MESSAGE_TYPE, RTCM_4074_MESSAGE_TYPE)
        ):
            has_other_rtcm = True
    has_station_arp = bool(categories["station_arp"])
    has_observations = bool(categories["msm_obs"] or categories["legacy_obs"])
    has_ionosphere = any(subtype in RTCM_888_IONO_SUBTYPES for subtype in rtcm_888_subtypes) or (
        0x0FB in rtcm_4074_subtypes
    )
    has_rtcm_4001 = 4001 in counts_by_type
    has_standard_ssr = any(
        type_id not in (RTCM_888_MESSAGE_TYPE, 4001) and type_id in counts_by_type
        for type_id in MESSAGE_TYPES["ssr"]
    )
    content = {
        "station_arp": has_station_arp,
        "msm_observations": categories["msm_obs"],
        "legacy_observations": categories["legacy_obs"],
        "ephemeris": categories["ephemeris"],
        **{
            RTCM_888_SUBTYPE_NAMES[subtype]: subtype in rtcm_888_subtypes
            for subtype in RTCM_888_NON_B2B_SUBTYPES
        },
        "ppp_b2b": has_b2b,
        "rtcm_4001": has_rtcm_4001,
        "rtcm_4074": RTCM_4074_MESSAGE_TYPE in counts_by_type,
        "standard_ssr": has_standard_ssr,
        "other_rtcm": has_other_rtcm,
    }
    return {
        "valid_frames": valid_frames,
        "counts_by_type": {str(type_id): counts_by_type[type_id] for type_id in sorted(counts_by_type)},
        "counts_by_category": categories,
        "rtcm_888_subtypes": {f"888.{subtype}": count for subtype, count in sorted(rtcm_888_subtypes.items())},
        "rtcm_4074_subtypes": {
            f"4074.0x{sub_id:03X}": count for sub_id, count in sorted(rtcm_4074_subtypes.items())
        },
        "content_types": sorted(name for name, present in content.items() if present),
        "station_ids": sorted(arp_station_ids | msm_station_ids),
        "has_station_arp": has_station_arp,
        "has_observations": has_observations,
        "has_ephemeris": bool(categories["ephemeris"]),
        "has_ionosphere": has_ionosphere,
        "has_b2b": has_b2b,
        "has_rtcm_4001": has_rtcm_4001,
        "has_standard_ssr": has_standard_ssr,
        "stream_role": rtcm_stream_role(has_station_arp, has_observations, categories["ssr"]),
        "mixed_stream_hint": is_mixed_rtcm_stream(arp_station_ids, msm_station_ids, counts_by_type),
    }


def _scan_path(
    path: Path, max_scan_bytes: int | None
) -> tuple[dict[str, object], dict[str, dict[str, Any]]]:
    size_bytes = path.stat().st_size
    bytes_scanned = 0
    rinex_type = None
    nmea_types: Counter[str] = Counter()

    def add_nmea(match: re.Match[bytes]) -> None:
        payload = match[1].decode("ascii")
        if checksum(payload).encode("ascii") != match[2].upper():
            return
        header = payload.partition(",")[0]
        sentence_type = header if header.startswith("P") or len(header) < 5 or header == "AGSTD" else header[2:]
        nmea_types[sentence_type] += 1

    nmea_scanner = _TextMatches(_NMEA_SENTENCE, add_nmea)

    def chunks() -> Iterator[bytes]:
        nonlocal bytes_scanned, rinex_type
        with path.open("rb") as stream:
            while max_scan_bytes is None or bytes_scanned < max_scan_bytes:
                read_bytes = READ_SIZE if max_scan_bytes is None else min(
                    READ_SIZE, max_scan_bytes - bytes_scanned
                )
                chunk = stream.read(read_bytes)
                if not chunk:
                    break
                if not bytes_scanned:
                    rinex_type = _rinex_type(chunk)
                bytes_scanned += len(chunk)
                nmea_scanner.feed(chunk)
                yield chunk
        nmea_scanner.feed(b"", final=True)

    rtcm = _rtcm_report(rtcm_payloads(chunks()))

    return {
        "path": str(path),
        "size_bytes": size_bytes,
        "bytes_scanned": bytes_scanned,
        "scan_truncated": bytes_scanned < size_bytes,
    }, {
        "rtcm3": rtcm,
        "rinex": {"detected": rinex_type is not None, "rinex_type": rinex_type},
        "nmea": {
            "valid_sentences": nmea_types.total(),
            "sentence_types": dict(sorted(nmea_types.items())),
            "has_gga": "GGA" in nmea_types,
            "has_rmc": "RMC" in nmea_types,
            "has_heading": bool(nmea_types.keys() & {"HDT", "THS", "ROT", "PASHR", "TRA"}),
        },
    }


def _select_formats(formats: dict[str, dict[str, Any]]) -> tuple[list[str], str]:
    scores = {
        "rtcm3": formats["rtcm3"]["valid_frames"],
        "rinex": int(formats["rinex"]["detected"]),
        "nmea": formats["nmea"]["valid_sentences"],
    }
    detected = [name for name, count in scores.items() if count]
    primary = max(
        (name for name in detected if name != "nmea"),
        key=scores.__getitem__,
        default="nmea" if "nmea" in detected else "unknown",
    )
    return detected, primary


def _positioning_sources(formats: dict[str, dict[str, Any]]) -> list[str]:
    evidence = {
        "nmea_gga": formats["nmea"]["has_gga"],
        "rtcm_4074_receiver": "4074.0x0FF" in formats["rtcm3"]["rtcm_4074_subtypes"],
    }
    return sorted(source for source, present in evidence.items() if present)


def _suggest_mode(primary: str, formats: dict[str, dict[str, Any]]) -> str | None:
    """Infer a conservative mode hint when observed streams uniquely indicate one."""
    if primary == "rtcm3":
        rtcm = formats["rtcm3"]
        has_ppp_corr = rtcm["has_b2b"] or rtcm["has_standard_ssr"] or rtcm["has_rtcm_4001"]
        if rtcm["has_observations"] and has_ppp_corr and not rtcm["has_station_arp"]:
            return "ppp"
        if rtcm["has_observations"] and rtcm["has_station_arp"] and not has_ppp_corr:
            return "rtk"
        return None
    if primary == "nmea":
        nmea = formats["nmea"]
        return "ort" if nmea["has_heading"] and not nmea["has_gga"] else None
    return None


def probe_input(
    path: Path, *, max_scan_bytes: int | None = DEFAULT_MAX_SCAN_BYTES,
) -> dict[str, object]:
    """Report the NMEA, RTCM3, and RINEX content observed in the first max_scan_bytes."""
    if max_scan_bytes is not None and (
        not isinstance(max_scan_bytes, int) or isinstance(max_scan_bytes, bool) or max_scan_bytes <= 0
    ):
        raise ProbeConfigError("max_scan_bytes must be a positive integer or None")
    input_report, formats = _scan_path(path, max_scan_bytes)
    detected, primary = _select_formats(formats)
    positioning = _positioning_sources(formats)
    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok" if detected else "unknown_format",
        "suggested_mode": _suggest_mode(primary, formats),
        "input": input_report,
        "detected_formats": detected,
        "primary_format": primary,
        "has_positioning_results": bool(positioning),
        "positioning_sources": positioning,
        "formats": formats,
        "content_summary": {
            name: {field: formats[name][field] for field in _CONTENT_SUMMARY_FIELDS[name]}
            for name in detected
        },
        "limitations": list(PROBE_LIMITATIONS),
    }
