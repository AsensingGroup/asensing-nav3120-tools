"""Inspect broadcast ephemeris health and same-TOE version conflicts."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from .protocols.rtcm import READ_SIZE, rtcm_payloads

SCHEMA_VERSION = "1.0"
VALID_EPHEMERIS_FORMATS = ("auto", "rtcm3", "rinex")
DEFAULT_MAX_SAMPLES = 50

_RINEX_HEADER_MARKER = b"RINEX VERSION / TYPE"
_RINEX_EPOCH_RE = re.compile(
    r"^(?P<sat>[GCREJS]\d{2})\s+"
    r"(?P<year>\d{4})\s+(?P<month>\d{1,2})\s+(?P<day>\d{1,2})\s+"
    r"(?P<hour>\d{1,2})\s+(?P<minute>\d{1,2})\s+(?P<second>\d{1,2}(?:\.\d+)?)"
)
_RINEX_FLOAT_RE = re.compile(r"[+-]?(?:\d+\.\d*|\.\d+|\d+)(?:[DEde][+-]?\d+)?")

_CONSTELLATION_BY_PREFIX = {
    "G": "GPS",
    "C": "BDS",
    "E": "GAL",
    "R": "GLO",
    "J": "QZS",
    "S": "SBAS",
}

_RINEX_CONTINUATION_LINES = {
    "G": 7,
    "C": 7,
    "E": 7,
    "J": 7,
    "R": 3,
    "S": 3,
}


class EphemerisInputError(ValueError):
    """Raised when ephemeris analysis arguments or input are invalid."""


@dataclass(frozen=True)
class EphemerisRecord:
    sat: str
    constellation: str
    source: str
    week: int | None
    toe_s: float | None
    toc_label: str | None
    iode: int | None
    iodc: int | None
    sv_health: int
    record_index: int


def _get_bits(data: bytes, bit_pos: int, length: int) -> int:
    value = 0
    for offset in range(length):
        idx = bit_pos + offset
        byte = data[idx >> 3]
        bit = (byte >> (7 - (idx & 7))) & 1
        value = (value << 1) | bit
    return value


def _decode_rtcm_ephemeris(payload: bytes, record_index: int) -> EphemerisRecord | None:
    if len(payload) < 2:
        return None
    msg_type = _get_bits(payload, 0, 12)
    total_bits = len(payload) * 8

    if msg_type == 1019 and total_bits >= 488:
        prn = _get_bits(payload, 12, 6)
        week = _get_bits(payload, 18, 10)
        iode = _get_bits(payload, 48, 8)
        toc_s = _get_bits(payload, 56, 16) * 16
        iodc = _get_bits(payload, 118, 10)
        toe_s = float(_get_bits(payload, 272, 16) * 16)
        sv_health = _get_bits(payload, 480, 6)
        return EphemerisRecord(
            sat=f"G{prn:02d}",
            constellation="GPS",
            source="rtcm_1019",
            week=week,
            toe_s=toe_s,
            toc_label=f"tow:{toc_s}",
            iode=iode,
            iodc=iodc,
            sv_health=sv_health,
            record_index=record_index,
        )

    if msg_type == 1044 and total_bits >= 485:
        prn = _get_bits(payload, 12, 4)
        toc_s = _get_bits(payload, 16, 16) * 16
        iode = _get_bits(payload, 78, 8)
        toe_s = float(_get_bits(payload, 246, 16) * 16)
        week = _get_bits(payload, 446, 10)
        sv_health = _get_bits(payload, 460, 6)
        iodc = _get_bits(payload, 474, 10)
        return EphemerisRecord(
            sat=f"J{prn:02d}",
            constellation="QZS",
            source="rtcm_1044",
            week=week,
            toe_s=toe_s,
            toc_label=f"tow:{toc_s}",
            iode=iode,
            iodc=iodc,
            sv_health=sv_health,
            record_index=record_index,
        )

    if msg_type == 1042 and total_bits >= 511:
        prn = _get_bits(payload, 12, 6)
        week = _get_bits(payload, 18, 13)
        aode = _get_bits(payload, 49, 5)
        toc_s = _get_bits(payload, 54, 17) * 8
        aodc = _get_bits(payload, 128, 5)
        toe_s = float(_get_bits(payload, 299, 17) * 8)
        sv_health = _get_bits(payload, 510, 1)
        return EphemerisRecord(
            sat=f"C{prn:02d}",
            constellation="BDS",
            source="rtcm_1042",
            week=week,
            toe_s=toe_s,
            toc_label=f"bdt_tow:{toc_s}",
            iode=aode,
            iodc=aodc,
            sv_health=sv_health,
            record_index=record_index,
        )

    if msg_type == 1045 and total_bits >= 496:
        prn = _get_bits(payload, 12, 6)
        week = _get_bits(payload, 18, 12)
        iod_nav = _get_bits(payload, 30, 10)
        toc_s = _get_bits(payload, 62, 14) * 60
        toe_s = float(_get_bits(payload, 278, 14) * 60)
        e5a_hs = _get_bits(payload, 486, 2)
        e5a_dvs = _get_bits(payload, 488, 1)
        return EphemerisRecord(
            sat=f"E{prn:02d}",
            constellation="GAL",
            source="rtcm_1045",
            week=week,
            toe_s=toe_s,
            toc_label=f"gst_tow:{toc_s}",
            iode=iod_nav,
            iodc=None,
            sv_health=(e5a_hs << 1) | e5a_dvs,
            record_index=record_index,
        )

    if msg_type == 1046 and total_bits >= 504:
        prn = _get_bits(payload, 12, 6)
        week = _get_bits(payload, 18, 12)
        iod_nav = _get_bits(payload, 30, 10)
        toc_s = _get_bits(payload, 62, 14) * 60
        toe_s = float(_get_bits(payload, 278, 14) * 60)
        e5b_hs = _get_bits(payload, 496, 2)
        e5b_dvs = _get_bits(payload, 498, 1)
        e1b_hs = _get_bits(payload, 499, 2)
        e1b_dvs = _get_bits(payload, 501, 1)
        sv_health = (e5b_hs << 4) | (e5b_dvs << 3) | (e1b_hs << 1) | e1b_dvs
        return EphemerisRecord(
            sat=f"E{prn:02d}",
            constellation="GAL",
            source="rtcm_1046",
            week=week,
            toe_s=toe_s,
            toc_label=f"gst_tow:{toc_s}",
            iode=iod_nav,
            iodc=None,
            sv_health=sv_health,
            record_index=record_index,
        )

    if msg_type == 1020 and total_bits >= 360:
        prn = _get_bits(payload, 12, 6)
        bn_msb = _get_bits(payload, 39, 1)
        tb_s = float(_get_bits(payload, 41, 7) * 900)
        return EphemerisRecord(
            sat=f"R{prn:02d}",
            constellation="GLO",
            source="rtcm_1020",
            week=None,
            toe_s=tb_s,
            toc_label=f"tb:{int(tb_s)}",
            iode=None,
            iodc=None,
            sv_health=bn_msb,
            record_index=record_index,
        )

    return None


def _parse_rinex_floats(line: str) -> list[float]:
    return [float(token.replace("D", "E").replace("d", "E")) for token in _RINEX_FLOAT_RE.findall(line)]


def _iter_rtcm_records(path: Path) -> Iterator[EphemerisRecord]:
    def chunks() -> Iterator[bytes]:
        with path.open("rb") as handle:
            while block := handle.read(READ_SIZE):
                yield block

    index = 0
    for payload in rtcm_payloads(chunks()):
        record = _decode_rtcm_ephemeris(payload, index)
        if record is not None:
            yield record
            index += 1


def _iter_rinex_nav_records(path: Path) -> Iterator[EphemerisRecord]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    cursor = 0
    while cursor < len(lines):
        if "END OF HEADER" in lines[cursor]:
            cursor += 1
            break
        cursor += 1
    else:
        cursor = 0

    index = 0
    while cursor < len(lines):
        line = lines[cursor]
        match = _RINEX_EPOCH_RE.match(line)
        if not match:
            cursor += 1
            continue
        sat = match.group("sat")
        prefix = sat[0]
        constellation = _CONSTELLATION_BY_PREFIX.get(prefix, "UNKNOWN")
        cont_count = _RINEX_CONTINUATION_LINES.get(prefix, 7)
        if cursor + cont_count >= len(lines):
            break
        orbits = [_parse_rinex_floats(lines[cursor + offset]) for offset in range(1, cont_count + 1)]
        cursor += cont_count + 1

        toc_label = (
            f"{int(match.group('year')):04d}-{int(match.group('month')):02d}-{int(match.group('day')):02d}"
            f"T{int(match.group('hour')):02d}:{int(match.group('minute')):02d}:"
            f"{float(match.group('second')):04.1f}"
        )
        iode: int | None = None
        iodc: int | None = None
        toe_s: float | None = None
        week: int | None = None
        sv_health = 0

        if prefix in ("G", "J", "C", "E") and len(orbits) >= 7:
            # Broadcast Orbit 1: [IODE/AODE/IODnav, Crs, Delta n, M0]
            if orbits[0]:
                iode = int(round(orbits[0][0]))
            # Broadcast Orbit 3: [Toe, Cic, OMEGA0, Cis]
            if orbits[2]:
                toe_s = round(orbits[2][0], 3)
            # Broadcast Orbit 5: [IDOT, Codes/DataSrc, Week, ...]
            if len(orbits[4]) >= 3:
                week = int(round(orbits[4][2]))
            # Broadcast Orbit 6: [SV accuracy, SV health, TGD, IODC/BGD]
            if len(orbits[5]) >= 2:
                sv_health = int(round(orbits[5][1]))
            if prefix == "C" and len(orbits[6]) >= 2:
                # RINEX 3.04 BDS Orbit 7: [Transmission time, AODC]
                iodc = int(round(orbits[6][1]))
            elif prefix in ("G", "J") and len(orbits[5]) >= 4:
                iodc = int(round(orbits[5][3]))
        elif prefix in ("R", "S") and len(orbits) >= 3:
            if len(orbits[0]) >= 4:
                sv_health = int(round(orbits[0][3]))

        yield EphemerisRecord(
            sat=sat,
            constellation=constellation,
            source="rinex_nav",
            week=week,
            toe_s=toe_s,
            toc_label=toc_label,
            iode=iode,
            iodc=iodc,
            sv_health=sv_health,
            record_index=index,
        )
        index += 1


def _detect_format(path: Path) -> str:
    with path.open("rb") as handle:
        head = handle.read(4096)
    if _RINEX_HEADER_MARKER in head:
        return "rinex"
    return "rtcm3"


def _select_preferred_version(
    constellation: str, versions: list[dict[str, object]]
) -> tuple[dict[str, object] | None, str]:
    healthy = [item for item in versions if item["sv_health"] == 0]
    if not healthy:
        return None, "no_healthy_version"
    if len(healthy) == 1:
        return healthy[0], "only_healthy_version"
    if constellation == "BDS":
        ranked = [
            item for item in healthy
            if isinstance(item["iode"], int) and isinstance(item["iodc"], int)
        ]
        if ranked:
            # For BDS AODE/AODC, smaller non-negative values represent fresher orbit/clock updates
            # for the same TOE (e.g. AODE=AODC=1 supersedes AODE=AODC=6).
            best = min(ranked, key=lambda item: (item["iode"], item["iodc"], -item["last_record"]))
            return best, "bds_lowest_healthy_aode_aodc"
    return None, "manual_review_required"


def analyze_ephemeris(
    input_path: Path,
    *,
    input_format: str = "auto",
    max_samples: int = DEFAULT_MAX_SAMPLES,
) -> dict[str, object]:
    """Analyze broadcast ephemeris records for health issues and same-TOE conflicts."""
    if not input_path.is_file():
        raise EphemerisInputError(f"input file not found: {input_path}")
    if input_format not in VALID_EPHEMERIS_FORMATS:
        raise EphemerisInputError(f"invalid ephemeris format: {input_format}")
    if type(max_samples) is not int or max_samples <= 0:
        raise EphemerisInputError("max_samples must be a positive integer")

    detected = _detect_format(input_path) if input_format == "auto" else input_format
    records = list(_iter_rinex_nav_records(input_path) if detected == "rinex" else _iter_rtcm_records(input_path))

    by_constellation: dict[str, dict[str, object]] = {}
    grouped_toe: dict[tuple[str, str, int | None, float | None], list[EphemerisRecord]] = defaultdict(list)
    unhealthy_samples: list[dict[str, object]] = []
    unhealthy_sats: set[str] = set()
    unhealthy_count = 0
    satellites: set[str] = set()

    for record in records:
        satellites.add(record.sat)
        c_entry = by_constellation.setdefault(
            record.constellation,
            {"record_count": 0, "satellites": set(), "unhealthy_count": 0, "same_toe_conflict_count": 0},
        )
        c_entry["record_count"] = int(c_entry["record_count"]) + 1
        c_entry["satellites"].add(record.sat)
        if record.sv_health != 0:
            unhealthy_count += 1
            c_entry["unhealthy_count"] = int(c_entry["unhealthy_count"]) + 1
            unhealthy_sats.add(record.sat)
            if len(unhealthy_samples) < max_samples:
                unhealthy_samples.append({
                    "sat": record.sat,
                    "constellation": record.constellation,
                    "week": record.week,
                    "toe_s": record.toe_s,
                    "iode": record.iode,
                    "iodc": record.iodc,
                    "sv_health": record.sv_health,
                    "record_index": record.record_index,
                })
        if record.toe_s is not None:
            grouped_toe[(record.sat, record.constellation, record.week, record.toe_s)].append(record)

    same_toe_conflicts: list[dict[str, object]] = []
    conflict_sats: set[str] = set()
    for (sat, constellation, week, toe_s), group in sorted(
        grouped_toe.items(), key=lambda item: (item[0][0], item[0][2] or -1, item[0][3] or -1.0)
    ):
        version_map: dict[tuple[int | None, int | None, int], dict[str, object]] = {}
        for rec in group:
            key = (rec.iode, rec.iodc, rec.sv_health)
            entry = version_map.get(key)
            if entry is None:
                version_map[key] = {
                    "iode": rec.iode,
                    "iodc": rec.iodc,
                    "sv_health": rec.sv_health,
                    "count": 1,
                    "first_record": rec.record_index,
                    "last_record": rec.record_index,
                }
            else:
                entry["count"] = int(entry["count"]) + 1
                entry["last_record"] = rec.record_index

        if len(version_map) > 1:
            conflict_sats.add(sat)
            by_constellation[constellation]["same_toe_conflict_count"] = (
                int(by_constellation[constellation]["same_toe_conflict_count"]) + 1
            )
            versions = list(version_map.values())
            preferred, selection_rule = _select_preferred_version(constellation, versions)
            if len(same_toe_conflicts) < max_samples:
                same_toe_conflicts.append({
                    "sat": sat,
                    "constellation": constellation,
                    "week": week,
                    "toe_s": toe_s,
                    "versions": versions,
                    "preferred": (
                        {
                            "iode": preferred["iode"],
                            "iodc": preferred["iodc"],
                            "sv_health": preferred["sv_health"],
                        }
                        if preferred is not None
                        else None
                    ),
                    "selection_rule": selection_rule,
                    "has_health_change": len({v["sv_health"] for v in versions}) > 1,
                })

    total_conflicts = sum(
        int(entry["same_toe_conflict_count"]) for entry in by_constellation.values()
    )
    constellations_report = {
        name: {
            "record_count": int(entry["record_count"]),
            "satellite_count": len(entry["satellites"]),
            "satellites": sorted(entry["satellites"]),
            "unhealthy_count": int(entry["unhealthy_count"]),
            "same_toe_conflict_count": int(entry["same_toe_conflict_count"]),
        }
        for name, entry in sorted(by_constellation.items())
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok" if records else "no_ephemeris_records",
        "input": {
            "path": str(input_path),
            "format_requested": input_format,
            "format_detected": detected,
            "size_bytes": input_path.stat().st_size,
        },
        "summary": {
            "record_count": len(records),
            "satellite_count": len(satellites),
            "unhealthy_count": unhealthy_count,
            "unhealthy_satellites": sorted(unhealthy_sats),
            "same_toe_conflict_count": total_conflicts,
            "same_toe_conflict_satellites": sorted(conflict_sats),
        },
        "constellations": constellations_report,
        "same_toe_conflicts": same_toe_conflicts,
        "unhealthy_samples": unhealthy_samples,
    }
