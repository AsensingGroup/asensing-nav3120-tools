"""Extract NMEA fixes and export tracks with explicit coordinate handling."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from datetime import datetime
from math import isfinite
from pathlib import Path
from typing import Iterator, TypedDict

from .geo import TrackPoint, parse_gga_position, relative_enu
from .nmea import checksum, extract_nmea_sentences, parse_nmea_time, split_sentence

VALID_COORDINATE_MODES = ("relative", "coarse", "raw")
_LIMITATIONS = {
    "relative": "Local ENU meters are not WGS84; track shape is still visible.",
    "coarse": "Coordinates are rounded to two decimal places; approximate locations remain visible.",
    "raw": "Unredacted coordinates are for controlled internal use only.",
}
_KML_QUALITY_ALIASES = {"differential": "dgps", "single_point": "single"}
_KML_QUALITY_COLORS = {
    "rtk_fixed": "ff00cc00",
    "rtk_float": "ff00ccff",
    "dgps": "ffffff00",
    "single": "ff0000ff",
    "dead_reckoning": "ffff00ff",
    "other": "ff888888",
}


class ExportConfigError(ValueError):
    """An export option is invalid for the selected format."""


class _Extraction(TypedDict):
    points: list[TrackPoint]
    nmea_lines: list[str]
    counts: dict[str, int]
    dates_utc: list[str]


def _rmc_date(value: str) -> str | None:
    """Parse the RMC date with the standard two-digit year pivot at 69."""
    if len(value) != 6 or not value.isascii() or not value.isdecimal():
        return None
    try:
        return datetime.strptime(value, "%d%m%y").date().isoformat()
    except ValueError:
        return None


def _extract(path: Path, min_interval_s: float | None, include_rmc: bool) -> _Extraction:
    if min_interval_s is not None and not isfinite(min_interval_s):
        raise ExportConfigError("min_interval_s must be finite")
    points: list[TrackPoint] = []
    nmea_lines: list[str] = []
    dates: set[str] = set()
    seen_times: set[float] = set()
    previous_time = None
    counts = dict(lines_total=0, gga_valid=0, rmc_valid=0, checksum_failures=0, kept_points=0)

    with path.open(encoding="utf-8-sig", errors="replace") as stream:
        for line in stream:
            counts["lines_total"] += 1
            for sentence in extract_nmea_sentences(line):
                payload, given = split_sentence(sentence)
                fields = payload.split(",")
                identifier = fields[0]
                kind = identifier[2:]
                if kind != "GGA" and not (kind == "RMC" and include_rmc):
                    continue
                if given is None or checksum(payload) != given.upper():
                    counts["checksum_failures"] += 1
                    continue
                try:
                    time = parse_nmea_time(fields[1])
                except (IndexError, ValueError):
                    continue
                if not isfinite(time) or time < 0:
                    continue

                if kind == "RMC":
                    counts["rmc_valid"] += 1
                    if len(fields) > 9:
                        date = _rmc_date(fields[9])
                        if date is not None:
                            dates.add(date)
                    nmea_lines.append(sentence)
                    continue

                point = parse_gga_position(fields, time, previous_time)
                if point is None:
                    continue
                counts["gga_valid"] += 1
                time = point["time_s"]
                previous_time = time if previous_time is None else max(previous_time, time)
                if time in seen_times:
                    continue
                seen_times.add(time)
                if (
                    points and min_interval_s is not None and min_interval_s > 0
                    and time - points[-1]["time_s"] < min_interval_s - 1e-6
                ):
                    continue
                points.append(point)
                nmea_lines.append(sentence)

    counts["kept_points"] = len(points)
    return {
        "points": points, "nmea_lines": nmea_lines, "counts": counts,
        "dates_utc": sorted(dates),
    }


def extract_nmea(
    path: Path, *, min_interval_s: float | None = None, include_rmc: bool = True
) -> dict[str, object]:
    """Read fixes in file order and keep the first GGA at each unwrapped time.

    A positive interval decimates GGA fixes only. Enabled RMC sentences with
    valid checksums and UTC fields are retained even without a usable date.
    Raw sentences and absolute points are intended for controlled internal use.
    """
    return dict(_extract(path, min_interval_s, include_rmc))


def _wgs84_coordinates(
    points: list[TrackPoint], coordinate_mode: str
) -> Iterator[tuple[float, float]]:
    for point in points:
        lon, lat = point["lon_deg"], point["lat_deg"]
        if coordinate_mode == "coarse":
            lon, lat = round(lon, 2) or 0.0, round(lat, 2) or 0.0
        yield lon, lat


def _validate_coordinate_mode(coordinate_mode: str) -> None:
    if coordinate_mode not in VALID_COORDINATE_MODES:
        raise ExportConfigError("coordinate_mode must be relative, coarse, or raw")


def _summary(
    extracted: _Extraction, output_path: Path, format_name: str, coordinate_mode: str
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "status": "ok" if extracted["points"] else "no_usable_points",
        "format": format_name,
        "coordinate_mode": coordinate_mode,
        "output_path": str(output_path),
        "counts": extracted["counts"],
        "dates_utc": extracted["dates_utc"],
        "limitations": [
            _LIMITATIONS[coordinate_mode],
            "Dates come only from RMC and are not assigned to individual fixes.",
        ],
    }


def _write_text(path: Path, text: str) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def export_nmea_filtered(
    input_path: Path,
    output_path: Path,
    *,
    min_interval_s: float | None = None,
    include_rmc: bool = True,
) -> dict[str, object]:
    """Write filtered raw NMEA for controlled internal use only."""
    extracted = _extract(input_path, min_interval_s, include_rmc)
    _write_text(output_path, "".join(line + "\n" for line in extracted["nmea_lines"]))
    return _summary(extracted, output_path, "nmea", "raw")


def export_geojson(
    input_path: Path,
    output_path: Path,
    *,
    min_interval_s: float | None = None,
    coordinate_mode: str = "relative",
) -> dict[str, object]:
    """Write a FeatureCollection with local or explicitly selected WGS84 coordinates."""
    _validate_coordinate_mode(coordinate_mode)
    extracted = _extract(input_path, min_interval_s, include_rmc=True)
    if coordinate_mode == "relative":
        mode = "relative_enu_m"
        coordinates = (
            (round(east, 3), round(north, 3))
            for east, north, _ in relative_enu(extracted["points"])
        )
    else:
        mode = coordinate_mode
        coordinates = _wgs84_coordinates(extracted["points"], coordinate_mode)
    collection = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [x, y]},
                "properties": {"coordinate_mode": mode},
            }
            for x, y in coordinates
        ],
    }
    _write_text(output_path, json.dumps(collection, indent=2, allow_nan=False) + "\n")
    return _summary(extracted, output_path, "geojson", coordinate_mode)


def _add_kml_styles(document: ET.Element) -> None:
    for label, color in _KML_QUALITY_COLORS.items():
        style = ET.SubElement(document, "Style", id=f"q_{label}")
        icon_style = ET.SubElement(style, "IconStyle")
        ET.SubElement(icon_style, "color").text = color
        ET.SubElement(icon_style, "scale").text = "0.5"
        icon = ET.SubElement(icon_style, "Icon")
        ET.SubElement(icon, "href").text = "http://maps.google.com/mapfiles/kml/shapes/shaded_dot.png"

    style = ET.SubElement(document, "Style", id="track_line")
    line_style = ET.SubElement(style, "LineStyle")
    ET.SubElement(line_style, "color").text = "ccff6600"
    ET.SubElement(line_style, "width").text = "2"


def export_kml(
    input_path: Path,
    output_path: Path,
    *,
    min_interval_s: float | None = None,
    coordinate_mode: str = "raw",
) -> dict[str, object]:
    """Write quality-styled KML fixes and a track, using raw WGS84 by default."""
    _validate_coordinate_mode(coordinate_mode)
    if coordinate_mode == "relative":
        raise ExportConfigError("KML requires WGS84 coordinates; use coarse or raw mode")
    extracted = _extract(input_path, min_interval_s, include_rmc=True)
    fixes = extracted["points"]
    root = ET.Element("kml", xmlns="http://www.opengis.net/kml/2.2")
    document = ET.SubElement(root, "Document")
    if fixes:
        _add_kml_styles(document)
    coordinates = [f"{lon},{lat}" for lon, lat in _wgs84_coordinates(fixes, coordinate_mode)]
    if len(coordinates) >= 2:
        track = ET.SubElement(document, "Placemark")
        ET.SubElement(track, "name").text = "Track"
        ET.SubElement(track, "styleUrl").text = "#track_line"
        line = ET.SubElement(track, "LineString")
        ET.SubElement(line, "tessellate").text = "1"
        ET.SubElement(line, "coordinates").text = " ".join(coordinates)

    for fix, coordinate in zip(fixes, coordinates):
        utc = fix["utc"]
        quality = fix["quality_label"]
        quality_label = _KML_QUALITY_ALIASES.get(quality, quality)
        style_label = quality_label if quality_label in _KML_QUALITY_COLORS else "other"
        satellites = fix["satellite_count"]
        description = [
            f"UTC: {utc}",
            f"Quality: {quality_label}",
            f"Satellites: {satellites if satellites is not None else 'Unknown'}",
        ]
        if fix["alt_m"] is not None:
            description.append(f"Altitude: {fix['alt_m']} m")
        placemark = ET.SubElement(document, "Placemark")
        ET.SubElement(placemark, "name").text = utc
        ET.SubElement(placemark, "description").text = "\n".join(description)
        ET.SubElement(placemark, "styleUrl").text = f"#q_{style_label}"
        point = ET.SubElement(placemark, "Point")
        ET.SubElement(point, "coordinates").text = coordinate
    output_path.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n")
    return _summary(extracted, output_path, "kml", coordinate_mode)
