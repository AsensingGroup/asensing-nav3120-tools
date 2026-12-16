"""Parse GGA positions and project tracks into a local WGS84 frame."""

from __future__ import annotations

from math import atan2, copysign, cos, degrees, hypot, isfinite, pi, radians, sin, sqrt
from typing import Iterator, NotRequired, TypedDict

from .nmea import QUALITY_LABELS, format_clock_time, parse_nmea_coordinate, parse_optional_float, unwrap_time

_WGS84_SEMI_MAJOR_M = 6378137.0
_WGS84_ECCENTRICITY_SQUARED = 6.6943799901413165e-3


class TrackPoint(TypedDict):
    time_s: float
    utc: str
    lat_deg: float
    lon_deg: float
    alt_m: float | None
    quality: int
    quality_label: str
    satellite_count: int | None
    diff_age_s: NotRequired[float | None]


def parse_gga_position(
    fields: list[str], time: float, previous_time: float | None
) -> TrackPoint | None:
    """Parse a fix from validated GGA sentence fields and an already parsed UTC."""
    try:
        lat_hemisphere, lon_hemisphere = fields[3], fields[5]
        if lat_hemisphere not in ("N", "S") or lon_hemisphere not in ("E", "W"):
            return None
        lat = parse_nmea_coordinate(fields[2], lat_hemisphere)
        lon = parse_nmea_coordinate(fields[4], lon_hemisphere)
        quality = int(fields[6])
    except (IndexError, ValueError):
        return None
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None
    if quality == 0 or quality not in QUALITY_LABELS:
        return None

    try:
        satellites = int(fields[7])
    except (IndexError, ValueError):
        satellites = None
    try:
        altitude = float(fields[9]) if fields[10] == "M" else None
    except (IndexError, ValueError):
        altitude = None
    time = unwrap_time(time, previous_time)
    return {
        "time_s": time,
        "utc": format_clock_time(time),
        "lat_deg": lat,
        "lon_deg": lon,
        "alt_m": altitude if altitude is not None and isfinite(altitude) else None,
        "quality": quality,
        "quality_label": QUALITY_LABELS[quality],
        "satellite_count": satellites if satellites is not None and satellites >= 0 else None,
        "diff_age_s": parse_optional_float(fields, 13),
    }


def _ecef(point: TrackPoint) -> tuple[float, float, float]:
    lat, lon = radians(point["lat_deg"]), radians(point["lon_deg"])
    height = point["alt_m"] if point["alt_m"] is not None else 0.0
    radius = _WGS84_SEMI_MAJOR_M / sqrt(1 - _WGS84_ECCENTRICITY_SQUARED * sin(lat) ** 2)
    return (
        (radius + height) * cos(lat) * cos(lon),
        (radius + height) * cos(lat) * sin(lon),
        (radius * (1 - _WGS84_ECCENTRICITY_SQUARED) + height) * sin(lat),
    )


def ecef_to_lla(x_m: float, y_m: float, z_m: float) -> tuple[float, float, float]:
    """Return WGS84 geodetic latitude, longitude and ellipsoidal height.

    Latitude and longitude are in degrees and height is in metres. Longitude is
    zero on the polar axis, and the origin uses latitude zero and height -a.
    """
    a = _WGS84_SEMI_MAJOR_M
    e2 = _WGS84_ECCENTRICITY_SQUARED
    horizontal_m = hypot(x_m, y_m)
    if z_m == 0:
        lon_deg = degrees(atan2(y_m, x_m)) if horizontal_m else 0.0
        return 0.0, lon_deg, horizontal_m - a
    abs_z_m = abs(z_m)
    if horizontal_m == 0:
        return copysign(90.0, z_m), 0.0, abs_z_m - a * sqrt(1 - e2)

    # For latitude in (0, pi/2), |Z| cot(latitude) + e² N cos(latitude)
    # decreases monotonically from infinity to zero.
    lower, upper = 0.0, pi / 2
    for _ in range(48):
        lat = (lower + upper) / 2
        sin_lat, cos_lat = sin(lat), cos(lat)
        radius_m = a / sqrt(1 - e2 * sin_lat**2)
        if horizontal_m * sin_lat > (abs_z_m + e2 * radius_m * sin_lat) * cos_lat:
            upper = lat
        else:
            lower = lat

    lat = (lower + upper) / 2
    sin_lat, cos_lat = sin(lat), cos(lat)
    height_m = (
        horizontal_m * cos_lat + abs_z_m * sin_lat - a * sqrt(1 - e2 * sin_lat**2)
    )
    return copysign(degrees(lat), z_m), degrees(atan2(y_m, x_m)), height_m


def relative_enu(points: list[TrackPoint]) -> Iterator[tuple[float, float, float]]:
    """Project onto the first fix's ENU frame using GGA height as an approximation."""
    if not points:
        return
    origin = points[0]
    x0, y0, z0 = _ecef(origin)
    lat, lon = radians(origin["lat_deg"]), radians(origin["lon_deg"])
    sin_lat, cos_lat, sin_lon, cos_lon = sin(lat), cos(lat), sin(lon), cos(lon)
    for point in points:
        x, y, z = _ecef(point)
        dx, dy, dz = x - x0, y - y0, z - z0
        radial = cos_lon * dx + sin_lon * dy
        east = -sin_lon * dx + cos_lon * dy
        north = -sin_lat * radial + cos_lat * dz
        up = cos_lat * radial + sin_lat * dz
        yield east, north, up
