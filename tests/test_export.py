"""Tests for NMEA track extraction and coordinate privacy modes."""

from __future__ import annotations

import json
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae.export import (
    ExportConfigError,
    export_geojson,
    export_kml,
    export_nmea_filtered,
    extract_nmea,
)
from fae.nmea import checksum
from tests.schema_contract import assert_matches_schema

KML_NS = {"kml": "http://www.opengis.net/kml/2.2"}
SCHEMA_PATH = ROOT / "docs" / "schemas" / "export-output.schema.json"


def _sentence(payload: str) -> str:
    return f"${payload}*{checksum(payload)}"


def _gga(
    time: str,
    *,
    latitude: str = "1234.5678,S",
    longitude: str = "04512.3456,W",
    quality: int = 4,
    satellites: str = "12",
    altitude: str = "25.5",
    diff_age: str = "",
) -> str:
    return _sentence(
        f"GNGGA,{time},{latitude},{longitude},{quality},{satellites},0.8,{altitude},M,,M,{diff_age},"
    )


def _rmc(time: str, date: str, status: str = "A") -> str:
    return _sentence(f"GPRMC,{time},{status},1234.5678,S,04512.3456,W,0.0,0.0,{date},,,A")


class ExportTest(unittest.TestCase):
    def setUp(self) -> None:
        token = uuid4().hex
        self.input = ROOT / f"export-test-{token}.input"
        self.output = ROOT / f"export-test-{token}.output"
        self.addCleanup(self.input.unlink, missing_ok=True)
        self.addCleanup(self.output.unlink, missing_ok=True)

    def _write_input(self, *lines: str) -> None:
        self.input.write_text("".join(line + "\n" for line in lines), encoding="utf-8-sig")

    def _write_track(self) -> None:
        self._write_input(
            _gga("120000.000"),
            _gga("120001.000", latitude="1234.6278,S", longitude="04512.2856,W"),
        )

    def test_export_summaries_match_schema(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        rmc = _rmc("120000.000", "010125")
        for status, lines in (
            ("ok", (rmc, _gga("120000.000"))),
            ("no_usable_points", (rmc,)),
        ):
            self._write_input(*lines)
            for export, modes in (
                (export_nmea_filtered, (None,)),
                (export_geojson, ("relative", "coarse", "raw")),
                (export_kml, (None, "coarse")),
            ):
                for mode in modes:
                    with self.subTest(status=status, export=export.__name__, mode=mode):
                        options = {} if mode is None else {"coordinate_mode": mode}
                        summary = export(self.input, self.output, **options)
                        self.assertEqual(summary["status"], status)
                        assert_matches_schema(self, summary, schema)

    def test_extracts_valid_fixes_and_dates_across_midnight(self) -> None:
        first = _gga("235959.500", diff_age="2.5")
        second = _gga("000000.500", quality=5, satellites="", altitude="nan")
        bad_checksum = first[:-2] + ("01" if first.endswith("00") else "00")
        next_day = _rmc("000000.000", "010100")
        first_day = _rmc("235959.000", "311299")
        no_date = _rmc("000000.200", "")
        invalid_date = _rmc("000000.300", "310200", status="V")
        self._write_input(
            "receiver log",
            first_day,
            f"  {first} ",
            "$GPGGA,000000.250",
            bad_checksum,
            _gga("000000.000", latitude="9134.5678,S"),
            _gga("000000.000", quality=0),
            next_day,
            no_date,
            invalid_date,
            next_day,
            second,
        )
        extracted = extract_nmea(self.input)
        self.assertEqual(
            extracted["counts"],
            {
                "lines_total": 12,
                "gga_valid": 2,
                "rmc_valid": 5,
                "checksum_failures": 2,
                "kept_points": 2,
            },
        )
        self.assertEqual(extracted["dates_utc"], ["1999-12-31", "2000-01-01"])
        self.assertEqual(
            extracted["nmea_lines"],
            [first_day, first, next_day, no_date, invalid_date, next_day, second],
        )
        points = extracted["points"]
        self.assertEqual(
            points[0],
            {
                "time_s": 86399.5,
                "utc": "23:59:59.500",
                "lat_deg": -12.57613,
                "lon_deg": -45.20576,
                "alt_m": 25.5,
                "quality": 4,
                "quality_label": "rtk_fixed",
                "satellite_count": 12,
                "diff_age_s": 2.5,
            },
        )
        self.assertEqual(points[1]["time_s"], 86400.5)
        self.assertEqual(points[1]["utc"], "00:00:00.500")
        self.assertEqual(points[1]["quality_label"], "rtk_float")
        self.assertIsNone(points[1]["alt_m"])
        self.assertIsNone(points[1]["satellite_count"])
        self.assertIsNone(points[1]["diff_age_s"])

        without_rmc = extract_nmea(self.input, include_rmc=False)
        self.assertEqual(without_rmc["nmea_lines"], [first, second])
        self.assertEqual(without_rmc["dates_utc"], [])
        self.assertEqual(without_rmc["counts"]["rmc_valid"], 0)

    def test_decimation_uses_last_kept_fix_and_preserves_rmc(self) -> None:
        first, close, threshold, too_close, last = (
            _gga(time)
            for time in ("235959.000", "235959.400", "235959.999999", "000000.200", "000001.000")
        )
        rmc = _rmc("235959.400", "311299")
        self._write_input(first, close, rmc, threshold, threshold, too_close, last)

        all_fixes = extract_nmea(self.input)
        self.assertEqual(all_fixes["counts"]["gga_valid"], 6)
        self.assertEqual(all_fixes["nmea_lines"], [first, close, rmc, threshold, too_close, last])

        summary = export_nmea_filtered(self.input, self.output, min_interval_s=1.0)
        self.assertEqual(
            self.output.read_bytes(), ("\n".join((first, rmc, threshold, last)) + "\n").encode()
        )
        self.assertEqual(summary["counts"]["kept_points"], 3)
        self.assertEqual(summary["dates_utc"], ["1999-12-31"])
        self.assertEqual(summary["format"], "nmea")
        self.assertEqual(summary["coordinate_mode"], "raw")

    def test_relative_geojson_omits_absolute_position_and_height(self) -> None:
        self._write_track()
        summary = export_geojson(self.input, self.output)
        raw_output = self.output.read_bytes()
        collection = json.loads(raw_output)
        self.assertEqual(collection["type"], "FeatureCollection")
        first, second = collection["features"]
        self.assertEqual(first["geometry"], {"type": "Point", "coordinates": [0.0, 0.0]})
        self.assertEqual(first["properties"]["coordinate_mode"], "relative_enu_m")
        east, north = second["geometry"]["coordinates"]
        self.assertAlmostEqual(east, 108.66, delta=0.1)
        self.assertAlmostEqual(north, -110.63, delta=0.1)
        self.assertEqual((east, north), (round(east, 3), round(north, 3)))
        for token in (b"12.57613", b"45.20576", b"25.5", b"lat_deg", b"lon_deg"):
            self.assertNotIn(token, raw_output)
        self.assertEqual(summary["schema_version"], "1.0")
        self.assertEqual(summary["status"], "ok")
        self.assertEqual(summary["format"], "geojson")
        self.assertEqual(summary["coordinate_mode"], "relative")
        self.assertEqual(summary["output_path"], str(self.output))
        self.assertEqual(summary["dates_utc"], [])
        self.assertEqual(json.loads(json.dumps(summary)), summary)
        self.assertEqual(export_geojson(self.input, self.output), summary)
        self.assertEqual(self.output.read_bytes(), raw_output)

    def test_wgs84_geojson_modes(self) -> None:
        self._write_track()
        for mode, expected in (("coarse", [-45.21, -12.58]), ("raw", [-45.20576, -12.57613])):
            with self.subTest(mode=mode):
                summary = export_geojson(self.input, self.output, coordinate_mode=mode)
                first = json.loads(self.output.read_bytes())["features"][0]
                self.assertEqual(first["geometry"]["coordinates"], expected)
                self.assertEqual(first["properties"]["coordinate_mode"], mode)
                self.assertEqual(summary["coordinate_mode"], mode)

    def test_kml_modes_and_relative_rejection(self) -> None:
        self._write_track()
        for options, mode, expected in (
            ({}, "raw", ["-45.20576,-12.57613", "-45.20476,-12.57713"]),
            ({"coordinate_mode": "coarse"}, "coarse", ["-45.21,-12.58", "-45.2,-12.58"]),
        ):
            with self.subTest(mode=mode):
                summary = export_kml(self.input, self.output, **options)
                root = ET.fromstring(self.output.read_bytes())
                nodes = root.findall(".//kml:Placemark/kml:Point/kml:coordinates", KML_NS)
                self.assertEqual([node.text for node in nodes], expected)
                tracks = root.findall(".//kml:Placemark[kml:LineString]", KML_NS)
                self.assertEqual(len(tracks), 1)
                track = tracks[0]
                self.assertEqual(track.findtext("kml:name", namespaces=KML_NS), "Track")
                self.assertEqual(track.findtext("kml:styleUrl", namespaces=KML_NS), "#track_line")
                self.assertEqual(track.findtext("kml:LineString/kml:tessellate", namespaces=KML_NS), "1")
                self.assertEqual(
                    track.findtext("kml:LineString/kml:coordinates", namespaces=KML_NS), " ".join(expected)
                )
                style = root.find(".//kml:Style[@id='track_line']/kml:LineStyle", KML_NS)
                self.assertIsNotNone(style)
                self.assertEqual(style.findtext("kml:color", namespaces=KML_NS), "ccff6600")
                self.assertEqual(style.findtext("kml:width", namespaces=KML_NS), "2")
                self.assertEqual(summary["format"], "kml")
                self.assertEqual(summary["coordinate_mode"], mode)
        previous = self.output.read_bytes()
        with self.assertRaisesRegex(
            ExportConfigError, "^KML requires WGS84 coordinates; use coarse or raw mode$"
        ):
            export_kml(self.input, self.output, coordinate_mode="relative")
        with self.assertRaisesRegex(ExportConfigError, "coordinate_mode"):
            export_geojson(self.input, self.output, coordinate_mode="unknown")
        self.assertEqual(self.output.read_bytes(), previous)

    def test_kml_placemarks_show_fix_quality_and_metadata(self) -> None:
        fixes = (
            (4, "rtk_fixed", "ff00cc00", "rtk_fixed"),
            (5, "rtk_float", "ff00ccff", "rtk_float"),
            (2, "dgps", "ffffff00", "dgps"),
            (1, "single", "ff0000ff", "single"),
            (6, "dead_reckoning", "ffff00ff", "dead_reckoning"),
            (3, "other", "ff888888", "pps"),
        )
        self._write_input(*(
            _gga(f"1200{second:02d}.000", quality=quality)
            for second, (quality, _, _, _) in enumerate(fixes)
        ))
        export_kml(self.input, self.output)
        document = ET.fromstring(self.output.read_bytes()).find("kml:Document", KML_NS)
        placemarks = document.findall("kml:Placemark[kml:Point]", KML_NS)
        self.assertEqual(len(placemarks), len(fixes))
        for second, (placemark, (_, label, color, quality_label)) in enumerate(zip(placemarks, fixes)):
            with self.subTest(label=label):
                icon_style = document.find(f"kml:Style[@id='q_{label}']/kml:IconStyle", KML_NS)
                self.assertIsNotNone(icon_style)
                self.assertEqual(icon_style.findtext("kml:color", namespaces=KML_NS), color)
                self.assertEqual(icon_style.findtext("kml:scale", namespaces=KML_NS), "0.5")
                self.assertEqual(
                    icon_style.findtext("kml:Icon/kml:href", namespaces=KML_NS),
                    "http://maps.google.com/mapfiles/kml/shapes/shaded_dot.png",
                )
                utc = f"12:00:{second:02d}.000"
                self.assertEqual(placemark.findtext("kml:name", namespaces=KML_NS), utc)
                self.assertEqual(placemark.findtext("kml:styleUrl", namespaces=KML_NS), f"#q_{label}")
                description = placemark.findtext("kml:description", namespaces=KML_NS)
                for detail in (f"UTC: {utc}", f"Quality: {quality_label}", "Satellites: 12", "Altitude: 25.5 m"):
                    self.assertIn(detail, description)

    def test_kml_single_fix_has_no_track_or_unavailable_altitude(self) -> None:
        self._write_input(_gga("120000.000", satellites="", altitude=""))
        export_kml(self.input, self.output)
        root = ET.fromstring(self.output.read_bytes())
        placemark, = root.findall(".//kml:Placemark", KML_NS)
        self.assertIsNotNone(placemark.find("kml:Point", KML_NS))
        self.assertIsNone(root.find(".//kml:LineString", KML_NS))
        description = placemark.findtext("kml:description", namespaces=KML_NS, default="")
        self.assertIn("Satellites: Unknown", description)
        self.assertNotIn("Altitude", description)

    def test_reports_no_usable_points_for_empty_and_rmc_only_inputs(self) -> None:
        rmc = _rmc("120001.000", "010125")
        for lines, dates, nmea_bytes in (((), [], b""), ((rmc,), ["2025-01-01"], (rmc + "\n").encode())):
            with self.subTest(lines=len(lines)):
                self._write_input(*lines)
                nmea = export_nmea_filtered(self.input, self.output)
                self.assertEqual(self.output.read_bytes(), nmea_bytes)
                geojson = export_geojson(self.input, self.output)
                self.assertEqual(json.loads(self.output.read_bytes())["features"], [])
                kml = export_kml(self.input, self.output)
                document = ET.fromstring(self.output.read_bytes()).find("kml:Document", KML_NS)
                self.assertIsNotNone(document)
                self.assertEqual(list(document), [])
                for summary in (nmea, geojson, kml):
                    self.assertEqual(summary["status"], "no_usable_points")
                    self.assertEqual(summary["counts"]["kept_points"], 0)
                    self.assertEqual(summary["dates_utc"], dates)

    def test_extracts_embedded_and_multiple_sentences_with_binary_junk(self) -> None:
        gga1 = _gga("120000.000")
        gga2 = _gga("120001.000", quality=5)
        rmc = _rmc("120000.000", "010125")
        self._write_input(
            f"\x13\xdeRTCM{gga1}\x00tail",
            f"$\x00\x00{rmc}\x01\x02",
            f"$\x00\x00{gga2}{_gga('120002.000')}trailing",
        )
        extracted = extract_nmea(self.input)
        self.assertEqual(
            extracted["counts"],
            {
                "lines_total": 3,
                "gga_valid": 3,
                "rmc_valid": 1,
                "checksum_failures": 0,
                "kept_points": 3,
            },
        )
        self.assertEqual(extracted["dates_utc"], ["2025-01-01"])
        self.assertEqual(
            extracted["nmea_lines"],
            [gga1, rmc, gga2, _gga("120002.000")],
        )


if __name__ == "__main__":
    unittest.main()
