"""Verify the full-resolution series, offline HTML and the plot CLI contract."""

from __future__ import annotations

import base64
import contextlib
import gzip
import io
import json
import re
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType
from unittest.mock import patch

from fae.accuracy import AccuracyInputError, collect_accuracy_series, evaluate_accuracy
from fae.cli import main
from fae.nmea import checksum
from fae.visualize import (
    VisualizationError,
    collect_plot_dataset,
    collect_track_pair,
    collect_track_series,
    export_interactive_html,
    render_interactive_html,
)
from tests.schema_contract import assert_matches_schema

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs" / "schemas" / "plot-output.schema.json"
DATA_SCRIPT = re.compile(r'const PAYLOAD_GZIP_B64 = "([A-Za-z0-9+/=]+)";')
TRACK_COLUMNS = {"time_s", "utc", "quality", "satellite_count", "diff_age_s", "east_m", "north_m"}
TRUTH_COLUMNS = {
    "ref_east_m", "ref_north_m", "horizontal_m", "vertical_m", "along_track_m", "cross_track_m",
    "speed_mps", "heading_deg",
}


def run(argv: list[str]) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


def _nmea(payload: str) -> str:
    return f"${payload}*{checksum(payload)}"


def _gga(
    time: str, *, longitude: str = "00000.000000", quality: int = 4,
    altitude: float = 0.0, satellites: str = "18", diff_age: str = "",
) -> str:
    return _nmea(
        f"GNGGA,{time},0000.000000,N,{longitude},E,{quality},{satellites},0.8,{altitude},M,0,M,{diff_age},"
    )


class VisualizeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def setUp(self) -> None:
        self.root = Path(self.enterContext(TemporaryDirectory(dir=ROOT)))
        self.estimate = self.root / "estimate.nmea"
        self.html = self.root / "plots" / "result.html"

    def write_lines(self, path: Path, *lines: str) -> None:
        path.write_text("\n".join(lines) + "\n", encoding="ascii")

    def embedded_dataset(self, document: str) -> dict[str, object]:
        scripts = DATA_SCRIPT.findall(document)
        self.assertEqual(len(scripts), 1)
        return json.loads(gzip.decompress(base64.b64decode(scripts[0], validate=True)))

    def assert_series_contract(self, dataset: dict[str, object]) -> None:
        self.assertEqual(dataset.keys(), {
            "schema_version", "has_truth", "mode", "input_path", "reference_path", "total_epochs",
            "matched_epochs", "summary", "series",
        })
        self.assertEqual(dataset["schema_version"], "1.0")
        series = dataset["series"]
        self.assertEqual(series.keys(), TRACK_COLUMNS | TRUTH_COLUMNS)
        for key in series:
            with self.subTest(key=key):
                if key in TRACK_COLUMNS or dataset["has_truth"]:
                    self.assertIsInstance(series[key], list)
                    self.assertEqual(len(series[key]), dataset["matched_epochs"])
                else:
                    self.assertIsNone(series[key])

    def test_accuracy_series_uses_interpolated_ie_reference_and_heading(self) -> None:
        reference = self.root / "truth.txt"
        heading = self.root / "heading.nmea"
        self.write_lines(
            self.estimate,
            _gga("000001.250", longitude="00000.002000", altitude=-2.0, diff_age="0.5"),
            _gga("000001.500", longitude="00000.002000", quality=5, diff_age="nan"),
            _gga("000003.000", diff_age="9"),
            _nmea("GNRMC,000001.250,A,0000,N,00000,E,10,0"),
        )
        self.write_lines(
            reference,
            "GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL",
            "(sec) (+/-D M S) (+/-D M S) (m) (deg) (deg) (deg) (m/s) (m/s) (m/s) (m)",
            "19.000 0 0 0 0 0 0.000 0.0 0.0 0.0 0.0 1 2.0 0.0 0.0 0.0",
            "19.500 0 0 0 0 0 0.120 0.0 0.0 0.0 0.0 1 2.0 0.0 0.0 0.0",
        )
        self.write_lines(heading, _nmea("PASHR,000001.250,359.0,T"))
        options = {"truth_path": reference, "truth_format": "ie", "heading_path": heading, "mode": "ort"}
        dataset = collect_accuracy_series(self.estimate, **options)
        self.assert_series_contract(dataset)
        self.assertTrue(dataset["has_truth"])
        self.assertEqual(dataset["summary"], evaluate_accuracy(self.estimate, **options))
        self.assertEqual((dataset["matched_epochs"], dataset["total_epochs"]), (2, 3))
        series = dataset["series"]
        self.assertEqual(series["time_s"], [1.25, 1.5])
        self.assertEqual(series["utc"], ["00:00:01.250", "00:00:01.500"])
        self.assertEqual(series["quality"], ["rtk_fixed", "rtk_float"])
        self.assertEqual(series["satellite_count"], [18, 18])
        self.assertEqual(series["diff_age_s"], [0.5, None])
        self.assertEqual(series["ref_east_m"], [0.0, 1.8553])
        self.assertEqual(series["east_m"], [1.8553, 1.8553])
        self.assertEqual(series["north_m"], series["ref_north_m"])
        self.assertEqual(series["along_track_m"], [0.0, 0.0])
        self.assertEqual(series["cross_track_m"], series["horizontal_m"])
        self.assertAlmostEqual(series["horizontal_m"][0], 1.855324, places=5)
        self.assertAlmostEqual(series["vertical_m"][0], -2.0, places=5)
        self.assertAlmostEqual(series["speed_mps"][0], 3.144444, places=5)
        self.assertIsNone(series["speed_mps"][1])
        self.assertEqual(series["heading_deg"], [1.0, None])

        report = export_interactive_html(self.estimate, self.html, **options)
        assert_matches_schema(self, report, self.schema)
        self.assertEqual(report["reference_path"], str(reference))
        self.assertEqual(report["plotted_epochs"], 2)
        expected = {**dataset, "series": {**series, "vertical_m": [abs(value) for value in series["vertical_m"]]}}
        self.assertEqual(self.embedded_dataset(self.html.read_text(encoding="utf-8")), expected)

    def test_track_series_has_no_truth_and_unwraps_midnight(self) -> None:
        self.write_lines(
            self.estimate,
            _gga("235959.900", satellites="", longitude="00000.002000"),
            _gga("000000.100", satellites="", longitude="00000.003000", quality=1),
        )
        dataset = collect_track_series(self.estimate)
        self.assert_series_contract(dataset)
        self.assertFalse(dataset["has_truth"])
        self.assertIsNone(dataset["reference_path"])
        self.assertIsNone(dataset["summary"])
        self.assertEqual((dataset["matched_epochs"], dataset["total_epochs"]), (2, 2))
        series = dataset["series"]
        self.assertEqual(series["time_s"], [86399.9, 86400.1])
        self.assertEqual(series["utc"], ["23:59:59.900", "00:00:00.100"])
        self.assertEqual(series["quality"], ["rtk_fixed", "single_point"])

        self.assertEqual(series["satellite_count"], [None, None])
        self.assertEqual(series["east_m"], [0.0, 1.8553])
        self.assertEqual(series["north_m"], [0.0, 0.0])

        title = '測試 </title><script src="remote.js">'
        report = export_interactive_html(self.estimate, self.html, title=title)
        assert_matches_schema(self, report, self.schema)
        document = self.html.read_text(encoding="utf-8")
        self.assertIn("測試 &lt;/title&gt;", document)
        self.assertNotIn('<script src=', document)
        self.assertEqual(self.embedded_dataset(document), dataset)

    def test_track_series_preserves_finite_diff_ages_and_missing_fields(self) -> None:
        self.write_lines(
            self.estimate, *(
                _gga(f"00000{index}", diff_age=value)
                for index, value in enumerate(("1.25", "0", "-1", "", "inf", "bad"))
            ),
        )
        self.assertEqual(
            collect_track_series(self.estimate)["series"]["diff_age_s"],
            [1.25, 0.0, -1.0, None, None, None],
        )

    def test_embedded_json_cannot_close_or_enter_script_markup(self) -> None:
        self.write_lines(self.estimate, _gga("000000"))
        dataset = collect_track_series(self.estimate)
        dataset["input_path"] = "<!--<script> </ScRiPt><script>alert(1)</script>"
        document = render_interactive_html(dataset)
        self.assertNotIn("<!--<script>", document)
        self.assertNotIn("</ScRiPt>", document)
        self.assertNotIn("<script>alert(1)", document)
        self.assertEqual(self.embedded_dataset(document), dataset)

    def test_compressed_html_normalizes_only_error_columns_and_preserves_every_epoch(self) -> None:
        count = 6000
        errors = [-0.125, 0.0, None, 2.375] * (count // 4)
        keys = TRUTH_COLUMNS - {"ref_east_m", "ref_north_m"}
        series = {
            "time_s": [epoch / 10 for epoch in range(count)],
            "east_m": [epoch * -0.0032 for epoch in range(count)],
            "quality": ["rtk_fixed"] * count,
            **dict.fromkeys(keys, errors),
        }
        dataset = {"has_truth": True, "matched_epochs": count, "series": series}
        document = render_interactive_html(dataset)
        expected = {
            **dataset,
            "series": {**series, **dict.fromkeys(keys, [0.125, 0.0, None, 2.375] * (count // 4))},
        }
        self.assertEqual(self.embedded_dataset(document), expected)
        self.assertEqual(series["vertical_m"][0], -0.125)
        raw_size = len(json.dumps(expected, separators=(",", ":")).encode("utf-8"))
        self.assertLess(len(document.encode("utf-8")), 0.6 * raw_size)
        self.assertIn('new DecompressionStream("gzip")', document)
        self.assertIn("does not support gzip decompression", document)

    def test_export_is_lossless_for_2500_epochs(self) -> None:
        count = 2500
        self.write_lines(self.estimate, *(
            _gga(f"00{epoch // 600:02d}{epoch // 10 % 60:02d}.{epoch % 10}")
            for epoch in range(count)
        ))
        for options in ({}, {"static_lla": (0.0, 0.0, 0.0)}):
            with self.subTest(options=options):
                report = export_interactive_html(self.estimate, self.html, **options)
                assert_matches_schema(self, report, self.schema)
                dataset = self.embedded_dataset(self.html.read_text(encoding="utf-8"))
                self.assert_series_contract(dataset)
                self.assertFalse(report["downsampled"])
                self.assertEqual(report["plotted_epochs"], count)
                self.assertEqual(dataset["series"]["time_s"], [epoch / 10 for epoch in range(count)])

    def test_cli_writes_html_with_static_reference(self) -> None:
        self.write_lines(self.estimate, _gga("000000"))
        status, stdout, stderr = run([
            "plot", "--input", str(self.estimate), "--output", str(self.html),
            "--static-lla", "-1,0,0", "--mode", "rtk", "--title", "Offline plots",
        ])
        self.assertEqual((status, stderr), (0, ""))
        report = json.loads(stdout)
        assert_matches_schema(self, report, self.schema)
        self.assertEqual(report["html_path"], str(self.html))
        self.assertEqual(report["mode"], "rtk")
        self.assertEqual(report["png_paths"], [])
        self.assertTrue(report["has_truth"])
        self.assertIsNone(report["reference_path"])
        document = self.html.read_text(encoding="utf-8")
        self.assertIn("<title>Offline plots</title>", document)
        self.assertEqual(self.embedded_dataset(document)["summary"]["reference"]["static_lla"], [-1.0, 0.0, 0.0])

    def test_eval_routes_share_truth_origin_even_when_devices_start_at_different_epochs(self) -> None:
        reference = self.root / "truth.nmea"
        second = self.root / "second.nmea"
        first_epoch = _gga("000000")
        second_epoch = _gga("000001", longitude="00000.002000")
        self.write_lines(reference, first_epoch, second_epoch)
        self.write_lines(self.estimate, first_epoch)
        self.write_lines(second, second_epoch, _gga("000002", longitude="00000.004000"))
        first, later = (
            collect_plot_dataset(path, truth_path=reference, shared_route=True)
            for path in (self.estimate, second)
        )
        self.assertEqual(first["route"]["east_m"], [0.0])
        self.assertEqual(later["route"]["east_m"], [3.7106, 7.4213])
        self.assertEqual(later["route"]["ref_east_m"], first["route"]["ref_east_m"])
        self.assertEqual(later["route"]["ref_east_m"], [0.0, 3.7106])
        self.assertEqual(later["matched_epochs"], 1)

    def test_track_pair_shares_enu_origin_of_primary_track(self) -> None:
        secondary = self.root / "secondary.nmea"
        self.write_lines(self.estimate, _gga("000000"), _gga("000001", longitude="00000.002000"))
        self.write_lines(secondary, _gga("000001", longitude="00000.002000"))
        primary_dataset, secondary_dataset = collect_track_pair(self.estimate, secondary)
        self.assert_series_contract(primary_dataset)
        self.assert_series_contract(secondary_dataset)
        self.assertEqual(primary_dataset["series"]["east_m"], [0.0, 3.7106])
        self.assertEqual(secondary_dataset["series"]["east_m"], [3.7106])
        self.assertEqual(secondary_dataset["input_path"], str(secondary))
        with self.assertRaisesRegex(VisualizationError, "leap_seconds must be finite"):
            collect_track_pair(self.estimate, secondary, leap_seconds=float("nan"))

    def test_cli_empty_track_and_unmatched_accuracy_return_two_with_html(self) -> None:
        reference = self.root / "truth.nmea"
        self.write_lines(reference, _gga("000005"))
        for lines, options, total in (
            ([], [], 0),
            ([_gga("000000")], ["--truth", str(reference)], 1),
        ):
            with self.subTest(options=options):
                self.write_lines(self.estimate, *lines)
                status, stdout, stderr = run([
                    "plot", "--input", str(self.estimate), "--output", str(self.html), *options,
                ])
                self.assertEqual((status, stderr), (2, ""))
                report = json.loads(stdout)
                assert_matches_schema(self, report, self.schema)
                self.assertEqual(report["status"], "no_usable_points")
                self.assertEqual(report["total_epochs"], total)
                dataset = self.embedded_dataset(self.html.read_text(encoding="utf-8"))
                self.assert_series_contract(dataset)
                self.assertEqual(dataset["series"]["time_s"], [])

    def test_cli_accepts_png_only_or_both_outputs_and_passes_full_dataset(self) -> None:
        self.write_lines(self.estimate, _gga("000001"), _gga("000002"))
        png_dir = self.root / "png"
        png = png_dir / "trajectory.png"
        package = ModuleType("fae_plot")
        charts = ModuleType("fae_plot.charts")

        def render_png_charts(dataset, path):
            self.assertEqual(dataset, collect_track_series(self.estimate))
            self.assertEqual(path, png_dir)
            path.mkdir(exist_ok=True)
            png.write_bytes(b"synthetic chart")
            return [png]

        charts.render_png_charts = render_png_charts
        for outputs in ([], ["--output", str(self.html)]):
            with self.subTest(outputs=outputs), patch.dict(sys.modules, {"fae_plot": package, "fae_plot.charts": charts}):
                status, stdout, stderr = run([
                    "plot", "--input", str(self.estimate), "--png-dir", str(png_dir), *outputs,
                ])
                self.assertEqual((status, stderr), (0, ""))
                report = json.loads(stdout)
                assert_matches_schema(self, report, self.schema)
                self.assertEqual(report["png_paths"], [str(png)])
                self.assertTrue(png.is_file())
                self.assertEqual(report["html_path"], str(self.html) if outputs else "")
                self.assertEqual(self.html.is_file(), bool(outputs))

    def test_cli_reports_missing_output_input_or_optional_png_dependency(self) -> None:
        with patch.dict(sys.modules, {"fae_plot": None, "fae_plot.charts": None}):
            for options, message in (
                ([], "--output or --png-dir"),
                (["--output", str(self.html)], "Cannot load positioning track"),
                (["--png-dir", str(self.root / "png")], "requires fae_plot and matplotlib"),
            ):
                with self.subTest(options=options):
                    status, stdout, stderr = run(["plot", "--input", str(self.estimate), *options])
                    self.assertEqual((status, stdout), (1, ""))
                    self.assertIn(message, stderr)
        self.assertFalse(self.html.exists())

    def test_cli_reports_lazy_matplotlib_failure(self) -> None:
        self.write_lines(self.estimate, _gga("000001"))
        charts = ModuleType("fae_plot.charts")

        def render_png_charts(dataset, path):
            raise RuntimeError("Matplotlib is unavailable")

        charts.render_png_charts = render_png_charts
        with patch.dict(sys.modules, {"fae_plot": ModuleType("fae_plot"), "fae_plot.charts": charts}):
            status, stdout, stderr = run([
                "plot", "--input", str(self.estimate), "--png-dir", str(self.root / "png"), "--output", str(self.html),
            ])
        self.assertEqual((status, stdout), (1, ""))
        self.assertIn("Matplotlib is unavailable", stderr)
        self.assertFalse(self.html.exists())

    def test_collectors_validate_invalid_parameters(self) -> None:
        with self.assertRaisesRegex(AccuracyInputError, "exactly one"):
            collect_accuracy_series(self.estimate)
        with self.assertRaisesRegex(VisualizationError, "leap_seconds must be finite"):
            collect_track_series(self.estimate, leap_seconds=float("nan"))

    def test_schema_rejects_missing_extra_and_inconsistent_fields(self) -> None:
        self.write_lines(self.estimate, _gga("000000"))
        report = export_interactive_html(self.estimate, self.html)
        missing_path = {key: value for key, value in report.items() if key != "html_path"}
        for malformed in (
            missing_path, {**report, "extra": True}, {**report, "downsampled": True},
            {**report, "plotted_epochs": 0}, {**report, "status": "no_usable_points"},
            {**report, "reference_path": "unexpected.txt"},
        ):
            with self.subTest(malformed=malformed), self.assertRaises(AssertionError):
                assert_matches_schema(self, malformed, self.schema)
