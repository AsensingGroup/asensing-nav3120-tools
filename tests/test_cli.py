"""Tests for the FAE command line interface."""

from __future__ import annotations

import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fae.cli import EXIT_INPUT_ERROR, EXIT_NO_USABLE_DATA, EXIT_OK, main
from fae.nmea import checksum
from tests.test_rtcm import corrupt_crc, frame, message

FIXTURES = Path(__file__).resolve().parent / "fixtures"


def run(argv: list[str]) -> tuple[int, str, str]:
    """Run the CLI with captured stdout and stderr."""
    out = io.StringIO()
    err = io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        code = main(argv)
    return code, out.getvalue(), err.getvalue()


BAD_CHECKSUM = (
    "$GPGGA,105801.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,-8.456,M,,*00\n"
)


class AnalyzeCommandTest(unittest.TestCase):
    """Exit codes and JSON output."""

    def test_ok_returns_zero_and_json(self) -> None:
        code, output, _ = run(["analyze", "--gga", str(FIXTURES / "gga_basic.nmea")])
        self.assertEqual(code, EXIT_OK)
        report = json.loads(output)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["quality"]["fixed_epochs"], 8)

    def test_rejected_input_returns_two(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rejected.nmea"
            path.write_text(BAD_CHECKSUM, encoding="ascii")
            code, output, _ = run(["analyze", "--gga", str(path)])
        self.assertEqual(code, EXIT_NO_USABLE_DATA)
        self.assertEqual(json.loads(output)["status"], "all_epochs_rejected")

    def test_missing_file_returns_one(self) -> None:
        code, output, error = run(["analyze", "--gga", str(FIXTURES / "absent.nmea")])
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertEqual(output, "")
        self.assertIn("input file not found", error)

    def test_unreadable_file_returns_one(self) -> None:
        with patch("fae.cli.analyze_gga", side_effect=PermissionError("permission denied")):
            code, output, error = run(["analyze", "--gga", str(FIXTURES / "gga_basic.nmea")])
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertEqual(output, "")
        self.assertIn("error: permission denied", error)

    def test_invalid_expected_interval_returns_one(self) -> None:
        self.assert_invalid_sampling_option("expected-interval")

    def test_invalid_gap_factor_returns_one(self) -> None:
        self.assert_invalid_sampling_option("gap-factor")

    def assert_invalid_sampling_option(self, option: str) -> None:
        for value in ("0", "-1", "nan", "inf"):
            with self.subTest(value=value):
                code, output, error = run([
                    "analyze", "--gga", str(FIXTURES / "gga_basic.nmea"), f"--{option}", value,
                ])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(f"error: {option.replace('-', '_')} must be finite and positive", error)

    def test_expected_interval_is_passed_through(self) -> None:
        code, output, _ = run(
            [
                "analyze",
                "--gga",
                str(FIXTURES / "gga_basic.nmea"),
                "--expected-interval",
                "0.5",
                "--gap-factor",
                "3",
            ]
        )
        self.assertEqual(code, EXIT_OK)
        report = json.loads(output)
        self.assertAlmostEqual(report["sampling"]["interval_s"], 0.5)
        self.assertAlmostEqual(report["sampling"]["gap_threshold_factor"], 3.0)

    def test_output_is_json_ending_with_newline(self) -> None:
        code, output, _ = run(["analyze", "--gga", str(FIXTURES / "gga_basic.nmea")])
        self.assertEqual(code, EXIT_OK)
        self.assertTrue(output.endswith("\n"))
        self.assertIsInstance(json.loads(output), dict)


class UsageErrorTest(unittest.TestCase):
    def test_missing_required_arguments_return_one(self) -> None:
        for command, required_option in (
            ("analyze", "--gga"), ("probe", "--input"), ("split-rtcm", "--input"), ("compare", "--primary"),
        ):
            with self.subTest(command=command):
                code, output, error = run([command])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(required_option, error)

    def test_removed_commands_and_options_return_one(self) -> None:
        for argv in (["ins"], ["replay"], ["run"], ["diagnose", "--origin", "field_log"]):
            with self.subTest(argv=argv):
                code, output, _ = run(argv)
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")

    def test_subcommand_help_exits_successfully(self) -> None:
        for command in ("analyze", "compare"):
            with self.subTest(command=command), redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    main([command, "--help"])
                self.assertEqual(raised.exception.code, EXIT_OK)


class AccuracyCommandTest(unittest.TestCase):
    def test_accuracy_uses_scene_windows(self) -> None:
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            scenes = Path(directory) / "scenes.csv"
            scenes.write_text("utc,10:56:22,10:56:23,开阔\n", encoding="utf-8")
            code, output, error = run([
                "accuracy", "--input", str(FIXTURES / "gga_basic.nmea"),
                "--static-lla", "31.2,121.5,36.7", "--scenes", str(scenes),
            ])
        self.assertEqual(code, EXIT_OK, error)
        self.assertEqual([(scene["name"], scene["matched_epochs"]) for scene in json.loads(output)["scenes"]],
                         [("开阔", 2)])

    def test_accuracy_matches_truth_track(self) -> None:
        nmea = FIXTURES / "gga_basic.nmea"
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            truth = Path(directory) / "truth.nmea"
            truth.write_text(nmea.read_text(encoding="ascii").splitlines()[0] + "\n", encoding="ascii")
            code, output, error = run([
                "accuracy", "--nmea", str(nmea), "--truth", str(truth), "--truth-format", "nmea",
                "--time-tolerance", "0", "--error-threshold", "5",
            ])
        self.assertEqual(code, EXIT_OK, error)
        report = json.loads(output)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["reference"]["mode"], "truth_track")
        self.assertEqual(report["input"]["matched_epochs"], 1)
        self.assertEqual(report["input"]["time_tolerance_s"], 0.0)
        self.assertEqual(report["error_threshold_m"], 5.0)
        self.assertEqual(report["overall"]["horizontal_m"]["max"], 0.0)

    def test_accuracy_accepts_negative_latitude_in_static_lla(self) -> None:
        code, output, error = run([
            "accuracy", "--nmea", str(FIXTURES / "gga_basic.nmea"),
            "--static-lla", "-31.2,121.5,36.7",
        ])
        self.assertEqual(code, EXIT_OK, error)
        reference = json.loads(output)["reference"]
        self.assertEqual(reference["mode"], "static_point")
        self.assertEqual(reference["static_lla"], [-31.2, 121.5, 36.7])

    def test_accuracy_rejects_invalid_static_lla(self) -> None:
        for value, expected_error in (
            ("31.2,121.5", "three comma-separated"),
            ("north,121.5,36.7", "three comma-separated"),
            ("91,121.5,36.7", "valid latitude"),
        ):
            with self.subTest(value=value):
                code, output, error = run([
                    "accuracy", "--nmea", str(FIXTURES / "gga_basic.nmea"), "--static-lla", value,
                ])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(expected_error, error)

    def test_accuracy_returns_two_when_truth_epochs_do_not_match(self) -> None:
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            truth = Path(directory) / "truth.nmea"
            truth.write_text("", encoding="ascii")
            code, output, error = run([
                "accuracy", "--nmea", str(FIXTURES / "gga_basic.nmea"),
                "--truth", str(truth), "--truth-format", "nmea",
            ])
        self.assertEqual(code, EXIT_NO_USABLE_DATA, error)
        self.assertEqual(json.loads(output)["status"], "no_matched_epochs")


class FieldReportCommandTest(unittest.TestCase):
    def test_eval_exports_single_and_multiple_devices_with_scene_rows(self) -> None:
        field = str(FIXTURES / "gga_basic.nmea")
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            scenes = Path(directory) / "scenes.csv"
            scenes.write_text("utc,105622,105623,开阔\n", encoding="utf-8")
            for inputs, names in (
                ([field], ["gga_basic"]),
                (["--device", f"甲={field}", "--device", f"乙={field}"], ["甲", "乙"]),
            ):
                with self.subTest(inputs=inputs):
                    csv_path = Path(directory) / "eval.csv"
                    markdown_path = Path(directory) / "eval.md"
                    code, output, error = run([
                        "eval", *inputs, "--static-lla", "31.2,121.5,36.7", "--scenes", str(scenes),
                        "--csv", str(csv_path), "--markdown", str(markdown_path),
                    ])
                    self.assertEqual(code, EXIT_OK, error)
                    report = json.loads(output)
                    devices = report.get("devices", [report])
                    self.assertEqual([device["device_name"] for device in devices], names)
                    self.assertEqual([device["accuracy"]["scenes"][0]["matched_epochs"] for device in devices],
                                     [2] * len(names))
                    self.assertTrue(csv_path.read_bytes().startswith(b"\xef\xbb\xbf"))
                    with csv_path.open(encoding="utf-8-sig", newline="") as stream:
                        rows = list(csv.reader(stream))
                    expected_rows = [[scene, name] for scene in ("全程", "开阔") for name in names]
                    self.assertEqual([row[:2] for row in rows if row and row[0] in ("全程", "开阔")], expected_rows * 2)
                    self.assertIn("| 场景 | 被测设备 | 固定率(%) | 水平RMS(m) |", markdown_path.read_text(encoding="utf-8"))

    def test_eval_rejects_invalid_device_arguments(self) -> None:
        field = str(FIXTURES / "gga_basic.nmea")
        for inputs, message in (
            ([], "required"),
            (["--device", field], "NAME=PATH"),
            (["--device", "=field.nmea"], "NAME=PATH"),
            (["--device", "A= "], "NAME=PATH"),
            ([field, "--device", f"A={field}"], "not allowed"),
            (["--device", f"A={field}", "--heading-input", field], "requires a positional input"),
        ):
            with self.subTest(inputs=inputs):
                code, output, error = run(["eval", *inputs, "--static-lla", "31.2,121.5,36.7"])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(message, error)

    def test_eval_device_exit_code_checks_for_any_usable_primary_result(self) -> None:
        field = str(FIXTURES / "gga_basic.nmea")
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            empty = Path(directory) / "empty.nmea"
            empty.write_text("", encoding="ascii")
            for second, expected in ((empty, EXIT_NO_USABLE_DATA), (field, EXIT_OK)):
                with self.subTest(second=second):
                    code, output, error = run([
                        "eval", "--device", f"A={empty}", "--device", f"B={second}",
                        "--static-lla", "31.2,121.5,36.7",
                    ])
                    self.assertEqual(code, expected, error)
                    self.assertEqual(json.loads(output)["devices"][0]["status"], "no_matched_epochs")

    def test_eval_and_compare_write_json_and_markdown(self) -> None:
        field = str(FIXTURES / "gga_basic.nmea")
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            for command, args, heading in (
                ("eval", [field], "现场测试报告"),
                ("compare", [
                    "--primary", field, "--secondary", field,
                    "--primary-label", "甲", "--secondary-label", "乙",
                ], "轨迹对比"),
            ):
                with self.subTest(command=command):
                    json_path = Path(directory) / f"{command}.json"
                    markdown_path = Path(directory) / f"{command}.md"
                    code, output, error = run([
                        command, *args, "--static-lla", "-31.2,121.5,36.7", "--mode", "rtk",
                        "--output", str(json_path), "--markdown", str(markdown_path),
                    ])
                    self.assertEqual(code, EXIT_OK, error)
                    report = json.loads(output)
                    self.assertEqual(report, json.loads(json_path.read_text(encoding="utf-8")))
                    self.assertIn(heading, markdown_path.read_text(encoding="utf-8"))
                    if command == "compare":
                        self.assertEqual(report["status"], "ok")
                        self.assertIn("乙", markdown_path.read_text(encoding="utf-8"))

    def test_eval_and_compare_report_input_errors_and_unmatched_epochs(self) -> None:
        field = str(FIXTURES / "gga_basic.nmea")
        for argv in (["eval", field],):
            with self.subTest(argv=argv):
                code, output, error = run(argv)
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn("required", error)
        with tempfile.TemporaryDirectory(dir=FIXTURES.parent) as directory:
            empty = Path(directory) / "empty.nmea"
            empty.write_text("", encoding="ascii")
            for argv in (
                ["eval", field, "--truth", str(empty), "--truth-format", "nmea"],
                ["compare", "--primary", field, "--secondary", str(empty), "--static-lla", "31.2,121.5,36.7"],
            ):
                with self.subTest(argv=argv):
                    code, output, error = run(argv)
                    self.assertEqual(code, EXIT_NO_USABLE_DATA, error)
                    self.assertEqual(json.loads(output)["status"], "no_matched_epochs")


class ReportCommandTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(dir=FIXTURES.parent)
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)

    def write_report(self, name: str, report: dict) -> str:
        path = self.directory / name
        path.write_text(json.dumps(report), encoding="utf-8-sig")
        return str(path)

    def test_rtcm_valid_empty_and_crc_only_streams(self) -> None:
        path = self.directory / "fixture.rtcm"
        valid = frame(message(1005))
        for data, expected, status in (
            (valid, EXIT_OK, "ok"),
            (b"", EXIT_NO_USABLE_DATA, "no_rtcm_found"),
            (corrupt_crc(valid), EXIT_NO_USABLE_DATA, "crc_only_failures"),
        ):
            with self.subTest(status=status):
                path.write_bytes(data)
                code, output, _ = run([
                    "rtcm", "--rtcm", str(path), "--expected-interval", "1", "--gap-factor", "2",
                ])
                self.assertEqual(code, expected)
                report = json.loads(output)
                self.assertEqual(report["status"], status)
                self.assertEqual(report["timing"]["interval_s"], 1.0)
                self.assertEqual(report["timing"]["gap_threshold_factor"], 2.0)

    def test_rtcm_missing_file_and_invalid_args_return_one(self) -> None:
        path = str(self.directory / "absent.rtcm")
        for arguments, expected_error in (
            ([], "--rtcm"),
            (["--rtcm", path], "absent.rtcm"),
            (["--rtcm", path, "--gap-factor", "NaN"], "gap_factor"),
            (["--rtcm", path, "--expected-interval", "text"], "--expected-interval"),
        ):
            with self.subTest(arguments=arguments):
                code, output, error = run(["rtcm", *arguments])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(expected_error, error)

    def test_diagnose_completed_and_needs_human_return_zero(self) -> None:
        _, output, _ = run(["analyze", "--gga", str(FIXTURES / "gga_basic.nmea")])
        path = self.write_report("gga.json", json.loads(output))
        code, output, _ = run(["diagnose", "--gga-report", path])
        self.assertEqual(code, EXIT_OK)
        self.assertEqual(json.loads(output)["status"], "completed")

        code, output, _ = run([
            "diagnose", "--gga-report", path,
            "--max-diff-age", "10", "--min-satellites", "99", "--max-hdop", "4",
        ])
        self.assertEqual(code, EXIT_OK)
        report = json.loads(output)
        self.assertEqual(report["status"], "needs_human")
        self.assertEqual(report["schema_version"], "1.1")
        self.assertEqual(report["rule_summary"]["S01"], "triggered")

    def test_diagnose_compare_report_not_ok_triggers_q01(self) -> None:
        path = self.write_report("compare.json", {"status": "no_matched_epochs"})
        code, output, error = run(["diagnose", "--compare-report", path, "--max-single-vertical-median", "1.5"])
        self.assertEqual(code, EXIT_NO_USABLE_DATA, error)
        report = json.loads(output)
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(report["rule_summary"]["Q01"], "triggered")
        self.assertEqual(set(report["rule_summary"]), {"D01", "D02", "S01", "E01", "Q01"})

    def test_probe_reports_format_and_returns_two_for_unknown_format(self) -> None:
        code, output, error = run(["probe", "--input", str(FIXTURES / "gga_basic.nmea"), "--max-scan-mb", "1"])
        self.assertEqual(code, EXIT_OK, error)
        self.assertNotEqual(json.loads(output)["status"], "unknown_format")
        unknown = self.directory / "unknown.bin"
        unknown.write_bytes(b"\x00\x01\x02\x03" * 16)
        code, output, error = run(["probe", "--input", str(unknown)])
        self.assertEqual(code, EXIT_NO_USABLE_DATA, error)
        self.assertEqual(json.loads(output)["status"], "unknown_format")
        code, output, error = run(["probe", "--input", str(self.directory / "absent.bin")])
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertEqual(output, "")

    def test_split_rtcm_writes_streams_and_rejects_missing_input(self) -> None:
        source = self.directory / "mixed.bin"
        source.write_bytes(frame(message(1005)))
        output_dir = self.directory / "split"
        code, output, error = run(["split-rtcm", "--input", str(source), "--output-dir", str(output_dir)])
        self.assertEqual(code, EXIT_OK, error)
        self.assertEqual(json.loads(output)["status"], "ok")
        self.assertTrue(any(output_dir.iterdir()))
        code, output, error = run([
            "split-rtcm", "--input", str(self.directory / "absent.bin"), "--output-dir", str(output_dir),
        ])
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertEqual(output, "")

    def test_diagnose_uses_rtcm_output_and_returns_two_for_no_data(self) -> None:
        capture = self.directory / "empty.rtcm"
        capture.write_bytes(b"")
        _, output, _ = run(["rtcm", "--rtcm", str(capture)])
        path = self.write_report("rtcm.json", json.loads(output))
        code, output, _ = run(["diagnose", "--rtcm-report", path])
        self.assertEqual(code, EXIT_NO_USABLE_DATA)
        self.assertEqual(json.loads(output)["status"], "insufficient_data")

    def test_eval_charts_dir_generates_pngs_and_embeds_links_in_markdown(self) -> None:
        import importlib.util
        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib not installed")
        field = str(FIXTURES / "gga_basic.nmea")
        charts_dir = self.directory / "charts"
        markdown_path = self.directory / "eval.md"
        code, output, error = run([
            "eval", field, "--static-lla", "31.2,121.5,36.7",
            "--charts-dir", str(charts_dir), "--markdown", str(markdown_path),
        ])
        self.assertEqual(code, EXIT_OK, error)
        self.assertEqual(json.loads(output)["status"], "ok")
        self.assertTrue((charts_dir / "track.png").is_file())
        self.assertTrue((charts_dir / "error_cdf_horizontal.png").is_file())
        self.assertTrue((charts_dir / "error_cdf_vertical.png").is_file())
        markdown = markdown_path.read_text(encoding="utf-8")
        self.assertIn("](charts/track.png)", markdown)
        self.assertIn("](charts/error_cdf_horizontal.png)", markdown)
        self.assertIn("](charts/error_cdf_vertical.png)", markdown)

    def test_export_track_defaults_and_invalid_kml_mode(self) -> None:
        for format_name, mode in (("geojson", "relative"), ("kml", "raw")):
            with self.subTest(format_name=format_name):
                destination = self.directory / f"track.{format_name}"
                arguments = [
                    "export", "--nmea", str(FIXTURES / "gga_basic.nmea"),
                    "--format", format_name, "--output", str(destination),
                ]
                code, output, error = run(arguments)
                self.assertEqual(code, EXIT_OK, error)
                self.assertEqual(json.loads(output)["coordinate_mode"], mode)
                content = destination.read_text(encoding="utf-8")
                if format_name == "geojson":
                    point = json.loads(content)["features"][0]
                    self.assertEqual(point["geometry"]["coordinates"], [0.0, 0.0])
                else:
                    self.assertIn("<coordinates>121.47613,31.20576</coordinates>", content)
                    code, output, error = run([*arguments, "--coordinate-mode", "relative"])
                    self.assertEqual(code, EXIT_INPUT_ERROR)
                    self.assertEqual(output, "")
                    self.assertIn("KML requires WGS84", error)

    def test_export_nmea_filters_rmc_and_decimates_gga(self) -> None:
        source = self.directory / "with-rmc.nmea"
        rmc = "GPRMC,105622.000,A,3112.3456,N,12128.5678,E,0.0,0.0,010126,,,A"
        gga = (FIXTURES / "gga_basic.nmea").read_text(encoding="ascii")
        source.write_text(f"${rmc}*{checksum(rmc)}\n{gga}", encoding="ascii")
        destination = self.directory / "filtered.nmea"
        code, output, error = run([
            "export", "--nmea", str(source), "--format", "nmea", "--output", str(destination),
            "--no-rmc", "--min-interval", "3", "--coordinate-mode", "coarse",
        ])
        self.assertEqual(code, EXIT_OK, error)
        report = json.loads(output)
        self.assertEqual(report["coordinate_mode"], "raw")
        self.assertEqual(report["counts"]["kept_points"], 4)
        self.assertEqual(destination.read_text(encoding="ascii").splitlines(), gga.splitlines()[::3])

    def test_export_returns_two_for_no_usable_points_and_one_for_missing_input(self) -> None:
        source = self.directory / "empty.nmea"
        arguments = [
            "export", "--nmea", str(source), "--format", "geojson",
            "--output", str(self.directory / "track.geojson"),
        ]
        code, output, error = run(arguments)
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertEqual(output, "")
        self.assertIn("empty.nmea", error)
        source.write_text("", encoding="ascii")
        code, output, error = run(arguments)
        self.assertEqual(code, EXIT_NO_USABLE_DATA, error)
        self.assertEqual(json.loads(output)["status"], "no_usable_points")

    def test_report_stdout_formats_and_markdown_file(self) -> None:
        path = self.write_report("diagnosis.json", {"status": "completed", "origin": "field_log"})
        destination = self.directory / "support.md"
        arguments = [
            "report", "--diagnose-report", path, "--case-id", "CASE-1",
            "--problem-summary", "Loss of fix",
        ]
        code, markdown, error = run([*arguments, "--output", str(destination)])
        self.assertEqual(code, EXIT_OK, error)
        self.assertEqual(destination.read_text(encoding="utf-8"), markdown)
        self.assertIn("Loss of fix", markdown)
        code, output, error = run([*arguments, "--format", "json"])
        self.assertEqual(code, EXIT_OK, error)
        bundle = json.loads(output)
        self.assertEqual(bundle["case_id"], "CASE-1")
        self.assertEqual(bundle["markdown"], markdown)

    def test_report_charts_render_pngs_and_link_relative_to_saved_markdown(self) -> None:
        import importlib.util

        if importlib.util.find_spec("matplotlib") is None:
            self.skipTest("matplotlib not installed")
        nmea = self.directory / "synthetic.nmea"
        gga = (FIXTURES / "gga_basic.nmea").read_text(encoding="ascii")
        gsv = "GPGSV,1,1,01,05,45,120,42,1"
        nmea.write_text(f"{gga.rstrip()}\n${gsv}*{checksum(gsv)}\n", encoding="ascii")
        code, output, error = run(["signal", "--input", str(nmea)])
        self.assertEqual(code, EXIT_OK, error)
        signal = self.write_report("signal.json", json.loads(output))
        charts_dir = self.directory / "case charts"
        output_dir = self.directory / "report"
        output_dir.mkdir()
        destination = output_dir / "support.md"
        code, output, error = run([
            "report", "--signal-report", signal, "--charts-dir", str(charts_dir),
            "--output", str(destination), "--format", "json",
        ])
        self.assertEqual(code, EXIT_OK, error)
        markdown = json.loads(output)["markdown"]
        self.assertEqual(markdown, destination.read_text(encoding="utf-8"))
        for name in ("track", "quality_overview", "signal_cn0_bands", "signal_tracked_sats"):
            with self.subTest(name=name):
                with (charts_dir / f"{name}.png").open("rb") as png:
                    self.assertEqual(png.read(8), b"\x89PNG\r\n\x1a\n")
                self.assertIn(f"](../case%20charts/{name}.png)", markdown)
        self.assertNotIn(str(self.directory), markdown)

    def test_report_checklist_and_chart_inputs(self) -> None:
        _, output, _ = run(["signal", "--input", str(FIXTURES / "gga_basic.nmea")])
        signal = self.write_report("signal.json", json.loads(output))
        code, markdown, error = run(["report", "--signal-report", signal])
        self.assertEqual(code, EXIT_OK, error)
        for item in ("问题描述", "原始数据", "证据", "对照实验", "未决项"):
            self.assertIn(item, markdown)

        compare = self.write_report("compare.json", {
            "status": "ok", "primary_path": str(FIXTURES / "gga_basic.nmea"),
        })
        secondary = FIXTURES / "gga_gap.nmea"
        charts_dir = self.directory / "charts"
        with patch("fae_plot.charts.generate_case_charts", return_value={"track": "track.png"}) as generate:
            code, markdown, error = run([
                "report", "--compare-report", compare, "--secondary-input", str(secondary),
                "--charts-dir", str(charts_dir),
            ])
        self.assertEqual(code, EXIT_OK, error)
        self.assertIn("track.png", markdown)
        kwargs = generate.call_args.kwargs
        self.assertIsNotNone(kwargs["track_dataset"])
        self.assertIsNotNone(kwargs["secondary_dataset"])
        self.assertIsNone(kwargs["signal_dataset"])

    def test_report_without_available_chart_input_does_not_import_optional_package(self) -> None:
        report = self.write_report("gga.json", {"input": {"path": str(self.directory / "missing.nmea")}})
        arguments = ["report", "--gga-report", report]
        with patch.dict(sys.modules, {"fae_plot": None, "fae_plot.charts": None}):
            without_charts = run([*arguments, "--nmea-input", str(FIXTURES / "gga_basic.nmea")])
            unavailable_input = run([*arguments, "--charts-dir", str(self.directory / "charts")])
            self.assertEqual(without_charts, unavailable_input)
            self.assertEqual(without_charts[0], EXIT_OK, without_charts[2])
            code, markdown, error = run([
                *arguments, "--charts-dir", str(self.directory / "charts"), "--nmea-input",
                str(FIXTURES / "gga_basic.nmea"),
            ])
            self.assertEqual(code, EXIT_INPUT_ERROR)
            self.assertEqual(markdown, "")
            self.assertIn("requires fae_plot and matplotlib", error)

    def test_report_rejects_missing_or_invalid_reports(self) -> None:
        invalid = self.directory / "invalid.json"
        invalid.write_text("[]", encoding="ascii")
        for arguments, expected_error in (
            ([], "at least one"),
            (["--rtcm-report", str(invalid)], "JSON object"),
            (["--gga-report", str(self.directory / "absent.json")], "cannot read report"),
        ):
            with self.subTest(arguments=arguments):
                code, output, error = run(["report", *arguments])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(expected_error, error)

    def test_diagnose_rejects_missing_or_invalid_reports(self) -> None:
        invalid = self.directory / "invalid.json"
        for payload, expected_error in (
            (b"{", "invalid JSON"),
            (b"\xff", "invalid JSON"),
            (b"[]", "JSON object"),
        ):
            with self.subTest(payload=payload):
                invalid.write_bytes(payload)
                code, output, error = run(["diagnose", "--gga-report", str(invalid)])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(expected_error, error)
        for arguments, expected_error in (
            ([], "at least one"),
            (["--gga-report", str(self.directory / "absent.json")], "cannot read report"),
            (["--origin", "other"], "unrecognized arguments"),
        ):
            with self.subTest(arguments=arguments):
                code, output, error = run(["diagnose", *arguments])
                self.assertEqual(code, EXIT_INPUT_ERROR)
                self.assertEqual(output, "")
                self.assertIn(expected_error, error)


if __name__ == "__main__":
    unittest.main()
