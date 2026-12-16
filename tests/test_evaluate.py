"""Tests for field evidence reports and primary-to-secondary track comparisons."""

from __future__ import annotations

import csv
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fae import evaluate
from fae.accuracy import evaluate_accuracy
from fae.evaluate import (
    EvaluateInputError,
    compare_tracks,
    evaluate_field_test,
    render_compare_markdown,
    render_eval_markdown,
)
from fae.nmea import checksum
from tests.schema_contract import assert_matches_schema

TESTS = Path(__file__).resolve().parent
SCHEMAS = TESTS.parent / "docs" / "schemas"
STATIC_LLA = (1.0, -2.0, 1.25)


def sentence(payload: str) -> str:
    return f"${payload}*{checksum(payload)}\n"


def gga(utc: str, *, latitude: str = "0100.000000", height: float = 1.25, quality: int = 4) -> str:
    return sentence(f"GPGGA,{utc},{latitude},N,00200.000000,W,{quality},12,0.8,{height},M,0,M,,")


def local_contract(schema: object) -> object:
    if isinstance(schema, dict):
        return {
            key: local_contract(value) for key, value in schema.items()
            if key != "$ref" or value.startswith("#")
        }
    if isinstance(schema, list):
        return [local_contract(item) for item in schema]
    return schema


class ReportTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(dir=TESTS)
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.field = self.directory / "field.nmea"
        self.other = self.directory / "other.nmea"

    def assert_report_schema(self, report: dict, name: str) -> None:
        schema = json.loads((SCHEMAS / f"{name}-output.schema.json").read_text(encoding="utf-8"))
        assert_matches_schema(self, report, local_contract(schema))

    def write_truth_and_scenes(self) -> tuple[Path, Path]:
        truth = self.directory / "truth.nmea"
        truth.write_text(gga("000001") + gga("000002"), encoding="ascii")
        scenes = self.directory / "scenes.log"
        scenes.write_text("1,utc,000001,000002,open\n", encoding="utf-8")
        return truth, scenes

    def test_eval_reports_accuracy_scenes_and_schema(self) -> None:
        self.field.write_text(
            gga("000001") + gga("000002", latitude="0100.001000", quality=5), encoding="ascii",
        )
        scenes = self.directory / "scenes.csv"
        scenes.write_text("utc,000001,000001,起步\n", encoding="utf-8")
        report = evaluate_field_test(self.field, static_lla=STATIC_LLA, scenes_path=scenes)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["device_name"], self.field.stem)
        self.assertEqual(report["accuracy"]["input"]["matched_epochs"], 2)
        self.assertEqual(report["accuracy"]["scenes"][0]["matched_epochs"], 1)
        markdown = render_eval_markdown(report)
        self.assertIn("| 速度RMS(m/s) | 速度1σ(m/s) | 速度2σ(m/s) | 速度3σ(m/s) | 速度Max(m/s) |", markdown)
        self.assertIn("| 起步 | field |", markdown)
        for stale in ("INS", "回放", "PB"):
            self.assertNotIn(stale, markdown)
        self.assert_report_schema(report, "eval")
        self.assert_report_schema(report["accuracy"], "accuracy")

    def test_report_places_relative_chart_links_in_team_order_without_changing_json(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        report = evaluate_field_test(self.field, static_lla=STATIC_LLA)
        original = json.dumps(report)
        chart_links = {key: f"plots/{key}.png" for key in ("track", "gnss_error", "error_cdf", "quality_overview")}
        markdown = render_eval_markdown(report, chart_links=chart_links)
        self.assertEqual(markdown.count("!["), len(chart_links))
        markers = (
            "(plots/track.png)", "(plots/gnss_error.png)", "| 场景",
            "(plots/error_cdf.png)", "(plots/quality_overview.png)",
        )
        positions = [markdown.index(marker) for marker in markers]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(json.dumps(report), original)
        self.assertEqual(render_eval_markdown(report, chart_links={}), render_eval_markdown(report))
        self.assertNotIn("![", render_eval_markdown(report))

    def test_report_accepts_a_partial_chart_set(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        report = evaluate_field_test(self.field, mode="ppp", static_lla=STATIC_LLA)
        markdown = render_eval_markdown(report, chart_links={"gnss_error": "charts/GNSS (PPP).png"})
        self.assertIn("(charts/GNSS%20%28PPP%29.png)", markdown)
        self.assertEqual(markdown.count("!["), 1)
        self.assertLess(markdown.index("!["), markdown.index("| 场景"))

    def test_comparison_groups_all_and_fixed_rows_by_scene_and_device(self) -> None:
        self.field.write_text(
            gga("000001", height=2.25) + sentence("GPRMC,000001,A,0100,N,00200,W,10,0")
            + gga("000002", height=5.25, quality=5),
            encoding="ascii",
        )
        self.other.write_text(gga("000001", height=3.25, quality=5), encoding="ascii")
        truth = self.directory / "truth.nmea"
        truth.write_text(
            gga("000001") + sentence("GPRMC,000001,A,0100,N,00200,W,0,0") + gga("000002"),
            encoding="ascii",
        )
        scenes = self.directory / "scenes.csv"
        scenes.write_text(
            "utc,000002,000002,后段\nutc,000001,000001,重复场景\nutc,000003,000003,重复场景\n",
            encoding="utf-8",
        )
        report = evaluate.evaluate_comparison(
            [("甲", self.field), ("乙", self.other)], truth_path=truth, scenes_path=scenes, min_fixed_rate_pct=50,
        )
        self.assertEqual(report["scenes_path"], str(scenes))
        self.assertEqual([device["device_name"] for device in report["devices"]], ["甲", "乙"])
        review = report["review"]
        self.assertTrue(review["needs_review"])
        self.assertEqual(len(review["reasons"]), 1)
        self.assertIn("乙", review["reasons"][0])
        self.assert_report_schema(report, "eval")

        csv_rows = list(csv.reader(io.StringIO(evaluate.render_eval_csv(report))))
        expected_order = [
            (scene, device) for scene in ("全程", "后段", "重复场景", "重复场景") for device in ("甲", "乙")
        ]
        for title in ("所有解", "固定解"):
            start = csv_rows.index([title]) + 1
            headers = csv_rows[start]
            body = csv_rows[start + 1:start + 1 + len(expected_order)]
            self.assertEqual([tuple(row[:2]) for row in body], expected_order)
            fixed_rate = headers.index("固定率(%)")
            self.assertEqual([row[fixed_rate] for row in body], ["50.0", "0.0", "0.0", "", "100.0", "0.0", "", ""])
            height_rms = headers.index("高程RMS(m)")
            self.assertEqual(body[0][height_rms], "1.0" if title == "固定解" else "2.915")
            self.assertEqual(body[1][height_rms], "" if title == "固定解" else "2.0")
            self.assertEqual(body[0][headers.index("速度3σ(m/s)")], "5.144")
        markdown = render_eval_markdown(report)
        self.assertLess(markdown.index("| 全程 | 乙 |"), markdown.index("| 后段 | 甲 |"))
        self.assertIn("## 固定解", markdown)

    def test_gnss_tables_omit_along_and_cross_track_columns(self) -> None:
        self.field.write_text(gga("000001", latitude="0100.001000"), encoding="ascii")
        self.other.write_text(gga("000001") + sentence("PASHR,000001,30,T"), encoding="ascii")
        report = evaluate_field_test(self.field, truth_path=self.other)
        markdown = render_eval_markdown(report)
        benchmark = render_eval_markdown(report, style="benchmark")
        csv_rows = list(csv.reader(io.StringIO(evaluate.render_eval_csv(report))))
        for title in ("所有解", "固定解"):
            with self.subTest(table=title):
                start = csv_rows.index([title]) + 1
                csv_headers = csv_rows[start]
                md_section = markdown.split(f"## {title}\n\n", 1)[1]
                md_headers = [cell.strip() for cell in md_section.splitlines()[0].strip("|").split("|")]
                for label in ("纵向", "横向"):
                    self.assertFalse(any(label in col for col in csv_headers))
                    self.assertFalse(any(label in col for col in md_headers))
                self.assertIn("水平RMS(m)", csv_headers)
                self.assertIn("高程RMS(m)", csv_headers)
                self.assertIn("速度RMS(m/s)", csv_headers)
        self.assertNotIn("纵向 (m)", benchmark)
        self.assertNotIn("横向 (m)", benchmark)

    def test_comparison_requires_at_least_one_device(self) -> None:
        with self.assertRaisesRegex(EvaluateInputError, "at least one device"):
            evaluate.evaluate_comparison([], static_lla=STATIC_LLA)

    def test_rtk_collects_signal_and_uses_strict_thresholds(self) -> None:
        self.field.write_text(
            gga("000001", latitude="0100.001000")
            + sentence("GPGSV,1,1,01,03,35,100,38")
            + gga("000002", latitude="0100.001000", quality=5),
            encoding="ascii",
        )
        baseline = evaluate_field_test(self.field, static_lla=STATIC_LLA, min_fixed_rate_pct=50)
        rms = baseline["accuracy"]["overall"]["horizontal_m"]["rms"]
        self.assertEqual(baseline["signal"]["counts"]["valid_epochs"], 1)
        self.assert_report_schema(baseline["signal"], "signal")
        for max_rms, min_fixed, reasons in ((rms, 50, 0), (rms - 0.001, 50, 1), (rms, 50.001, 1)):
            with self.subTest(max_rms=max_rms, min_fixed=min_fixed):
                report = evaluate_field_test(
                    self.field, static_lla=STATIC_LLA, max_horizontal_rms_m=max_rms, min_fixed_rate_pct=min_fixed,
                )
                review = report["review"]
                self.assertEqual(review["needs_review"], bool(reasons))
                self.assertEqual(len(review["reasons"]), reasons)

    def test_unmatched_primary_preserves_report_and_requests_review(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        self.other.write_text(gga("000002"), encoding="ascii")
        report = evaluate_field_test(self.field, truth_path=self.other, mode="ppp")
        self.assertEqual(report["status"], "no_matched_epochs")
        self.assertTrue(report["review"]["needs_review"])
        self.assertIn(str(self.other), render_eval_markdown(report))
        self.assert_report_schema(report, "eval")

    def test_ort_uses_separate_heading_input(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        self.other.write_text(gga("000001") + sentence("PASHR,000001,359,T"), encoding="ascii")
        headings = self.directory / "heading.nmea"
        headings.write_text(sentence("PASHR,000001,1,T"), encoding="ascii")
        report = evaluate_field_test(self.field, mode="ort", truth_path=self.other, heading_path=headings)
        self.assertEqual(report["accuracy"]["mode_metrics"]["heading_rms_deg"], 2.0)
        markdown = render_eval_markdown(report)
        self.assertIn("航向 RMS (°)：2.0", markdown)
        self.assertIn("## 所有解", markdown)

    def test_compare_matches_nearest_and_reports_truth_deltas(self) -> None:
        self.field.write_text(gga("000001") + gga("000002") + gga("000003"), encoding="ascii")
        self.other.write_text(
            gga("000000.960", latitude="0100.010000")
            + gga("000001.020", latitude="0100.001000", height=2.25)
            + gga("000002.050", latitude="0100.002000", height=-0.75, quality=5),
            encoding="ascii",
        )
        report = compare_tracks(self.field, self.other, static_lla=STATIC_LLA, mode="rtk")
        self.assertEqual(
            [report[key] for key in (
                "matched_epochs", "primary_epochs", "secondary_epochs",
                "unmatched_primary_epochs", "unmatched_secondary_epochs", "quality_match_rate_pct",
            )],
            [2, 3, 3, 1, 1, 50.0],
        )
        self.assertEqual((report["primary_label"], report["secondary_label"]), ("primary", "secondary"))
        matches = self.directory / "matched-secondary.nmea"
        matches.write_text(
            gga("000001.020", latitude="0100.001000", height=2.25)
            + gga("000002.050", latitude="0100.002000", height=-0.75, quality=5),
            encoding="ascii",
        )
        accuracy = evaluate_accuracy(matches, truth_path=self.field)
        self.assertEqual(accuracy["input"]["matched_epochs"], 2)
        self.assertEqual(
            report["horizontal_m"],
            {key: accuracy["overall"]["horizontal_m"][key] for key in ("rms", "p50", "p68", "p95", "p99", "max")},
        )
        vertical = accuracy["overall"]["vertical_abs_m"]
        self.assertEqual(report["vertical_m"], {"abs_rms": vertical["rms"], "p95": vertical["p95"], "max": vertical["max"]})
        truth = report["truth_comparison"]
        self.assertEqual(truth["deltas"], {
            "horizontal_rms_m": truth["secondary"]["overall"]["horizontal_m"]["rms"],
            "horizontal_p95_m": truth["secondary"]["overall"]["horizontal_m"]["p95"],
            "horizontal_max_m": truth["secondary"]["overall"]["horizontal_m"]["max"],
            "vertical_rms_m": truth["secondary"]["overall"]["vertical_abs_m"]["rms"],
            "fixed_rate_valid_pct": -33.333,
        })
        markdown = render_compare_markdown(report)
        self.assertIn("轨迹差异", markdown)
        self.assert_report_schema(report, "compare")
        for side in ("primary", "secondary"):
            self.assert_report_schema(truth[side], "accuracy")

    def test_compare_with_truth_preserves_each_tracks_matching_status(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        self.other.write_text(gga("000002"), encoding="ascii")
        truth = self.directory / "truth.nmea"
        truth.write_text(gga("000002"), encoding="ascii")

        report = compare_tracks(self.field, self.other, truth_path=truth, truth_format="nmea")
        self.assertEqual(report["status"], "no_matched_epochs")
        self.assertIn(str(truth), render_compare_markdown(report))
        comparison = report["truth_comparison"]
        self.assertEqual(comparison["primary"]["status"], "no_matched_epochs")
        self.assertEqual(comparison["secondary"]["status"], "ok")
        self.assertEqual(comparison["deltas"], {
            "horizontal_rms_m": None, "horizontal_p95_m": None,
            "horizontal_max_m": None, "vertical_rms_m": None,
        })
        self.assert_report_schema(report, "compare")

    def test_compare_matches_across_midnight_and_counts_distinct_secondary_matches(self) -> None:
        self.field.write_text(gga("235959.980") + gga("000000.000"), encoding="ascii")
        self.other.write_text(gga("000000.000") + gga("000003.000"), encoding="ascii")
        report = compare_tracks(self.field, self.other)
        self.assertEqual(report["matched_epochs"], 2)
        self.assertEqual(report["unmatched_secondary_epochs"], 1)
        self.assertEqual(report["horizontal_m"], dict.fromkeys(("rms", "p50", "p68", "p95", "p99", "max"), 0.0))
        self.assertIsNone(report["truth_comparison"])

    def test_compare_without_matches_has_empty_statistics(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        self.other.write_text(gga("000009"), encoding="ascii")
        report = compare_tracks(self.field, self.other, time_tolerance_s=0.0)
        self.assertEqual(report["status"], "no_matched_epochs")
        self.assertEqual(report["vertical_m"], {"abs_rms": None, "p95": None, "max": None})
        self.assertIsNone(report["quality_match_rate_pct"])
        self.assert_report_schema(report, "compare")

    def test_rejects_invalid_options_and_unreadable_inputs(self) -> None:
        self.field.write_text(gga("000001"), encoding="ascii")
        for options in (
            {}, {"mode": "unsupported", "static_lla": STATIC_LLA},
            {"static_lla": STATIC_LLA, "min_fixed_rate_pct": 101},
            {"static_lla": STATIC_LLA, "max_horizontal_rms_m": float("nan")},
        ):
            with self.subTest(options=options), self.assertRaises(EvaluateInputError):
                evaluate_field_test(self.field, **options)
        with self.assertRaises(EvaluateInputError):
            compare_tracks(self.field, self.other)
        for options in (
            {"mode": "unsupported"}, {"time_tolerance_s": -1},
            {"truth_path": self.field, "static_lla": STATIC_LLA},
        ):
            with self.subTest(options=options), self.assertRaises(EvaluateInputError):
                compare_tracks(self.field, self.field, **options)

    def test_comparison_eval_and_compare_preload_truth_and_scenes_once(self) -> None:
        from fae import accuracy as accuracy_module

        truth, scenes = self.write_truth_and_scenes()
        devices = [self.directory / f"dev-{name}.nmea" for name in "abc"]
        for idx, path in enumerate(devices, 1):
            path.write_text(gga("000001", height=float(idx)) + gga("000002", height=float(idx)), encoding="ascii")
        dev_a, dev_b, dev_c = devices

        with (
            patch("fae.evaluate.load_truth", wraps=evaluate.load_truth) as truth_loader,
            patch("fae.accuracy.load_truth", wraps=accuracy_module.load_truth) as accuracy_truth_loader,
            patch("fae.evaluate.load_scenes", wraps=accuracy_module.load_scenes) as scenes_loader,
        ):
            comparison = evaluate.evaluate_comparison(
                [("A", dev_a), ("B", dev_b), ("C", dev_c)], truth_path=truth, scenes_path=scenes,
            )
            self.assertEqual(len(comparison["devices"]), 3)
            self.assertEqual(truth_loader.call_count, 1)
            self.assertEqual(accuracy_truth_loader.call_count, 0)
            self.assertEqual(scenes_loader.call_count, 1)

        with (
            patch("fae.evaluate.load_truth", wraps=evaluate.load_truth) as truth_loader,
            patch("fae.accuracy.load_truth", wraps=accuracy_module.load_truth) as accuracy_truth_loader,
        ):
            compare_tracks(dev_a, dev_b, truth_path=truth, mode="rtk")
            self.assertEqual(truth_loader.call_count, 1)
            self.assertEqual(accuracy_truth_loader.call_count, 0)

    def test_cli_eval_with_charts_preloads_truth_and_scenes_once(self) -> None:
        from fae import accuracy as accuracy_module, cli as cli_module, visualize as visualize_module

        truth, scenes = self.write_truth_and_scenes()
        dev_a = self.directory / "dev-a.nmea"
        dev_b = self.directory / "dev-b.nmea"
        dev_a.write_text(gga("000001", height=11.0) + gga("000002", height=11.0), encoding="ascii")
        dev_b.write_text(gga("000001", height=12.0) + gga("000002", height=12.0), encoding="ascii")
        charts_dir = self.directory / "charts"
        markdown_path = self.directory / "eval.md"

        with (
            patch("fae.evaluate.load_truth", wraps=evaluate.load_truth) as truth_loader,
            patch("fae.accuracy.load_truth", wraps=accuracy_module.load_truth) as accuracy_truth_loader,
            patch("fae.evaluate.load_scenes", wraps=accuracy_module.load_scenes) as scenes_loader,
            patch("fae.visualize.collect_track_series", wraps=visualize_module.collect_track_series) as route_reader,
            patch("fae_plot.charts.generate_eval_charts", return_value={"track": "track.png"}) as chart_gen,
            redirect_stdout(io.StringIO()),
        ):
            code = cli_module.main([
                "eval",
                "--mode", "rtk",
                "--truth", str(truth),
                "--scenes", str(scenes),
                "--device", f"A={dev_a}",
                "--device", f"B={dev_b}",
                "--charts-dir", str(charts_dir),
                "--markdown", str(markdown_path),
            ])
            self.assertEqual(code, 0)
            self.assertEqual(truth_loader.call_count, 1)
            self.assertEqual(accuracy_truth_loader.call_count, 0)
            self.assertEqual(scenes_loader.call_count, 1)
            self.assertEqual(route_reader.call_count, 0)
            chart_gen.assert_called_once()
            self.assertIn("charts/track.png", markdown_path.read_text(encoding="utf-8"))

    def test_benchmark_report_style_omits_review_conclusion(self) -> None:
        from fae import cli as cli_module

        truth, scenes = self.write_truth_and_scenes()
        dev_a = self.directory / "dev-a.nmea"
        dev_b = self.directory / "dev-b.nmea"
        dev_a.write_text(gga("000001", height=11.0) + gga("000002", height=11.0), encoding="ascii")
        dev_b.write_text(gga("000001", height=12.0) + gga("000002", height=12.0), encoding="ascii")
        markdown_path = self.directory / "bench.md"

        with redirect_stdout(io.StringIO()):
            code = cli_module.main([
                "eval",
                "--mode", "rtk",
                "--truth", str(truth),
                "--scenes", str(scenes),
                "--device", f"A={dev_a}",
                "--device", f"B={dev_b}",
                "--report-style", "benchmark",
                "--title", "20261120 RTK 性能对比",
                "--markdown", str(markdown_path),
            ])
        self.assertEqual(code, 0)
        text = markdown_path.read_text(encoding="utf-8")
        self.assertTrue(text.startswith("# 20261120 RTK 性能对比\n"))
        self.assertIn("## 测试设备", text)
        self.assertIn("## 所有解", text)
        self.assertIn("## 解状态占比", text)
        self.assertIn('<th colspan="5"', text)
        self.assertIn('<th rowspan="2"', text)
        self.assertIn('background:#e5e7eb;height:8px', text)
        self.assertNotIn("## 复核结论", text)
