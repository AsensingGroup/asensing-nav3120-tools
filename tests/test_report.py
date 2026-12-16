"""Verify the Markdown presentation and evidence readiness of support reports."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from unittest.mock import mock_open, patch

from fae import analyze, diagnose, limitations, rtcm
from fae.diagnose import diagnose_evidence
from fae.limitations import LIMITATION_ZH
from fae.report import ReportInputError, build_report_bundle, render_markdown_report
from tests.schema_contract import assert_matches_schema

SCHEMA_PATH = Path(__file__).resolve().parents[1] / "docs" / "schemas" / "report-output.schema.json"


def _gga(path: str) -> dict:
    return {
        "status": "ok",
        "input": {"path": path, "accepted_epochs": 10},
        "coverage": {"start_utc": "08:00:00.000", "end_utc": "08:00:25.000", "duration_s": 25},
        "quality": {
            "fixed_epochs": 6, "total_epochs": 10, "valid_epochs": 8,
            "fixed_rate_all_percent": 60.0, "fixed_rate_valid_percent": 75.0,
        },
        "sampling": {"interval_s": 1.0, "interval_source": "explicit"},
        "gaps": [{
            "start_utc": "08:00:05.000", "end_utc": "08:00:15.000", "duration_s": 10,
            "missing_epochs_estimate": 9,
        }],
        "metrics": {
            "satellites": {"min": 5, "median": 8, "max": 10, "count": 10, "missing": 0},
            "hdop": {"min": 0.6, "median": 1.0, "max": 1.5, "count": 10, "missing": 0},
            "diff_age_s": {
                "min": -1, "median": 3, "max": 62, "p95": 60.5,
                "count": 8, "missing": 2, "negative_count": 1,
            },
        },
        "limitations": ["未提供接收时间。", "GGA 日志由 /tmp/field-private/rover.nmea 提供。"],
    }


def _checklist(bundle: dict) -> dict:
    return {entry["item"]: entry["ready"] for entry in bundle["checklist"]}


class ReportTest(unittest.TestCase):
    def test_every_limitation_constant_has_a_chinese_translation(self) -> None:
        for module in (analyze, rtcm, diagnose, limitations):
            constants = {
                name: value for name, value in vars(module).items()
                if (
                    name == "LIMITATIONS" or name.endswith("_LIMITATIONS")
                    or (name.startswith("LIMITATION_") and name != "LIMITATION_ZH")
                )
            }
            self.assertTrue(constants, module.__name__)
            for name, value in constants.items():
                for text in (value,) if isinstance(value, str) else value:
                    with self.subTest(module=module.__name__, constant=name, text=text):
                        self.assertIn(text, LIMITATION_ZH)
                        self.assertRegex(LIMITATION_ZH[text], r"[\u4e00-\u9fff]")

    def test_report_bundle_matches_schema(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for status, case_id in (
            ("completed", "CASE-014"),
            ("needs_human", "CASE-014"),
            ("insufficient_data", None),
        ):
            with self.subTest(status=status, case_id=case_id):
                bundle = build_report_bundle(diagnose_report={"status": status}, case_id=case_id)
                self.assertEqual(bundle["status"], status)
                self.assertEqual(bundle["case_id"], case_id)
                assert_matches_schema(self, bundle, schema)

    def test_full_bundle_keeps_sources_separate_and_sanitizes_text(self) -> None:
        gga = _gga("/tmp/field-private/rover.nmea")
        rtcm = {
            "status": "ok",
            "input": {"path": "/tmp/link-private/base.rtcm", "valid_frames": 36,
                      "crc_failures": 2, "truncated_frames": 0, "station_ids": [1234]},
            "messages": {"has_observations": True, "has_ephemeris": False, "has_station_arp": True},
            "timing": {"time_scale": "gnss_tow_ms", "unique_epochs": 12, "interval_source": "inferred"},
            "gaps": [{"start_ms": 1000, "end_ms": 26000, "duration_s": 25,
                      "missing_epochs_estimate": 24}],
            "limitations": ["未提供接收时间。", "未验证链路状态。"],
        }
        diagnosis = diagnose_evidence(gga_report=gga, rtcm_report=rtcm, origin="field_log")
        inputs = {
            "diagnose_report": diagnosis, "gga_report": gga, "rtcm_report": rtcm,
            "case_id": "ticket-private/CASE-014",
            "problem_summary": (
                '固定率下降，详见 "/tmp/customer space/problem.log"。'
                "另见 /tmp/unquoted group/summary.log，附件位于 /tmp/archive-private。\n# 附注 <b>"
            ),
        }
        bundle = build_report_bundle(**inputs)
        markdown = bundle["markdown"]
        self.assertEqual(markdown, render_markdown_report(**inputs))
        self.assertEqual(bundle["case_id"], "CASE-014")
        self.assertEqual(bundle["status"], "needs_human")
        self.assertTrue(bundle["needs_human"])
        self.assertEqual(bundle["schema_version"], "1.0")
        for expected in (
            "## 1. 结论概览", "## 2. 已确认与疑似现象", "## 3. 量化证据摘要",
            "## 4. 局限性与缺失证据", "## 5. 转人工交接清单（对照指南 §10）",
            "Q01 未触发", "**D01**：差分龄期超过阈值（已确认", "（阈值 60）",
            "**S01**：卫星数偏低或几何分布不佳（疑似", "反证：GGA metrics.hdop.max：1.5",
            "### GGA", "08:00:00.000 至 08:00:25.000",
            "| 固定率（全部历元） | 60%（固定 6 / 10 历元） |",
            "| 固定率（有效历元） | 75%（固定 6 / 8 历元） |",
            "| 缺口 | 1 处，最长 10 秒 |", "| 差分龄期（秒） | -1 | 3 | 62 | 8 | 2 | 60.5 | 1 |",
            "| 有效帧 | 36 |", "| CRC 失败帧 | 2 |",
            "| 缺口 | 1 处，最长 25 秒 |", "| 检出星历 | 否 |", "| 检出基站 ARP | 是 |",
            "rover.nmea", "base.rtcm", "problem.log", "summary.log",
            "&lt;b&gt;", "本交接包无对照实验记录",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, markdown)
        self.assertEqual(markdown.count("未提供接收时间。"), 1)
        self.assertLess(markdown.index("未提供接收时间。"), markdown.index("未验证链路状态。"))
        for excluded in (
            "/tmp", "private", "customer space", "unquoted", "1234", "<b>", "\n# 附注",
        ):
            self.assertNotIn(excluded, markdown)
        self.assertEqual(_checklist(bundle), {
            "问题描述": True, "原始数据": False, "证据": False, "对照实验": False, "未决项": True,
        })

    def test_rtcm_mixed_stream_renders_stations_and_signal_statistics(self) -> None:
        markdown = render_markdown_report(rtcm_report={
            "status": "ok",
            "messages": {"mixed_stream_hint": True},
            "msm_by_station": {
                "10": {
                    "has_station_arp": False, "frame_count": 4, "msm_types": [1077],
                    "constellations": {"GPS": {"mean_satellites": 7}},
                    "signals": {
                        "GPS:L2_CL": {
                            "observation_count": 8, "cn0_mean_dbhz": 33.125,
                            "cn0_median_dbhz": 34.5, "cn0_max_dbhz": 45.25, "low_cn0_ratio_pct": 12.5,
                        },
                        "GPS:L1_CA": {
                            "observation_count": 12, "cn0_mean_dbhz": 38,
                            "cn0_median_dbhz": 39, "cn0_max_dbhz": 48, "low_cn0_ratio_pct": 0,
                        },
                    },
                },
                "2": {
                    "has_station_arp": True, "frame_count": 6, "msm_types": [1074, 1124],
                    "constellations": {"GPS": {"mean_satellites": 8.5}, "BDS": {"mean_satellites": 12}},
                    "signals": {},
                },
            },
        })
        self.assertIn(
            "| 疑似混流 | 是 |\n\n"
            "- 检测到多个基站 ID 或同时包含 MSM4 与 MSM7 帧，可能为混流，建议核对分站摘要或先执行 `fae split-rtcm`。",
            markdown,
        )
        self.assertIn(
            "| 基站 ID | 检出 ARP | MSM 帧数 | MSM 类型 | 系统覆盖 |\n"
            "| --- | --- | --- | --- | --- |\n"
            "| 2 | 是 | 6 | 1074、1124 | GPS（均值 8.5）、BDS（均值 12） |\n"
            "| 10 | 否 | 4 | 1077 | GPS（均值 7） |\n",
            markdown,
        )
        self.assertIn(
            "| 基站 ID | 频点 | 样本数 | C/N0 均值（dB-Hz） | C/N0 中位数（dB-Hz）"
            " | C/N0 最大值（dB-Hz） | 低载噪比占比 |\n"
            "| --- | --- | --- | --- | --- | --- | --- |\n"
            "| 10 | GPS:L2\\_CL | 8 | 33.125 | 34.5 | 45.25 | 12.5% |\n"
            "| 10 | GPS:L1\\_CA | 12 | 38 | 39 | 48 | 0% |\n",
            markdown,
        )

    def test_rtcm_msm4_only_omits_mixed_stream_note_and_signal_table(self) -> None:
        markdown = render_markdown_report(rtcm_report={
            "status": "ok",
            "messages": {"mixed_stream_hint": False},
            "msm_by_station": {
                "0": {
                    "has_station_arp": True, "frame_count": 1, "msm_types": [1074, True, "1124"],
                    "constellations": {"GPS": {"mean_satellites": None}}, "signals": {},
                },
            },
        })
        self.assertIn("| 疑似混流 | 否 |", markdown)
        self.assertIn("| 0 | 是 | 1 | 1074 | GPS |", markdown)
        self.assertNotIn("fae split-rtcm", markdown)
        self.assertNotIn("低载噪比占比", markdown)

    def test_rtcm_legacy_report_omits_mixed_stream_hint_and_station_tables(self) -> None:
        for messages in ({}, {"mixed_stream_hint": 1}):
            with self.subTest(messages=messages):
                markdown = render_markdown_report(rtcm_report={
                    "status": "ok", "input": {"valid_frames": 1}, "messages": messages,
                })
                self.assertIn("### RTCM", markdown)
                self.assertIn("| 有效帧 | 1 |", markdown)
                self.assertNotIn("疑似混流", markdown)
                self.assertNotIn("fae split-rtcm", markdown)
                self.assertNotIn("| 基站 ID |", markdown)

    def test_source_redaction_preserves_filenames_with_log_extensions(self) -> None:
        for stem, suffix in (
            ("foo", "hpp.nmea"), ("3120SAA-M-无差分", "hpp.nmea"), ("bar", "c.log"),
        ):
            filename = f"{stem}.{suffix}"
            with self.subTest(filename=filename):
                markdown = render_markdown_report(
                    gga_report=_gga(f"logs-private/{filename}"),
                    problem_summary=f"附件：{filename}",
                )
                self.assertIn(f"问题描述：附件：{filename}", markdown)
                self.assertIn(f"| 文件 | {filename} |", markdown)
                self.assertNotIn("内部引用已隐藏", markdown)
                self.assertNotIn("logs-private", markdown)

    def test_source_redaction_hides_cpp_references_with_or_without_line_numbers(self) -> None:
        foo, bar, baz = (f"{stem}.{suffix}" for stem, suffix in (
            ("foo", "hpp"), ("bar", "cpp"), ("baz", "h"),
        ))
        markdown = render_markdown_report(
            gga_report=_gga("observations.nmea"),
            problem_summary=f"涉及 {foo}、{bar}:42 和 {baz}.",
        )
        self.assertIn("涉及 内部引用已隐藏、内部引用已隐藏 和 内部引用已隐藏.", markdown)

    def test_gga_only_marks_missing_sources_and_preserves_zero_denominator(self) -> None:
        gga = _gga("dataset-private/rover.nmea")
        gga["quality"].update(fixed_epochs=0, valid_epochs=0, fixed_rate_valid_percent=0.0)
        bundle = build_report_bundle(gga_report=gga)
        markdown = bundle["markdown"]
        self.assertEqual(bundle["status"], "insufficient_data")
        self.assertTrue(bundle["needs_human"])
        self.assertIn("| 固定率（有效历元） | 不适用（固定 0 / 0 历元） |", markdown)
        self.assertIn("缺失证据：RTCM。", markdown)
        self.assertIn("不代表已验证绝对精度", markdown)
        self.assertNotIn("### RTCM", markdown)
        self.assertNotIn("dataset-private", markdown)
        self.assertEqual(_checklist(bundle), dict.fromkeys(
            ("问题描述", "原始数据", "证据", "对照实验", "未决项"), False
        ))

    def test_diagnosis_without_findings_does_not_claim_accuracy(self) -> None:
        gga = _gga("observations.nmea")
        gga["metrics"]["satellites"]["min"] = 6
        gga["metrics"]["diff_age_s"].update(max=60, negative_count=0)
        gga["quality"]["fixed_rate_valid_percent"] = 100.0
        diagnosis = diagnose_evidence(gga_report=gga)
        bundle = build_report_bundle(diagnose_report=diagnosis, gga_report=gga)
        self.assertFalse(bundle["needs_human"])
        self.assertIn("未发现一级基础异常（仅限已评估规则）", bundle["markdown"])
        self.assertIn("不代表已验证绝对精度", bundle["markdown"])

    def test_optional_output_path_receives_exact_markdown(self) -> None:
        open_file = mock_open()
        with patch("fae.report.Path") as path:
            path.return_value.open = open_file
            bundle = build_report_bundle(gga_report=_gga("rover.nmea"), output_path="report.md")
        path.assert_called_once_with("report.md")
        open_file.assert_called_once_with("w", encoding="utf-8", newline="\n")
        open_file().write.assert_called_once_with(bundle["markdown"])

    def test_no_report_raises(self) -> None:
        for function in (render_markdown_report, build_report_bundle):
            with self.subTest(function=function.__name__), self.assertRaises(ReportInputError):
                function(case_id="CASE-014")

    def test_ephemeris_tables_sanitize_and_escape_table_cells(self) -> None:
        source_file = ".".join(("solver", "cpp"))
        source_ref = "\\".join(("D:", "directory-private", f"{source_file}:35"))
        markdown = build_report_bundle(ephemeris_report={
            "input": {"path": r"directory-private\source|capture.nav"},
            "summary": {
                "same_toe_conflict_satellites": [f"C38|*x*\n{source_ref}"],
                "unhealthy_satellites": ["G12<y>"],
            },
            "same_toe_conflicts": [{"sat": "C38|*x*", "constellation": "BDS"}],
        })["markdown"]
        self.assertIn(r"| 来源文件 | source\|capture.nav |", markdown)
        self.assertIn(r"| 同 TOE 多版本冲突 | 未提供 | C38\|\*x\* 内部引用已隐藏 |", markdown)
        self.assertIn("| 不健康星历记录 | 未提供 | G12&lt;y&gt; |", markdown)
        self.assertIn(r"| C38\|\*x\* | BDS |", markdown)
        for excluded in ("directory-private", source_file, ":35", "<y>"):
            self.assertNotIn(excluded, markdown)

    def test_signal_tables_format_numbers_and_separate_blocks(self) -> None:
        markdown = build_report_bundle(
            signal_report={
                "counts": {"valid_epochs": 9007199254740993},
                "tracked_satellites": {"mean": 1.8833333333333333, "min": 1, "max": 3},
                "overall": {
                    "cn0_mean_dbhz": 42.375, "cn0_max_dbhz": 48.5,
                    "satellites_above_high_cn0": {"mean": 1.25, "max": 2},
                },
                "bands": {
                    "L1": {"observation_count": 3, "cn0_mean_dbhz": 42.3333333333333,
                           "cn0_median_dbhz": 43, "cn0_p05_dbhz": 32.0, "cn0_max_dbhz": 48,
                           "low_cn0_ratio_pct": 33.3333333333333},
                    "L2": {"observation_count": 0},
                    "L5": {"observation_count": 1, "cn0_mean_dbhz": 40, "cn0_p05_dbhz": 40,
                           "cn0_median_dbhz": 40, "cn0_max_dbhz": 40, "low_cn0_ratio_pct": 0.0},
                },
                "constellations": {
                    "GPS|extra": {"tracked_mean": 1.5, "tracked_max": 2, "cn0_mean_dbhz": 41,
                                  "cn0_p05_dbhz": 35.25},
                },
            },
        )["markdown"]
        for expected in (
            "| 有效历元 | 9007199254740993 |",
            "| 跟踪卫星数（均值 / 最小 / 最大） | 1.883 / 1 / 3 |",
            "| 平均 C/N0（dB-Hz） | 42.375 |",
            "| 最大 C/N0（dB-Hz） | 48.5 |",
            "| C/N0 > 35 dB-Hz 卫星数（均值 / 最大） | 1.25 / 2 |",
            "\n\n| 频段 | C/N0 均值（dB-Hz） | C/N0 中位数（dB-Hz） | C/N0 最大值（dB-Hz） |",
            "| L1 | 42.333 | 43 | 48 | 33.33% |",
            "| L5 | 40 | 40 | 40 | 0% |\n\n| 星座 |",
            r"| GPS\|extra | 1.5 | 2 | 41 |",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, markdown)
        self.assertNotIn("| L2 |", markdown)
        self.assertNotIn("C/N0 P05", markdown)

    def test_signal_windows_summarize_startup_and_limit_degraded_rows(self) -> None:
        degraded = [{
            "start_utc_s": 100 + 10 * index, "end_utc_s": 102 + 10 * index,
            "duration_s": 2, "epoch_count": 3, "tracked_min": 4, "cn0_min_dbhz": 23.5,
            "reasons": ["low_cn0", "low_tracked_satellites", "/signal-private/reason.log|extra"],
        } for index in range(6)]
        markdown = render_markdown_report(signal_report={
            "status": "ok", "input": {"path": "/signal-private/track.nmea"},
            "windows": {
                "startup": {
                    "start_utc_s": 90, "end_utc_s": 150, "epoch_count": 61,
                    "tracked_min": 4, "tracked_mean": 7.25, "cn0_mean_dbhz": 30.5,
                    "low_cn0_ratio_pct": 12.5,
                },
                "degraded": degraded, "degraded_window_count": 8,
            },
        })

        self.assertIn(
            "启动窗口：90–150 s，61 历元；跟踪星数最小 / 均值：4 / 7.25；"
            "C/N0 均值：30.5 dB-Hz；低 C/N0 占比：12.5%。",
            markdown,
        )
        self.assertIn("| 起止 UTC（s） | 时长（s） | 历元数 | 原因 | 最低星数 | 最低 C/N0（dB-Hz） |", markdown)
        self.assertIn(r"| 100–102 | 2 | 3 | 低 C/N0、跟踪星数偏低、reason.log\|extra | 4 | 23.5 |", markdown)
        self.assertIn("| 140–142 |", markdown)
        self.assertIn("共 8 个", markdown)
        self.assertNotIn("| 150–152 |", markdown)
        self.assertNotIn("signal-private", markdown)

    def test_chart_images_use_relative_paths_and_appear_in_evidence_sections(self) -> None:
        markdown = render_markdown_report(
            gga_report=_gga("track.nmea"), signal_report={"status": "ok"}, accuracy_report={"status": "ok"},
            chart_links={
                "track": "charts/track.png",
                "quality_overview": "charts/quality.png",
                "signal_cn0_bands": "charts/Signal (bands).png",
                "signal_tracked_sats": "../charts/sats.png",
                "gnss_error": "charts/error.png",
                "error_cdf": "charts/cdf.png",
            },
        )
        self.assertIn("![定位轨迹](charts/track.png)", markdown.split("### 信号质量（GSV）")[0])
        self.assertIn("![解状态与卫星数](charts/quality.png)", markdown.split("### 信号质量（GSV）")[0])
        signal = markdown.split("### 信号质量（GSV）")[1].split("### 精度评估")[0]
        self.assertIn("![频段 C/N0 时序](charts/Signal%20%28bands%29.png)", signal)
        self.assertIn("![跟踪卫星数与强信号卫星数](../charts/sats.png)", signal)
        accuracy = markdown.split("### 精度评估")[1].split("## 4.")[0]
        self.assertIn("![定位误差时序](charts/error.png)", accuracy)
        self.assertIn("![定位误差累积分布](charts/cdf.png)", accuracy)

    def test_chart_paths_cannot_disclose_absolute_paths_or_inject_markdown(self) -> None:
        windows_path = "\\".join(("C:", "private", "chart.png"))
        source_filename = ".".join(("solver", "cpp"))
        for unsafe in (
            "/private/chart.png", windows_path, r"\\private\chart.png", "//private/chart.png",
            "https://private/chart.png", "chart.png\n![private](chart.png)", f"private/{source_filename}/chart.png",
        ):
            with self.subTest(unsafe=unsafe):
                markdown = render_markdown_report(
                    diagnose_report={"status": "completed"},
                    chart_links={"track": unsafe, "quality_overview": "chart)[x].png"},
                )
                self.assertIn("### 轨迹与解状态图\n\n![解状态与卫星数](chart%29%5Bx%5D.png)", markdown)
                self.assertNotIn("![定位轨迹]", markdown)
                self.assertNotIn("private", markdown)

    def test_accuracy_report_renders_common_and_mode_specific_metrics(self) -> None:
        report = {
            "status": "ok",
            "input": {"nmea_path": "/record-private/estimate.nmea", "matched_epochs": 10,
                      "unmatched_nmea_epochs": 2},
            "overall": {
                "horizontal_m": {"p50": 0.1, "p68": 0.2, "p95": 0.3, "p99": 0.4, "max": 0.5, "rms": 0.25},
                "vertical_abs_m": {"p95": 0.6, "max": 0.7, "rms": 0.38},
            },
            "excursions": [{"epoch_count": 1}],
            "error_threshold_m": 0.4,
        }
        for mode, metrics, expected in (
            ("rtk", {"fixed_rate_pct": 75.0}, (
                "| RTK 固定率（全部历元） | 未提供 |", "| RTK 固定率（有效历元） | 75% |",
            )),
            ("ppp", {"converged": True, "convergence_time_s": 0.0,
                     "step_jump_count": 2, "max_step_jump_m": 1.5}, (
                "| PPP 收敛 | 是 |", "| PPP 收敛时间（秒） | 0 |",
                "| PPP 阶跃次数 | 2 |", "| PPP 最大阶跃（m） | 1.5 |",
            )),
            ("ort", {"matched_heading_epochs": 5, "heading_availability_pct": 50.0,
                     "heading_rms_deg": 1.0, "heading_p95_deg": 2.0, "heading_max_deg": 3.0}, (
                "| ORT 航向匹配历元 | 5 |", "| ORT 航向可用率 | 50% |", "| ORT 航向 RMS（°） | 1 |",
                "| ORT 航向 P95（°） | 2 |", "| ORT 航向最大值（°） | 3 |",
            )),
        ):
            with self.subTest(mode=mode):
                reference = {"mode": "static_point"} if mode == "ppp" else {
                    "mode": "truth_track", "format": "pos320", "path": r"truth-private\truth.pos",
                }
                markdown = build_report_bundle(
                    accuracy_report={**report, "mode": mode, "mode_metrics": metrics, "reference": reference},
                )["markdown"]
                for text in (
                    "## 3. 量化证据摘要\n\n### 精度评估",
                    f"| 文件 | estimate.nmea |\n| 状态 | 有效 |\n| 模式 | {mode} |",
                    f"| 参考类型 | {'静态参考' if mode == 'ppp' else 'pos320'} |",
                    "| 匹配历元 | 10 |\n| 未匹配历元 | 2 |",
                    "| 水平误差 | 0.1 | 0.2 | 0.3 | 0.4 | 0.5 | 0.25 |",
                    "| 垂直误差 | — | — | 0.6 | — | 0.7 | 0.38 |",
                    "| 水平误差超阈值区间数 | 1 |\n| 水平误差阈值（m） | 0.4 |",
                    *expected,
                ):
                    self.assertIn(text, markdown)
                self.assertNotIn("private", markdown)
                self.assertNotIn("未提供独立的量化报告", markdown)

    def test_rtk_accuracy_uses_all_and_valid_rates_from_matching_gga_only(self) -> None:
        path = "reference-private/estimate.nmea"
        report = {"input": {"nmea_path": path}, "mode": "rtk", "mode_metrics": {"fixed_rate_pct": 75.0}}
        for gga_path, all_rate, valid_rate in (
            (path, "60%（固定 6 / 10 历元）", "75%（固定 6 / 8 历元）"),
            ("other-private/estimate.nmea", "未提供", "75%"),
        ):
            with self.subTest(gga_path=gga_path):
                markdown = build_report_bundle(accuracy_report=report, gga_report=_gga(gga_path))["markdown"]
                self.assertIn(f"| RTK 固定率（全部历元） | {all_rate} |", markdown)
                self.assertIn(f"| RTK 固定率（有效历元） | {valid_rate} |", markdown)

    def test_optional_accuracy_report_allows_partial_inputs(self) -> None:
        bundle = build_report_bundle(
            accuracy_report={"status": "no_matched_epochs", "input": [], "reference": [],
                             "overall": [], "mode_metrics": []},
        )
        self.assertIn("### 精度评估", bundle["markdown"])
        self.assertIn("| 状态 | 无匹配历元 |", bundle["markdown"])
        self.assertNotIn("| 模式 |", bundle["markdown"])
        with self.assertRaisesRegex(ReportInputError, "JSON object"):
            build_report_bundle(accuracy_report=[])

    def test_omitting_new_reports_preserves_existing_markdown(self) -> None:
        inputs = {"diagnose_report": {"status": "completed"}}
        markdown = build_report_bundle(**inputs)["markdown"]
        self.assertEqual(markdown, build_report_bundle(**inputs, accuracy_report=None)["markdown"])
        self.assertEqual(markdown, render_markdown_report(**inputs))
        self.assertIn("未提供独立的量化报告", markdown)
        self.assertNotIn("### 精度评估", markdown)

    def test_ppp_mode_report_annotates_summary_rtcm_arp_gga_and_checklist(self) -> None:
        rtcm_report = {
            "status": "ok",
            "input": {"path": "rover.rtcm", "valid_frames": 100, "crc_failures": 0, "truncated_frames": 0},
            "messages": {"has_observations": True, "has_ephemeris": True, "has_station_arp": False},
            "timing": {"time_scale": "gnss_tow_ms", "unique_epochs": 10},
            "gaps": [],
        }
        markdown = build_report_bundle(
            diagnose_report={"status": "completed", "origin": "field_log", "rule_summary": {}},
            gga_report=_gga("rover.nmea"),
            rtcm_report=rtcm_report,
            mode="ppp",
        )["markdown"]
        self.assertIn("- 评估模式：ppp。", markdown)
        self.assertIn("| 检出基站 ARP | 否（PPP 模式，预期） |", markdown)
        self.assertIn("（PPP 模式不以 quality=4 判定收敛）", markdown)
        self.assertIn("需提供主日志及修正/SSR、导航流的清单", markdown)
        self.assertNotIn("需提供主日志及基站、导航流的清单", markdown)

        rtk_markdown = build_report_bundle(
            diagnose_report={"status": "completed", "origin": "field_log", "rule_summary": {}},
            gga_report=_gga("rover.nmea"),
            rtcm_report=rtcm_report,
            mode="rtk",
        )["markdown"]
        self.assertIn("- 评估模式：rtk。", rtk_markdown)
        self.assertIn("| 检出基站 ARP | 否 |", rtk_markdown)
        self.assertNotIn("PPP 模式", rtk_markdown)
        self.assertIn("需提供主日志及基站、导航流的清单", rtk_markdown)

    def test_compare_report_renders_primary_secondary_metrics_without_host_paths(self) -> None:
        markdown = render_markdown_report(compare_report={
            "status": "ok", "primary_path": "private/primary.nmea", "secondary_path": r"\\host\private\secondary.nmea",
            "matched_epochs": 7, "unmatched_primary_epochs": 3, "unmatched_secondary_epochs": 4,
            "time_tolerance_s": 0.05,
            "horizontal_m": {"rms": 0.125, "p95": 0.2, "max": 0.25},
            "vertical_m": {"abs_rms": 0.1, "max": 0.15}, "quality_match_rate_pct": 85.714,
        })
        for expected in (
            "### 双输入轨迹对比", "| 主输入 | primary.nmea |", "| 副输入 | secondary.nmea |",
            "| 匹配历元数 | 7 |", "| 水平 RMS / P95 / Max（m） | 0.125 / 0.2 / 0.25 |",
            "| 高程 RMS / Max（m） | 0.1 / 0.15 |", "| 解状态一致率 | 85.71% |",
        ):
            with self.subTest(expected=expected):
                self.assertIn(expected, markdown)
        self.assertNotIn("private", markdown)

    def test_gga_renders_quality_distribution_table(self) -> None:
        markdown = build_report_bundle(
            gga_report={
                "status": "ok",
                "input": {"path": "rover.nmea"},
                "quality": {
                    "total_epochs": 100,
                    "valid_epochs": 90,
                    "fixed_epochs": 0,
                    "fixed_rate_all_percent": 0.0,
                    "fixed_rate_valid_percent": 0.0,
                    "quality_counts": {"0": 10, "1": 9, "2": 18, "4": 0, "5": 63},
                },
            }
        )["markdown"]
        self.assertIn("| 解状态 | 历元数 | 占全部历元 | 占有效历元 |", markdown)
        self.assertIn("| 无效 (0) | 10 | 10% | — |", markdown)
        self.assertIn("| 单点定位 (1) | 9 | 9% | 10% |", markdown)
        self.assertIn("| 差分解 (2) | 18 | 18% | 20% |", markdown)
        self.assertIn("| 浮点解 (5) | 63 | 63% | 70% |", markdown)
        self.assertNotIn("固定解 (4)", markdown)

