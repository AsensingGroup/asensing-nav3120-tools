"""Tests for first-line GNSS diagnosis and its report contract."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae.diagnose import DiagnoseInputError, diagnose_evidence

SCHEMA_PATH = ROOT / "docs" / "schemas" / "diagnose-output.schema.json"


def gga(age: float = 60.0, satellites: int = 6, hdop: float = 3.0) -> dict:
    return {
        "status": "ok",
        "input": {"accepted_epochs": 10},
        "quality": {"valid_epochs": 10, "fixed_rate_valid_percent": 80.0},
        "metrics": {
            "diff_age_s": {"count": 10, "max": age, "negative_count": 0},
            "satellites": {"count": 10, "min": satellites},
            "hdop": {"count": 10, "max": hdop},
        },
    }


def rtcm() -> dict:
    return {
        "status": "ok",
        "input": {"valid_frames": 20, "crc_failures": 0},
        "messages": {"has_observations": True, "has_station_arp": True, "has_ephemeris": True},
        "timing": {"unique_epochs": 10, "out_of_order_epochs": 0, "repeated_same_msg_epochs": 0},
        "gaps": [],
    }


class DiagnosisTest(unittest.TestCase):
    def assert_finding(self, report: dict, code: str, certainty: str) -> dict:
        self.assertEqual(report["rule_summary"][code], "triggered")
        finding, = [item for item in report["findings"] if item["code"] == code]
        self.assertEqual(finding["certainty"], certainty)
        self.assertEqual(finding["root_cause"], "undetermined")
        self.assertTrue(finding["evidence"])
        return finding

    def test_completed_at_thresholds(self) -> None:
        report = diagnose_evidence(gga_report=gga(), rtcm_report=rtcm())
        self.assertEqual(report["schema_version"], "1.1")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["origin"], "field_log")
        self.assertEqual(report["rule_summary"], {
            "D01": "not_triggered", "D02": "not_triggered", "S01": "not_triggered",
            "E01": "not_triggered", "Q01": "not_triggered",
        })
        self.assertEqual(report["data_quality"]["supplied_sources"], ["gga", "rtcm"])
        self.assertEqual(report["data_quality"]["missing_inputs"], [])
        self.assertEqual(report["handoff_reasons"], [])
        self.assertEqual(report["findings"], [])
        self.assertTrue(any("truth track" in item for item in report["limitations"]))

    def test_e01_ionosphere_check_requires_usable_uncorrected_single_point_evidence(self) -> None:
        for ionosphere, gga_counts, message_overrides, rtcm_usable, expected in (
            (False, {"single": 1}, {}, True, "triggered"),
            (True, {"single": 1}, {}, True, "not_triggered"),
            (None, {"single": 1}, {}, True, "not_triggered"),
            (0, {"single": 1}, {}, True, "not_triggered"),
            (False, None, {}, True, "not_triggered"),
            (False, {}, {}, True, "not_triggered"),
            (False, {"single": 1, "rtk_fixed": 1}, {}, True, "not_triggered"),
            (False, {"single": 1, "rtk_float": 1}, {}, True, "not_triggered"),
            (False, {"single": 1, "dgps": 1}, {}, True, "not_triggered"),
            (False, {"single": 1}, {"has_station_arp": True}, True, "not_triggered"),
            (False, {"single": 1}, {"counts_by_category": {"ssr": 1}}, True, "not_triggered"),
            (False, {"single": 1}, {}, False, "unknown"),
        ):
            with self.subTest(
                ionosphere=ionosphere, gga_counts=gga_counts,
                message_overrides=message_overrides, rtcm_usable=rtcm_usable,
            ):
                navigation = rtcm()
                navigation["messages"].update(has_station_arp=False, counts_by_category={"ssr": 0})
                navigation["messages"].update(message_overrides)
                if ionosphere is not None:
                    navigation["messages"]["has_ionosphere"] = ionosphere
                if not rtcm_usable:
                    navigation.update(status="no_rtcm_found", input={"valid_frames": 0})
                position = gga() if gga_counts is not None else None
                if position is not None:
                    position["quality"]["counts"] = gga_counts
                report = diagnose_evidence(gga_report=position, rtcm_report=navigation)
                self.assertEqual(report["rule_summary"]["E01"], expected)
                if expected == "triggered":
                    finding = self.assert_finding(report, "E01", "probable")
                    self.assertEqual(finding["phenomenon"], "single_point_ionosphere_not_seen_in_rtcm")
                    self.assertEqual(finding["evidence"], [
                        {"source": "rtcm", "field": "messages.has_ionosphere", "value": False},
                    ])
                    self.assertTrue(any("internal ionospheric model" in item for item in finding["limitations"]))

    def test_e01_ephemeris_report_confirms_unhealthy_or_conflicting_ephemeris(self) -> None:
        position = gga()
        position["quality"]["counts"] = {"single": 5}
        navigation = rtcm()
        navigation["messages"]["has_station_arp"] = False
        navigation["messages"]["has_ionosphere"] = False
        ephemeris = {"status": "ok", "summary": {"unhealthy_count": 1, "conflict_count": 0}}
        report = diagnose_evidence(
            gga_report=position, rtcm_report=navigation, ephemeris_report=ephemeris,
        )
        self.assertEqual(report["rule_summary"]["E01"], "triggered")
        self.assertIn("ephemeris", report["data_quality"]["supplied_sources"])

    def test_q01_single_point_vertical_median_threshold_and_quality_gates(self) -> None:
        for status, gga_counts, by_quality, median, expected in (
            ("ok", {"single": 2}, {"single": {"count": 2}}, 10.1, "triggered"),
            ("ok", None, {"single": {"count": 20}}, 10.1, "triggered"),
            ("ok", None, {"single": {"count": 20}}, 10.0, "not_triggered"),
            ("ok", None, {"single": {"count": 19}}, 10.1, "unknown"),
            ("ok", None, {"single": {"count": 20}, "rtk_float": {"count": 1}}, 10.1, "unknown"),
            ("ok", {"single": 20, "dgps": 1}, {"single": {"count": 20}}, 10.1, "not_triggered"),
            ("ok", None, {"single": {"count": 20}}, None, "unknown"),
            ("no_matches", None, {"single": {"count": 20}}, 10.1, "unknown"),
        ):
            with self.subTest(
                status=status, gga_counts=gga_counts, by_quality=by_quality, median=median,
            ):
                accuracy = {
                    "status": status,
                    "by_quality": by_quality,
                    "overall": {"vertical_abs_m": {"count": 20, "p50": median}},
                }
                position = gga() if gga_counts is not None else None
                if position is not None:
                    position["quality"]["counts"] = gga_counts
                report = diagnose_evidence(gga_report=position, accuracy_report=accuracy)
                self.assertEqual(report["rule_summary"]["Q01"], expected)
                if expected == "triggered":
                    finding = self.assert_finding(report, "Q01", "probable")
                    self.assertEqual(finding["phenomenon"], "single_point_large_vertical_error")
                    self.assertEqual(finding["evidence"], [{
                        "source": "accuracy", "field": "overall.vertical_abs_m.p50", "value": median, "threshold": 10.0,
                    }])
                    self.assertTrue(any("reference height datum" in item for item in finding["limitations"]))

    def test_q01_vertical_error_preserves_input_blocker_precedence(self) -> None:
        accuracy = {
            "status": "ok",
            "by_quality": {"single": {"count": 20}},
            "overall": {"vertical_abs_m": {"count": 20, "p50": 8.0}},
        }
        for bad_threshold in (0, -1, float("inf"), float("nan"), True):
            with self.subTest(threshold=bad_threshold):
                with self.assertRaisesRegex(DiagnoseInputError, "max_single_vertical_median_m"):
                    diagnose_evidence(accuracy_report=accuracy, max_single_vertical_median_m=bad_threshold)
        navigation = rtcm()
        navigation["input"]["crc_failures"] = navigation["input"]["valid_frames"]
        report = diagnose_evidence(
            accuracy_report=accuracy, rtcm_report=navigation, max_single_vertical_median_m=7,
        )
        finding = self.assert_finding(report, "Q01", "confirmed")
        self.assertEqual(finding["phenomenon"], "input_blocker")
        self.assertEqual([entry["field"] for entry in finding["evidence"]], [
            "input", "overall.vertical_abs_m.p50",
        ])

    def test_d01_confirms_age_exceedance_with_threshold_and_counter_evidence(self) -> None:
        report = diagnose_evidence(gga_report=gga(age=45.0), rtcm_report=rtcm(), max_diff_age_s=40)
        self.assertEqual(report["status"], "needs_human")
        finding = self.assert_finding(report, "D01", "confirmed")
        self.assertEqual(finding["evidence"][0]["value"], 45.0)
        self.assertEqual(finding["evidence"][0]["threshold"], 40)
        self.assertEqual(finding["counter_evidence"][0]["source"], "rtcm")

    def test_d01_gap_does_not_establish_disconnect(self) -> None:
        evidence = rtcm()
        evidence["gaps"] = [{"start_ms": 1000, "end_ms": 7000, "duration_s": 6.0}]
        report = diagnose_evidence(rtcm_report=evidence)
        finding = self.assert_finding(report, "D01", "probable")
        self.assertEqual(finding["evidence"], [{
            "source": "rtcm", "field": "gaps", "value": evidence["gaps"], "threshold": 2.0,
        }])
        self.assertIn("not host receive time", finding["limitations"][0])
        self.assertIn("network disconnect cannot be proven", finding["limitations"][0])

    def test_d01_gap_respects_duration_threshold_and_ppp_mode(self) -> None:
        for mode, gaps, expected_rule, expected_status in (
            (None, [{"start_ms": 1000, "end_ms": 1200, "duration_s": 0.2}], "not_triggered", "completed"),
            ("rtk", [{"start_ms": 1000, "end_ms": 3000, "duration_s": 2.0}], "not_triggered", "completed"),
            ("rtk", [{"start_ms": 1000, "end_ms": 3100, "duration_s": 2.1}], "triggered", "needs_human"),
            ("rtk", [{"start_ms": 1000, "end_ms": 1200}, {"duration_s": True}, {"duration_s": float("nan")}], "not_triggered", "completed"),
            ("ppp", [{"start_ms": 1000, "end_ms": 7000, "duration_s": 6.0}], "not_triggered", "completed"),
            (" PPP ", [{"start_ms": 1000, "end_ms": 1200, "duration_s": 0.2}], "not_triggered", "completed"),
        ):
            with self.subTest(mode=mode, gaps=gaps):
                evidence = rtcm()
                evidence["gaps"] = gaps
                report = diagnose_evidence(rtcm_report=evidence, mode=mode)
                self.assertEqual(report["rule_summary"]["D01"], expected_rule)
                self.assertEqual(report["status"], expected_status)
                if expected_rule == "triggered":
                    finding = self.assert_finding(report, "D01", "probable")
                    self.assertEqual(finding["evidence"][0]["threshold"], 2.0)

    def test_missing_observations_leave_rules_unknown(self) -> None:
        no_metrics = gga()
        no_metrics["metrics"] = {
            "diff_age_s": {"count": 0, "max": None, "negative_count": 0},
            "satellites": {"count": 0, "min": None},
            "hdop": {"count": 0, "max": None},
        }
        report = diagnose_evidence(gga_report=no_metrics)
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["rule_summary"], {
            "D01": "unknown", "D02": "unknown", "S01": "unknown", "E01": "unknown",
            "Q01": "not_triggered",
        })
        timing_unavailable = rtcm()
        timing_unavailable["timing"]["unique_epochs"] = 0
        report = diagnose_evidence(gga_report=no_metrics, rtcm_report=timing_unavailable)
        self.assertEqual(report["rule_summary"]["D01"], "unknown")

    def test_d02_negative_age_and_rtcm_checks(self) -> None:
        evidence = gga()
        evidence["metrics"]["diff_age_s"]["negative_count"] = 1
        self.assert_finding(diagnose_evidence(gga_report=evidence), "D02", "probable")
        for field in ("out_of_order_epochs", "repeated_same_msg_epochs", "has_station_arp"):
            with self.subTest(field=field):
                evidence = rtcm()
                if field == "has_station_arp":
                    evidence["messages"][field] = False
                else:
                    evidence["timing"][field] = 1
                self.assert_finding(diagnose_evidence(rtcm_report=evidence), "D02", "probable")

    def test_d02_requires_more_than_missing_arp_for_mixed_correction_streams(self) -> None:
        for has_ephemeris, ssr_count in ((True, 1), (True, 0), (False, 1), (False, 0)):
            with self.subTest(has_ephemeris=has_ephemeris, ssr_count=ssr_count):
                evidence = rtcm()
                evidence["messages"].update(
                    has_station_arp=False, has_ephemeris=has_ephemeris,
                    counts_by_category={"ssr": ssr_count}, stream_role="rover_or_mixed",
                )
                report = diagnose_evidence(rtcm_report=evidence)
                expected = "not_triggered" if has_ephemeris or ssr_count else "triggered"
                self.assertEqual(report["rule_summary"]["D02"], expected)

        evidence["messages"]["has_ephemeris"] = True
        evidence["timing"]["out_of_order_epochs"] = 1
        finding = self.assert_finding(diagnose_evidence(rtcm_report=evidence), "D02", "probable")
        self.assertEqual([entry["field"] for entry in finding["evidence"]], [
            "timing.out_of_order_epochs",
        ])

    def test_base_station_checks_depend_on_mode(self) -> None:
        evidence = rtcm()
        evidence["messages"]["has_station_arp"] = False
        for mode, expected in (
            (None, "triggered"), ("rtk", "triggered"), ("ppp", "not_triggered"), (" PPP ", "not_triggered"),
        ):
            with self.subTest(mode=mode):
                report = diagnose_evidence(rtcm_report=evidence, mode=mode)
                self.assertEqual(report["rule_summary"]["D02"], expected)

    def test_s01_satellite_count_or_hdop_and_limits(self) -> None:
        for evidence in (gga(satellites=5), gga(hdop=3.1)):
            with self.subTest(metrics=evidence["metrics"]):
                finding = self.assert_finding(
                    diagnose_evidence(gga_report=evidence), "S01", "probable"
                )
                self.assertIn("per-satellite C/N0", finding["limitations"][0])

    def test_s01_ignores_all_zero_satellites_but_evaluates_other_sources(self) -> None:
        evidence = gga()
        evidence["metrics"]["satellites"] = {"count": 20, "min": 0, "p05": 0, "max": 0}
        del evidence["metrics"]["hdop"]
        report = diagnose_evidence(gga_report=evidence)
        self.assertEqual(report["rule_summary"]["S01"], "unknown")

        for source, field, reports in (
            ("gga", "metrics.hdop.max", {}),
            ("signal", "bands.L1.low_cn0_ratio_pct", {
                "signal_report": {"status": "ok", "bands": {"L1": {"low_cn0_ratio_pct": 40}}},
            }),
        ):
            with self.subTest(source=source):
                evidence["metrics"]["hdop"] = {"count": 10, "max": 4 if source == "gga" else 3}
                finding = self.assert_finding(
                    diagnose_evidence(gga_report=evidence, **reports), "S01", "probable"
                )
                self.assertEqual(
                    [(item["source"], item["field"]) for item in finding["evidence"]],
                    [(source, field)],
                )
                self.assertFalse(any(
                    item["field"].startswith("metrics.satellites.")
                    for item in finding["counter_evidence"]
                ))

        report = diagnose_evidence(gga_report=evidence)
        self.assertEqual(report["rule_summary"]["S01"], "not_triggered")
        evidence["metrics"]["satellites"]["max"] = 8
        self.assert_finding(diagnose_evidence(gga_report=evidence), "S01", "probable")

    def test_s01_uses_percentiles_with_enough_observations(self) -> None:
        for metric, percentile, extreme, threshold, poor_tail, outlier in (
            ("satellites", "p05", "min", 6, 5.9, 1),
            ("hdop", "p95", "max", 3.0, 3.1, 25.0),
        ):
            for count, value, field in (
                (20, threshold, None),
                (20, poor_tail, percentile),
                (19, threshold, extreme),
                (20, None, extreme),
                (20, float("nan"), extreme),
            ):
                with self.subTest(metric=metric, count=count, value=value):
                    evidence = gga()
                    evidence["metrics"][metric] = {"count": count, extreme: outlier}
                    if value is not None:
                        evidence["metrics"][metric][percentile] = value
                    report = diagnose_evidence(gga_report=evidence)
                    if field is None:
                        self.assertEqual(report["rule_summary"]["S01"], "not_triggered")
                    else:
                        finding = self.assert_finding(report, "S01", "probable")
                        self.assertEqual(finding["evidence"], [{
                            "source": "gga", "field": f"metrics.{metric}.{field}",
                            "value": value if field == percentile else outlier,
                            "threshold": threshold,
                        }])

    def test_e01_absence_requires_observations(self) -> None:
        evidence = rtcm()
        evidence["messages"]["has_ephemeris"] = False
        finding = self.assert_finding(diagnose_evidence(rtcm_report=evidence), "E01", "probable")
        self.assertIn("another stream", finding["limitations"][0])
        evidence["messages"]["has_observations"] = False
        self.assertEqual(diagnose_evidence(rtcm_report=evidence)["rule_summary"]["E01"], "not_triggered")

    def test_s01_evaluates_gsv_band_percentages_as_ratios(self) -> None:
        signal = {"status": "ok", "bands": {
            "L1": {"low_cn0_ratio_pct": None},
            "L2": {"low_cn0_ratio_pct": 25},
            "L5": {"low_cn0_ratio_pct": 40},
        }}
        report = diagnose_evidence(signal_report=signal)
        finding = self.assert_finding(report, "S01", "probable")
        self.assertEqual(finding["evidence"], [{
            "source": "signal", "field": "bands.L5.low_cn0_ratio_pct", "value": 0.4,
            "threshold": 0.3,
        }])
        self.assertEqual([item["field"] for item in finding["counter_evidence"]], [
            "bands.L2.low_cn0_ratio_pct",
        ])
        self.assertEqual(diagnose_evidence(
            signal_report=signal, max_low_cn0_ratio=0.4,
        )["rule_summary"]["S01"], "not_triggered")
        signal["bands"]["L2"]["low_cn0_ratio_pct"] = None
        signal["bands"]["L5"]["low_cn0_ratio_pct"] = None
        self.assertEqual(diagnose_evidence(signal_report=signal)["rule_summary"]["S01"], "unknown")

    def test_s01_requires_sustained_degraded_signal_windows(self) -> None:
        for epoch_count in (4, 5):
            with self.subTest(epoch_count=epoch_count):
                signal = {
                    "status": "ok",
                    "bands": {"L1": {"low_cn0_ratio_pct": 10}},
                    "windows": {
                        "degraded_window_count": 2,
                        "degraded": [{"epoch_count": epoch_count}, {"epoch_count": 3}],
                    },
                }
                report = diagnose_evidence(signal_report=signal)
                if epoch_count == 4:
                    self.assertEqual(report["rule_summary"]["S01"], "not_triggered")
                else:
                    finding = self.assert_finding(report, "S01", "probable")
                    self.assertEqual(finding["phenomenon"], "high_low_cn0_observation_ratio")
                    self.assertEqual(finding["evidence"], [{
                        "source": "signal", "field": "windows.degraded_window_count",
                        "value": 1, "threshold": 0,
                    }])

    def test_s01_distinguishes_no_degraded_windows_from_unusable_window_evidence(self) -> None:
        for degraded, count, expected in (
            ([], 0, "not_triggered"),
            ([], False, "unknown"),
            (None, 0, "unknown"),
            ([{"epoch_count": 5}], -1, "unknown"),
            ([{"epoch_count": 5.0}, {"epoch_count": True}, None], 3, "unknown"),
        ):
            with self.subTest(degraded=degraded, count=count):
                report = diagnose_evidence(signal_report={
                    "status": "ok", "windows": {"degraded": degraded, "degraded_window_count": count},
                })
                self.assertEqual(report["rule_summary"]["S01"], expected)

    def test_q01_equally_many_crc_failures_as_valid_frames(self) -> None:
        evidence = rtcm()
        evidence["input"]["crc_failures"] = 19
        self.assertEqual(diagnose_evidence(rtcm_report=evidence)["rule_summary"]["Q01"], "not_triggered")
        evidence["input"]["crc_failures"] = 20
        report = diagnose_evidence(rtcm_report=evidence)
        self.assertEqual(report["status"], "needs_human")
        self.assert_finding(report, "Q01", "confirmed")

    def test_q01_bad_status_and_no_usable_input(self) -> None:
        for name, evidence in (
            ("gga_report", {"status": "all_epochs_rejected"}),
            ("rtcm_report", {"status": "crc_only_failures"}),
            ("compare_report", {"status": "no_matched_epochs"}),
        ):
            with self.subTest(source=name):
                report = diagnose_evidence(**{name: evidence})
                self.assertEqual(report["status"], "insufficient_data")
                self.assert_finding(report, "Q01", "confirmed")
        report = diagnose_evidence()
        self.assertEqual(report["status"], "insufficient_data")
        self.assertEqual(set(report["rule_summary"].values()), {"unknown"})

    def test_low_fix_rate_handoff_applies_to_valid_epochs(self) -> None:
        evidence = gga()
        evidence["quality"]["fixed_rate_valid_percent"] = 79.9
        report = diagnose_evidence(gga_report=evidence, rtcm_report=rtcm())
        self.assertEqual(report["status"], "needs_human")
        self.assertEqual(report["findings"], [])
        self.assertIn("79.9% over valid GGA epochs", report["handoff_reasons"][0])
        evidence["quality"] = {"valid_epochs": 0, "fixed_rate_valid_percent": 0}
        self.assertEqual(diagnose_evidence(gga_report=evidence)["status"], "completed")

    def test_ppp_mode_exempts_low_rtk_fixed_rate_handoff(self) -> None:
        evidence = gga()
        evidence["quality"]["fixed_rate_valid_percent"] = 0.0
        report = diagnose_evidence(gga_report=evidence, rtcm_report=rtcm(), mode="ppp")
        self.assertEqual(report["status"], "completed")
        self.assertEqual(report["findings"], [])
        self.assertEqual(report["handoff_reasons"], [])

    def test_multiple_findings_are_retained_in_stable_order(self) -> None:
        evidence = rtcm()
        evidence["messages"]["has_ephemeris"] = False
        report = diagnose_evidence(gga_report=gga(age=61, satellites=4), rtcm_report=evidence)
        self.assertEqual(report["status"], "needs_human")
        self.assertEqual([item["code"] for item in report["findings"]], ["D01", "S01", "E01"])
        self.assertIn("Multiple findings", report["handoff_reasons"][0])

    def test_invalid_origin_mode_and_thresholds(self) -> None:
        with self.assertRaisesRegex(DiagnoseInputError, "origin"):
            diagnose_evidence(origin="replay")
        with self.assertRaisesRegex(DiagnoseInputError, "max_hdop"):
            diagnose_evidence(gga_report=gga(), max_hdop=float("nan"))
        for mode in ("", " \t ", 1, False):
            with self.subTest(mode=mode), self.assertRaisesRegex(DiagnoseInputError, "mode"):
                diagnose_evidence(mode=mode)
        for value in (float("nan"), float("inf"), -0.01, 1.01):
            with self.subTest(max_low_cn0_ratio=value):
                with self.assertRaisesRegex(DiagnoseInputError, "max_low_cn0_ratio"):
                    diagnose_evidence(max_low_cn0_ratio=value)
        for ratio in (0, 1):
            diagnose_evidence(max_low_cn0_ratio=ratio)

    def test_report_matches_json_schema_contract(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        examples = (
            diagnose_evidence(),
            diagnose_evidence(gga_report=gga(), rtcm_report=rtcm()),
            diagnose_evidence(gga_report=gga(age=61, satellites=4), rtcm_report=rtcm()),
            diagnose_evidence(compare_report={"status": "no_matched_epochs"}),
        )
        for report in examples:
            with self.subTest(status=report["status"]):
                payload = json.loads(json.dumps(report, allow_nan=False))
                self.assert_matches_schema(payload, schema, schema)

    def assert_matches_schema(self, value: object, part: dict, schema: dict) -> None:
        if "$ref" in part:
            part = schema["$defs"][part["$ref"].split("/")[-1]]
        if "enum" in part:
            self.assertIn(value, part["enum"])
        if "const" in part:
            self.assertEqual(value, part["const"])
        kind = part.get("type")
        if kind == "object":
            self.assertIsInstance(value, dict)
            self.assertLessEqual(set(part["required"]), set(value))
            if part.get("additionalProperties") is False:
                self.assertLessEqual(set(value), set(part["properties"]))
            for key, item in value.items():
                self.assert_matches_schema(item, part["properties"][key], schema)
        elif kind == "array":
            self.assertIsInstance(value, list)
            self.assertGreaterEqual(len(value), part.get("minItems", 0))
            if part.get("uniqueItems"):
                self.assertEqual(len(value), len(set(value)))
            for item in value:
                self.assert_matches_schema(item, part["items"], schema)
        elif kind == "number":
            self.assertIn(type(value), (int, float))
        elif kind == "boolean":
            self.assertIsInstance(value, bool)
        elif kind == "string":
            self.assertIsInstance(value, str)


if __name__ == "__main__":
    unittest.main()
