"""Tests for the GGA analysis report."""

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fae.analyze import analyze_gga, infer_interval
from fae.nmea import GgaEpoch, GgaParseResult, checksum, parse_gga_file

FIXTURES = Path(__file__).resolve().parent / "fixtures"


class CoverageTest(unittest.TestCase):
    """Time range and sampling interval."""

    def test_basic_coverage(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertEqual(report["status"], "ok")
        coverage = report["coverage"]
        self.assertEqual(coverage["start_utc"], "10:56:22.000")
        self.assertEqual(coverage["end_utc"], "10:56:31.000")
        self.assertAlmostEqual(coverage["duration_s"], 9.0)
        self.assertEqual(coverage["day_rollovers"], 0)

    def test_midnight_rollover_is_counted(self) -> None:
        report = analyze_gga(FIXTURES / "gga_midnight.nmea")
        coverage = report["coverage"]
        self.assertEqual(coverage["start_utc"], "23:59:58.000")
        self.assertEqual(coverage["end_utc"], "00:00:01.000")
        self.assertAlmostEqual(coverage["duration_s"], 3.0)
        self.assertEqual(coverage["day_rollovers"], 1)

    def test_inferred_interval(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertAlmostEqual(report["sampling"]["interval_s"], 1.0)
        self.assertEqual(report["sampling"]["interval_source"], "inferred")

    def test_explicit_interval_overrides_inference(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea", expected_interval=0.5)
        self.assertAlmostEqual(report["sampling"]["interval_s"], 0.5)
        self.assertEqual(report["sampling"]["interval_source"], "explicit")

    def test_interval_unavailable_for_single_epoch(self) -> None:
        report = analyze_gga(FIXTURES / "gga_rejected.nmea")
        self.assertIsNone(report["sampling"]["interval_s"])
        self.assertEqual(report["sampling"]["interval_source"], "unavailable")

    def test_median_interval_ignores_single_gap(self) -> None:
        parsed = parse_gga_file(FIXTURES / "gga_gap.nmea")
        self.assertAlmostEqual(infer_interval(parsed.epochs), 1.0)


class GapTest(unittest.TestCase):
    """Missing interval detection."""

    def test_basic_fixture_has_no_gap(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertEqual(report["gaps"], [])

    def test_gap_fixture_reports_one_interval(self) -> None:
        report = analyze_gga(FIXTURES / "gga_gap.nmea")
        self.assertEqual(len(report["gaps"]), 1)
        gap = report["gaps"][0]
        self.assertEqual(gap["start_utc"], "10:57:05.000")
        self.assertEqual(gap["end_utc"], "10:57:30.000")
        self.assertAlmostEqual(gap["duration_s"], 25.0)
        self.assertEqual(gap["missing_epochs_estimate"], 24)

    def test_single_epoch_has_no_gap(self) -> None:
        report = analyze_gga(FIXTURES / "gga_rejected.nmea")
        self.assertEqual(report["gaps"], [])

    def test_gap_factor_changes_threshold(self) -> None:
        report = analyze_gga(FIXTURES / "gga_gap.nmea", gap_factor=30.0)
        self.assertEqual(report["gaps"], [])


class QualityTest(unittest.TestCase):
    """Quality counts and fixed rate denominators."""

    def test_basic_fixed_rate(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        quality = report["quality"]
        self.assertEqual(quality["total_epochs"], 10)
        self.assertEqual(quality["valid_epochs"], 10)
        self.assertEqual(quality["fixed_epochs"], 8)
        self.assertAlmostEqual(quality["fixed_rate_all_percent"], 80.0)
        self.assertAlmostEqual(quality["fixed_rate_valid_percent"], 80.0)

    def test_non_gga_and_rejected_counts(self) -> None:
        report = analyze_gga(FIXTURES / "gga_rejected.nmea")
        self.assertEqual(report["input"]["lines_total"], 4)
        self.assertEqual(report["input"]["gga_sentences"], 3)
        self.assertEqual(report["input"]["checksum_failures"], 1)
        self.assertEqual(report["input"]["malformed_epochs"], 1)
        self.assertEqual(report["input"]["accepted_epochs"], 1)


class ObservationMetricsTest(unittest.TestCase):
    """Statistics for optional GGA observations."""

    def test_observation_metrics_use_present_values(self) -> None:
        parsed = GgaParseResult(
            gga_sentences=5,
            epochs=[
                GgaEpoch(1.0, 4, 10, 1.23456, 2.1234),
                GgaEpoch(2.0, 0, 0, 0.0, -1.0004),
                GgaEpoch(3.0, 4, 7, diff_age_s=0.0),
                GgaEpoch(4.0, 0, None, hdop=3.45678),
                GgaEpoch(5.0, 4, 14, hdop=2.12349),
            ],
        )
        with patch("fae.analyze.parse_gga_file", return_value=parsed):
            report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertEqual(
            report["metrics"],
            {
                "satellites": {
                    "count": 4, "missing": 1, "min": 0, "median": 8.5, "max": 14, "p05": 1.05,
                },
                "hdop": {
                    "count": 4, "missing": 1, "min": 0.0, "median": 1.679, "max": 3.457,
                    "p95": 3.257,
                },
                "diff_age_s": {
                    "count": 3,
                    "missing": 2,
                    "negative_count": 1,
                    "min": -1.0,
                    "median": 0.0,
                    "max": 2.123,
                    "p95": 1.911,
                },
            },
        )

    def test_single_differential_age_is_its_own_percentile(self) -> None:
        parsed = GgaParseResult(
            gga_sentences=1, epochs=[GgaEpoch(1.0, 4, 18, diff_age_s=0.12504)]
        )
        with patch("fae.analyze.parse_gga_file", return_value=parsed):
            report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertEqual(report["metrics"]["diff_age_s"]["p95"], 0.125)

    def test_interpolation_preserves_large_finite_values(self) -> None:
        parsed = GgaParseResult(
            gga_sentences=2,
            epochs=[
                GgaEpoch(1.0, 4, 18, diff_age_s=1e308),
                GgaEpoch(2.0, 4, 18, diff_age_s=1e308),
            ],
        )
        with patch("fae.analyze.parse_gga_file", return_value=parsed):
            report = analyze_gga(FIXTURES / "gga_basic.nmea")
        age = report["metrics"]["diff_age_s"]
        self.assertEqual(age["median"], 1e308)
        self.assertEqual(age["p95"], 1e308)


class StatusTest(unittest.TestCase):
    """Status values for unusable input."""

    def test_rejected_lines_only(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rejected.nmea"
            path.write_text(
                "$GPGGA,105801.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
                "-8.456,M,,*00\n",
                encoding="ascii",
            )
            report = analyze_gga(path)
        self.assertEqual(report["status"], "all_epochs_rejected")
        self.assertEqual(report["quality"]["total_epochs"], 0)

    def test_no_gga_sentence(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "other.nmea"
            path.write_text("$GPRMC,105803.000,A,,,,*6B\n", encoding="ascii")
            report = analyze_gga(path)
        self.assertEqual(report["status"], "no_gga_found")

    def test_empty_file(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.nmea"
            path.write_text("", encoding="ascii")
            report = analyze_gga(path)
        self.assertEqual(report["status"], "no_gga_found")
        self.assertEqual(report["input"]["lines_total"], 0)
        empty = {"count": 0, "missing": 0, "min": None, "median": None, "max": None}
        self.assertEqual(
            report["metrics"],
            {
                "satellites": {**empty, "p05": None},
                "hdop": {**empty, "p95": None},
                "diff_age_s": {**empty, "negative_count": 0, "p95": None},
            },
        )


class ReportContractTest(unittest.TestCase):
    """Report fields that must always be present."""

    def test_contract_keys(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertEqual(report["schema_version"], "1.0")
        for key in ("status", "input", "coverage", "quality", "sampling", "gaps"):
            self.assertIn(key, report)
        for key in (
            "lines_total",
            "gga_sentences",
            "accepted_epochs",
            "checksum_failures",
            "malformed_epochs",
            "duplicate_timestamps",
            "out_of_order_epochs",
        ):
            self.assertIn(key, report["input"])

    def test_no_absolute_accuracy_claim(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        self.assertNotIn("accuracy", report)
        self.assertNotIn("error", report)
        self.assertTrue(any("accuracy" in item for item in report["limitations"]))

    def test_input_accounting_is_exhaustive(self) -> None:
        for name in (
            "gga_basic.nmea",
            "gga_gap.nmea",
            "gga_midnight.nmea",
            "gga_rejected.nmea",
        ):
            report = analyze_gga(FIXTURES / name)
            counters = report["input"]
            accounted = (
                counters["accepted_epochs"]
                + counters["checksum_failures"]
                + counters["malformed_epochs"]
                + counters["duplicate_timestamps"]
            )
            self.assertEqual(
                counters["gga_sentences"], accounted, msg=name
            )

    def test_quality_counts_are_named_by_code(self) -> None:
        report = analyze_gga(FIXTURES / "gga_basic.nmea")
        counts = report["quality"]["quality_counts"]
        self.assertEqual(sorted(counts, key=int), [str(code) for code in range(9)])


class AgstdReportTest(unittest.TestCase):
    """The agstd section of the analysis report."""

    def write_log(self, directory: str, lines: list[str]) -> Path:
        path = Path(directory) / "log.nmea"
        path.write_text("".join(lines), encoding="utf-8")
        return path

    def test_no_agstd_sentence_reports_null(self) -> None:
        self.assertIsNone(analyze_gga(FIXTURES / "gga_basic.nmea")["agstd"])

    def test_summary_counts_and_statistics(self) -> None:
        reserved = ",0" * 12
        lines = [
            agstd_line("105622.00", f"1,1,3,2.0,0,0,0,0,0.4,1.0{reserved}"),
            agstd_line("105623.00", f"1,1,5,4.0,1,0,0,0,0.6,3.0{reserved}"),
            agstd_line("105624.00", f"1,1,,,5,0,0,0,,{reserved}"),
            agstd_line("105625.00", f"1,1,1,1,x,0,0,0,0.1,2.0{reserved}"),
            agstd_line("105626.00", f"1,1,1,1,1,0,0,0,0.1,2.0{reserved}")[:-3] + "00\n",
            agstd_line("105622.00", f"1,1,1,1,1,0,0,0,0.1,2.0{reserved}"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            report = analyze_gga(self.write_log(directory, lines))
        agstd = report["agstd"]
        self.assertEqual(report["status"], "no_gga_found")
        self.assertEqual(agstd["sentences"], 6)
        self.assertEqual(agstd["accepted_epochs"], 4)
        self.assertEqual(agstd["checksum_failures"], 1)
        self.assertEqual(agstd["duplicate_timestamps"], 1)
        self.assertEqual(agstd["std_ind_counts"], {"0": 1, "1": 1, "2": 0, "5": 1})
        self.assertEqual(
            agstd["hor_std_m"],
            {"count": 3, "missing": 1, "min": 1.0, "median": 2.0, "max": 4.0, "p95": 3.8},
        )
        self.assertEqual(agstd["alt_std_m"]["count"], 3)
        self.assertEqual(agstd["vel_3d_std_mps"]["missing"], 1)
        self.assertEqual(agstd["track_angle_std_deg"]["max"], 3.0)

    def test_all_agstd_rejected_keeps_section_with_null_statistics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            report = analyze_gga(self.write_log(directory, ["$AGSTD,105622.00,1,2*00\n"]))
        agstd = report["agstd"]
        self.assertEqual(agstd["sentences"], 1)
        self.assertEqual(agstd["accepted_epochs"], 0)
        self.assertEqual(agstd["checksum_failures"], 1)
        self.assertEqual(agstd["hor_std_m"]["count"], 0)
        self.assertIsNone(agstd["hor_std_m"]["median"])
        self.assertIsNone(agstd["hor_std_m"]["p95"])


def agstd_line(utc: str, body: str) -> str:
    """Return a checksummed $AGSTD line."""
    payload = f"AGSTD,{utc},{body}"
    return f"${payload}*{checksum(payload)}\n"


if __name__ == "__main__":
    unittest.main()
