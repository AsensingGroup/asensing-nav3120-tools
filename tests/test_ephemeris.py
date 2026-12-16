"""Unit and integration tests for fae ephemeris and E01 diagnosis linkage."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae.cli import EXIT_INPUT_ERROR, EXIT_NO_USABLE_DATA, EXIT_OK
from fae.diagnose import diagnose_evidence
from fae.ephemeris import EphemerisInputError, analyze_ephemeris
from fae.report import build_report_bundle
from fae.rtcm import crc24q
from tests.schema_contract import assert_matches_schema
from tests.test_cli import run

SCHEMA_PATH = ROOT / "docs" / "schemas" / "ephemeris-output.schema.json"
DIAGNOSE_SCHEMA_PATH = ROOT / "docs" / "schemas" / "diagnose-output.schema.json"


def _pack_bits(total_bits: int, fields: list[tuple[int, int, int]]) -> bytes:
    buf = bytearray((total_bits + 7) // 8)
    for start, width, value in fields:
        for offset in range(width):
            bit = (value >> (width - 1 - offset)) & 1
            idx = start + offset
            if bit:
                buf[idx >> 3] |= 1 << (7 - (idx & 7))
    return bytes(buf)


def _rtcm_frame(payload: bytes) -> bytes:
    header = bytes([0xD3, (len(payload) >> 8) & 0x03, len(payload) & 0xFF])
    body = header + payload
    return body + crc24q(body).to_bytes(3, "big")


def _rtcm_1042(prn: int, week: int, toe_s: int, aode: int, aodc: int, svh: int = 0) -> bytes:
    payload = _pack_bits(
        511,
        [
            (0, 12, 1042),
            (12, 6, prn),
            (18, 13, week),
            (49, 5, aode),
            (54, 17, toe_s // 8),
            (128, 5, aodc),
            (299, 17, toe_s // 8),
            (510, 1, svh),
        ],
    )
    return _rtcm_frame(payload)


def _rtcm_1019(prn: int, week: int, toe_s: int, iode: int, iodc: int, svh: int = 0) -> bytes:
    payload = _pack_bits(
        488,
        [
            (0, 12, 1019),
            (12, 6, prn),
            (18, 10, week),
            (48, 8, iode),
            (56, 16, toe_s // 16),
            (118, 10, iodc),
            (272, 16, toe_s // 16),
            (480, 6, svh),
        ],
    )
    return _rtcm_frame(payload)


def _rtcm_1044(prn: int, week: int, toe_s: int, iode: int, iodc: int, svh: int = 0) -> bytes:
    return _rtcm_frame(
        _pack_bits(
            485,
            [
                (0, 12, 1044),
                (12, 4, prn),
                (16, 16, toe_s // 16),
                (78, 8, iode),
                (246, 16, toe_s // 16),
                (446, 10, week),
                (460, 6, svh),
                (474, 10, iodc),
            ],
        )
    )


def _rtcm_1045(prn: int, week: int, toe_s: int, iod_nav: int, hs: int = 0, dvs: int = 0) -> bytes:
    payload = _pack_bits(
        496,
        [
            (0, 12, 1045),
            (12, 6, prn),
            (18, 12, week),
            (30, 10, iod_nav),
            (62, 14, toe_s // 60),
            (278, 14, toe_s // 60),
            (486, 2, hs),
            (488, 1, dvs),
        ],
    )
    return _rtcm_frame(payload)


def _rtcm_1020(prn: int, tb_s: int, bn_msb: int = 0) -> bytes:
    payload = _pack_bits(
        360,
        [
            (0, 12, 1020),
            (12, 6, prn),
            (39, 1, bn_msb),
            (41, 7, tb_s // 900),
        ],
    )
    return _rtcm_frame(payload)


def _rinex_bds_entry(sat: str, week: int, toe_s: float, aode: int, aodc: int, svh: int = 0) -> str:
    return "\n".join([
        f"{sat} 2026 11 12 10 00 00 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00",
        f"     {aode:19.12E} 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00",
        "     0.000000000000E+00 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00",
        f"     {toe_s:19.12E} 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00",
        "     0.000000000000E+00 0.000000000000E+00 0.000000000000E+00 0.000000000000E+00",
        f"     0.000000000000E+00 0.000000000000E+00 {week:19.12E} 0.000000000000E+00",
        f"     0.000000000000E+00 {svh:19.12E} 0.000000000000E+00 0.000000000000E+00",
        f"     {toe_s:19.12E} {aodc:19.12E}",
    ])


class EphemerisTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory(dir=ROOT / "tests")
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        self.diagnose_schema = json.loads(DIAGNOSE_SCHEMA_PATH.read_text(encoding="utf-8"))

    def test_rtcm_detects_nov12_bds_same_toe_conflict_and_multi_constellation_health(self) -> None:
        stream = b"".join([
            _rtcm_1042(38, 1088, 381600, aode=6, aodc=6, svh=0),
            _rtcm_1042(38, 1088, 381600, aode=1, aodc=1, svh=0),
            _rtcm_1042(23, 1088, 381600, aode=6, aodc=6, svh=0),
            _rtcm_1042(23, 1088, 381600, aode=1, aodc=1, svh=0),
            _rtcm_1019(5, 390, 381600, iode=12, iodc=12, svh=1),
            _rtcm_1045(11, 1410, 381600, iod_nav=44, hs=0, dvs=0),
            _rtcm_1020(2, 3600, bn_msb=1),
        ])
        path = self.work / "nav.rtcm"
        path.write_bytes(stream)

        report = analyze_ephemeris(path)
        assert_matches_schema(self, report, self.schema)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["input"]["format_detected"], "rtcm3")
        self.assertEqual(report["summary"]["record_count"], 7)
        self.assertEqual(report["summary"]["same_toe_conflict_count"], 2)
        self.assertEqual(report["summary"]["same_toe_conflict_satellites"], ["C23", "C38"])
        self.assertEqual(report["summary"]["unhealthy_count"], 2)
        self.assertEqual(report["summary"]["unhealthy_satellites"], ["G05", "R02"])

        c38 = next(item for item in report["same_toe_conflicts"] if item["sat"] == "C38")
        self.assertEqual(c38["preferred"], {"iode": 1, "iodc": 1, "sv_health": 0})
        self.assertEqual(c38["selection_rule"], "bds_lowest_healthy_aode_aodc")

    def test_rinex_nav_detects_bds_conflict_and_integrates_with_diagnose_and_report(self) -> None:
        rinex = self.work / "case.26p"
        rinex.write_text(
            "\n".join([
                "     3.04           N: GNSS NAV DATA    M: MIXED            RINEX VERSION / TYPE",
                "                                                            END OF HEADER",
                _rinex_bds_entry("C38", 1088, 381600.0, aode=6, aodc=6, svh=0),
                _rinex_bds_entry("C38", 1088, 381600.0, aode=1, aodc=1, svh=0),
                _rinex_bds_entry("C07", 1088, 381600.0, aode=1, aodc=1, svh=0),
            ])
            + "\n",
            encoding="ascii",
        )

        eph_report = analyze_ephemeris(rinex)
        assert_matches_schema(self, eph_report, self.schema)
        self.assertEqual(eph_report["input"]["format_detected"], "rinex")
        self.assertEqual(eph_report["summary"]["same_toe_conflict_satellites"], ["C38"])

        diagnosis = diagnose_evidence(ephemeris_report=eph_report)
        assert_matches_schema(self, diagnosis, self.diagnose_schema)
        self.assertEqual(diagnosis["rule_summary"]["E01"], "triggered")
        finding = next(item for item in diagnosis["findings"] if item["code"] == "E01")
        self.assertEqual(finding["phenomenon"], "ephemeris_same_toe_version_conflict")
        self.assertEqual(finding["certainty"], "confirmed")
        self.assertEqual(finding["evidence"], [{
            "source": "ephemeris", "field": "summary.same_toe_conflict_count", "value": 1, "threshold": 0,
        }])

        bundle = build_report_bundle(diagnose_report=diagnosis, ephemeris_report=eph_report)
        markdown = bundle["markdown"]
        self.assertIn("### 星历核查\n\n| 指标 | 数值 |", markdown)
        self.assertIn("| 同 TOE 多版本冲突 | 1 | C38 |", markdown)
        self.assertIn("| C38 | BDS | 1088 | 381600 | 6 / 6 / 0、1 / 1 / 0 | 1 / 1 / 0 |", markdown)

    def test_rtcm_1044_qzss_healthy_unhealthy_and_same_toe_conflict(self) -> None:
        healthy = self.work / "healthy.rtcm"
        healthy.write_bytes(_rtcm_1044(3, 2400, 381600, iode=7, iodc=7))
        report = analyze_ephemeris(healthy)
        assert_matches_schema(self, report, self.schema)
        self.assertEqual(report["summary"]["record_count"], 1)
        self.assertEqual(report["summary"]["unhealthy_count"], 0)
        self.assertEqual(report["summary"]["same_toe_conflict_count"], 0)
        self.assertEqual(report["constellations"]["QZS"]["satellites"], ["J03"])

        unhealthy = self.work / "unhealthy_qzss.rtcm"
        unhealthy.write_bytes(_rtcm_1044(10, 2400, 381600, iode=7, iodc=7, svh=1))
        report = analyze_ephemeris(unhealthy)
        self.assertEqual(report["summary"]["unhealthy_satellites"], ["J10"])

        conflict = self.work / "conflict_qzss.rtcm"
        conflict.write_bytes(
            _rtcm_1044(2, 2400, 381600, iode=7, iodc=7)
            + _rtcm_1044(2, 2400, 381600, iode=8, iodc=8)
        )
        report = analyze_ephemeris(conflict)
        self.assertEqual(report["summary"]["same_toe_conflict_satellites"], ["J02"])
        diagnosis = diagnose_evidence(ephemeris_report=report)
        self.assertEqual(diagnosis["rule_summary"]["E01"], "triggered")

    def test_rtcm_1044_truncated_frame_is_not_decoded(self) -> None:
        path = self.work / "truncated.rtcm"
        payload = _pack_bits(488, [(0, 12, 1044), (12, 4, 3), (446, 10, 2400)])[:60]
        path.write_bytes(_rtcm_frame(payload))
        report = analyze_ephemeris(path)
        self.assertEqual(report["status"], "no_ephemeris_records")
        self.assertEqual(report["summary"]["record_count"], 0)

    def test_clean_ephemeris_sets_e01_not_triggered(self) -> None:
        path = self.work / "clean.rtcm"
        path.write_bytes(_rtcm_1042(38, 1088, 381600, aode=1, aodc=1, svh=0))
        eph_report = analyze_ephemeris(path)
        diagnosis = diagnose_evidence(ephemeris_report=eph_report)
        assert_matches_schema(self, diagnosis, self.diagnose_schema)
        self.assertEqual(diagnosis["rule_summary"]["E01"], "not_triggered")

    def test_unhealthy_ephemeris_alone_triggers_e01(self) -> None:
        path = self.work / "unhealthy.rtcm"
        path.write_bytes(_rtcm_1042(38, 1088, 381600, aode=1, aodc=1, svh=1))
        diagnosis = diagnose_evidence(ephemeris_report=analyze_ephemeris(path))
        self.assertEqual(diagnosis["rule_summary"]["E01"], "triggered")
        finding, = diagnosis["findings"]
        self.assertEqual(finding["phenomenon"], "ephemeris_unhealthy")

    def test_cli_and_error_paths(self) -> None:
        empty = self.work / "empty.rtcm"
        empty.write_bytes(b"")
        code, stdout, stderr = run(["ephemeris", "--input", str(empty)])
        self.assertEqual(code, EXIT_NO_USABLE_DATA, stderr)
        self.assertEqual(json.loads(stdout)["status"], "no_ephemeris_records")

        nav = self.work / "valid.rtcm"
        nav.write_bytes(_rtcm_1042(13, 1088, 381600, aode=1, aodc=1, svh=0))
        code, stdout, stderr = run(["ephemeris", "--input", str(nav)])
        self.assertEqual(code, EXIT_OK, stderr)
        assert_matches_schema(self, json.loads(stdout), self.schema)

        code, _, stderr = run(["ephemeris", "--input", str(self.work / "missing.rtcm")])
        self.assertEqual(code, EXIT_INPUT_ERROR)
        self.assertIn("input file not found", stderr)

        with self.assertRaisesRegex(EphemerisInputError, "max_samples"):
            analyze_ephemeris(nav, max_samples=0)


if __name__ == "__main__":
    unittest.main()
