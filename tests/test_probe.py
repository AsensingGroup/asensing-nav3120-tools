"""Tests for GNSS input probing."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from fae.nmea import checksum
from fae.probe import ProbeConfigError, probe_input
from tests.schema_contract import assert_matches_schema
from tests.test_rtcm import (
    corrupt_crc,
    frame,
    frame_4074,
    message,
    msm,
    receiver_info_body,
    rtcm_888_frame,
)

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads(
    (ROOT / "docs" / "schemas" / "probe-output.schema.json").read_text(encoding="utf-8")
)
CHUNK_SIZE = 64 * 1024
BASE_RTCM = frame(message(1005, 24))


def rinex(type_label: str) -> bytes:
    return f"{3.04:9.2f}{'':11}{type_label:20}{'M':20}RINEX VERSION / TYPE\n".encode("ascii")


def nmea(payload: str) -> bytes:
    return f"${payload}*{checksum(payload)}\r\n".encode("ascii")


GGA = nmea("GPGGA,120000.00,3112.0,N,12130.0,E,4,10,1.0,12.0,M,0.0,M,,")


class ProbeWorkspace(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(dir=ROOT / "tests" / "fixtures")
        self.addCleanup(directory.cleanup)
        self.work = Path(directory.name)

    def write(self, name: str, data: bytes | bytearray) -> Path:
        path = self.work / name
        path.write_bytes(data)
        return path

    def probe(self, data: bytes | bytearray, **options) -> dict:
        report = probe_input(self.write("input.bin", data), **options)
        assert_matches_schema(self, report, SCHEMA)
        return report


class ProbeFormatTest(ProbeWorkspace):
    def test_rtcm_message_inventory_and_stream_roles(self) -> None:
        observations = msm(1077, 1200)
        corrections = b"".join(frame(message(kind)) for kind in (888, 4001, 1057))
        report = self.probe(
            BASE_RTCM + observations + corrections
            + b"".join(frame(message(kind)) for kind in (1004, 1019, 123, 1033)),
        )

        self.assertEqual(report["detected_formats"], ["rtcm3"])
        self.assertNotIn("suggested_pb_input_file_type", report)
        rtcm = report["formats"]["rtcm3"]
        self.assertEqual(rtcm["valid_frames"], 9)
        self.assertEqual(
            rtcm["counts_by_type"],
            dict.fromkeys(("123", "888", "1004", "1005", "1019", "1033", "1057", "1077", "4001"), 1),
        )
        self.assertEqual(rtcm["content_types"], [
            "ephemeris", "legacy_observations", "msm_observations", "other_rtcm",
            "ppp_b2b", "rtcm_4001", "standard_ssr", "station_arp",
        ])
        self.assertEqual(rtcm["counts_by_category"]["ssr"], 3)
        self.assertEqual(rtcm["stream_role"], "base_correction")
        for flag in (
            "has_station_arp", "has_observations", "has_ephemeris", "has_b2b",
            "has_rtcm_4001", "has_standard_ssr",
        ):
            with self.subTest(flag=flag):
                self.assertTrue(rtcm[flag])
        for data, role in ((observations + corrections, "rover_or_mixed"), (corrections, "ssr_only")):
            with self.subTest(role=role):
                self.assertEqual(self.probe(data)["formats"]["rtcm3"]["stream_role"], role)

    def test_rtcm_station_ids_and_mixed_stream_hint(self) -> None:
        for kinds_and_stations, expected_stations, expected_mixed in (
            (((1005, 24), (1074, 24)), [24], False),
            (((1005, 100), (1074, 100), (1005, 101), (1074, 101)), [100, 101], False),
            (((1005, 100), (1077, 100), (1077, 0)), [0, 100], True),
            (((1074, 2), (1127, 2)), [2], True),
        ):
            with self.subTest(messages=kinds_and_stations):
                stream = b"".join(frame(message(kind, station)) for kind, station in kinds_and_stations)
                report = self.probe(stream)
                for container in (report["formats"]["rtcm3"], report["content_summary"]["rtcm3"]):
                    self.assertEqual(container["station_ids"], expected_stations)
                    self.assertIs(container["mixed_stream_hint"], expected_mixed)

    def test_rtcm_888_subtypes_report_specific_content(self) -> None:
        for subtype, content_types, category, has_ionosphere in (
            (11, ["ionosphere"], "other", True),
            (12, ["utc"], "other", False),
            (13, ["sbas_iono_grid"], "other", True),
            (14, ["ppp_b2b"], "ssr", True),
            (15, ["bds_cnav_ephemeris", "ephemeris"], "ephemeris", False),
            (None, ["ppp_b2b"], "ssr", False),
            (0, ["ppp_b2b"], "ssr", False),
            (63, ["ppp_b2b"], "ssr", False),
        ):
            with self.subTest(subtype=subtype):
                report = self.probe(rtcm_888_frame(subtype))
                rtcm = report["formats"]["rtcm3"]
                self.assertEqual(rtcm["content_types"], content_types)
                self.assertEqual(rtcm["counts_by_category"][category], 1)
                self.assertIs(rtcm["has_b2b"], category == "ssr")
                self.assertIs(rtcm["has_ionosphere"], has_ionosphere)
                self.assertFalse(rtcm["has_standard_ssr"])
                expected_subtypes = {} if subtype is None else {f"888.{subtype}": 1}
                self.assertEqual(rtcm["rtcm_888_subtypes"], expected_subtypes)
                self.assertEqual(report["content_summary"]["rtcm3"]["rtcm_888_subtypes"], expected_subtypes)

        mixed = self.probe(
            rtcm_888_frame(13) + rtcm_888_frame(0) + rtcm_888_frame(13) + frame(message(1033))
        )["formats"]["rtcm3"]
        self.assertEqual(mixed["content_types"], ["other_rtcm", "ppp_b2b", "sbas_iono_grid"])
        self.assertEqual(list(mixed["rtcm_888_subtypes"].items()), [("888.0", 1), ("888.13", 2)])
        self.assertTrue(mixed["has_ionosphere"])

    def test_rtcm_4074_subtypes_report_content_and_positioning(self) -> None:
        receiver = frame_4074(0x0FF, receiver_info_body())
        ionosphere = frame_4074(0x0FB, bytes(9))
        for name, data, subtypes, has_ionosphere, sources in (
            ("receiver", receiver * 2 + ionosphere, {"4074.0x0FB": 1, "4074.0x0FF": 2}, True, ["rtcm_4074_receiver"]),
            ("ionosphere", ionosphere, {"4074.0x0FB": 1}, True, []),
            ("hardware", frame_4074(0x0E6, bytes(12)), {"4074.0x0E6": 1}, False, []),
        ):
            with self.subTest(name=name):
                report = self.probe(data)
                rtcm = report["formats"]["rtcm3"]
                self.assertEqual(report["primary_format"], "rtcm3")
                self.assertEqual(list(rtcm["rtcm_4074_subtypes"].items()), list(subtypes.items()))
                self.assertEqual(report["content_summary"]["rtcm3"]["rtcm_4074_subtypes"], subtypes)
                self.assertEqual(rtcm["content_types"], ["rtcm_4074"])
                self.assertEqual(rtcm["counts_by_type"], {"4074": sum(subtypes.values())})
                self.assertIs(rtcm["has_ionosphere"], has_ionosphere)
                self.assertEqual(report["positioning_sources"], sources)
                self.assertIs(report["has_positioning_results"], bool(sources))
        other = self.probe(receiver + frame(message(1033)))["formats"]["rtcm3"]
        self.assertEqual(other["content_types"], ["other_rtcm", "rtcm_4074"])

    def test_agstd_sentence_type_is_not_truncated(self) -> None:
        report = self.probe(nmea("AGSTD,1,2,3") + GGA + nmea("GNGST,1"))
        self.assertEqual(
            report["formats"]["nmea"]["sentence_types"], {"AGSTD": 1, "GGA": 1, "GST": 1},
        )

    def test_rinex_header_types(self) -> None:
        for header, expected in (
            ("OBSERVATION DATA", "observation"), ("NAVIGATION DATA", "navigation"), ("", "unknown"),
        ):
            with self.subTest(header=header):
                report = self.probe(rinex(header))
                self.assertEqual(report["primary_format"], "rinex")
                self.assertEqual(report["formats"]["rinex"], {"detected": True, "rinex_type": expected})
                self.assertEqual(report["content_summary"], {"rinex": {"rinex_type": expected}})

    def test_nmea_sentences_with_and_without_positioning(self) -> None:
        heading = nmea("GNHDT,123.4,T")
        report = self.probe(GGA + nmea("GNRMC,120000.00,A,3112.0,N,12130.0,E,0.0,0.0,250126,,,A") + heading)
        self.assertEqual(report["primary_format"], "nmea")
        self.assertTrue(report["has_positioning_results"])
        self.assertEqual(report["positioning_sources"], ["nmea_gga"])
        self.assertEqual(
            report["formats"]["nmea"],
            {
                "valid_sentences": 3, "sentence_types": {"GGA": 1, "HDT": 1, "RMC": 1},
                "has_gga": True, "has_rmc": True, "has_heading": True,
            },
        )
        self.assertFalse(self.probe(heading)["has_positioning_results"])

    def test_corrupt_checksums_are_rejected(self) -> None:
        for name, data in (
            ("rtcm3", corrupt_crc(BASE_RTCM)),
            ("nmea", GGA.rsplit(b"*", 1)[0] + b"*ZZ\r\n"),
            ("nmea_crc", GGA.rsplit(b"*", 1)[0] + b"*00\r\n"),
        ):
            with self.subTest(format=name):
                report = self.probe(data)
                self.assertEqual(report["status"], "unknown_format")
                self.assertEqual(report["detected_formats"], [])
                self.assertEqual(report["content_summary"], {})
                self.assertFalse(report["has_positioning_results"])

    def test_chunk_boundaries_preserve_split_frames(self) -> None:
        data = bytearray()
        for token, before_boundary in ((BASE_RTCM, 1), (GGA, 13)):
            data.extend(bytes(CHUNK_SIZE - len(data) % CHUNK_SIZE - before_boundary))
            data.extend(token)
            data.append(0)
        formats = self.probe(data)["formats"]

        self.assertEqual(formats["rtcm3"]["valid_frames"], 1)
        self.assertEqual(formats["nmea"]["valid_sentences"], 1)

    def test_scan_limit_excludes_a_partial_frame_and_full_scan_includes_it(self) -> None:
        data = b"\x00" * 100 + BASE_RTCM
        for limit, bytes_scanned, status in (
            (len(data) - 1, len(data) - 1, "unknown_format"),
            (len(data), len(data), "ok"),
            (None, len(data), "ok"),
        ):
            with self.subTest(limit=limit):
                report = self.probe(data, max_scan_bytes=limit)
                self.assertEqual(report["input"]["size_bytes"], len(data))
                self.assertEqual(report["input"]["bytes_scanned"], bytes_scanned)
                self.assertEqual(report["input"]["scan_truncated"], bytes_scanned < len(data))
                self.assertEqual(report["status"], status)

    def test_invalid_scan_limits_are_rejected(self) -> None:
        for limit in (0, -1, 1.5, True):
            with self.subTest(limit=limit), self.assertRaises(ProbeConfigError):
                self.probe(BASE_RTCM, max_scan_bytes=limit)

    def test_mixed_stream_prefers_rtcm_over_nmea(self) -> None:
        report = self.probe(BASE_RTCM + GGA * 2 + nmea("PTEST,1"))
        self.assertEqual(report["detected_formats"], ["rtcm3", "nmea"])
        self.assertEqual(report["primary_format"], "rtcm3")
        self.assertTrue(report["has_positioning_results"])
        self.assertEqual(report["positioning_sources"], ["nmea_gga"])
        self.assertEqual(report["content_summary"], {
            "rtcm3": {
                "stream_role": "base_correction", "station_ids": [24], "mixed_stream_hint": False,
                "content_types": ["station_arp"], "counts_by_type": {"1005": 1}, "rtcm_888_subtypes": {},
                "rtcm_4074_subtypes": {},
            },
            "nmea": {"sentence_types": {"GGA": 2, "PTEST": 1}},
        })

    def test_suggested_mode(self) -> None:
        observations = msm(1077, 1000)
        cases = (
            ("rtcm ppp b2b", observations + frame(message(888, 12)), "ppp"),
            ("rtcm ppp ssr", observations + frame(message(1060, 12)), "ppp"),
            ("rtcm rtk with arp", observations + BASE_RTCM, "rtk"),
            ("rtcm rover only", observations, None),
            ("rtcm mixed arp and b2b", observations + BASE_RTCM + frame(message(888, 12)), None),
            ("nmea heading only", nmea("GPHDT,123.4,T"), "ort"),
            ("nmea gga only", GGA, None),
        )
        for name, data, expected_mode in cases:
            with self.subTest(name=name):
                self.assertEqual(self.probe(data)["suggested_mode"], expected_mode)


if __name__ == "__main__":
    unittest.main()
