"""Tests for RTCM3 frame recovery, observation timing and report contract."""

from __future__ import annotations

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae.geo import ecef_to_lla
from fae.rtcm import analyze_rtcm
from tests.schema_contract import assert_matches_schema

SCHEMA_PATH = ROOT / "docs" / "schemas" / "rtcm-output.schema.json"
# WGS84 ECEF for (37.25°, -122.5°, 73.125 m), in 0.1 mm units.
ARP_ECEF = (-27_312_581_512, -42_872_165_273, 38_395_590_636)


def frame(payload: bytes, reserved_bits: int = 0) -> bytes:
    """Encode a frame using a bitwise CRC-24Q reference computation."""
    body = b"\xd3" + ((reserved_bits << 10) | len(payload)).to_bytes(2, "big")
    body += payload
    checksum = 0
    for value in body:
        for bit in range(7, -1, -1):
            feedback = (checksum >> 23) ^ ((value >> bit) & 1)
            checksum = (checksum << 1) & 0xFFFFFF
            if feedback:
                checksum ^= 0x864CFB
    return body + checksum.to_bytes(3, "big")


def message(message_type: int, station_id: int = 0) -> bytes:
    return ((message_type << 12) | station_id).to_bytes(3, "big")


def rtcm_888_frame(subtype: int | None) -> bytes:
    payload = message(888, (subtype or 0) * 64 + 63)
    return frame(payload[:2] if subtype is None else payload)


def arp(station_id: int, ecef: tuple[int, int, int], antenna_height: int | None = None) -> bytes:
    message_type = 1005 if antenna_height is None else 1006
    x, y, z = (axis & ((1 << 38) - 1) for axis in ecef)
    bits = f"1011010111{x:038b}01{y:038b}10{z:038b}"
    payload = message(message_type, station_id) + int(bits, 2).to_bytes(16, "big")
    if antenna_height is not None:
        payload += antenna_height.to_bytes(2, "big")
    return frame(payload)


def msm(
    message_type: int,
    epoch_ms: int,
    station_id: int = 24,
    *,
    more_messages: bool = False,
    satellite_mask: int | None = None,
    payload_length: int = 22,
) -> bytes:
    epoch = ((epoch_ms << 2) | (more_messages << 1) | 1).to_bytes(4, "big")
    payload = message(message_type, station_id) + epoch
    if satellite_mask is not None:
        payload += (satellite_mask << (32 + 7)).to_bytes(15, "big")
    return frame(payload[:payload_length])


def corrupt_crc(encoded: bytes) -> bytes:
    return encoded[:-1] + bytes([encoded[-1] ^ 1])


def msm_cn0_payload(
    message_type: int, station_id: int, signals: tuple[int, ...], cells: str, cnr: tuple[int, ...],
) -> bytes:
    """Encode two satellites and field-major cell data with selected CNR values."""
    subtype = message_type % 10
    extended = subtype in (5, 7)
    high_resolution = subtype in (6, 7)
    signal_mask = sum(1 << (32 - signal_id) for signal_id in signals)
    sat_fields = (8, 4, 10, 14) if extended else (8, 10)
    before_cnr = (20, 24, 10, 1) if high_resolution else (15, 22, 4, 1)
    width = 10 if high_resolution else 6
    bits = f"{message_type:012b}{station_id:012b}{1000:030b}{0:019b}"
    bits += f"{0x9000000000000000:064b}{signal_mask:032b}{cells}"
    for field_width in sat_fields:
        bits += f"{1:0{field_width}b}" * 2
    for field_width in before_cnr:
        bits += f"{1:0{field_width}b}" * len(cnr)
    bits += "".join(f"{value:0{width}b}" for value in cnr)
    if extended:
        bits += f"{1:015b}" * len(cnr)
    return int(bits + "0" * (-len(bits) % 8), 2).to_bytes((len(bits) + 7) // 8, "big")


RECEIVER_INFO_FIELDS = (
    ("version", "B"), ("week", "H"), ("tow_ms", "I"), ("sat_num", "B"), ("lon", "q"), ("lat", "q"),
    ("hae", "i"), ("hmsl", "i"), ("ecef_x", "q"), ("ecef_y", "q"), ("ecef_z", "q"), ("quality", "B"),
    ("vel_e", "i"), ("vel_n", "i"), ("vel_u", "i"), ("speed", "i"), ("heading", "H"),
    ("hdop", "H"), ("vdop", "H"), ("pdop", "H"), ("gdop", "H"), ("tdop", "H"),
    ("e_acc", "I"), ("n_acc", "I"), ("u_acc", "I"), ("t_acc", "I"), ("x_acc", "I"), ("y_acc", "I"),
    ("z_acc", "I"), ("vel_e_acc", "I"), ("vel_n_acc", "I"), ("vel_u_acc", "I"),
    ("clk_err", "i"), ("clk_drift", "i"), ("utc_year", "H"), ("utc_month", "B"), ("utc_day", "B"),
    ("utc_hour", "B"), ("utc_minute", "B"), ("utc_ms", "H"), ("station_id", "H"), ("diff_age", "B"),
    ("heading_acc", "H"),
)
RECEIVER_INFO_DEFAULTS = {
    "version": 1, "week": 2300, "tow_ms": 345_678_000, "sat_num": 24,
    "lon": round(121.5 * 2**32), "lat": round(31.25 * 2**32), "hae": 50_250, "hmsl": 12_000,
    "ecef_x": -2_848_000_000, "ecef_y": 4_650_000_000, "ecef_z": 3_285_000_000, "quality": 4,
    "vel_e": 100, "vel_n": 200, "vel_u": -50, "speed": 223, "heading": 12_345,
    "hdop": 85, "vdop": 120, "pdop": 150, "gdop": 180, "tdop": 90,
    "e_acc": 12, "n_acc": 15, "u_acc": 30, "t_acc": 40, "x_acc": 20, "y_acc": 21, "z_acc": 22,
    "vel_e_acc": 5, "vel_n_acc": 6, "vel_u_acc": 7, "clk_err": -123, "clk_drift": 25,
    "utc_year": 2026, "utc_month": 12, "utc_day": 16, "utc_hour": 2, "utc_minute": 30,
    "utc_ms": 45_500, "station_id": 7, "diff_age": 3, "heading_acc": 150,
}


def payload_4074(sub_id: int, body: bytes) -> bytes:
    return message(4074, sub_id) + body


def frame_4074(sub_id: int, body: bytes) -> bytes:
    return frame(payload_4074(sub_id, body))


def receiver_info_body(**overrides: int) -> bytes:
    """Encode a 160-byte 0x0FF body from raw field values."""
    values = {**RECEIVER_INFO_DEFAULTS, **overrides}
    layout = ">" + "".join(code for _, code in RECEIVER_INFO_FIELDS)
    packed = struct.pack(layout, *(values[name] for name, _ in RECEIVER_INFO_FIELDS))
    return packed + bytes(160 - len(packed))


def signal_info_body(
    satellites: tuple[tuple[int, int, int, int, bool, tuple[tuple[int, int, int, int], ...]], ...],
    week: int = 2300,
    tow_ms: int = 1000,
) -> bytes:
    """Encode 0x0FE; satellites are (prn, system, el, az, in_use, ((freq, cn0, pr, dp), ...))."""
    body = struct.pack(">BHII", 1, week, tow_ms, len(satellites))
    for prn, system, el, az, in_use, frequencies in satellites:
        body += struct.pack(">BBHHBB", prn, system, el, az, in_use, len(frequencies))
        for freq in frequencies:
            body += struct.pack(">BBHH", *freq)
    return body


def hardware_status_body(
    agc: tuple[tuple[int, int], ...] = (), noise: tuple[tuple[int, int], ...] = (),
    *, antenna_fault: int = 0, faults: tuple[int, int, int, int] = (0, 0, 0, 0),
    week: int = 2300, tow_ms: int = 1000,
) -> bytes:
    bits = f"{1:08b}{week:016b}{tow_ms:032b}{antenna_fault:08b}{len(agc):08b}"
    bits += "".join(f"{band:08b}{value:08b}" for band, value in agc)
    bits += f"{len(noise):08b}" + "".join(f"{signal:08b}{value:016b}" for signal, value in noise)
    bits += "".join(f"{fault:04b}" for fault in faults)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


def satellite_info_body(
    satellites: tuple[tuple[int, int, int, int, int], ...], week: int = 2300, tow_ms: int = 1000,
) -> bytes:
    """Encode 0x0E1; satellites are (prn, system, el, az, flags)."""
    body = struct.pack(">BHIBH", 1, week, tow_ms, len(satellites), 0)
    return body + b"".join(
        struct.pack(">BBHHHH", prn, system, el, az, flags, 0) for prn, system, el, az, flags in satellites
    )


def pps_status_body(**overrides: int) -> bytes:
    values = {
        "enabled": 1, "mode": 1, "sync": 2, "period_us": 1_000_000, "width_us": 100_000, "polarity": 1,
        "delay_ns": -20, "time_ref": 1, "week": 2300, "tow_ms": 5000, "tow_sub_ms": 250,
        "time_err_ns": -15, **overrides,
    }
    return struct.pack(">BBBIIBiBHIIi", *values.values())


def aid_info_body(**overrides: int) -> bytes:
    values = {
        "version": 1, "week": 2300, "tow_ms": 5000, "time_flag": 1, "aid_week": 2300,
        "aid_tow_ms": 4000, "delta_time_ms": 40, "pos_flag": 1, "lon": round(121.5 * 2**32),
        "lat": round(31.25 * 2**32), "hae": 50_000, **overrides,
    }
    return struct.pack(">BHIBHIHBqqi", *values.values())


class RtcmAnalysisTest(unittest.TestCase):
    def analyze(self, data: bytes, **options: float) -> dict[str, object]:
        with tempfile.NamedTemporaryFile(dir=ROOT / "tests", delete=False) as stream:
            path = Path(stream.name)
            self.addCleanup(path.unlink)
            stream.write(data)
        return analyze_rtcm(path, **options)

    def test_888_subtypes_control_categories_and_ionosphere_inventory(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for subtype, category, has_ionosphere in (
            (None, "ssr", False),
            (0, "ssr", False),
            (11, "other", True),
            (12, "other", False),
            (13, "other", True),
            (14, "ssr", True),
            (15, "ephemeris", False),
            (63, "ssr", False),
        ):
            with self.subTest(subtype=subtype):
                encoded = rtcm_888_frame(subtype)
                report = self.analyze(encoded * 2 + corrupt_crc(rtcm_888_frame(11)))
                messages = report["messages"]
                self.assertEqual(messages["counts_by_type"], {"888": 2})
                self.assertEqual(messages["counts_by_category"][category], 2)
                self.assertEqual(messages["rtcm_888_subtypes"], (
                    {} if subtype is None else {f"888.{subtype}": 2}
                ))
                self.assertIs(messages["has_ionosphere"], has_ionosphere)
                self.assertIs(messages["has_ephemeris"], category == "ephemeris")
                self.assertEqual(messages["stream_role"], "ssr_only" if category == "ssr" else "unknown")
                assert_matches_schema(self, report, schema)

    def test_rtcm_4074_summary_decodes_every_subtype(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        signal_frame = signal_info_body((
            (5, 1, 100, 200, True, ((1, 45, 15, 25), (3, 20, 0xFFFF, 0xFFFF))),
            (6, 1, 100, 200, False, ((1, 35, 30, 0),)),
        ))
        stream = b"".join([
            frame_4074(0x0FF, receiver_info_body()),
            frame_4074(0x0FF, receiver_info_body(quality=5, sat_num=20, hdop=100, diff_age=5)),
            frame_4074(0x0FF, receiver_info_body()[:100]),
            frame_4074(0x0FE, signal_frame),
            frame_4074(0x0FB, bytes(9)),
            frame_4074(0x0E6, hardware_status_body(
                agc=((0, 10), (0, 20)), noise=((0, 100), (3, 200)), antenna_fault=3, faults=(1, 0, 0, 2),
            )),
            frame_4074(0x0E4, pps_status_body(sync=2, time_err_ns=-15)),
            frame_4074(0x0E4, pps_status_body(sync=0, time_err_ns=30)),
            frame_4074(0x0E1, satellite_info_body(((1, 1, 0, 0, 0b0100001), (2, 1, 0, 0, 0b0000100)))),
            frame_4074(0x0E0, aid_info_body()),
            frame_4074(0x0E0, aid_info_body(time_flag=0, pos_flag=0, delta_time_ms=0xFFFF)),
            frame_4074(0x123, bytes(4)),
        ])
        report = self.analyze(stream)
        assert_matches_schema(self, report, schema)
        messages = report["messages"]
        self.assertEqual(messages["counts_by_type"], {"4074": 12})
        self.assertEqual(
            list(messages["rtcm_4074_subtypes"].items()),
            [("4074.0x0E0", 2), ("4074.0x0E1", 1), ("4074.0x0E4", 2), ("4074.0x0E6", 1),
             ("4074.0x0FB", 1), ("4074.0x0FE", 1), ("4074.0x0FF", 3), ("4074.0x123", 1)],
        )
        self.assertTrue(messages["has_ionosphere"])
        summary = report["rtcm_4074"]
        self.assertEqual(summary["subtypes"]["0x0FF"], {"name": "receiver_info", "frame_count": 3, "decoded_count": 2})
        self.assertEqual(summary["subtypes"]["0x0FE"], {"name": "signal_info", "frame_count": 1, "decoded_count": 1})
        self.assertEqual(summary["subtypes"]["0x123"], {"name": "unknown", "frame_count": 1, "decoded_count": 0})
        receiver = summary["receiver_info"]
        self.assertEqual(receiver["frame_count"], 2)
        self.assertEqual(receiver["quality_counts"], {"rtk_fixed": 1, "rtk_float": 1})
        self.assertEqual(receiver["fixed_rate_all_percent"], 50.0)
        self.assertEqual(receiver["sat_num_median"], 22.0)
        self.assertAlmostEqual(receiver["hdop_p95"], 0.9925)
        self.assertAlmostEqual(receiver["diff_age_p95_s"], 4.9)
        self.assertAlmostEqual(receiver["e_acc_p95_m"], 0.012)
        self.assertEqual(receiver["clk_err_median_ns"], -123.0)
        hardware = summary["hardware_status"]
        self.assertEqual(
            {key: hardware[key] for key in (
                "frame_count", "antenna_interference_count", "rtc_fault_count", "pps_fault_count",
                "imu_working_count",
            )},
            {"frame_count": 1, "antenna_interference_count": 1, "rtc_fault_count": 1,
             "pps_fault_count": 0, "imu_working_count": 1},
        )
        self.assertEqual(hardware["agc_bands_db"], {"L1": {"count": 2, "min": 6.0, "median": 9.0, "max": 12.0}})
        self.assertEqual(hardware["noise_signals"], {
            "L1": {"count": 1, "min": 100, "median": 100, "max": 100},
            "L5": {"count": 1, "min": 200, "median": 200, "max": 200},
        })
        signal = summary["signal_info"]
        self.assertEqual(
            {key: value for key, value in signal.items() if key != "pr_residual_p95_m"},
            {"frame_count": 1, "observation_count": 3, "in_use_observation_count": 2,
             "cn0_median_dbhz": 35.0, "low_cn0_ratio_pct": 33.33},
        )
        self.assertAlmostEqual(signal["pr_residual_p95_m"], 2.925)
        pps = summary["pps_status"]
        self.assertEqual((pps["frame_count"], pps["sync_counts"]), (2, {"0": 1, "2": 1}))
        self.assertAlmostEqual(pps["time_err_abs_p95_ns"], 29.25)
        self.assertEqual(summary["satellite_info"], {
            "frame_count": 1, "sat_record_count": 2, "unhealthy_count": 1,
            "ephemeris_source_counts": {"0": 1, "1": 1},
        })
        self.assertEqual(summary["aid_info"], {
            "frame_count": 2, "valid_time_aid_count": 1, "valid_pos_aid_count": 1, "delta_time_p95_ms": 40.0,
        })

    def test_rtcm_4074_subreports_are_null_without_decoded_frames(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for sub_id, key in ((0x0FF, "0x0FF"), (0x0FE, "0x0FE")):
            with self.subTest(sub_id=key):
                report = self.analyze(frame_4074(sub_id, bytes(3)))
                assert_matches_schema(self, report, schema)
                self.assertEqual(report["rtcm_4074"]["subtypes"][key]["decoded_count"], 0)
                self.assertEqual(
                    [report["rtcm_4074"][field] for field in (
                        "receiver_info", "hardware_status", "signal_info", "pps_status", "satellite_info", "aid_info",
                    )],
                    [None] * 6,
                )
                self.assertFalse(report["messages"]["has_ionosphere"])

    def test_rtcm_4074_signal_info_decoded_count_excludes_truncated_frames(self) -> None:
        signal_frame = signal_info_body(((1, 1, 100, 200, True, ((1, 40, 10, 5),)),))
        report = self.analyze(
            frame_4074(0x0FE, signal_frame) + frame_4074(0x0FE, signal_frame[:-2])
        )
        self.assertEqual(
            report["rtcm_4074"]["subtypes"]["0x0FE"],
            {"name": "signal_info", "frame_count": 2, "decoded_count": 1},
        )
        self.assertEqual(report["rtcm_4074"]["signal_info"]["frame_count"], 1)

    def test_rtcm_4074_receiver_info_quality_6_maps_to_dead_reckoning(self) -> None:
        report = self.analyze(frame_4074(0x0FF, receiver_info_body(quality=6)))
        self.assertEqual(report["rtcm_4074"]["receiver_info"]["quality_counts"], {"dead_reckoning": 1})

    def test_rtcm_4074_is_null_without_4074_frames(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        report = self.analyze(rtcm_888_frame(11))
        assert_matches_schema(self, report, schema)
        self.assertIsNone(report["rtcm_4074"])
        self.assertEqual(report["messages"]["rtcm_4074_subtypes"], {})

    def test_valid_stream_inventory_and_primary_timeline(self) -> None:
        stream = b"".join(
            [
                frame(message(1005, 301)),
                msm(1074, 1200),
                msm(1124, 1200),
                msm(1084, (2 << 27) | 55_000),
                msm(1084, (2 << 27) | 56_000),
                frame(message(1019)),
                frame(message(1042)),
                frame(message(9)),
            ]
        )
        report = self.analyze(stream)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["input"]["size_bytes"], len(stream))
        self.assertEqual(report["input"]["valid_frames"], 8)
        self.assertEqual(report["input"]["station_ids"], [24, 301])
        messages = report["messages"]
        counts = messages["counts_by_type"]
        self.assertEqual(
            counts,
            {"9": 1, "1005": 1, "1019": 1, "1042": 1, "1074": 1, "1084": 2, "1124": 1},
        )
        self.assertEqual(list(counts), sorted(counts, key=int))
        self.assertEqual(
            messages["counts_by_category"],
            {
                "station_arp": 1,
                "station_antenna": 0,
                "msm_obs": 4,
                "legacy_obs": 0,
                "ephemeris": 2,
                "ssr": 0,
                "other": 1,
            },
        )
        for flag in ("has_station_arp", "has_observations", "has_ephemeris"):
            self.assertTrue(messages[flag])
        timing = report["timing"]
        self.assertEqual(timing["time_scale"], "gnss_tow_ms")
        self.assertEqual(timing["unique_epochs"], 1)
        self.assertEqual(timing["start_ms"], 1200)
        self.assertEqual(timing["end_ms"], 1200)
        self.assertEqual(timing["duplicate_epochs"], 0)
        self.assertEqual(timing["repeated_same_msg_epochs"], 0)
        self.assertEqual(timing["interval_source"], "unavailable")

    def test_station_arp_1005_returns_wgs84_coordinates(self) -> None:
        station = self.analyze(arp(301, ARP_ECEF))["station_arp"]
        self.assertEqual(
            station,
            {
                "message_type": 1005,
                "station_id": 301,
                "ecef_m": {"x": -2731258.1512, "y": -4287216.5273, "z": 3839559.0636},
                "lla": {"latitude_deg": 37.25, "longitude_deg": -122.5, "altitude_m": 73.125},
                "antenna_height_m": None,
                "frame_count": 1,
                "position_changed": False,
            },
        )

    def test_mixed_stream_hint_uses_arp_ownership_or_coexisting_msm4_and_msm7(self) -> None:
        for kinds_and_stations, expected in (
            ((), False),
            (((1074, 2), (1095, 2)), False),
            (((1075, 2), (1127, 2)), False),
            (((1074, 2), (1127, 2)), True),
            (((1005, 100), (1074, 100), (1005, 101), (1074, 101)), False),
            (((1005, 100), (1077, 100), (1077, 0)), True),
            (((1074, 2), (1074, 10)), False),
            (((1074, 2), (1237, 2)), False),
        ):
            with self.subTest(messages=kinds_and_stations):
                stream = b"".join(frame(message(kind, station)) for kind, station in kinds_and_stations)
                self.assertIs(self.analyze(stream)["messages"]["mixed_stream_hint"], expected)

    def test_msm_coverage_is_grouped_by_numeric_station_id_and_constellation(self) -> None:
        report = self.analyze(
            msm(1127, 2000, station_id=10, satellite_mask=0b11)
            + msm(1074, 1000, station_id=10, satellite_mask=0b1)
            + msm(1124, 1000, station_id=10, satellite_mask=0b111)
            + msm(1084, 1000, station_id=2)
            + arp(10, ARP_ECEF, antenna_height=5)
            + arp(3, ARP_ECEF)
            + frame(message(1077)[:2])
        )
        stations = report["msm_by_station"]
        self.assertEqual(list(stations), ["2", "10"])
        self.assertEqual(list(stations["10"]["constellations"]), ["GPS", "BDS"])
        self.assertEqual(stations["10"], {
            "has_station_arp": True, "frame_count": 3, "msm_types": [1074, 1124, 1127],
            "constellations": {
                "GPS": {"frame_count": 1, "msm_types": [1074], "max_satellites": 1, "mean_satellites": 1.0},
                "BDS": {"frame_count": 2, "msm_types": [1124, 1127], "max_satellites": 3, "mean_satellites": 2.5},
            },
            "signals": {},
        })
        self.assertEqual(stations["2"], {
            "has_station_arp": False, "frame_count": 1, "msm_types": [1084],
            "constellations": {
                "GLONASS": {"frame_count": 1, "msm_types": [1084], "max_satellites": None, "mean_satellites": None},
            },
            "signals": {},
        })

    def test_msm5_to_msm7_decode_sparse_cell_cn0_and_skip_invalid_payload_lengths(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        for kind in (1125, 1126, 1127):
            with self.subTest(message_type=kind):
                raw_per_dbhz = 16 if kind % 10 >= 6 else 1
                lower = 29.25 if raw_per_dbhz == 16 else 29.0
                signals = (2, 3, 21)
                first = msm_cn0_payload(kind, 0, signals, "101110", (
                    int(lower * raw_per_dbhz), 44 * raw_per_dbhz, 30 * raw_per_dbhz, 0,
                ))
                second = msm_cn0_payload(kind, 0, signals, "010000", (31 * raw_per_dbhz,))
                report = self.analyze(b"".join(frame(payload) for payload in (
                    first, second, first + b"\0", first[:-1],
                )))
                station = report["msm_by_station"]["0"]
                self.assertEqual(station["frame_count"], 4)
                cn0 = station["signals"]
                self.assertEqual(list(cn0), ["BDS:B1I", "BDS:B1I_2Q", "BDS:sig21"])
                self.assertEqual(cn0["BDS:B1I"], {
                    "signal_id": 2, "observation_count": 2, "cn0_min_dbhz": lower,
                    "cn0_median_dbhz": round((lower + 30) / 2, 2),
                    "cn0_mean_dbhz": round((lower + 30) / 2, 2), "cn0_max_dbhz": 30.0,
                    "low_cn0_ratio_pct": 50.0,
                })
                self.assertEqual(cn0["BDS:B1I_2Q"]["observation_count"], 1)
                self.assertEqual(cn0["BDS:B1I_2Q"]["cn0_median_dbhz"], 31.0)
                self.assertEqual(cn0["BDS:sig21"]["cn0_median_dbhz"], 44.0)
                assert_matches_schema(self, report, schema)

    def test_msm4_base_corrections_are_excluded_from_signal_cn0(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        report = self.analyze(b"".join(frame(payload) for payload in (
            msm_cn0_payload(1124, 29, (2, 22), "1100", (45, 49)),
            msm_cn0_payload(1074, 29, (2,), "10", (42,)),
        )))
        station = report["msm_by_station"]["29"]
        self.assertEqual(station["frame_count"], 2)
        self.assertEqual(station["msm_types"], [1074, 1124])
        self.assertEqual(station["signals"], {})
        assert_matches_schema(self, report, schema)

    def test_station_cn0_combines_msm5_to_msm7_and_orders_signals_by_constellation(self) -> None:
        report = self.analyze(b"".join(frame(payload) for payload in (
            msm_cn0_payload(1127, 1, (22, 25, 30, 32), "11111000", (480, 499, 485, 600, 520)),
            msm_cn0_payload(1125, 1, (22,), "10", (41,)),
            msm_cn0_payload(1124, 1, (22,), "10", (15,)),
            msm_cn0_payload(1075, 1, (2,), "10", (42,)),
            msm_cn0_payload(1124, 29, (22,), "10", (49,)),
        )))
        cn0 = report["msm_by_station"]["1"]["signals"]
        self.assertEqual(list(cn0), ["GPS:L1_CA", "BDS:B2a", "BDS:B2b", "BDS:B1C", "BDS:B1C_1X"])
        self.assertEqual(cn0["BDS:B2a"], {
            "signal_id": 22, "observation_count": 3, "cn0_min_dbhz": 30.0,
            "cn0_median_dbhz": 32.5, "cn0_mean_dbhz": 34.5, "cn0_max_dbhz": 41.0,
            "low_cn0_ratio_pct": 0.0,
        })
        self.assertEqual(cn0["BDS:B2b"]["cn0_median_dbhz"], 31.19)
        self.assertEqual(cn0["BDS:B1C"]["cn0_median_dbhz"], 30.31)
        self.assertEqual(report["msm_by_station"]["29"]["signals"], {})

    def test_ecef_to_lla_handles_poles_and_ellipsoid_origin(self) -> None:
        for coordinates, expected in (
            ((0, 0, 6356752.314245179), (90, 0, 0)),
            ((0, 0, -6356752.314245179 - 10), (-90, 0, 10)),
            ((0, 0, 0), (0, 0, -6378137)),
        ):
            with self.subTest(coordinates=coordinates):
                latitude, longitude, height = ecef_to_lla(*coordinates)
                self.assertEqual((latitude, longitude), expected[:2])
                self.assertAlmostEqual(height, expected[2], delta=0.0001)

    def test_station_arp_1006_returns_unsigned_antenna_height(self) -> None:
        x, y, z = ARP_ECEF
        station = self.analyze(arp(4095, (x, y, -z), antenna_height=65_535))["station_arp"]
        self.assertEqual(station["message_type"], 1006)
        self.assertEqual(station["station_id"], 4095)
        self.assertEqual(station["ecef_m"]["z"], -3839559.0636)
        self.assertEqual(station["lla"]["latitude_deg"], -37.25)
        self.assertEqual(station["lla"]["altitude_m"], 73.125)
        self.assertEqual(station["antenna_height_m"], 6.5535)

    def test_station_arp_position_change_is_relative_to_first_frame(self) -> None:
        x, y, z = ARP_ECEF
        for dx, dy, changed in ((0, 0, False), (6, 8, False), (11, 0, True), (8, 8, True)):
            with self.subTest(dx=dx, dy=dy):
                stream = (
                    arp(301, ARP_ECEF, antenna_height=1)
                    + arp(302, (x + dx, y + dy, z), antenna_height=2)
                    + arp(303, ARP_ECEF)
                    + frame(message(1006, 304))
                )
                station = self.analyze(stream)["station_arp"]
                self.assertEqual(station["frame_count"], 3)
                self.assertIs(station["position_changed"], changed)
                self.assertEqual(station["message_type"], 1005)
                self.assertEqual(station["station_id"], 303)
                self.assertIsNone(station["antenna_height_m"])
                self.assertEqual(station["ecef_m"]["x"], -2731258.1512)

    def test_short_station_arp_payloads_are_inventoried_but_not_decoded(self) -> None:
        for message_type, payload_len in ((1005, 18), (1006, 18), (1006, 20)):
            with self.subTest(message_type=message_type, payload_len=payload_len):
                report = self.analyze(frame(message(message_type, 11) + bytes(payload_len - 3)))
                self.assertEqual(report["messages"]["counts_by_type"], {str(message_type): 1})
                self.assertEqual(report["messages"]["counts_by_category"]["station_arp"], 1)
                self.assertEqual(report["input"]["station_ids"], [11])
                self.assertIsNone(report["station_arp"])

    def test_msm_constellation_coverage_includes_only_observed_types_and_masks(self) -> None:
        report = self.analyze(
            msm(1084, (1 << 27) | 1000)
            + msm(1137, 1000)
            + msm(1101, 2000)
            + msm(1114, 3000)
            + msm(1097, 1000, satellite_mask=(1 << 64) - 1)
            + frame(message(1127))
            + msm(1077, 1000, satellite_mask=(1 << 63) | 1, payload_length=18)
            + msm(1074, 1000, satellite_mask=0b1011)
            + msm(1077, 0, satellite_mask=0)
            + msm(1077, 2000, satellite_mask=0b111111, payload_length=17)
            + frame(message(1071))
            + frame(message(1070))
        )
        coverage = report["msm_constellations"]
        self.assertEqual(list(coverage), ["GPS", "BDS", "Galileo", "QZSS", "SBAS", "NavIC", "GLONASS"])
        self.assertEqual(sum(stats["frame_count"] for stats in coverage.values()), 11)
        self.assertEqual(
            coverage["GPS"],
            {
                "frame_count": 5,
                "unique_epochs": 2,
                "msm_types": [1071, 1074, 1077],
                "max_satellites": 3,
                "mean_satellites": 1.67,
            },
        )
        self.assertEqual(
            coverage["BDS"],
            {
                "frame_count": 1,
                "unique_epochs": 0,
                "msm_types": [1127],
                "max_satellites": None,
                "mean_satellites": None,
            },
        )
        self.assertEqual(coverage["Galileo"]["max_satellites"], 64)
        self.assertEqual(coverage["Galileo"]["mean_satellites"], 64.0)
        self.assertEqual(coverage["GLONASS"]["unique_epochs"], 1)
        self.assertEqual(self.analyze(frame(message(1001)))["msm_constellations"], {})

    def test_type_range_edges_and_legacy_observations(self) -> None:
        message_types = (
            1001, 1004, 1007, 1008, 1009, 1012, 1020, 1033, 1043, 1044, 1045, 1046,
            1057, 1068, 1070, 1087, 1091, 1107, 1117, 1128, 1240, 1270, 1271, 4095,
        )
        report = self.analyze(b"".join(frame(message(kind, 17)) for kind in message_types))
        self.assertEqual(
            report["messages"]["counts_by_category"],
            {
                "station_arp": 0,
                "station_antenna": 3,
                "msm_obs": 4,
                "legacy_obs": 4,
                "ephemeris": 5,
                "ssr": 4,
                "other": 4,
            },
        )
        self.assertEqual(report["input"]["station_ids"], [17])
        self.assertEqual(report["timing"]["time_scale"], "unavailable")
        legacy = self.analyze(frame(message(1009, 17)))
        self.assertTrue(legacy["messages"]["has_observations"])
        self.assertEqual(legacy["input"]["station_ids"], [])

    def test_ssr_message_categories_and_stream_roles(self) -> None:
        for message_types, ssr_count, role in (
            ((888,), 1, "ssr_only"),
            ((4001,), 1, "ssr_only"),
            ((1260,), 1, "ssr_only"),
            ((1127, 1019, 888, 1260, 4001), 3, "rover_or_mixed"),
            ((1006, 1127, 888), 1, "base_correction"),
            ((1019, 9), 0, "unknown"),
        ):
            with self.subTest(message_types=message_types):
                stream = b"".join(frame(message(kind)) for kind in message_types)
                messages = self.analyze(stream)["messages"]
                self.assertEqual(messages["counts_by_category"]["ssr"], ssr_count)
                self.assertEqual(messages["stream_role"], role)

    def test_recovers_valid_frame_inside_crc_failure_and_after_garbage(self) -> None:
        inner = frame(message(1005, 99))
        rejected = corrupt_crc(frame(b"X" + inner))
        garbage = b"\xa0noise" + frame(message(1020), reserved_bits=1)
        later = frame(message(1019))
        truncated = frame(message(1006, 42))[:-2]
        stream = rejected + garbage + later + truncated
        report = self.analyze(stream)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["input"]["valid_frames"], 2)
        self.assertEqual(report["input"]["crc_failures"], 1)
        self.assertEqual(report["input"]["truncated_frames"], 1)
        self.assertEqual(
            report["input"]["skipped_bytes"], len(stream) - len(inner) - len(later)
        )
        self.assertEqual(report["input"]["station_ids"], [99])
        self.assertEqual(report["messages"]["counts_by_type"], {"1005": 1, "1019": 1})

    def test_partial_header_and_oversized_tail_candidate(self) -> None:
        for tail in (b"\xd3", b"\xd3\x01"):
            with self.subTest(tail=tail):
                report = self.analyze(tail)
                self.assertEqual(report["status"], "no_rtcm_found")
                self.assertEqual(report["input"]["truncated_frames"], 1)
                self.assertEqual(report["input"]["skipped_bytes"], len(tail))
        report = self.analyze(b"\xd3\x03\xff" + frame(message(1005, 2)))
        self.assertEqual(report["input"]["valid_frames"], 1)
        self.assertEqual(report["input"]["truncated_frames"], 1)
        self.assertEqual(report["input"]["skipped_bytes"], 3)

    def test_maximum_payload_crossing_chunk_boundary_and_short_frames(self) -> None:
        prefix = b"X" * 65_535
        long_frame = frame(message(1006, 4095) + b"\0" * 1020)
        report = self.analyze(prefix + long_frame + frame(b"") + frame(b"\xff"))
        self.assertEqual(report["input"]["valid_frames"], 3)
        self.assertEqual(report["input"]["skipped_bytes"], len(prefix))
        self.assertEqual(report["input"]["truncated_frames"], 0)
        self.assertEqual(report["input"]["station_ids"], [4095])
        self.assertEqual(report["messages"]["counts_by_type"], {"1006": 1})

    def test_inferred_gap_across_week_rollover(self) -> None:
        epochs = (604_788_000, 604_789_000, 604_790_000, 0, 1000)
        report = self.analyze(b"".join(msm(1074, epoch) for epoch in epochs))
        timing = report["timing"]
        self.assertEqual(timing["interval_s"], 1.0)
        self.assertEqual(timing["interval_source"], "inferred")
        self.assertEqual(timing["rollovers"], 1)
        self.assertEqual(timing["out_of_order_epochs"], 0)
        self.assertEqual(timing["end_ms"], 604_801_000)
        self.assertEqual(timing["duration_s"], 13.0)
        self.assertEqual(
            report["gaps"],
            [
                {
                    "start_ms": 604_790_000,
                    "end_ms": 604_800_000,
                    "duration_s": 10.0,
                    "missing_epochs_estimate": 9,
                }
            ],
        )

    def test_empty_zero_epoch_frames_count_as_messages_but_not_as_timing(self) -> None:
        start_ms = 299_413_410
        for payload_length in (18, 22):
            with self.subTest(payload_length=payload_length):
                empty = msm(1077, 0, satellite_mask=0, payload_length=payload_length)
                report = self.analyze(
                    empty * 2
                    + msm(1077, start_ms, satellite_mask=1)
                    + msm(1077, start_ms + 1000, satellite_mask=1),
                    expected_interval=1.0,
                )
                self.assertEqual(report["input"]["valid_frames"], 4)
                self.assertEqual(report["messages"]["counts_by_type"], {"1077": 4})
                self.assertEqual(report["messages"]["counts_by_category"]["msm_obs"], 4)
                timing = report["timing"]
                self.assertEqual(
                    (timing["start_ms"], timing["repeated_same_msg_epochs"], report["gaps"]),
                    (start_ms, 0, []),
                )

    def test_zero_epoch_with_satellites_is_included_at_week_rollover(self) -> None:
        for satellite_mask in (1, 1 << 63):
            with self.subTest(satellite_mask=satellite_mask):
                report = self.analyze(
                    msm(1077, 604_799_000, satellite_mask=satellite_mask)
                    + msm(1077, 0, satellite_mask=satellite_mask)
                    + msm(1077, 1000, satellite_mask=satellite_mask),
                    expected_interval=1.0,
                )
                timing = report["timing"]
                self.assertEqual(timing["unique_epochs"], 3)
                self.assertEqual(timing["rollovers"], 1)
                self.assertEqual(timing["end_ms"], 604_801_000)
                self.assertEqual(report["gaps"], [])

    def test_explicit_interval_and_strict_gap_threshold(self) -> None:
        for interval, factor, threshold_ms in ((0.1, 1.1, 150), (0.7, 1.5, 1050)):
            with self.subTest(interval=interval, factor=factor):
                epochs = (0, threshold_ms, 2 * threshold_ms + 1)
                report = self.analyze(
                    b"".join(msm(1074, epoch) for epoch in epochs),
                    expected_interval=interval,
                    gap_factor=factor,
                )
                self.assertEqual(report["timing"]["interval_source"], "explicit")
                self.assertEqual(report["timing"]["interval_s"], interval)
                self.assertEqual(report["timing"]["gap_threshold_factor"], factor)
                self.assertEqual(len(report["gaps"]), 1)
                self.assertEqual(report["gaps"][0]["start_ms"], threshold_ms)

    def test_same_message_repeats_and_revisited_out_of_order_epochs(self) -> None:
        arrivals = (
            (1074, 1000), (1074, 1000), (1124, 1000), (1074, 3000),
            (1074, 2000), (1124, 2000), (1074, 1000), (1074, 4000),
        )
        report = self.analyze(b"".join(msm(kind, epoch) for kind, epoch in arrivals))
        timing = report["timing"]
        self.assertEqual(timing["unique_epochs"], 4)
        self.assertEqual(timing["duplicate_epochs"], 1)
        self.assertEqual(timing["repeated_same_msg_epochs"], 1)
        self.assertEqual(timing["out_of_order_epochs"], 2)
        self.assertEqual(timing["interval_s"], 1.0)
        self.assertEqual(report["gaps"], [])

    def test_multiconstellation_timing_uses_gps_only_for_coverage_and_gaps(self) -> None:
        for bds_epoch, out_of_order in ((102_000, 0), (100_000, 1)):
            with self.subTest(bds_epoch=bds_epoch):
                stream = (
                    msm(1077, 114_000) + msm(1127, 100_000) + msm(1087, (2 << 27) | 55_000)
                    + msm(1077, 115_000) + msm(1127, 101_000) + msm(1087, (2 << 27) | 56_000)
                    + msm(1127, bds_epoch) + msm(1077, 119_000)
                )
                report = self.analyze(stream, expected_interval=1.0)
                timing = report["timing"]
                self.assertEqual(timing["out_of_order_epochs"], out_of_order)
                self.assertEqual(timing["unique_epochs"], 3)
                self.assertEqual(timing["start_ms"], 114_000)
                self.assertEqual(timing["end_ms"], 119_000)
                self.assertEqual(timing["duration_s"], 5.0)
                self.assertEqual(report["gaps"], [{
                    "start_ms": 115_000, "end_ms": 119_000, "duration_s": 4.0,
                    "missing_epochs_estimate": 3,
                }])

    def test_primary_timeline_follows_constellation_preference(self) -> None:
        epochs = (
            (1127, 1000), (1097, 2000), (1117, 3000), (1107, 4000), (1137, 5000),
            (1087, (2 << 27) | 6000),
        )
        for index, (primary_type, _) in enumerate(epochs):
            with self.subTest(primary_type=primary_type):
                stream = b"".join(msm(kind, epoch) for kind, epoch in reversed(epochs[index:]))
                timing = self.analyze(stream)["timing"]
                self.assertEqual(timing["unique_epochs"], 1)
                self.assertEqual(timing["start_ms"], (index + 1) * 1000)
                self.assertEqual(timing["out_of_order_epochs"], 0)

    def test_msm_multipart_frames_are_not_same_type_repeats(self) -> None:
        gps_frame = msm(1077, 115_000)
        bds_start = msm(1127, 101_000, more_messages=True)
        bds_end = msm(1127, 101_000)
        bds_other_type = msm(1124, 101_000)
        for bds_frames, repeats in (
            ((bds_start, bds_end), 0),
            ((bds_start, bds_other_type, bds_start, bds_end), 0),
            ((bds_end, bds_other_type, bds_end), 1),
            ((bds_start, bds_end, bds_start, bds_end), 1),
        ):
            with self.subTest(bds_frames=bds_frames):
                report = self.analyze(gps_frame + b"".join(bds_frames))
                self.assertEqual(report["timing"]["repeated_same_msg_epochs"], repeats)

    def test_late_epoch_from_before_week_rollover(self) -> None:
        epochs = (604_799_000, 0, 604_799_000, 1000)
        report = self.analyze(b"".join(msm(1074, epoch) for epoch in epochs))
        timing = report["timing"]
        self.assertEqual(timing["unique_epochs"], 3)
        self.assertEqual(timing["rollovers"], 1)
        self.assertEqual(timing["duplicate_epochs"], 1)
        self.assertEqual(timing["out_of_order_epochs"], 1)
        self.assertEqual(report["gaps"], [])

    def test_glonass_fallback_uses_day_of_week_and_valid_epoch_fields(self) -> None:
        report = self.analyze(
            msm(1074, 604_800_000)
            + msm(1084, (6 << 27) | 86_399_000)
            + msm(1084, 0)
            + msm(1084, 1000)
            + msm(1084, (1 << 27) | 1000)
            + msm(1084, 7 << 27)
            + msm(1084, 86_400_000)
        )
        timing = report["timing"]
        self.assertEqual(report["input"]["valid_frames"], 7)
        self.assertEqual(timing["time_scale"], "glonass_tod_ms")
        self.assertEqual(timing["unique_epochs"], 4)
        self.assertEqual(timing["start_ms"], 86_399_000)
        self.assertEqual(timing["end_ms"], 172_801_000)
        self.assertEqual(timing["rollovers"], 2)
        self.assertEqual(timing["interval_s"], 1.0)
        self.assertEqual(report["gaps"][0]["duration_s"], 86_400.0)

    def test_empty_and_crc_only_reports(self) -> None:
        empty = self.analyze(b"")
        self.assertEqual(empty["status"], "no_rtcm_found")
        self.assertEqual(empty["input"]["size_bytes"], 0)
        self.assertEqual(empty["timing"]["time_scale"], "unavailable")
        self.assertIsNone(empty["timing"]["start_ms"])
        self.assertIsNone(empty["timing"]["end_ms"])
        self.assertIsNone(empty["timing"]["interval_s"])
        self.assertEqual(empty["gaps"], [])
        bad_frame = corrupt_crc(frame(message(1005, 33)))
        bad = self.analyze(bad_frame)
        self.assertEqual(bad["status"], "crc_only_failures")
        self.assertEqual(bad["input"]["valid_frames"], 0)
        self.assertEqual(bad["input"]["crc_failures"], 1)
        self.assertEqual(bad["input"]["skipped_bytes"], len(bad_frame))
        self.assertEqual(bad["input"]["station_ids"], [])
        self.assertFalse(bad["messages"]["has_station_arp"])

    def test_invalid_timing_options_fail(self) -> None:
        for option in ("expected_interval", "gap_factor"):
            for value in (0, -1, float("inf"), float("nan")):
                with self.subTest(option=option, value=value):
                    with self.assertRaisesRegex(ValueError, option):
                        self.analyze(b"", **{option: value})

    def assert_matches_object_schema(self, payload: dict, schema: dict) -> None:
        self.assertEqual(set(payload), set(schema["required"]))
        if schema["additionalProperties"] is False:
            self.assertEqual(set(payload), set(schema["properties"]))

    def test_report_matches_schema_contract(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        properties = schema["properties"]
        gapped = self.analyze(msm(1074, 0) + msm(1074, 10_000), expected_interval=1.0)
        samples = [
            self.analyze(b""),
            self.analyze(corrupt_crc(msm(1074, 1000))),
            gapped,
            self.analyze(msm(1084, 0) + msm(1084, 1000)),
            self.analyze(arp(301, ARP_ECEF)),
            self.analyze(frame(message(1260))),
        ]
        self.assertTrue(gapped["gaps"])
        self.assertEqual(
            {report["status"] for report in samples}, set(properties["status"]["enum"])
        )
        timing_properties = properties["timing"]["properties"]
        for field in ("time_scale", "interval_source"):
            self.assertEqual(
                {report["timing"][field] for report in samples},
                set(timing_properties[field]["enum"]),
            )
        message_schema = properties["messages"]["properties"]
        self.assertEqual(
            {report["messages"]["stream_role"] for report in samples},
            set(message_schema["stream_role"]["enum"]),
        )
        for report in samples:
            with self.subTest(status=report["status"], scale=report["timing"]["time_scale"]):
                self.assertEqual(json.loads(json.dumps(report, allow_nan=False)), report)
                self.assertEqual(report["schema_version"], properties["schema_version"]["const"])
                self.assert_matches_object_schema(report, schema)
                for section in ("input", "messages", "timing"):
                    self.assert_matches_object_schema(report[section], properties[section])
                station = report["station_arp"]
                if station is not None:
                    station_schema = properties["station_arp"]
                    self.assert_matches_object_schema(station, station_schema)
                    for section in ("ecef_m", "lla"):
                        self.assert_matches_object_schema(
                            station[section], station_schema["properties"][section]
                        )
                coverage_schema = properties["msm_constellations"]
                for constellation, coverage in report["msm_constellations"].items():
                    self.assertIn(constellation, coverage_schema["propertyNames"]["enum"])
                    self.assert_matches_object_schema(coverage, coverage_schema["additionalProperties"])
                self.assert_matches_object_schema(
                    report["messages"]["counts_by_category"],
                    message_schema["counts_by_category"],
                )
                for kind in report["messages"]["counts_by_type"]:
                    self.assertRegex(kind, message_schema["counts_by_type"]["propertyNames"]["pattern"])
                for gap in report["gaps"]:
                    self.assert_matches_object_schema(gap, properties["gaps"]["items"])
                self.assertGreaterEqual(len(report["limitations"]), properties["limitations"]["minItems"])
                self.assertTrue(all(isinstance(item, str) for item in report["limitations"]))


if __name__ == "__main__":
    unittest.main()
