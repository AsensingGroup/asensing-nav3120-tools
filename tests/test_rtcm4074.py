"""Unit tests for the RTCM 4074 extended protocol decoders."""

from __future__ import annotations

import struct
import unittest

from fae.protocols.rtcm import (
    RTCM_4074_MESSAGE_TYPE,
    RTCM_4074_SUBTYPE_NAMES,
    decode_rtcm_4074_aid_info,
    decode_rtcm_4074_hardware_status,
    decode_rtcm_4074_ionosphere_info,
    decode_rtcm_4074_payload,
    decode_rtcm_4074_pps_status,
    decode_rtcm_4074_receiver_info,
    decode_rtcm_4074_satellite_info,
    decode_rtcm_4074_signal_info,
    decode_rtcm_4074_tgd_isc_info,
    rtcm_4074_subtype,
    rtcm_payloads,
)
from tests.test_rtcm import (
    aid_info_body,
    frame_4074,
    hardware_status_body,
    message,
    payload_4074,
    pps_status_body,
    receiver_info_body,
    satellite_info_body,
    signal_info_body,
)

DECODERS = {
    0x0FF: decode_rtcm_4074_receiver_info,
    0x0FE: decode_rtcm_4074_signal_info,
    0x0FD: decode_rtcm_4074_tgd_isc_info,
    0x0FB: decode_rtcm_4074_ionosphere_info,
    0x0E6: decode_rtcm_4074_hardware_status,
    0x0E4: decode_rtcm_4074_pps_status,
    0x0E1: decode_rtcm_4074_satellite_info,
    0x0E0: decode_rtcm_4074_aid_info,
}


def tgd_isc_body(system: int, satellites: tuple[tuple[int, int, int, int, int, int], ...]) -> bytes:
    """Encode 0x0FD; satellites are (svid, toe_raw, tgd1, isc1, tgd2, isc2)."""
    bits = f"{system:08b}{len(satellites):08b}"
    for svid, toe_raw, *terms in satellites:
        bits += f"{svid:08b}{toe_raw:017b}" + "".join(f"{term & 0xFFFF:016b}" for term in terms)
    bits += "0" * (-len(bits) % 8)
    return int(bits, 2).to_bytes(len(bits) // 8, "big")


class SubtypeHeaderTest(unittest.TestCase):
    def test_subtype_names_and_header(self) -> None:
        self.assertEqual(RTCM_4074_MESSAGE_TYPE, 4074)
        self.assertEqual(len(RTCM_4074_SUBTYPE_NAMES), 8)
        for sub_id in RTCM_4074_SUBTYPE_NAMES:
            with self.subTest(sub_id=sub_id):
                self.assertEqual(rtcm_4074_subtype(payload_4074(sub_id, b"")), sub_id)
        self.assertEqual(rtcm_4074_subtype(payload_4074(0xABC, b"")), 0xABC)

    def test_subtype_rejects_short_or_other_messages(self) -> None:
        self.assertIsNone(rtcm_4074_subtype(b""))
        self.assertIsNone(rtcm_4074_subtype(payload_4074(0x0FF, b"")[:2]))
        self.assertIsNone(rtcm_4074_subtype(message(1005, 0x0FF)))

    def test_decoders_reject_wrong_message_type_and_sub_id(self) -> None:
        bodies = {
            0x0FF: receiver_info_body(),
            0x0FE: signal_info_body(()),
            0x0FD: tgd_isc_body(1, ()),
            0x0FB: bytes(9),
            0x0E6: hardware_status_body(),
            0x0E4: pps_status_body(),
            0x0E1: satellite_info_body(()),
            0x0E0: aid_info_body(),
        }
        for sub_id, decoder in DECODERS.items():
            with self.subTest(sub_id=sub_id):
                self.assertIsNotNone(decoder(payload_4074(sub_id, bodies[sub_id])))
                self.assertIsNone(decoder(message(1005, sub_id) + bodies[sub_id]))
                other_sub_id = 0x0E1 if sub_id != 0x0E1 else 0x0E0
                self.assertIsNone(decoder(payload_4074(other_sub_id, bodies[sub_id])))
                self.assertIsNone(decoder(b""))

    def test_dispatcher_selects_decoder_by_sub_id(self) -> None:
        self.assertEqual(
            decode_rtcm_4074_payload(payload_4074(0x0E4, pps_status_body())),
            decode_rtcm_4074_pps_status(payload_4074(0x0E4, pps_status_body())),
        )
        self.assertIsNone(decode_rtcm_4074_payload(payload_4074(0x123, bytes(200))))
        self.assertIsNone(decode_rtcm_4074_payload(message(1005, 0)))
        self.assertIsNone(decode_rtcm_4074_payload(payload_4074(0x0FF, b"\x00")))

    def test_decoders_work_on_crc_verified_frames(self) -> None:
        encoded = frame_4074(0x0FF, receiver_info_body())
        payload = next(rtcm_payloads([encoded[:7], encoded[7:]]))
        self.assertEqual(decode_rtcm_4074_receiver_info(payload).sat_num, 24)


class ReceiverInfoTest(unittest.TestCase):
    def test_normal_values(self) -> None:
        rec = decode_rtcm_4074_receiver_info(payload_4074(0x0FF, receiver_info_body()))
        self.assertEqual((rec.version, rec.week, rec.tow_ms, rec.sat_num), (1, 2300, 345_678_000, 24))
        self.assertEqual((rec.lon_deg, rec.lat_deg), (121.5, 31.25))
        self.assertAlmostEqual(rec.hae_m, 50.25)
        self.assertAlmostEqual(rec.hmsl_m, 12.0)
        self.assertAlmostEqual(rec.ecef_x_m, -2_848_000.0)
        self.assertAlmostEqual(rec.ecef_y_m, 4_650_000.0)
        self.assertAlmostEqual(rec.ecef_z_m, 3_285_000.0)
        self.assertEqual(rec.quality, 4)
        self.assertAlmostEqual(rec.vel_u_mps, -0.05)
        self.assertAlmostEqual(rec.speed_mps, 0.223)
        self.assertAlmostEqual(rec.heading_deg, 123.45)
        self.assertEqual((rec.hdop, rec.vdop, rec.pdop, rec.gdop, rec.tdop), (0.85, 1.2, 1.5, 1.8, 0.9))
        self.assertAlmostEqual(rec.e_acc_m, 0.012)
        self.assertAlmostEqual(rec.u_acc_m, 0.030)
        self.assertEqual(rec.t_acc_ns, 40)
        self.assertAlmostEqual(rec.z_acc_m, 0.022)
        self.assertAlmostEqual(rec.vel_u_acc_mps, 0.007)
        self.assertEqual(rec.clk_err_ns, -123)
        self.assertAlmostEqual(rec.clk_drift_hz, 2.5)
        self.assertEqual(
            (rec.utc_year, rec.utc_month, rec.utc_day, rec.utc_hour, rec.utc_minute, rec.utc_ms),
            (2026, 12, 16, 2, 30, 45_500),
        )
        self.assertEqual((rec.station_id, rec.diff_age_s), (7, 3))
        self.assertAlmostEqual(rec.heading_acc_deg, 1.5)

    def test_negative_coordinates_and_exact_minimum_length(self) -> None:
        body = receiver_info_body(lon=-round(70.25 * 2**32), lat=-round(33.5 * 2**32), hae=-1500)
        rec = decode_rtcm_4074_receiver_info(payload_4074(0x0FF, body))
        self.assertEqual((rec.lon_deg, rec.lat_deg), (-70.25, -33.5))
        self.assertAlmostEqual(rec.hae_m, -1.5)
        self.assertEqual(len(body), 160)

    def test_sentinel_values_decode_to_none(self) -> None:
        sentinels = {
            "week": (0xFFFF, "week"), "tow_ms": (0xFFFFFFFF, "tow_ms"), "sat_num": (0xFF, "sat_num"),
            "lon": (-(2**63), "lon_deg"), "lat": (-(2**63), "lat_deg"),
            "hae": (-(2**31), "hae_m"), "hmsl": (-(2**31), "hmsl_m"),
            "ecef_x": (-(2**63), "ecef_x_m"), "ecef_y": (-(2**63), "ecef_y_m"),
            "ecef_z": (-(2**63), "ecef_z_m"),
            "vel_e": (-(2**31), "vel_e_mps"), "vel_n": (-(2**31), "vel_n_mps"),
            "vel_u": (-(2**31), "vel_u_mps"), "speed": (-(2**31), "speed_mps"),
            "heading": (0xFFFF, "heading_deg"), "hdop": (0xFFFF, "hdop"), "vdop": (0xFFFF, "vdop"),
            "pdop": (0xFFFF, "pdop"), "gdop": (0xFFFF, "gdop"), "tdop": (0xFFFF, "tdop"),
            "e_acc": (0xFFFFFFFF, "e_acc_m"), "n_acc": (0xFFFFFFFF, "n_acc_m"),
            "u_acc": (0xFFFFFFFF, "u_acc_m"), "t_acc": (0xFFFFFFFF, "t_acc_ns"),
            "x_acc": (0xFFFFFFFF, "x_acc_m"), "y_acc": (0xFFFFFFFF, "y_acc_m"),
            "z_acc": (0xFFFFFFFF, "z_acc_m"), "vel_e_acc": (0xFFFFFFFF, "vel_e_acc_mps"),
            "vel_n_acc": (0xFFFFFFFF, "vel_n_acc_mps"), "vel_u_acc": (0xFFFFFFFF, "vel_u_acc_mps"),
            "clk_err": (-(2**31), "clk_err_ns"), "clk_drift": (-(2**31), "clk_drift_hz"),
            "utc_year": (0xFFFF, "utc_year"), "utc_month": (0xFF, "utc_month"),
            "utc_day": (0xFF, "utc_day"), "utc_hour": (0xFF, "utc_hour"),
            "utc_minute": (0xFF, "utc_minute"), "utc_ms": (0xFFFF, "utc_ms"),
            "station_id": (0xFFFF, "station_id"), "diff_age": (0xFF, "diff_age_s"),
            "heading_acc": (0xFFFF, "heading_acc_deg"),
        }
        for name, (raw, attribute) in sentinels.items():
            with self.subTest(field=name):
                rec = decode_rtcm_4074_receiver_info(
                    payload_4074(0x0FF, receiver_info_body(**{name: raw}))
                )
                self.assertIsNone(getattr(rec, attribute))
                others = [
                    value for key, value in vars(rec).items() if key not in (attribute, "quality")
                ]
                self.assertGreaterEqual(sum(value is not None for value in others), len(others) - 1)

    def test_quality_zero_is_kept(self) -> None:
        rec = decode_rtcm_4074_receiver_info(payload_4074(0x0FF, receiver_info_body(quality=0)))
        self.assertEqual(rec.quality, 0)

    def test_truncated_body_is_rejected(self) -> None:
        body = receiver_info_body()
        for length in (0, 1, 100, 159):
            with self.subTest(length=length):
                self.assertIsNone(decode_rtcm_4074_receiver_info(payload_4074(0x0FF, body[:length])))
        self.assertIsNotNone(decode_rtcm_4074_receiver_info(payload_4074(0x0FF, body + b"\x00")))


class SignalInfoTest(unittest.TestCase):
    SATELLITES = (
        (5, 1, 455, 1234, True, ((1, 45, 15, 25), (3, 38, 0xFFFF, 0xFFFF))),
        (12, 4, 0xFFFF, 0xFFFF, False, ()),
        (30, 3, 900, 3599, True, ((2, 50, 1, 2),)),
    )

    def test_variable_length_satellites_and_frequencies(self) -> None:
        info = decode_rtcm_4074_signal_info(
            payload_4074(0x0FE, signal_info_body(self.SATELLITES, week=2300, tow_ms=7000))
        )
        self.assertEqual((info.version, info.week, info.tow_ms), (1, 2300, 7000))
        self.assertEqual([sat.prn for sat in info.satellites], [5, 12, 30])
        first, second, third = info.satellites
        self.assertEqual((first.system, first.in_use), (1, True))
        self.assertAlmostEqual(first.el_deg, 45.5)
        self.assertAlmostEqual(first.az_deg, 123.4)
        self.assertEqual([f.freq_id for f in first.frequencies], [1, 3])
        self.assertEqual(first.frequencies[0].cn0_dbhz, 45)
        self.assertAlmostEqual(first.frequencies[0].pr_residual_m, 1.5)
        self.assertAlmostEqual(first.frequencies[0].dp_residual_hz, 2.5)
        self.assertIsNone(first.frequencies[1].pr_residual_m)
        self.assertIsNone(first.frequencies[1].dp_residual_hz)
        self.assertEqual((second.in_use, second.frequencies), (False, ()))
        self.assertIsNone(second.el_deg)
        self.assertIsNone(second.az_deg)
        self.assertEqual(len(third.frequencies), 1)

    def test_empty_list_and_invalid_time(self) -> None:
        info = decode_rtcm_4074_signal_info(
            payload_4074(0x0FE, signal_info_body((), week=0xFFFF, tow_ms=0xFFFFFFFF))
        )
        self.assertEqual(info.satellites, ())
        self.assertIsNone(info.week)
        self.assertIsNone(info.tow_ms)

    def test_truncation_anywhere_is_rejected(self) -> None:
        body = signal_info_body(self.SATELLITES)
        self.assertIsNotNone(decode_rtcm_4074_signal_info(payload_4074(0x0FE, body)))
        for length in range(len(body)):
            with self.subTest(length=length):
                self.assertIsNone(decode_rtcm_4074_signal_info(payload_4074(0x0FE, body[:length])))

    def test_declared_satellite_count_beyond_data_is_rejected(self) -> None:
        body = struct.pack(">BHII", 1, 2300, 0, 3) + signal_info_body(self.SATELLITES[:1])[11:]
        self.assertIsNone(decode_rtcm_4074_signal_info(payload_4074(0x0FE, body)))


class TgdIscInfoTest(unittest.TestCase):
    def decode(self, system: int, satellites: tuple) -> object:
        return decode_rtcm_4074_tgd_isc_info(payload_4074(0x0FD, tgd_isc_body(system, satellites)))

    def test_gps_and_qzss_scaling(self) -> None:
        for system in (1, 5):
            with self.subTest(system=system):
                info = self.decode(system, ((7, 100, 1000, -5, -32768, 7), (8, 1, -2, 3, 4, -32768)))
                self.assertEqual(info.system, system)
                first, second = info.satellites
                self.assertEqual((first.svid, first.toe_s), (7, 1600))
                self.assertAlmostEqual(first.tgd1_s, 1000 * 2**-31)
                self.assertAlmostEqual(first.isc1_s, -5 * 2**-35)
                self.assertIsNone(first.tgd2_s)
                self.assertAlmostEqual(first.isc2_s, 7 * 2**-35)
                self.assertEqual((second.svid, second.toe_s), (8, 16))
                self.assertAlmostEqual(second.tgd1_s, -2 * 2**-31)
                self.assertAlmostEqual(second.tgd2_s, 4 * 2**-35)
                self.assertIsNone(second.isc2_s)

    def test_bds_and_galileo_scaling(self) -> None:
        bds = self.decode(4, ((19, 100, 20, 1, 8, -8),))
        sat = bds.satellites[0]
        self.assertEqual(sat.toe_s, 800)
        self.assertAlmostEqual(sat.tgd1_s, 2e-9)
        self.assertAlmostEqual(sat.tgd2_s, 8 * 2**-34)
        self.assertAlmostEqual(sat.isc2_s, -8 * 2**-34)
        galileo = self.decode(3, ((11, 10, 16, 0, -32, 0),))
        sat = galileo.satellites[0]
        self.assertEqual(sat.toe_s, 600)
        self.assertAlmostEqual(sat.tgd1_s, 16 * 2**-32)
        self.assertAlmostEqual(sat.tgd2_s, -32 * 2**-32)

    def test_unknown_system_keeps_raw_values(self) -> None:
        info = self.decode(2, ((3, 9, 11, -12, 13, -32768),))
        sat = info.satellites[0]
        self.assertEqual((sat.toe_s, sat.tgd1_s, sat.isc1_s, sat.tgd2_s, sat.isc2_s), (9, 11, -12, 13, None))

    def test_variable_length_and_truncation(self) -> None:
        satellites = tuple((index, index, index, 0, 0, 0) for index in range(1, 6))
        self.assertEqual([s.svid for s in self.decode(1, satellites).satellites], [1, 2, 3, 4, 5])
        self.assertEqual(self.decode(1, ()).satellites, ())
        body = tgd_isc_body(1, satellites)
        for length in (0, 1, 2, 20, len(body) - 1):
            with self.subTest(length=length):
                self.assertIsNone(decode_rtcm_4074_tgd_isc_info(payload_4074(0x0FD, body[:length])))

    def test_declared_count_beyond_data_is_rejected(self) -> None:
        body = bytearray(tgd_isc_body(1, ((1, 1, 1, 1, 1, 1),)))
        body[1] = 3
        self.assertIsNone(decode_rtcm_4074_tgd_isc_info(payload_4074(0x0FD, bytes(body))))


class IonosphereInfoTest(unittest.TestCase):
    def test_scaling(self) -> None:
        body = struct.pack(">B8b", 1, 1, -2, 3, -4, 5, -6, 7, -8)
        info = decode_rtcm_4074_ionosphere_info(payload_4074(0x0FB, body))
        self.assertEqual(info.system, 1)
        self.assertEqual(info.alpha, (2**-30, -2 * 2**-27, 3 * 2**-24, -4 * 2**-24))
        self.assertEqual(info.beta, (5 * 2**11, -6 * 2**14, 7 * 2**16, -8 * 2**16))

    def test_gps_system_and_truncation(self) -> None:
        body = struct.pack(">B8b", 0, *range(8))
        self.assertEqual(decode_rtcm_4074_ionosphere_info(payload_4074(0x0FB, body)).system, 0)
        self.assertIsNone(decode_rtcm_4074_ionosphere_info(payload_4074(0x0FB, body[:8])))
        self.assertIsNotNone(decode_rtcm_4074_ionosphere_info(payload_4074(0x0FB, body + b"\x00")))


class HardwareStatusTest(unittest.TestCase):
    def test_full_record(self) -> None:
        body = hardware_status_body(
            agc=((0, 10), (1, 20), (2, 50)), noise=((0, 100), (4, 65535)),
            antenna_fault=3, faults=(1, 2, 0, 15), week=2300, tow_ms=9000,
        )
        status = decode_rtcm_4074_hardware_status(payload_4074(0x0E6, body))
        self.assertEqual((status.msg_version, status.week, status.tow_ms), (1, 2300, 9000))
        self.assertEqual(status.antenna_fault, 3)
        self.assertEqual([(a.band_id, round(a.value_db, 6)) for a in status.agc], [(0, 6.0), (1, 12.0), (2, 30.0)])
        self.assertEqual([(n.signal_id, n.noise_value) for n in status.noise], [(0, 100), (4, 65535)])
        self.assertEqual(
            (status.rtc_fault, status.pps_fault, status.flash_fault, status.imu_fault), (1, 2, 0, 15)
        )

    def test_empty_lists_and_invalid_time(self) -> None:
        body = hardware_status_body(week=0xFFFF, tow_ms=0xFFFFFFFF)
        self.assertEqual(len(body), 12)
        status = decode_rtcm_4074_hardware_status(payload_4074(0x0E6, body))
        self.assertEqual((status.agc, status.noise), ((), ()))
        self.assertIsNone(status.week)
        self.assertIsNone(status.tow_ms)

    def test_truncation_and_overstated_counts_are_rejected(self) -> None:
        body = hardware_status_body(agc=((0, 1), (1, 2)), noise=((0, 3),))
        for length in range(len(body)):
            with self.subTest(length=length):
                self.assertIsNone(decode_rtcm_4074_hardware_status(payload_4074(0x0E6, body[:length])))
        overstated = bytearray(body)
        overstated[8] = 200
        self.assertIsNone(decode_rtcm_4074_hardware_status(payload_4074(0x0E6, bytes(overstated))))


class PpsStatusTest(unittest.TestCase):
    def test_normal_values(self) -> None:
        pps = decode_rtcm_4074_pps_status(payload_4074(0x0E4, pps_status_body()))
        self.assertEqual(
            (pps.pps_enabled, pps.mode, pps.sync, pps.period_us, pps.width_us, pps.polarity, pps.delay_ns),
            (True, 1, 2, 1_000_000, 100_000, 1, -20),
        )
        self.assertEqual((pps.time_ref, pps.week, pps.tow_ms, pps.tow_sub_ms, pps.time_err_ns), (1, 2300, 5000, 250, -15))

    def test_disabled_and_sentinels(self) -> None:
        body = pps_status_body(
            enabled=0, time_ref=0xFF, week=0xFFFF, tow_ms=0xFFFFFFFF, tow_sub_ms=0xFFFFFFFF,
            time_err_ns=-(2**31),
        )
        pps = decode_rtcm_4074_pps_status(payload_4074(0x0E4, body))
        self.assertIs(pps.pps_enabled, False)
        self.assertEqual(
            (pps.time_ref, pps.week, pps.tow_ms, pps.tow_sub_ms, pps.time_err_ns), (None,) * 5
        )

    def test_truncated_body_is_rejected(self) -> None:
        self.assertIsNone(decode_rtcm_4074_pps_status(payload_4074(0x0E4, pps_status_body()[:30])))


class SatelliteInfoTest(unittest.TestCase):
    def test_flag_fields_and_variable_length(self) -> None:
        satellites = (
            (3, 1, 100, 200, 0b1_01_10_11_1),
            (9, 4, 0xFFFF, 0xFFFF, 0),
            (21, 3, 899, 3590, 0b0_11_00_01_0),
        )
        info = decode_rtcm_4074_satellite_info(
            payload_4074(0x0E1, satellite_info_body(satellites, week=2300, tow_ms=4000))
        )
        self.assertEqual((info.version, info.week, info.tow_ms), (1, 2300, 4000))
        first, second, third = info.satellites
        self.assertEqual((first.prn, first.system), (3, 1))
        self.assertAlmostEqual(first.el_deg, 10.0)
        self.assertAlmostEqual(first.az_deg, 20.0)
        self.assertEqual(
            (first.in_use, first.health, first.ephemeris_status, first.ephemeris_source),
            (True, 3, 2, 1),
        )
        self.assertIsNone(second.el_deg)
        self.assertIsNone(second.az_deg)
        self.assertEqual(
            (second.in_use, second.health, second.ephemeris_status, second.ephemeris_source),
            (False, 0, 0, 0),
        )
        self.assertEqual(
            (third.in_use, third.health, third.ephemeris_status, third.ephemeris_source),
            (False, 1, 0, 3),
        )

    def test_empty_list_and_truncation(self) -> None:
        empty = decode_rtcm_4074_satellite_info(
            payload_4074(0x0E1, satellite_info_body((), week=0xFFFF, tow_ms=0xFFFFFFFF))
        )
        self.assertEqual(empty.satellites, ())
        self.assertIsNone(empty.week)
        self.assertIsNone(empty.tow_ms)
        body = satellite_info_body(((1, 1, 0, 0, 1), (2, 1, 0, 0, 1)))
        for length in (0, 5, 9, 19, len(body) - 1):
            with self.subTest(length=length):
                self.assertIsNone(decode_rtcm_4074_satellite_info(payload_4074(0x0E1, body[:length])))


class AidInfoTest(unittest.TestCase):
    def test_normal_values(self) -> None:
        aid = decode_rtcm_4074_aid_info(payload_4074(0x0E0, aid_info_body()))
        self.assertEqual((aid.version, aid.week, aid.tow_ms, aid.time_flag), (1, 2300, 5000, 1))
        self.assertEqual((aid.aid_week, aid.aid_tow_ms, aid.delta_time_ms, aid.pos_flag), (2300, 4000, 40, 1))
        self.assertEqual((aid.aid_lon_deg, aid.aid_lat_deg), (121.5, 31.25))
        self.assertAlmostEqual(aid.aid_hae_m, 50.0)

    def test_sentinels(self) -> None:
        body = aid_info_body(
            week=0xFFFF, tow_ms=0xFFFFFFFF, aid_week=0xFFFF, aid_tow_ms=0xFFFFFFFF,
            delta_time_ms=0xFFFF, lon=-(2**63), lat=-(2**63), hae=-(2**31),
        )
        aid = decode_rtcm_4074_aid_info(payload_4074(0x0E0, body))
        self.assertEqual(
            (
                aid.week, aid.tow_ms, aid.aid_week, aid.aid_tow_ms, aid.delta_time_ms,
                aid.aid_lon_deg, aid.aid_lat_deg, aid.aid_hae_m,
            ),
            (None,) * 8,
        )

    def test_truncated_body_is_rejected(self) -> None:
        self.assertIsNone(decode_rtcm_4074_aid_info(payload_4074(0x0E0, aid_info_body()[:36])))


if __name__ == "__main__":
    unittest.main()
