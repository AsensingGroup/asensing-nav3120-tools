"""Tests for positioning and heading extraction from synthetic logs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from fae.nmea import checksum
from fae.positioning import POSITIONING_FORMATS, VALID_STREAMS, PositioningInputError, load_headings, load_positions
from tests.test_rtcm import frame_4074, receiver_info_body


def _corrupt(frame: bytes) -> bytes:
    return frame[:-1] + bytes([frame[-1] ^ 0x80])


def _nmea(payload: str) -> bytes:
    return f"${payload}*{checksum(payload)}\n".encode("ascii")


class PositioningTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(dir=Path(__file__).parent / "fixtures")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "sample.bin"

    def test_rtcm_4074_receiver_positions_use_utc_then_tow(self) -> None:
        sentinel = 0xFF
        self.path.write_bytes(b"".join([
            frame_4074(0x0FF, receiver_info_body(utc_hour=sentinel)),
            frame_4074(0x0FF, receiver_info_body(utc_hour=25, tow_ms=345_679_000, quality=5, hmsl=-(2**31))),
            frame_4074(0x0FF, receiver_info_body(lat=-(2**63))),
            frame_4074(0x0FF, receiver_info_body(hae=-(2**31))),
            frame_4074(0x0FF, receiver_info_body(utc_hour=sentinel, tow_ms=0xFFFFFFFF)),
            frame_4074(0x0FF, receiver_info_body(utc_minute=60, utc_hour=3, tow_ms=0xFFFFFFFF)),
            frame_4074(0x0FF, receiver_info_body()[:100]),
            frame_4074(0x0FB, bytes(9)),
            frame_4074(0x0FF, receiver_info_body(lon=-round(10.5 * 2**32), diff_age=sentinel)),
        ]))
        for input_format in ("auto", "rtcm_4074"):
            with self.subTest(input_format=input_format):
                resolved, epochs = load_positions(self.path, input_format=input_format)
                self.assertEqual(resolved, "rtcm_4074")
                self.assertEqual([epoch.time for epoch in epochs], [60.0, 61.0, 9045.5])
                tow_epoch, no_geoid_epoch, utc_epoch = epochs
                self.assertEqual(tow_epoch.point, {
                    "time_s": 60.0, "utc": "00:01:00.000", "lat_deg": 31.25, "lon_deg": 121.5,
                    "alt_m": 50.25, "quality": 4, "quality_label": "rtk_fixed", "satellite_count": 24,
                    "diff_age_s": 3.0,
                })
                self.assertEqual(
                    (tow_epoch.source, tow_epoch.speed_mps, tow_epoch.heading_deg),
                    ("rtcm_4074_receiver", 0.223, 123.45),
                )
                self.assertAlmostEqual(tow_epoch.geoid_m, 38.25)
                self.assertEqual(no_geoid_epoch.geoid_m, 0.0)
                self.assertEqual(no_geoid_epoch.point["quality_label"], "rtk_float")
                self.assertEqual((utc_epoch.point["lon_deg"], utc_epoch.point["diff_age_s"]), (-10.5, None))
        _, shifted = load_positions(self.path, input_format="rtcm_4074", leap_seconds=19.0)
        self.assertEqual(shifted[0].time, 59.0)
        self.assertEqual(load_positions(self.path, input_format="nmea"), ("nmea", []))

    def test_auto_prefers_nmea_and_adds_geoid_separation_to_altitude(self) -> None:
        gga = _nmea("GNGGA,000001.0,0100.0,N,00200.0,W,4,18,0.8,3.0,M,2.0,M,,")
        self.path.write_bytes(b"\x00\xd3\x00" + b"\n" + gga + gga)

        resolved, positions = load_positions(self.path)
        self.assertEqual(resolved, "nmea")
        self.assertEqual(len(positions), 1)
        self.assertEqual(positions[0].point["alt_m"], 5.0)
        self.assertEqual(positions[0].geoid_m, 2.0)
        self.assertEqual(positions[0].source, "nmea_gga")

    def test_nmea_rmc_speed_matches_gga_on_both_sides_of_midnight(self) -> None:
        def gga(time: str) -> bytes:
            return _nmea(f"GNGGA,{time},0100.0,N,00200.0,W,4,18,0.8,3.0,M,2.0,M,,")

        self.path.write_bytes(
            _nmea("GNRMC,235959.00,A,0100.0,N,00200.0,W,2.0,180.0")
            + gga("235959")
            + gga("000000") + _nmea("GPRMC,000000.00,V,0100.0,N,00200.0,W,0,180.0")
            + gga("000001") + _corrupt(_nmea("GPRMC,000001,A,0100.0,N,00200.0,W,6.0").rstrip()) + b"\n"
            + _nmea("GNRMC,000001,A,0100.0,N,00200.0,W,nan")
            + gga("000002") + _nmea("GNRMC,000002,A,0100.0,N,00200.0,W,")
            + _nmea("GNRMC,000003,A,0100.0,N,00200.0,W,4.0")
        )

        _, positions = load_positions(self.path, input_format="nmea")

        self.assertEqual([epoch.time for epoch in positions], [86399, 86400, 86401, 86402])
        self.assertEqual([epoch.speed_mps for epoch in positions], [1.028888, 0.0, None, None])
        self.assertTrue(all(epoch.heading_deg is None for epoch in positions))

    def test_nmea_height_ignores_the_file_name(self) -> None:
        data = _nmea("GNGGA,000001.0,0100.0,N,00200.0,W,4,18,0.8,3.0,M,-2.0,M,,")
        for filename in ("sample.nmea", "sample.dcp.nmea", "sample.ins.nmea", "sample.rtk.nmea"):
            with self.subTest(filename=filename):
                path = self.path.with_name(filename)
                path.write_bytes(data)
                resolved, positions = load_positions(path)
                self.assertEqual(resolved, "nmea")
                self.assertEqual([epoch.point["alt_m"] for epoch in positions], [1.0])
                self.assertEqual(positions[0].geoid_m, -2.0)

    def test_supported_formats_and_streams(self) -> None:
        self.assertEqual(POSITIONING_FORMATS, ("auto", "nmea", "rtcm_4074"))
        self.assertEqual(VALID_STREAMS, ("auto", "gnss"))
        gga = _nmea("GNGGA,000001.0,0100.0,N,00200.0,W,4,18,0.8,3.0,M,2.0,M,,")
        self.path.write_bytes(gga)
        for stream in VALID_STREAMS:
            with self.subTest(stream=stream):
                resolved, positions = load_positions(self.path, stream=stream)
                self.assertEqual((resolved, len(positions)), ("nmea", 1))
        for input_format in ("csv", "ubx", "proprietary"):
            with self.subTest(input_format=input_format), self.assertRaisesRegex(PositioningInputError, "Unsupported input"):
                load_positions(self.path, input_format=input_format)

    def test_empty_auto_and_unsupported_format(self) -> None:
        self.path.write_bytes(b"no positioning records")
        self.assertEqual(load_positions(self.path), ("auto", []))
        with self.assertRaisesRegex(ValueError, "format"):
            load_positions(self.path, input_format="unknown")
        for stream in ("unknown", "GNSS"):
            with self.subTest(stream=stream), self.assertRaisesRegex(
                ValueError, f"^Unsupported positioning stream: {stream}$"
            ):
                load_positions(self.path, stream=stream)

    def test_heading_sources_unwrap_and_deduplicate(self) -> None:
        self.path.write_bytes(
            _nmea("PASHR,235959.000,359.0,T")
            + b"$PASHR,000002.000,180.0,T*XX\n"
            + _nmea("PASHR,000003.000,nan,T")
            + b"#HEADINGA,COM1,0,66.5,FINESTEERING,2000,86418.000;"
              b"SOL_COMPUTED,NARROW_INT,1.3,1.0,-0.5,0,0.12*123456ab\n"
            + _nmea("PASHR,000000.000,300.0,T")
            + b"#DUALANTENNAHEADINGA,COM1,0,66.5,FINESTEERING,2000,86419.000;"
              b"SOL_COMPUTED,NARROW_INT,1.3,2.0,-0.5,0,0.25*123456ab\n"
        )
        headings = load_headings(self.path)

        self.assertEqual([epoch.time_s for epoch in headings], [86399.0, 86400.0, 86401.0])
        self.assertEqual([epoch.heading_deg for epoch in headings], [359.0, 1.0, 2.0])
        self.assertEqual([epoch.heading_std_deg for epoch in headings], [None, 0.12, 0.25])
        self.assertEqual([epoch.source for epoch in headings], [
            "nmea_pashr", "novatel_headinga", "novatel_dualantennaheadinga",
        ])

    def test_tra_heading_sentences_filter_invalid_quality_and_bad_checksums(self) -> None:
        self.path.write_bytes(
            _nmea("GNTRA,,,,,0,,,")
            + _nmea("GNTRA,235958.000,120.50,0.10,0.00,0,18,0.0,")
            + b"$GNTRA,235959.000,287.03,1.72,0.00,4,23,0.0,*00\n"
            + _nmea("GNTRA,235959.000,287.03,1.72,0.00,4,23,0.0,")
            + _nmea("GPTRA,000000.000,288.50,0.50,0.00,5,21,0.0,")
            + _nmea("GNTRA,000001.000,289.25,-0.20,0.00,2,19,0.0,")
        )
        headings = load_headings(self.path)

        self.assertEqual([epoch.time_s for epoch in headings], [86399.0, 86400.0, 86401.0])
        self.assertEqual([epoch.heading_deg for epoch in headings], [287.03, 288.5, 289.25])
        self.assertEqual([epoch.source for epoch in headings], ["nmea_tra", "nmea_tra", "nmea_tra"])

    def test_embedded_rmc_after_binary_prefix_populates_speed(self) -> None:
        binary_prefix = b"X\x13\xde$\x18\xd3\x00\x057\x83D\x00\x00\xdei\xdc"
        rmc = _nmea("GNRMC,000001.00,A,0100.0,N,00200.0,W,10.0,180.0")
        gga = _nmea("GNGGA,000001.00,0100.0,N,00200.0,W,4,18,0.8,3.0,M,2.0,M,,")
        self.path.write_bytes(binary_prefix + rmc + gga)

        resolved, positions = load_positions(self.path)
        self.assertEqual(resolved, "nmea")
        self.assertEqual(len(positions), 1)
        self.assertAlmostEqual(positions[0].speed_mps, 10.0 * 0.514444, places=5)


if __name__ == "__main__":
    unittest.main()
