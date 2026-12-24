"""Tests for GGA parsing and quality statistics."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fae.nmea import (
    AgstdEpoch,
    GgaEpoch,
    checksum,
    format_clock_time,
    parse_agstd_file,
    parse_agstd_lines,
    parse_gga_file,
    parse_gga_lines,
    parse_nmea_coordinate,
    parse_nmea_time,
    quality_statistics,
    unwrap_time,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
SECONDS_BEFORE_MIDNIGHT = 86399.0


class SentenceTest(unittest.TestCase):
    """Single sentence parsing."""

    def test_checksum_matches_known_value(self) -> None:
        payload = (
            "GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,"
        )
        self.assertEqual(checksum(payload), "78")
        self.assertEqual(checksum(""), "00")
        self.assertEqual(checksum("A"), "41")

    def test_parses_time_of_day(self) -> None:
        self.assertAlmostEqual(parse_nmea_time("105622.400"), 39382.4)
        self.assertAlmostEqual(parse_nmea_time("000001.000"), 1.0)

    def test_rejects_incomplete_time(self) -> None:
        with self.assertRaises(ValueError):
            parse_nmea_time("1056")

    def test_rejects_out_of_range_time(self) -> None:
        for value in ("245622.000", "106022.000", "105661.000", "999999.999"):
            with self.assertRaises(ValueError, msg=value):
                parse_nmea_time(value)

    def test_accepts_leap_second(self) -> None:
        self.assertAlmostEqual(parse_nmea_time("235960.500"), 86400.5)

    def test_parses_northern_and_eastern_degrees(self) -> None:
        self.assertAlmostEqual(parse_nmea_coordinate("3112.3456", "N"), 31.20576)
        self.assertAlmostEqual(parse_nmea_coordinate("12128.5678", "E"), 121.47613)

    def test_parses_southern_and_western_degrees(self) -> None:
        self.assertAlmostEqual(parse_nmea_coordinate("3112.3456", "S"), -31.20576)
        self.assertAlmostEqual(parse_nmea_coordinate("12128.5678", "W"), -121.47613)

    def test_unwraps_midnight(self) -> None:
        self.assertAlmostEqual(unwrap_time(1.0, SECONDS_BEFORE_MIDNIGHT), 86401.0)
        self.assertAlmostEqual(unwrap_time(38182.4, 38181.4), 38182.4)

    def test_unwrap_leaves_first_epoch_unchanged(self) -> None:
        self.assertAlmostEqual(unwrap_time(38182.4, None), 38182.4)


SECONDS_BEFORE_MIDNIGHT = 86399.0


class ParseFileTest(unittest.TestCase):
    """Whole file parsing and rejection accounting."""

    def test_basic_fixture_accepts_every_epoch(self) -> None:
        parsed = parse_gga_file(FIXTURES / "gga_basic.nmea")
        self.assertEqual(parsed.lines_total, 10)
        self.assertEqual(parsed.gga_sentences, 10)
        self.assertEqual(len(parsed.epochs), 10)
        self.assertEqual(parsed.checksum_failures, 0)
        self.assertEqual(parsed.malformed_epochs, 0)

    def test_rejected_fixture_separates_failure_reasons(self) -> None:
        parsed = parse_gga_file(FIXTURES / "gga_rejected.nmea")
        self.assertEqual(parsed.lines_total, 4)
        self.assertEqual(parsed.gga_sentences, 3)
        self.assertEqual(parsed.checksum_failures, 1)
        self.assertEqual(parsed.malformed_epochs, 1)
        self.assertEqual(len(parsed.epochs), 1)

    def test_non_gga_sentence_is_not_counted(self) -> None:
        parsed = parse_gga_lines(["$GPRMC,105803.000,A,,,,*6B\n"])
        self.assertEqual(parsed.gga_sentences, 0)
        self.assertEqual(parsed.epochs, [])

    def test_duplicate_timestamp_is_counted_and_dropped(self) -> None:
        line = (
            "$GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,*78\n"
        )
        parsed = parse_gga_lines([line, line])
        self.assertEqual(parsed.duplicate_timestamps, 1)
        self.assertEqual(len(parsed.epochs), 1)

    def test_out_of_order_epoch_is_counted(self) -> None:
        first = (
            "$GPGGA,105623.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,*79\n"
        )
        second = (
            "$GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,*78\n"
        )
        parsed = parse_gga_lines([first, second])
        self.assertEqual(parsed.out_of_order_epochs, 1)
        self.assertEqual(len(parsed.epochs), 2)

    def test_missing_quality_field_counts_as_invalid_quality(self) -> None:
        parsed = parse_gga_file(FIXTURES / "gga_midnight.nmea")
        self.assertEqual(len(parsed.epochs), 4)
        self.assertEqual(parsed.epochs[0].quality, 4)

    def test_satellite_count_is_read(self) -> None:
        parsed = parse_gga_file(FIXTURES / "gga_basic.nmea")
        self.assertEqual(parsed.epochs[0].satellite_count, 18)

    def test_optional_observation_fields_are_parsed_independently(self) -> None:
        for hdop, age, expected in (
            ("0.8", "2.125", (0.8, 2.125)),
            ("", "", (None, None)),
            ("0.0", "-1.0", (0.0, -1.0)),
            ("invalid", "1.5", (None, 1.5)),
            ("0.8", "invalid", (0.8, None)),
            ("NaN", "inf", (None, None)),
        ):
            with self.subTest(hdop=hdop, age=age):
                payload = (
                    f"GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,{hdop},"
                    f"45.123,M,-8.456,M,{age},42"
                )
                parsed = parse_gga_lines([f"${payload}*{checksum(payload)}"])
                self.assertEqual(len(parsed.epochs), 1)
                epoch = parsed.epochs[0]
                self.assertEqual((epoch.hdop, epoch.diff_age_s), expected)

    def test_short_sentence_accepts_absent_observation_fields(self) -> None:
        payload = "GPGGA,000001.000,3112.3456,N,12128.5678,E,4,18"
        parsed = parse_gga_lines([f"${payload}*{checksum(payload)}"])
        self.assertEqual(parsed.epochs, [GgaEpoch(1.0, 4, 18)])
        self.assertIsNone(parsed.epochs[0].hdop)
        self.assertIsNone(parsed.epochs[0].diff_age_s)

    def test_byte_order_mark_is_skipped(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bom.nmea"
            path.write_bytes(
                b"\xef\xbb\xbf"
                b"$GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
                b"-8.456,M,,*78\r\n"
            )
            parsed = parse_gga_file(path)
        self.assertEqual(len(parsed.epochs), 1)
        self.assertEqual(parsed.checksum_failures, 0)

    def test_non_utf8_bytes_break_the_checksum(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "binary.nmea"
            path.write_bytes(
                b"$GPGGA,105622.000,\xe7\xba\xac,N,12128.5678,E,4,18,0.8,45.123,M,"
                b"-8.456,M,,*78\n"
            )
            parsed = parse_gga_file(path)
        self.assertEqual(parsed.checksum_failures, 1)
        self.assertEqual(parsed.epochs, [])


class StatisticsTest(unittest.TestCase):
    """Fixed rate denominators and per quality counts."""

    def setUp(self) -> None:
        self.parsed = parse_gga_file(FIXTURES / "gga_basic.nmea")

    def test_fixed_rate_uses_both_denominators(self) -> None:
        stats = quality_statistics(self.parsed.epochs)
        self.assertEqual(stats["total_epochs"], 10)
        self.assertEqual(stats["valid_epochs"], 10)
        self.assertEqual(stats["fixed_epochs"], 8)
        self.assertAlmostEqual(stats["fixed_rate_all_percent"], 80.0)
        self.assertAlmostEqual(stats["fixed_rate_valid_percent"], 80.0)

    def test_invalid_epoch_is_excluded_from_valid_denominator(self) -> None:
        parsed = parse_gga_lines(
            [
                "$GPGGA,105622.000,3112.3456,N,12128.5678,E,0,00,0.8,45.123,M,"
                "-8.456,M,,*75\n",
                "$GPGGA,105623.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
                "-8.456,M,,*79\n",
            ]
        )
        self.assertEqual(len(parsed.epochs), 2)
        stats = quality_statistics(parsed.epochs)
        self.assertEqual(stats["total_epochs"], 2)
        self.assertEqual(stats["valid_epochs"], 1)
        self.assertAlmostEqual(stats["fixed_rate_all_percent"], 50.0)
        self.assertAlmostEqual(stats["fixed_rate_valid_percent"], 100.0)

    def test_quality_counts_cover_every_standard_code(self) -> None:
        stats = quality_statistics(self.parsed.epochs)
        counts = stats["quality_counts"]
        self.assertEqual(counts["4"], 8)
        self.assertEqual(counts["5"], 1)
        self.assertEqual(counts["2"], 1)
        self.assertEqual(counts["1"], 0)

    def test_empty_input_reports_zero_rate(self) -> None:
        stats = quality_statistics([])
        self.assertEqual(stats["total_epochs"], 0)
        self.assertEqual(stats["fixed_rate_all_percent"], 0.0)
        self.assertEqual(stats["fixed_rate_valid_percent"], 0.0)

    def test_unknown_quality_code_is_kept_and_counted_as_valid(self) -> None:
        payload = (
            "GPGGA,105622.000,3112.3456,N,12128.5678,E,99,18,0.8,45.123,M,"
            "-8.456,M,,"
        )
        parsed = parse_gga_lines([f"${payload}*{checksum(payload)}\n"])
        stats = quality_statistics(parsed.epochs)
        self.assertEqual(stats["quality_counts"]["99"], 1)
        self.assertEqual(stats["valid_epochs"], 1)
        self.assertEqual(stats["fixed_epochs"], 0)
        self.assertAlmostEqual(stats["fixed_rate_all_percent"], 0.0)

    def test_clock_formatting(self) -> None:
        self.assertEqual(format_clock_time(38182.4), "10:36:22.400")
        self.assertEqual(format_clock_time(86399.5), "23:59:59.500")
        self.assertEqual(format_clock_time(86400.0), "00:00:00.000")

    def test_embedded_gga_after_binary_prefix_is_extracted(self) -> None:
        payload = (
            "GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,"
        )
        embedded = f"\x13\xde$\x18RTCM\xd3\x00${payload}*{checksum(payload)}\n"
        noise_with_dollar = "\x13\xde$not_nmea,garbage*00\n"
        parsed = parse_gga_lines([noise_with_dollar, embedded])
        self.assertEqual(parsed.gga_sentences, 1)
        self.assertEqual(parsed.checksum_failures, 0)
        self.assertEqual(len(parsed.epochs), 1)
        self.assertEqual(parsed.epochs[0].quality, 4)

    def test_leading_dollar_junk_and_trailing_binary_around_gga(self) -> None:
        payload = (
            "GNGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,"
        )
        line = f"$\x00\x00${payload}*{checksum(payload)}\x00\x1fbin\n"
        parsed = parse_gga_lines([line])
        self.assertEqual(parsed.lines_total, 1)
        self.assertEqual(parsed.gga_sentences, 1)
        self.assertEqual(parsed.checksum_failures, 0)
        self.assertEqual(parsed.malformed_epochs, 0)
        self.assertEqual(len(parsed.epochs), 1)
        self.assertEqual(parsed.epochs[0].quality, 4)

    def test_multiple_nmea_sentences_on_one_line(self) -> None:
        gga1_payload = (
            "GNGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,"
        )
        gga2_payload = (
            "GNGGA,105623.000,3112.3456,N,12128.5678,E,5,17,0.9,45.123,M,"
            "-8.456,M,,"
        )
        agstd_payload = "AGSTD,105622.00,1.5,1.6,2.5,2.0,0,0.1,0.2,0.3,0.4,1.2"
        line = (
            f"${gga1_payload}*{checksum(gga1_payload)}"
            f"${gga2_payload}*{checksum(gga2_payload)}"
            f"${agstd_payload}*{checksum(agstd_payload)}\n"
        )
        parsed = parse_gga_lines([line])
        self.assertEqual(parsed.lines_total, 1)
        self.assertEqual(parsed.gga_sentences, 2)
        self.assertEqual(parsed.checksum_failures, 0)
        self.assertEqual(parsed.malformed_epochs, 0)
        self.assertEqual([e.quality for e in parsed.epochs], [4, 5])
        self.assertIsNotNone(parsed.agstd)
        self.assertEqual(parsed.agstd.agstd_sentences, 1)
        self.assertEqual(len(parsed.agstd.epochs), 1)

        agstd_only = parse_agstd_lines([line])
        self.assertEqual(agstd_only.agstd_sentences, 1)
        self.assertEqual(len(agstd_only.epochs), 1)


def agstd_sentence(utc: str, body: str = "1.5,1.6,2.5,2.0,0,0.1,0.2,0.3,0.4,1.2" + ",0" * 12) -> str:
    """Return a checksummed $AGSTD line with the given UTC and remaining fields."""
    payload = f"AGSTD,{utc},{body}"
    return f"${payload}*{checksum(payload)}\n"


class AgstdParseTest(unittest.TestCase):
    """$AGSTD parsing and rejection accounting."""

    def test_full_sentence_is_parsed(self) -> None:
        parsed = parse_agstd_lines([agstd_sentence("105622.00")])
        self.assertEqual(parsed.agstd_sentences, 1)
        self.assertEqual(
            parsed.epochs,
            [AgstdEpoch(39382.0, 1.5, 1.6, 2.5, 2.0, 0, 0.1, 0.2, 0.3, 0.4, 1.2)],
        )

    def test_empty_and_non_integer_fields_do_not_drop_the_epoch(self) -> None:
        for std_ind in ("", "x", "-1", "1.5"):
            with self.subTest(std_ind=std_ind):
                body = f"1.5,,2.5,,{std_ind},,0.2,,,1.2"
                parsed = parse_agstd_lines([agstd_sentence("105622.00", body)])
                self.assertEqual(parsed.malformed_epochs, 0)
                epoch, = parsed.epochs
                self.assertIsNone(epoch.std_ind)
                self.assertIsNone(epoch.lon_std_m)
                self.assertIsNone(epoch.hor_std_m)
                self.assertEqual(epoch.lat_std_m, 1.5)
                self.assertEqual(epoch.vel_n_std_mps, 0.2)

    def test_minimum_field_count_without_reserved_fields(self) -> None:
        parsed = parse_agstd_lines([agstd_sentence("105622.00", "1,2,3,4,1,5,6,7,8,9")])
        self.assertEqual(len(parsed.epochs), 1)
        self.assertEqual(parsed.epochs[0].std_ind, 1)

    def test_rejections_are_counted_by_reason(self) -> None:
        good = agstd_sentence("105622.00")
        bad_checksum = good.split("*")[0] + "*00\n"
        no_checksum = good.split("*")[0] + "\n"
        short_payload = "AGSTD,105622.00,1,2,3"
        short = f"${short_payload}*{checksum(short_payload)}\n"
        bad_time = agstd_sentence("9999")
        parsed = parse_agstd_lines([bad_checksum, no_checksum, short, bad_time, good])
        self.assertEqual(parsed.agstd_sentences, 5)
        self.assertEqual(parsed.checksum_failures, 1)
        self.assertEqual(parsed.malformed_epochs, 3)
        self.assertEqual(len(parsed.epochs), 1)

    def test_midnight_rollover_is_unwrapped(self) -> None:
        parsed = parse_agstd_lines([agstd_sentence("235959.00"), agstd_sentence("000000.00")])
        self.assertEqual([e.time for e in parsed.epochs], [86399.0, 86400.0])
        self.assertEqual(parsed.out_of_order_epochs, 0)

    def test_duplicate_and_out_of_order_epochs(self) -> None:
        lines = [agstd_sentence(t) for t in ("105623.00", "105622.00", "105623.00")]
        parsed = parse_agstd_lines(lines)
        self.assertEqual(parsed.duplicate_timestamps, 1)
        self.assertEqual(parsed.out_of_order_epochs, 1)
        self.assertEqual(len(parsed.epochs), 2)

    def test_gga_pass_collects_agstd_and_stays_none_without_it(self) -> None:
        gga = (
            "$GPGGA,105622.000,3112.3456,N,12128.5678,E,4,18,0.8,45.123,M,"
            "-8.456,M,,*78\n"
        )
        mixed = parse_gga_lines([gga, agstd_sentence("105622.00")])
        self.assertEqual(mixed.gga_sentences, 1)
        self.assertEqual(len(mixed.epochs), 1)
        self.assertIsNotNone(mixed.agstd)
        self.assertEqual(mixed.agstd.agstd_sentences, 1)
        self.assertIsNone(parse_gga_lines([gga]).agstd)

    def test_parse_agstd_file_ignores_other_sentences(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "log.nmea"
            path.write_text(
                "$GPRMC,105803.000,A,,,,*6B\n" + agstd_sentence("105622.00"),
                encoding="utf-8",
            )
            parsed = parse_agstd_file(path)
        self.assertEqual(parsed.agstd_sentences, 1)
        self.assertEqual(len(parsed.epochs), 1)


if __name__ == "__main__":
    unittest.main()
