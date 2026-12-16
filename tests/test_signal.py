"""Synthetic NMEA tests for GSV signal quality and the report contract."""

import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path

from fae.nmea import checksum
from fae.signal import SignalInputError, analyze_signal, collect_signal_series, extract_bds_gsv_signals
from tests.schema_contract import assert_matches_schema

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = json.loads(
    (ROOT / "docs" / "schemas" / "signal-output.schema.json").read_text(encoding="utf-8")
)


def sentence(payload: str) -> str:
    return f"${payload}*{checksum(payload)}"


def rmc(time: str = "120000.00", status: str = "A") -> str:
    return sentence(f"GNRMC,{time},{status},,,,,,,010100,,,A")


def gga(time: str = "120000.00") -> str:
    return sentence(f"GNGGA,{time},,,,,0,00,,,,,,,")


def gps_epoch(time: str, cn0_values: list[int | None]) -> list[str]:
    satellite_count = len(cn0_values)
    sentence_count = (satellite_count + 3) // 4
    lines = [rmc(time)]
    for index in range(sentence_count):
        offset = index * 4
        observations = ",".join(
            f"{prn:02d},30,000,{'' if cn0 is None else cn0}"
            for prn, cn0 in enumerate(cn0_values[offset:offset + 4], start=offset + 1)
        )
        lines.append(sentence(f"GPGSV,{sentence_count},{index + 1},{satellite_count:02d},{observations},1"))
    return lines


class SignalTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory(dir="tests")
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "synthetic.txt"

    def analyze(self, *lines: str, **options: object) -> dict[str, object]:
        self.path.write_bytes("\r\n".join(lines).encode("utf-8"))
        report = analyze_signal(self.path, **options)
        assert_matches_schema(self, json.loads(json.dumps(report, allow_nan=False)), SCHEMA)
        return report

    def test_epoch_weighted_cn0_and_unique_satellites(self) -> None:
        report = self.analyze(
            "\ufeff" + rmc(),
            sentence("GPGSV,1,1,02,01,10,000,20,02,45,000,30,1"),
            sentence("GPGSV,1,1,01,01,30,000,28,4"),
            sentence("GBGSV,1,1,01,08,40,000,45,b"),
            rmc("120001.00", "D"),
            sentence("GPGSV,1,1,01,01,30,000,40,1"),
            rmc("120002.00"),
        )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["counts"]["valid_epochs"], 2)
        self.assertEqual(report["counts"]["epoch_time_source"], "rmc")
        self.assertEqual(report["tracked_satellites"], {
            "min": 1, "p05": 1.1, "median": 2, "mean": 2, "max": 3,
        })
        l1 = report["bands"]["L1"]
        self.assertEqual(l1["epoch_count"], 2)
        self.assertEqual(l1["observation_count"], 3)
        self.assertEqual(l1["cn0_mean_dbhz"], 32.5)
        self.assertEqual(l1["cn0_median_dbhz"], 32.5)
        self.assertEqual(l1["cn0_p05_dbhz"], 25.75)
        self.assertEqual(l1["cn0_min_dbhz"], 25)
        self.assertEqual(l1["cn0_max_dbhz"], 40)
        self.assertAlmostEqual(l1["low_cn0_ratio_pct"], 100 / 3)
        self.assertEqual(report["bands"]["L2"]["cn0_mean_dbhz"], 28)
        self.assertEqual(report["bands"]["L5"]["cn0_mean_dbhz"], 45)
        self.assertEqual(list(report["constellations"]), ["GPS", "BDS"])
        self.assertEqual(report["constellations"]["GPS"], {
            "epoch_count": 2, "observation_count": 4, "tracked_mean": 1.5, "tracked_max": 2,
            "cn0_mean_dbhz": 33, "cn0_p05_dbhz": 26.7,
        })
        content = self.path.read_bytes()
        self.assertEqual(report["input"], {
            "path": str(self.path.resolve()), "size_bytes": len(content),
            "sha256": sha256(content).hexdigest(),
        })
        self.assertEqual(analyze_signal(str(self.path)), report)

    def test_overall_cn0_uses_epoch_means_and_deduplicates_strong_satellites(self) -> None:
        report = self.analyze(
            rmc("235959.50"),
            sentence("GPGSV,1,1,03,01,10,000,45,02,30,000,35,03,09,000,99,1"),
            sentence("GPGSV,1,1,01,01,20,000,55,4"),
            sentence("GBGSV,1,1,01,01,20,000,65,7"),
            rmc("000000.50"),
            sentence("GPGSV,1,1,01,01,30,000,30,8"),
            rmc("000001.50"),
            sentence("GPGSV,1,1,01,04,30,000,,1"),
        )
        self.assertEqual(report["overall"], {
            "cn0_mean_dbhz": 40.0,
            "cn0_max_dbhz": 65.0,
            "high_cn0_threshold_dbhz": 35.0,
            "satellites_above_high_cn0": {"min": 0, "p05": 0, "median": 0, "mean": 2 / 3, "max": 2},
        })
        dataset = collect_signal_series(str(self.path))
        self.assertEqual(dataset["summary"], report)
        self.assertEqual(dataset["series"], {
            "utc_s": [86399.5, 0.5, 1.5],
            "tracked_satellites": [4, 1, 1],
            "satellites_above_high_cn0": [2, 0, 0],
            "bands": {"L1": [40, None, None], "L2": [55, None, None], "L5": [None, 30, None]},
        })
        filtered = collect_signal_series(self.path, elevation_mask_deg=0, constellations=("GPS",))
        self.assertEqual(filtered["summary"]["overall"]["cn0_max_dbhz"], 99.0)
        self.assertEqual(filtered["series"]["satellites_above_high_cn0"], [2, 0, 0])

    def test_gga_fallback_without_rmc(self) -> None:
        gsv = sentence("GPGSV,1,1,01,01,30,000,32,1")
        report = self.analyze(gsv, gga(), gsv, gga("120001"), gsv)
        self.assertEqual(report["counts"]["pre_epoch_gsv_sentences"], 1)
        self.assertEqual(report["counts"]["epoch_time_source"], "gga")
        self.assertEqual(report["counts"]["valid_epochs"], 2)

    def test_rmc_takes_precedence_after_first_valid_marker(self) -> None:
        report = self.analyze(
            gga(),
            sentence("GPGSV,1,1,01,01,30,000,32,1"),
            rmc("120000"),
            gga("120001"),
            rmc("120002", status="V"),
            sentence("GPGSV,1,1,01,02,30,000,36,1"),
            rmc("120003", status="D"),
            sentence("GPGSV,1,1,01,02,30,000,40,1"),
        )
        self.assertEqual(report["counts"]["epoch_time_source"], "rmc")
        self.assertEqual(report["counts"]["valid_epochs"], 2)
        self.assertEqual(report["tracked_satellites"]["max"], 2)
        self.assertEqual(report["bands"]["L1"]["cn0_mean_dbhz"], 37)

    def test_invalid_utc_does_not_open_an_epoch(self) -> None:
        gsv = sentence("GPGSV,1,1,01,01,30,000,32,1")
        for bad_time in ("240000", "126000", "120061", "-10000", "1200nan", "120001e0", ""):
            with self.subTest(bad_time=bad_time):
                report = self.analyze(rmc(bad_time), gga(bad_time), gsv)
                self.assertEqual(report["status"], "no_usable_data")
                self.assertIsNone(report["counts"]["epoch_time_source"])
                self.assertEqual(report["counts"]["pre_epoch_gsv_sentences"], 1)

    def test_prn_ranges_and_unmapped_talker(self) -> None:
        ranges = {
            "GP": ("GPS", (1, 32), (33, 40)),
            "GL": ("GLONASS", (65, 99), (64, 100)),
            "GA": ("Galileo", (1, 36), (0, 37)),
            "GB": ("BDS", (1, 63), (0, 64)),
            "GQ": ("QZSS", (1, 7, 193, 199), (8, 192, 200)),
            "GI": ("IRNSS", (1, 14), (0, 15)),
        }
        lines = [rmc(), sentence("GNGSV,1,1,01,01,30,000,32,1")]
        for talker, (_, accepted, rejected) in reversed(ranges.items()):
            lines.extend(
                sentence(f"{talker}GSV,1,1,01,{prn},30,000,32,1")
                for prn in (*accepted, *rejected)
            )
        report = self.analyze(*lines)
        self.assertEqual(list(report["constellations"]), [value[0] for value in ranges.values()])
        for constellation, accepted, _ in ranges.values():
            with self.subTest(constellation=constellation):
                self.assertEqual(report["constellations"][constellation]["tracked_max"], len(accepted))
        self.assertEqual(report["counts"]["filtered_prn_observations"], 13)
        self.assertEqual(report["counts"]["unmapped_talker_gsv"], 1)
        self.assertEqual(report["tracked_satellites"]["max"], 14)
        self.assertEqual(report["bands"]["L1"]["observation_count"], 10)
        self.assertEqual(report["bands"]["L5"]["observation_count"], 4)

    def test_missing_and_unmapped_signals_have_no_band(self) -> None:
        report = self.analyze(
            rmc(),
            sentence("GPGSV,2,1,05,01,10,000,1,02,20,000,2,03,30,000,3,04,40,000,4"),
            sentence("GPGSV,2,2,05,05,10,000,5"),
            sentence("GBGSV,1,1,01,08,10,000,40,7"),
            sentence("GAGSV,1,1,01,01,20,000,35,3"),
            sentence("GQGSV,1,1,01,01,30,000,30,A"),
            sentence("GIGSV,1,1,01,01,40,000,25,4"),
            sentence("GLGSV,1,1,01,65,50,000,45,"),
        )
        for band in report["bands"].values():
            self.assertEqual(band["observation_count"], 0)
            self.assertIsNone(band["cn0_mean_dbhz"])
            self.assertIsNone(band["low_cn0_ratio_pct"])
        self.assertEqual(report["constellations"]["GPS"]["observation_count"], 5)
        self.assertEqual(report["constellations"]["GPS"]["cn0_mean_dbhz"], 3)
        self.assertEqual(report["tracked_satellites"]["max"], 10)

    def test_elevation_mask_and_cn0_presence(self) -> None:
        lines = (
            rmc(),
            sentence("GPGSV,2,1,07,01,09,000,20,02,10,000,30,03,,000,40,04,00,000,50,1"),
            sentence("GPGSV,2,2,07,05,20,000,0,06,20,000,,07,20,000,nan,1"),
            rmc("120001"),
            sentence("GBGSV,1,1,01,08,05,000,0,1"),
        )
        for mask, observations, mean_dbhz in ((10, 1, 30), (0, 4, 35)):
            with self.subTest(mask=mask):
                report = self.analyze(*lines, elevation_mask_deg=mask)
                self.assertEqual(report["counts"]["valid_epochs"], 2)
                self.assertEqual(report["tracked_satellites"]["max"], 7)
                self.assertEqual(report["bands"]["L1"]["epoch_count"], 1)
                self.assertEqual(report["bands"]["L1"]["observation_count"], observations)
                self.assertEqual(report["bands"]["L1"]["cn0_mean_dbhz"], mean_dbhz)
                self.assertEqual(report["constellations"]["BDS"]["epoch_count"], 1)
                self.assertIsNone(report["constellations"]["BDS"]["cn0_mean_dbhz"])

    def test_checksum_failures_include_non_gsv_sentences(self) -> None:
        gsv = sentence("GPGSV,1,1,01,01,30,000,32,1")
        report = self.analyze(
            "log header", "$GNTXT,broken*ZZ", rmc() + "A", gsv, gga(), gsv + "A", "$GNTXT,no_checksum", gsv,
        )
        self.assertEqual(report["counts"], {
            "lines_total": 8, "gsv_sentences": 3, "checksum_failures": 4,
            "unmapped_talker_gsv": 0, "filtered_prn_observations": 0,
            "pre_epoch_gsv_sentences": 1, "valid_epochs": 1, "epoch_time_source": "gga",
        })
        self.assertEqual(report["bands"]["L1"]["observation_count"], 1)

    def test_bds_signal_extraction_does_not_require_epoch_or_known_band(self) -> None:
        self.path.write_text("\n".join((
            sentence("GBGSV,1,1,02,08,10,000,,63,30,000,30,a2"),
            sentence("GBGSV,1,1,01,8,05,000,25,7"),
            sentence("GBGSV,1,1,01,64,30,000,30,1"),
            sentence("GBGSV,1,1,01,09,20,000,5"),
            sentence("GBGSV,1,1,01,08,20,000,40,2") + "A",
            sentence("GAGSV,1,1,01,08,20,000,40,1"),
            sentence("GBGSV,1,1,01,08,20,000,40,"),
        )), encoding="utf-8")
        self.assertEqual(extract_bds_gsv_signals(str(self.path)), {"C08": {"A", "7"}, "C63": {"A"}})

    def test_no_usable_data(self) -> None:
        for lines, source in (((), None), ((gga(),), "gga"), (("plain text",), None)):
            with self.subTest(lines=lines):
                report = self.analyze(*lines)
                self.assertEqual(report["status"], "no_usable_data")
                self.assertEqual(report["counts"]["valid_epochs"], 0)
                self.assertEqual(report["counts"]["epoch_time_source"], source)
                self.assertTrue(all(value is None for value in report["tracked_satellites"].values()))
                self.assertEqual(report["constellations"], {})
                self.assertIsNone(report["overall"]["cn0_mean_dbhz"])
                self.assertIsNone(report["overall"]["cn0_max_dbhz"])
                self.assertTrue(all(value is None for value in report["overall"]["satellites_above_high_cn0"].values()))
                self.assertEqual(report["windows"], {
                    "startup_window_s": 60.0,
                    "low_tracked_threshold": 6,
                    "time_span": {"start_utc_s": None, "end_utc_s": None, "duration_s": None},
                    "startup": None,
                    "degraded_window_count": 0,
                    "degraded": [],
                })
                self.assertEqual(collect_signal_series(self.path)["series"], {
                    "utc_s": [], "tracked_satellites": [], "satellites_above_high_cn0": [],
                    "bands": {"L1": [], "L2": [], "L5": []},
                })

    def test_startup_window_includes_boundary_and_excludes_later_epochs(self) -> None:
        report = self.analyze(
            rmc("115959"),
            *gps_epoch("120000", [20, 40, None]),
            *gps_epoch("120030", [50]),
            *gps_epoch("120100", [None, None]),
            *gps_epoch("120100.1256", [10] * 6),
        )
        windows = report["windows"]
        self.assertEqual(windows["time_span"], {
            "start_utc_s": 43200.0, "end_utc_s": 43260.1256, "duration_s": 60.126,
        })
        self.assertEqual(windows["startup"], {
            "start_utc_s": 43200.0, "end_utc_s": 43260.0, "duration_s": 60.0,
            "epoch_count": 3, "tracked_min": 1, "tracked_mean": 2.0,
            "cn0_mean_dbhz": 40.0, "low_cn0_ratio_pct": 100 / 3,
        })

    def test_degraded_windows_group_valid_epochs_and_split_on_healthy_epochs(self) -> None:
        windows = self.analyze(
            *gps_epoch("120000", [None] * 5),
            *gps_epoch("120001", [32] * 6),
            *gps_epoch("120002", [25] * 6),
            rmc("120003"),
            *gps_epoch("120009", [40] * 4),
            *gps_epoch("120010", [32] * 6),
            *gps_epoch("120011", [31] * 6),
            low_cn0_threshold_dbhz=32,
        )["windows"]
        self.assertEqual(windows["degraded_window_count"], 3)
        self.assertEqual(windows["degraded"], [
            {
                "start_utc_s": 43200.0, "end_utc_s": 43200.0, "duration_s": 0.0,
                "epoch_count": 1, "reasons": ["low_tracked_satellites"], "tracked_min": 5,
                "tracked_mean": 5.0, "cn0_min_dbhz": None, "cn0_mean_dbhz": None,
            },
            {
                "start_utc_s": 43202.0, "end_utc_s": 43209.0, "duration_s": 7.0,
                "epoch_count": 2, "reasons": ["low_cn0", "low_tracked_satellites"], "tracked_min": 4,
                "tracked_mean": 5.0, "cn0_min_dbhz": 25.0, "cn0_mean_dbhz": 32.5,
            },
            {
                "start_utc_s": 43211.0, "end_utc_s": 43211.0, "duration_s": 0.0,
                "epoch_count": 1, "reasons": ["low_cn0"], "tracked_min": 6,
                "tracked_mean": 6.0, "cn0_min_dbhz": 31.0, "cn0_mean_dbhz": 31.0,
            },
        ])

    def test_windows_unwrap_midnight_with_no_eligible_cn0(self) -> None:
        windows = self.analyze(*gps_epoch("235958", [None]), *gps_epoch("000002", [None]))["windows"]
        self.assertEqual(windows["time_span"], {
            "start_utc_s": 86398.0, "end_utc_s": 86402.0, "duration_s": 4.0,
        })
        self.assertEqual(windows["startup"], {
            **windows["time_span"], "epoch_count": 2, "tracked_min": 1, "tracked_mean": 1.0,
            "cn0_mean_dbhz": None, "low_cn0_ratio_pct": None,
        })
        self.assertEqual(windows["degraded"][0]["duration_s"], 4.0)

    def test_degraded_window_cap_prefers_length_then_earlier_start(self) -> None:
        lines = []
        for second in range(44):
            cn0_values = [40] * 6 if second % 2 and second < 43 else [40]
            lines.extend(gps_epoch(f"1200{second:02d}", cn0_values))
        windows = self.analyze(*lines)["windows"]
        self.assertEqual(windows["degraded_window_count"], 22)
        self.assertEqual(len(windows["degraded"]), 20)
        self.assertEqual(
            [window["start_utc_s"] for window in windows["degraded"]],
            [43200.0 + second for second in (*range(0, 38, 2), 42)],
        )
        self.assertEqual(windows["degraded"][-1]["epoch_count"], 2)

    def test_constellation_filter_and_threshold(self) -> None:
        report = self.analyze(
            rmc(),
            sentence("GPGSV,1,1,01,01,30,000,32,1"),
            sentence("GBGSV,1,1,01,08,30,000,42,1"),
            sentence("GAGSV,1,1,01,01,30,000,44,6"),
            low_cn0_threshold_dbhz=43, constellations=("BDS", "GPS", "BDS"),
        )
        self.assertEqual(report["options"]["constellations"], ["GPS", "BDS"])
        self.assertEqual(list(report["constellations"]), ["GPS", "BDS"])
        self.assertEqual(report["bands"]["L1"]["low_cn0_ratio_pct"], 100)
        self.assertEqual(report["tracked_satellites"]["max"], 2)

    def test_invalid_options_and_path(self) -> None:
        self.path.touch()
        invalid_options = {
            "elevation_mask_deg": [-1, 90, float("nan"), True, "10"],
            "low_cn0_threshold_dbhz": [-1, float("inf"), False, "30"],
            "constellations": [("SBAS",), "GPS", {"GPS"}, (None,), ()],
        }
        for option, values in invalid_options.items():
            for value in values:
                with self.subTest(option=option, value=value):
                    with self.assertRaisesRegex(SignalInputError, option):
                        analyze_signal(self.path, **{option: value})
        for path in (self.path.parent, self.path.with_name("missing.txt")):
            with self.subTest(path=path):
                with self.assertRaises(SignalInputError):
                    analyze_signal(path)
        with self.assertRaisesRegex(SignalInputError, "low_cn0_threshold_dbhz"):
            collect_signal_series(self.path, low_cn0_threshold_dbhz=-1)

    def test_embedded_rmc_after_binary_prefix_advances_gsv_epochs(self) -> None:
        binary_prefix = "X\x13\xde$\x18\xd3\x00"
        noise_line = "\x13\xde$random_binary_dollar"
        report = self.analyze(
            rmc("000001.00"),
            sentence("GPGSV,1,1,01,01,30,000,40,1"),
            noise_line,
            binary_prefix + rmc("000002.00"),
            sentence("GPGSV,1,1,01,01,30,000,42,1"),
        )
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["counts"]["valid_epochs"], 2)
        self.assertEqual(report["counts"]["checksum_failures"], 0)


if __name__ == "__main__":
    unittest.main()
