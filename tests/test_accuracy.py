"""Tests for trajectory matching, static accuracy and the report contract."""

from __future__ import annotations

import io
import json
import math
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fae import accuracy
from fae.accuracy import AccuracyInputError, evaluate_accuracy
from fae.nmea import checksum
from tests.schema_contract import assert_matches_schema
from tests.test_cli import run

SCHEMA_PATH = ROOT / "docs" / "schemas" / "accuracy-output.schema.json"
ESTIMATE_PATH = Path("estimate.nmea")
TRUTH_PATH = Path("truth.txt")
HEADING_PATH = Path("heading.nmea")
SCENES_PATH = Path("scenes.log")


def _nmea_coordinate(value: float, width: int) -> str:
    degrees = int(abs(value))
    return f"{degrees:0{width}d}{(abs(value) - degrees) * 60:012.9f}"


def _equatorial_longitude(east_m: float) -> float:
    return math.degrees(east_m / 6378137.0)


def _gga(
    time: str,
    longitude: float = 0.0,
    *,
    latitude: float = 0.0,
    quality: int = 4,
    altitude: float = 0.0,
    geoid: float = 0.0,
) -> str:
    lat, lon = _nmea_coordinate(latitude, 2), _nmea_coordinate(longitude, 3)
    north_south = "S" if latitude < 0 else "N"
    east_west = "W" if longitude < 0 else "E"
    payload = (
        f"GNGGA,{time},{lat},{north_south},{lon},{east_west},"
        f"{quality},18,0.8,{altitude},M,{geoid},M,,"
    )
    return f"${payload}*{checksum(payload)}"


def _pashr(time: str, heading_deg: float) -> str:
    payload = f"PASHR,{time},{heading_deg},T"
    return f"${payload}*{checksum(payload)}"


def _rmc(time: str, knots: float) -> str:
    payload = f"GNRMC,{time},A,0000,N,00000,E,{knots},0"
    return f"${payload}*{checksum(payload)}"


def _input_files(
    estimate: list[str] | bytes, truth: list[str] | None, *, estimate_path: Path = ESTIMATE_PATH,
    extra_files: dict[Path, bytes] | None = None,
):
    estimate_bytes = estimate if isinstance(estimate, bytes) else "\n".join(estimate).encode("ascii")
    files = {estimate_path: estimate_bytes, **(extra_files or {})}
    if truth is not None:
        files[TRUTH_PATH] = "\n".join(truth).encode("ascii")

    def open_file(path: Path, mode: str = "r", **options):
        if path not in files:
            raise FileNotFoundError(path)
        source = io.BytesIO(files[path])
        return source if mode == "rb" else io.TextIOWrapper(source, **options)

    return patch.object(Path, "open", autospec=True, side_effect=open_file)


class AccuracyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))

    def evaluate(
        self, estimate: list[str] | bytes, truth: list[str] | None = None,
        *, estimate_path: Path = ESTIMATE_PATH, extra_files: dict[Path, bytes] | None = None, **options,
    ) -> dict:
        if truth is not None:
            options["truth_path"] = TRUTH_PATH
        with _input_files(estimate, truth, estimate_path=estimate_path, extra_files=extra_files):
            result = evaluate_accuracy(estimate_path, **options)
        assert_matches_schema(self, json.loads(json.dumps(result, allow_nan=False)), self.schema)
        return result

    def test_dynamic_truth_detects_sixty_meter_excursion(self) -> None:
        estimate = [
            _gga("105621.400", _equatorial_longitude(0.0)),
            _gga("105622.400", _equatorial_longitude(72.0), quality=5),
            _gga("105623.400", _equatorial_longitude(85.0)),
            _gga("105624.400", _equatorial_longitude(30.0)),
        ]
        truth = [
            _gga("105621.400", _equatorial_longitude(0.0)),
            _gga("105622.405", _equatorial_longitude(12.0)),
            _gga("105623.395", _equatorial_longitude(25.0)),
            _gga("105624.400", _equatorial_longitude(30.0)),
        ]
        result = self.evaluate(estimate, truth, error_threshold_m=50.0)

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["input_format"], "nmea")
        self.assertIsNone(result["mode"])
        self.assertIsNone(result["mode_metrics"])
        self.assertEqual(result["reference"]["format"], "nmea")
        self.assertEqual(result["input"]["matched_epochs"], 4)
        self.assertEqual(
            result["overall"]["horizontal_m"],
            {
                "count": 4, "rms": 42.426, "p50": 30.0, "p68": 60.0, "p95": 60.0,
                "p99": 60.0, "max": 60.0, "sigma1": 60.0, "sigma2": 60.0, "sigma3": 60.0,
            },
        )
        self.assertEqual(result["excursions"], [{
            "start_utc": "10:56:22.400",
            "end_utc": "10:56:23.400",
            "duration_s": 1.0,
            "epoch_count": 2,
            "max_horizontal_m": 60.0,
            "qualities": ["rtk_fixed", "rtk_float"],
        }])

    def test_interpolation_removes_motion_bias_between_truth_epochs(self) -> None:
        speed_mps, offset_s, injected_error_m = 20.0, 0.02, 0.6
        estimate = [
            _gga(f"12000{second}.020", _equatorial_longitude(speed_mps * (second + offset_s) + injected_error_m))
            for second in range(3)
        ]
        truth = []
        for tick in range(22):
            time = f"12000{tick // 10}.{tick % 10}"
            truth.extend((_gga(time, _equatorial_longitude(speed_mps * tick / 10)), _pashr(time, 90.0)))
        with _input_files(estimate, truth):
            preloaded = accuracy.load_truth(TRUTH_PATH)

        for use_preloaded in (False, True):
            with self.subTest(use_preloaded=use_preloaded):
                result = (
                    self.evaluate(estimate, preloaded_truth=preloaded) if use_preloaded
                    else self.evaluate(estimate, truth)
                )
                self.assertEqual(result["input"]["matched_epochs"], 3)
                self.assertEqual(result["overall"]["horizontal_m"]["rms"], injected_error_m)
                self.assertEqual(result["overall"]["along_track_m"]["rms"], injected_error_m)

    def test_interpolates_position_motion_without_changing_ort_heading_matching(self) -> None:
        estimate = [_gga("120000.500", altitude=20.0), _rmc("120000.500", 20.0)]
        truth = [
            _gga("120000.000", altitude=10.0), _pashr("120000.000", 359.0), _rmc("120000.000", 10.0),
            _gga("120001.000", altitude=30.0), _pashr("120001.000", 1.0),
        ]
        headings = {HEADING_PATH: _pashr("120000.500", 0.0).encode("ascii")}
        for last_speed in ([_rmc("120001.000", 30.0)], []):
            with self.subTest(has_both_speeds=bool(last_speed)):
                result = self.evaluate(
                    estimate, truth + last_speed, extra_files=headings, heading_path=HEADING_PATH,
                    mode="ort", time_tolerance_s=0.5,
                )
                self.assertEqual(result["overall"]["heading_deg"]["rms"], 0.0)
                self.assertEqual(result["overall"]["vertical_abs_m"]["rms"], 0.0)
                if last_speed:
                    self.assertEqual(result["overall"]["speed_mps"]["rms"], 0.0)
                else:
                    self.assertIsNone(result["overall"]["speed_mps"])
                self.assertEqual(result["mode_metrics"]["heading_rms_deg"], 1.0)

    def test_truth_gap_matches_only_nearby_endpoints(self) -> None:
        truth = [_gga("120000.000"), _gga("120003.000", _equatorial_longitude(60.0))]
        for time, east_m, matched in (
            ("120000.050", 0.0, True),
            ("120001.500", 30.0, False),
            ("120002.950", 60.0, True),
            ("120003.050", 60.0, True),
            ("120003.051", 60.0, False),
        ):
            with self.subTest(time=time):
                result = self.evaluate([_gga(time, _equatorial_longitude(east_m))], truth)
                self.assertEqual(result["input"]["matched_epochs"], int(matched))
                self.assertEqual(result["overall"]["horizontal_m"]["rms"], 0.0 if matched else None)

    def test_nmea_height_ignores_the_estimate_file_name(self) -> None:
        truth = [_gga("120000.000", altitude=30.0, geoid=15.0)]
        for name in ("case.dcp.nmea", "case.ppp.nmea", "case.nmea"):
            with self.subTest(name=name):
                estimate = [_gga("120000.000", altitude=30.0, geoid=15.0)]
                result = self.evaluate(estimate, truth, estimate_path=Path(name))
                self.assertEqual(result["input"]["matched_epochs"], 1)
                self.assertEqual(result["overall"]["vertical_abs_m"]["max"], 0.0)

    def test_static_reference_reports_large_fixed_errors_by_quality(self) -> None:
        estimate = [
            _gga("120000.000", quality=1, geoid=2.0),
            _gga("120001.000", _equatorial_longitude(60.0), altitude=-3.0, geoid=2.0),
            _gga("120002.000", _equatorial_longitude(120.0), altitude=2.0, geoid=2.0),
            _gga("120003.000", quality=0),
            _gga("120004.000").split("*")[0] + "*XX",
        ]
        result = self.evaluate(estimate, static_lla=(0.0, 0.0, 2.0))

        self.assertEqual(result["reference"], {
            "mode": "static_point", "path": None, "format": None, "static_lla": [0.0, 0.0, 2.0],
        })
        self.assertEqual(result["input"]["nmea_epochs"], 3)
        self.assertIsNone(result["input"]["truth_epochs"])
        self.assertEqual(result["by_quality"], {
            "rtk_fixed": {"count": 2, "h_rms_m": 94.868, "h_p95_m": 117.0, "h_max_m": 120.0},
            "single_point": {"count": 1, "h_rms_m": 0.0, "h_p95_m": 0.0, "h_max_m": 0.0},
        })
        self.assertEqual(result["overall"]["vertical_abs_m"]["max"], 3.0)
        self.assertEqual(result["excursions"], [])

    def test_midnight_and_unmatched_fixes_split_excursions(self) -> None:
        longitude = _equatorial_longitude(60.0)
        estimate = [
            _gga("235959.950", longitude),
            _gga("000000.025", longitude),
            _gga("000000.300", longitude),
            _gga("000001.300", longitude),
        ]
        truth = [_gga("000000.000"), _gga("000001.300")]
        result = self.evaluate(estimate, truth, error_threshold_m=50.0)

        self.assertEqual(result["input"]["matched_epochs"], 3)
        self.assertEqual(result["input"]["unmatched_nmea_epochs"], 1)
        self.assertEqual([
            (span["start_utc"], span["end_utc"], span["duration_s"], span["epoch_count"])
            for span in result["excursions"]
        ], [
            ("23:59:59.950", "00:00:00.025", 0.075, 2),
            ("00:00:01.300", "00:00:01.300", 0.0, 1),
        ])

    def test_threshold_uses_unrounded_error(self) -> None:
        estimate = [
            _gga("120000.000", _equatorial_longitude(49.9998)),
            _gga("120001.000", _equatorial_longitude(50.0002)),
        ]
        result = self.evaluate(
            estimate, static_lla=(0.0, 0.0, 0.0), error_threshold_m=50.0
        )

        self.assertEqual(len(result["excursions"]), 1)
        excursion = result["excursions"][0]
        self.assertEqual(excursion["start_utc"], "12:00:01.000")
        self.assertEqual(excursion["epoch_count"], 1)
        self.assertEqual(excursion["max_horizontal_m"], 50.0)

    def test_direct_truth_formats_resolve_and_convert_gps_time_and_height(self) -> None:
        estimate = [_gga("000001.000", -121.5, latitude=31.25, altitude=30.0, geoid=15.0)]
        pos320 = "604819.000 31.25 -121.5 45 90 0 0 0 0 0 0"
        ie = "604819.000 31 15 0 -121 30 0 30 90 0 0 0 0 0 0"
        for requested, row, resolved in (
            ("auto", pos320, "pos320"), ("pos320", pos320, "pos320"),
            ("auto", ie, "ie"), ("100c", ie, "ie"), ("ie", ie, "ie"),
        ):
            with self.subTest(truth_format=requested, resolved=resolved):
                result = self.evaluate(estimate, ["truth header", row], truth_format=requested)
                self.assertEqual(result["reference"]["format"], resolved)
                self.assertEqual(result["input"]["matched_epochs"], 1)
                self.assertEqual(result["overall"]["horizontal_m"]["max"], 0.0)
                self.assertEqual(result["overall"]["vertical_abs_m"]["max"], 0.0)

        equatorial_pos320 = "604819.000 0 0 0 0 0 0 0 0 0 0"
        result = self.evaluate([_gga("000001.000")], [equatorial_pos320])
        self.assertEqual(result["reference"]["format"], "pos320")
        self.assertEqual(result["overall"]["horizontal_m"]["max"], 0.0)

    def test_no_matches_has_null_metrics(self) -> None:
        result = self.evaluate([_gga("120000.000")], [_gga("120001.000")])

        self.assertEqual(result["status"], "no_matched_epochs")
        self.assertEqual(result["input"]["matched_epochs"], 0)
        self.assertEqual(result["input"]["unmatched_nmea_epochs"], 1)
        for key in ("horizontal_m", "vertical_abs_m"):
            metrics = result["overall"][key]
            self.assertEqual(metrics["count"], 0)
            self.assertTrue(all(value is None for name, value in metrics.items() if name != "count"))
        self.assertIsNone(result["overall"]["speed_mps"])
        self.assertIsNone(result["overall"]["heading_deg"])
        self.assertIsNone(result["fixed_overall"])
        self.assertIsNone(result.get("scenes"))
        self.assertEqual(result["by_quality"], {})
        self.assertEqual(result["excursions"], [])

    def test_error_summary_interpolates_team_and_legacy_percentiles(self) -> None:
        self.assertEqual(accuracy.error_summary((100.0, 0.0), percentiles=(50, 68, 95, 99)), {
            "count": 2, "rms": 70.711, "sigma1": 68.27, "sigma2": 95.44, "sigma3": 99.74,
            "max": 100.0, "p50": 50.0, "p68": 68.0, "p95": 95.0, "p99": 99.0,
        })
        self.assertEqual(accuracy.error_summary((1e308, 1e308))["rms"], 1e308)

    def test_scenes_report_inclusive_windows_matched_fix_rate_and_error_subsets(self) -> None:
        estimate = [
            _gga("235959.500", altitude=-2), _rmc("235959.500", 6),
            _gga("000000.250", altitude=8, quality=5), _rmc("000000.250", 2),
            _gga("000001.000"),
            _gga("000002.000"), _rmc("000002.000", 8),
        ]
        truth = [
            _gga("235959.500"), _rmc("235959.500", 2), _pashr("235959.500", 359),
            _gga("000000.250"), _rmc("000000.250", 2), _pashr("000000.250", 10),
            _gga("000002.000"),
        ]
        scene_file = (
            "# Scene file\n\n0,GPST,00:00:17.500,000018.250,跨午夜\n"
            "utc,000000.250,000001.500,Float\n2,utc,001000,001001,Empty\n"
        )
        headings = "\n".join((_pashr("235959.500", 1), _pashr("000000.250", 10)))
        result = self.evaluate(
            estimate, truth, scenes_path=SCENES_PATH, heading_path=HEADING_PATH,
            extra_files={SCENES_PATH: scene_file.encode("gb18030"), HEADING_PATH: headings.encode("ascii")},
        )

        self.assertEqual(result["overall"]["speed_mps"]["count"], 2)
        self.assertEqual(result["overall"]["speed_mps"]["max"], 2.058)
        self.assertEqual(result["overall"]["heading_deg"]["rms"], 1.414)
        self.assertEqual(result["overall"]["vertical_abs_m"]["sigma1"], 4.192)
        fixed = result["fixed_overall"]
        self.assertEqual((fixed["matched_epochs"], fixed["fixed_rate_valid_pct"]), (2, 66.667))
        self.assertEqual(fixed["speed_mps"]["count"], 1)
        self.assertEqual(fixed["heading_deg"]["max"], 2.0)
        self.assertEqual(fixed["vertical_m"]["max"], 2.0)

        wrapped, floating, empty = result["scenes"]
        self.assertEqual((wrapped["name"], wrapped["start_utc"], wrapped["end_utc"]), (
            "跨午夜", "23:59:59.500", "00:00:00.250",
        ))
        self.assertEqual((wrapped["matched_epochs"], wrapped["fixed_rate_valid_pct"]), (2, 50.0))
        self.assertEqual(wrapped["all"]["vertical_m"]["p50"], 5.0)
        self.assertEqual(wrapped["fixed"]["speed_mps"]["rms"], 2.058)
        self.assertEqual(wrapped["fixed"]["heading_deg"]["max"], 2.0)
        self.assertEqual((floating["matched_epochs"], floating["fixed_rate_valid_pct"]), (1, 0.0))
        self.assertIsNone(floating["fixed"])
        self.assertEqual((empty["matched_epochs"], empty["fixed_rate_valid_pct"]), (0, None))
        self.assertIsNone(empty["fixed"])
        self.assertEqual(empty["all"]["horizontal_m"]["count"], 0)
        self.assertIsNone(empty["all"]["speed_mps"])

    def test_scene_contains_fractional_point_after_unwrapping_midnight(self) -> None:
        estimate = [_gga("235959.900"), _gga("000000.100"), _gga("000000.101")]
        result = self.evaluate(
            estimate, static_lla=(0, 0, 0), scenes_path=SCENES_PATH,
            extra_files={SCENES_PATH: b"utc,000000.100,000000.100,Point\n"},
        )
        self.assertEqual(result["scenes"][0]["matched_epochs"], 1)

    def test_scene_loader_decodes_bom_and_rejects_invalid_rows(self) -> None:
        with _input_files([], None, extra_files={
            SCENES_PATH: "1,gpst,000017.500,00:00:19,起点\n".encode("utf-8-sig"),
        }):
            scene, = accuracy.load_scenes(SCENES_PATH, leap_seconds=17)
        self.assertEqual((scene.name, scene.start_s, scene.end_s), ("起点", 0.5, 2.0))
        for row in (
            "utc,120000,noon", "gps,120000,120001,Site", "utc,126000,120001,Site",
            "utc,120000,120001,", "utc,12:0000,120001,Site", "utc,120000,120060,Site",
        ):
            with self.subTest(row=row), _input_files([], None, extra_files={SCENES_PATH: f"\n# comment\n{row}".encode()}):
                with self.assertRaisesRegex(AccuracyInputError, "scene.*line 3"):
                    accuracy.load_scenes(SCENES_PATH)
        with _input_files([], None), self.assertRaisesRegex(AccuracyInputError, "Cannot read scene"):
            accuracy.load_scenes(SCENES_PATH)

    def test_ppp_cli_reports_sustained_convergence_and_step_jumps(self) -> None:
        estimate = [
            _gga(time, _equatorial_longitude(east_m))
            for time, east_m in (
                ("120000", 1.2), ("120010", 0.2), ("120020", 0.1),
                ("120030", 0.3), ("120040", 0.2), ("120041", 1.7),
            )
        ]
        with _input_files(estimate, None):
            code, output, error = run([
                "accuracy", "--input", str(ESTIMATE_PATH), "--input-format", "nmea",
                "--static-lla", "0,0,0", "--mode", "ppp",
            ])
        self.assertEqual((code, error), (0, ""))
        result = json.loads(output)
        assert_matches_schema(self, result, self.schema)
        self.assertEqual(result["mode"], "ppp")
        self.assertEqual(result["mode_metrics"], {
            "convergence_threshold_m": 0.5,
            "convergence_window_s": 30.0,
            "converged": True,
            "convergence_time_s": 10.0,
            "step_jump_threshold_m": 0.5,
            "step_jump_count": 2,
            "max_step_jump_m": 1.5,
        })

    def test_ppp_unmatched_epoch_breaks_convergence_and_step_comparison(self) -> None:
        estimate = [_gga(time) for time in ("120000", "120010", "120020", "120030", "120040")]
        truth = [_gga(time) for time in ("120000", "120010", "120030", "120040")]
        result = self.evaluate(estimate, truth, mode="ppp", convergence_window_s=20.0)
        self.assertFalse(result["mode_metrics"]["converged"])
        self.assertIsNone(result["mode_metrics"]["convergence_time_s"])
        self.assertEqual(result["mode_metrics"]["step_jump_count"], 0)
        self.assertIsNone(result["mode_metrics"]["max_step_jump_m"])

    def test_ort_heading_matching_wraps_across_north_for_each_truth_format(self) -> None:
        estimate = [_gga("000001.000"), _pashr("000001.000", 359.0), _pashr("000003.000", 42.0)]
        for truth_format, truth in (
            ("nmea", [_gga("000001.000"), _pashr("000001.050", 1.0)]),
            ("pos320", ["19.050 0 0 0 0 0 0 0 0 0 1.0"]),
            ("ie", ["19.050 0 0 0 0 0 0 0 0 0 0 0 0 0 1.0"]),
        ):
            with self.subTest(truth_format=truth_format):
                result = self.evaluate(estimate, truth, truth_format=truth_format, mode="ort")
                self.assertEqual(result["mode_metrics"], {
                    "estimate_heading_epochs": 2, "heading_availability_pct": 100.0,
                    "matched_heading_epochs": 1, "heading_rms_deg": 2.0,
                    "heading_p95_deg": 2.0, "heading_max_deg": 2.0,
                })

        result = self.evaluate(estimate, ["19.0 0 0 0 0 0 0 0 0 0 NaN"], mode="ort")
        self.assertEqual(result["mode_metrics"], {
            "estimate_heading_epochs": 2, "heading_availability_pct": 0.0,
            "matched_heading_epochs": 0, "heading_rms_deg": None,
            "heading_p95_deg": None, "heading_max_deg": None,
        })

    def test_ie_truth_uses_heading_column_from_header(self) -> None:
        estimate = [_gga("000001.000"), _pashr("000001.000", 195.0)]
        truth = [
            "GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL",
            "(sec) (+/-D M S) (+/-D M S) (m) (deg) (deg) (deg) (m/s) (m/s) (m/s) (m)",
            "19.000 0 0 0 0 0 0 0.0 -165.0 0.5 1.0 1 0.0 0.0 0.0 0.0",
        ]
        result = self.evaluate(estimate, truth, truth_format="ie", mode="ort")
        self.assertEqual(result["mode_metrics"], {
            "estimate_heading_epochs": 1, "heading_availability_pct": 100.0,
            "matched_heading_epochs": 1, "heading_rms_deg": 0.0,
            "heading_p95_deg": 0.0, "heading_max_deg": 0.0,
        })

    def test_ort_heading_availability_uses_matched_position_count(self) -> None:
        times = ("000001", "000002", "000003")
        headings = [_pashr(times[0], 359.0), _pashr(times[1], 42.0)]
        truth = [_gga(time) for time in times] + headings
        for position_count, availability in ((0, None), (1, 200.0), (3, 66.67)):
            with self.subTest(position_count=position_count):
                estimate = [_gga(time) for time in times[:position_count]]
                estimate += [_gga("000005"), *headings, _pashr(times[2], float("nan"))]
                result = self.evaluate(estimate, truth, mode="ort")
                self.assertEqual(result["input"]["matched_epochs"], position_count)
                self.assertEqual(result["mode_metrics"]["estimate_heading_epochs"], 2)
                self.assertEqual(result["mode_metrics"]["matched_heading_epochs"], 2)
                self.assertEqual(result["mode_metrics"]["heading_availability_pct"], availability)

    def test_ort_heading_path_reads_separate_tra_file(self) -> None:
        import tempfile

        tra_payload = "GNTRA,000001.000,359.0,1.0,0.0,4,20,0.0,"
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            estimate = root / "case.dcp.nmea"
            heading = root / "case.ort.nmea"
            truth = root / "truth.nmea"
            estimate.write_text(_gga("000001.000") + "\n", encoding="ascii")
            heading.write_text(
                f"${tra_payload}*{checksum(tra_payload)}\n"
                f"$GNTRA,,,,,0,,,*{checksum('GNTRA,,,,,0,,,')}\n",
                encoding="ascii",
            )
            truth.write_text(f"{_gga('000001.000')}\n{_pashr('000001.000', 1.0)}\n", encoding="ascii")

            result = evaluate_accuracy(estimate, truth_path=truth, heading_path=heading, mode="ort")
            assert_matches_schema(self, json.loads(json.dumps(result, allow_nan=False)), self.schema)
            self.assertEqual(result["mode_metrics"], {
                "estimate_heading_epochs": 1, "heading_availability_pct": 100.0,
                "matched_heading_epochs": 1, "heading_rms_deg": 2.0,
                "heading_p95_deg": 2.0, "heading_max_deg": 2.0,
            })
            with self.assertRaisesRegex(AccuracyInputError, "Cannot read heading input"):
                evaluate_accuracy(estimate, truth_path=truth, heading_path=root / "missing.ort.nmea", mode="ort")

    def test_rtk_reports_fixed_rate_and_matched_fixed_p95(self) -> None:
        estimate = [
            _gga("120000", _equatorial_longitude(1.0)),
            _gga("120001", _equatorial_longitude(3.0)),
            _gga("120002", _equatorial_longitude(9.0), quality=5),
            _gga("120003"),
        ]
        truth = [_gga(time) for time in ("120000", "120001", "120002")]
        result = self.evaluate(estimate, truth, mode="rtk")
        self.assertEqual(result["mode_metrics"], {
            "fixed_epochs": 3, "fixed_rate_pct": 75.0, "fixed_h_p95_m": 2.9,
        })

        empty = self.evaluate([], static_lla=(0.0, 0.0, 0.0), mode="rtk")
        self.assertEqual(empty["mode_metrics"], {
            "fixed_epochs": 0, "fixed_rate_pct": None, "fixed_h_p95_m": None,
        })

    def test_ie_height_header_controls_geoid_adjustment(self) -> None:
        # Estimate GGA has orthometric altitude 8.8 m and geoid -6.3 m -> ellipsoidal 2.5 m.
        estimate = [_gga("120000", altitude=8.8, geoid=-6.3)]
        row_ell = "43218.000 0 0 0.0 0 0 0.0 2.5 0.0 0.0 0.0 1 0.0 0.0 0.0 8.8"
        row_msl = "43218.000 0 0 0.0 0 0 0.0 8.8 0.0 0.0 0.0 1 0.0 0.0 0.0 2.5"
        cases = (
            ("ie_hell_header", ["GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL", row_ell]),
            ("ie_hmsl_header", ["GPSTime Latitude Longitude H-MSL Heading Pitch Roll Q VNorth VEast VUp H-Ell", row_msl]),
            ("ie_no_header", [row_msl]),
        )
        for label, truth_lines in cases:
            with self.subTest(case=label):
                result = self.evaluate(estimate, truth_lines, truth_format="ie")
                self.assertEqual(result["status"], "ok")
                self.assertAlmostEqual(result["overall"]["vertical_abs_m"]["rms"], 0.0, places=3)

    def test_along_and_cross_track_errors_project_enu_onto_reference_heading(self) -> None:
        # 3 m east and ~4 m north on the equator (meridional radius at lat=0 is ~6335439.327 m).
        north_lat = math.degrees(4.0 / 6335439.327)
        east_lon = _equatorial_longitude(3.0)
        estimate = [
            _gga("120000", longitude=east_lon, latitude=north_lat),
            _gga("120001", longitude=east_lon, latitude=north_lat),
        ]
        # Heading 0 deg (north): along=4 m, cross=3 m. Heading 90 deg (east): along=3 m, cross=4 m.
        truth_north = [
            "GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL",
            "43218.000 0 0 0.0 0 0 0.0 0.0 0.0 0.0 0.0 1 0.0 0.0 0.0 0.0",
            "43219.000 0 0 0.0 0 0 0.0 0.0 0.0 0.0 0.0 1 0.0 0.0 0.0 0.0",
        ]
        truth_east = [
            "GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL",
            "43218.000 0 0 0.0 0 0 0.0 0.0 90.0 0.0 0.0 1 0.0 0.0 0.0 0.0",
            "43219.000 0 0 0.0 0 0 0.0 0.0 90.0 0.0 0.0 1 0.0 0.0 0.0 0.0",
        ]
        scenes_bytes = b"1,utc,120000,120001,open\n"
        for label, truth_lines, expected_along, expected_cross in (
            ("north_heading", truth_north, 4.0, 3.0),
            ("east_heading", truth_east, 3.0, 4.0),
        ):
            with self.subTest(case=label):
                result = self.evaluate(
                    estimate, truth_lines, truth_format="ie",
                    extra_files={SCENES_PATH: scenes_bytes}, scenes_path=SCENES_PATH,
                )
                assert_matches_schema(self, json.loads(json.dumps(result, allow_nan=False)), self.schema)
                self.assertAlmostEqual(result["overall"]["along_track_m"]["rms"], expected_along, places=2)
                self.assertAlmostEqual(result["overall"]["cross_track_m"]["rms"], expected_cross, places=2)
                self.assertAlmostEqual(result["fixed_overall"]["along_track_m"]["rms"], expected_along, places=2)
                self.assertAlmostEqual(result["fixed_overall"]["cross_track_m"]["rms"], expected_cross, places=2)
                self.assertAlmostEqual(result["scenes"][0]["all"]["along_track_m"]["rms"], expected_along, places=2)
                self.assertAlmostEqual(result["scenes"][0]["all"]["cross_track_m"]["rms"], expected_cross, places=2)

        no_heading = self.evaluate(estimate, [_gga("120000"), _gga("120001")])
        self.assertIsNone(no_heading["overall"]["along_track_m"])
        self.assertIsNone(no_heading["overall"]["cross_track_m"])

    def test_preloaded_truth_and_scenes_match_direct_evaluation(self) -> None:
        import tempfile
        from fae.accuracy import load_scenes, load_truth

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            estimate = root / "estimate.nmea"
            truth = root / "truth.nmea"
            scenes_file = root / "scenes.log"
            estimate.write_text(_gga("120000", _equatorial_longitude(2.0)) + "\n", encoding="ascii")
            truth.write_text(f"{_gga('120000')}\n{_pashr('120000', 45.0)}\n", encoding="ascii")
            scenes_file.write_text("1,utc,120000,120000,open\n", encoding="utf-8")

            direct = evaluate_accuracy(estimate, truth_path=truth, scenes_path=scenes_file, mode="rtk")
            loaded_truth = load_truth(truth)
            loaded_scenes = load_scenes(scenes_file)
            cached = evaluate_accuracy(
                estimate, preloaded_truth=loaded_truth, preloaded_scenes=loaded_scenes, mode="rtk",
            )
            self.assertEqual(cached, direct)
            with self.assertRaisesRegex(AccuracyInputError, "headings"):
                evaluate_accuracy(estimate, preloaded_truth=loaded_truth, mode="ort")

    def test_beidou_only_gbgga_and_gbrmc_sentences_are_evaluated(self) -> None:
        gga_payload = f"GBGGA,120000.00,0000.0000000,N,{_nmea_coordinate(_equatorial_longitude(2.0), 3)},E,4,12,0.8,0.0,M,0.0,M,1.0,0000"
        rmc_payload = "GBRMC,120000.00,A,0000.0000000,N,00000.0000000,E,1.943844,90.0,271126,,,D"
        estimate = [f"${gga_payload}*{checksum(gga_payload)}", f"${rmc_payload}*{checksum(rmc_payload)}"]
        truth = [
            "GPSTime Latitude Longitude H-Ell Heading Pitch Roll Q VNorth VEast VUp H-MSL",
            "43218.000 0 0 0.0 0 0 0.0 0.0 90.0 0.0 0.0 1 0.0 1.0 0.0 0.0",
        ]
        result = self.evaluate(estimate, truth, truth_format="ie", mode="rtk")
        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["input"]["matched_epochs"], 1)
        self.assertAlmostEqual(result["overall"]["horizontal_m"]["rms"], 2.0, places=2)
        self.assertAlmostEqual(result["overall"]["speed_mps"]["rms"], 0.0, places=2)
        self.assertAlmostEqual(result["overall"]["along_track_m"]["rms"], 2.0, places=2)

    def test_invalid_inputs_are_rejected(self) -> None:
        for options, message in (
            ({}, "exactly one"),
            ({"truth_path": TRUTH_PATH, "static_lla": (0.0, 0.0, 0.0)}, "exactly one"),
            ({"static_lla": (0.0, 0.0, 0.0), "error_threshold_m": -1.0}, "positive"),
            ({"static_lla": (0.0, 0.0, 0.0), "error_threshold_m": float("nan")}, "finite"),
            ({"static_lla": (0.0, 0.0, 0.0), "time_tolerance_s": -0.1}, "non-negative"),
            ({"static_lla": (91.0, 0.0, 0.0)}, "static_lla"),
            ({"truth_path": TRUTH_PATH, "truth_format": "unsupported"}, "truth format"),
            ({"static_lla": (0.0, 0.0, 0.0), "input_format": "unknown"}, "input format"),
            ({"static_lla": (0.0, 0.0, 0.0), "stream": "unknown"}, "Unsupported positioning stream: unknown"),
            ({"static_lla": (0.0, 0.0, 0.0), "mode": "unknown"}, "mode"),
            ({"static_lla": (0.0, 0.0, 0.0), "mode": "ppp", "convergence_window_s": -1.0}, "convergence_window_s"),
            ({"static_lla": (0.0, 0.0, 0.0), "mode": "ppp", "step_jump_threshold_m": float("inf")}, "step_jump_threshold_m"),
        ):
            with self.subTest(options=options), self.assertRaisesRegex(AccuracyInputError, message):
                evaluate_accuracy(ESTIMATE_PATH, **options)


if __name__ == "__main__":
    unittest.main()
