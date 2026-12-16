"""Verify RTCM routing, byte preservation and the CLI report contract."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from fae.cli import EXIT_INPUT_ERROR, EXIT_NO_USABLE_DATA, EXIT_OK, main
from fae.split_rtcm import SplitRtcmError, split_rtcm
from tests.schema_contract import assert_matches_schema
from tests.test_rtcm import corrupt_crc, frame, message

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_PATH = ROOT / "docs" / "schemas" / "split-rtcm-output.schema.json"


class SplitRtcmTest(unittest.TestCase):
    def setUp(self) -> None:
        work_dir = self.enterContext(tempfile.TemporaryDirectory(dir=ROOT / "tests"))
        self.input_path = Path(work_dir) / "mixed.capture.bin"
        self.output_dir = Path(work_dir) / "output" / "streams"

    def split(self, stream: bytes, **options: str) -> dict[str, object]:
        self.input_path.write_bytes(stream)
        report = split_rtcm(self.input_path, self.output_dir, **options)
        self.assertEqual(report["input"], {"path": str(self.input_path), "size_bytes": len(stream)})
        return report

    def assert_outputs(self, report: dict, **expected: tuple[bytes, int]) -> None:
        filenames = set()
        for role in ("base", "rover"):
            contents, packets = expected.get(role, (b"", 0))
            path = self.output_dir / f"{self.input_path.stem}.{role}"
            self.assertEqual(
                report["outputs"][role],
                {"path": str(path) if contents else None, "bytes": len(contents), "packets": packets},
            )
            if contents:
                self.assertEqual(path.read_bytes(), contents)
                filenames.add(path.name)
        self.assertEqual({path.name for path in self.output_dir.iterdir()}, filenames)

    def test_msm4_routes_frames_and_preserves_bytes_during_resynchronization(self) -> None:
        base = [frame(message(kind)) for kind in (1005, 1006, 1074, 1084, 1094, 1104, 1114, 1124)]
        rover = [frame(message(kind)) for kind in (1077, 1127, 1019)]
        bad_crc = corrupt_crc(frame(b"X" + base[2] + b"Y"))
        bad_reserved = frame(message(1005), reserved_bits=1)
        short_payloads = frame(b"") + frame(b"\x01")
        truncated = b"\xd3\x03\xff"
        stream = (
            b"junk\xd3" + base[0] + rover[0] + bad_reserved + base[1]
            + bad_crc + rover[1] + b"".join(base[3:]) + short_payloads + truncated + rover[2]
        )
        expected_rover = (
            b"junk\xd3" + rover[0] + bad_reserved + bad_crc[:4] + bad_crc[4 + len(base[2]):]
            + rover[1] + short_payloads + truncated + rover[2]
        )
        for read_size in (1, 2, 7, 64 * 1024):
            with self.subTest(read_size=read_size), patch("fae.split_rtcm.READ_SIZE", read_size):
                report = self.split(stream, mode="msm4")
                self.assertEqual(report["status"], "ok")
                self.assertEqual(report["mode_detected"], "msm4")
                self.assert_outputs(report, base=(b"".join(base), 8), rover=(expected_rover, 3))

    def test_msm4_routes_station_descriptors_biases_and_rover_observations(self) -> None:
        for kind, role in ((1007, "base"), (1008, "base"), (1033, "base"), (1230, "base"), (1127, "rover")):
            with self.subTest(message_type=kind):
                packet = frame(message(kind))
                self.assert_outputs(self.split(packet, mode="msm4"), **{role: (packet, 1)})

    def test_msm4_accepts_classifiable_payload_length_limits(self) -> None:
        smallest = frame(message(1006)[:2])
        largest = frame(message(1077) + b"x" * 1020)
        with patch("fae.split_rtcm.READ_SIZE", 47):
            report = self.split(smallest + largest, mode="msm4")
        self.assert_outputs(report, base=(smallest, 1), rover=(largest, 1))

    def test_auto_mode_splits_as_msm4(self) -> None:
        rtcm = frame(message(1005))
        noise = b"\xde\xad\xbe\xef\xff\xff\xff\xff"
        with patch("fae.split_rtcm.READ_SIZE", 3):
            report = self.split(noise + rtcm)
        self.assertEqual(report["mode_requested"], "auto")
        self.assertEqual(report["mode_detected"], "msm4")
        self.assertEqual(report["status"], "ok")
        self.assert_outputs(report, base=(rtcm, 1), rover=(noise, 0))

    def test_empty_input_has_no_split_data_or_output_files(self) -> None:
        for mode in ("auto", "msm4"):
            with self.subTest(mode=mode):
                report = self.split(b"", mode=mode)
                self.assertEqual(report["mode_detected"], "msm4")
                self.assertEqual(report["status"], "no_split_data")
                self.assert_outputs(report)

    def test_output_rerun_does_not_keep_stale_streams(self) -> None:
        self.split(frame(message(1005)) + b"old rover")
        rtcm = frame(message(1077))
        report = self.split(rtcm, mode="msm4")
        self.assertEqual(report["status"], "ok")
        self.assert_outputs(report, rover=(rtcm, 1))
        self.assertFalse((self.output_dir / f"{self.input_path.stem}.base").exists())

    def test_input_path_cannot_be_an_output(self) -> None:
        for role in ("base", "rover"):
            with self.subTest(role=role):
                input_path = self.input_path.with_suffix(f".{role}")
                input_path.write_bytes(b"keep input")
                with self.assertRaises(SplitRtcmError):
                    split_rtcm(input_path, input_path.parent, mode="msm4")
                self.assertEqual(input_path.read_bytes(), b"keep input")

    def test_input_hard_link_cannot_be_an_output(self) -> None:
        self.input_path.write_bytes(b"keep input")
        self.output_dir.mkdir(parents=True)
        destination = self.output_dir / f"{self.input_path.stem}.rover"
        destination.hardlink_to(self.input_path)
        with self.assertRaises(SplitRtcmError):
            split_rtcm(self.input_path, self.output_dir, mode="msm4")
        self.assertEqual(self.input_path.read_bytes(), b"keep input")
        self.assertEqual(destination.read_bytes(), b"keep input")

    def test_invalid_mode_and_directory_prefix_are_rejected(self) -> None:
        self.input_path.write_bytes(b"keep input")
        for options in ({"mode": "unknown"}, {"mode": "framed"}, {"prefix": str(Path("..") / "outside")}):
            with self.subTest(options=options), self.assertRaises(SplitRtcmError):
                split_rtcm(self.input_path, self.output_dir, **options)
        self.assertFalse(self.output_dir.exists())

    def run_cli(self, *args: str) -> tuple[int, str, str]:
        with redirect_stdout(io.StringIO()) as stdout, redirect_stderr(io.StringIO()) as stderr:
            status = main([
                "split-rtcm", "--input", str(self.input_path),
                "--output-dir", str(self.output_dir), *args,
            ])
        return status, stdout.getvalue(), stderr.getvalue()

    def test_cli_writes_reports_matching_schema(self) -> None:
        schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
        rtcm = frame(message(1074))
        for options, stream, expected_status, expected_code in (
            ((), rtcm, "ok", EXIT_OK),
            (("--mode", "msm4"), rtcm, "ok", EXIT_OK),
            ((), b"plain text", "no_split_data", EXIT_NO_USABLE_DATA),
            ((), b"", "no_split_data", EXIT_NO_USABLE_DATA),
        ):
            with self.subTest(options=options, stream=stream):
                self.input_path.write_bytes(stream)
                code, stdout, stderr = self.run_cli("--prefix", "result", *options)
                self.assertEqual((code, stderr), (expected_code, ""))
                report = json.loads(stdout)
                assert_matches_schema(self, report, schema)
                self.assertEqual(report["status"], expected_status)
                self.assertEqual(report["mode_detected"], "msm4")
                for role, entry in report["outputs"].items():
                    if entry["bytes"]:
                        self.assertEqual(entry["path"], str(self.output_dir / f"result.{role}"))

    def test_cli_reports_input_errors_on_stderr(self) -> None:
        code, stdout, stderr = self.run_cli()
        self.assertEqual((code, stdout), (EXIT_INPUT_ERROR, ""))
        self.assertTrue(stderr.startswith("error: "))

        self.input_path.write_bytes(b"raw")
        self.output_dir.mkdir(parents=True)
        (self.output_dir / "alias.base").hardlink_to(self.input_path)
        code, stdout, stderr = self.run_cli("--prefix", "alias", "--mode", "msm4")
        self.assertEqual((code, stdout), (EXIT_INPUT_ERROR, ""))
        self.assertTrue(stderr.startswith("error: "))

        self.output_dir = self.input_path
        code, stdout, stderr = self.run_cli("--mode", "msm4")
        self.assertEqual((code, stdout), (EXIT_INPUT_ERROR, ""))
        self.assertTrue(stderr.startswith("error: "))


if __name__ == "__main__":
    unittest.main()
