"""Verify local tool execution and output collision checks."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fae.tool_runner import check_input_collision, run_external_tool

TEST_DIR = Path(__file__).resolve().parent


class ExternalToolTest(unittest.TestCase):
    def test_runs_command_and_observes_character_limit(self) -> None:
        command = [
            sys.executable, "-c",
            r"import sys; sys.stderr.buffer.write(b' \xc3\xa9x   tail \n'); sys.exit(7)",
        ]
        with patch("fae.tool_runner.time") as clock:
            clock.monotonic.side_effect = [2.0, 2.1236]
            result = run_external_tool(command, 5.0, max_stderr_chars=5)
        self.assertEqual(result, (7, 0.124, "éx"))

    def test_timeout_preserves_partial_stderr_when_available(self) -> None:
        command = ["tool"]
        for stderr, expected in ((b" \xff notice \n", "\ufffd notice"), (" warning ", "warning"), (None, "")):
            with (
                self.subTest(stderr=stderr),
                patch("fae.tool_runner.subprocess.run", side_effect=subprocess.TimeoutExpired(command, 1, stderr=stderr)),
                patch("fae.tool_runner.time.monotonic", side_effect=[2.0, 3.0]),
            ):
                self.assertEqual(run_external_tool(command, 1.0), (None, 1.0, expected))

    def test_launch_error_propagates(self) -> None:
        error = FileNotFoundError("missing executable")
        with patch("fae.tool_runner.subprocess.run", side_effect=error), self.assertRaises(FileNotFoundError) as raised:
            run_external_tool(["tool"], 1.0)
        self.assertIs(raised.exception, error)


class InputCollisionTest(unittest.TestCase):
    def setUp(self) -> None:
        self.work = Path(self.enterContext(tempfile.TemporaryDirectory(dir=TEST_DIR)))
        self.input_path = self.work / "input.bin"
        self.input_path.touch()

    def test_allows_distinct_existing_and_missing_paths(self) -> None:
        existing = self.work / "distinct.bin"
        existing.touch()
        for output in (existing, self.work / "new" / "output.bin"):
            with self.subTest(output=output):
                check_input_collision(output, (self.input_path,))

    def test_rejects_resolved_alias_and_hard_link(self) -> None:
        subdirectory = self.work / "nested"
        subdirectory.mkdir()
        hard_link = self.work / "hardlink.bin"
        hard_link.hardlink_to(self.input_path)
        for output in (subdirectory / ".." / self.input_path.name, hard_link):
            with self.subTest(output=output), self.assertRaises(ValueError) as raised:
                check_input_collision(output, (self.input_path,))
            self.assertEqual(str(raised.exception), f"output path would overwrite the input file: {output}")

    def test_checks_every_input_and_uses_requested_error_type(self) -> None:
        other_input = self.work / "other.bin"
        other_input.touch()
        with self.assertRaises(RuntimeError) as raised:
            check_input_collision(self.input_path, [other_input, self.input_path], error_type=RuntimeError)
        self.assertEqual(
            str(raised.exception), f"output path would overwrite an input file: {self.input_path}",
        )

    def test_wraps_path_resolution_runtime_error(self) -> None:
        output = self.work / "output.bin"
        cause = RuntimeError("symlink loop")
        with patch.object(Path, "resolve", side_effect=cause), self.assertRaises(OSError) as raised:
            check_input_collision(output, (self.input_path,), error_type=OSError)
        self.assertEqual(str(raised.exception), f"unable to resolve output path {output}: symlink loop")
        self.assertIs(raised.exception.__cause__, cause)


if __name__ == "__main__":
    unittest.main()
