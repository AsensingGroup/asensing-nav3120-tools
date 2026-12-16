"""Tests for repository boundary checks."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import check_repository_boundary as boundary


class ScanTextTest(unittest.TestCase):
    """Text scan behaviour for source references."""

    def scan(self, text: str) -> list[boundary.Finding]:
        return boundary.scan_text("doc.md", text)

    def reasons(self, text: str) -> list[str]:
        return [finding.reason for finding in self.scan(text)]

    def test_flags_windows_source_path_with_line(self) -> None:
        found = self.scan("判据见 core\\sd\\ephemeris_task.c:5046 的实现。")
        self.assertEqual([finding.reason for finding in found], ["source line reference"])
        self.assertEqual(found[0].line, 1)

    def test_flags_posix_source_path_with_line(self) -> None:
        self.assertEqual(
            self.reasons("见 app/playback/main.cpp:7287。"),
            ["source line reference"],
        )

    def test_flags_bare_source_file_name(self) -> None:
        self.assertEqual(
            self.reasons("星历失败日志由 ephemeris_task.c 产生。"),
            ["source file name"],
        )

    def test_flags_cited_line_number_alone(self) -> None:
        self.assertEqual(
            self.reasons("参见 `:4588` 附近。"),
            ["bare line reference"],
        )

    def test_flags_windows_drive_path(self) -> None:
        self.assertEqual(
            self.reasons("源码位于 F:\\WorkRoot\\engine。"),
            ["windows build path"],
        )

    def test_reports_line_reference_once(self) -> None:
        found = self.scan("判据见 core\\sd\\ephemeris_task.c:5046。")
        self.assertEqual(len(found), 1)

    def test_locates_each_line(self) -> None:
        found = self.scan("第一行无关。\n第二行见 rtk_process.c:1005。\n")
        self.assertEqual([finding.line for finding in found], [2])

    def test_accepts_runtime_log_text(self) -> None:
        text = (
            "| `Get eph fail, <sat>,<iode>` | 当前请求没有取得可用传统星历 |\n"
            "| `PVT_PSEUDO_REJECT_INVALID_EPH=0x02` | 星历不可用类拒绝原因 |\n"
            "`RTK_diffAgeCal()` 的阈值为 `d_maxDiffAge=150s`。\n"
        )
        self.assertEqual(self.scan(text), [])

    def test_accepts_repository_artifacts(self) -> None:
        text = (
            "```text\n"
            "job-id/run/report.json\n"
            "output/result.nmea\n"
            "```\n"
            "见 README.md 与 docs/cli-reference.md 的说明。\n"
        )
        self.assertEqual(self.scan(text), [])

    def test_accepts_ignored_windows_artifacts(self) -> None:
        self.assertEqual(
            self.scan("禁止提交原有工具的 `.exe`、`.dll` 或 GUI 程序。"),
            [],
        )

    def test_accepts_ignore_pattern_suffixes(self) -> None:
        self.assertEqual(self.scan("*.c\n*.hpp\n"), [])

    def test_accepts_clock_time(self) -> None:
        self.assertEqual(self.scan("原始流程在 `11:00:23.6` 使用 11 点钟星历后恢复。"), [])

    def test_accepts_commit_hash_and_version(self) -> None:
        self.assertEqual(
            self.scan("基准提交 29805e85001c08db76ed7e55031f457bcddc9d5c，gcc 15.2.0-16ubuntu1。"),
            [],
        )


class FileRulesTest(unittest.TestCase):
    """Extension and path level rules."""

    def test_source_suffixes_exclude_binary_suffixes(self) -> None:
        self.assertIn("cpp", boundary.SOURCE_NAME_SUFFIXES)
        for suffix in ("exe", "dll", "bin", "so", "o", "a"):
            with self.subTest(suffix=suffix):
                self.assertNotIn(suffix, boundary.SOURCE_NAME_SUFFIXES)

    def test_forbidden_suffixes_cover_source_and_binaries(self) -> None:
        expected = {
            ".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx",
            ".dll", ".exe", ".bin", ".so", ".dylib", ".a", ".lib", ".o", ".obj",
        }
        self.assertEqual(boundary.FORBIDDEN_SUFFIXES, expected)

    def test_forbidden_top_level_paths(self) -> None:
        forbidden = ["bin/tool.bin", "bin", "BIN/x", "bin\\x"]
        allowed = ["fae/bin.py", "docs/bin/x.md", "fae_plot/charts.py", "binary/x"]
        for path in forbidden:
            with self.subTest(path=path):
                self.assertTrue(boundary.is_forbidden_top_level(path))
        for path in allowed:
            with self.subTest(path=path):
                self.assertFalse(boundary.is_forbidden_top_level(path))

    def test_binary_content_is_not_scanned(self) -> None:
        self.assertFalse(boundary.is_text(b"\x00\x01\x02"))
        self.assertFalse(boundary.is_text(b"\xff\xfe\xfa"))
        self.assertTrue(boundary.is_text("# 文本\n".encode("utf-8")))


class RepositoryScanTest(unittest.TestCase):
    """File rules against synthetic Git repositories."""

    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1])
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.git("init")

    def git(self, *args: str) -> None:
        subprocess.run(
            ["git", "-C", str(self.root), *args], check=True, capture_output=True
        )

    def touch(self, relative: str, content: bytes = b"") -> None:
        path = self.root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)

    def test_rejects_git_visible_raw_data_outside_fixtures(self) -> None:
        (self.root / ".gitignore").write_text("*.nmea\n", encoding="utf-8")
        self.touch("tests/fixtures/synthetic.rtcm3")
        self.touch("ignored.nmea")
        outside = {
            ".nmea", "capture.rtcm", "capture.RTCM3", "capture.rnx",
            "capture.obs", "capture.nav", "tests/fixtures-copy/capture.pos",
        }
        for path in outside:
            self.touch(path)
        self.git("add", "-f", ".nmea")

        findings = boundary.scan_repository(self.root)
        self.assertCountEqual(
            findings,
            [
                boundary.Finding(path, 0, "raw GNSS data outside tests/fixtures/", path)
                for path in outside
            ],
        )

    def test_rejects_forbidden_file_types(self) -> None:
        paths = [
            "src/a.c", "src/a.cc", "src/a.cpp", "src/a.cxx", "inc/a.h", "inc/a.hh",
            "inc/a.hpp", "inc/a.hxx", "tools/a.dll", "tools/a.EXE", "tools/a.bin",
            "lib/a.so", "lib/a.dylib", "lib/a.a", "lib/a.lib", "lib/a.o", "lib/a.obj",
        ]
        for path in paths:
            self.touch(path)
        findings = boundary.scan_repository(self.root)
        self.assertCountEqual(
            findings,
            [boundary.Finding(path, 0, "forbidden file type", path) for path in paths],
        )

    def test_rejects_forbidden_top_level_paths(self) -> None:
        paths = ["bin/tool.py", "bin/helper.txt"]
        for path in paths:
            self.touch(path, b"{}")
        findings = boundary.scan_repository(self.root)
        self.assertCountEqual(
            findings,
            [boundary.Finding(path, 0, "forbidden path", path) for path in paths],
        )

    def test_accepts_clean_repository_and_scans_text(self) -> None:
        self.touch("fae/mod.py", b"x = 1\n")
        self.touch("docs/guide.md", "见 README.md 与 tests/fixtures/a.nmea。\n".encode("utf-8"))
        self.touch("data/blob.dat", b"\x00\x01\xff")
        self.assertEqual(boundary.scan_repository(self.root), [])

    def test_reports_text_findings_with_line(self) -> None:
        self.touch("docs/bad.md", "ok\n见 core\\x\\task.c:12。\n".encode("utf-8"))
        self.touch("docs/drive.md", "path C:\\work\n".encode("utf-8"))
        findings = boundary.scan_repository(self.root)
        self.assertCountEqual(
            [(f.path, f.line, f.reason) for f in findings],
            [
                ("docs/bad.md", 2, "source line reference"),
                ("docs/drive.md", 1, "windows build path"),
            ],
        )

    def test_has_no_release_manifest_verification(self) -> None:
        self.assertFalse(hasattr(boundary, "scan_release_artifact"))
        self.assertFalse(hasattr(boundary, "RELEASE_MANIFEST"))


if __name__ == "__main__":
    unittest.main()
