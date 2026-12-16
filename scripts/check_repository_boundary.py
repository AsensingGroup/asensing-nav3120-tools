"""Check repository content boundaries.

1. File level: reject C/C++ source, compiled binaries and libraries, and
   top-level bin/ artifacts. Allow raw GNSS data files only under
   tests/fixtures.
2. Text level: reject references to compiled source files, line citations, and
   Windows drive paths inside text files.
"""

import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

SOURCE_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"}
BINARY_SUFFIXES = {".dll", ".exe", ".bin", ".so", ".dylib", ".a", ".lib", ".o", ".obj"}
FORBIDDEN_SUFFIXES = SOURCE_SUFFIXES | BINARY_SUFFIXES

FORBIDDEN_TOP_LEVEL = {"bin"}

RAW_GNSS_SUFFIXES = (".nmea", ".rtcm", ".rtcm3", ".rnx", ".obs", ".nav", ".pos")

SOURCE_NAME_SUFFIXES = tuple(
    sorted(suffix[1:] for suffix in SOURCE_SUFFIXES)
)

REFERENCE_PATTERNS = (
    (
        "source line reference",
        re.compile(
            r"[\w./\\-]+\.(?:" + "|".join(SOURCE_NAME_SUFFIXES) + r"):\d+"
        ),
    ),
    (
        "source file name",
        re.compile(
            r"(?<![\w.-])[\w.-]+\.(?:"
            + "|".join(SOURCE_NAME_SUFFIXES)
            + r")(?![\w-])"
        ),
    ),
    ("bare line reference", re.compile(r"`:\d{1,5}`")),
    ("windows build path", re.compile(r"(?<![A-Za-z])[A-Za-z]:\\")),
)

# Files that hold the patterns themselves or their samples.
SELF_EXEMPT = {
    "scripts/check_repository_boundary.py",
    "tests/test_check_repository_boundary.py",
}

MAX_REPORTED = 50


@dataclass(frozen=True)
class Finding:
    """One violation located in a file."""

    path: str
    line: int
    reason: str
    excerpt: str


def scan_text(path: str, text: str) -> list[Finding]:
    """Return every source reference found in one text file."""
    findings = []
    reported = set()
    for number, line in enumerate(text.splitlines(), start=1):
        covered: list[tuple[int, int]] = []
        for reason, pattern in REFERENCE_PATTERNS:
            for match in pattern.finditer(line):
                start, end = match.span()
                if reason == "source file name" and any(
                    covered_start <= start and end <= covered_end
                    for covered_start, covered_end in covered
                ):
                    continue
                covered.append((start, end))
                key = (number, match.group(0))
                if key in reported:
                    continue
                reported.add(key)
                findings.append(Finding(path, number, reason, line.strip()))
    return findings


def is_text(raw: bytes) -> bool:
    """Return True when the content decodes as UTF-8 without NUL bytes."""
    if b"\x00" in raw[:8192]:
        return False
    try:
        raw.decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def repository_files(root: Path) -> list[str]:
    """Return tracked and untracked-unignored paths relative to the root."""
    result = subprocess.run(
        ["git", "-C", str(root), "ls-files", "-co", "--exclude-standard", "-z"],
        check=True,
        capture_output=True,
        text=True,
    )
    return [path for path in result.stdout.split("\0") if path]


def is_forbidden_top_level(relative: str) -> bool:
    """Return True when the path is or lies under a forbidden top-level entry."""
    parts = relative.replace("\\", "/").split("/")
    return parts[0].lower() in FORBIDDEN_TOP_LEVEL


def scan_repository(root: Path) -> list[Finding]:
    """Scan Git-visible files."""
    findings: list[Finding] = []
    for relative in repository_files(root):
        if is_forbidden_top_level(relative):
            findings.append(Finding(relative, 0, "forbidden path", relative))
            continue
        if Path(relative).suffix.lower() in FORBIDDEN_SUFFIXES:
            findings.append(
                Finding(relative, 0, "forbidden file type", relative)
            )
            continue
        normalized = relative.replace("\\", "/")
        if normalized.lower().endswith(RAW_GNSS_SUFFIXES) and not normalized.startswith(
            "tests/fixtures/"
        ):
            findings.append(
                Finding(relative, 0, "raw GNSS data outside tests/fixtures/", relative)
            )
            continue
        if relative in SELF_EXEMPT:
            continue
        absolute = root / relative
        if not absolute.is_file():
            continue
        raw = absolute.read_bytes()
        if not is_text(raw):
            continue
        findings.extend(scan_text(relative, raw.decode("utf-8")))
    return findings


def main() -> int:
    root_result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    )
    root = Path(root_result.stdout.strip())
    findings = scan_repository(root)
    if findings:
        print("Repository boundary violation:", file=sys.stderr)
        for finding in findings[:MAX_REPORTED]:
            location = finding.path
            if finding.line:
                location += f":{finding.line}"
            print(f"{location}: {finding.reason}: {finding.excerpt}", file=sys.stderr)
        if len(findings) > MAX_REPORTED:
            print(
                f"... {len(findings) - MAX_REPORTED} more findings",
                file=sys.stderr,
            )
        return 1

    print("Repository boundary check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
