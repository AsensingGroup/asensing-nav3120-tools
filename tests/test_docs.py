"""Check that local relative Markdown links resolve to existing repository paths."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
EXTERNAL_SCHEMES = ("http://", "https://", "mailto:")


def _doc_files() -> list[Path]:
    files = sorted(ROOT.glob("*.md"))
    for subdir in ("docs", "skills"):
        base = ROOT / subdir
        if base.is_dir():
            files.extend(sorted(base.rglob("*.md")))
    return files


def _local_link_targets(markdown_path: Path) -> list[str]:
    text = FENCED_BLOCK_RE.sub("", markdown_path.read_text(encoding="utf-8"))
    targets: list[str] = []
    for raw in MARKDOWN_LINK_RE.findall(text):
        target = raw.strip().split()[0].strip("<>")
        if not target or target.startswith("#") or target.startswith(EXTERNAL_SCHEMES):
            continue
        path_part = target.split("#", 1)[0].split("?", 1)[0]
        if path_part:
            targets.append(path_part)
    return targets


HEADING_RE = re.compile(r"^#{1,6}\s+(.+?)\s*#*\s*$", re.MULTILINE)


def _slug(heading: str) -> str:
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    text = re.sub(r"[^\w\s-]", "", text)
    return text.replace(" ", "-")


def _anchors(markdown_path: Path) -> set[str]:
    text = FENCED_BLOCK_RE.sub("", markdown_path.read_text(encoding="utf-8"))
    seen: dict[str, int] = {}
    anchors: set[str] = set()
    for heading in HEADING_RE.findall(text):
        slug = _slug(heading)
        count = seen.get(slug, 0)
        seen[slug] = count + 1
        anchors.add(slug if count == 0 else f"{slug}-{count}")
    return anchors


class MarkdownLinksTest(unittest.TestCase):
    def test_markdown_anchors_resolve(self) -> None:
        broken: list[str] = []
        for doc in _doc_files():
            text = FENCED_BLOCK_RE.sub("", doc.read_text(encoding="utf-8"))
            for raw in MARKDOWN_LINK_RE.findall(text):
                target = raw.strip().split()[0].strip("<>")
                if "#" not in target or target.startswith(EXTERNAL_SCHEMES):
                    continue
                path_part, anchor = target.split("#", 1)
                dest = (doc.parent / path_part).resolve() if path_part else doc
                if dest.suffix != ".md" or not dest.exists():
                    continue
                if anchor not in _anchors(dest):
                    broken.append(f"{doc.relative_to(ROOT).as_posix()} -> {target}")
        self.assertFalse(broken, "Broken Markdown anchors:\n" + "\n".join(broken))

    def test_relative_markdown_links_resolve(self) -> None:
        doc_files = _doc_files()
        self.assertTrue(doc_files, "expected at least one Markdown file in repository")
        broken: list[str] = []
        for doc in doc_files:
            rel_doc = doc.relative_to(ROOT).as_posix()
            for target in _local_link_targets(doc):
                resolved = (doc.parent / target).resolve()
                try:
                    resolved.relative_to(ROOT.resolve())
                except ValueError:
                    broken.append(f"{rel_doc} -> {target} (escapes repository root)")
                    continue
                if not resolved.exists():
                    broken.append(f"{rel_doc} -> {target}")
        self.assertFalse(broken, "Broken relative Markdown links:\n" + "\n".join(broken))


if __name__ == "__main__":
    unittest.main()
