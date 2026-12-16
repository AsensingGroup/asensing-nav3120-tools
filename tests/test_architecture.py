"""Check the static import architecture of the FAE package."""

from __future__ import annotations

import ast
from importlib import metadata
import tempfile
import tomllib
import unittest
from collections.abc import Iterator
from graphlib import CycleError, TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path
from unittest import mock

import fae

ROOT = Path(__file__).resolve().parents[1]
BASE_MODULES = {
    "fae.common",
    "fae.geo",
    "fae.limitations",
    "fae.nmea",
    "fae.stats",
    "fae.tool_runner",
}


def _module_name(path: Path) -> str:
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def _internal_imports(
    node: ast.AST, package: str, modules: set[str]
) -> Iterator[tuple[str, str, str | None]]:
    if isinstance(node, ast.Import):
        for alias in node.names:
            if alias.name == "fae" or alias.name.startswith("fae."):
                bound = alias.asname or alias.name.split(".", 1)[0]
                target = alias.name if alias.name in modules else None
                yield alias.name, alias.name.rsplit(".", 1)[-1], (bound if target and (alias.asname or "." not in alias.name) else None)
    elif isinstance(node, ast.ImportFrom):
        parent = resolve_name("." * node.level + (node.module or ""), package)
        if parent == "fae" or parent.startswith("fae."):
            for alias in node.names:
                child = f"{parent}.{alias.name}"
                if child in modules:
                    yield child, alias.name, (alias.asname or alias.name)
                else:
                    yield parent, alias.name, None


class ImportArchitectureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        paths = {
            _module_name(path): path for path in sorted((ROOT / "fae").rglob("*.py"))
        }
        modules = set(paths)
        cls.dependencies: dict[str, dict[str, str]] = {module: {} for module in paths}
        cls.private_imports: list[str] = []
        cls.private_attr_accesses: list[str] = []
        for module, path in paths.items():
            package = module if path.name == "__init__.py" else module.rpartition(".")[0]
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            module_aliases: dict[str, str] = {}
            for node in ast.walk(tree):
                for target, name, bound_alias in _internal_imports(node, package, modules):
                    location = f"{path.relative_to(ROOT)}:{node.lineno}"
                    cls.dependencies[module][target] = location
                    if name.startswith("_"):
                        cls.private_imports.append(f"{location}: {module} imports {name} from {target}")
                    if bound_alias is not None:
                        module_aliases[bound_alias] = target
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Attribute)
                    and isinstance(node.value, ast.Name)
                    and node.value.id in module_aliases
                    and node.attr.startswith("_")
                    and not (node.attr.startswith("__") and node.attr.endswith("__"))
                ):
                    location = f"{path.relative_to(ROOT)}:{node.lineno}"
                    target = module_aliases[node.value.id]
                    cls.private_attr_accesses.append(
                        f"{location}: {module} accesses {node.value.id}.{node.attr} on {target}"
                    )

    def test_no_cross_module_private_imports(self) -> None:
        self.assertFalse(self.private_imports, "\n".join(self.private_imports))

    def test_no_cross_module_private_attribute_access(self) -> None:
        self.assertFalse(self.private_attr_accesses, "\n".join(self.private_attr_accesses))

    def test_module_imports_are_acyclic(self) -> None:
        try:
            TopologicalSorter(self.dependencies).prepare()
        except CycleError as exc:
            self.fail("Circular imports: " + " -> ".join(exc.args[1]))

    def test_module_imports_respect_layers(self) -> None:
        violations = []
        for module, imports in self.dependencies.items():
            source_layer = ".".join(module.split(".")[:2])
            for target, location in imports.items():
                target_layer = ".".join(target.split(".")[:2])
                if (
                    (source_layer in BASE_MODULES and target_layer not in BASE_MODULES | {"fae"})
                    or (target_layer == "fae.cli" and source_layer != "fae.__main__")
                ):
                    violations.append(f"{location}: {module} imports {target}")
        self.assertFalse(violations, "\n".join(violations))


class PackageVersionTest(unittest.TestCase):
    def test_runtime_version_matches_pyproject(self) -> None:
        pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        self.assertEqual(fae.__version__, pyproject["project"]["version"])

    def test_resolve_version_precedence_and_fallbacks(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_root = Path(tmpdir)
            cases = [
                ("valid_pyproject", '[project]\nname = "asensing-nav3120-tools"\nversion = "9.8.7"\n', "1.0.0", "9.8.7"),
                ("other_project_falls_back", '[project]\nname = "other-pkg"\nversion = "9.8.7"\n', "2.3.4", "2.3.4"),
                ("corrupt_toml_falls_back", "not valid toml = [", "3.4.5", "3.4.5"),
                ("missing_file_falls_back", None, "4.5.6", "4.5.6"),
                ("no_pyproject_no_metadata", None, None, "0.0.0"),
            ]
            for label, content, installed_ver, expected in cases:
                with self.subTest(case=label):
                    candidate = tmp_root / f"{label}.toml"
                    if content is not None:
                        candidate.write_text(content, encoding="utf-8")
                    side_effect = (
                        (lambda _name: installed_ver)
                        if installed_ver is not None
                        else metadata.PackageNotFoundError("asensing-nav3120-tools")
                    )
                    with mock.patch("fae.metadata.version", side_effect=side_effect):
                        self.assertEqual(fae._resolve_version(candidate), expected)
