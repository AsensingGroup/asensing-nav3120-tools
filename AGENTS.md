# AGENTS.md

## Scope and Boundaries

- Keep `fae/` as a stateless, deterministic local analysis kernel using the Python standard library only. Keep optional Matplotlib static chart rendering in `fae_plot/` (`[project.optional-dependencies].plot`).
- The CLI is `nav3120-tools`; `fae` and `python -m fae` are equivalent entry points. When running from the repository root with a local `.venv` and `nav3120-tools` is not on `PATH`, invoke it via `uv run nav3120-tools ...` (or `python -m fae ...` for core standard-library commands without `.[plot]`).
- Commit only synthetic or approved sanitized fixtures under `tests/fixtures/` and versioned schemas under `docs/schemas/`. Keep customer raw logs, truth tracks, coordinates, host paths, internal addresses, and credentials out of the repository.
- Keep customer raw logs outside the repository and pass their external paths to CLI flags; write intermediate JSON files, charts, and reports to an external working directory rather than inside the repository.
- Use `<TYPE>: <DESCRIPTION>` commit messages (`FEAT`, `FIX`, `PERF`, `DOCS`, `STYLE`, `REF`, `TEST`, `REVERT`).

## Context Pointers

Read the matching reference before acting on these branches:

- **First-line GNSS fault triage**: load [gnss-case-analysis](skills/gnss-case-analysis/SKILL.md).
- **Field evaluation, multi-device benchmark, or two-track comparison**: load [gnss-field-eval](skills/gnss-field-eval/SKILL.md).
- **CLI subcommands, flags, exit codes, or JSON Schemas**: read [docs/cli-reference.md](docs/cli-reference.md).
- **Fault rules (`D01/D02/S01/E01/Q01`), solution flags, protocol interpretation, evidence, or handoff boundaries**: read [docs/support-guide.md](docs/support-guide.md).
- **Code review, naming, or refactoring judgement**: read [CODING_STANDARDS.md](CODING_STANDARDS.md).
- **Contribution workflow, architecture, or data-safety boundaries**: read [CONTRIBUTING.md](CONTRIBUTING.md).

## Build and Verify

- Cover each new or changed observable behavior with focused unit tests exercising normal, boundary, and error paths; parameterize repeated cases with `subTest`.
- For bug fixes, write the failing regression test first and confirm it fails before applying the fix.
- Run and inspect these checks after code or doc changes:
  - `python -m unittest discover -s tests -q`
  - `python scripts/check_repository_boundary.py`
  - `ruff check --select F401,F821 --per-file-ignores "**/__init__.py:F401" fae fae_plot tests`
- Zero matched tests or skipped tests do not verify a change.
