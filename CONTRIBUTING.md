# Contributing

## Purpose

This repository maintains a deterministic local GNSS log analysis CLI (`nav3120-tools`) for NAV3120SAA-P, its JSON Schemas, and agent skills for first-line support. It does not store customer raw logs or unrestricted AI logic.

The tools are usable by any agent and are not tied to a specific platform.

## Data and Security Boundaries

- Do not commit algorithm library source code, patches, snapshots, or diffs from which source can be reconstructed.
- Do not commit C/C++ source files, Windows executables, or libraries.
- Do not commit customer NMEA, RTCM, RINEX, truth tracks, or other raw logs.
- Do not commit customer names or identifiers, internal host paths, internal IP addresses, credentials, license files, or private service addresses.
- Automated tests use synthetic data, or explicitly authorized data that passed sanitization review.
- Keep complete customer evidence in approved storage. Before sharing exported tracks, charts, reports, or interactive HTML, check them for coordinates, identifiers, and paths; embedded plot data needs the same review.
- `python scripts/check_repository_boundary.py` enforces the file-level and text-level rules.

## Change Workflow

1. Read [README.md](README.md), [docs/cli-reference.md](docs/cli-reference.md), and the relevant sections of [docs/support-guide.md](docs/support-guide.md).
2. Branch from `main` with one focused task per branch.
3. Make the smallest complete change and add or update tests and schemas.
4. Run the minimal verification covering the change (see [AGENTS.md](AGENTS.md)).
5. Open a pull request describing verification results, limitations, and rollback impact.

Commit messages use:

```text
<TYPE>: <DESCRIPTION>
```

Allowed types are `FEAT`, `FIX`, `PERF`, `DOCS`, `STYLE`, `REF`, `TEST`, and `REVERT`.

## Architecture Rules

`fae/` is a stateless, deterministic local analysis kernel that uses only the Python standard library. Modules depend only on public interfaces, and the import graph has no cycles. The base modules `common`, `geo`, `limitations`, and `nmea` depend on no higher layer, and business modules do not import `cli`. `tests/test_architecture.py` checks these rules with the AST.

`fae/protocols/` defines RTCM3 framing, CRC-24Q, and decoding of standard and extended (`RTCM 888`, `RTCM 4074`) messages. Analysis modules consume decoded records to build reports.

Optional Matplotlib static PNG rendering lives in `fae_plot/`, is installed through `[project.optional-dependencies].plot`, and is loaded only when static charts are requested. Other services or integrations belong in separate top-level packages that depend on the public interface of `fae/`.

Rules, parsers, and report schemas must stay deterministic and versioned. Every finding must trace to a report field, a time basis, and a rule version. Unknown or missing input stays `unknown`; it is never treated as a normal state or numeric zero.

AI may summarize verified evidence and prepare human handoff. It must not:

- run unrestricted commands;
- change algorithm parameters or relax thresholds;
- present post-processed results as proof of field accuracy;
- close a root-cause investigation without review by the algorithm owner.

## Verification

Behavior changes need tests covering the affected parser, rule, or command. Before merging:

- run `python -m unittest discover -s tests -q`;
- run `python scripts/check_repository_boundary.py`;
- run `ruff check --select F401,F821 --per-file-ignores "**/__init__.py:F401" fae fae_plot tests`;
- confirm the staged content contains no customer data or credentials;
- update directly affected documentation and schema versions.
