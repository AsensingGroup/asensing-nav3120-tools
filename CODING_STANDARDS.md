# Coding Standards

Review reference for judgement-based standards in `asensing-nav3120-tools`. Mechanical rules (import layering, private cross-module imports, import cycles, repository data boundaries) are enforced by `tests/test_architecture.py` and `scripts/check_repository_boundary.py`.

## Naming and Granularity

- **Domain-grounded names**: Name functions, variables, and schema fields after concrete GNSS and diagnostics concepts (for example `gga_epochs`, `rtcm_msm_frames`, `diff_age_s`, `ephemeris_toe`). Replace generic placeholders (`data`, `item`, `res`, `info`, `tmp`).
- **Explicit granularity**: Distinguish epoch-level (`epoch_*`), per-satellite (`sat_*`), observation-level (`obs_*`), and deduplicated satellite counts (`sat_count`). Never reuse a name that blurs granularity.
- **Units and named constants**: Suffix numeric fields and constants with units (`_s`, `_ms`, `_m`, `_mb`, `_bytes`). Replace bare numeric thresholds, exit codes, and status literals with named constants.

## Structure and Reuse

- **Single implementation**: Before adding a parser, frame decoder, coordinate transform, statistical helper, filter, or report helper, check whether `fae/common.py`, `fae/geo.py`, `fae/nmea.py`, `fae/limitations.py`, `fae/stats.py`, or `fae/protocols/` already provides it; extend the existing implementation instead of duplicating loops.
- **No duplicate local state or patch-on-patch bloat**: Reuse existing record fields rather than mirroring them in parallel local variables. When a branch grows complex, extract a focused helper instead of stacking inline patches.
- **Stream large inputs**: Read GNSS logs and RTCM streams line by line or in bounded chunks instead of loading full files into memory.
- **Keep `fae/` pure**: Keep `fae/` standard-library-only and put optional Matplotlib rendering in `fae_plot/`. Do not introduce network I/O, LLM SDK calls, credentials, or Windows-only path assumptions into `fae/`.

## Contracts and Output Safety

- Every CLI subcommand that emits JSON must have a matching schema under `docs/schemas/` and contract tests verifying required and additional properties.
- Define report limitation strings once in `fae/limitations.py` so upstream modules and `fae/report.py` never drift.
- Treat raw log excerpts (`warnings`, `samples`, `problem_summary`) as untrusted text; bound length and isolate untrusted content before passing it to external models or outbound tickets.
- Represent missing or unknown values as `null`/`unknown`, never as `0`.

## Test Review

For every change that alters behavior, verify and report:

1. **Missing tests**: Map each changed behavior to runnable test cases and call out gaps.
2. **Execution evidence**: Confirm commands and case-level results ran against the current diff. Mark skipped or zero-match runs as unverified.
3. **Boundary and error coverage**: Confirm affected edge cases, invalid inputs, and failure paths are tested.

## Documentation

- **State the verification level**: When listing implemented features, state the actual validation level (for example synthetic-data unit tests versus real sanitized logs).
- **Keep documentation in sync**: Update [docs/cli-reference.md](docs/cli-reference.md) and the matching schema when a flag, exit code, or JSON field changes; `tests/test_docs.py` checks local links and heading anchors.
- **Match the language of each file**: `README.md` and `docs/support-guide.md` are written in Chinese; other documentation, code, comments, and docstrings are in English.
- **Describe current state only**: Comments and docs state what the code is and its constraints, not what changed. Put change rationale in the commit message.
