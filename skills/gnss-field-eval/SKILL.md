---
name: gnss-field-eval
description: Field evaluation of NAV3120SAA-P receivers against a truth reference, including multi-device benchmarks and cross-receiver comparison. Use when asked for accuracy statistics, device ranking, or a sanitized evaluation delivery.
---

# GNSS Field Evaluation

Local evaluation with the `nav3120-tools` CLI. When running from the repository root and `nav3120-tools` is not on `PATH`, invoke commands via `uv run nav3120-tools ...` (or `python -m fae ...` for core standard-library commands without `.[plot]`). See [CLI reference](../../docs/cli-reference.md) for flags, exit codes and JSON Schemas. For fault triage of a single case use [gnss-case-analysis](../gnss-case-analysis/SKILL.md).

## Procedure

1. **Check inputs** with `probe`: each log must carry usable positions; confirm the truth reference format (`nmea`, `pos320`, `100c`, `ie`) and the mode (`rtk`, `ppp`, `ort`).
2. **Single device**: `nav3120-tools eval <log> --truth <reference> --mode <mode>`, or `--static-lla LAT,LON,ALT` for a static point.
3. **Benchmark**: repeat `--device <name>=<path>` in one `eval` call so all devices are scored on the same reference; use `--report-style benchmark` for the Markdown summary.
4. **Cross-receiver**: `nav3120-tools compare --primary <log> --secondary <log>` (optionally with `--truth`) reports statistics on common epochs only.
5. **Accuracy details**: `accuracy` accepts NMEA and RTCM 4074 positioning formats; use it for per-fix-quality breakdown.
6. **Charts**: `plot`, or `--charts-dir` on `eval`, renders static charts (requires the optional `plot` extra).

## Validity checks before quoting numbers

- Reference and receiver use the same antenna reference point; apply the lever arm or state it is not applied.
- Heights are compared in the same datum (ellipsoidal versus geoid); do not mix them.
- Compare on common epochs; report epoch counts and the fraction matched.
- Report statistics per fix quality, not only an overall mean.

## Delivery

Keep raw customer logs and truth tracks outside the repository and pass their external paths to CLI flags (request read access if the agent prompts for an external directory). Write intermediate JSON files, charts, and summaries to an external working directory rather than inside the repository. Deliver only sanitized JSON, charts and summaries. Do not include raw customer logs, host paths, internal addresses or credentials. Follow the contribution rules in [CONTRIBUTING.md](../../CONTRIBUTING.md).
