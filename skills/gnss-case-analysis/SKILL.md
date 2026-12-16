---
name: gnss-case-analysis
description: First-line triage of NAV3120SAA-P GNSS cases from NMEA and RTCM/4074 logs. Use when a customer reports no fix, poor accuracy, signal or ephemeris problems, or when a case must be prepared for human handoff.
---

# GNSS Case Analysis

Local, deterministic triage with the `nav3120-tools` CLI. All commands read local files only. When running from the repository root and `nav3120-tools` is not on `PATH`, invoke commands via `uv run nav3120-tools ...` (or `python -m fae ...` for core standard-library commands without `.[plot]`). See [CLI reference](../../docs/cli-reference.md) for flags, exit codes and JSON Schemas.

## Procedure

1. **Probe** the input: `nav3120-tools probe <log>` to identify the protocol (NMEA, RTCM 3.x, RTCM 4074) and time span. Stop if the result is `no usable data` (exit code 2).
2. **Collect evidence** with the matching commands, saving each JSON result with `--output`:
   - `analyze` for the overall NMEA/RTCM summary.
   - `signal` for observation and signal quality.
   - `rtcm` for message statistics; `split-rtcm` to separate base and rover streams.
   - `ephemeris` for broadcast ephemeris coverage.
   - `accuracy` and `compare` when a reference or a second receiver is available.
3. **Read evidence in this order** (details in the [support guide](../../docs/support-guide.md)):
   1. Observation and signal: GSV C/N0, MSM satellite and signal counts, 4074 AGC and interference (0x0E6, 0x0FE).
   2. Ephemeris: RTCM 1019/1020/1042/1044/1046 and 4074 0x0E1.
   3. Ionosphere: RTCM 888.11/888.13 and 4074 0x0FB.
   4. Solution quality: GGA fix quality, `$AGSTD`, 4074 0x0FF.
4. **Diagnose** with `nav3120-tools diagnose` on the saved JSON results. It applies the first-line rules in [section 5](../../docs/support-guide.md#5-一级故障规则). Exit code 0 means `completed` or `needs_human`; exit code 2 means `insufficient_data`.
5. **Report** with `nav3120-tools report`. Add `--charts-dir` for charts. If the status is `needs_human`, complete the [handoff checklist](../../docs/support-guide.md#10-转人工交接清单).

## Rules

- Keep raw customer logs outside the repository and pass their external paths to CLI flags (request read access if the agent prompts for an external directory). Write intermediate JSON files, charts, and reports to an external working directory rather than inside the repository.
- State only what the evidence supports; mark missing inputs as unknown, not as healthy.
- Do not infer algorithm internals from outputs.
- Share only sanitized results: no raw customer logs, host paths, internal addresses or credentials.
- For multi-device benchmarks and field-versus-reference evaluation, use [gnss-field-eval](../gnss-field-eval/SKILL.md).
