# CLI Reference

## Conventions

The CLI is installed as `nav3120-tools`. The alias `fae` and `python -m fae` run the same entry point. `<command> --help` prints usage.

```bash
nav3120-tools <subcommand> [options]
```

Python >= 3.11 is required. The core CLI uses only the standard library. Interactive HTML plots need no extra dependency; static PNG output needs the optional extra (`uv pip install -e ".[plot]"`), which provides `fae_plot` and Matplotlib.

### Exit codes

| Exit code | Meaning |
| --- | --- |
| `0` | The command succeeded. `diagnose` also returns `0` for `needs_human`, which does not mean the root cause is confirmed. |
| `1` | Invalid arguments, unreadable or invalid input, write failure, or a missing optional dependency. When a structured report was already written, check its `status` first. Argument parsing errors also return `1`. |
| `2` | The command completed but produced no usable data or artifacts. The condition per command is listed below. |

Structured reports go to stdout as UTF-8 JSON. `report` prints Markdown by default; `report --format json` prints JSON that contains the Markdown. Errors that occur before a report exists are written to stderr only. Paths, coordinates, and log excerpts in the output are controlled data.

### Shared arguments

- **Mode**: `--mode rtk|ppp|ort`.
- **Sampling** (`analyze`, `rtcm`): `--expected-interval SECONDS` (default: median interval of the input) and `--gap-factor FACTOR` (gap threshold as a multiple of the expected interval; default `1.5`).
- **Reference** (`accuracy`, `eval`, `compare`, `plot`): `--truth FILE` and `--static-lla LAT,LON,ALT` are mutually exclusive. The static point is WGS84 latitude and longitude in degrees plus ellipsoidal height in meters. `--truth-format auto|nmea|pos320|100c|ie` (default `auto`), `--leap-seconds FLOAT` (GPS to UTC offset, default `18.0`), and `--time-tolerance SECONDS` (epoch matching, default `0.05`). `accuracy` and `eval` require a reference; `compare` and `plot` accept one optionally.
- **Positioning input** (`accuracy`, `plot`): `--input-format auto|nmea|rtcm_4074` (default `auto`), `--stream auto|gnss`, `--heading-input FILE` (separate heading log for `ort` mode), `--mode`, and `--scenes FILE`. `eval` uses `--format` and `compare` uses `--primary-format` / `--secondary-format` with the same values.
- **Scenes file**: each line looks like `UTC,10:56:22,10:56:28,open sky`; a leading numeric ID column is allowed. The time system is `UTC` or `GPST`; times are `HH:MM:SS` or `HHMMSS` (fractions allowed). Start and end epochs are inclusive, and a window may cross midnight.

## Command index

| Command | Purpose | Schema |
| --- | --- | --- |
| [`probe`](#probe) | Identify the input format and content | [probe-output](schemas/probe-output.schema.json) |
| [`analyze`](#analyze) | GGA coverage, quality, gaps, and `$AGSTD` summary | [analyze-output](schemas/analyze-output.schema.json) |
| [`signal`](#signal) | GSV tracking and per-band C/N0 | [signal-output](schemas/signal-output.schema.json) |
| [`rtcm`](#rtcm) | RTCM3 frames, message types, extended messages, observation timing | [rtcm-output](schemas/rtcm-output.schema.json) |
| [`split-rtcm`](#split-rtcm) | Separate base and rover RTCM streams | [split-rtcm-output](schemas/split-rtcm-output.schema.json) |
| [`ephemeris`](#ephemeris) | Broadcast ephemeris health and same-TOE conflicts | [ephemeris-output](schemas/ephemeris-output.schema.json) |
| [`accuracy`](#accuracy) | Position error against a truth track or static point | [accuracy-output](schemas/accuracy-output.schema.json) |
| [`eval`](#eval) | Field evaluation and multi-device benchmark | [eval-output](schemas/eval-output.schema.json) |
| [`compare`](#compare) | Compare two existing positioning tracks | [compare-output](schemas/compare-output.schema.json) |
| [`plot`](#plot) | Interactive HTML and static PNG plots | [plot-output](schemas/plot-output.schema.json) |
| [`export`](#export) | Filter NMEA or export GeoJSON and KML tracks | [export-output](schemas/export-output.schema.json) |
| [`diagnose`](#diagnose) | Evaluate first-line rules from JSON reports | [diagnose-output](schemas/diagnose-output.schema.json) |
| [`report`](#report) | Sanitized handoff summary from JSON reports | [report-output](schemas/report-output.schema.json) |

## Input inspection

### probe

`nav3120-tools probe --input FILE [--max-scan-mb MIB]`

Identifies NMEA, RTCM3, and RINEX content from the file content, not the extension. `--max-scan-mb` (default `16`) limits the scanned prefix; `0` scans the whole file. Output fields include `detected_formats`, `primary_format`, `suggested_mode` (set only when the content points to a single mode, otherwise `null`), `has_positioning_results`, `positioning_sources` (`nmea_gga`, `rtcm_4074_receiver`), `formats`, and `content_summary`.

- NMEA: valid sentence counts by type; `$AGSTD` is counted as `AGSTD`.
- RTCM3: `counts_by_type`, `station_ids`, `stream_role`, `mixed_stream_hint`, `rtcm_888_subtypes` (for example `888.11`), `rtcm_4074_subtypes` (for example `4074.0x0FF`), `has_station_arp`, `has_observations`, `has_ephemeris`, `has_ionosphere`.
- RINEX: `rinex_type` (`observation`, `navigation`, or `unknown`).

Exit codes: `0` a format was recognized; `2` `unknown_format`; `1` invalid options or unreadable input.

### analyze

`nav3120-tools analyze --gga FILE [--expected-interval SECONDS] [--gap-factor FACTOR]`

Validates GGA checksums and reports epoch coverage, gaps, solution-quality counts, fixed rates, satellite count, HDOP, and differential age. When the log contains `$AGSTD`, the report adds an `agstd` summary: accepted epochs, `std_ind_counts`, and statistics for horizontal, altitude, 3D velocity, and track-angle standard deviations. Exit codes: `0` `ok`; `2` no GGA found or all epochs rejected; `1` input error.

### signal

`nav3120-tools signal --input FILE [--elevation-mask DEG] [--low-cn0 DBHZ] [--constellations NAME ...]`

Reads checksum-valid GSV sentences. Defaults: elevation mask `10.0` deg, low C/N0 threshold `30.0` dB-Hz. `--constellations` accepts `GPS GLONASS Galileo BDS QZSS IRNSS`. Reports tracked satellites, per-constellation and per-band (L1, L2, L5) C/N0 statistics, the low-C/N0 ratio, and degraded windows. Tracked satellites are not the satellites used in the solution. Exit codes: `0` usable GSV epochs; `2` none; `1` input error.

### rtcm

`nav3120-tools rtcm --rtcm FILE [--expected-interval SECONDS] [--gap-factor FACTOR]`

Scans a binary RTCM3 file and reports frame integrity (CRC failures, truncated frames, skipped bytes), message counts by type and category, station IDs and reference positions, per-constellation MSM coverage, observation timing, and gaps. The message summary includes:

- `rtcm_888_subtypes`: `888.11` ionosphere, `888.12` UTC, `888.13` SBAS ionosphere grid, `888.14` PPP-B2b, `888.15` BDS CNAV ephemeris. `has_ionosphere` is `true` when `888.11`, `888.13`, `888.14`, or `4074.0x0FB` is present; it states that a message exists, not that it was used.
- `rtcm_4074_subtypes` and the `rtcm_4074` summary for the eight RTCM 4074 subtypes: `0x0FF` receiver_info, `0x0FE` signal_info, `0x0FD` tgd_isc_info, `0x0FB` ionosphere_info, `0x0E6` hardware_status (antenna state, AGC, noise), `0x0E4` pps_status, `0x0E1` satellite_info, `0x0E0` aid_info. `rtcm_4074` is `null` when no 4074 frame is present.
- `msm_by_station`: per-station MSM summary. MSM5-MSM7 add C/N0 statistics; MSM4 is treated as correction data and has none.

Observation time is not host receive time. Exit codes: `0` valid frames found; `2` none (`no_rtcm_found` or `crc_only_failures`); `1` input error.

### split-rtcm

`nav3120-tools split-rtcm --input FILE --output-dir DIR [--prefix PREFIX] [--mode auto|msm4]`

Separates a mixed binary RTCM3 stream into `<prefix>.base` and `<prefix>.rover` by message type. The default prefix is the input file stem; the default mode is `auto`. The report lists bytes and packets per output; unused outputs have `path: null`. Exit codes: `0` output written; `2` no usable packets; `1` invalid option, output name collision, or I/O error.

### ephemeris

`nav3120-tools ephemeris --input FILE [--format auto|rtcm3|rinex] [--max-samples N]`

Decodes broadcast ephemeris from RTCM3 messages `1019`, `1020`, `1042`, `1044` (QZSS), `1045`, and `1046`, or from RINEX 3/4 NAV files. Checks health flags and same-TOE conflicts in `IODE`, `IODC`, and `AODE`/`AODC` and reports the preferred version. `--max-samples` (default `50`) bounds the listed conflict and unhealthy samples. Exit codes: `0` records found; `2` `no_ephemeris_records`; `1` input error.

## Accuracy and field evaluation

### accuracy

`nav3120-tools accuracy --nmea FILE (--truth FILE | --static-lla LAT,LON,ALT) [options]`

`--nmea` has the alias `--input`. Options: `--input-format`, `--stream`, `--mode`, `--heading-input`, `--scenes`, `--error-threshold METERS`, and the reference arguments. `--input-format rtcm_4074` reads the receiver solution from RTCM 4074 subtype `0x0FF`; its time comes from the UTC fields, or from GPS time of week minus `--leap-seconds` when UTC is absent.

Reports matched epochs, horizontal and vertical error statistics (P50, P68, P95, P99, RMS, max), fixed-solution statistics, errors by solution quality, scene summaries, excursions above `--error-threshold`, and `mode_metrics` for the selected mode (`rtk` fixed rate and fixed P95; `ppp` convergence time and step jumps; `ort` heading availability and heading error). Exit codes: `0` matched epochs; `2` `no_matched_epochs`; `1` input error.

### eval

`nav3120-tools eval (INPUT | --device NAME=PATH ...) (--truth FILE | --static-lla LAT,LON,ALT) [options]`

Evaluates field logs without post-processing. Use one positional `INPUT`, or repeat `--device NAME=PATH` for a multi-device benchmark that shares the reference and scenes.

| Option | Meaning |
| --- | --- |
| `--mode rtk\|ppp\|ort` | Evaluation mode; default `rtk`. |
| `--format auto\|nmea\|rtcm_4074` | Input format; default `auto`. |
| `--scenes FILE` | Scene windows. |
| `--heading-input FILE` | Separate heading log; single-input `ort` only, not allowed with `--device`. |
| `--output FILE` | Also save the JSON report. |
| `--markdown FILE` | Save the Markdown report. |
| `--csv FILE` | Save the precision tables as UTF-8-SIG CSV. |
| `--charts-dir DIR` | Render static PNG charts and link them in the Markdown (needs the `plot` extra). |
| `--report-style diagnostic\|benchmark` | Markdown style; default `diagnostic`. |
| `--title TEXT` | Markdown title. |
| `--max-horizontal-rms METERS` | Horizontal RMS limit. |
| `--min-fixed-rate PERCENT` | Minimum RTK fixed rate; default `80`. |

Exit codes: `0` at least one device has matched epochs; `2` none; `1` input error.

### compare

`nav3120-tools compare --primary FILE --secondary FILE [options]`

Matches each primary epoch to the nearest secondary epoch within `--time-tolerance` and reports horizontal and vertical differences and the solution-quality match rate. Options: `--primary-label`, `--secondary-label` (defaults `primary`, `secondary`), `--primary-format`, `--secondary-format`, `--mode`, `--scenes`, `--output FILE` (JSON), `--markdown FILE`, and the optional reference arguments. With a reference, each track is also scored against it. Exit codes: `0` matched epochs; `2` none; `1` input error.

### plot

`nav3120-tools plot --input FILE [--output HTML] [--png-dir DIR] [--title TEXT] [options]`

At least one of `--output` and `--png-dir` is required. The HTML file is self-contained and keeps every epoch; PNG output needs the `plot` extra. Accepts the positioning input arguments and optional reference arguments. The JSON report lists written files in `png_paths`. Exit codes: `0` plottable epochs; `2` none; `1` input, output, or dependency error.

### export

`nav3120-tools export --nmea FILE --format nmea|geojson|kml --output FILE [options]`

`--min-interval SECONDS` sets the minimum spacing of retained GGA fixes. `--no-rmc` omits RMC from NMEA output. `--coordinate-mode relative|coarse|raw` does not apply to NMEA; GeoJSON defaults to local ENU `relative` meters (not latitude and longitude), KML defaults to `raw` WGS84 and does not support `relative`. `coarse` still reveals an approximate position. Use raw coordinates only in approved environments. Exit codes: `0` usable points; `2` none; `1` input or option error.

## Diagnosis and handoff

### diagnose

`nav3120-tools diagnose [--gga-report F] [--rtcm-report F] [--signal-report F] [--accuracy-report F] [--ephemeris-report F] [--compare-report F] [--mode rtk|ppp|ort] [thresholds]`

Supply at least one JSON report saved from `analyze` (`--gga-report`), `rtcm`, `signal`, `accuracy`, `ephemeris`, or `compare`. Rules `D01`, `D02`, `S01`, `E01`, and `Q01` are defined in the [support guide](support-guide.md#5-一级故障规则). Thresholds:

| Option | Default |
| --- | --- |
| `--max-diff-age SECONDS` | `60.0` |
| `--min-satellites N` | `6` |
| `--max-hdop FLOAT` | `3.0` |
| `--max-single-vertical-median METERS` | `10.0` |
| `--max-low-cn0-ratio RATIO` (0..1) | `0.30` |

The report contains `status`, `rule_summary` (each rule `triggered`, `not_triggered`, or `unknown`), `findings` with `evidence` and `counter_evidence`, `handoff_reasons`, `data_quality`, and `limitations`. `status` is `completed`, `needs_human`, or `insufficient_data`. Exit codes: `0` `completed` or `needs_human`; `2` `insufficient_data`; `1` missing or invalid reports.

### report

`nav3120-tools report [report options] [--case-id ID] [--problem-summary TEXT] [--mode MODE] [--output FILE] [--format markdown|json] [--charts-dir DIR] [--nmea-input FILE] [--secondary-input FILE]`

Builds a sanitized handoff summary from at least one saved JSON report: `--diagnose-report`, `--gga-report`, `--rtcm-report`, `--signal-report`, `--accuracy-report`, `--ephemeris-report`, or `--compare-report`. The summary lists rule outcomes, findings, quantitative evidence, limitations, and the handoff checklist (see [support guide section 10](support-guide.md#10-转人工交接清单)). It reads no log files unless `--charts-dir` is set. Describe the problem without private details in `--problem-summary`.

With `--charts-dir DIR` (needs the `plot` extra), static track, solution-state, signal, and error charts are written to `DIR` and linked relative to the Markdown output. `--nmea-input` selects the track source; otherwise the path recorded in a supplied report is used. `--secondary-input` overlays a second track.

The JSON form contains `case_id`, `status`, `needs_human`, `checklist`, and `markdown`. Exit codes: `0` success; `1` no report supplied, invalid input, or output error.

## JSON Schemas

Every JSON-emitting command has a versioned schema under [schemas/](schemas/):

| Command | Schema |
| --- | --- |
| `probe` | [probe-output.schema.json](schemas/probe-output.schema.json) |
| `analyze` | [analyze-output.schema.json](schemas/analyze-output.schema.json) |
| `signal` | [signal-output.schema.json](schemas/signal-output.schema.json) |
| `rtcm` | [rtcm-output.schema.json](schemas/rtcm-output.schema.json) |
| `split-rtcm` | [split-rtcm-output.schema.json](schemas/split-rtcm-output.schema.json) |
| `ephemeris` | [ephemeris-output.schema.json](schemas/ephemeris-output.schema.json) |
| `accuracy` | [accuracy-output.schema.json](schemas/accuracy-output.schema.json) |
| `eval` | [eval-output.schema.json](schemas/eval-output.schema.json) |
| `compare` | [compare-output.schema.json](schemas/compare-output.schema.json) |
| `plot` | [plot-output.schema.json](schemas/plot-output.schema.json) |
| `export` | [export-output.schema.json](schemas/export-output.schema.json) |
| `diagnose` | [diagnose-output.schema.json](schemas/diagnose-output.schema.json) |
| `report` | [report-output.schema.json](schemas/report-output.schema.json) |
