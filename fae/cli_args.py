"""Argument definitions for the FAE command line."""

from __future__ import annotations

import argparse
import math
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .accuracy import TRUTH_FORMATS
from .common import DEFAULT_GAP_FACTOR
from .diagnose import (
    DEFAULT_MAX_DIFF_AGE_S,
    DEFAULT_MAX_HDOP,
    DEFAULT_MAX_LOW_CN0_RATIO,
    DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M,
    DEFAULT_MIN_SATELLITES,
)
from .ephemeris import DEFAULT_MAX_SAMPLES as DEFAULT_EPHEMERIS_MAX_SAMPLES
from .ephemeris import VALID_EPHEMERIS_FORMATS
from .evaluate import DEFAULT_MIN_FIXED_RATE_PCT, EVAL_REPORT_STYLES
from .export import VALID_COORDINATE_MODES
from .modes import VALID_MODES
from .positioning import POSITIONING_FORMATS, VALID_STREAMS
from .probe import DEFAULT_MAX_SCAN_BYTES
from .signal import DEFAULT_ELEVATION_MASK_DEG, DEFAULT_LOW_CN0_THRESHOLD_DBHZ, VALID_CONSTELLATIONS
from .split_rtcm import VALID_SPLIT_MODES

DIAGNOSE_REPORT_SOURCES = ("gga", "rtcm", "signal", "accuracy", "ephemeris", "compare")
HANDOFF_REPORT_SOURCES = ("diagnose", *DIAGNOSE_REPORT_SOURCES)


def add_sampling_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--expected-interval",
        type=float,
        metavar="SECONDS",
        help="Expected epoch interval; default: infer the median interval.",
    )
    parser.add_argument(
        "--gap-factor",
        type=float,
        default=DEFAULT_GAP_FACTOR,
        metavar="FACTOR",
        help=f"Gap threshold as a multiple of the expected interval; default: {DEFAULT_GAP_FACTOR}.",
    )


def add_report_arguments(parser: argparse.ArgumentParser, sources: tuple[str, ...]) -> None:
    for source in sources:
        command = "analyze" if source == "gga" else source
        parser.add_argument(f"--{source}-report", type=Path, help=f"JSON output from {command}.")


def parse_mib_limit(value: str, *, zero_is_unlimited: bool = False) -> int | None:
    size = float(value) * (1 << 20)
    if zero_is_unlimited and size == 0:
        try:
            if Decimal(value).is_zero():
                return None
        except InvalidOperation:
            pass
    if not math.isfinite(size) or size < 1:
        raise argparse.ArgumentTypeError("expected a finite positive size of at least one byte")
    return int(size)


def parse_max_scan_bytes(value: str) -> int | None:
    return parse_mib_limit(value, zero_is_unlimited=True)


def parse_static_lla(value: str) -> tuple[float, float, float]:
    try:
        latitude, longitude, altitude = map(float, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers: LAT,LON,ALT") from exc
    return latitude, longitude, altitude


def parse_eval_device(value: str) -> tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("expected NAME=PATH with a non-empty name and path")
    return name.strip(), Path(path)


def add_reference_arguments(parser: argparse.ArgumentParser, *, reference_required: bool) -> None:
    reference = parser.add_mutually_exclusive_group(required=reference_required)
    reference.add_argument("--truth", type=Path, help="Truth track file.")
    reference.add_argument(
        "--static-lla", type=parse_static_lla, metavar="LAT,LON,ALT",
        help="Static WGS84 latitude and longitude in degrees, ellipsoidal height in meters.",
    )
    parser.add_argument(
        "--truth-format", choices=TRUTH_FORMATS, default="auto", help="Truth track format; default: auto."
    )
    parser.add_argument(
        "--leap-seconds", type=float, default=18.0, metavar="FLOAT",
        help="GPS-to-UTC offset for GPS timestamps; default: 18.0.",
    )
    add_time_tolerance_argument(parser)


def add_time_tolerance_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--time-tolerance", type=float, default=0.05, metavar="SECONDS",
        help="Maximum time difference for matching epochs; default: 0.05.",
    )


def add_accuracy_arguments(parser: argparse.ArgumentParser, *, reference_required: bool) -> None:
    add_reference_arguments(parser, reference_required=reference_required)
    parser.add_argument(
        "--error-threshold", type=float, metavar="METERS", help="Horizontal error threshold for excursions."
    )


def _add_positioning_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--input-format", choices=POSITIONING_FORMATS, default="auto")
    parser.add_argument("--stream", choices=VALID_STREAMS, default="auto", help="Positioning stream.")
    parser.add_argument(
        "--heading-input", type=Path, default=None,
        help="Optional separate heading log file for ORT mode (for example .ort.nmea).",
    )
    parser.add_argument("--mode", choices=VALID_MODES, help="Algorithm mode for accuracy metrics.")
    parser.add_argument("--scenes", type=Path, help="Scene time windows file.")


def add_report_output_arguments(parser: argparse.ArgumentParser, *, json_option: str = "--output") -> None:
    parser.add_argument(json_option, dest="output", type=Path, help="Also save the JSON report to this file.")
    parser.add_argument("--markdown", type=Path, help="Save the Markdown report to this file.")


def add_diagnosis_threshold_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--max-diff-age", type=float, default=DEFAULT_MAX_DIFF_AGE_S, metavar="SECONDS",
        help=f"Maximum differential age; default: {DEFAULT_MAX_DIFF_AGE_S}.",
    )
    parser.add_argument(
        "--min-satellites", type=int, default=DEFAULT_MIN_SATELLITES, metavar="N",
        help=f"Minimum satellite count; default: {DEFAULT_MIN_SATELLITES}.",
    )
    parser.add_argument(
        "--max-hdop", type=float, default=DEFAULT_MAX_HDOP, metavar="FLOAT",
        help=f"Maximum HDOP; default: {DEFAULT_MAX_HDOP}.",
    )
    parser.add_argument(
        "--max-single-vertical-median", type=float, default=DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M,
        metavar="METERS",
        help=f"Maximum median single-point vertical error in meters; default: {DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M}.",
    )
    parser.add_argument(
        "--max-low-cn0-ratio", type=float, default=DEFAULT_MAX_LOW_CN0_RATIO, metavar="RATIO",
        help=f"Maximum GSV low-C/N0 observation ratio (0..1); default: {DEFAULT_MAX_LOW_CN0_RATIO}.",
    )


def normalize_argv(argv: list[str]) -> list[str]:
    if argv and argv[0] in ("accuracy", "plot", "eval", "compare"):
        # Argparse treats a leading minus in a comma-separated tuple as a flag.
        for index in range(1, len(argv) - 1):
            value = argv[index + 1]
            if (
                argv[index] == "--static-lla" and value.startswith("-")
                and not value.startswith("--") and "," in value
            ):
                return [*argv[:index], f"--static-lla={value}", *argv[index + 2:]]
    return argv


def add_analyze_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    analyze = subparsers.add_parser(
        "analyze",
        help="Summarise GGA coverage, solution quality and data gaps.",
    )
    analyze.add_argument(
        "--gga",
        type=Path,
        required=True,
        help="Text log containing NMEA GGA sentences.",
    )
    add_sampling_arguments(analyze)
    return analyze


def add_rtcm_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    rtcm = subparsers.add_parser(
        "rtcm", help="Inspect binary RTCM3 frames, message types and observation timing."
    )
    rtcm.add_argument("--rtcm", type=Path, required=True, help="Binary RTCM3 file.")
    add_sampling_arguments(rtcm)
    return rtcm


def add_ephemeris_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    ephemeris = subparsers.add_parser(
        "ephemeris", help="Inspect RTCM3 or RINEX broadcast ephemeris health and same-TOE conflicts."
    )
    ephemeris.add_argument("--input", type=Path, required=True, help="RTCM3 binary or RINEX NAV file.")
    ephemeris.add_argument(
        "--format", choices=VALID_EPHEMERIS_FORMATS, default="auto",
        help="Input format; default: auto.",
    )
    ephemeris.add_argument(
        "--max-samples", type=int, default=DEFAULT_EPHEMERIS_MAX_SAMPLES, metavar="N",
        help=f"Maximum conflict/unhealthy samples to report; default: {DEFAULT_EPHEMERIS_MAX_SAMPLES}.",
    )
    return ephemeris


def add_signal_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    signal = subparsers.add_parser(
        "signal", help="Inspect NMEA GSV satellite tracking and per-band C/N0 signal quality."
    )
    signal.add_argument("--input", type=Path, required=True, help="Text log containing NMEA GSV sentences.")
    signal.add_argument(
        "--elevation-mask",
        type=float,
        default=DEFAULT_ELEVATION_MASK_DEG,
        metavar="DEG",
        help=f"Minimum satellite elevation angle in degrees; default: {DEFAULT_ELEVATION_MASK_DEG}.",
    )
    signal.add_argument(
        "--low-cn0",
        type=float,
        default=DEFAULT_LOW_CN0_THRESHOLD_DBHZ,
        metavar="DBHZ",
        help=f"Low C/N0 threshold in dB-Hz; default: {DEFAULT_LOW_CN0_THRESHOLD_DBHZ}.",
    )
    signal.add_argument(
        "--constellations",
        nargs="+",
        choices=VALID_CONSTELLATIONS,
        help="Optional subset of constellations to include.",
    )
    return signal


def add_export_subparser(subparsers: argparse._SubParsersAction[argparse.ArgumentParser]) -> argparse.ArgumentParser:
    export = subparsers.add_parser("export", help="Filter NMEA fixes or export them as track points.")
    export.add_argument("--nmea", type=Path, required=True, help="Input NMEA log file.")
    export.add_argument("--format", choices=("nmea", "geojson", "kml"), required=True)
    export.add_argument("--output", type=Path, required=True, help="Export destination.")
    export.add_argument("--min-interval", type=float, metavar="SECONDS",
                        help="Minimum interval between retained GGA fixes.")
    export.add_argument(
        "--coordinate-mode", choices=VALID_COORDINATE_MODES,
        help="Default: relative for GeoJSON, raw for KML; ignored for NMEA.",
    )
    export.add_argument("--no-rmc", action="store_true", help="Omit RMC sentences from NMEA output.")
    return export


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the FAE subcommands."""
    parser = argparse.ArgumentParser(
        prog="fae",
        description="Deterministic GNSS log analysis for first-line support.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    add_analyze_subparser(subparsers)

    accuracy = subparsers.add_parser(
        "accuracy", help="Compare positioning fixes against a truth track or a static WGS84 position."
    )
    accuracy.add_argument("--nmea", "--input", type=Path, required=True, help="Input positioning log file.")
    _add_positioning_arguments(accuracy)
    add_accuracy_arguments(accuracy, reference_required=True)

    plot = subparsers.add_parser("plot", help="Plot every positioning epoch, with optional reference errors.")
    plot.add_argument("--input", type=Path, required=True, help="Input positioning log file.")
    plot.add_argument("--output", type=Path, help="Save a self-contained interactive HTML plot.")
    plot.add_argument("--png-dir", type=Path, help="Save PNG charts (requires fae_plot and matplotlib).")
    plot.add_argument("--title", help="Custom HTML plot title.")
    _add_positioning_arguments(plot)
    add_reference_arguments(plot, reference_required=False)

    field_eval = subparsers.add_parser("eval", help="Evaluate a field test against a truth track or static position.")
    eval_inputs = field_eval.add_mutually_exclusive_group(required=True)
    eval_inputs.add_argument("input", nargs="?", type=Path, help="Field positioning log file.")
    eval_inputs.add_argument(
        "--device", action="append", type=parse_eval_device, metavar="NAME=PATH", help="Named field log (repeatable).",
    )
    field_eval.add_argument("--mode", choices=VALID_MODES, default="rtk")
    field_eval.add_argument("--format", choices=POSITIONING_FORMATS, default="auto")
    field_eval.add_argument("--scenes", type=Path, help="Scene time windows file.")
    field_eval.add_argument("--csv", type=Path, help="Save the precision tables to a UTF-8-SIG CSV file.")
    field_eval.add_argument(
        "--charts-dir", type=Path,
        help="Generate static PNG charts in this directory and embed them into Markdown.",
    )
    field_eval.add_argument("--heading-input", type=Path, help="Separate heading log for single-device ORT mode.")
    field_eval.add_argument(
        "--report-style", choices=EVAL_REPORT_STYLES, default="diagnostic",
        help="Markdown report style; default: diagnostic.",
    )
    field_eval.add_argument("--title", help="Optional Markdown report title.")
    field_eval.add_argument("--max-horizontal-rms", type=float, metavar="METERS")
    field_eval.add_argument(
        "--min-fixed-rate", type=float, default=DEFAULT_MIN_FIXED_RATE_PCT, metavar="PERCENT",
        help=f"Minimum RTK fixed rate; default: {DEFAULT_MIN_FIXED_RATE_PCT:g}.",
    )
    add_reference_arguments(field_eval, reference_required=True)
    add_report_output_arguments(field_eval)

    compare = subparsers.add_parser("compare", help="Compare two existing positioning tracks.")
    compare.add_argument("--primary", type=Path, required=True, help="Primary positioning log file.")
    compare.add_argument("--secondary", type=Path, required=True, help="Secondary positioning log file.")
    compare.add_argument("--primary-label", default="primary", help="Display label for the primary track.")
    compare.add_argument("--secondary-label", default="secondary", help="Display label for the secondary track.")
    compare.add_argument("--mode", choices=VALID_MODES)
    compare.add_argument("--scenes", type=Path, help="Scene time windows file.")
    for track in ("primary", "secondary"):
        compare.add_argument(f"--{track}-format", choices=POSITIONING_FORMATS, default="auto")
    add_reference_arguments(compare, reference_required=False)
    add_report_output_arguments(compare)

    add_rtcm_subparser(subparsers)

    split = subparsers.add_parser(
        "split-rtcm", help="Separate base and rover RTCM3 streams."
    )
    split.add_argument("--input", type=Path, required=True, help="Mixed binary log file.")
    split.add_argument("--output-dir", type=Path, required=True, help="Directory for the split streams.")
    split.add_argument("--prefix", help="Output filename prefix; default: input filename stem.")
    split.add_argument("--mode", choices=VALID_SPLIT_MODES, default="auto", help="Split mode; default: auto.")

    add_ephemeris_subparser(subparsers)
    add_signal_subparser(subparsers)

    probe = subparsers.add_parser("probe", help="Identify the format of a GNSS input log.")
    probe.add_argument("--input", type=Path, required=True, help="Input log file.")
    probe.add_argument(
        "--max-scan-mb", type=parse_max_scan_bytes, dest="max_scan_bytes",
        default=DEFAULT_MAX_SCAN_BYTES, metavar="MIB",
        help="Maximum MiB to scan; 0 scans the full file; default: 16 MiB.",
    )

    diagnose = subparsers.add_parser(
        "diagnose", help="Evaluate first-line rules from one or more JSON reports."
    )
    add_report_arguments(diagnose, DIAGNOSE_REPORT_SOURCES)
    diagnose.add_argument("--mode", choices=VALID_MODES, default=None, help="Algorithm mode for mode-aware rules.")
    add_diagnosis_threshold_arguments(diagnose)

    add_export_subparser(subparsers)

    report = subparsers.add_parser("report", help="Prepare a support summary from JSON reports.")
    add_report_arguments(report, HANDOFF_REPORT_SOURCES)
    report.add_argument("--mode", choices=VALID_MODES, default=None, help="Algorithm mode for report context.")
    report.add_argument("--case-id", help="Case identifier.")
    report.add_argument("--problem-summary", help="Problem description without private details.")
    report.add_argument("--output", type=Path, help="Also save the Markdown to this path.")
    report.add_argument("--charts-dir", type=Path, help="Save static PNG charts and embed links in the Markdown.")
    report.add_argument("--nmea-input", type=Path, help="NMEA input for charts; default: an available report input.")
    report.add_argument(
        "--secondary-input", type=Path, help="Secondary positioning input overlaid on the track chart."
    )
    report.add_argument("--format", choices=("markdown", "json"), default="markdown",
                        help="Stdout format; default: markdown.")
    return parser
