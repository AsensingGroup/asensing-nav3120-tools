"""Command line entry point for the deterministic GNSS analysis tools."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from functools import partial
from typing import Any

from .accuracy import AccuracyInputError, evaluate_accuracy
from .analyze import analyze_gga
from .cli_args import DIAGNOSE_REPORT_SOURCES, HANDOFF_REPORT_SOURCES, normalize_argv
from .cli_args import build_parser as build_parser
from .cli_charts import plot, render_eval_charts, render_report_charts
from .common import write_json_file
from .diagnose import DiagnoseInputError, diagnose_evidence, load_json_report
from .ephemeris import EphemerisInputError, analyze_ephemeris
from .evaluate import (
    EvaluateInputError,
    compare_tracks,
    evaluate_comparison,
    evaluate_field_test,
    preload_evaluation_reference,
    render_compare_markdown,
    render_eval_csv,
    render_eval_markdown,
)
from .export import ExportConfigError, export_geojson, export_kml, export_nmea_filtered
from .probe import ProbeConfigError, probe_input
from .report import ReportInputError, build_report_bundle
from .rtcm import analyze_rtcm
from .signal import SignalInputError, analyze_signal
from .split_rtcm import SplitRtcmError, split_rtcm
from .visualize import VisualizationError

EXIT_OK = 0
EXIT_INPUT_ERROR = 1
EXIT_NO_USABLE_DATA = 2


def write_json(payload: dict[str, object]) -> None:
    """Write the report to stdout as stable, indented UTF-8 JSON."""
    json.dump(payload, sys.stdout, ensure_ascii=False, indent=2, sort_keys=False)
    sys.stdout.write("\n")


def input_error(error: Exception | str) -> int:
    """Print an input error to stderr and return EXIT_INPUT_ERROR."""
    print(f"error: {error}", file=sys.stderr)
    return EXIT_INPUT_ERROR


def write_analysis_report(report: dict[str, object]) -> int:
    """Write an analysis report as JSON and return its status exit code."""
    write_json(report)
    return EXIT_OK if report["status"] == "ok" else EXIT_NO_USABLE_DATA


def write_status_report(report: dict[str, object], *, no_data_statuses: tuple[str, ...]) -> int:
    """Write a report as JSON and map its status to a CLI exit code."""
    write_json(report)
    if report["status"] == "ok":
        return EXIT_OK
    if report["status"] in no_data_statuses:
        return EXIT_NO_USABLE_DATA
    return EXIT_INPUT_ERROR


def diagnosis_exit_code(status: object) -> int:
    """Map a diagnosis or pipeline status string to a CLI exit code."""
    if status == "insufficient_data":
        return EXIT_NO_USABLE_DATA
    return EXIT_OK if status in ("completed", "needs_human") else EXIT_INPUT_ERROR


def load_reports(
    args: argparse.Namespace, sources: tuple[str, ...]
) -> dict[str, dict[str, object]]:
    """Load supplied JSON report files keyed by `<source>_report`."""
    return {
        f"{source}_report": load_json_report(path)
        for source in sources
        if (path := getattr(args, f"{source}_report")) is not None
    }


def reference_options(args: argparse.Namespace) -> dict[str, Any]:
    """Extract reference truth/static options from parsed CLI arguments."""
    return {
        "truth_path": args.truth,
        "static_lla": args.static_lla,
        "truth_format": args.truth_format,
        "mode": args.mode,
        "leap_seconds": args.leap_seconds,
        "time_tolerance_s": args.time_tolerance,
    }


def diagnosis_threshold_options(args: argparse.Namespace) -> dict[str, Any]:
    """Extract GNSS diagnosis threshold options from parsed CLI arguments."""
    return {
        "max_diff_age_s": args.max_diff_age,
        "min_satellites": args.min_satellites,
        "max_hdop": args.max_hdop,
        "max_single_vertical_median_m": args.max_single_vertical_median,
        "max_low_cn0_ratio": args.max_low_cn0_ratio,
    }


def save_evaluation_outputs(
    args: argparse.Namespace, report: dict[str, object],
    render_markdown: Callable[[dict[str, object]], str],
) -> None:
    """Persist optional JSON and Markdown evaluation outputs to disk."""
    if args.output is not None:
        write_json_file(args.output, report)
    if args.markdown is not None:
        args.markdown.write_text(render_markdown(report), encoding="utf-8")


def handle_analyze(args: argparse.Namespace) -> int:
    """Run the `analyze` subcommand."""
    try:
        if not args.gga.is_file():
            raise FileNotFoundError(f"input file not found: {args.gga}")
        report = analyze_gga(
            args.gga,
            expected_interval=args.expected_interval,
            gap_factor=args.gap_factor,
        )
    except (OSError, ValueError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def _handle_accuracy(args: argparse.Namespace) -> int:
    try:
        report = evaluate_accuracy(
            args.nmea,
            **reference_options(args),
            error_threshold_m=args.error_threshold,
            input_format=args.input_format,
            stream=args.stream,
            heading_path=args.heading_input,
            scenes_path=args.scenes,
        )
    except AccuracyInputError as exc:
        return input_error(exc)
    return write_status_report(report, no_data_statuses=("no_matched_epochs",))


def _handle_plot(args: argparse.Namespace) -> int:
    try:
        report = plot(args)
    except ImportError as exc:
        return input_error(f"PNG output requires fae_plot and matplotlib: {exc}")
    except (OSError, ValueError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def _handle_eval(args: argparse.Namespace) -> int:
    try:
        if args.device and args.heading_input is not None:
            raise EvaluateInputError("--heading-input requires a positional input")
        reference = reference_options(args)
        preloaded_truth = preloaded_scenes = None
        if args.device or args.charts_dir is not None:
            preloaded_truth, preloaded_scenes = preload_evaluation_reference(**reference, scenes_path=args.scenes)
        options = {
            **reference,
            "input_format": args.format,
            "scenes_path": args.scenes,
            "max_horizontal_rms_m": args.max_horizontal_rms,
            "min_fixed_rate_pct": args.min_fixed_rate,
            "preloaded_truth": preloaded_truth,
            "preloaded_scenes": preloaded_scenes,
        }
        if args.device:
            report = evaluate_comparison(args.device, **options)
            usable = any(device["status"] == "ok" for device in report["devices"])
        else:
            report = evaluate_field_test(args.input, heading_path=args.heading_input, **options)
            usable = report["status"] == "ok"
        chart_links = (
            render_eval_charts(
                args, preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes,
            )
            if args.charts_dir is not None and usable
            else None
        )
        if args.csv is not None:
            with args.csv.open("w", encoding="utf-8-sig", newline="") as output:
                output.write(render_eval_csv(report))
        render_markdown = partial(
            render_eval_markdown, chart_links=chart_links, style=args.report_style, title=args.title,
        )
        save_evaluation_outputs(args, report, render_markdown)
    except (EvaluateInputError, VisualizationError, OSError) as exc:
        return input_error(exc)
    write_json(report)
    return EXIT_OK if usable else EXIT_NO_USABLE_DATA


def _handle_compare(args: argparse.Namespace) -> int:
    try:
        report = compare_tracks(
            args.primary, args.secondary,
            primary_format=args.primary_format, secondary_format=args.secondary_format,
            primary_label=args.primary_label, secondary_label=args.secondary_label,
            scenes_path=args.scenes, **reference_options(args),
        )
        usable = report["status"] == "ok"
        save_evaluation_outputs(args, report, render_compare_markdown)
    except (EvaluateInputError, VisualizationError, OSError) as exc:
        return input_error(exc)
    write_json(report)
    return EXIT_OK if usable else EXIT_NO_USABLE_DATA


def handle_rtcm(args: argparse.Namespace) -> int:
    """Run the `rtcm` subcommand."""
    try:
        report = analyze_rtcm(args.rtcm, args.expected_interval, args.gap_factor)
    except (OSError, ValueError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def _handle_split_rtcm(args: argparse.Namespace) -> int:
    try:
        report = split_rtcm(args.input, args.output_dir, prefix=args.prefix, mode=args.mode)
    except (SplitRtcmError, OSError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def handle_ephemeris(args: argparse.Namespace) -> int:
    """Run the `ephemeris` subcommand."""
    try:
        report = analyze_ephemeris(
            args.input,
            input_format=args.format,
            max_samples=args.max_samples,
        )
    except (EphemerisInputError, OSError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def handle_signal(args: argparse.Namespace) -> int:
    """Run the `signal` subcommand."""
    try:
        report = analyze_signal(
            args.input,
            elevation_mask_deg=args.elevation_mask,
            low_cn0_threshold_dbhz=args.low_cn0,
            constellations=args.constellations,
        )
    except (SignalInputError, OSError, ValueError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def _handle_probe(args: argparse.Namespace) -> int:
    try:
        report = probe_input(args.input, max_scan_bytes=args.max_scan_bytes)
    except (ProbeConfigError, OSError) as exc:
        return input_error(exc)
    write_json(report)
    return EXIT_NO_USABLE_DATA if report["status"] == "unknown_format" else EXIT_OK


def _handle_diagnose(args: argparse.Namespace) -> int:
    try:
        reports = load_reports(args, DIAGNOSE_REPORT_SOURCES)
        if not reports:
            options = ", ".join(f"--{source}-report" for source in DIAGNOSE_REPORT_SOURCES)
            raise DiagnoseInputError(f"supply at least one report: {options}")
        report = diagnose_evidence(**reports, mode=args.mode, **diagnosis_threshold_options(args))
    except DiagnoseInputError as exc:
        return input_error(exc)
    write_json(report)
    return diagnosis_exit_code(report["status"])


def handle_export(args: argparse.Namespace) -> int:
    """Run the `export` subcommand."""
    try:
        if args.format == "nmea":
            report = export_nmea_filtered(
                args.nmea, args.output, min_interval_s=args.min_interval,
                include_rmc=not args.no_rmc,
            )
        else:
            options = {}
            if args.coordinate_mode is not None:
                options["coordinate_mode"] = args.coordinate_mode
            export_track = export_geojson if args.format == "geojson" else export_kml
            report = export_track(args.nmea, args.output, min_interval_s=args.min_interval, **options)
    except (OSError, ExportConfigError) as exc:
        return input_error(exc)
    return write_analysis_report(report)


def _handle_report(args: argparse.Namespace) -> int:
    try:
        reports = load_reports(args, HANDOFF_REPORT_SOURCES)
        chart_links = render_report_charts(args, reports) if reports and args.charts_dir is not None else None
        bundle = build_report_bundle(
            **reports, chart_links=chart_links,
            case_id=args.case_id, problem_summary=args.problem_summary, mode=args.mode, output_path=args.output,
        )
    except (DiagnoseInputError, ReportInputError, SignalInputError, VisualizationError, OSError) as exc:
        return input_error(exc)
    if args.format == "json":
        write_json(bundle)
    else:
        print(bundle["markdown"], end="")
    return EXIT_OK


_COMMAND_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "analyze": handle_analyze,
    "accuracy": _handle_accuracy,
    "plot": _handle_plot,
    "eval": _handle_eval,
    "compare": _handle_compare,
    "rtcm": handle_rtcm,
    "split-rtcm": _handle_split_rtcm,
    "ephemeris": handle_ephemeris,
    "signal": handle_signal,
    "probe": _handle_probe,
    "diagnose": _handle_diagnose,
    "export": handle_export,
    "report": _handle_report,
}


def main(argv: list[str] | None = None) -> int:
    """Run the requested subcommand and return the process exit code."""
    argv = normalize_argv(sys.argv[1:] if argv is None else argv)
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        if exc.code == 2:
            return EXIT_INPUT_ERROR
        raise

    handler = _COMMAND_HANDLERS.get(args.command)
    return EXIT_INPUT_ERROR if handler is None else handler(args)
