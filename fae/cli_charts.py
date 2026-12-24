"""Chart preparation and optional rendering for FAE commands."""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from .accuracy import LoadedTruth, SceneWindow, position_series
from .common import as_dict
from .evaluate import EvaluateInputError
from .report import ReportInputError
from .signal import collect_signal_series
from .visualize import VisualizationError, collect_plot_dataset, collect_track_pair, collect_track_series, write_plot_output


def plot(
    args: argparse.Namespace,
    *,
    dataset_collector: Callable[..., dict[str, object]] = collect_plot_dataset,
    png_renderer: Callable[..., Sequence[Path]] | None = None,
) -> dict[str, object]:
    if args.output is None and args.png_dir is None:
        raise VisualizationError("plot requires --output or --png-dir")
    renderer = png_renderer
    if args.png_dir is not None and renderer is None:
        from fae_plot.charts import render_png_charts as renderer

    dataset = dataset_collector(
        args.input, truth_path=args.truth, static_lla=args.static_lla, truth_format=args.truth_format,
        input_format=args.input_format, stream=args.stream, heading_path=args.heading_input,
        scenes_path=args.scenes, mode=args.mode, leap_seconds=args.leap_seconds,
        time_tolerance_s=args.time_tolerance,
    )
    png_paths = []
    if args.png_dir is not None and dataset["matched_epochs"]:
        assert renderer is not None
        try:
            png_paths = [str(path) for path in renderer(dataset, args.png_dir)]
        except RuntimeError as exc:
            raise VisualizationError(f"Cannot render PNG charts: {exc}") from exc
    report = write_plot_output(dataset, args.output, title=args.title)
    report["png_paths"] = png_paths
    return report


def relative_chart_links(
    chart_files: dict[str, str], charts_dir: Path, markdown_path: Path | None,
) -> dict[str, str]:
    if markdown_path is None:
        return chart_files
    return {
        key: Path(os.path.relpath(charts_dir / filename, markdown_path.parent)).as_posix()
        for key, filename in chart_files.items()
    }


def build_eval_dataset_options(
    args: argparse.Namespace,
    *,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
) -> dict[str, object]:
    reference_route = (
        position_series([epoch.point for epoch in preloaded_truth.epochs])
        if preloaded_truth is not None and preloaded_truth.epochs
        else None
    )
    return {
        "truth_path": args.truth,
        "static_lla": args.static_lla,
        "truth_format": args.truth_format,
        "scenes_path": args.scenes,
        "preloaded_truth": preloaded_truth,
        "preloaded_scenes": preloaded_scenes,
        "preloaded_reference_route": reference_route,
        "leap_seconds": args.leap_seconds,
        "time_tolerance_s": args.time_tolerance,
        "shared_route": True,
    }


def collect_eval_device_series(
    device_inputs: Sequence[tuple[str, Path]],
    args: argparse.Namespace,
    dataset_options: Mapping[str, object],
    *,
    dataset_collector: Callable[..., dict[str, object]] = collect_plot_dataset,
) -> list[tuple[str, dict[str, object]]]:
    return [
        (
            label,
            dataset_collector(
                path,
                input_format=args.format,
                heading_path=args.heading_input if not args.device else None,
                mode=args.mode,
                **dataset_options,
            ),
        )
        for label, path in device_inputs
    ]


def render_eval_charts(
    args: argparse.Namespace,
    *,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
) -> dict[str, str]:
    try:
        from fae_plot.charts import generate_eval_charts
    except ImportError as exc:
        raise EvaluateInputError(f"Static chart output requires fae_plot and matplotlib: {exc}") from exc

    dataset_options = build_eval_dataset_options(
        args, preloaded_truth=preloaded_truth, preloaded_scenes=preloaded_scenes,
    )
    device_inputs = args.device if args.device else [(args.input.name, args.input)]
    series_by_device = collect_eval_device_series(device_inputs, args, dataset_options)
    try:
        chart_files = generate_eval_charts(series_by_device, args.charts_dir)
    except RuntimeError as exc:
        raise EvaluateInputError(f"Cannot render static charts: {exc}") from exc
    return relative_chart_links(chart_files, args.charts_dir, args.markdown)


def available_report_file(path: object) -> Path | None:
    if isinstance(path, str) and path:
        candidate = Path(path)
        try:
            if candidate.is_file():
                return candidate
        except OSError:
            pass
    return None


def report_nmea_input(*reports: dict[str, object] | None) -> Path | None:
    for report in reports:
        if path := available_report_file(as_dict(as_dict(report).get("input")).get("path")):
            return path
    return None


def render_report_charts(args: argparse.Namespace, reports: dict[str, dict[str, object]]) -> dict[str, str]:
    signal_path = args.nmea_input or report_nmea_input(reports.get("signal_report"), reports.get("gga_report"))
    primary_path = signal_path or available_report_file(
        as_dict(reports.get("compare_report")).get("primary_path")
    )
    if primary_path is None and args.secondary_input is None:
        return {}
    try:
        from fae_plot.charts import generate_case_charts
    except ImportError as exc:
        raise ReportInputError(f"Static chart output requires fae_plot and matplotlib: {exc}") from exc

    track = secondary = None
    if args.secondary_input is None:
        track = collect_track_series(primary_path)
    elif primary_path is None:
        secondary = collect_track_series(args.secondary_input)
    else:
        track, secondary = collect_track_pair(primary_path, args.secondary_input)
    signal = collect_signal_series(signal_path) if signal_path is not None else None
    try:
        chart_files = generate_case_charts(
            args.charts_dir, track_dataset=track, signal_dataset=signal, secondary_dataset=secondary,
        )
        return relative_chart_links(chart_files, args.charts_dir, args.output)
    except (RuntimeError, ValueError) as exc:
        raise ReportInputError(f"Cannot render static charts: {exc}") from exc
