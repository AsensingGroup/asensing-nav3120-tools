"""Export full-resolution positioning and accuracy plots for offline browsers."""

from __future__ import annotations

import base64
import functools
import gzip
import importlib.resources
import json
import math
from collections.abc import Callable, Sequence
from html import escape
from pathlib import Path
from typing import cast

from .accuracy import LoadedTruth, SceneWindow, collect_accuracy_series, load_truth, position_series
from .common import as_dict
from .geo import TrackPoint
from .positioning import PositionEpoch, load_positions

_ERROR_COLUMNS = ("horizontal_m", "vertical_m", "along_track_m", "cross_track_m", "speed_mps", "heading_deg")


class VisualizationError(ValueError):
    """The plot input or output could not be processed."""


def collect_track_series(
    input_path: Path, *, input_format: str = "auto", stream: str = "auto", leap_seconds: float = 18.0,
    origin: TrackPoint | None = None,
    position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
) -> dict[str, object]:
    """Return all usable fixes in the supplied origin's or first fix's ENU frame."""
    epochs = _track_epochs(input_path, input_format, stream, leap_seconds, position_loader=position_loader)
    return _track_dataset(input_path, epochs, origin)


def collect_track_pair(
    primary_path: Path, secondary_path: Path, *, leap_seconds: float = 18.0,
    position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
) -> tuple[dict[str, object], dict[str, object]]:
    """Return primary and secondary series projected into one local ENU frame."""
    primary = _track_epochs(primary_path, "auto", "auto", leap_seconds, position_loader=position_loader)
    secondary = _track_epochs(secondary_path, "auto", "auto", leap_seconds, position_loader=position_loader)
    origin = (primary or secondary)[0].point if primary or secondary else None
    return _track_dataset(primary_path, primary, origin), _track_dataset(secondary_path, secondary, origin)


def _track_epochs(
    input_path: Path, input_format: str, stream: str, leap_seconds: float,
    *, position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
) -> list[PositionEpoch]:
    if not math.isfinite(leap_seconds):
        raise VisualizationError("leap_seconds must be finite")
    try:
        _, epochs = position_loader(
            input_path, input_format=input_format, stream=stream, leap_seconds=leap_seconds,
        )
    except (OSError, ValueError) as exc:
        raise VisualizationError(f"Cannot load positioning track: {exc}") from exc
    return epochs


def _track_dataset(
    input_path: Path, epochs: list[PositionEpoch], origin: TrackPoint | None,
) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "has_truth": False,
        "mode": None,
        "input_path": str(input_path),
        "reference_path": None,
        "total_epochs": len(epochs),
        "matched_epochs": len(epochs),
        "summary": None,
        "series": position_series([epoch.point for epoch in epochs], origin=origin),
    }


def collect_plot_dataset(
    input_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    input_format: str = "auto",
    stream: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    preloaded_truth: LoadedTruth | None = None,
    preloaded_scenes: Sequence[SceneWindow] | None = None,
    preloaded_reference_route: dict[str, object] | None = None,
    mode: str | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    shared_route: bool = False,
    origin: TrackPoint | None = None,
    position_loader: Callable[..., tuple[str, list[PositionEpoch]]] = load_positions,
    accuracy_collector: Callable[..., dict[str, object]] = collect_accuracy_series,
    truth_loader: Callable[..., LoadedTruth] | None = None,
) -> dict[str, object]:
    """Collect full-resolution epochs in the truth or supplied local ENU frame."""
    if truth_path is not None or static_lla is not None or preloaded_truth is not None:
        truth = preloaded_truth
        if truth is None and shared_route and truth_path is not None:
            active_truth_loader = load_truth if truth_loader is None else truth_loader
            truth = active_truth_loader(
                truth_path, truth_format=truth_format, leap_seconds=leap_seconds,
                time_tolerance_s=time_tolerance_s, include_headings=mode == "ort",
            )
        route_origin = truth.epochs[0].point if shared_route and truth is not None and truth.epochs else None
        dataset = accuracy_collector(
            input_path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format,
            input_format=input_format, stream=stream, heading_path=heading_path, scenes_path=scenes_path,
            preloaded_truth=truth, preloaded_scenes=preloaded_scenes,
            mode=mode, leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
            route_origin=route_origin,
        )
        if route_origin is not None and truth is not None:
            reference = (
                preloaded_reference_route
                if preloaded_reference_route is not None
                else position_series([epoch.point for epoch in truth.epochs])
            )
            dataset["route"] = {
                **as_dict(dataset["route"]), "ref_east_m": reference["east_m"],
                "ref_north_m": reference["north_m"], "ref_time_s": reference["time_s"],
            }
        return dataset
    dataset = collect_track_series(
        input_path, input_format=input_format, stream=stream, leap_seconds=leap_seconds,
        origin=origin, position_loader=position_loader,
    )
    dataset["mode"] = mode
    return dataset


@functools.lru_cache(maxsize=1)
def _load_interactive_template() -> str:
    return importlib.resources.files("fae.templates").joinpath("interactive.html").read_text(encoding="utf-8")


def render_interactive_html(dataset: dict[str, object], *, title: str | None = None) -> str:
    """Render a self-contained HTML page with every epoch and unsigned error magnitudes."""
    series = cast(dict[str, list[float | None] | None], dataset["series"])
    try:
        magnitude_series = {
            **series,
            **{
                key: [abs(value) if value is not None and math.isfinite(value) else None for value in values]
                for key in _ERROR_COLUMNS if (values := series.get(key)) is not None
            },
        }
        payload = json.dumps(
            {**dataset, "series": magnitude_series}, ensure_ascii=False, allow_nan=False, separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise VisualizationError(f"Cannot encode plot data: {exc}") from exc
    compressed = base64.b64encode(gzip.compress(payload.encode("utf-8"), compresslevel=6, mtime=0)).decode("ascii")
    page_title = escape("FAE positioning plots" if title is None else title)
    return _load_interactive_template().replace("{payload}", compressed).replace("{title}", page_title)


def write_plot_output(
    dataset: dict[str, object], html_path: Path | None, *, title: str | None = None,
) -> dict[str, object]:
    """Write the HTML if requested and summarize the full-resolution plot."""
    series = cast(dict[str, list[object] | None], dataset["series"])
    plotted_epochs = len(series["time_s"] or [])
    if html_path is not None:
        document = render_interactive_html(dataset, title=title)
        try:
            html_path.parent.mkdir(parents=True, exist_ok=True)
            html_path.write_text(document, encoding="utf-8")
        except OSError as exc:
            raise VisualizationError(f"Cannot write plot HTML: {exc}") from exc
    return {
        "schema_version": "1.0",
        "status": "ok" if plotted_epochs else "no_usable_points",
        "has_truth": dataset["has_truth"],
        "mode": dataset["mode"],
        "input_path": dataset["input_path"],
        "reference_path": dataset["reference_path"],
        "html_path": str(html_path) if html_path is not None else "",
        "png_paths": [],
        "plotted_epochs": plotted_epochs,
        "total_epochs": dataset["total_epochs"],
        "downsampled": False,
    }


def export_interactive_html(
    input_path: Path,
    output_path: Path,
    *,
    truth_path: Path | None = None,
    static_lla: tuple[float, float, float] | None = None,
    truth_format: str = "auto",
    input_format: str = "auto",
    stream: str = "auto",
    heading_path: Path | None = None,
    scenes_path: Path | None = None,
    mode: str | None = None,
    leap_seconds: float = 18.0,
    time_tolerance_s: float = 0.05,
    title: str | None = None,
    dataset_collector: Callable[..., dict[str, object]] = collect_plot_dataset,
) -> dict[str, object]:
    """Export a standalone HTML plot and return its machine-readable summary."""
    dataset = dataset_collector(
        input_path, truth_path=truth_path, static_lla=static_lla, truth_format=truth_format,
        input_format=input_format, stream=stream, heading_path=heading_path, scenes_path=scenes_path,
        mode=mode, leap_seconds=leap_seconds, time_tolerance_s=time_tolerance_s,
    )
    return write_plot_output(dataset, output_path, title=title)
