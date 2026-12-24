"""Render collected FAE series as headless PNG charts."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import floor, isfinite, nan
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict, TypeGuard, cast

from fae.accuracy import error_summary
from fae.nmea import format_clock_time, nearest_clock_day_offset_s, unwrap_time
from fae.signal import DEFAULT_HIGH_CN0_THRESHOLD_DBHZ

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

FixState = tuple[tuple[str, ...], int | None, str, tuple[str, str], tuple[str, str]]

_CJK_FONTS = (
    "SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei", "PingFang SC",
)
QUALITY_STYLES: tuple[FixState, ...] = (
    (("invalid",), 0, "#94a3b8", ("Invalid", "无效"), ("Invalid", "无效")),
    (("single_point", "single"), 1, "#f08080", ("Single point", "单点定位"), ("Single", "单点")),
    (("differential", "dgps"), 2, "#00bfff", ("Differential", "差分解"), ("Diff", "差分")),
    (("rtk_float", "float"), 5, "#f59e0b", ("Float", "浮点解"), ("Float", "浮点")),
    (("rtk_fixed", "fixed"), 4, "#32cd32", ("Fixed", "固定解"), ("Fixed", "固定")),
    (("estimated_dr", "dead_reckoning"), 6, "#8b5cf6", ("Dead reckoning", "航位推算"), ("DR", "DR")),
    ((), None, "#64748b", ("Other", "其他"), ("Other", "其他")),
)
_LINE_GAP_S = 5.0
_TRACK_PADDING = 0.05
_TRACK_COLORS = ("steelblue", "seagreen", "darkorange", "crimson")
_TRACK_LINESTYLES = ("--", "-", "-.", ":")
_TRACK_MARKERS = ("o", "x", "^", "s", "D", "v")
_PRIMARY_NAME = "主轨迹"
_SECONDARY_NAME = "对比轨迹"
_SIGMA_LEVELS_PCT = (68.3, 95.4, 99.7)
_SIGNAL_BANDS = ("L1", "L2", "L5")
Label = Callable[[str, str], str]
DrawChart = Callable[["Figure", Label], None]


class PlotDependencyError(RuntimeError):
    """Raised when the optional Matplotlib dependency is unavailable."""


class PlotSeries(TypedDict):
    time_s: list[float]
    quality: list[str]
    satellite_count: list[int | None]
    diff_age_s: NotRequired[list[float | None]]
    east_m: list[float]
    north_m: list[float]
    ref_east_m: list[float] | None
    ref_north_m: list[float] | None
    ref_time_s: NotRequired[list[float]]
    horizontal_m: list[float | None] | None
    vertical_m: list[float | None] | None
    along_track_m: list[float | None] | None
    cross_track_m: list[float | None] | None
    speed_mps: list[float | None] | None
    heading_deg: list[float | None] | None


class _SignalSeries(TypedDict):
    utc_s: list[float]
    tracked_satellites: list[int]
    satellites_above_high_cn0: list[int]
    bands: dict[str, list[float | None]]


@dataclass(frozen=True)
class DeviceSeries:
    name: str
    series: PlotSeries
    mode: object = None
    color: str | None = None
    route: PlotSeries | None = None
    english_name: str | None = None


_CDF_CURVES = (
    ("horizontal_m", "Horizontal", "水平"),
    ("vertical_m", "|Vertical|", "|垂直|"),
    ("along_track_m", "|Along-track|", "|沿轨|"),
    ("cross_track_m", "|Cross-track|", "|横轨|"),
)
CDF_METRICS = (
    ("error_cdf_horizontal", "horizontal_m", "Horizontal", "水平", "m", "米"),
    ("error_cdf_vertical", "vertical_m", "|Vertical|", "|垂直|", "m", "米"),
    ("error_cdf_along_track", "along_track_m", "|Along-track|", "|纵向|", "m", "米"),
    ("error_cdf_cross_track", "cross_track_m", "|Cross-track|", "|横向|", "m", "米"),
    ("error_cdf_speed", "speed_mps", "|Speed|", "|速度|", "m/s", "m/s"),
    ("error_cdf_heading", "heading_deg", "|Heading|", "|航向|", "°", "°"),
)


def _magnitude(value: float | None) -> float | None:
    return abs(value) if value is not None and isfinite(value) else None


def _absolute(values: Sequence[float | None] | None) -> list[float]:
    return [magnitude for value in values or () if (magnitude := _magnitude(value)) is not None]


def has_samples(values: Sequence[float | None] | None) -> TypeGuard[Sequence[float | None]]:
    return values is not None and any(value is not None and isfinite(value) for value in values)


def _gap_broken(
    time_s: Sequence[float], *columns: Sequence[float],
) -> tuple[Sequence[float], ...]:
    breaks = [
        index for index, (previous, current) in enumerate(pairwise(time_s), 1)
        if not 0 < current - previous <= _LINE_GAP_S
    ]
    if not breaks:
        return columns
    segments = tuple(pairwise((0, *breaks, len(time_s))))
    broken = []
    for column in columns:
        values = []
        for start, end in segments:
            if start:
                values.append(nan)
            values.extend(column[start:end])
        broken.append(values)
    return tuple(broken)


def _plot_time_series(
    ax: Axes, time_s: Sequence[float], values: Sequence[float | None], *,
    label: str | None = None, color: str | None = None, linestyle: str = "-", linewidth: float | None = None,
) -> None:
    y = [value if value is not None and isfinite(value) else nan for value in values]
    x, y = _gap_broken(time_s, time_s, y)
    has_gaps = len(x) != len(time_s) or any(not isfinite(value) for value in y)
    ax.plot(
        x, y, label=label, color=color, linestyle=linestyle, linewidth=linewidth,
        marker="." if has_gaps or len(values) == 1 else None, markersize=3,
    )


def _error_label(label: str, values: list[float]) -> str:
    metrics = error_summary(values)
    return f"{label} (RMS {metrics['rms']:.3f} m · 2σ {metrics['sigma2']:.3f} m)"


def _plot_error(
    ax: Axes, time_s: Sequence[float], values: Sequence[float | None] | None, *,
    label: str | None = None, color: str | None = None, statistics: bool = False,
) -> None:
    if has_samples(values):
        magnitudes = [_magnitude(value) for value in values]
        if statistics and label:
            label = _error_label(label, [value for value in magnitudes if value is not None])
        _plot_time_series(ax, time_s, magnitudes, label=label, color=color)


def _position_error(fig: Figure, series: PlotSeries, text: Label) -> None:
    time_s = series["time_s"]
    track_errors = [
        (values, label) for values, label in (
            (series["along_track_m"], text("|Along-track|", "|沿轨|")),
            (series["cross_track_m"], text("|Cross-track|", "|横轨|")),
        ) if has_samples(values)
    ]
    motion_errors = [
        (values, label, color) for values, label, color in (
            (series["speed_mps"], text("|Speed| error (m/s)", "|速度|误差 (米/秒)"), "C0"),
            (series["heading_deg"], text("|Heading| error (deg)", "|航向|误差 (度)"), "C1"),
        ) if has_samples(values)
    ]
    rows = 1 + bool(track_errors) + bool(motion_errors)
    fig.set_size_inches(10, 2.6 * rows)
    axes = fig.subplots(rows, 1, sharex=True, squeeze=False)[:, 0]
    error_label = text("Absolute error (m)", "绝对误差 (米)")

    top = axes[0]
    top.set(title=text("Position error", "定位误差"), ylabel=error_label)
    _plot_error(top, time_s, series["horizontal_m"], label=text("Horizontal", "水平"), statistics=True)
    _plot_error(top, time_s, series["vertical_m"], label=text("|Vertical|", "|垂直|"), statistics=True)
    if top.lines:
        top.legend()

    if track_errors:
        middle = axes[1]
        middle.set_ylabel(error_label)
        for values, label in track_errors:
            _plot_error(middle, time_s, values, label=label)
        middle.legend()

    bottom = axes[-1]
    bottom.set_xlabel(text("Time (s)", "时间 (秒)"))
    for index, (values, label, color) in enumerate(motion_errors):
        motion_ax = bottom.twinx() if index else bottom
        _plot_error(motion_ax, time_s, values, color=color)
        motion_ax.set_ylabel(label, color=color)

    for ax in fig.axes:
        ax.set_ylim(bottom=0)
        ax.margins(x=0)
    for ax in axes:
        ax.grid(alpha=0.25)


def _metric_cdf(
    fig: Figure,
    devices: Sequence[DeviceSeries],
    text: Label,
    *,
    key: str,
    english: str,
    chinese: str,
    unit_en: str,
    unit_zh: str,
) -> None:
    ax = fig.subplots()
    metric_label = text(english, chinese)
    unit_label = text(unit_en, unit_zh)
    ax.set(
        title=text(f"{english} error CDF", f"{chinese}误差累积分布"),
        xlabel=text(f"Absolute {english.strip('|').lower()} error ({unit_label})", f"{chinese}绝对误差 ({unit_label})"),
        ylabel=text("Cumulative probability (%)", "累积概率 (%)"),
        ylim=(0, 100.5),
    )
    overlay = len(devices) > 1
    all_errors: list[list[float]] = []
    for device in devices:
        errors = _absolute(device.series.get(key))
        if errors:
            errors.sort()
            all_errors.append(errors)
            cdf_pct = [rank * 100.0 / len(errors) for rank in range(1, len(errors) + 1)]
            ax.step(
                [errors[0], *errors], [0.0, *cdf_pct], where="post",
                label=_track_name(device, text) if overlay else metric_label,
                color=device.color if overlay else None,
            )
    for index, level_pct in enumerate(_SIGMA_LEVELS_PCT, 1):
        ax.axhline(level_pct, color="0.45", linestyle="--", linewidth=1, label=f"{index}σ ({level_pct:.1f}%)")
    if all_errors:
        overall_max = max(errors[-1] for errors in all_errors)
        p997 = max(errors[min(len(errors) - 1, int(0.997 * len(errors)))] for errors in all_errors)
        if p997 > 0 and overall_max > 2.5 * p997:
            x_upper = p997 * 1.15
            ax.set_xlim(0, x_upper)
            ax.set_xlabel(text(
                f"Absolute {english.strip('|').lower()} error ({unit_label}) "
                f"[clipped at {x_upper:.2g} {unit_label}, max {overall_max:.2g} {unit_label}]",
                f"{chinese}绝对误差 ({unit_label}) [横轴截断至 {x_upper:.2g}{unit_label}，最大值 {overall_max:.2g}{unit_label}]",
            ))
        else:
            ax.set_xlim(left=0)
            ax.margins(x=0.02)
    else:
        ax.set_xlim(left=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right")


def build_cdf_charts(
    devices: Sequence[DeviceSeries], *, include_track_frame: bool = True,
) -> dict[str, DrawChart]:
    charts: dict[str, DrawChart] = {}
    for chart_key, series_key, english, chinese, unit_en, unit_zh in CDF_METRICS:
        if not include_track_frame and series_key in ("along_track_m", "cross_track_m"):
            continue
        if any(has_samples(device.series.get(series_key)) for device in devices):
            charts[chart_key] = (
                lambda fig, text, k=series_key, en=english, zh=chinese, ue=unit_en, uz=unit_zh: _metric_cdf(
                    fig, devices, text, key=k, english=en, chinese=zh, unit_en=ue, unit_zh=uz,
                )
            )
    return charts


def _fix_epochs(
    qualities: Sequence[str],
    quality_styles: Sequence[FixState] = QUALITY_STYLES,
) -> dict[int, list[int]]:
    ordinals = {alias: ordinal for ordinal, state in enumerate(quality_styles) for alias in state[0]}
    other_ordinal = len(quality_styles) - 1
    groups: dict[int, list[int]] = defaultdict(list)
    for epoch, quality in enumerate(qualities):
        groups[ordinals.get(quality, other_ordinal)].append(epoch)
    return groups


def _track_name(device: DeviceSeries, text: Label) -> str:
    if device.english_name is not None:
        return text(device.english_name, device.name)
    if device.name == _PRIMARY_NAME:
        return text("Primary", _PRIMARY_NAME)
    if device.name == _SECONDARY_NAME:
        return text("Secondary", _SECONDARY_NAME)
    return device.name


def _track_style(device: DeviceSeries, index: int) -> tuple[str, str]:
    return (
        device.color or _TRACK_COLORS[index % len(_TRACK_COLORS)],
        _TRACK_LINESTYLES[index % len(_TRACK_LINESTYLES)],
    )


def draw_trajectory(
    fig: Figure,
    devices: Sequence[DeviceSeries],
    text: Label,
    *,
    quality_styles: Sequence[FixState] = QUALITY_STYLES,
) -> None:
    ax = fig.subplots()
    references: list[tuple[list[float] | None, list[float], list[float]]] = []
    overlay = len(devices) > 1
    for index, device in enumerate(devices):
        series = device.route or device.series
        time_s, east_m, north_m = series["time_s"], series["east_m"], series["north_m"]
        if east_m and north_m:
            x, y = _gap_broken(time_s, east_m, north_m)
            color, linestyle = _track_style(device, index) if overlay else ("darkgrey", "-")
            ax.plot(
                x, y, color=color, linestyle=linestyle, linewidth=1.2 if overlay else 1.0,
                label=_track_name(device, text) if overlay else None, zorder=1,
                marker="." if overlay and (len(x) != len(time_s) or len(time_s) == 1) else None,
                markersize=3,
            )
            if not overlay:
                for ordinal, epochs in sorted(_fix_epochs(series.get("quality") or (), quality_styles).items()):
                    _, code, fix_color, label, _ = quality_styles[ordinal]
                    name = text(*label)
                    ax.scatter(
                        [east_m[epoch] for epoch in epochs], [north_m[epoch] for epoch in epochs],
                        s=6, alpha=0.85, color=fix_color, linewidths=0, zorder=2,
                        label=f"{name} ({code})" if code is not None else name,
                    )
            ax.scatter(east_m[0], north_m[0], s=48, marker="^", color="green", zorder=4,
                       label=text("Start", "起点") if index == 0 else None)
            ax.scatter(east_m[-1], north_m[-1], s=28, marker="s", color="red", zorder=5,
                       label=text("End", "终点") if index == 0 else None)
        ref_east_m, ref_north_m = series.get("ref_east_m"), series.get("ref_north_m")
        if ref_east_m and ref_north_m:
            ref_time_s = series.get("ref_time_s")
            if ref_time_s is None and len(ref_east_m) == len(time_s):
                ref_time_s = time_s
            if not any((ref_east_m, ref_north_m) == (east, north) for _, east, north in references):
                references.append((ref_time_s, ref_east_m, ref_north_m))

    for index, (ref_time_s, ref_east_m, ref_north_m) in enumerate(references):
        fixed_reference = all(
            east == ref_east_m[0] and north == ref_north_m[0] for east, north in zip(ref_east_m, ref_north_m)
        )
        x, y = _gap_broken(ref_time_s, ref_east_m, ref_north_m) if ref_time_s else (ref_east_m, ref_north_m)
        ax.plot(
            x, y, "--", color="black", linewidth=0.85, label=text("Reference", "参考轨迹") if not index else None,
            marker="x" if fixed_reference else None, markevery=[0] if fixed_reference else None,
        )
    ax.set(
        title=text("ENU trajectory", "ENU 轨迹"),
        xlabel=text("East (m)", "东向 (米)"),
        ylabel=text("North (m)", "北向 (米)"),
    )
    ax.set_aspect("equal", adjustable="box")
    ax.grid(alpha=0.25)
    e_min, n_min, e_span, n_span = ax.dataLim.bounds
    if all(isfinite(value) for value in (e_min, n_min, e_span, n_span)):
        base_span = max(e_span, n_span) or 1.0
        e_pad = _TRACK_PADDING * (e_span or base_span)
        n_pad = _TRACK_PADDING * (n_span or base_span)
        aspect = (e_span + 2 * e_pad) / (n_span + 2 * n_pad)
        max_w, max_h = 9.0, 6.8
        if aspect >= max_w / max_h:
            plot_w = max_w
            plot_h = max(2.2, max_w / aspect)
        else:
            plot_h = max_h
            plot_w = max(2.8, max_h * aspect)
        fig.set_size_inches(plot_w + 1.0, plot_h + 0.9)
        ax.set_xlim(e_min - e_pad, e_min + e_span + e_pad)
        ax.set_ylim(n_min - n_pad, n_min + n_span + n_pad)
    if ax.get_legend_handles_labels()[0]:
        ax.legend()


def _utc_axis(ax: Axes, text: Label) -> None:
    from matplotlib.ticker import MaxNLocator

    for sibling in ax.get_shared_x_axes().get_siblings(ax):
        sibling.margins(x=0)
    ax.set_xlabel(text("UTC (HH:MM:SS)", "UTC 时间 (HH:MM:SS)"))
    ax.xaxis.set_major_locator(MaxNLocator(nbins=8, integer=True, min_n_ticks=1))
    ax.xaxis.set_major_formatter(lambda time_s, _: format_clock_time(floor(time_s)).partition(".")[0])


def draw_error_series(
    fig: Figure,
    devices: Sequence[DeviceSeries],
    text: Label,
    *,
    title: tuple[str, str] = ("GNSS error", "GNSS 误差"),
    rows: int = 1,
) -> None:
    overlay = len(devices) > 1
    legend_rows = (len(devices) + 1) // 2 if overlay else 0
    fig.set_size_inches(10, 2.6 * rows + (0.35 * legend_rows + 0.3 if overlay else 0.0))
    axes = fig.subplots(rows, 1, sharex=True, squeeze=False)[:, 0]
    axes[0].set_title(text(*title))
    for idx, (ax, (key, english, chinese)) in enumerate(zip(axes, _CDF_CURVES)):
        ax.set_ylabel(text(f"{english} error (m)", f"{chinese}误差 (米)"))
        for device in devices:
            _plot_error(
                ax, device.series["time_s"], device.series.get(key), label=device.name or text(english, chinese),
                color=device.color, statistics=True,
            )
        ax.set_ylim(bottom=0)
        if ax.lines:
            if overlay:
                y_anchor = -0.26 if idx == rows - 1 else -0.10
                ax.legend(
                    loc="upper center", bbox_to_anchor=(0.5, y_anchor),
                    ncol=min(2, len(devices)), fontsize="small",
                )
            else:
                ax.legend()
        ax.grid(alpha=0.25)
    _utc_axis(axes[-1], text)


def _quality_metric(
    ax: Axes,
    devices: Sequence[DeviceSeries],
    key: Literal["satellite_count", "diff_age_s"],
    text: Label,
    *,
    is_bottom: bool = False,
) -> None:
    is_satellites = key == "satellite_count"
    title = text("Satellites", "卫星数") if is_satellites else text("Differential age (s)", "差分龄期（秒）")
    ax.set(title=title, ylabel=text("Satellites", "卫星数") if is_satellites else text("Age (s)", "龄期 (秒)"))
    for index, device in enumerate(devices):
        values = device.series.get(key)
        samples = [value for value in values or () if value is not None and isfinite(value)]
        if values is None or not samples:
            continue
        if is_satellites:
            average, low, high = mean(samples), min(samples), max(samples)
            label = text(
                f"Satellites (mean {average:.1f}, min {low:g}, max {high:g})",
                f"卫星数 (均值 {average:.1f}, 最小 {low:g}, 最大 {high:g})",
            )
        else:
            middle, high = median(samples), max(samples)
            label = text(
                f"Diff age (median {middle:.1f}s, max {high:.1f}s)",
                f"差分龄期 (中位 {middle:.1f}s, 最大 {high:.1f}s)",
            )
        color, style = _track_style(device, index)
        if len(devices) > 1:
            label = f"{_track_name(device, text)} · {label}"
        _plot_time_series(
            ax, device.series["time_s"], values, label=label, color=color,
            linestyle=style if len(devices) > 1 else "-", linewidth=1.1,
        )
    ax.set_ylim(0, max(ax.get_ylim()[1], 1.0))
    if ax.lines:
        if len(devices) > 1:
            ax.legend(
                loc="upper center", bbox_to_anchor=(0.5, -0.26 if is_bottom else -0.10),
                ncol=min(2, len(devices)), fontsize="small",
            )
        else:
            ax.legend(loc="upper right", fontsize="small")
    else:
        ax.text(
            0.5, 0.5, text("No satellite counts available", "无卫星数数据"),
            transform=ax.transAxes, ha="center",
        )


def draw_quality_overview(
    fig: Figure,
    devices: Sequence[DeviceSeries],
    text: Label,
    *,
    quality_styles: Sequence[FixState] = QUALITY_STYLES,
) -> None:
    rows = 3 if any(has_samples(device.series.get("diff_age_s")) for device in devices) else 2
    axes = fig.subplots(rows, 1, sharex=True, gridspec_kw={"height_ratios": [1.35, *([1] * (rows - 1))]})
    overlay = len(devices) > 1
    legend_pad = 0.5 * ((len(devices) + 1) // 2) * (rows - 1) if overlay else 0.0
    fig.set_size_inches(10, 2.45 * rows + (1.0 + legend_pad if overlay else 0.5))
    quality_ax, satellite_ax = axes[:2]
    other_ordinal = len(quality_styles) - 1
    has_other = False
    for index, device in enumerate(devices):
        time_s = device.series["time_s"]
        qualities = device.series.get("quality") or ()
        marker = _TRACK_MARKERS[index % len(_TRACK_MARKERS)]
        y_offset = ((index / (len(devices) - 1)) - 0.5) * 0.56 if overlay else 0.0
        groups = sorted(_fix_epochs(qualities, quality_styles).items())
        for ordinal, epochs in groups:
            has_other |= ordinal == other_ordinal
            _, _, color, label_text, _ = quality_styles[ordinal]
            quality_ax.scatter(
                [time_s[epoch] for epoch in epochs], [ordinal + y_offset] * len(epochs),
                s=8 if overlay else 10, marker=marker, color=color,
                label=None if overlay else text(*label_text),
            )
        if overlay and groups:
            quality_ax.scatter([], [], s=24, marker=marker, color="#334155", label=_track_name(device, text))
    quality_ax.set_title(text("Fix quality over time", "解状态时序"))
    quality_ax.set_ylabel(text("Fix quality", "解状态"))
    tick_labels = [text(*state[4]) for state in quality_styles[:other_ordinal + has_other]]
    quality_ax.set_yticks(range(len(tick_labels)), tick_labels)
    quality_ax.set_ylim(-0.5, len(tick_labels) - 0.5)
    if quality_ax.get_legend_handles_labels()[0]:
        quality_ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.07), ncol=min(4, max(1, len(devices) if overlay else 4)),
            fontsize="small",
        )
    elif not quality_ax.collections:
        quality_ax.text(
            0.5, 0.5, text("No fix qualities available", "无解状态数据"),
            transform=quality_ax.transAxes, ha="center",
        )
    _quality_metric(satellite_ax, devices, "satellite_count", text, is_bottom=(rows == 2))
    if rows == 3:
        _quality_metric(axes[2], devices, "diff_age_s", text, is_bottom=True)
    _utc_axis(axes[-1], text)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(alpha=0.25)


def _signal_cn0_bands(
    fig: Figure, time_s: Sequence[float], bands: Mapping[str, Sequence[float | None]], text: Label,
) -> None:
    fig.set_size_inches(14, 4)
    axes = fig.subplots(1, 3, sharex=True, sharey=True)
    for band, ax in zip(_SIGNAL_BANDS, axes, strict=True):
        values = bands.get(band, ())
        samples = [value for value in values if value is not None and isfinite(value)]
        if samples:
            _plot_time_series(ax, time_s, values)
        average = f"{mean(samples):.2f} dB-Hz" if samples else "N/A"
        ax.axhline(DEFAULT_HIGH_CN0_THRESHOLD_DBHZ, color="0.45", linestyle="--", linewidth=1)
        ax.set(title=f"{band} Average C/N0 [{average}]", ylim=(0, None))
        _utc_axis(ax, text)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("dB-Hz")


def _signal_tracked_sats(
    fig: Figure, time_s: Sequence[float], tracked: Sequence[int], high_cn0: Sequence[int], text: Label,
) -> None:
    ax = fig.subplots()
    threshold = f"{DEFAULT_HIGH_CN0_THRESHOLD_DBHZ:g}"
    _plot_time_series(ax, time_s, tracked, label="Tracked satellites")
    _plot_time_series(ax, time_s, high_cn0, label=f"C/N0 > {threshold} dB-Hz")
    ax.set(
        title=f"Tracked Satellites [mean={mean(tracked):.1f}, >{threshold}dB-Hz={mean(high_cn0):.1f}]",
        ylabel=text("Satellites", "卫星数"), ylim=(0, None),
    )
    _utc_axis(ax, text)
    ax.grid(alpha=0.25)
    ax.legend()


def _save_charts(
    output_dir: Path, charts: Mapping[str, DrawChart], *,
    dpi: int = 150, prefix: str = "", title_prefix: str = "",
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    if not charts:
        return {}
    if any(character in prefix for character in "/\\:"):
        raise ValueError("prefix must be a filename prefix without directory or drive separators")

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except ImportError as exc:
        raise PlotDependencyError("Matplotlib is unavailable. Install it with `uv pip install matplotlib`.") from exc

    installed_fonts = {font.name for font in font_manager.fontManager.ttflist}
    cjk_font = next((name for name in _CJK_FONTS if name in installed_fonts), None)

    def text(english: str, chinese: str) -> str:
        return chinese if cjk_font else english

    paths = {}
    font_family = [cjk_font, "DejaVu Sans"] if cjk_font else ["DejaVu Sans"]
    with matplotlib.rc_context({"font.family": font_family, "axes.unicode_minus": False, "text.usetex": False}):
        for name, draw_chart in sorted(charts.items()):
            path = output_dir / f"{prefix}{name}.png"
            fig = plt.figure(figsize=(10, 4.5), layout="constrained")
            try:
                draw_chart(fig, text)
                if title_prefix:
                    fig.suptitle(title_prefix)
                fig.savefig(path, dpi=dpi, bbox_inches="tight", pad_inches=0.12)
            finally:
                plt.close(fig)
            paths[name] = path
    return paths


def save_named_charts(
    output_dir: str | Path, charts: Mapping[str, DrawChart], title_prefix: str = "",
) -> dict[str, str]:
    return {
        key: path.name for key, path in _save_charts(Path(output_dir), charts, title_prefix=title_prefix).items()
    }


def render_png_charts(
    dataset: dict[str, object], output_dir: Path, *, dpi: int = 150, prefix: str = "",
) -> list[Path]:
    """Render a collected FAE dataset and return the sorted paths to its PNGs."""
    series = cast(PlotSeries, dataset["series"])
    charts: dict[str, DrawChart] = {}
    if series["time_s"]:
        devices = [DeviceSeries("", series)]
        charts.update({
            "trajectory_2d": lambda fig, text: draw_trajectory(fig, devices, text),
            "quality_overview": lambda fig, text: draw_quality_overview(fig, devices, text),
        })
        if dataset["has_truth"]:
            charts["position_error"] = lambda fig, text: _position_error(fig, series, text)
            charts.update(build_cdf_charts(devices))
    return list(_save_charts(output_dir, charts, dpi=dpi, prefix=prefix).values())


def collect_device_series(
    datasets: Sequence[tuple[str, dict[str, object]]],
    colors: dict[str, str] | None = None,
) -> list[DeviceSeries]:
    """Extract DeviceSeries from named datasets and assign consistent colors."""
    palette = colors if colors is not None else {}
    devices = []
    for name, dataset in datasets:
        series = cast(PlotSeries, dataset["series"])
        route = cast(PlotSeries | None, dataset.get("route"))
        if series["time_s"] or route:
            color = palette.setdefault(name, f"C{len(palette) % 10}")
            devices.append(DeviceSeries(name, series, dataset.get("mode"), color, route))
    return devices


def filter_track_devices(devices: Sequence[DeviceSeries]) -> list[DeviceSeries]:
    """Return devices that contain East/North track coordinates."""
    return [
        device for device in devices
        if (route := device.route or device.series).get("east_m") and route.get("north_m")
    ]


def filter_cdf_devices(devices: Sequence[DeviceSeries]) -> list[DeviceSeries]:
    """Return devices that contain at least one error metric for CDF charts."""
    return [
        device for device in devices
        if any(has_samples(device.series.get(key)) for _, key, *_ in CDF_METRICS)
    ]


def build_case_track_devices(
    entries: Sequence[tuple[str, str | None, dict[str, object] | None]],
) -> list[DeviceSeries]:
    """Extract case track devices and align day-shifted secondary timestamps."""
    track_devices: list[DeviceSeries] = []
    for name, english_name, dataset in entries:
        if dataset is None:
            continue
        series = cast(PlotSeries, dataset["series"])
        route = cast(PlotSeries | None, dataset.get("route"))
        track = route if route and route.get("time_s") else series
        if track["time_s"]:
            track_devices.append(DeviceSeries(name, track, english_name=english_name))
    if len(track_devices) == 2:
        first, second = track_devices
        time_s = second.series["time_s"]
        if shift_s := nearest_clock_day_offset_s(time_s[0], first.series["time_s"][0]):
            track_devices[1] = replace(second, series={
                **second.series, "time_s": [time + shift_s for time in time_s],
            })
    return track_devices


def generate_eval_charts(
    series_by_device: Sequence[tuple[str, dict[str, object]]],
    output_dir: str | Path,
    *,
    title_prefix: str = "",
) -> dict[str, str]:
    """Render available eval PNGs from named FAE plot datasets and return their filenames.

    Collect dynamic-truth datasets with ``shared_route=True`` to give all devices
    a common ENU frame.
    """
    devices = collect_device_series(series_by_device)
    tracks = filter_track_devices(devices)
    cdf_devices = filter_cdf_devices(devices)
    quality_devices = [
        device for device in devices
        if device.series.get("quality") or has_samples(device.series.get("satellite_count"))
    ]

    charts: dict[str, DrawChart] = {}
    if tracks:
        charts["track"] = lambda fig, text: draw_trajectory(fig, tracks, text)
    if any(has_samples(device.series.get("horizontal_m")) for device in devices):
        charts["gnss_error"] = lambda fig, text: draw_error_series(fig, devices, text)
    if cdf_devices:
        charts.update(build_cdf_charts(cdf_devices, include_track_frame=False))
    if quality_devices:
        charts["quality_overview"] = lambda fig, text: draw_quality_overview(fig, quality_devices, text)
    return save_named_charts(output_dir, charts, title_prefix)


def generate_signal_charts(
    signal_dataset: dict[str, object], output_dir: str | Path, *, title_prefix: str = "",
) -> dict[str, str]:
    """Render available antenna-assessment PNGs from a collected GSV dataset."""
    series = cast(_SignalSeries, signal_dataset["series"])
    if not series["utc_s"]:
        return {}
    time_s: list[float] = []
    for utc_s in series["utc_s"]:
        time_s.append(unwrap_time(utc_s, time_s[-1] if time_s else None))
    charts: dict[str, DrawChart] = {}
    bands = series["bands"]
    if any(has_samples(bands.get(band)) for band in _SIGNAL_BANDS):
        charts["signal_cn0_bands"] = lambda fig, text: _signal_cn0_bands(fig, time_s, bands, text)
    tracked, high_cn0 = series["tracked_satellites"], series["satellites_above_high_cn0"]
    if tracked and high_cn0:
        charts["signal_tracked_sats"] = lambda fig, text: _signal_tracked_sats(fig, time_s, tracked, high_cn0, text)
    return save_named_charts(output_dir, charts, title_prefix)


def generate_case_charts(
    output_dir: str | Path,
    *,
    track_dataset: dict[str, object] | None = None,
    signal_dataset: dict[str, object] | None = None,
    secondary_dataset: dict[str, object] | None = None,
    title_prefix: str = "",
) -> dict[str, str]:
    """Render case PNGs from available tracks, matched errors and GSV series.

    Collect the primary and secondary tracks in one ENU frame for trajectory overlays.
    """
    charts: dict[str, DrawChart] = {}
    track_devices = build_case_track_devices((
        (_PRIMARY_NAME if secondary_dataset is not None else "", None, track_dataset),
        (_SECONDARY_NAME, None, secondary_dataset),
    ))
    if track_devices:
        charts["track"] = lambda fig, text: draw_trajectory(fig, track_devices, text)
        charts["quality_overview"] = lambda fig, text: draw_quality_overview(fig, track_devices, text)
    if track_dataset is not None:
        series = cast(PlotSeries, track_dataset["series"])
        if series["time_s"]:
            error_devices = [DeviceSeries("", series)]
            if has_samples(series.get("horizontal_m")):
                charts["gnss_error"] = lambda fig, text: draw_error_series(fig, error_devices, text)
            charts.update(build_cdf_charts(error_devices, include_track_frame=False))
    filenames = save_named_charts(output_dir, charts, title_prefix)
    if signal_dataset is not None:
        filenames.update(generate_signal_charts(signal_dataset, output_dir, title_prefix=title_prefix))
    return filenames
