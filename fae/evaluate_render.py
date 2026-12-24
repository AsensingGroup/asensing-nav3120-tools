"""Render field-test evaluation and track comparison reports."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from html import escape
from io import StringIO
from itertools import groupby, zip_longest
from typing import Any
from urllib.parse import quote

from .common import as_dict, as_finite_number

EVAL_REPORT_STYLES = ("diagnostic", "benchmark")
HORIZONTAL_PERCENTILES = (50, 68, 95, 99)

HORIZONTAL_STATS = ("rms", *(f"p{p}" for p in HORIZONTAL_PERCENTILES), "max")
REPORT_STATS = (("rms", "RMS"), ("sigma1", "1σ"), ("sigma2", "2σ"), ("sigma3", "3σ"), ("max", "Max"))
GNSS_POSITION_COLUMNS = (
    ("horizontal_m", "水平", "m"),
    ("vertical_m", "高程", "m"),
)
GNSS_MOTION_COLUMN = ("speed_mps", "速度", "m/s")
_ALL_TABLE = "所有解"
_HTML_TABLE_OPEN = '<table style="border-collapse:collapse;font-size:13px;">'
_TH_STYLE = "border:1px solid #d0d7de;padding:6px 8px;text-align:center;background:#f6f8fa;white-space:nowrap;"
_TD_TEXT_STYLE = "border:1px solid #d0d7de;padding:4px 8px;white-space:nowrap;"
_TD_NUM_STYLE = "border:1px solid #d0d7de;padding:4px 8px;text-align:right;font-variant-numeric:tabular-nums;"
CDF_CHART_LINKS = (
    ("error_cdf_horizontal", "水平误差累积分布"),
    ("error_cdf_vertical", "垂直误差累积分布"),
    ("error_cdf_along_track", "纵向误差累积分布"),
    ("error_cdf_cross_track", "横向误差累积分布"),
    ("error_cdf_speed", "速度误差累积分布"),
    ("error_cdf_heading", "航向误差累积分布"),
    ("error_cdf", "误差累积分布"),
)
QUALITY_ORDER = (
    ("rtk_fixed", "RTK 固定"),
    ("rtk_float", "RTK 浮点"),
    ("differential", "DGPS"),
    ("single_point", "单点"),
    ("ppp", "PPP"),
    ("dead_reckoning", "DR"),
    ("invalid", "无效"),
)


@dataclass(frozen=True)
class EvalTable:
    """Rendered evaluation table with column headers and row tuples."""

    title: str
    headers: tuple[str, ...]
    rows: list[tuple[object, ...]]


class EvaluateInputError(ValueError):
    """A field evaluation or track comparison input is invalid."""


def fixed_rate(metrics: dict[str, Any]) -> int | float | None:
    return as_finite_number(metrics.get("fixed_rate_valid_pct", metrics.get("fixed_rate_pct")))


def truth_metrics(accuracy: dict[str, object]) -> dict[str, int | float | None]:
    overall = as_dict(accuracy.get("overall"))
    horizontal = as_dict(overall.get("horizontal_m"))
    return {
        "horizontal_rms_m": as_finite_number(horizontal.get("rms")),
        "horizontal_p95_m": as_finite_number(horizontal.get("p95")),
        "horizontal_max_m": as_finite_number(horizontal.get("max")),
        "vertical_rms_m": as_finite_number(as_dict(overall.get("vertical_abs_m")).get("rms")),
        "fixed_rate_valid_pct": fixed_rate(as_dict(accuracy.get("mode_metrics"))),
    }


def format_shown(value: object) -> str:
    return str(value) if value is not None else "—"


def format_table_row(*values: object) -> str:
    cells = (" ".join(format_shown(value).splitlines()).replace("\\", "\\\\").replace("|", r"\|") for value in values)
    return "| " + " | ".join(cells) + " |"


def render_markdown_table(
    headers: tuple[str, ...], rows: Iterable[tuple[object, ...]], alignment: tuple[str, ...],
) -> list[str]:
    return [format_table_row(*headers), format_table_row(*alignment), *(format_table_row(*row) for row in rows)]


def _shown_html_number(value: object) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.3f}"
    return escape(" ".join(str(value).splitlines()))


def render_benchmark_html_table(
    table: EvalTable,
    *,
    position_columns: tuple[tuple[str, str, str], ...] = GNSS_POSITION_COLUMNS,
    motion_group: tuple[str, str] = ("速度", "m/s"),
) -> list[str]:
    metric_groups = (*((label, unit) for _, label, unit in position_columns), motion_group)
    stat_count = len(REPORT_STATS)
    total_cols = len(table.headers)
    lead_headers = table.headers[: total_cols - len(metric_groups) * stat_count]

    lines = [
        _HTML_TABLE_OPEN,
        "<thead>",
        "<tr>"
        + "".join(
            f'<th rowspan="2" style="{_TH_STYLE}">{escape(label)}</th>'
            for label in lead_headers
        )
        + "".join(
            f'<th colspan="{stat_count}" style="border:1px solid #d0d7de;padding:6px 8px;'
            f'text-align:center;background:#f6f8fa;">{escape(label)} ({escape(unit)})</th>'
            for label, unit in metric_groups
        )
        + "</tr>",
        "<tr>"
        + "".join(
            f'<th style="border:1px solid #d0d7de;padding:4px 8px;text-align:center;'
            f'background:#f6f8fa;white-space:nowrap;">{escape(stat)}</th>'
            for _ in metric_groups
            for _, stat in REPORT_STATS
        )
        + "</tr>",
        "</thead>",
        "<tbody>",
    ]
    for group_index, (scene_name, group_iter) in enumerate(groupby(table.rows, key=lambda item: item[0])):
        group_rows = list(group_iter)
        if group_index > 0:
            lines.append(
                f'<tr><td colspan="{total_cols}" '
                f'style="background:#e5e7eb;height:8px;padding:0;border:none;"></td></tr>'
            )
        for row_index, values in enumerate(group_rows):
            cells = []
            if row_index == 0:
                cells.append(
                    f'<th rowspan="{len(group_rows)}" style="border:1px solid #d0d7de;padding:4px 8px;'
                    f'text-align:center;vertical-align:middle;font-weight:600;white-space:nowrap;">'
                    f"{escape(format_shown(scene_name))}</th>"
                )
            cells.append(
                f'<td style="{_TD_TEXT_STYLE}">{escape(format_shown(values[1]))}</td>'
            )
            cells.extend(
                f'<td style="{_TD_NUM_STYLE}">{_shown_html_number(value)}</td>'
                for value in values[2:]
            )
            lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(["</tbody>", "</table>"])
    return lines


def quality_ratio_table(
    devices: Sequence[dict[str, object]],
    *,
    quality_order: Sequence[tuple[str, str]] = QUALITY_ORDER,
) -> tuple[tuple[str, ...], list[tuple[object, ...]]] | None:
    present_keys: set[str] = set()
    device_counts: list[tuple[object, int, dict[str, int]]] = []
    for device in devices:
        accuracy = as_dict(device.get("accuracy"))
        by_quality = as_dict(accuracy.get("by_quality"))
        counts: dict[str, int] = {}
        for key, entry in by_quality.items():
            count = as_dict(entry).get("count")
            if isinstance(count, int) and count > 0:
                counts[key] = count
                present_keys.add(key)
        total = sum(counts.values())
        if total > 0:
            device_counts.append((device.get("device_name"), total, counts))
    if not device_counts or not present_keys:
        return None
    label_map = dict(quality_order)
    ordered_keys = [key for key, _ in quality_order if key in present_keys]
    ordered_keys.extend(sorted(present_keys - set(ordered_keys)))
    headers = ("被测设备", "匹配历元", *(f"{label_map.get(key, key)}(%)" for key in ordered_keys))
    rows = [
        (name, total, *(round(counts.get(key, 0) * 100.0 / total, 3) for key in ordered_keys))
        for name, total, counts in device_counts
    ]
    return headers, rows


def render_simple_html_table(headers: tuple[str, ...], rows: list[tuple[object, ...]]) -> list[str]:
    lines = [
        _HTML_TABLE_OPEN,
        "<thead><tr>"
        + "".join(
            f'<th style="{_TH_STYLE}">{escape(label)}</th>'
            for label in headers
        )
        + "</tr></thead>",
        "<tbody>",
    ]
    for values in rows:
        cells = [
            f'<td style="{_TD_TEXT_STYLE}">{escape(format_shown(values[0]))}</td>',
            *(
                f'<td style="{_TD_NUM_STYLE}">{_shown_html_number(value)}</td>'
                for value in values[1:]
            ),
        ]
        lines.append("<tr>" + "".join(cells) + "</tr>")
    lines.extend(["</tbody>", "</table>"])
    return lines


def truth_description(accuracy: dict[str, object]) -> str:
    reference = as_dict(accuracy.get("reference"))
    if reference.get("mode") == "static_point":
        return f"WGS84 静态参考：{', '.join(map(str, reference['static_lla']))}"
    return format_shown(reference.get("path"))


def accuracy_highlight(accuracy: dict[str, object]) -> str:
    metrics = as_dict(accuracy.get("mode_metrics"))
    mode = accuracy.get("mode")
    if mode == "rtk":
        return f"有效估计解固定率 (%)：{format_shown(fixed_rate(metrics))}"
    if mode == "ppp":
        return f"收敛时间 (s)：{format_shown(metrics.get('convergence_time_s'))}"
    if mode == "ort":
        return f"航向 RMS (°)：{format_shown(metrics.get('heading_rms_deg'))}"
    return "—"


def device_reports(report: dict[str, object]) -> list[dict[str, object]]:
    devices = report.get("devices")
    return devices if isinstance(devices, list) else [report]


def _device_summary_rows(devices: Sequence[dict[str, object]]) -> list[tuple[object, ...]]:
    rows = []
    for device in devices:
        accuracy = as_dict(device.get("accuracy"))
        input_info = as_dict(accuracy.get("input"))
        rows.append((
            device["device_name"],
            accuracy.get("status"),
            input_info.get("matched_epochs"),
            accuracy_highlight(accuracy),
            input_info.get("nmea_path"),
        ))
    return rows


def build_eval_table(
    title: str,
    devices: Sequence[dict[str, object]],
    accuracies: list[dict[str, Any]],
    *,
    position_columns: tuple[tuple[str, str, str], ...] = GNSS_POSITION_COLUMNS,
    motion_column: tuple[str, str, str] = GNSS_MOTION_COLUMN,
    include_rate: bool = True,
    fixed: bool = False,
) -> EvalTable:
    columns = (*position_columns, motion_column)
    rate_header = ("固定率(%)",) if include_rate else ()
    headers = (
        "场景", "被测设备", *rate_header,
        *(f"{quantity}{stat}({unit})" for _, quantity, unit in columns for _, stat in REPORT_STATS),
    )

    def row(scene_name: str, device: dict[str, object], metrics: object, rate: object) -> tuple[object, ...]:
        summaries = as_dict(metrics)
        if "vertical_abs_m" in summaries:
            summaries = {**summaries, "vertical_m": summaries["vertical_abs_m"]}
        errors = (as_dict(summaries.get(key)) for key, _, _ in columns)
        return (
            scene_name, device["device_name"], *((rate,) if include_rate else ()),
            *(error.get(key) for error in errors for key, _ in REPORT_STATS),
        )

    rows = []
    for device, accuracy in zip(devices, accuracies):
        fixed_overall = as_dict(accuracy.get("fixed_overall"))
        rate = fixed_overall.get("fixed_rate_valid_pct", 0.0 if accuracy.get("status") == "ok" else None)
        rows.append(row("全程", device, fixed_overall if fixed else accuracy.get("overall"), rate))
    scene_key = "fixed" if fixed else "all"
    for scenes in zip_longest(*(accuracy.get("scenes") or [] for accuracy in accuracies), fillvalue={}):
        scene_name = next(scene["name"] for scene in scenes if scene)
        rows.extend(
            row(scene_name, device, scene.get(scene_key), scene.get("fixed_rate_valid_pct"))
            for device, scene in zip(devices, scenes)
        )
    return EvalTable(title, headers, rows)


def _eval_tables(devices: Sequence[dict[str, object]]) -> Iterator[EvalTable]:
    accuracies = [as_dict(device.get("accuracy")) for device in devices]
    yield build_eval_table(_ALL_TABLE, devices, accuracies)
    if any(
        accuracy.get("fixed_overall") or any(scene.get("fixed") for scene in accuracy.get("scenes") or [])
        for accuracy in accuracies
    ):
        yield build_eval_table("固定解", devices, accuracies, fixed=True)


def render_signal_evidence(device: dict[str, object], device_label: str) -> list[str]:
    if signal := as_dict(device.get("signal")):
        valid_epochs = as_dict(signal.get("counts")).get("valid_epochs")
        return ["", f"## GSV 信号{device_label}", f"- 有效历元：{format_shown(valid_epochs)}。"]
    return []


def render_chart_link(chart_links: dict[str, str], key: str, label: str) -> str | None:
    if path := chart_links.get(key):
        destination = quote(path.replace("\\", "/"))
        return f"![{label}]({destination})"
    return None


def render_quality_section(
    devices: Sequence[dict[str, object]],
    *,
    benchmark: bool,
    quality_order: Sequence[tuple[str, str]] = QUALITY_ORDER,
) -> list[str]:
    quality_table = quality_ratio_table(devices, quality_order=quality_order)
    if quality_table is None:
        return []
    q_headers, q_rows = quality_table
    lines = ["", "## 解状态占比", ""]
    if benchmark:
        lines.extend(render_simple_html_table(q_headers, q_rows))
    else:
        q_alignment = ("---",) + ("---:",) * (len(q_headers) - 1)
        formatted_rows = (
            tuple(f"{v:.3f}" if isinstance(v, float) else v for v in row)
            for row in q_rows
        )
        lines.extend(render_markdown_table(q_headers, formatted_rows, q_alignment))
    return lines


def render_cdf_and_quality_charts(chart_links: dict[str, str]) -> list[str]:
    cdf_images = [image for key, label in CDF_CHART_LINKS if (image := render_chart_link(chart_links, key, label))]
    quality_image = render_chart_link(chart_links, "quality_overview", "解状态和卫星数")
    if not cdf_images and not quality_image:
        return []
    lines = ["", "## 误差分布与解状态"]
    for image in cdf_images:
        lines.extend(["", image])
    if quality_image:
        lines.extend(["", quality_image])
    return lines


def render_compare_error_rows(report: dict[str, object]) -> list[str]:
    horizontal, vertical = as_dict(report.get("horizontal_m")), as_dict(report.get("vertical_m"))
    lines = [format_table_row(f"水平 {key.upper()} (m)", horizontal.get(key)) for key in HORIZONTAL_STATS]
    for key, label in (("abs_rms", "绝对 RMS"), ("p95", "P95"), ("max", "Max")):
        lines.append(format_table_row(f"垂直 {label} (m)", vertical.get(key)))
    return lines


def render_compare_truth_section(
    truth: dict[str, object],
    *,
    primary_key: str = "primary",
    secondary_key: str = "secondary",
    primary_label: str = "primary",
    secondary_label: str = "secondary",
    diff_header: str | None = None,
) -> list[str]:
    primary_acc = as_dict(truth.get(primary_key))
    secondary_acc = as_dict(truth.get(secondary_key))
    primary, secondary = truth_metrics(primary_acc), truth_metrics(secondary_acc)
    deltas = as_dict(truth.get("deltas"))
    diff_col = diff_header or f"{secondary_label} − {primary_label}"
    lines = [
        "", "## 相对真值的精度", "", f"- 真值：{truth_description(primary_acc)}", "",
        f"| 指标 | {primary_label} | {secondary_label} | {diff_col} |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (
        ("horizontal_rms_m", "水平 RMS (m)"),
        ("horizontal_p95_m", "水平 P95 (m)"),
        ("horizontal_max_m", "水平 Max (m)"),
        ("vertical_rms_m", "垂直 RMS (m)"),
        ("fixed_rate_valid_pct", "固定率 (%；差值为百分点)"),
    ):
        if key in deltas:
            lines.append(format_table_row(label, primary[key], secondary[key], deltas[key]))
    return lines


def render_eval_markdown(
    report: dict[str, object],
    *,
    chart_links: dict[str, str] | None = None,
    style: str = "diagnostic",
    title: str | None = None,
) -> str:
    """Render a Chinese field-test report with optional image paths relative to the report."""
    if style not in EVAL_REPORT_STYLES:
        raise EvaluateInputError(f"Unsupported report style: {style}")
    chart_links = chart_links or {}

    devices = device_reports(report)
    review = as_dict(report.get("review"))
    mode = report.get("mode")
    benchmark = style == "benchmark"
    summary = "需人工复核" if review.get("needs_review") else "未触发复核条件"
    if title:
        heading = title
    elif not benchmark:
        heading = "现场测试报告"
    elif len(devices) > 1:
        heading = "性能对比报告"
    else:
        heading = "性能测试报告"
    lines = [
        f"# {heading}", "",
        f"- 模式：{format_shown(mode)}",
        f"- 真值：{truth_description(as_dict(devices[0].get('accuracy')))}",
    ]
    if not benchmark:
        lines.append(f"- 复核结论：{summary}")
    device_headers = ("被测设备", "状态", "匹配历元", "关键指标", "输入文件")
    device_rows = _device_summary_rows(devices)
    lines.extend(["", "## 测试设备", ""])
    if benchmark:
        lines.extend(render_simple_html_table(device_headers, device_rows))
    else:
        lines.extend(render_markdown_table(device_headers, device_rows, ("---", "---", "---:", "---", "---")))
    if route := render_chart_link(chart_links, "track", "行驶轨迹"):
        lines.extend(["", "## 行驶轨迹", "", route])
    for table in _eval_tables(devices):
        lines.extend(["", f"## {table.title}", ""])
        if table.title == _ALL_TABLE and (image := render_chart_link(chart_links, "gnss_error", "水平误差")):
            lines.extend([image, ""])
        if benchmark:
            lines.extend(render_benchmark_html_table(table))
        else:
            alignment = ("---", "---") + ("---:",) * (len(table.headers) - 2)
            lines.extend(render_markdown_table(table.headers, table.rows, alignment))
    if not benchmark:
        for device in devices:
            label = f"（{device['device_name']}）" if len(devices) > 1 else ""
            lines.extend(render_signal_evidence(device, label))
    lines.extend(render_quality_section(devices, benchmark=benchmark))
    lines.extend(render_cdf_and_quality_charts(chart_links))
    if not benchmark:
        lines.extend(["", "## 复核结论", f"- {summary}。"])
        lines.extend(f"- {reason}" for reason in review.get("reasons", []))
    return "\n".join(lines) + "\n"


def render_eval_csv(report: dict[str, object]) -> str:
    """Render report tables as CSV sections, with empty cells for unavailable metrics."""
    output = StringIO(newline="")
    writer = csv.writer(output)
    for index, table in enumerate(_eval_tables(device_reports(report))):
        if index:
            writer.writerow(())
        writer.writerow((table.title,))
        writer.writerow(table.headers)
        writer.writerows(table.rows)
    return output.getvalue()


def render_compare_markdown(report: dict[str, object]) -> str:
    """Render a concise Chinese comparison of two position tracks."""
    primary_label = format_shown(report.get("primary_label"))
    secondary_label = format_shown(report.get("secondary_label"))
    lines = [
        "# 双输入轨迹对比", "",
        f"- {primary_label}：{format_shown(report.get('primary_path'))}（{report.get('primary_format')}）",
        f"- {secondary_label}：{format_shown(report.get('secondary_path'))}（{report.get('secondary_format')}）",
        f"- 模式：{format_shown(report.get('mode'))}；时间容差：{format_shown(report.get('time_tolerance_s'))} s",
        "", "## 轨迹差异", "",
        "| 指标 | 数值 |", "| --- | ---: |",
        format_table_row("匹配历元", report.get("matched_epochs")),
        format_table_row(
            f"{primary_label}历元 / 未匹配",
            f"{report.get('primary_epochs')} / {report.get('unmatched_primary_epochs')}",
        ),
        format_table_row(
            f"{secondary_label}历元 / 未匹配",
            f"{report.get('secondary_epochs')} / {report.get('unmatched_secondary_epochs')}",
        ),
        format_table_row("解状态一致率 (%)", report.get("quality_match_rate_pct")),
        *render_compare_error_rows(report),
    ]
    if truth := as_dict(report.get("truth_comparison")):
        lines.extend(render_compare_truth_section(
            truth,
            primary_label=primary_label,
            secondary_label=secondary_label,
        ))
    return "\n".join(lines) + "\n"
