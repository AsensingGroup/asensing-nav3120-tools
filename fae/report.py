"""Render structured GNSS evidence as a deterministic support handoff."""

from __future__ import annotations

import ntpath
import re
from collections.abc import Callable, Iterable, Mapping
from html import escape
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from .common import as_dict, as_finite_number
from .limitations import LIMITATION_ZH
from .signal import DEFAULT_HIGH_CN0_THRESHOLD_DBHZ

MISSING = "未提供"
REPORT_WINDOW_LIMIT = 5
_RULES = ("D01", "D02", "S01", "E01", "Q01")
_LABELS = {
    "completed": "一级分析已完成",
    "needs_human": "需人工复核",
    "insufficient_data": "诊断证据不足",
    "field_log": "现场日志",
    "ok": "有效",
    "no_gga_found": "未找到 GGA",
    "all_epochs_rejected": "GGA 历元全部被拒绝",
    "no_matched_epochs": "无匹配历元",
    "crc_only_failures": "仅检出 CRC 失败帧",
    "no_rtcm_found": "未找到 RTCM",
    "triggered": "已触发",
    "not_triggered": "未触发",
    "unknown": "未知",
    "confirmed": "已确认",
    "probable": "疑似",
    "correction_age_exceeded": "差分龄期超过阈值",
    "rtcm_observation_time_gap": "RTCM 观测时间存在缺口",
    "low_satellite_count_or_poor_geometry": "卫星数偏低或几何分布不佳",
    "high_low_cn0_observation_ratio": "GSV 低载噪比观测占比偏高",
    "low_cn0": "低 C/N0",
    "low_tracked_satellites": "跟踪星数偏低",
    "ephemeris_not_seen_in_rtcm": "所供 RTCM 流未检出星历",
    "input_blocker": "输入存在阻断项",
    "gnss_tow_ms": "GNSS 周内毫秒",
    "glonass_tod_ms": "GLONASS 日内毫秒",
    "unavailable": "不可用",
    "gga": "GGA",
    "rtcm": "RTCM",
    "signal": "GSV 信号质量",
    "accuracy": "精度评估",
    "mixed": "混合",
    "has_observations": "观测消息",
    "has_station_arp": "基站 ARP",
    "has_ephemeris": "星历",
    "crc_failures": "CRC 失败帧",
    "valid_frames": "有效帧",
}

_QUOTED_PATH = re.compile(r"""(["'`])([^"'`\r\n]*[/\\][^"'`\r\n]*)\1""")
_PATH_COMPONENT = r"""[^\s"'`<>\[\]{}(),，。；：;:=|/\\]+"""
_SPACE_COMPONENT = r"""[^\s"'`<>\[\]{}(),，。；：;:=|/\\.]+"""
_PATH = re.compile(
    rf"(?:[A-Za-z]:)?(?:{_PATH_COMPONENT})?[/\\]+"
    rf"(?:(?:{_PATH_COMPONENT}|{_SPACE_COMPONENT}(?:[ \t]+{_SPACE_COMPONENT})+)[/\\]+)*"
    rf"{_PATH_COMPONENT}(?::\d+)?[/\\]*"
)
_SOURCE_REFERENCE = re.compile(
    r"(?<![\w.-])[\w.-]+\.(?:c|cc|cpp|cxx|h|hh|hpp|hxx)(?::\d+)?(?![\w-]|\.[\w.-])",
    re.IGNORECASE,
)
_BARE_LINE_REFERENCE = re.compile(r"(?<![\w:]):\d{1,5}(?![\w:])")
_LINE_SUFFIX = re.compile(r":\d+$")
_MARKDOWN = re.compile(r"([\\`*_{}\[\]|])")


class ReportInputError(ValueError):
    """The report inputs or attachments are invalid."""


def _sanitize_path(raw: str | None) -> str:
    """Return a basename without depending on the host's path convention."""
    if not raw:
        return ""
    _, path = ntpath.splitdrive(raw.strip())
    return ntpath.basename(path.rstrip("/\\"))


def path_text(raw: str) -> str:
    """Return a sanitized filename or placeholder for a raw path."""
    name = _LINE_SUFFIX.sub("", _sanitize_path(raw))
    return _SOURCE_REFERENCE.sub("内部引用已隐藏", name)


def _embedded_path(raw: str) -> str:
    name = path_text(raw)
    if "." in name and not raw.endswith(("/", "\\")):
        return name
    return "内部引用已隐藏" if name == "内部引用已隐藏" else "路径已隐藏"


def clean_text(raw: str) -> str:
    """Strip host paths, source file references, and line numbers from free text."""
    text = _QUOTED_PATH.sub(lambda match: _embedded_path(match[2]), raw)
    text = _PATH.sub(lambda match: _embedded_path(match[0]), text)
    text = _SOURCE_REFERENCE.sub("内部引用已隐藏", text)
    return " ".join(_BARE_LINE_REFERENCE.sub("", text).split())


def escape_text(value: str) -> str:
    """Escape HTML and Markdown metacharacters for table/text rendering."""
    return _MARKDOWN.sub(r"\\\1", escape(value, quote=False))


def relative_link_path(raw: object, *, allow_parent: bool = False) -> str | None:
    """Validate and normalize a safe relative link path, or return None."""
    if not isinstance(raw, str) or not raw:
        return None
    path = raw.replace("\\", "/")
    parts = path.split("/")
    if (
        ":" in path or path.startswith("/") or parts[-1] in ("", ".", "..")
        or (not allow_parent and ".." in parts)
        or any(ord(char) < 32 or ord(char) == 127 for char in path) or _SOURCE_REFERENCE.search(path)
    ):
        return None
    return path


def attachment_link(path: str) -> str:
    """Format a validated relative attachment path as a Markdown link."""
    return f"[{escape_text(path.rsplit('/', 1)[-1])}]({quote(path)})"


def chart_images(chart_links: dict[str, str], *charts: tuple[str, str]) -> list[str]:
    """Build Markdown image lines for available chart keys."""
    return [f"![{label}]({quote(chart_links[key])})" for key, label in charts if key in chart_links]


def _format_number(number: int | float, decimal_places: int) -> str:
    if isinstance(number, int):
        return str(number)
    text = f"{number:.{decimal_places}f}".rstrip("0").rstrip(".")
    return "0" if text == "-0" else text


def format_shown(value: object) -> str:
    """Format a scalar value for display in Markdown."""
    if type(value) is bool:
        return "是" if value else "否"
    number = as_finite_number(value)
    if number is not None:
        return _format_number(number, 3)
    if isinstance(value, str):
        return escape_text(clean_text(value)) or MISSING
    return MISSING


def label_text(value: object) -> str:
    """Translate a known GNSS status or code key to Chinese display text."""
    if isinstance(value, str):
        return _LABELS.get(value) or format_shown(value)
    return MISSING


def format_shown_range(start: object, end: object, *, prefix: str = "") -> str:
    """Format an inclusive range as ``start–end``, or ``MISSING`` when incomplete."""
    first, last = format_shown(start), format_shown(end)
    return MISSING if MISSING in (first, last) else f"{prefix}{first}–{prefix}{last}"


def list_items(value: object) -> list[Any]:
    """Return ``value`` if it is a list, otherwise an empty list."""
    return value if isinstance(value, list) else []


def nonempty_strings(value: object) -> list[str]:
    """Return non-empty stripped-nonblank strings from a list-like value."""
    return [item for item in list_items(value) if isinstance(item, str) and item.strip()]


def format_filename(value: object) -> str:
    """Format a path-like value as a sanitized basename."""
    if isinstance(value, str):
        return format_shown(path_text(value))
    return MISSING


def report_limitations(
    report: dict[str, Any], *, translations: Mapping[str, str] = LIMITATION_ZH,
) -> list[str]:
    """Translate limitation entries from a report dictionary."""
    return [
        translations.get(text) or format_shown(text)
        for text in nonempty_strings(report.get("limitations"))
    ]


def format_percentage(value: object) -> str:
    """Format a finite numeric percentage with up to two decimal places."""
    number = as_finite_number(value)
    return f"{_format_number(number, 2)}%" if number is not None else MISSING


def format_fixed_rate(quality: dict[str, Any], population: str, denominator: str) -> str:
    """Format an RTK fixed-rate cell with epoch counts."""
    total = quality.get(denominator)
    rate = "不适用" if total == 0 else format_percentage(quality.get(f"fixed_rate_{population}_percent"))
    return f"{rate}（固定 {format_shown(quality.get('fixed_epochs'))} / {format_shown(total)} 历元）"


def format_gaps(gaps: object, sampling: dict[str, Any]) -> str:
    """Format a gap summary with count and longest duration."""
    if not isinstance(gaps, list):
        return MISSING
    if not gaps and sampling.get("interval_source") == "unavailable":
        return "采样间隔不可用，无法评估"
    durations = [
        value for value in (as_finite_number(as_dict(gap).get("duration_s")) for gap in gaps)
        if value is not None
    ]
    longest = f"，最长 {format_shown(max(durations))} 秒" if durations else ""
    return f"{len(gaps)} 处{longest}"


def render_markdown_table(
    lines: list[str], rows: Iterable[tuple[str, ...]], columns: tuple[str, ...] = ("指标", "数值"),
) -> None:
    """Render a table of display-ready cells after a blank line."""
    body = ["| " + " | ".join(row) + " |" for row in rows]
    if body:
        lines.extend(("", "| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"))
        lines.extend(body)


def _evidence(entry: dict[str, Any], *, label_fn: Callable[[object], str] = label_text) -> str:
    field, value = entry.get("field"), entry.get("value")
    if field == "gaps":
        detail = format_gaps(value, {})
    elif field == "ephemeris.get_eph_fail_sats":
        detail = "、".join(map(format_shown, nonempty_strings(value))) or MISSING
    elif isinstance(value, dict):
        detail = "、".join(
            f"{label_fn(key)} {format_shown(value[key])}"
            for key in ("has_observations", "has_station_arp", "has_ephemeris",
                        "valid_frames", "crc_failures") if key in value
        ) or MISSING
    else:
        detail = label_fn(value) if field == "status" else format_shown(value)
    threshold = f"（阈值 {format_shown(entry['threshold'])}）" if "threshold" in entry else ""
    source = entry.get("source")
    return f"{label_fn(source)} {format_shown(field)}：{detail}{threshold}"


def render_findings_section(
    lines: list[str],
    diagnosis: dict[str, Any],
    *,
    label_fn: Callable[[object], str] = label_text,
    evidence_fn: Callable[[dict[str, Any]], str] | None = None,
    limitations_fn: Callable[[dict[str, Any]], list[str]] = report_limitations,
) -> None:
    """Render confirmed and probable findings into Markdown lines."""
    format_evidence = evidence_fn or (lambda entry: _evidence(entry, label_fn=label_fn))
    findings = [as_dict(entry) for entry in list_items(diagnosis.get("findings"))]
    if not findings:
        if diagnosis.get("status") in ("completed", "needs_human"):
            lines.append("- 未发现一级基础异常（仅限已评估规则）。")
        else:
            lines.append("- 现有诊断证据不足，不能判断是否存在一级基础异常。")
    for finding in findings:
        lines.append(
            f"- **{format_shown(finding.get('code'))}**：{label_fn(finding.get('phenomenon'))}"
            f"（{label_fn(finding.get('certainty'))}；来源：{label_fn(finding.get('origin'))}）。"
        )
        for key, title in (("evidence", "证据"), ("counter_evidence", "反证")):
            evidence = [format_evidence(as_dict(entry)) for entry in list_items(finding.get(key))]
            lines.append(f"  - {title}：{'；'.join(evidence) if evidence else MISSING}。")
        limits = limitations_fn(finding)
        lines.append(f"  - 局限：{'；'.join(limits) if limits else MISSING}")
    lines.append("- 以上结论不代表已验证绝对精度，也不确定故障根因。")


_QUALITY_CODE_LABELS = {
    "0": "无效 (0)",
    "1": "单点定位 (1)",
    "2": "差分解 (2)",
    "3": "PPS (3)",
    "4": "固定解 (4)",
    "5": "浮点解 (5)",
    "6": "航位推算 (6)",
    "7": "人工输入 (7)",
    "8": "模拟模式 (8)",
}


def _quality_distribution_rows(
    quality: dict[str, Any],
    *,
    quality_labels: Mapping[str, str] | None = None,
) -> list[tuple[str, str, str, str]]:
    counts = as_dict(quality.get("quality_counts"))
    if not counts:
        return []
    labels = {**_QUALITY_CODE_LABELS, **quality_labels} if quality_labels else _QUALITY_CODE_LABELS
    total = as_finite_number(quality.get("total_epochs"))
    valid = as_finite_number(quality.get("valid_epochs"))
    rows = []
    for code, raw_count in sorted(counts.items(), key=lambda item: (int(item[0]) if item[0].isdigit() else 999, item[0])):
        count = as_finite_number(raw_count)
        if count is None or count <= 0:
            continue
        all_pct = format_percentage(count * 100.0 / total) if total and total > 0 else MISSING
        valid_pct = "—" if code == "0" else (format_percentage(count * 100.0 / valid) if valid and valid > 0 else MISSING)
        rows.append((labels.get(code, f"状态 ({code})"), format_shown(int(count)), all_pct, valid_pct))
    return rows


def render_gga_section(
    lines: list[str],
    report: dict[str, Any],
    source: str,
    *,
    is_ppp_mode: bool = False,
    label_fn: Callable[[object], str] = label_text,
    quality_labels: Mapping[str, str] | None = None,
) -> None:
    """Render a GGA summary section into Markdown lines."""
    coverage, quality, metrics, sampling = (
        as_dict(report.get(key)) for key in ("coverage", "quality", "metrics", "sampling")
    )
    start, end = coverage.get("start_utc"), coverage.get("end_utc")
    lines.extend(["", f"### GGA（{source}）"])
    rows = [
        ("文件", format_filename(as_dict(report.get("input")).get("path"))),
        ("状态", label_fn(report.get("status"))),
    ]
    if start is not None and end is not None:
        rows.extend((
            ("UTC 覆盖", f"{format_shown(start)} 至 {format_shown(end)}"),
            ("时长（秒）", format_shown(coverage.get("duration_s"))),
        ))
    else:
        rows.append(("UTC 覆盖", "未提供可用时段"))
    fixed_rate_suffix = "（PPP 模式不以 quality=4 判定收敛）" if is_ppp_mode else ""
    rows.extend((
        ("固定率（全部历元）", f"{format_fixed_rate(quality, 'all', 'total_epochs')}{fixed_rate_suffix}"),
        ("固定率（有效历元）", f"{format_fixed_rate(quality, 'valid', 'valid_epochs')}{fixed_rate_suffix}"),
        ("缺口", format_gaps(report.get("gaps"), sampling)),
    ))
    render_markdown_table(lines, rows)

    quality_rows = _quality_distribution_rows(quality, quality_labels=quality_labels)
    if quality_rows:
        render_markdown_table(lines, quality_rows, ("解状态", "历元数", "占全部历元", "占有效历元"))

    metric_rows = []
    for key, label in (("satellites", "卫星数"), ("hdop", "HDOP"), ("diff_age_s", "差分龄期（秒）")):
        metric = as_dict(metrics.get(key))
        stats = tuple(format_shown(metric.get(stat)) for stat in ("min", "median", "max", "count", "missing"))
        extra = (format_shown(metric.get("p95")), format_shown(metric.get("negative_count"))) if key == "diff_age_s" else ("—", "—")
        metric_rows.append((label, *stats, *extra))
    render_markdown_table(lines, metric_rows, ("指标", "最小值", "中位数", "最大值", "样本", "缺测", "P95", "负值"))


def _rtcm_msm_by_station(lines: list[str], msm_by_station: dict[str, Any]) -> None:
    station_rows = []
    signal_rows = []
    station_ids = sorted(
        msm_by_station, key=lambda key: (0, int(key)) if isinstance(key, str) and key.isdigit() else (1, str(key)),
    )
    for station_id in station_ids:
        station = as_dict(msm_by_station[station_id])
        station_text = format_shown(str(station_id))
        msm_types = "、".join(
            str(item) for item in list_items(station.get("msm_types"))
            if isinstance(item, int) and not isinstance(item, bool)
        )
        coverage = []
        for constellation, raw_coverage in as_dict(station.get("constellations")).items():
            mean = as_finite_number(as_dict(raw_coverage).get("mean_satellites"))
            name = format_shown(str(constellation))
            coverage.append(f"{name}（均值 {format_shown(mean)}）" if mean is not None else name)
        station_rows.append((
            station_text, format_shown(station.get("has_station_arp")), format_shown(station.get("frame_count")),
            msm_types or MISSING, "、".join(coverage) or MISSING,
        ))
        for signal_name, raw_signal in as_dict(station.get("signals")).items():
            signal = as_dict(raw_signal)
            signal_rows.append((
                station_text, format_shown(str(signal_name)), format_shown(signal.get("observation_count")),
                format_shown(signal.get("cn0_mean_dbhz")), format_shown(signal.get("cn0_median_dbhz")),
                format_shown(signal.get("cn0_max_dbhz")), format_percentage(signal.get("low_cn0_ratio_pct")),
            ))
    render_markdown_table(lines, station_rows, ("基站 ID", "检出 ARP", "MSM 帧数", "MSM 类型", "系统覆盖"))
    render_markdown_table(lines, signal_rows, (
        "基站 ID", "频点", "样本数", "C/N0 均值（dB-Hz）", "C/N0 中位数（dB-Hz）",
        "C/N0 最大值（dB-Hz）", "低载噪比占比",
    ))


def render_rtcm_section(
    lines: list[str],
    report: dict[str, Any],
    *,
    is_ppp_mode: bool = False,
    label_fn: Callable[[object], str] = label_text,
) -> None:
    """Render an RTCM summary section into Markdown lines."""
    inputs, messages, timing = (as_dict(report.get(key)) for key in ("input", "messages", "timing"))
    has_station_arp = messages.get("has_station_arp")
    station_arp_text = (
        "否（PPP 模式，预期）" if is_ppp_mode and has_station_arp is False else format_shown(has_station_arp)
    )
    lines.extend(["", "### RTCM"])
    rows = [
        ("文件", format_filename(inputs.get("path"))),
        ("状态", label_fn(report.get("status"))),
        ("有效帧", format_shown(inputs.get("valid_frames"))),
        ("CRC 失败帧", format_shown(inputs.get("crc_failures"))),
        ("截断帧", format_shown(inputs.get("truncated_frames"))),
        ("观测时间基准", label_fn(timing.get("time_scale"))),
        ("独立观测历元", format_shown(timing.get("unique_epochs"))),
        ("缺口", format_gaps(report.get("gaps"), timing)),
        ("检出星历", format_shown(messages.get("has_ephemeris"))),
        ("检出基站 ARP", station_arp_text),
    ]
    mixed_stream_hint = messages.get("mixed_stream_hint")
    if isinstance(mixed_stream_hint, bool):
        rows.append(("疑似混流", format_shown(mixed_stream_hint)))
    render_markdown_table(lines, rows)
    if mixed_stream_hint is True:
        lines.extend((
            "",
            "- 检测到多个基站 ID 或同时包含 MSM4 与 MSM7 帧，可能为混流，建议核对分站摘要或先执行 `fae split-rtcm`。",
        ))
    msm_by_station = as_dict(report.get("msm_by_station"))
    if msm_by_station:
        _rtcm_msm_by_station(lines, msm_by_station)


def _signal_windows(
    lines: list[str], windows: dict[str, Any], *, label_fn: Callable[[object], str] = label_text,
) -> None:
    startup = as_dict(windows.get("startup"))
    if startup:
        start_end = format_shown_range(startup.get("start_utc_s"), startup.get("end_utc_s"))
        lines.extend([
            "",
            f"- 启动窗口：{start_end} s，{format_shown(startup.get('epoch_count'))} 历元；"
            f"跟踪星数最小 / 均值：{format_shown(startup.get('tracked_min'))} / {format_shown(startup.get('tracked_mean'))}；"
            f"C/N0 均值：{format_shown(startup.get('cn0_mean_dbhz'))} dB-Hz；"
            f"低 C/N0 占比：{format_percentage(startup.get('low_cn0_ratio_pct'))}。",
        ])

    degraded = list_items(windows.get("degraded"))
    if degraded:
        total = as_finite_number(windows.get("degraded_window_count"))
        detail = f"（共 {format_shown(total)} 个，最多显示 {REPORT_WINDOW_LIMIT} 个）" if (
            total is not None and total > REPORT_WINDOW_LIMIT
        ) else ""
        lines.extend(["", f"- 信号退化窗口{detail}："])
        render_markdown_table(lines, (
            (
                format_shown_range(window.get("start_utc_s"), window.get("end_utc_s")),
                format_shown(window.get("duration_s")),
                format_shown(window.get("epoch_count")),
                "、".join(map(label_fn, nonempty_strings(window.get("reasons")))) or MISSING,
                format_shown(window.get("tracked_min")),
                format_shown(window.get("cn0_min_dbhz")),
            )
            for window in map(as_dict, degraded[:REPORT_WINDOW_LIMIT])
        ), ("起止 UTC（s）", "时长（s）", "历元数", "原因", "最低星数", "最低 C/N0（dB-Hz）"))


def render_signal_section(
    lines: list[str],
    report: dict[str, Any] | None,
    chart_links: dict[str, str],
    *,
    label_fn: Callable[[object], str] = label_text,
) -> None:
    """Render a GSV signal quality section and optional signal charts into Markdown lines."""
    images = chart_images(chart_links, ("signal_cn0_bands", "频段 C/N0 时序"),
                          ("signal_tracked_sats", "跟踪卫星数与强信号卫星数"))
    if report is None and not images:
        return
    lines.extend(["", "### 信号质量（GSV）"])
    if report is None:
        lines.extend(["", *images])
        return
    inputs = as_dict(report.get("input"))
    counts = as_dict(report.get("counts"))
    tracked = as_dict(report.get("tracked_satellites"))
    overall = as_dict(report.get("overall"))
    high_cn0 = as_dict(overall.get("satellites_above_high_cn0"))
    threshold = f"{DEFAULT_HIGH_CN0_THRESHOLD_DBHZ:g}"
    bands = as_dict(report.get("bands"))
    render_markdown_table(lines, [
        ("文件", format_filename(inputs.get("path"))),
        ("状态", label_fn(report.get("status"))),
        ("有效历元", format_shown(counts.get("valid_epochs"))),
        ("跟踪卫星数（均值 / 最小 / 最大）",
         " / ".join(format_shown(tracked.get(key)) for key in ("mean", "min", "max"))),
        ("平均 C/N0（dB-Hz）", format_shown(overall.get("cn0_mean_dbhz"))),
        ("最大 C/N0（dB-Hz）", format_shown(overall.get("cn0_max_dbhz"))),
        (f"C/N0 > {threshold} dB-Hz 卫星数（均值 / 最大）",
         f"{format_shown(high_cn0.get('mean'))} / {format_shown(high_cn0.get('max'))}"),
    ])
    rows = []
    for band_name in ("L1", "L2", "L5"):
        band = as_dict(bands.get(band_name))
        if band.get("observation_count"):
            rows.append((
                band_name, format_shown(band.get("cn0_mean_dbhz")), format_shown(band.get("cn0_median_dbhz")),
                format_shown(band.get("cn0_max_dbhz")),
                format_percentage(band.get("low_cn0_ratio_pct")),
            ))
    render_markdown_table(lines, rows, (
        "频段", "C/N0 均值（dB-Hz）", "C/N0 中位数（dB-Hz）", "C/N0 最大值（dB-Hz）", "低载噪比占比",
    ))
    constellation_rows = [
        (label_fn(constellation), *(format_shown(as_dict(metrics).get(key)) for key in (
            "tracked_mean", "tracked_max", "cn0_mean_dbhz",
        )))
        for constellation, metrics in as_dict(report.get("constellations")).items()
    ]
    render_markdown_table(lines, constellation_rows, (
        "星座", "跟踪卫星均值", "跟踪卫星最大", "C/N0 均值（dB-Hz）",
    ))
    _signal_windows(lines, as_dict(report.get("windows")), label_fn=label_fn)
    if images:
        lines.extend(["", *images])


def render_ephemeris_section(
    lines: list[str],
    report: dict[str, Any],
    *,
    label_fn: Callable[[object], str] = label_text,
) -> None:
    """Render a broadcast ephemeris audit section into Markdown lines."""
    summary = as_dict(report.get("summary"))
    input_info = as_dict(report.get("input"))
    conflict_sats = nonempty_strings(summary.get("same_toe_conflict_satellites"))
    unhealthy_sats = nonempty_strings(summary.get("unhealthy_satellites"))
    lines.extend(["", "### 星历核查"])
    render_markdown_table(lines, [
        ("来源文件", format_filename(input_info.get("path"))),
        ("格式", label_fn(input_info.get("format_detected"))),
        ("广播星历记录数", format_shown(summary.get("record_count"))),
        ("覆盖卫星数", format_shown(summary.get("satellite_count"))),
    ])
    render_markdown_table(lines, [
        ("同 TOE 多版本冲突", format_shown(summary.get("same_toe_conflict_count")),
         "、".join(map(format_shown, conflict_sats)) or MISSING),
        ("不健康星历记录", format_shown(summary.get("unhealthy_count")),
         "、".join(map(format_shown, unhealthy_sats)) or MISSING),
    ], ("异常类别", "数量", "涉及卫星"))

    def version_text(version: dict[str, Any]) -> str:
        return " / ".join(format_shown(version.get(field)) for field in ("iode", "iodc", "sv_health"))

    rows = []
    for entry in list_items(report.get("same_toe_conflicts")):
        conflict = as_dict(entry)
        if conflict:
            versions = "、".join(version_text(as_dict(version)) for version in list_items(conflict.get("versions")))
            preferred = as_dict(conflict.get("preferred"))
            rows.append((
                format_shown(conflict.get("sat")), label_fn(conflict.get("constellation")),
                format_shown(conflict.get("week")), format_shown(conflict.get("toe_s")),
                versions or MISSING, version_text(preferred) if preferred else MISSING,
            ))
    render_markdown_table(lines, rows, ("卫星", "星座", "周", "TOE（秒）", "IODE / IODC / 健康标志", "首选 IODE / IODC / 健康标志"))


def accuracy_mode_rows(
    mode: object, metrics: dict[str, Any], gga_quality: dict[str, Any],
) -> list[tuple[str, str]]:
    """Return GNSS mode-specific summary rows for an accuracy report."""
    if mode == "rtk":
        all_rate = valid_rate = MISSING
        if gga_quality:
            all_rate = format_fixed_rate(gga_quality, "all", "total_epochs")
            valid_rate = format_fixed_rate(gga_quality, "valid", "valid_epochs")
        else:
            valid_rate = format_percentage(metrics.get("fixed_rate_pct"))
        return [("RTK 固定率（全部历元）", all_rate), ("RTK 固定率（有效历元）", valid_rate)]
    if mode == "ppp":
        return [
            ("PPP 收敛", format_shown(metrics.get("converged"))),
            ("PPP 收敛时间（秒）", format_shown(metrics.get("convergence_time_s"))),
            ("PPP 阶跃次数", format_shown(metrics.get("step_jump_count"))),
            ("PPP 最大阶跃（m）", format_shown(metrics.get("max_step_jump_m"))),
        ]
    if mode == "ort":
        return [
            ("ORT 航向匹配历元", format_shown(metrics.get("matched_heading_epochs"))),
            ("ORT 航向可用率", format_percentage(metrics.get("heading_availability_pct"))),
            ("ORT 航向 RMS（°）", format_shown(metrics.get("heading_rms_deg"))),
            ("ORT 航向 P95（°）", format_shown(metrics.get("heading_p95_deg"))),
            ("ORT 航向最大值（°）", format_shown(metrics.get("heading_max_deg"))),
        ]
    return []


def render_accuracy_section(
    lines: list[str],
    report: dict[str, Any],
    gga_reports: tuple[dict[str, Any], ...],
    *,
    mode_rows_fn: Callable[[object, dict[str, Any], dict[str, Any], dict[str, Any]], list[tuple[str, str]]] | None = None,
    label_fn: Callable[[object], str] = label_text,
) -> None:
    """Render an accuracy evaluation section into Markdown lines."""
    inputs, reference, overall = (as_dict(report.get(key)) for key in ("input", "reference", "overall"))
    path = inputs.get("nmea_path")
    mode = report.get("mode")
    reference_type = "静态参考" if reference.get("mode") == "static_point" else label_fn(reference.get("format"))
    lines.extend(["", "### 精度评估"])
    rows = [("文件", format_filename(path)), ("状态", label_fn(report.get("status")))]
    if mode is not None:
        rows.append(("模式", label_fn(mode)))
    rows.extend((
        ("参考类型", reference_type),
        ("匹配历元", format_shown(inputs.get("matched_epochs"))),
        ("未匹配历元", format_shown(inputs.get("unmatched_nmea_epochs"))),
    ))
    excursions = report.get("excursions")
    threshold = as_finite_number(report.get("error_threshold_m"))
    if isinstance(excursions, list) or threshold is not None:
        count = len(excursions) if isinstance(excursions, list) else None
        rows.append(("水平误差超阈值区间数", format_shown(count)))
        if threshold is not None:
            rows.append(("水平误差阈值（m）", format_shown(threshold)))
    metrics = report.get("mode_metrics")
    if isinstance(metrics, dict):
        gga_quality = {}
        if mode == "rtk" and isinstance(path, str) and path:
            for gga in gga_reports:
                if as_dict(gga.get("input")).get("path") == path:
                    gga_quality = as_dict(gga.get("quality"))
                    if gga_quality:
                        break
        if mode_rows_fn is not None:
            rows.extend(mode_rows_fn(mode, metrics, gga_quality, report))
        else:
            rows.extend(accuracy_mode_rows(mode, metrics, gga_quality))
    render_markdown_table(lines, rows)

    error_rows = []
    stats = ("p50", "p68", "p95", "p99", "max", "rms")
    for key, label, not_applicable in (
        ("horizontal_m", "水平误差", ()),
        ("vertical_abs_m", "垂直误差", ("p50", "p68", "p99")),
    ):
        errors = as_dict(overall.get(key))
        if any(as_finite_number(errors.get(stat)) is not None for stat in stats if stat not in not_applicable):
            error_rows.append((
                label,
                *("—" if stat in not_applicable else format_shown(errors.get(stat)) for stat in stats),
            ))
    render_markdown_table(lines, error_rows, ("误差（m）", "P50", "P68", "P95", "P99", "最大值", "RMS"))


def render_compare_section(
    lines: list[str],
    report: dict[str, Any],
    *,
    label_fn: Callable[[object], str] = label_text,
) -> None:
    """Render a dual-input trajectory comparison section into Markdown lines."""
    horizontal, vertical = (as_dict(report.get(key)) for key in ("horizontal_m", "vertical_m"))
    lines.extend(["", "### 双输入轨迹对比"])
    rows = [
        ("主输入", format_filename(report.get("primary_path"))),
        ("副输入", format_filename(report.get("secondary_path"))),
        ("状态", label_fn(report.get("status"))),
        ("匹配历元数", format_shown(report.get("matched_epochs"))),
        ("主输入未匹配历元", format_shown(report.get("unmatched_primary_epochs"))),
        ("副输入未匹配历元", format_shown(report.get("unmatched_secondary_epochs"))),
        ("时间容差（秒）", format_shown(report.get("time_tolerance_s"))),
        ("水平 RMS / P95 / Max（m）", " / ".join(
            format_shown(as_finite_number(horizontal.get(key))) for key in ("rms", "p95", "max")
        )),
        ("高程 RMS / Max（m）", " / ".join(
            format_shown(as_finite_number(vertical.get(key))) for key in ("abs_rms", "max")
        )),
        ("解状态一致率", format_percentage(report.get("quality_match_rate_pct"))),
    ]
    render_markdown_table(lines, rows)


def _handoff_reasons(diagnosis: dict[str, Any]) -> list[str]:
    reasons = []
    for reason in nonempty_strings(diagnosis.get("handoff_reasons")):
        if reason.startswith("Multiple findings require correlation:"):
            reasons.append(f"需核查多项现象的时间关联：{format_shown(reason.partition(': ')[2])}")
        elif reason.startswith("Verify the findings against field evidence:"):
            reasons.append(f"需结合现场证据复核：{format_shown(reason.partition(': ')[2])}")
        elif reason.startswith("Unexplained fixed rate of "):
            reasons.append("有效 GGA 历元固定率低于阈值，原因未明。")
        elif reason == "Supply a report with usable GGA epochs or valid RTCM frames.":
            reasons.append("需补充含可用 GGA 历元或有效 RTCM 帧的报告。")
        else:
            reasons.append(format_shown(reason))
    return list(dict.fromkeys(reasons))


def _checklist(
    summary: str, gga: dict[str, Any], rtcm: dict[str, Any],
    diagnosis: dict[str, Any], reasons: list[str],
    *, is_ppp_mode: bool = False,
) -> list[dict[str, object]]:
    source_files = [
        format_filename(as_dict(report.get("input")).get("path")) for report in (gga, rtcm)
    ]
    recorded = "、".join(dict.fromkeys(name for name in source_files if name != MISSING))
    unresolved = bool(diagnosis and (reasons or diagnosis.get("status") == "completed"))
    stream_list_label = "修正/SSR" if is_ppp_mode else "基站"
    items = [
        ("问题描述", bool(summary), "已列示用户描述；设备、天线和时段等细节需核对。"
         if summary else "补充设备、固件、芯片、主副天线、时段、时区、预期和实际现象。"),
        ("原始数据", False, (f"报告列示：{recorded}；" if recorded else "")
         + f"需提供主日志及{stream_list_label}、导航流的清单、大小、SHA-256 和采集完整性。"),
        ("证据", False, "需补充可复核的时间线、原文片段或偏移、规则版本及反证。"),
        ("对照实验", False, "本交接包无对照实验记录，是否已开展未确认。"),
        ("未决项", unresolved, "见规则状态、转人工依据及缺失证据。"
         if unresolved else "需明确已排除项、缺失证据和转人工依据。"),
    ]
    return [{"item": name, "ready": ready, "detail": detail} for name, ready, detail in items]


def build_report_bundle(
    *,
    diagnose_report: dict[str, Any] | None = None,
    gga_report: dict[str, Any] | None = None,
    rtcm_report: dict[str, Any] | None = None,
    compare_report: dict[str, Any] | None = None,
    accuracy_report: dict[str, Any] | None = None,
    signal_report: dict[str, Any] | None = None,
    ephemeris_report: dict[str, Any] | None = None,
    case_id: str | None = None,
    problem_summary: str | None = None,
    mode: str | None = None,
    output_path: str | Path | None = None,
    chart_links: dict[str, str] | None = None,
) -> dict[str, object]:
    """Build Markdown and checklist metadata without reading referenced files.

    Accuracy, signal, comparison, and ephemeris evidence is shown when supplied.
    Attachment links are relative to the Markdown file.
    Free-text inputs should not contain private identifiers or coordinates.
    Checklist readiness reflects the supplied reports, not a filesystem check.
    """
    provided = (
        diagnose_report, gga_report, rtcm_report, accuracy_report, signal_report, ephemeris_report,
    )
    evidence = (*provided, compare_report)
    if all(report is None for report in evidence):
        raise ReportInputError("at least one report must be supplied")
    if any(report is not None and not isinstance(report, dict) for report in evidence):
        raise ReportInputError("each supplied report must be a JSON object")
    diagnosis, gga, rtcm, accuracy, signal, ephemeris = map(as_dict, provided)
    origin = diagnosis.get("origin")
    effective_mode = mode if mode is not None else accuracy.get("mode")
    normalized_mode = effective_mode.strip().lower() if isinstance(effective_mode, str) and effective_mode.strip() else None
    is_ppp_mode = normalized_mode == "ppp"
    status = diagnosis.get("status")
    if status not in ("completed", "needs_human", "insufficient_data"):
        status = "insufficient_data"
    needs_human = status != "completed"
    case = clean_text(path_text(case_id)) if case_id else None
    summary = clean_text(problem_summary) if problem_summary else ""
    reasons = _handoff_reasons(diagnosis)
    rules = as_dict(diagnosis.get("rule_summary"))
    checklist = _checklist(summary, gga, rtcm, diagnosis, reasons, is_ppp_mode=is_ppp_mode)

    lines = [
        "# GNSS 一级技术支持摘要", "",
        "## 1. 结论概览",
        f"- 工单编号：{escape_text(case) if case else MISSING}。",
        f"- 来源：{label_text(origin)}。",
    ]
    if normalized_mode is not None:
        lines.append(f"- 评估模式：{label_text(normalized_mode)}。")
    lines.extend([
        f"- 诊断状态：{label_text(status)}。",
        f"- 需转人工：{format_shown(needs_human)}。",
        "- 规则总览：" + "；".join(f"{code} {label_text(rules.get(code, 'unknown'))}" for code in _RULES) + "。",
    ])
    if summary:
        lines.append(f"- 问题描述：{escape_text(summary)}")
    lines.extend(f"- 转人工依据：{reason}" for reason in reasons)
    lines.extend(["", "## 2. 已确认与疑似现象"])
    render_findings_section(lines, diagnosis)
    lines.extend(["", "## 3. 量化证据摘要"])
    if all(report is None for report in evidence[1:]):
        lines.append("- 未提供独立的量化报告。")
    chart_links = {
        key: path for key, raw in (chart_links or {}).items()
        if (path := relative_link_path(raw, allow_parent=True)) is not None
    }
    track_images = chart_images(chart_links, ("track", "定位轨迹"), ("quality_overview", "解状态与卫星数"))
    if gga_report is not None:
        render_gga_section(lines, gga, "现场日志" if origin == "field_log" else "独立输入", is_ppp_mode=is_ppp_mode)
        if track_images:
            lines.extend(["", *track_images])
    elif track_images:
        lines.extend(["", "### 轨迹与解状态图", "", *track_images])
    if rtcm_report is not None:
        render_rtcm_section(lines, rtcm, is_ppp_mode=is_ppp_mode)
    if compare_report is not None:
        render_compare_section(lines, as_dict(compare_report))
    render_signal_section(lines, signal if signal_report is not None else None, chart_links)
    if ephemeris_report is not None:
        render_ephemeris_section(lines, ephemeris)
    if accuracy_report is not None:
        render_accuracy_section(lines, accuracy, (gga,))
    accuracy_images = chart_images(
        chart_links,
        ("gnss_error", "定位误差时序"),
        ("error_cdf_horizontal", "水平误差累积分布"),
        ("error_cdf_vertical", "垂直误差累积分布"),
        ("error_cdf_along_track", "纵向误差累积分布"),
        ("error_cdf_cross_track", "横向误差累积分布"),
        ("error_cdf_speed", "速度误差累积分布"),
        ("error_cdf_heading", "航向误差累积分布"),
        ("error_cdf", "定位误差累积分布"),
    )
    if accuracy_images:
        if accuracy_report is None:
            lines.extend(["", "### 精度评估"])
        lines.extend(["", *accuracy_images])
    notes = []
    for report in (diagnosis, gga, rtcm, accuracy):
        notes.extend(report_limitations(report))
        missing = nonempty_strings(as_dict(report.get("data_quality")).get("missing_inputs"))
        notes.extend(f"缺失证据：{label_text(item)}。" for item in missing)
    for source, report in (("gga", gga_report), ("rtcm", rtcm_report)):
        if report is None:
            notes.append(f"缺失证据：{label_text(source)}。")
    lines.extend(["", "## 4. 局限性与缺失证据"])
    lines.extend(f"- {note}" for note in dict.fromkeys(notes or ["未列明其他局限或缺失证据。"]))
    lines.extend([
        "", "## 5. 转人工交接清单（对照指南 §10）",
        "| 内容 | 状态 | 说明 |",
        "| --- | --- | --- |",
    ])
    for item in checklist:
        readiness = "已具备" if item["ready"] else "缺失"
        lines.append(f"| {item['item']} | {readiness} | {item['detail']} |")
    attachments = [attachment_link(path) for path in dict.fromkeys(chart_links.values())]
    if attachments:
        lines.extend(["", "## 附件", "", *(f"- {link}" for link in attachments)])
    markdown = "\n".join(lines) + "\n"
    if output_path is not None:
        with Path(output_path).open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(markdown)
    return {
        "schema_version": "1.0", "case_id": case or None, "status": status,
        "needs_human": needs_human, "checklist": checklist, "markdown": markdown,
    }


def render_markdown_report(
    *,
    diagnose_report: dict[str, Any] | None = None,
    gga_report: dict[str, Any] | None = None,
    rtcm_report: dict[str, Any] | None = None,
    compare_report: dict[str, Any] | None = None,
    signal_report: dict[str, Any] | None = None,
    accuracy_report: dict[str, Any] | None = None,
    ephemeris_report: dict[str, Any] | None = None,
    case_id: str | None = None,
    problem_summary: str | None = None,
    mode: str | None = None,
    chart_links: dict[str, str] | None = None,
) -> str:
    """Render the support summary without reading or writing report files."""
    bundle = build_report_bundle(
        diagnose_report=diagnose_report, gga_report=gga_report, rtcm_report=rtcm_report,
        signal_report=signal_report, accuracy_report=accuracy_report, ephemeris_report=ephemeris_report,
        case_id=case_id, problem_summary=problem_summary, mode=mode, chart_links=chart_links,
        compare_report=compare_report,
    )
    return cast(str, bundle["markdown"])
