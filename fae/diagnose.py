"""Evaluate first-line navigation rules from structured analysis reports."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .common import VALID_ORIGINS, as_dict, as_finite_number
from .limitations import DIAGNOSE_LIMITATIONS as LIMITATIONS
from .limitations import (
    LIMITATION_EPHEMERIS_SOURCE,
    LIMITATION_GGA_DIFF_AGE,
    LIMITATION_GGA_WEAK_SIGNAL,
    LIMITATION_INPUT_OR_EXECUTION,
    LIMITATION_RTCM_DISCONNECT,
    LIMITATION_RTCM_REPEATED_EPOCHS,
    LIMITATION_SPP_IONO_MISSING,
    LIMITATION_VERTICAL_BIAS_REFERENCE,
    SIGNAL_LIMITATIONS,
)

SCHEMA_VERSION = "1.1"
DEFAULT_MAX_DIFF_AGE_S = 60.0
DEFAULT_MIN_SATELLITES = 6
DEFAULT_MAX_HDOP = 3.0
DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M = 10.0
DEFAULT_MAX_LOW_CN0_RATIO = 0.30
MIN_RTCM_GAP_DURATION_S = 2.0
MIN_DEGRADED_SIGNAL_WINDOW_EPOCHS = 5
MIN_PERCENTILE_OBSERVATIONS = 20
MIN_FIXED_RATE_PERCENT = 80.0

RULE_CODES = ("D01", "D02", "S01", "E01", "Q01")


class DiagnoseInputError(ValueError):
    """Raised when a diagnosis input cannot be read or is invalid."""


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"{value} is not a JSON value")


def load_json_report(path: Path) -> dict[str, Any]:
    """Read a UTF-8 JSON report object, accepting an optional BOM."""
    try:
        with path.open(encoding="utf-8-sig") as stream:
            report = json.load(stream, parse_constant=_reject_json_constant)
    except OSError as exc:
        raise DiagnoseInputError(f"cannot read report {path}: {exc}") from exc
    except (ValueError, RecursionError) as exc:
        raise DiagnoseInputError(f"invalid JSON in report {path}: {exc}") from exc
    if not isinstance(report, dict):
        raise DiagnoseInputError(f"report must be a JSON object: {path}")
    return report


def positive_count(section: dict[str, Any], key: str) -> int:
    """Return a positive integer count from a report section, or 0."""
    value = section.get(key)
    return value if type(value) is int and value > 0 else 0


def _metric_value(section: dict[str, Any], key: str) -> int | float | None:
    if section.get("count") == 0:
        return None
    return as_finite_number(section.get(key))


def _is_single_point_only(
    gga_report: dict[str, Any] | None, accuracy: dict[str, Any] | None = None,
) -> bool:
    if gga_report is not None:
        quality_counts = as_dict(as_dict(gga_report.get("quality")).get("counts"))
        return positive_count(quality_counts, "single") > 0 and not any(
            positive_count(quality_counts, quality) for quality in ("rtk_fixed", "rtk_float", "dgps")
        )
    by_quality = as_dict(as_dict(accuracy).get("by_quality"))
    return (
        set(by_quality) == {"single"}
        and positive_count(as_dict(by_quality.get("single")), "count") >= MIN_PERCENTILE_OBSERVATIONS
    )


def _signal_statistic(
    section: dict[str, Any], percentile: str, extreme: str
) -> tuple[str, int | float | None]:
    if positive_count(section, "count") >= MIN_PERCENTILE_OBSERVATIONS:
        value = _metric_value(section, percentile)
        if value is not None:
            return percentile, value
    return extreme, _metric_value(section, extreme)


@dataclass
class RuleState:
    """Accumulated evidence and counter-evidence for a single diagnostic rule."""

    evidence: list[dict[str, object]] = field(default_factory=list)
    counter_evidence: list[dict[str, object]] = field(default_factory=list)

    def observe(
        self,
        source: str,
        field_name: str,
        value: object,
        triggered: bool,
        threshold: int | float | None = None,
    ) -> None:
        entry: dict[str, object] = {"source": source, "field": field_name, "value": value}
        if threshold is not None:
            entry["threshold"] = threshold
        target = self.evidence if triggered else self.counter_evidence
        target.append(entry)

    def observe_counts(
        self,
        source: str,
        prefix: str,
        section: dict[str, Any],
        *fields: str,
        threshold: int | None = None,
    ) -> bool:
        found = False
        for field_name in fields:
            count = section.get(field_name)
            if type(count) is int and count >= 0:
                triggered = count > (0 if threshold is None else threshold)
                if triggered or threshold is not None:
                    self.observe(source, f"{prefix}.{field_name}", count, triggered, threshold)
                    found |= triggered
        return found

    def summary(self) -> str:
        if self.evidence:
            return "triggered"
        return "not_triggered" if self.counter_evidence else "unknown"

    def finding(
        self, code: str, origin: str, phenomenon: str, certainty: str, *limitations: str
    ) -> dict[str, object]:
        return {
            "code": code,
            "origin": origin,
            "phenomenon": phenomenon,
            "certainty": certainty,
            "root_cause": "undetermined",
            "evidence": self.evidence,
            "counter_evidence": self.counter_evidence,
            "limitations": list(limitations),
        }


@dataclass
class GnssRuleObservations:
    """Evaluated GNSS rule states and supporting facts for composition."""

    rules: dict[str, RuleState]
    gga: dict[str, Any]
    rtcm: dict[str, Any]
    quality: dict[str, Any]
    rtcm_usable: bool
    age_exceeded: bool
    observation_gap: bool
    spp_iono_missing: bool
    input_blocker: bool
    eph_conflicts: int
    eph_unhealthy: int
    usable_extended: dict[str, dict[str, Any]]
    usable: bool


def summarize_gnss_rules(rules: dict[str, RuleState]) -> dict[str, str]:
    """Return a status summary mapping for each rule state."""
    return {code: rule.summary() for code, rule in rules.items()}


def validate_gnss_thresholds(
    *,
    max_diff_age_s: float = DEFAULT_MAX_DIFF_AGE_S,
    min_satellites: int = DEFAULT_MIN_SATELLITES,
    max_hdop: float = DEFAULT_MAX_HDOP,
    max_single_vertical_median_m: float = DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M,
    max_low_cn0_ratio: float = DEFAULT_MAX_LOW_CN0_RATIO,
) -> None:
    """Validate common GNSS diagnosis threshold parameters."""
    for name, threshold in (("max_diff_age_s", max_diff_age_s), ("max_hdop", max_hdop)):
        if as_finite_number(threshold) is None or threshold < 0:
            raise DiagnoseInputError(f"{name} must be finite and non-negative")
    if type(min_satellites) is not int or min_satellites < 0:
        raise DiagnoseInputError("min_satellites must be a non-negative integer")
    if as_finite_number(max_single_vertical_median_m) is None or max_single_vertical_median_m <= 0:
        raise DiagnoseInputError("max_single_vertical_median_m must be finite and positive")
    if as_finite_number(max_low_cn0_ratio) is None or not 0 <= max_low_cn0_ratio <= 1:
        raise DiagnoseInputError("max_low_cn0_ratio must be finite and in [0, 1]")


def _observe_gsv(s01: RuleState, signal: dict[str, Any], max_low_cn0_ratio: float) -> None:
    bands = as_dict(signal.get("bands"))
    for band in ("L1", "L2", "L5"):
        percent = as_finite_number(as_dict(bands.get(band)).get("low_cn0_ratio_pct"))
        if percent is not None and 0 <= percent <= 100:
            ratio = percent / 100
            s01.observe(
                "signal", f"bands.{band}.low_cn0_ratio_pct", ratio,
                ratio > max_low_cn0_ratio, max_low_cn0_ratio,
            )

    windows = as_dict(signal.get("windows"))
    degraded = windows.get("degraded")
    degraded_window_count = windows.get("degraded_window_count")
    if isinstance(degraded, list) and type(degraded_window_count) is int and degraded_window_count >= 0:
        sustained_count = sum(
            1 for window in degraded
            if isinstance(window, dict) and type(window.get("epoch_count")) is int
            and window["epoch_count"] >= MIN_DEGRADED_SIGNAL_WINDOW_EPOCHS
        )
        if sustained_count > 0 or degraded_window_count == 0:
            s01.observe(
                "signal", "windows.degraded_window_count", sustained_count, sustained_count > 0, 0,
            )


def observe_gnss_rules(
    *,
    gga_report: dict[str, Any] | None = None,
    rtcm_report: dict[str, Any] | None = None,
    signal_report: dict[str, Any] | None = None,
    accuracy_report: dict[str, Any] | None = None,
    ephemeris_report: dict[str, Any] | None = None,
    compare_report: dict[str, Any] | None = None,
    is_ppp_mode: bool = False,
    max_diff_age_s: float = DEFAULT_MAX_DIFF_AGE_S,
    min_satellites: int = DEFAULT_MIN_SATELLITES,
    max_hdop: float = DEFAULT_MAX_HDOP,
    max_single_vertical_median_m: float = DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M,
    max_low_cn0_ratio: float = DEFAULT_MAX_LOW_CN0_RATIO,
) -> GnssRuleObservations:
    """Evaluate the five GNSS diagnostic rules and return their states and facts."""
    gga = as_dict(gga_report)
    rtcm = as_dict(rtcm_report)
    metrics = as_dict(gga.get("metrics"))
    diff_age = as_dict(metrics.get("diff_age_s"))
    satellites = as_dict(metrics.get("satellites"))
    hdop = as_dict(metrics.get("hdop"))
    quality = as_dict(gga.get("quality"))
    messages = as_dict(rtcm.get("messages"))
    timing = as_dict(rtcm.get("timing"))
    rtcm_input = as_dict(rtcm.get("input"))
    valid_frames = positive_count(rtcm_input, "valid_frames")
    rtcm_usable = rtcm.get("status") == "ok" or valid_frames > 0

    rules = {code: RuleState() for code in RULE_CODES}
    d01, d02, s01, e01, q01 = rules.values()
    age = _metric_value(diff_age, "max")
    age_exceeded = age is not None and age > max_diff_age_s
    if age is not None and (age_exceeded or positive_count(diff_age, "count")):
        d01.observe("gga", "metrics.diff_age_s.max", age, age_exceeded, max_diff_age_s)
    gaps = rtcm.get("gaps")
    significant_gap = isinstance(gaps, list) and any(
        (duration := as_finite_number(as_dict(gap).get("duration_s"))) is not None
        and duration > MIN_RTCM_GAP_DURATION_S
        for gap in gaps
    )
    observation_gap = not is_ppp_mode and significant_gap
    if isinstance(gaps, list) and (gaps or positive_count(timing, "unique_epochs") >= 2):
        d01.observe(
            "rtcm",
            "gaps",
            gaps,
            observation_gap,
            None if is_ppp_mode else MIN_RTCM_GAP_DURATION_S,
        )

    negative_ages = diff_age.get("negative_count")
    if type(negative_ages) is int and (
        negative_ages > 0 or (negative_ages == 0 and positive_count(diff_age, "count"))
    ):
        d02.observe(
            "gga", "metrics.diff_age_s.negative_count", negative_ages, negative_ages > 0
        )
    for field_name in ("out_of_order_epochs", "repeated_same_msg_epochs"):
        count = positive_count(timing, field_name)
        if count or (rtcm_usable and timing.get(field_name) == 0):
            d02.observe("rtcm", f"timing.{field_name}", count, count > 0)
    has_observations = messages.get("has_observations")
    has_station_arp = messages.get("has_station_arp")
    has_ephemeris = messages.get("has_ephemeris")
    ssr_count = positive_count(as_dict(messages.get("counts_by_category")), "ssr")
    mixed_corrections = messages.get("stream_role") == "rover_or_mixed" and (
        has_ephemeris is True or ssr_count > 0
    )
    for rule, field_name, present, absence_is_anomaly in (
        (d02, "has_station_arp", has_station_arp, not mixed_corrections and not is_ppp_mode),
        (e01, "has_ephemeris", has_ephemeris, True),
    ):
        missing = absence_is_anomaly and has_observations is True and present is False
        if missing or (
            rtcm_usable and type(has_observations) is bool and type(present) is bool
        ):
            rule.observe(
                "rtcm", "messages",
                {"has_observations": has_observations, field_name: present}, missing,
            )
    has_iono = messages.get("has_ionosphere")
    spp_iono_missing = False
    if (
        rtcm_usable and has_ephemeris is True and has_station_arp is False and ssr_count == 0
        and gga_report is not None and _is_single_point_only(gga_report) and type(has_iono) is bool
    ):
        spp_iono_missing = not has_iono
        e01.observe("rtcm", "messages.has_ionosphere", has_iono, spp_iono_missing)

    satellite_field, low_satellites = _signal_statistic(satellites, "p05", "min")
    if low_satellites is not None and _metric_value(satellites, "max") != 0:
        s01.observe(
            "gga", f"metrics.satellites.{satellite_field}", low_satellites,
            low_satellites < min_satellites, min_satellites,
        )
    hdop_field, high_hdop = _signal_statistic(hdop, "p95", "max")
    if high_hdop is not None:
        s01.observe(
            "gga", f"metrics.hdop.{hdop_field}", high_hdop, high_hdop > max_hdop, max_hdop,
        )

    if gga_report is not None:
        q01.observe("gga", "status", gga.get("status"), gga.get("status") != "ok")
    if rtcm_report is not None:
        q01.observe("rtcm", "status", rtcm.get("status"), rtcm.get("status") != "ok")
        crc_failures = rtcm_input.get("crc_failures")
        raw_valid_frames = rtcm_input.get("valid_frames")
        if type(crc_failures) is int and type(raw_valid_frames) is int:
            q01.observe(
                "rtcm", "input", {"crc_failures": crc_failures, "valid_frames": raw_valid_frames},
                crc_failures > 0 and crc_failures >= raw_valid_frames,
            )
    if compare_report is not None:
        q01.observe("compare", "status", compare_report.get("status"), compare_report.get("status") != "ok")
    input_blocker = bool(q01.evidence)

    usable_extended = {
        source: report for source, report in (
            ("signal", signal_report), ("accuracy", accuracy_report), ("ephemeris", ephemeris_report),
        )
        if report is not None and report.get("status") == "ok"
    }
    _observe_gsv(s01, usable_extended.get("signal", {}), max_low_cn0_ratio)
    accuracy = usable_extended.get("accuracy", {})
    if accuracy and _is_single_point_only(gga_report, accuracy):
        vertical_abs = as_dict(as_dict(accuracy.get("overall")).get("vertical_abs_m"))
        v_p50 = _metric_value(vertical_abs, "p50")
        if v_p50 is not None:
            q01.observe(
                "accuracy", "overall.vertical_abs_m.p50", v_p50,
                v_p50 > max_single_vertical_median_m, max_single_vertical_median_m,
            )

    eph_summary = as_dict(usable_extended.get("ephemeris", {}).get("summary"))
    eph_conflicts = positive_count(eph_summary, "same_toe_conflict_count")
    eph_unhealthy = positive_count(eph_summary, "unhealthy_count")
    if positive_count(eph_summary, "record_count") > 0:
        e01.observe(
            "ephemeris", "summary.same_toe_conflict_count", eph_conflicts, eph_conflicts > 0, 0
        )
        e01.observe(
            "ephemeris", "summary.unhealthy_count", eph_unhealthy, eph_unhealthy > 0, 0
        )

    usable = (
        rtcm_usable or gga.get("status") == "ok"
        or positive_count(as_dict(gga.get("input")), "accepted_epochs") > 0 or bool(usable_extended)
    )
    return GnssRuleObservations(
        rules=rules,
        gga=gga,
        rtcm=rtcm,
        quality=quality,
        rtcm_usable=rtcm_usable,
        age_exceeded=age_exceeded,
        observation_gap=observation_gap,
        spp_iono_missing=spp_iono_missing,
        input_blocker=input_blocker,
        eph_conflicts=eph_conflicts,
        eph_unhealthy=eph_unhealthy,
        usable_extended=usable_extended,
        usable=usable,
    )


def diagnose_evidence(
    *,
    gga_report: dict[str, Any] | None = None,
    rtcm_report: dict[str, Any] | None = None,
    signal_report: dict[str, Any] | None = None,
    accuracy_report: dict[str, Any] | None = None,
    ephemeris_report: dict[str, Any] | None = None,
    compare_report: dict[str, Any] | None = None,
    origin: str = "field_log",
    mode: str | None = None,
    max_diff_age_s: float = DEFAULT_MAX_DIFF_AGE_S,
    min_satellites: int = DEFAULT_MIN_SATELLITES,
    max_hdop: float = DEFAULT_MAX_HDOP,
    max_single_vertical_median_m: float = DEFAULT_MAX_SINGLE_VERTICAL_MEDIAN_M,
    max_low_cn0_ratio: float = DEFAULT_MAX_LOW_CN0_RATIO,
) -> dict[str, object]:
    """Report observed phenomena, unknown rules and reasons for human review."""
    sources = {
        "gga": gga_report, "rtcm": rtcm_report, "signal": signal_report,
        "accuracy": accuracy_report, "ephemeris": ephemeris_report, "compare": compare_report,
    }
    for source, report in sources.items():
        if report is not None and not isinstance(report, dict):
            raise DiagnoseInputError(f"{source} report must be a JSON object")
    if origin not in VALID_ORIGINS:
        raise DiagnoseInputError(f"origin must be one of {', '.join(VALID_ORIGINS)}")
    if mode is not None and (not isinstance(mode, str) or not mode.strip()):
        raise DiagnoseInputError("mode must be a non-empty string")
    is_ppp_mode = mode is not None and mode.strip().lower() == "ppp"
    validate_gnss_thresholds(
        max_diff_age_s=max_diff_age_s,
        min_satellites=min_satellites,
        max_hdop=max_hdop,
        max_single_vertical_median_m=max_single_vertical_median_m,
        max_low_cn0_ratio=max_low_cn0_ratio,
    )

    gnss = observe_gnss_rules(
        gga_report=gga_report,
        rtcm_report=rtcm_report,
        signal_report=signal_report,
        accuracy_report=accuracy_report,
        ephemeris_report=ephemeris_report,
        compare_report=compare_report,
        is_ppp_mode=is_ppp_mode,
        max_diff_age_s=max_diff_age_s,
        min_satellites=min_satellites,
        max_hdop=max_hdop,
        max_single_vertical_median_m=max_single_vertical_median_m,
        max_low_cn0_ratio=max_low_cn0_ratio,
    )

    rules = gnss.rules
    s01 = rules["S01"]
    rule_summary = summarize_gnss_rules(rules)
    triggered = [code for code, result in rule_summary.items() if result == "triggered"]

    d01_limitations = []
    if gnss.observation_gap:
        d01_limitations.append(LIMITATION_RTCM_DISCONNECT)
    if gnss.age_exceeded:
        d01_limitations.append(LIMITATION_GGA_DIFF_AGE)
    d01_phenomenon = "correction_age_exceeded" if gnss.age_exceeded else "rtcm_observation_time_gap"

    d02_limitations = [LIMITATION_RTCM_REPEATED_EPOCHS]
    s01_limitations = []
    s01_sources = {item["source"] for item in s01.evidence}
    if "gga" in s01_sources:
        s01_limitations.append(LIMITATION_GGA_WEAK_SIGNAL)
    if "signal" in s01_sources:
        s01_limitations.extend(SIGNAL_LIMITATIONS)
    s01_phenomenon = (
        "high_low_cn0_observation_ratio" if "signal" in s01_sources
        else "low_satellite_count_or_poor_geometry"
    )

    e01_limitations = [LIMITATION_EPHEMERIS_SOURCE]
    if gnss.eph_conflicts > 0:
        e01_phenomenon, e01_certainty = "ephemeris_same_toe_version_conflict", "confirmed"
    elif gnss.eph_unhealthy > 0:
        e01_phenomenon, e01_certainty = "ephemeris_unhealthy", "confirmed"
    elif gnss.spp_iono_missing:
        e01_phenomenon, e01_certainty = "single_point_ionosphere_not_seen_in_rtcm", "probable"
        e01_limitations.append(LIMITATION_SPP_IONO_MISSING)
    else:
        e01_phenomenon, e01_certainty = "ephemeris_not_seen_in_rtcm", "probable"

    phenomena = {
        "D01": (d01_phenomenon, "confirmed" if gnss.age_exceeded else "probable", *d01_limitations),
        "D02": ("differential_update_anomaly", "probable", *d02_limitations),
        "S01": (s01_phenomenon, "probable", *s01_limitations),
        "E01": (e01_phenomenon, e01_certainty, *e01_limitations),
        "Q01": (
            ("input_blocker", "confirmed", LIMITATION_INPUT_OR_EXECUTION)
            if gnss.input_blocker
            else ("single_point_large_vertical_error", "probable", LIMITATION_VERTICAL_BIAS_REFERENCE)
        ),
    }
    findings = [rules[code].finding(code, origin, *phenomena[code]) for code in triggered]

    handoff_reasons = []
    if len(triggered) > 1:
        handoff_reasons.append(f"Multiple findings require correlation: {', '.join(triggered)}.")
    if triggered:
        handoff_reasons.append(f"Verify the findings against field evidence: {', '.join(triggered)}.")
    fixed_rate = as_finite_number(gnss.quality.get("fixed_rate_valid_percent"))
    if not triggered and not is_ppp_mode and positive_count(gnss.quality, "valid_epochs") and fixed_rate is not None:
        if fixed_rate < MIN_FIXED_RATE_PERCENT:
            handoff_reasons.append(
                f"Unexplained fixed rate of {fixed_rate:g}% over valid GGA epochs "
                f"(below {MIN_FIXED_RATE_PERCENT:g}%)."
            )

    if not gnss.usable:
        status = "insufficient_data"
        handoff_reasons.append("Supply a report with usable GGA epochs or valid RTCM frames.")
    elif handoff_reasons:
        status = "needs_human"
    else:
        status = "completed"

    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "origin": origin,
        "rule_summary": rule_summary,
        "findings": findings,
        "handoff_reasons": handoff_reasons,
        "data_quality": {
            "supplied_sources": [source for source, report in sources.items() if report is not None],
            "missing_inputs": [source for source in ("gga", "rtcm") if sources[source] is None],
        },
        "limitations": list(LIMITATIONS),
    }

