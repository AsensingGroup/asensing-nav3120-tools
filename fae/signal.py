"""Summarize NMEA GSV satellite and signal observations in timestamped epochs."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from hashlib import sha256
from itertools import chain, groupby
from pathlib import Path
from statistics import mean

from .common import as_finite_number
from .limitations import SIGNAL_LIMITATIONS
from .nmea import checksum, extract_nmea_sentence, parse_nmea_time, split_sentence, unwrap_time
from .stats import percentile_percent

SCHEMA_VERSION = "1.0"
DEFAULT_ELEVATION_MASK_DEG = 10.0
DEFAULT_LOW_CN0_THRESHOLD_DBHZ = 30.0
DEFAULT_HIGH_CN0_THRESHOLD_DBHZ = 35.0
DEFAULT_STARTUP_WINDOW_S = 60.0
DEFAULT_LOW_TRACKED_SATELLITES = 6
MAX_DEGRADED_WINDOWS = 20
VALID_CONSTELLATIONS = ("GPS", "GLONASS", "Galileo", "BDS", "QZSS", "IRNSS")

_TALKER_CONSTELLATIONS = {
    "GP": "GPS", "GL": "GLONASS", "GA": "Galileo", "GB": "BDS", "GQ": "QZSS", "GI": "IRNSS",
}
_PRN_RANGES = {
    "GPS": (range(1, 33),),
    "GLONASS": (range(65, 100),),
    "Galileo": (range(1, 37),),
    "BDS": (range(1, 64),),
    "QZSS": (range(1, 8), range(193, 200)),
    "IRNSS": (range(1, 15),),
}
_BANDS = ("L1", "L2", "L5")
_SIGNAL_BANDS = {
    constellation: {
        signal_id: band
        for band, signal_ids in zip(_BANDS, band_signal_ids, strict=True)
        for signal_id in signal_ids
    }
    for constellation, band_signal_ids in {
        "GPS": ("123", "456", "78"),
        "GLONASS": ("12", "34", ""),
        "Galileo": ("67", "2", "1"),
        "BDS": ("1234", "689A", "5BC"),
        "QZSS": ("1234", "56", "78"),
        "IRNSS": ("5", "", "13"),
    }.items()
}
_UTC_FIELD = re.compile(r"[0-9]{6}(?:\.[0-9]+)?")


class SignalInputError(ValueError):
    """A GSV analysis input path or option is invalid."""


class _SignalInput:
    def __init__(self, path: str | Path) -> None:
        try:
            self.path = Path(path).resolve()
            is_file = self.path.is_file()
        except (OSError, RuntimeError, TypeError, ValueError) as exc:
            raise SignalInputError(f"cannot resolve signal input: {path}") from exc
        if not is_file:
            raise SignalInputError(f"signal input must be a regular file: {self.path}")
        self.size_bytes = 0
        self.digest = sha256()

    def lines(self) -> Iterator[str]:
        try:
            with self.path.open("rb") as stream:
                for index, raw_line in enumerate(stream):
                    self.size_bytes += len(raw_line)
                    self.digest.update(raw_line)
                    encoding = "utf-8-sig" if index == 0 else "utf-8"
                    yield raw_line.decode(encoding, errors="replace")
        except OSError as exc:
            raise SignalInputError(f"cannot read signal input: {self.path}") from exc

    def scan_into(self, scan: _SignalScan) -> None:
        try:
            with self.path.open("rb") as stream:
                remainder = b""
                first_line = True
                while chunk := stream.read(1 << 20):
                    self.size_bytes += len(chunk)
                    self.digest.update(chunk)
                    data = remainder + chunk
                    parts = data.split(b"\n")
                    remainder = parts.pop()
                    for raw_line in parts:
                        if first_line:
                            first_line = False
                            scan.accept_line(raw_line.decode("utf-8-sig", errors="replace"))
                        elif b"$" in raw_line:
                            scan.accept_line(raw_line.decode("utf-8", errors="replace"))
                        else:
                            scan.lines_total += 1
                if remainder:
                    encoding = "utf-8-sig" if first_line else "utf-8"
                    if first_line or b"$" in remainder:
                        scan.accept_line(remainder.decode(encoding, errors="replace"))
                    else:
                        scan.lines_total += 1
        except OSError as exc:
            raise SignalInputError(f"cannot read signal input: {self.path}") from exc


def _nmea_sentence(line: str) -> tuple[list[str], bool] | None:
    sentence = extract_nmea_sentence(line)
    if sentence is None:
        return None
    payload, given = split_sentence(sentence)
    checksum_valid = (
        given is not None and len(given) == 2 and sentence.isascii()
        and given.upper() == checksum(payload)
    )
    return payload.split(","), checksum_valid


def _epoch_time(fields: list[str], sentence_type: str) -> float | None:
    if sentence_type == "RMC" and (len(fields) < 3 or fields[2] not in ("A", "D")):
        return None
    if len(fields) < 2 or not _UTC_FIELD.fullmatch(fields[1]):
        return None
    try:
        return parse_nmea_time(fields[1])
    except ValueError:
        return None


def _gsv_payload(fields: list[str]) -> tuple[str | None, list[str]]:
    satellite_fields = fields[4:]
    satellite_count, trailing_fields = divmod(len(satellite_fields), 4)
    if not 1 <= satellite_count <= 4 or trailing_fields > 1:
        return None, []
    if trailing_fields:
        return satellite_fields.pop()[:1].upper() or None, satellite_fields
    return None, satellite_fields


def _gsv_satellites(
    satellite_fields: list[str], constellation: str
) -> Iterator[tuple[int | None, str, str]]:
    prn_ranges = _PRN_RANGES[constellation]
    for offset in range(0, len(satellite_fields), 4):
        raw_prn, elevation, azimuth, cn0 = satellite_fields[offset:offset + 4]
        if not (raw_prn or elevation or azimuth or cn0):
            continue
        significant_prn = raw_prn.lstrip("0")
        prn = None
        if len(significant_prn) <= 3 and significant_prn.isdecimal():
            candidate_prn = int(significant_prn)
            if any(candidate_prn in valid_range for valid_range in prn_ranges):
                prn = candidate_prn
        yield prn, elevation, cn0


def _optional_number(field: str) -> float | None:
    try:
        value = float(field)
    except ValueError:
        return None
    return value if as_finite_number(value) is not None else None


def extract_bds_gsv_signals_from_lines(lines: Iterable[str]) -> dict[str, set[str]]:
    """Return observed BDS GSV signal IDs from NMEA text lines keyed by satellite ID."""
    signals: defaultdict[str, set[str]] = defaultdict(set)
    for line in lines:
        parsed = _nmea_sentence(line)
        if parsed is None:
            continue
        fields, checksum_valid = parsed
        if not checksum_valid or fields[0] != "GBGSV":
            continue
        signal_id, satellite_fields = _gsv_payload(fields)
        if signal_id is not None:
            for prn, _, _ in _gsv_satellites(satellite_fields, "BDS"):
                if prn is not None:
                    signals[f"C{prn:02d}"].add(signal_id)
    return dict(signals)


def extract_bds_gsv_signals(path: str | Path) -> dict[str, set[str]]:
    """Return observed BDS GSV signal IDs keyed by satellite ID (e.g. 'C08')."""
    return extract_bds_gsv_signals_from_lines(_SignalInput(path).lines())


def _distribution(values: list[int] | list[float]) -> dict[str, int | float | None]:
    if not values:
        return dict.fromkeys(("min", "p05", "median", "mean", "max"))
    ordered = sorted(values)
    return {
        "min": ordered[0],
        "p05": percentile_percent(ordered, 5),
        "median": percentile_percent(ordered, 50),
        "mean": mean(ordered),
        "max": ordered[-1],
    }


def _count_low_cn0(observations_dbhz: list[float], threshold_dbhz: float) -> int:
    return sum(cn0_dbhz < threshold_dbhz for cn0_dbhz in observations_dbhz)


def _low_cn0_ratio_pct(low_cn0_count: int, eligible_cn0_count: int) -> float | None:
    return low_cn0_count * 100.0 / eligible_cn0_count if eligible_cn0_count else None


@dataclass
class _Cn0Summary:
    epoch_means_dbhz: list[float] = field(default_factory=list)
    observation_count: int = 0
    low_cn0_count: int = 0

    def record(self, observations_dbhz: list[float], low_threshold_dbhz: float | None = None) -> float:
        mean_dbhz = mean(observations_dbhz)
        self.epoch_means_dbhz.append(mean_dbhz)
        self.observation_count += len(observations_dbhz)
        if low_threshold_dbhz is not None:
            self.low_cn0_count += _count_low_cn0(observations_dbhz, low_threshold_dbhz)
        return mean_dbhz

    def band_report(self) -> dict[str, object]:
        distribution = _distribution(self.epoch_means_dbhz)
        return {
            "epoch_count": len(self.epoch_means_dbhz),
            "observation_count": self.observation_count,
            "cn0_mean_dbhz": distribution["mean"],
            "cn0_median_dbhz": distribution["median"],
            "cn0_p05_dbhz": distribution["p05"],
            "cn0_min_dbhz": distribution["min"],
            "cn0_max_dbhz": distribution["max"],
            "low_cn0_ratio_pct": _low_cn0_ratio_pct(self.low_cn0_count, self.observation_count),
        }

    def constellation_report(self, tracked_counts: list[int]) -> dict[str, object]:
        distribution = _distribution(self.epoch_means_dbhz)
        return {
            "epoch_count": len(tracked_counts),
            "observation_count": self.observation_count,
            "tracked_mean": mean(tracked_counts),
            "tracked_max": max(tracked_counts),
            "cn0_mean_dbhz": distribution["mean"],
            "cn0_p05_dbhz": distribution["p05"],
        }


@dataclass
class _Epoch:
    tracked_prns: defaultdict[str, set[int]] = field(default_factory=lambda: defaultdict(set))
    high_cn0_satellites: set[tuple[str, int]] = field(default_factory=set)
    constellation_cn0_dbhz: defaultdict[str, list[float]] = field(default_factory=lambda: defaultdict(list))
    band_cn0_dbhz: defaultdict[str, list[float]] = field(default_factory=lambda: defaultdict(list))


@dataclass(frozen=True, slots=True)
class _EpochSummary:
    utc_s: float
    tracked: int
    cn0_mean_dbhz: float | None
    eligible_cn0_count: int
    low_cn0_count: int


def _epoch_cn0_means(epochs: list[_EpochSummary]) -> list[float]:
    return [epoch.cn0_mean_dbhz for epoch in epochs if epoch.cn0_mean_dbhz is not None]


def _epoch_time_span(epochs: list[_EpochSummary]) -> dict[str, float | None]:
    if not epochs:
        return dict.fromkeys(("start_utc_s", "end_utc_s", "duration_s"))
    start_utc_s = epochs[0].utc_s
    end_utc_s = epochs[-1].utc_s
    return {
        "start_utc_s": start_utc_s,
        "end_utc_s": end_utc_s,
        "duration_s": round(end_utc_s - start_utc_s, 3),
    }


def _window_metrics(epochs: list[_EpochSummary], cn0_means_dbhz: list[float]) -> dict[str, object]:
    tracked_counts = [epoch.tracked for epoch in epochs]
    return {
        **_epoch_time_span(epochs),
        "epoch_count": len(epochs),
        "tracked_min": min(tracked_counts),
        "tracked_mean": float(mean(tracked_counts)),
        "cn0_mean_dbhz": mean(cn0_means_dbhz) if cn0_means_dbhz else None,
    }


@dataclass
class _SignalSeries:
    utc_s: list[float] = field(default_factory=list)
    bands: dict[str, list[float | None]] = field(default_factory=lambda: {band: [] for band in _BANDS})


@dataclass
class _SignalScan:
    elevation_mask_deg: float
    low_cn0_threshold_dbhz: float
    constellations: tuple[str, ...]
    series: _SignalSeries | None = None
    lines_total: int = 0
    gsv_sentences: int = 0
    checksum_failures: int = 0
    unmapped_talker_gsv: int = 0
    filtered_prn_observations: int = 0
    pre_epoch_gsv_sentences: int = 0
    epoch_time_source: str | None = None
    epoch_time_s: float | None = None
    epoch: _Epoch = field(default_factory=_Epoch)
    epoch_summaries: list[_EpochSummary] = field(default_factory=list)
    high_cn0_sat_counts: list[int] = field(default_factory=list)
    cn0_max_dbhz: float | None = None
    constellation_tracked: defaultdict[str, list[int]] = field(default_factory=lambda: defaultdict(list))
    constellation_cn0: defaultdict[str, _Cn0Summary] = field(default_factory=lambda: defaultdict(_Cn0Summary))
    band_cn0: defaultdict[str, _Cn0Summary] = field(default_factory=lambda: defaultdict(_Cn0Summary))

    def close_epoch(self) -> None:
        if self.epoch_time_s is None or not self.epoch.tracked_prns:
            return
        self.high_cn0_sat_counts.append(len(self.epoch.high_cn0_satellites))
        for constellation, prns in self.epoch.tracked_prns.items():
            self.constellation_tracked[constellation].append(len(prns))
        for constellation, observations_dbhz in self.epoch.constellation_cn0_dbhz.items():
            self.constellation_cn0[constellation].record(observations_dbhz)
        epoch_observations_dbhz = list(chain.from_iterable(self.epoch.constellation_cn0_dbhz.values()))
        previous_utc_s = self.epoch_summaries[-1].utc_s if self.epoch_summaries else None
        epoch_time_unwrapped_s = unwrap_time(self.epoch_time_s, previous_utc_s)
        self.epoch_summaries.append(_EpochSummary(
            utc_s=epoch_time_unwrapped_s,
            tracked=sum(len(prns) for prns in self.epoch.tracked_prns.values()),
            cn0_mean_dbhz=mean(epoch_observations_dbhz) if epoch_observations_dbhz else None,
            eligible_cn0_count=len(epoch_observations_dbhz),
            low_cn0_count=_count_low_cn0(epoch_observations_dbhz, self.low_cn0_threshold_dbhz),
        ))
        if epoch_observations_dbhz:
            epoch_max_dbhz = max(epoch_observations_dbhz)
            if self.cn0_max_dbhz is None or epoch_max_dbhz > self.cn0_max_dbhz:
                self.cn0_max_dbhz = epoch_max_dbhz
        if self.series is not None:
            self.series.utc_s.append(self.epoch_time_s)
        for band in _BANDS:
            observations_dbhz = self.epoch.band_cn0_dbhz.get(band)
            mean_dbhz = (
                self.band_cn0[band].record(observations_dbhz, self.low_cn0_threshold_dbhz)
                if observations_dbhz else None
            )
            if self.series is not None:
                self.series.bands[band].append(mean_dbhz)
        self.epoch = _Epoch()

    def accept_line(self, line: str) -> None:
        self.lines_total += 1
        parsed = _nmea_sentence(line)
        if parsed is None:
            return
        fields, checksum_valid = parsed
        header = fields[0]
        sentence_type = header[2:] if len(header) == 5 else None
        if sentence_type == "GSV":
            self.gsv_sentences += 1
        if not checksum_valid:
            self.checksum_failures += 1
            return
        if sentence_type == "GSV":
            self.accept_gsv(header[:2], fields)
        elif sentence_type == "RMC" or (sentence_type == "GGA" and self.epoch_time_source != "rmc"):
            time_s = _epoch_time(fields, sentence_type)
            if time_s is not None:
                if time_s != self.epoch_time_s:
                    self.close_epoch()
                    self.epoch_time_s = time_s
                self.epoch_time_source = sentence_type.lower()

    def accept_gsv(self, talker: str, fields: list[str]) -> None:
        constellation = _TALKER_CONSTELLATIONS.get(talker)
        if constellation is None:
            self.unmapped_talker_gsv += 1
        if self.epoch_time_s is None:
            self.pre_epoch_gsv_sentences += 1
            return
        if constellation is None or constellation not in self.constellations:
            return
        signal_id, satellite_fields = _gsv_payload(fields)
        band = _SIGNAL_BANDS[constellation].get(signal_id or "", "unknown")
        for prn, elevation, cn0 in _gsv_satellites(satellite_fields, constellation):
            if prn is None:
                self.filtered_prn_observations += 1
                continue
            self.epoch.tracked_prns[constellation].add(prn)
            cn0_dbhz = _optional_number(cn0)
            if cn0_dbhz is None or cn0_dbhz <= 0:
                continue
            if self.elevation_mask_deg > 0:
                elevation_deg = _optional_number(elevation)
                if elevation_deg is None or elevation_deg < self.elevation_mask_deg:
                    continue
            self.epoch.constellation_cn0_dbhz[constellation].append(cn0_dbhz)
            if cn0_dbhz > DEFAULT_HIGH_CN0_THRESHOLD_DBHZ:
                self.epoch.high_cn0_satellites.add((constellation, prn))
            if band != "unknown":
                self.epoch.band_cn0_dbhz[band].append(cn0_dbhz)

    def _startup_window(self) -> dict[str, object] | None:
        if not self.epoch_summaries:
            return None
        cutoff_utc_s = self.epoch_summaries[0].utc_s + DEFAULT_STARTUP_WINDOW_S
        epochs = [epoch for epoch in self.epoch_summaries if epoch.utc_s <= cutoff_utc_s]
        return {
            **_window_metrics(epochs, _epoch_cn0_means(epochs)),
            "low_cn0_ratio_pct": _low_cn0_ratio_pct(
                sum(epoch.low_cn0_count for epoch in epochs),
                sum(epoch.eligible_cn0_count for epoch in epochs),
            ),
        }

    def _degraded_reasons(self, epoch: _EpochSummary) -> list[str]:
        reasons = []
        if epoch.cn0_mean_dbhz is not None and epoch.cn0_mean_dbhz < self.low_cn0_threshold_dbhz:
            reasons.append("low_cn0")
        if epoch.tracked < DEFAULT_LOW_TRACKED_SATELLITES:
            reasons.append("low_tracked_satellites")
        return reasons

    def _windows_report(self) -> dict[str, object]:
        epoch_reasons = ((epoch, self._degraded_reasons(epoch)) for epoch in self.epoch_summaries)
        degraded_runs: list[tuple[list[_EpochSummary], set[str]]] = []
        for is_degraded, group in groupby(epoch_reasons, key=lambda entry: bool(entry[1])):
            if is_degraded:
                epochs = []
                reasons: set[str] = set()
                for epoch, triggered_reasons in group:
                    epochs.append(epoch)
                    reasons.update(triggered_reasons)
                degraded_runs.append((epochs, reasons))

        degraded_window_count = len(degraded_runs)
        if degraded_window_count > MAX_DEGRADED_WINDOWS:
            degraded_runs.sort(key=lambda run: (-len(run[0]), run[0][0].utc_s))
            degraded_runs = degraded_runs[:MAX_DEGRADED_WINDOWS]
            degraded_runs.sort(key=lambda run: run[0][0].utc_s)

        degraded = []
        for epochs, reasons in degraded_runs:
            cn0_means_dbhz = _epoch_cn0_means(epochs)
            degraded.append({
                **_window_metrics(epochs, cn0_means_dbhz),
                "reasons": sorted(reasons),
                "cn0_min_dbhz": min(cn0_means_dbhz, default=None),
            })
        return {
            "startup_window_s": DEFAULT_STARTUP_WINDOW_S,
            "low_tracked_threshold": DEFAULT_LOW_TRACKED_SATELLITES,
            "time_span": _epoch_time_span(self.epoch_summaries),
            "startup": self._startup_window(),
            "degraded_window_count": degraded_window_count,
            "degraded": degraded,
        }

    @property
    def tracked_counts(self) -> list[int]:
        return [epoch.tracked for epoch in self.epoch_summaries]

    def report(self, source: _SignalInput) -> dict[str, object]:
        valid_epochs = len(self.epoch_summaries)
        epoch_cn0_means_dbhz = _epoch_cn0_means(self.epoch_summaries)
        return {
            "schema_version": SCHEMA_VERSION,
            "status": "ok" if valid_epochs else "no_usable_data",
            "input": {
                "path": str(source.path), "size_bytes": source.size_bytes, "sha256": source.digest.hexdigest(),
            },
            "options": {
                "elevation_mask_deg": self.elevation_mask_deg,
                "low_cn0_threshold_dbhz": self.low_cn0_threshold_dbhz,
                "constellations": list(self.constellations),
            },
            "counts": {
                "lines_total": self.lines_total,
                "gsv_sentences": self.gsv_sentences,
                "checksum_failures": self.checksum_failures,
                "unmapped_talker_gsv": self.unmapped_talker_gsv,
                "filtered_prn_observations": self.filtered_prn_observations,
                "pre_epoch_gsv_sentences": self.pre_epoch_gsv_sentences,
                "valid_epochs": valid_epochs,
                "epoch_time_source": self.epoch_time_source,
            },
            "tracked_satellites": _distribution(self.tracked_counts),
            "overall": {
                "cn0_mean_dbhz": mean(epoch_cn0_means_dbhz) if epoch_cn0_means_dbhz else None,
                "cn0_max_dbhz": self.cn0_max_dbhz,
                "high_cn0_threshold_dbhz": DEFAULT_HIGH_CN0_THRESHOLD_DBHZ,
                "satellites_above_high_cn0": _distribution(self.high_cn0_sat_counts),
            },
            "bands": {band: self.band_cn0[band].band_report() for band in _BANDS},
            "constellations": {
                constellation: self.constellation_cn0[constellation].constellation_report(
                    self.constellation_tracked[constellation]
                )
                for constellation in self.constellations if constellation in self.constellation_tracked
            },
            "windows": self._windows_report(),
            "limitations": list(SIGNAL_LIMITATIONS),
        }


def _selected_constellations(constellations: Sequence[str] | None) -> tuple[str, ...]:
    if constellations is None:
        return VALID_CONSTELLATIONS
    if (
        not isinstance(constellations, Sequence)
        or isinstance(constellations, str)
        or not constellations
        or any(name not in VALID_CONSTELLATIONS for name in constellations)
    ):
        raise SignalInputError(f"constellations must select from {', '.join(VALID_CONSTELLATIONS)}")
    return tuple(name for name in VALID_CONSTELLATIONS if name in constellations)


def analyze_signal(
    path: str | Path,
    *,
    elevation_mask_deg: float = DEFAULT_ELEVATION_MASK_DEG,
    low_cn0_threshold_dbhz: float = DEFAULT_LOW_CN0_THRESHOLD_DBHZ,
    constellations: Sequence[str] | None = None,
) -> dict[str, object]:
    """Summarize tracked satellites and C/N0 from a local NMEA text file.

    GSV observations use the most recent accepted epoch marker. GGA can open
    epochs until the first valid RMC. The report includes startup and degraded
    windows of valid epochs on a UTC axis extended across midnight. Invalid
    options and unreadable inputs raise SignalInputError.
    """
    scan, source = _scan_signal(path, elevation_mask_deg, low_cn0_threshold_dbhz, constellations)
    return scan.report(source)


def collect_signal_series(
    path: str | Path,
    *,
    elevation_mask_deg: float = DEFAULT_ELEVATION_MASK_DEG,
    low_cn0_threshold_dbhz: float = DEFAULT_LOW_CN0_THRESHOLD_DBHZ,
    constellations: Sequence[str] | None = None,
) -> dict[str, object]:
    """Return the GSV summary and aligned series for epochs with tracked satellites."""
    series = _SignalSeries()
    scan, source = _scan_signal(
        path, elevation_mask_deg, low_cn0_threshold_dbhz, constellations, series=series,
    )
    return {
        "summary": scan.report(source),
        "series": {
            "utc_s": series.utc_s,
            "tracked_satellites": scan.tracked_counts,
            "satellites_above_high_cn0": scan.high_cn0_sat_counts,
            "bands": series.bands,
        },
    }


def _scan_signal(
    path: str | Path,
    elevation_mask_deg: float,
    low_cn0_threshold_dbhz: float,
    constellations: Sequence[str] | None,
    *,
    series: _SignalSeries | None = None,
) -> tuple[_SignalScan, _SignalInput]:
    if as_finite_number(elevation_mask_deg) is None or not 0 <= elevation_mask_deg < 90:
        raise SignalInputError("elevation_mask_deg must be finite and in [0, 90)")
    if as_finite_number(low_cn0_threshold_dbhz) is None or low_cn0_threshold_dbhz < 0:
        raise SignalInputError("low_cn0_threshold_dbhz must be finite and nonnegative")
    scan = _SignalScan(
        elevation_mask_deg, low_cn0_threshold_dbhz, _selected_constellations(constellations), series=series,
    )
    source = _SignalInput(path)
    source.scan_into(scan)
    scan.close_epoch()
    return scan, source
