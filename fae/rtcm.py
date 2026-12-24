"""Deterministic RTCM3 frame inventory, station position and observation diagnostics."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from statistics import median

from .common import DEFAULT_GAP_FACTOR, validate_sampling
from .geo import ecef_to_lla
from .limitations import RTCM_LIMITATIONS as LIMITATIONS
from .protocols.rtcm import (
    ARP_UNITS_PER_M,
    CN0_UNITS_PER_DBHZ,
    DAY_MS as DAY_MS,
    GLONASS_MSM_PREFIX,
    MESSAGE_TYPES as MESSAGE_TYPES,
    MSM_CONSTELLATION_PRIORITY,
    MSM_CONSTELLATIONS,
    MSM_SIGNAL_NAMES,
    MSM_TYPES_BY_PREFIX,
    PREAMBLE as PREAMBLE,
    READ_SIZE as READ_SIZE,
    RTCM_4074_MESSAGE_TYPE as RTCM_4074_MESSAGE_TYPE,
    RTCM_4074_SUBTYPE_NAMES,
    RTCM_888_IONO_SUBTYPES as RTCM_888_IONO_SUBTYPES,
    RTCM_888_MESSAGE_TYPE as RTCM_888_MESSAGE_TYPE,
    RTCM_888_NON_B2B_SUBTYPES as RTCM_888_NON_B2B_SUBTYPES,
    RTCM_888_SUBTYPE_NAMES as RTCM_888_SUBTYPE_NAMES,
    WEEK_MS as WEEK_MS,
    RECEIVER_INFO_QUALITY_NAMES,
    Rtcm4074HardwareStatus,
    Rtcm4074ReceiverInfo,
    RtcmFrameCounts,
    crc24q as crc24q,
    decode_msm_epoch,
    decode_rtcm_4074_payload,
    decode_station_arp,
    is_mixed_rtcm_stream as is_mixed_rtcm_stream,
    is_rtcm_888_b2b as is_rtcm_888_b2b,
    msm_cn0_observations,
    msm_satellite_mask,
    rtcm_4074_subtype,
    rtcm_888_subtype as rtcm_888_subtype,
    rtcm_message_category as rtcm_message_category,
    rtcm_message_type,
    rtcm_payloads as rtcm_payloads,
    rtcm_station_id as rtcm_station_id,
    rtcm_stream_role as rtcm_stream_role,
    scan_rtcm_frames,
)
from .stats import percentile

SCHEMA_VERSION = "1.0"
GAP_TOLERANCE_MS = 50
_LOW_CN0_DBHZ = 30.0
_ARP_CHANGE_THRESHOLD_UNITS = 10


@dataclass
class _StationArp:
    first_ecef: tuple[int, int, int] | None = None
    last_ecef: tuple[int, int, int] | None = None
    message_type: int = 0
    station_id: int = 0
    antenna_height: int | None = None
    frame_count: int = 0
    position_changed: bool = False

    def add(self, message_type: int, station_id: int, payload: bytes) -> None:
        decoded = decode_station_arp(message_type, payload)
        if decoded is None:
            return
        ecef, antenna_height = decoded
        if self.first_ecef is None:
            self.first_ecef = ecef
        elif not self.position_changed:
            displacement_squared = sum((last - first) ** 2 for last, first in zip(ecef, self.first_ecef))
            self.position_changed = displacement_squared > _ARP_CHANGE_THRESHOLD_UNITS**2
        self.message_type = message_type
        self.station_id = station_id
        self.last_ecef = ecef
        self.antenna_height = antenna_height
        self.frame_count += 1

    def report(self) -> dict[str, object] | None:
        if self.last_ecef is None:
            return None
        x, y, z = (axis / ARP_UNITS_PER_M for axis in self.last_ecef)
        latitude, longitude, altitude = ecef_to_lla(x, y, z)
        return {
            "message_type": self.message_type,
            "station_id": self.station_id,
            "ecef_m": {"x": round(x, 4), "y": round(y, 4), "z": round(z, 4)},
            "lla": {
                "latitude_deg": round(latitude, 7),
                "longitude_deg": round(longitude, 7),
                "altitude_m": round(altitude, 4),
            },
            "antenna_height_m": (
                round(self.antenna_height / ARP_UNITS_PER_M, 4)
                if self.antenna_height is not None
                else None
            ),
            "frame_count": self.frame_count,
            "position_changed": self.position_changed,
        }


@dataclass
class _EpochTimeline:
    time_scale: str
    rollover_period_ms: int
    timestamps: set[int] = field(default_factory=set)
    origin_ms: int = 0
    latest_ms: int | None = None
    previous_by_type: dict[int, tuple[int, bool]] = field(default_factory=dict)
    previous_ms: int | None = None
    duplicate_epochs: int = 0
    out_of_order_epochs: int = 0
    repeated_same_msg_epochs: int = 0

    def add(self, message_type: int, epoch_ms: int, more_messages: bool) -> None:
        """Collapse adjacent equal timestamps and track arrivals in stream order."""
        latest = self.latest_ms
        if latest is None:
            self.origin_ms = epoch_ms - epoch_ms % self.rollover_period_ms
        else:
            delta = (epoch_ms - latest) % WEEK_MS
            epoch_ms = latest + (delta - WEEK_MS if delta > WEEK_MS // 2 else delta)
        normalized_ms = epoch_ms - self.origin_ms

        if self.previous_by_type.get(message_type) == (normalized_ms, False):
            self.repeated_same_msg_epochs += 1
        self.previous_by_type[message_type] = (normalized_ms, more_messages)

        if normalized_ms == self.previous_ms:
            return
        self.previous_ms = normalized_ms
        if latest is not None and epoch_ms < latest:
            self.out_of_order_epochs += 1
        else:
            self.latest_ms = epoch_ms
        if normalized_ms in self.timestamps:
            self.duplicate_epochs += 1
        else:
            self.timestamps.add(normalized_ms)


def _cn0_report(signal_id: int, samples: Counter[int]) -> dict[str, int | float]:
    total = sum(samples.values())
    lower_rank, upper_rank = (total - 1) // 2, total // 2
    cumulative = weighted_sum = median_sum = low_count = 0
    for value, count in sorted(samples.items()):
        next_cumulative = cumulative + count
        if cumulative <= lower_rank < next_cumulative:
            median_sum += value
        if cumulative <= upper_rank < next_cumulative:
            median_sum += value
        cumulative = next_cumulative
        weighted_sum += value * count
        if value < _LOW_CN0_DBHZ * CN0_UNITS_PER_DBHZ:
            low_count += count
    return {
        "signal_id": signal_id,
        "observation_count": total,
        "cn0_min_dbhz": round(min(samples) / CN0_UNITS_PER_DBHZ, 2),
        "cn0_median_dbhz": round(median_sum / (2 * CN0_UNITS_PER_DBHZ), 2),
        "cn0_mean_dbhz": round(weighted_sum / (total * CN0_UNITS_PER_DBHZ), 2),
        "cn0_max_dbhz": round(max(samples) / CN0_UNITS_PER_DBHZ, 2),
        "low_cn0_ratio_pct": round(100 * low_count / total, 2),
    }


def _msm_coverage_report(
    counts_by_type: Counter[int],
    satellite_counts: dict[int, Counter[int]],
    timelines: dict[int, _EpochTimeline] | None = None,
) -> dict[str, object]:
    coverage = {}
    for prefix in MSM_CONSTELLATION_PRIORITY:
        msm_types = [kind for kind in MSM_TYPES_BY_PREFIX[prefix] if kind in counts_by_type]
        if not msm_types:
            continue
        counts = satellite_counts.get(prefix, Counter())
        frames_with_mask = sum(counts.values())
        satellite_total = sum(satellites * frames for satellites, frames in counts.items())
        coverage[MSM_CONSTELLATIONS[prefix]] = {
            "frame_count": sum(counts_by_type[kind] for kind in msm_types),
            **({"unique_epochs": len(timelines[prefix].timestamps)} if timelines is not None else {}),
            "msm_types": msm_types,
            "max_satellites": max(counts, default=None),
            "mean_satellites": round(satellite_total / frames_with_mask, 2) if frames_with_mask else None,
        }
    return coverage


@dataclass
class _MsmStation:
    counts_by_type: Counter[int] = field(default_factory=Counter)
    satellite_counts: dict[int, Counter[int]] = field(default_factory=lambda: defaultdict(Counter))
    cn0_samples: dict[int, dict[int, Counter[int]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(Counter))
    )

    def add(self, message_type: int, payload: bytes, satellite_count: int | None) -> None:
        self.counts_by_type[message_type] += 1
        if satellite_count is None:
            return
        prefix = message_type // 10
        self.satellite_counts[prefix][satellite_count] += 1
        for signal_id, cn0 in msm_cn0_observations(message_type, payload, satellite_count):
            self.cn0_samples[prefix][signal_id][cn0] += 1

    def report(self, has_station_arp: bool) -> dict[str, object]:
        signals = {}
        for prefix in MSM_CONSTELLATION_PRIORITY:
            names = MSM_SIGNAL_NAMES[prefix]
            for signal_id, samples in sorted(self.cn0_samples.get(prefix, {}).items()):
                signal_name = names.get(signal_id, f"sig{signal_id}")
                signals[f"{MSM_CONSTELLATIONS[prefix]}:{signal_name}"] = _cn0_report(signal_id, samples)
        return {
            "has_station_arp": has_station_arp,
            "frame_count": sum(self.counts_by_type.values()),
            "msm_types": sorted(self.counts_by_type),
            "constellations": _msm_coverage_report(self.counts_by_type, self.satellite_counts),
            "signals": signals,
        }


def _timing_report(
    timelines: dict[int, _EpochTimeline], expected_interval: float | None, gap_factor: float
) -> tuple[dict[str, object], list[dict[str, object]]]:
    timeline = next(
        (timelines[prefix] for prefix in MSM_CONSTELLATION_PRIORITY if timelines[prefix].timestamps),
        timelines[MSM_CONSTELLATION_PRIORITY[0]],
    )
    epochs = sorted(timeline.timestamps)
    interval = expected_interval
    source = "explicit"
    if interval is None:
        differences = (end - start for start, end in zip(epochs, islice(epochs, 1, None)))
        interval = median(differences) / 1000 if len(epochs) > 1 else None
        source = "inferred" if interval is not None else "unavailable"

    gaps = []
    if interval is not None:
        interval_ms = interval * 1000
        threshold = max(interval_ms * gap_factor, interval_ms + GAP_TOLERANCE_MS)
        for start, end in zip(epochs, islice(epochs, 1, None)):
            duration_ms = end - start
            if duration_ms > threshold:
                gaps.append(
                    {
                        "start_ms": start,
                        "end_ms": end,
                        "duration_s": duration_ms / 1000,
                        "missing_epochs_estimate": max(
                            0, round(duration_ms / interval_ms) - 1
                        ),
                    }
                )

    return {
        "time_scale": timeline.time_scale if epochs else "unavailable",
        "unique_epochs": len(epochs),
        "start_ms": epochs[0] if epochs else None,
        "end_ms": epochs[-1] if epochs else None,
        "duration_s": (epochs[-1] - epochs[0]) / 1000 if epochs else 0.0,
        "rollovers": epochs[-1] // timeline.rollover_period_ms if epochs else 0,
        "duplicate_epochs": sum(t.duplicate_epochs for t in timelines.values()),
        "out_of_order_epochs": sum(t.out_of_order_epochs for t in timelines.values()),
        "repeated_same_msg_epochs": sum(t.repeated_same_msg_epochs for t in timelines.values()),
        "interval_s": interval,
        "interval_source": source,
        "gap_threshold_factor": gap_factor,
    }, gaps


_AGC_BAND_NAMES = {0: "L1", 1: "L5", 2: "L2"}
_NOISE_SIGNAL_NAMES = {
    0: "L1", 1: "B1", 2: "R1", 3: "L5", 4: "GPS_L2C", 5: "B2B_E5B", 6: "GLO_R2",
}
_ANTENNA_INTERFERENCE = 0x3


def _p95(values: list[int | float]) -> float | None:
    return percentile(sorted(values), 0.95, digits=4)


def _median(values: list[int | float]) -> float | None:
    return round(median(values), 4) if values else None


def _present(values: Iterable[int | float | None]) -> list[int | float]:
    return [value for value in values if value is not None]


def _value_stats(samples: dict[str, list[int | float]]) -> dict[str, dict[str, object]]:
    return {
        name: {
            "count": len(values),
            "min": min(values),
            "median": round(median(values), 4),
            "max": max(values),
        }
        for name, values in sorted(samples.items())
    }


@dataclass
class _Rtcm4074Summary:
    frame_counts: Counter[int] = field(default_factory=Counter)
    decoded: dict[int, list[object]] = field(default_factory=lambda: defaultdict(list))
    signal_frames: int = 0
    signal_in_use: int = 0
    signal_cn0: list[int] = field(default_factory=list)
    signal_residuals: list[float] = field(default_factory=list)

    def add(self, sub_id: int, payload: bytes) -> None:
        self.frame_counts[sub_id] += 1
        record = decode_rtcm_4074_payload(payload)
        if record is None:
            return
        if sub_id != 0x0FE:
            self.decoded[sub_id].append(record)
            return
        # Signal frames are large, so only their running statistics are kept.
        self.signal_frames += 1
        for satellite in record.satellites:  # type: ignore[attr-defined]
            for frequency in satellite.frequencies:
                self.signal_cn0.append(frequency.cn0_dbhz)
                self.signal_in_use += satellite.in_use
                if frequency.pr_residual_m is not None:
                    self.signal_residuals.append(abs(frequency.pr_residual_m))

    def _receiver_info(self) -> dict[str, object] | None:
        records: list[Rtcm4074ReceiverInfo] = self.decoded.get(0x0FF, [])  # type: ignore[assignment]
        if not records:
            return None
        quality_counts = Counter(
            RECEIVER_INFO_QUALITY_NAMES.get(rec.quality, f"code_{rec.quality}") for rec in records
        )
        fixed = sum(rec.quality == 4 for rec in records)
        return {
            "frame_count": len(records),
            "quality_counts": dict(sorted(quality_counts.items())),
            "fixed_rate_all_percent": round(100 * fixed / len(records), 2),
            "sat_num_median": _median(_present(rec.sat_num for rec in records)),
            "hdop_p95": _p95(_present(rec.hdop for rec in records)),
            "diff_age_p95_s": _p95(_present(rec.diff_age_s for rec in records)),
            "e_acc_p95_m": _p95(_present(rec.e_acc_m for rec in records)),
            "n_acc_p95_m": _p95(_present(rec.n_acc_m for rec in records)),
            "u_acc_p95_m": _p95(_present(rec.u_acc_m for rec in records)),
            "clk_err_median_ns": _median(_present(rec.clk_err_ns for rec in records)),
        }

    def _hardware_status(self) -> dict[str, object] | None:
        records: list[Rtcm4074HardwareStatus] = self.decoded.get(0x0E6, [])  # type: ignore[assignment]
        if not records:
            return None
        agc: dict[str, list[int | float]] = defaultdict(list)
        noise: dict[str, list[int | float]] = defaultdict(list)
        for rec in records:
            for entry in rec.agc:
                agc[_AGC_BAND_NAMES.get(entry.band_id, f"band{entry.band_id}")].append(entry.value_db)
            for sample in rec.noise:
                noise[_NOISE_SIGNAL_NAMES.get(sample.signal_id, f"sig{sample.signal_id}")].append(
                    sample.noise_value
                )
        return {
            "frame_count": len(records),
            "antenna_interference_count": sum(
                rec.antenna_fault == _ANTENNA_INTERFERENCE for rec in records
            ),
            "rtc_fault_count": sum(rec.rtc_fault != 0 for rec in records),
            "pps_fault_count": sum(rec.pps_fault != 0 for rec in records),
            # The IMU nibble reports a working state, unlike the other fault nibbles.
            "imu_working_count": sum(rec.imu_fault != 0 for rec in records),
            "agc_bands_db": _value_stats(agc),
            "noise_signals": _value_stats(noise),
        }

    def _signal_info(self) -> dict[str, object] | None:
        if not self.signal_frames:
            return None
        cn0 = self.signal_cn0
        return {
            "frame_count": self.signal_frames,
            "observation_count": len(cn0),
            "in_use_observation_count": self.signal_in_use,
            "cn0_median_dbhz": _median(cn0),
            "low_cn0_ratio_pct": (
                round(100 * sum(value < _LOW_CN0_DBHZ for value in cn0) / len(cn0), 2) if cn0 else None
            ),
            "pr_residual_p95_m": _p95(self.signal_residuals),
        }

    def _pps_status(self) -> dict[str, object] | None:
        records = self.decoded.get(0x0E4)
        if not records:
            return None
        return {
            "frame_count": len(records),
            "sync_counts": dict(sorted(Counter(str(rec.sync) for rec in records).items())),
            "time_err_abs_p95_ns": _p95([abs(v) for v in _present(r.time_err_ns for r in records)]),
        }

    def _satellite_info(self) -> dict[str, object] | None:
        records = self.decoded.get(0x0E1)
        if not records:
            return None
        satellites = [sat for rec in records for sat in rec.satellites]
        sources = Counter(str(sat.ephemeris_source) for sat in satellites)
        return {
            "frame_count": len(records),
            "sat_record_count": len(satellites),
            "unhealthy_count": sum(sat.health != 0 for sat in satellites),
            "ephemeris_source_counts": dict(sorted(sources.items())),
        }

    def _aid_info(self) -> dict[str, object] | None:
        records = self.decoded.get(0x0E0)
        if not records:
            return None
        return {
            "frame_count": len(records),
            "valid_time_aid_count": sum(rec.time_flag != 0 for rec in records),
            "valid_pos_aid_count": sum(rec.pos_flag != 0 for rec in records),
            "delta_time_p95_ms": _p95(_present(rec.delta_time_ms for rec in records)),
        }

    def report(self) -> dict[str, object] | None:
        if not self.frame_counts:
            return None
        return {
            "subtypes": {
                f"0x{sub_id:03X}": {
                    "name": RTCM_4074_SUBTYPE_NAMES.get(sub_id, "unknown"),
                    "frame_count": self.frame_counts[sub_id],
                    "decoded_count": (
                        self.signal_frames if sub_id == 0x0FE else len(self.decoded.get(sub_id, ()))
                    ),
                }
                for sub_id in sorted(self.frame_counts)
            },
            "receiver_info": self._receiver_info(),
            "hardware_status": self._hardware_status(),
            "signal_info": self._signal_info(),
            "pps_status": self._pps_status(),
            "satellite_info": self._satellite_info(),
            "aid_info": self._aid_info(),
        }


def analyze_rtcm(
    path: Path,
    expected_interval: float | None = None,
    gap_factor: float = DEFAULT_GAP_FACTOR,
) -> dict[str, object]:
    """Analyse a binary RTCM3 file and return the report described by the schema."""
    validate_sampling(expected_interval, gap_factor)

    counts = RtcmFrameCounts()
    arp_station_ids: set[int] = set()
    msm_stations: dict[int, _MsmStation] = defaultdict(_MsmStation)
    counts_by_type: Counter[int] = Counter()
    rtcm_888_subtypes: Counter[int] = Counter()
    rtcm_4074 = _Rtcm4074Summary()
    counts_by_category = dict.fromkeys(MESSAGE_TYPES, 0)
    station_arp = _StationArp()
    satellite_counts: dict[int, Counter[int]] = {
        prefix: Counter() for prefix in MSM_CONSTELLATION_PRIORITY
    }
    timelines = {
        prefix: (
            _EpochTimeline("glonass_tod_ms", DAY_MS)
            if prefix == GLONASS_MSM_PREFIX
            else _EpochTimeline("gnss_tow_ms", WEEK_MS)
        )
        for prefix in MSM_CONSTELLATION_PRIORITY
    }
    with path.open("rb") as stream:
        for payload in scan_rtcm_frames(iter(lambda: stream.read(READ_SIZE), b""), counts):
            message_type = rtcm_message_type(payload)
            if message_type is None:
                continue
            category = rtcm_message_category(message_type, payload)
            counts_by_type[message_type] += 1
            counts_by_category[category] += 1
            if message_type == RTCM_888_MESSAGE_TYPE and (subtype := rtcm_888_subtype(payload)) is not None:
                rtcm_888_subtypes[subtype] += 1
            if message_type == RTCM_4074_MESSAGE_TYPE and (sub_id := rtcm_4074_subtype(payload)) is not None:
                rtcm_4074.add(sub_id, payload)
            station_id = rtcm_station_id(payload)
            if category == "station_arp" and station_id is not None:
                arp_station_ids.add(station_id)
                station_arp.add(message_type, station_id, payload)
            elif category == "msm_obs":
                prefix = message_type // 10
                satellite_mask = msm_satellite_mask(payload)
                satellite_count = satellite_mask.bit_count() if satellite_mask is not None else None
                if satellite_count is not None:
                    satellite_counts[prefix][satellite_count] += 1
                if station_id is not None:
                    msm_stations[station_id].add(message_type, payload, satellite_count)
                epoch = decode_msm_epoch(message_type, payload, satellite_mask)
                if epoch is not None:
                    timelines[prefix].add(message_type, *epoch)

    if counts.valid_frames:
        status = "ok"
    elif counts.crc_failures:
        status = "crc_only_failures"
    else:
        status = "no_rtcm_found"
    timing, gaps = _timing_report(timelines, expected_interval, gap_factor)
    has_station_arp = counts_by_category["station_arp"] > 0
    has_observations = counts_by_category["msm_obs"] + counts_by_category["legacy_obs"] > 0
    station_ids = arp_station_ids | msm_stations.keys()
    return {
        "schema_version": SCHEMA_VERSION,
        "status": status,
        "input": {
            "path": str(path),
            "size_bytes": counts.size_bytes,
            "valid_frames": counts.valid_frames,
            "crc_failures": counts.crc_failures,
            "truncated_frames": counts.truncated_frames,
            "skipped_bytes": counts.skipped_bytes,
            "station_ids": sorted(station_ids),
        },
        "messages": {
            "counts_by_type": {
                str(message_type): counts_by_type[message_type]
                for message_type in sorted(counts_by_type)
            },
            "counts_by_category": counts_by_category,
            "rtcm_888_subtypes": {f"888.{subtype}": count for subtype, count in sorted(rtcm_888_subtypes.items())},
            "rtcm_4074_subtypes": {
                f"4074.0x{sub_id:03X}": count for sub_id, count in sorted(rtcm_4074.frame_counts.items())
            },
            "has_station_arp": has_station_arp,
            "has_observations": has_observations,
            "has_ephemeris": counts_by_category["ephemeris"] > 0,
            "has_ionosphere": (
                any(subtype in RTCM_888_IONO_SUBTYPES for subtype in rtcm_888_subtypes)
                or 0x0FB in rtcm_4074.frame_counts
            ),
            "stream_role": rtcm_stream_role(has_station_arp, has_observations, counts_by_category["ssr"]),
            "mixed_stream_hint": is_mixed_rtcm_stream(arp_station_ids, msm_stations, counts_by_type),
        },
        "timing": timing,
        "gaps": gaps,
        "limitations": list(LIMITATIONS),
        "station_arp": station_arp.report(),
        "msm_constellations": _msm_coverage_report(counts_by_type, satellite_counts, timelines),
        "msm_by_station": {
            str(station_id): msm_stations[station_id].report(station_id in arp_station_ids)
            for station_id in sorted(msm_stations)
        },
        "rtcm_4074": rtcm_4074.report(),
    }
