"""RTCM 4074 extended protocol decoders (eight proprietary subtypes, big-endian)."""

from __future__ import annotations

import struct
from collections.abc import Callable
from dataclasses import dataclass

from .protocol import RTCM_4074_MESSAGE_TYPE, rtcm_message_type

RTCM_4074_SUBTYPE_NAMES = {
    0x0FF: "receiver_info",
    0x0FE: "signal_info",
    0x0FD: "tgd_isc_info",
    0x0FB: "ionosphere_info",
    0x0E6: "hardware_status",
    0x0E4: "pps_status",
    0x0E1: "satellite_info",
    0x0E0: "aid_info",
}

_U16_INVALID = 0xFFFF
_U32_INVALID = 0xFFFFFFFF
_U8_INVALID = 0xFF
_S32_INVALID = -(1 << 31)
_S64_INVALID = -(1 << 63)
_TGD_ISC_BITS_PER_SATELLITE = 89
_TGD_ISC_INVALID = -32768
_TOE_SCALE_BY_SYSTEM = {1: 16, 5: 16, 4: 8, 3: 60}


def rtcm_4074_subtype(payload: bytes) -> int | None:
    """Read the 12-bit sub ID of an RTCM 4074 payload with a complete header."""
    if len(payload) < 3 or rtcm_message_type(payload) != RTCM_4074_MESSAGE_TYPE:
        return None
    return ((payload[1] & 0x0F) << 8) | payload[2]


def _body(payload: bytes, sub_id: int, minimum: int) -> bytes | None:
    if rtcm_4074_subtype(payload) != sub_id or len(payload) - 3 < minimum:
        return None
    return payload[3:]


def _opt(value: int, invalid: int, scale: float | None = None) -> int | float | None:
    if value == invalid:
        return None
    return value if scale is None else value * scale


@dataclass(frozen=True)
class Rtcm4074ReceiverInfo:
    """Sub ID 0x0FF receiver navigation solution."""

    version: int
    week: int | None
    tow_ms: int | None
    sat_num: int | None
    lon_deg: float | None
    lat_deg: float | None
    hae_m: float | None
    hmsl_m: float | None
    ecef_x_m: float | None
    ecef_y_m: float | None
    ecef_z_m: float | None
    quality: int
    vel_e_mps: float | None
    vel_n_mps: float | None
    vel_u_mps: float | None
    speed_mps: float | None
    heading_deg: float | None
    hdop: float | None
    vdop: float | None
    pdop: float | None
    gdop: float | None
    tdop: float | None
    e_acc_m: float | None
    n_acc_m: float | None
    u_acc_m: float | None
    t_acc_ns: int | None
    x_acc_m: float | None
    y_acc_m: float | None
    z_acc_m: float | None
    vel_e_acc_mps: float | None
    vel_n_acc_mps: float | None
    vel_u_acc_mps: float | None
    clk_err_ns: int | None
    clk_drift_hz: float | None
    utc_year: int | None
    utc_month: int | None
    utc_day: int | None
    utc_hour: int | None
    utc_minute: int | None
    utc_ms: int | None
    station_id: int | None
    diff_age_s: int | None
    heading_acc_deg: float | None


_RECEIVER_INFO = struct.Struct(">BHIBqqiiqqqBiiiiH5H10IiiHBBBBHHBH")
RECEIVER_INFO_QUALITY_NAMES = {
    0: "invalid", 1: "single", 2: "dgps", 4: "rtk_fixed", 5: "rtk_float", 6: "dead_reckoning",
}


def decode_rtcm_4074_receiver_info(payload: bytes) -> Rtcm4074ReceiverInfo | None:
    """Decode sub ID 0x0FF; sentinel values become None."""
    body = _body(payload, 0x0FF, 160)
    if body is None:
        return None
    v = _RECEIVER_INFO.unpack_from(body)
    return Rtcm4074ReceiverInfo(
        version=v[0],
        week=_opt(v[1], _U16_INVALID),
        tow_ms=_opt(v[2], _U32_INVALID),
        sat_num=_opt(v[3], _U8_INVALID),
        lon_deg=_opt(v[4], _S64_INVALID, 2**-32),
        lat_deg=_opt(v[5], _S64_INVALID, 2**-32),
        hae_m=_opt(v[6], _S32_INVALID, 1e-3),
        hmsl_m=_opt(v[7], _S32_INVALID, 1e-3),
        ecef_x_m=_opt(v[8], _S64_INVALID, 1e-3),
        ecef_y_m=_opt(v[9], _S64_INVALID, 1e-3),
        ecef_z_m=_opt(v[10], _S64_INVALID, 1e-3),
        quality=v[11],
        vel_e_mps=_opt(v[12], _S32_INVALID, 1e-3),
        vel_n_mps=_opt(v[13], _S32_INVALID, 1e-3),
        vel_u_mps=_opt(v[14], _S32_INVALID, 1e-3),
        speed_mps=_opt(v[15], _S32_INVALID, 1e-3),
        heading_deg=_opt(v[16], _U16_INVALID, 1e-2),
        hdop=_opt(v[17], _U16_INVALID, 1e-2),
        vdop=_opt(v[18], _U16_INVALID, 1e-2),
        pdop=_opt(v[19], _U16_INVALID, 1e-2),
        gdop=_opt(v[20], _U16_INVALID, 1e-2),
        tdop=_opt(v[21], _U16_INVALID, 1e-2),
        e_acc_m=_opt(v[22], _U32_INVALID, 1e-3),
        n_acc_m=_opt(v[23], _U32_INVALID, 1e-3),
        u_acc_m=_opt(v[24], _U32_INVALID, 1e-3),
        t_acc_ns=_opt(v[25], _U32_INVALID),
        x_acc_m=_opt(v[26], _U32_INVALID, 1e-3),
        y_acc_m=_opt(v[27], _U32_INVALID, 1e-3),
        z_acc_m=_opt(v[28], _U32_INVALID, 1e-3),
        vel_e_acc_mps=_opt(v[29], _U32_INVALID, 1e-3),
        vel_n_acc_mps=_opt(v[30], _U32_INVALID, 1e-3),
        vel_u_acc_mps=_opt(v[31], _U32_INVALID, 1e-3),
        clk_err_ns=_opt(v[32], _S32_INVALID),
        clk_drift_hz=_opt(v[33], _S32_INVALID, 1e-1),
        utc_year=_opt(v[34], _U16_INVALID),
        utc_month=_opt(v[35], _U8_INVALID),
        utc_day=_opt(v[36], _U8_INVALID),
        utc_hour=_opt(v[37], _U8_INVALID),
        utc_minute=_opt(v[38], _U8_INVALID),
        utc_ms=_opt(v[39], _U16_INVALID),
        station_id=_opt(v[40], _U16_INVALID),
        diff_age_s=_opt(v[41], _U8_INVALID),
        heading_acc_deg=_opt(v[42], _U16_INVALID, 1e-2),
    )


@dataclass(frozen=True)
class Rtcm4074SignalFrequency:
    """One tracked frequency of a satellite in sub ID 0x0FE."""

    freq_id: int
    cn0_dbhz: int
    pr_residual_m: float | None
    dp_residual_hz: float | None


@dataclass(frozen=True)
class Rtcm4074SignalSatellite:
    """One satellite with its tracked frequencies in sub ID 0x0FE."""

    prn: int
    system: int
    el_deg: float | None
    az_deg: float | None
    in_use: bool
    frequencies: tuple[Rtcm4074SignalFrequency, ...]


@dataclass(frozen=True)
class Rtcm4074SignalInfo:
    """Sub ID 0x0FE per-satellite signal quality."""

    version: int
    week: int | None
    tow_ms: int | None
    satellites: tuple[Rtcm4074SignalSatellite, ...]


_SIGNAL_HEADER = struct.Struct(">BHII")
_SIGNAL_SATELLITE = struct.Struct(">BBHHBB")
_SIGNAL_FREQUENCY = struct.Struct(">BBHH")


def decode_rtcm_4074_signal_info(payload: bytes) -> Rtcm4074SignalInfo | None:
    """Decode sub ID 0x0FE; None when any declared satellite or frequency is truncated."""
    body = _body(payload, 0x0FE, _SIGNAL_HEADER.size)
    if body is None:
        return None
    version, week, tow_ms, sat_num = _SIGNAL_HEADER.unpack_from(body)
    offset = _SIGNAL_HEADER.size
    satellites = []
    for _ in range(sat_num):
        if len(body) - offset < _SIGNAL_SATELLITE.size:
            return None
        prn, system, el, az, in_use, freq_num = _SIGNAL_SATELLITE.unpack_from(body, offset)
        offset += _SIGNAL_SATELLITE.size
        if len(body) - offset < freq_num * _SIGNAL_FREQUENCY.size:
            return None
        frequencies = []
        for _ in range(freq_num):
            freq_id, cn0, pr, dp = _SIGNAL_FREQUENCY.unpack_from(body, offset)
            offset += _SIGNAL_FREQUENCY.size
            frequencies.append(
                Rtcm4074SignalFrequency(
                    freq_id, cn0, _opt(pr, _U16_INVALID, 0.1), _opt(dp, _U16_INVALID, 0.1)
                )
            )
        satellites.append(
            Rtcm4074SignalSatellite(
                prn, system, _opt(el, _U16_INVALID, 0.1), _opt(az, _U16_INVALID, 0.1),
                bool(in_use), tuple(frequencies),
            )
        )
    return Rtcm4074SignalInfo(
        version, _opt(week, _U16_INVALID), _opt(tow_ms, _U32_INVALID), tuple(satellites)
    )


class _BitReader:
    def __init__(self, data: bytes) -> None:
        self._value = int.from_bytes(data, "big")
        self.total_bits = len(data) * 8
        self.position = 0

    def unsigned(self, width: int) -> int:
        self.position += width
        return (self._value >> (self.total_bits - self.position)) & ((1 << width) - 1)

    def signed(self, width: int) -> int:
        value = self.unsigned(width)
        return value - (1 << width) if value >> (width - 1) else value


@dataclass(frozen=True)
class Rtcm4074TgdIscSatellite:
    """Group delay and inter-signal correction terms for one satellite."""

    svid: int
    toe_s: int
    tgd1_s: float | int | None
    isc1_s: float | int | None
    tgd2_s: float | int | None
    isc2_s: float | int | None


@dataclass(frozen=True)
class Rtcm4074TgdIscInfo:
    """Sub ID 0x0FD TGD/ISC terms for one constellation."""

    system: int
    satellites: tuple[Rtcm4074TgdIscSatellite, ...]


# Per-system scale for (tgd1, isc1, tgd2, isc2); None marks fields without a defined scale.
_TGD_ISC_SCALES = {
    1: (2**-31, 2**-35, 2**-35, 2**-35),
    5: (2**-31, 2**-35, 2**-35, 2**-35),
    4: (1e-10, None, 2**-34, 2**-34),
    3: (2**-32, None, 2**-32, None),
}


def decode_rtcm_4074_tgd_isc_info(payload: bytes) -> Rtcm4074TgdIscInfo | None:
    """Decode sub ID 0x0FD bit-packed TGD/ISC records."""
    body = _body(payload, 0x0FD, 2)
    if body is None:
        return None
    reader = _BitReader(body)
    system, sat_num = reader.unsigned(8), reader.unsigned(8)
    if reader.total_bits < 16 + sat_num * _TGD_ISC_BITS_PER_SATELLITE:
        return None
    scales = _TGD_ISC_SCALES.get(system)
    toe_scale = _TOE_SCALE_BY_SYSTEM.get(system, 1)
    satellites = []
    for _ in range(sat_num):
        svid, toe_raw = reader.unsigned(8), reader.unsigned(17)
        terms = []
        for index in range(4):
            raw = reader.signed(16)
            if raw == _TGD_ISC_INVALID:
                terms.append(None)
            elif scales is None:
                terms.append(raw)
            else:
                scale = scales[index]
                terms.append(None if scale is None else raw * scale)
        satellites.append(Rtcm4074TgdIscSatellite(svid, toe_raw * toe_scale, *terms))
    return Rtcm4074TgdIscInfo(system, tuple(satellites))


@dataclass(frozen=True)
class Rtcm4074IonosphereInfo:
    """Sub ID 0x0FB Klobuchar-style ionosphere coefficients."""

    system: int
    alpha: tuple[float, float, float, float]
    beta: tuple[float, float, float, float]


_IONOSPHERE = struct.Struct(">B8b")
_ALPHA_SCALES = (2**-30, 2**-27, 2**-24, 2**-24)
_BETA_SCALES = (2**11, 2**14, 2**16, 2**16)


def decode_rtcm_4074_ionosphere_info(payload: bytes) -> Rtcm4074IonosphereInfo | None:
    """Decode sub ID 0x0FB (system 0=GPS, 1=BDS)."""
    body = _body(payload, 0x0FB, _IONOSPHERE.size)
    if body is None:
        return None
    system, *raw = _IONOSPHERE.unpack_from(body)
    alpha = tuple(value * scale for value, scale in zip(raw[:4], _ALPHA_SCALES))
    beta = tuple(value * scale for value, scale in zip(raw[4:], _BETA_SCALES))
    return Rtcm4074IonosphereInfo(system, alpha, beta)  # type: ignore[arg-type]


@dataclass(frozen=True)
class Rtcm4074AgcEntry:
    """Automatic gain control level of one RF band."""

    band_id: int
    value_db: float


@dataclass(frozen=True)
class Rtcm4074NoiseEntry:
    """Noise floor reading of one signal."""

    signal_id: int
    noise_value: int


@dataclass(frozen=True)
class Rtcm4074HardwareStatus:
    """Sub ID 0x0E6 antenna, AGC, noise and module fault status."""

    msg_version: int
    week: int | None
    tow_ms: int | None
    antenna_fault: int
    agc: tuple[Rtcm4074AgcEntry, ...]
    noise: tuple[Rtcm4074NoiseEntry, ...]
    rtc_fault: int
    pps_fault: int
    flash_fault: int
    imu_fault: int


def decode_rtcm_4074_hardware_status(payload: bytes) -> Rtcm4074HardwareStatus | None:
    """Decode sub ID 0x0E6 bit-packed hardware status."""
    body = _body(payload, 0x0E6, 9)
    if body is None:
        return None
    reader = _BitReader(body)
    version, week, tow_ms = reader.unsigned(8), reader.unsigned(16), reader.unsigned(32)
    antenna_fault, agc_cnt = reader.unsigned(8), reader.unsigned(8)
    if reader.total_bits < 96 + 16 * agc_cnt:
        return None
    agc = tuple(
        Rtcm4074AgcEntry(reader.unsigned(8), reader.unsigned(8) * 0.6) for _ in range(agc_cnt)
    )
    noise_cnt = reader.unsigned(8)
    if reader.total_bits < 96 + 16 * agc_cnt + 24 * noise_cnt:
        return None
    noise = tuple(
        Rtcm4074NoiseEntry(reader.unsigned(8), reader.unsigned(16)) for _ in range(noise_cnt)
    )
    faults = [reader.unsigned(4) for _ in range(4)]
    return Rtcm4074HardwareStatus(
        version, _opt(week, _U16_INVALID), _opt(tow_ms, _U32_INVALID),
        antenna_fault, agc, noise, *faults,
    )


@dataclass(frozen=True)
class Rtcm4074PpsStatus:
    """Sub ID 0x0E4 PPS output configuration and timing error."""

    pps_enabled: bool
    mode: int
    sync: int
    period_us: int
    width_us: int
    polarity: int
    delay_ns: int
    time_ref: int | None
    week: int | None
    tow_ms: int | None
    tow_sub_ms: int | None
    time_err_ns: int | None


_PPS_STATUS = struct.Struct(">BBBIIBiBHIIi")


def decode_rtcm_4074_pps_status(payload: bytes) -> Rtcm4074PpsStatus | None:
    """Decode sub ID 0x0E4."""
    body = _body(payload, 0x0E4, 31)
    if body is None:
        return None
    v = _PPS_STATUS.unpack_from(body)
    return Rtcm4074PpsStatus(
        bool(v[0]), v[1], v[2], v[3], v[4], v[5], v[6],
        _opt(v[7], _U8_INVALID), _opt(v[8], _U16_INVALID), _opt(v[9], _U32_INVALID),
        _opt(v[10], _U32_INVALID), _opt(v[11], _S32_INVALID),
    )


@dataclass(frozen=True)
class Rtcm4074SatelliteRecord:
    """One satellite entry of sub ID 0x0E1."""

    prn: int
    system: int
    el_deg: float | None
    az_deg: float | None
    in_use: bool
    health: int
    ephemeris_status: int
    ephemeris_source: int


@dataclass(frozen=True)
class Rtcm4074SatelliteInfo:
    """Sub ID 0x0E1 satellite status list."""

    version: int
    week: int | None
    tow_ms: int | None
    satellites: tuple[Rtcm4074SatelliteRecord, ...]


_SATELLITE_HEADER = struct.Struct(">BHIBH")
_SATELLITE_RECORD = struct.Struct(">BBHHHH")


def decode_rtcm_4074_satellite_info(payload: bytes) -> Rtcm4074SatelliteInfo | None:
    """Decode sub ID 0x0E1; None when the declared satellite list is truncated."""
    body = _body(payload, 0x0E1, _SATELLITE_HEADER.size)
    if body is None:
        return None
    version, week, tow_ms, sat_num, _ = _SATELLITE_HEADER.unpack_from(body)
    if len(body) < _SATELLITE_HEADER.size + sat_num * _SATELLITE_RECORD.size:
        return None
    satellites = []
    for index in range(sat_num):
        prn, system, el, az, flags, _ = _SATELLITE_RECORD.unpack_from(
            body, _SATELLITE_HEADER.size + index * _SATELLITE_RECORD.size
        )
        satellites.append(
            Rtcm4074SatelliteRecord(
                prn, system, _opt(el, _U16_INVALID, 0.1), _opt(az, _U16_INVALID, 0.1),
                bool(flags & 1), (flags >> 1) & 3, (flags >> 3) & 3, (flags >> 5) & 3,
            )
        )
    return Rtcm4074SatelliteInfo(
        version, _opt(week, _U16_INVALID), _opt(tow_ms, _U32_INVALID), tuple(satellites)
    )


@dataclass(frozen=True)
class Rtcm4074AidInfo:
    """Sub ID 0x0E0 time and position aiding status."""

    version: int
    week: int | None
    tow_ms: int | None
    time_flag: int
    aid_week: int | None
    aid_tow_ms: int | None
    delta_time_ms: int | None
    pos_flag: int
    aid_lon_deg: float | None
    aid_lat_deg: float | None
    aid_hae_m: float | None


_AID_INFO = struct.Struct(">BHIBHIHBqqi")


def decode_rtcm_4074_aid_info(payload: bytes) -> Rtcm4074AidInfo | None:
    """Decode sub ID 0x0E0."""
    body = _body(payload, 0x0E0, 37)
    if body is None:
        return None
    v = _AID_INFO.unpack_from(body)
    return Rtcm4074AidInfo(
        v[0], _opt(v[1], _U16_INVALID), _opt(v[2], _U32_INVALID), v[3],
        _opt(v[4], _U16_INVALID), _opt(v[5], _U32_INVALID), _opt(v[6], _U16_INVALID), v[7],
        _opt(v[8], _S64_INVALID, 2**-32), _opt(v[9], _S64_INVALID, 2**-32),
        _opt(v[10], _S32_INVALID, 1e-3),
    )


_DECODERS: dict[int, Callable[[bytes], object | None]] = {
    0x0FF: decode_rtcm_4074_receiver_info,
    0x0FE: decode_rtcm_4074_signal_info,
    0x0FD: decode_rtcm_4074_tgd_isc_info,
    0x0FB: decode_rtcm_4074_ionosphere_info,
    0x0E6: decode_rtcm_4074_hardware_status,
    0x0E4: decode_rtcm_4074_pps_status,
    0x0E1: decode_rtcm_4074_satellite_info,
    0x0E0: decode_rtcm_4074_aid_info,
}


def decode_rtcm_4074_payload(payload: bytes) -> object | None:
    """Decode a payload by its sub ID; None for other messages, unknown sub IDs or bad payloads."""
    sub_id = rtcm_4074_subtype(payload)
    decoder = _DECODERS.get(sub_id) if sub_id is not None else None
    return decoder(payload) if decoder is not None else None
