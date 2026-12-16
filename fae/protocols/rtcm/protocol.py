"""RTCM3 framing, CRC-24Q checksum, message classification, and bitfield decoders."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass

DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
PREAMBLE = b"\xd3"
READ_SIZE = 64 * 1024
RTCM_888_MESSAGE_TYPE = 888
RTCM_4074_MESSAGE_TYPE = 4074
GLONASS_MSM_PREFIX = 108

# GPS, BDS, Galileo, QZSS, SBAS, NavIC, GLONASS.
MSM_CONSTELLATION_PRIORITY = (107, 112, 109, 111, 110, 113, GLONASS_MSM_PREFIX)
MSM_CONSTELLATIONS = {
    107: "GPS",
    GLONASS_MSM_PREFIX: "GLONASS",
    109: "Galileo",
    110: "SBAS",
    111: "QZSS",
    112: "BDS",
    113: "NavIC",
}
MSM_TYPES_BY_PREFIX = {
    prefix: range(prefix * 10 + 1, prefix * 10 + 8) for prefix in MSM_CONSTELLATION_PRIORITY
}
_MSM_HEADER_BITS = 169
# MSM5-MSM7 CNR layouts: bits per satellite, bits per active cell, CNR offset per cell, CNR width.
# MSM4 is treated as base/VRS correction data and excluded from C/N0 statistics.
_MSM_CNR_LAYOUT = {
    5: (36, 63, 15 + 22 + 4 + 1, 6),
    6: (18, 65, 20 + 24 + 10 + 1, 10),
    7: (36, 80, 20 + 24 + 10 + 1, 10),
}
CN0_UNITS_PER_DBHZ = 16
MSM_SIGNAL_NAMES = {
    107: {
        2: "L1_CA", 3: "L1P", 4: "L1W", 8: "L2_CA", 9: "L2P", 10: "L2W",
        15: "L2S", 16: "L2L", 17: "L2X", 22: "L5I", 23: "L5Q", 24: "L5X",
        30: "L1S", 31: "L1L", 32: "L1X",
    },
    GLONASS_MSM_PREFIX: {2: "G1_CA", 3: "G1P", 8: "G2_CA", 9: "G2P"},
    109: {
        2: "E1C", 3: "E1A", 4: "E1B", 5: "E1X", 6: "E1Z",
        8: "E6C", 9: "E6A", 10: "E6B", 11: "E6X", 12: "E6Z",
        14: "E5bI", 15: "E5bQ", 16: "E5bX", 18: "E5abI", 19: "E5abQ", 20: "E5abX",
        22: "E5aI", 23: "E5aQ", 24: "E5aX",
    },
    110: {2: "L1_CA", 22: "L5I", 23: "L5Q", 24: "L5X"},
    111: {
        2: "L1_CA", 9: "L6S", 10: "L6L", 11: "L6X", 15: "L2S", 16: "L2L", 17: "L2X",
        22: "L5I", 23: "L5Q", 24: "L5X", 30: "L1S", 31: "L1L", 32: "L1X",
    },
    112: {
        2: "B1I", 3: "B1I_2Q", 4: "B1I_2X", 8: "B3I", 9: "B3I_6Q", 10: "B3I_6X",
        14: "B2I", 15: "B2I_7Q", 16: "B2I_7X",
        22: "B2a", 23: "B2a_5P", 24: "B2a_5X", 25: "B2b", 26: "B2b_7P", 27: "B2b_7Z",
        30: "B1C", 31: "B1C_1P", 32: "B1C_1X",
    },
    113: {22: "L5A"},
}
ARP_UNITS_PER_M = 10_000

MESSAGE_TYPES = {
    "station_arp": (1005, 1006),
    "station_antenna": (1007, 1008, 1033),
    "msm_obs": tuple(
        message_type for message_types in MSM_TYPES_BY_PREFIX.values() for message_type in message_types
    ),
    "legacy_obs": (*range(1001, 1005), *range(1009, 1013)),
    "ephemeris": (1019, 1020, 1042, 1043, 1044, 1045, 1046),
    "ssr": (RTCM_888_MESSAGE_TYPE, *range(1057, 1069), *range(1240, 1271), 4001),
    "other": (),
}
RTCM_888_SUBTYPE_NAMES = {
    11: "ionosphere",
    12: "utc",
    13: "sbas_iono_grid",
    14: "ppp_b2b",
    15: "bds_cnav_ephemeris",
}
RTCM_888_IONO_SUBTYPES = (11, 13, 14)
RTCM_888_NON_B2B_SUBTYPES = (11, 12, 13, 15)
CATEGORY_BY_TYPE = {
    message_type: category
    for category, message_types in MESSAGE_TYPES.items()
    for message_type in message_types
}


def _crc24q_table() -> tuple[int, ...]:
    table = []
    for byte in range(256):
        crc = byte << 16
        for _ in range(8):
            crc <<= 1
            if crc & 0x1000000:
                crc ^= 0x1864CFB
        table.append(crc & 0xFFFFFF)
    return tuple(table)


_CRC24Q_TABLE = _crc24q_table()


def crc24q(data: bytes) -> int:
    """Compute the 24-bit RTCM3 CRC-24Q checksum."""
    crc = 0
    for value in data:
        crc = ((crc & 0xFFFF) << 8) ^ _CRC24Q_TABLE[(crc >> 16) ^ value]
    return crc


@dataclass
class RtcmFrameCounts:
    size_bytes: int = 0
    valid_frames: int = 0
    crc_failures: int = 0
    truncated_frames: int = 0
    skipped_bytes: int = 0


def scan_rtcm_frames(chunks: Iterable[bytes], counts: RtcmFrameCounts) -> Iterator[bytes]:
    """Yield CRC-valid payloads; rejected candidates advance by one byte."""
    incoming = iter(chunks)
    buffer = b""
    while True:
        chunk = next(incoming, b"")
        counts.size_bytes += len(chunk)
        buffer += chunk
        offset = 0
        while offset < len(buffer):
            start = buffer.find(PREAMBLE, offset)
            if start < 0:
                start = len(buffer)
            counts.skipped_bytes += start - offset
            offset = start
            remaining = len(buffer) - start
            if not remaining:
                break
            if remaining >= 2 and buffer[start + 1] & 0xFC:
                counts.skipped_bytes += 1
                offset += 1
                continue
            header_end = start + 3
            payload_end = header_end
            if header_end <= len(buffer):
                payload_end += (buffer[start + 1] << 8) | buffer[start + 2]
            frame_end = payload_end + 3
            if frame_end > len(buffer):
                if chunk:
                    break
                counts.truncated_frames += 1
            elif crc24q(buffer[start:payload_end]) == int.from_bytes(
                buffer[payload_end:frame_end], "big"
            ):
                counts.valid_frames += 1
                yield buffer[header_end:payload_end]
                offset = frame_end
                continue
            else:
                counts.crc_failures += 1
            counts.skipped_bytes += 1
            offset += 1
        if not chunk:
            return
        buffer = buffer[offset:]


def rtcm_payloads(chunks: Iterable[bytes]) -> Iterator[bytes]:
    """Yield CRC-valid RTCM3 payloads from consecutive non-empty chunks."""
    return scan_rtcm_frames(chunks, RtcmFrameCounts())


def rtcm_message_type(payload: bytes) -> int | None:
    """Read the 12-bit RTCM3 message type from a payload."""
    if len(payload) < 2:
        return None
    return (payload[0] << 4) | (payload[1] >> 4)


def rtcm_888_subtype(payload: bytes) -> int | None:
    """Read the six subtype bits from an RTCM 888 payload with a complete header."""
    if len(payload) < 3:
        return None
    return ((payload[1] & 0x0F) << 2) | (payload[2] >> 6)


def rtcm_message_category(message_type: int, payload: bytes) -> str:
    """Classify a payload by message type and, for RTCM 888, by subtype."""
    if message_type != RTCM_888_MESSAGE_TYPE:
        return CATEGORY_BY_TYPE.get(message_type, "other")
    subtype = rtcm_888_subtype(payload)
    if subtype == 15:
        return "ephemeris"
    return "other" if subtype in RTCM_888_NON_B2B_SUBTYPES else "ssr"


def is_rtcm_888_b2b(payload: bytes) -> bool:
    """Classify RTCM 888 as B2b unless its subtype identifies non-B2b content."""
    return rtcm_888_subtype(payload) not in RTCM_888_NON_B2B_SUBTYPES


def rtcm_station_id(payload: bytes) -> int | None:
    """Read the 12-bit reference station ID from a station ARP or MSM payload."""
    if len(payload) < 3:
        return None
    return ((payload[1] & 0x0F) << 8) | payload[2]


def is_mixed_rtcm_stream(
    arp_station_ids: Iterable[int],
    msm_station_ids: Iterable[int],
    counts_by_type: Mapping[int, int],
) -> bool:
    """Return whether ARP/MSM station ownership or MSM4+MSM7 coexistence indicates a mixed stream."""
    arp_ids = set(arp_station_ids)
    msm_ids = set(msm_station_ids)
    msm_formats = {kind % 10 for kind in MESSAGE_TYPES["msm_obs"] if counts_by_type.get(kind, 0) > 0}
    return bool(arp_ids and (msm_ids - arp_ids)) or {4, 7} <= msm_formats


def rtcm_stream_role(has_station_arp: bool, has_observations: bool, ssr_count: int) -> str:
    """Classify a stream by the highest-priority RTCM message evidence."""
    if has_station_arp:
        return "base_correction"
    if has_observations:
        return "rover_or_mixed"
    if ssr_count:
        return "ssr_only"
    return "unknown"


def _signed_38(bits: int) -> int:
    sign_bit = 1 << 37
    return (bits & (sign_bit - 1)) - (bits & sign_bit)


def _unsigned_bits(payload: bytes, start: int, width: int) -> int:
    end = start + width
    end_byte = (end + 7) // 8
    return (int.from_bytes(payload[start // 8 : end_byte], "big") >> (-end % 8)) & ((1 << width) - 1)


def decode_station_arp(
    message_type: int, payload: bytes,
) -> tuple[tuple[int, int, int], int | None] | None:
    """Decode RTCM 1005/1006 ARP ECEF coordinates (0.1 mm units) and optional antenna height."""
    has_height = message_type == 1006
    if len(payload) < (21 if has_height else 19):
        return None
    # ECEF fields occupy bits 34-71, 74-111 and 114-151.
    bits = int.from_bytes(payload[:19], "big")
    ecef = (_signed_38(bits >> 80), _signed_38(bits >> 40), _signed_38(bits))
    antenna_height = int.from_bytes(payload[19:21], "big") if has_height else None
    return ecef, antenna_height


def msm_satellite_mask(payload: bytes) -> int | None:
    """Read the 64-bit MSM satellite mask."""
    if len(payload) < 18:
        return None
    return _unsigned_bits(payload, 73, 64)


def decode_msm_epoch(
    message_type: int, payload: bytes, satellite_mask: int | None,
) -> tuple[int, bool] | None:
    """Decode MSM epoch milliseconds and multiple-message flag, or None if invalid."""
    if len(payload) < 7:
        return None
    epoch_field = int.from_bytes(payload[3:7], "big")
    raw_epoch = epoch_field >> 2
    if raw_epoch == 0 and satellite_mask == 0:
        return None
    more_messages = bool(epoch_field & 0b10)
    if message_type // 10 == GLONASS_MSM_PREFIX:
        day, tod_ms = divmod(raw_epoch, 1 << 27)
        if day < 7 and tod_ms < DAY_MS:
            return day * DAY_MS + tod_ms, more_messages
        return None
    if raw_epoch < WEEK_MS:
        return raw_epoch, more_messages
    return None


def msm_cn0_observations(
    message_type: int, payload: bytes, satellite_count: int,
) -> Iterator[tuple[int, int]]:
    """Yield (signal_id, cn0_units) pairs in 1/16 dB-Hz units from MSM5-MSM7 payloads."""
    layout = _MSM_CNR_LAYOUT.get(message_type % 10)
    payload_bits = len(payload) * 8
    if layout is None or payload_bits < _MSM_HEADER_BITS:
        return
    satellite_bits, cell_bits, cnr_offset, cnr_width = layout
    signal_mask = _unsigned_bits(payload, 137, 32)
    signal_count = signal_mask.bit_count()
    mask_width = satellite_count * signal_count
    data_start = _MSM_HEADER_BITS + mask_width
    if not mask_width or payload_bits < data_start:
        return
    cell_mask = _unsigned_bits(payload, _MSM_HEADER_BITS, mask_width)
    cell_count = cell_mask.bit_count()
    cell_start = data_start + satellite_count * satellite_bits
    expected_bits = cell_start + cell_count * cell_bits
    if not 0 <= payload_bits - expected_bits < 8 or not cell_count:
        return

    signal_ids = [signal_id for signal_id in range(1, 33) if signal_mask & (1 << (32 - signal_id))]
    cnr = _unsigned_bits(payload, cell_start + cnr_offset * cell_count, cnr_width * cell_count)
    cnr_mask = (1 << cnr_width) - 1
    scale = CN0_UNITS_PER_DBHZ if cnr_width == 6 else 1
    # The cell mask is satellite-major and each data field spans the active cells in mask order.
    while cell_mask:
        highest_bit = cell_mask.bit_length() - 1
        cell_pos = mask_width - highest_bit - 1
        cell_mask ^= 1 << highest_bit
        cell_count -= 1
        cnr_raw = (cnr >> (cnr_width * cell_count)) & cnr_mask
        if cnr_raw:
            yield signal_ids[cell_pos % signal_count], cnr_raw * scale
