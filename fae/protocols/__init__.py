"""Binary protocol framing specifications."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from .rtcm import PREAMBLE, crc24q

__all__ = ["RTCM_SPEC", "ProtocolSpec"]


@dataclass(frozen=True)
class ProtocolSpec:
    """Read candidate frame ends and message IDs at offsets matching sync.

    An end beyond the buffer requests more bytes; None rejects the candidate.
    """

    name: str
    sync: bytes
    read_frame: Callable[[bytes, int], tuple[int, int] | None]


def _rtcm_frame(buffer: bytes, start: int) -> tuple[int, int] | None:
    """Read an RTCM3 candidate and return its end and 12-bit message type."""
    if start + 3 > len(buffer):
        return start + 3, 0
    if buffer[start + 1] & 0xFC:
        return None
    payload_end = start + 3 + (((buffer[start + 1] & 0x03) << 8) | buffer[start + 2])
    end = payload_end + 3
    if end > len(buffer):
        return end, 0
    if crc24q(buffer[start:payload_end]) != int.from_bytes(buffer[payload_end:end], "big"):
        return None
    payload = buffer[start + 3 : payload_end]
    return end, ((payload[0] << 4) | (payload[1] >> 4)) if len(payload) >= 2 else 0


RTCM_SPEC = ProtocolSpec("rtcm3", PREAMBLE, _rtcm_frame)
