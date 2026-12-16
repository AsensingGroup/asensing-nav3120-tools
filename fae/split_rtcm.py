"""Split mixed RTCM3 streams into base and rover files."""

from __future__ import annotations

import re
from collections.abc import Iterator
from contextlib import ExitStack, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

from .protocols.rtcm import PREAMBLE, READ_SIZE, crc24q
from .tool_runner import check_input_collision

SCHEMA_VERSION = "1.0"
VALID_SPLIT_MODES = ("auto", "msm4")
MSM4_BASE_TYPES = frozenset({1005, 1006, 1007, 1008, 1033, 1230, 1074, 1084, 1094, 1104, 1114, 1124})

_RTCM_MARKER = re.compile(PREAMBLE)
_OUTPUT_ROLES = ("base", "rover")


class SplitRtcmError(ValueError):
    """The requested splitting mode or destination is invalid."""


class _IncompletePacket(Exception):
    """A candidate extends past the buffered bytes."""


@dataclass(frozen=True)
class _Packet:
    role: str
    contents: slice
    end: int


@dataclass
class _OutputStream:
    path: Path
    bytes_written: int = 0
    packets: int = 0
    stream: BinaryIO | None = None

    def write(self, resources: ExitStack, contents: bytearray, packets: int) -> None:
        if self.stream is None:
            self.path.unlink(missing_ok=True)
            self.stream = resources.enter_context(self.path.open("xb"))
        self.bytes_written += self.stream.write(contents)
        self.packets += packets

    def report(self) -> dict[str, object]:
        return {
            "path": str(self.path) if self.bytes_written else None,
            "bytes": self.bytes_written,
            "packets": self.packets,
        }


def _msm4_packet(buffer: bytearray, start: int) -> _Packet | None:
    if start + 1 < len(buffer) and buffer[start + 1] & 0xFC:
        return None
    payload_start = start + 3
    if payload_start > len(buffer):
        raise _IncompletePacket
    length = ((buffer[start + 1] & 0x03) << 8) | buffer[start + 2]
    if length < 2:
        return None
    payload_end = payload_start + length
    end = payload_end + 3
    if end > len(buffer):
        raise _IncompletePacket
    if crc24q(bytes(buffer[start:payload_end])) != int.from_bytes(buffer[payload_end:end], "big"):
        return None
    message_type = (buffer[payload_start] << 4) | (buffer[payload_start + 1] >> 4)
    role = "base" if message_type in MSM4_BASE_TYPES else "rover"
    return _Packet(role, slice(start, end), end)


def _scan(source: BinaryIO) -> Iterator[tuple[str, bytearray, int]]:
    """Yield routed byte runs and their packet counts in input order."""
    buffer = bytearray()
    while True:
        chunk = source.read(READ_SIZE)
        buffer.extend(chunk)
        raw_start = search_start = 0
        while match := _RTCM_MARKER.search(buffer, search_start):
            start = match.start()
            try:
                packet = _msm4_packet(buffer, start)
            except _IncompletePacket:
                if chunk:
                    consumed = start
                    break
                packet = None
            if packet is None:
                search_start = start + 1
                continue
            if raw_start < start:
                yield "rover", buffer[raw_start:start], 0
            yield packet.role, buffer[packet.contents], 1
            raw_start = search_start = packet.end
        else:
            consumed = len(buffer)
        if raw_start < consumed:
            yield "rover", buffer[raw_start:consumed], 0
        if not chunk:
            return
        del buffer[:consumed]


def split_rtcm(
    input_path: Path, output_dir: Path, *, prefix: str | None = None, mode: str = "auto",
) -> dict[str, object]:
    """Write nonempty RTCM streams and return their byte and packet counts.

    The two destination names are reserved for this split. Existing files at
    those names are replaced or removed, and none may refer to the input file.
    """
    if mode not in VALID_SPLIT_MODES:
        raise SplitRtcmError(f"invalid split mode: {mode}")

    prefix = input_path.stem if prefix is None else prefix
    output_names = {role: f"{prefix}.{role}" for role in _OUTPUT_ROLES}
    if any(Path(name).name != name or "\x00" in name for name in output_names.values()):
        raise SplitRtcmError("output prefix must be a filename prefix")
    outputs = {role: _OutputStream(output_dir / name) for role, name in output_names.items()}

    detected = "msm4"
    with input_path.open("rb") as source, ExitStack() as resources:
        for output in outputs.values():
            with suppress(FileNotFoundError):
                check_input_collision(output.path, (input_path,), error_type=SplitRtcmError)

        output_dir.mkdir(parents=True, exist_ok=True)
        for role, contents, packets in _scan(source):
            outputs[role].write(resources, contents, packets)
        size_bytes = source.tell()

    for output in outputs.values():
        if not output.bytes_written:
            output.path.unlink(missing_ok=True)

    return {
        "schema_version": SCHEMA_VERSION,
        "status": "ok" if any(output.packets for output in outputs.values()) else "no_split_data",
        "mode_requested": mode,
        "mode_detected": detected,
        "input": {"path": str(input_path), "size_bytes": size_bytes},
        "outputs": {role: output.report() for role, output in outputs.items()},
    }
