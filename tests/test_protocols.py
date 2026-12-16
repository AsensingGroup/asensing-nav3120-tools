"""Tests for the RTCM3 frame specification."""

import unittest

from fae.protocols import RTCM_SPEC, ProtocolSpec
from tests.test_rtcm import corrupt_crc, frame, message


class RtcmSpecTest(unittest.TestCase):
    def test_spec_identifies_rtcm3_framing(self) -> None:
        self.assertIsInstance(RTCM_SPEC, ProtocolSpec)
        self.assertEqual((RTCM_SPEC.name, RTCM_SPEC.sync), ("rtcm3", b"\xd3"))

    def test_complete_frame_returns_end_and_message_type(self) -> None:
        encoded = frame(message(1005))
        self.assertEqual(RTCM_SPEC.read_frame(b"xx" + encoded, 2), (2 + len(encoded), 1005))

    def test_truncated_frame_requests_more_bytes(self) -> None:
        encoded = frame(message(1077))
        self.assertEqual(RTCM_SPEC.read_frame(encoded[:2], 0), (3, 0))
        self.assertEqual(RTCM_SPEC.read_frame(encoded[:-1], 0), (len(encoded), 0))

    def test_invalid_candidates_are_rejected(self) -> None:
        for name, data in (
            ("bad_crc", corrupt_crc(frame(message(1005)))),
            ("reserved_bits", frame(message(1005), reserved_bits=1)),
        ):
            with self.subTest(name=name):
                self.assertIsNone(RTCM_SPEC.read_frame(data, 0))

    def test_payload_shorter_than_message_type_has_type_zero(self) -> None:
        encoded = frame(b"\x01")
        self.assertEqual(RTCM_SPEC.read_frame(encoded, 0), (len(encoded), 0))


if __name__ == "__main__":
    unittest.main()
