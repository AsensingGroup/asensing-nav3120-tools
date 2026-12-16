"""Tests for positioning mode profiles."""

from __future__ import annotations

import unittest

from fae.modes import VALID_MODES, ModeProfile, get_mode_profile


class ModeProfileTest(unittest.TestCase):
    def test_profiles_expose_description_and_default_threshold(self) -> None:
        self.assertEqual(VALID_MODES, ("rtk", "ppp", "ort"))
        for mode, threshold in (("rtk", 0.5), ("ppp", 1.0), ("ort", 1.0)):
            with self.subTest(mode=mode):
                profile = get_mode_profile(mode)
                self.assertIsInstance(profile, ModeProfile)
                self.assertEqual(profile.mode, mode)
                self.assertTrue(profile.description)
                self.assertEqual(profile.default_error_threshold_m, threshold)

    def test_invalid_mode_is_rejected(self) -> None:
        for mode in ("RTK", "ins", "unknown", ""):
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, "invalid mode"):
                get_mode_profile(mode)


if __name__ == "__main__":
    unittest.main()
