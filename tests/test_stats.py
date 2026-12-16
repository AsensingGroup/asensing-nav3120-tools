"""Verify interpolation and timing-band behavior for the shared statistics helpers."""

import unittest
from math import nextafter

from fae.stats import (
    classify_interval_band,
    percentile,
    percentile_percent,
    weighted_percentile,
    weighted_percentile_percent,
)


class PercentileTest(unittest.TestCase):
    def test_empty_and_singleton_samples(self) -> None:
        for calculate, rank in ((percentile, 0.95), (percentile_percent, 95)):
            with self.subTest(calculate=calculate.__name__):
                self.assertIsNone(calculate((), rank, digits=3))
                self.assertEqual(calculate((1.23456,), rank, digits=3), 1.235)

    def test_exact_ranks_do_not_interpolate(self) -> None:
        ordered = (-1e308, 0, 1e308)
        for rank, expected in ((0.0, -1e308), (0.5, 0.0), (1.0, 1e308)):
            with self.subTest(rank=rank):
                self.assertEqual(percentile(ordered, rank), expected)
        self.assertEqual(percentile((-1e308, 1e308), 0.0), -1e308)

    def test_fractional_ranks_and_rounding(self) -> None:
        self.assertEqual(percentile((2, 10.25), 0.25), 4.0625)
        self.assertEqual(percentile((2, 10.25), 0.25, digits=2), 4.06)
        self.assertEqual(percentile_percent((2, 10.25), 25), 4.0625)
        self.assertEqual(percentile_percent((2, 10.25), 25, digits=2), 4.06)

    def test_integer_percent_reaches_exact_sample(self) -> None:
        self.assertEqual(percentile_percent(range(101), 29), 29.0)

    def test_weighted_interpolation_preserves_report_rounding(self) -> None:
        self.assertEqual(weighted_percentile((0.001, 0.010), 0.5, digits=3), 0.005)
        self.assertEqual(weighted_percentile_percent((-0.500, -0.190), 95, digits=3), -0.205)


class IntervalBandTest(unittest.TestCase):
    def test_inclusive_and_exclusive_edges(self) -> None:
        cases = (
            (nextafter(50.0, 0.0), "other"),
            (50.0, "fast_50_to_95pct"),
            (nextafter(95.0, 0.0), "fast_50_to_95pct"),
            (95.0, "within_5pct"),
            (105.0, "within_5pct"),
            (nextafter(105.0, 150.0), "slow_105_to_150pct"),
            (150.0, "slow_105_to_150pct"),
            (nextafter(150.0, 200.0), "other"),
        )
        for delta, expected in cases:
            with self.subTest(delta=delta):
                self.assertEqual(classify_interval_band(delta, 100.0), expected)
