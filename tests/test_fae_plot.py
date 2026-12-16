import contextlib
import importlib.util
import io
import json
import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from fae_plot import PlotDependencyError, generate_case_charts, generate_signal_charts, render_png_charts
from fae_plot.__main__ import main

_HAS_MATPLOTLIB = importlib.util.find_spec("matplotlib") is not None
_BASIC_GGA = Path(__file__).parent / "fixtures" / "gga_basic.nmea"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _dataset(*, has_truth: bool) -> dict[str, object]:
    return {
        "schema_version": "1.0",
        "has_truth": has_truth,
        "mode": "rtk",
        "input_path": "synthetic",
        "reference_path": "synthetic-truth" if has_truth else None,
        "total_epochs": 4,
        "matched_epochs": 4 if has_truth else 0,
        "summary": None,
        "series": {
            "time_s": [0.0, 0.1, 0.2, 0.5],
            "utc": ["00:00:00", "00:00:00.1", "00:00:00.2", "00:00:00.5"],
            "quality": ["rtk_fixed", "rtk_float", "single", "ppp"],
            "satellite_count": [18, None, 12, 9] if has_truth else [None] * 4,
            "east_m": [0.15, 1.8, 3.2, 4.1],
            "north_m": [-0.11, 0.05, 0.4, 0.24],
            "ref_east_m": [0.0, 2.0, 3.0, 4.0] if has_truth else None,
            "ref_north_m": [0.0, 0.0, 0.1, 0.2] if has_truth else None,
            "horizontal_m": [0.19, 0.21, 0.37, 0.11] if has_truth else None,
            "vertical_m": [0.08, -0.02, 0.03, -0.1] if has_truth else None,
            "along_track_m": [0.15, -0.20, None, 0.10] if has_truth else None,
            "cross_track_m": [-0.11, 0.05, None, 0.04] if has_truth else None,
            "speed_mps": [-0.01, None, 0.02, 0.03] if has_truth else None,
            "heading_deg": [0.1, None, -0.2, 0.3] if has_truth else None,
        },
    }


def _signal_dataset() -> dict[str, object]:
    return {
        "series": {
            "utc_s": [86399.0, 0.0, 1.0], "tracked_satellites": [8, 10, 9], "satellites_above_high_cn0": [4, 3, 5],
            "bands": {"L1": [40.0, None, 45.0], "L2": [None] * 3, "L5": [35.0, 34.0, 36.0]},
        },
    }


class FaePlotTests(unittest.TestCase):
    def test_missing_matplotlib_explains_how_to_install_it(self) -> None:
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.dict(sys.modules, {"matplotlib": None}):
            with self.assertRaisesRegex(PlotDependencyError, "uv pip install matplotlib"):
                render_png_charts(_dataset(has_truth=False), Path(temp))

    def test_empty_series_does_not_require_matplotlib(self) -> None:
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.dict(sys.modules, {"matplotlib": None}):
            output_dir = Path(temp) / "charts"
            self.assertEqual(render_png_charts({"series": {"time_s": []}}, output_dir), [])
            self.assertEqual(list(output_dir.iterdir()), [])

    def test_prefix_cannot_write_outside_output_dir(self) -> None:
        with TemporaryDirectory(dir=Path.cwd()) as temp:
            with self.assertRaisesRegex(ValueError, "filename prefix"):
                render_png_charts(_dataset(has_truth=False), Path(temp) / "charts", prefix="../")

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_png_generation_with_and_without_truth(self) -> None:
        for has_truth in (True, False):
            with self.subTest(has_truth=has_truth), TemporaryDirectory(dir=Path.cwd()) as temp:
                output_dir = Path(temp) / "charts"
                with warnings.catch_warnings():
                    warnings.filterwarnings("error", message=r"Glyph .* missing from font")
                    paths = render_png_charts(_dataset(has_truth=has_truth), output_dir, prefix="case_")

                from matplotlib import pyplot as plt

                expected = ["case_quality_overview.png", "case_trajectory_2d.png"]
                if has_truth:
                    expected = [
                        "case_error_cdf_along_track.png",
                        "case_error_cdf_cross_track.png",
                        "case_error_cdf_heading.png",
                        "case_error_cdf_horizontal.png",
                        "case_error_cdf_speed.png",
                        "case_error_cdf_vertical.png",
                        "case_position_error.png",
                        *expected,
                    ]
                self.assertEqual(paths, [output_dir / name for name in expected])
                self.assertEqual(sorted(output_dir.iterdir()), paths)
                self.assertEqual(plt.get_fignums(), [])
                for path in paths:
                    with path.open("rb") as png:
                        self.assertEqual(png.read(len(_PNG_MAGIC)), _PNG_MAGIC)

    def test_cli_collects_tracks_and_outputs_metadata_without_series(self) -> None:
        reference_arguments = (
            [],
            ["--truth", str(_BASIC_GGA), "--truth-format", "nmea"],
            ["--static-lla", "31.20576,121.47613,36.667"],
        )
        for options in reference_arguments:
            with self.subTest(options=options), contextlib.redirect_stdout(io.StringIO()) as stdout:
                chart_path = Path("charts") / "track_trajectory_2d.png"
                with patch("fae_plot.__main__.render_png_charts", return_value=[chart_path]) as render:
                    self.assertEqual(main([
                        "--input", str(_BASIC_GGA), "--input-format", "nmea", "--mode", "rtk",
                        "--output-dir", "charts", "--dpi", "90", "--prefix", "track_", *options,
                    ]), 0)
                summary = json.loads(stdout.getvalue())
                self.assertEqual(summary["charts"], [str(chart_path)])
                self.assertEqual(summary["has_truth"], bool(options))
                self.assertGreater(summary["total_epochs"], 0)
                self.assertNotIn("series", summary)
                dataset, directory = render.call_args.args
                self.assertTrue(dataset["series"]["time_s"])
                self.assertEqual(directory, Path("charts"))
                self.assertEqual(render.call_args.kwargs, {"dpi": 90, "prefix": "track_"})

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_position_error_png_plots_only_magnitudes_with_zero_bottom(self) -> None:
        from math import isfinite
        from matplotlib.figure import Figure

        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            render_png_charts(_dataset(has_truth=True), Path(temp))
        figure = next(call.args[0] for call in save.call_args_list if call.args[1].stem == "position_error")
        for ax in figure.axes:
            self.assertEqual(ax.get_ylim()[0], 0)
            for line in ax.lines:
                self.assertTrue(all(0 <= value <= ax.get_ylim()[1] for value in line.get_ydata() if isfinite(value)))
        self.assertNotIn("Signed vertical", " ".join(ax.get_ylabel() for ax in figure.axes))

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_eval_renders_device_overlays_with_shared_route(self) -> None:
        from matplotlib import pyplot as plt
        from matplotlib.figure import Figure

        from fae_plot import generate_eval_charts

        device_a, device_b = (_dataset(has_truth=True) for _ in range(2))
        device_b["series"]["horizontal_m"] = [5.0] * 4
        device_b["route"] = {**device_b["series"], "east_m": [4.1, 4.9, 6.2, 7.0]}
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(
            Figure, "savefig", autospec=True, side_effect=Figure.savefig,
        ) as save:
            charts = generate_eval_charts([("Device A", device_a), ("Device B", device_b)], temp)
            self.assertEqual(charts, {key: f"{key}.png" for key in (
                "track", "gnss_error",
                "error_cdf_horizontal", "error_cdf_vertical",
                "error_cdf_speed", "error_cdf_heading",
                "quality_overview",
            )})
            for filename in charts.values():
                with (Path(temp) / filename).open("rb") as png:
                    self.assertEqual(png.read(len(_PNG_MAGIC)), _PNG_MAGIC)
        self.assertEqual(plt.get_fignums(), [])
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        error_axes = figures["gnss_error"].axes
        self.assertEqual(len(error_axes[0].lines), 2)
        self.assertIn("Device B (RMS 5.000 m · 2σ 5.000 m)", error_axes[0].lines[1].get_label())
        for ax in error_axes:
            self.assertEqual(ax.get_ylim()[0], 0)
            self.assertEqual(ax.xaxis.get_major_formatter()(86399), "23:59:59")
            self.assertEqual(ax.xaxis.get_major_formatter()(86400), "00:00:00")
        track_axis, = figures["track"].axes
        self.assertEqual(len(track_axis.lines), 3)
        self.assertNotEqual(track_axis.lines[0].get_color(), track_axis.lines[1].get_color())
        self.assertEqual(list(track_axis.lines[1].get_xdata()), device_b["route"]["east_m"])
        quality_axis, satellite_axis = figures["quality_overview"].axes
        self.assertEqual((len(quality_axis.lines), len(quality_axis.collections), len(satellite_axis.lines)), (0, 10, 2))
        self.assertEqual([label.get_text() for label in quality_axis.get_legend().get_texts()], ["Device A", "Device B"])
        for cdf_key in ("error_cdf_horizontal", "error_cdf_vertical", "error_cdf_speed"):
            cdf_axis, = figures[cdf_key].axes
            self.assertEqual([line.get_ydata()[0] for line in cdf_axis.lines[-3:]], [68.3, 95.4, 99.7])
            self.assertEqual(len(cdf_axis.lines), 5)

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_eval_skips_charts_without_samples(self) -> None:
        from fae_plot import generate_eval_charts

        with TemporaryDirectory(dir=Path.cwd()) as temp:
            gnss = _dataset(has_truth=True)
            self.assertEqual(set(generate_eval_charts([("GNSS", gnss)], temp)), {
                "track", "gnss_error",
                "error_cdf_horizontal", "error_cdf_vertical",
                "error_cdf_speed", "error_cdf_heading",
                "quality_overview",
            })
            self.assertEqual(set(generate_eval_charts([("GNSS", _dataset(has_truth=False))], temp)), {
                "track", "quality_overview",
            })
            self.assertEqual(generate_eval_charts([], temp), {})

    def test_signal_charts_use_utc_band_means_and_strong_satellite_counts(self) -> None:
        if not _HAS_MATPLOTLIB:
            self.skipTest("matplotlib not installed")
        from matplotlib.figure import Figure

        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(
            Figure, "savefig", autospec=True, side_effect=Figure.savefig,
        ) as save:
            charts = generate_signal_charts(_signal_dataset(), temp, title_prefix="Antenna")
            self.assertEqual(charts, {key: f"{key}.png" for key in ("signal_cn0_bands", "signal_tracked_sats")})
            for filename in charts.values():
                with (Path(temp) / filename).open("rb") as png:
                    self.assertEqual(png.read(len(_PNG_MAGIC)), _PNG_MAGIC)
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        bands = figures["signal_cn0_bands"]
        self.assertEqual(bands.texts[0].get_text(), "Antenna")
        self.assertEqual([ax.get_title() for ax in bands.axes], [
            "L1 Average C/N0 [42.50 dB-Hz]", "L2 Average C/N0 [N/A]", "L5 Average C/N0 [35.00 dB-Hz]",
        ])
        for ax in bands.axes:
            reference = ax.lines[-1]
            self.assertEqual(reference.get_linestyle(), "--")
            self.assertEqual(list(reference.get_ydata()), [35.0, 35.0])
        sats, = figures["signal_tracked_sats"].axes
        self.assertEqual(sats.get_title(), "Tracked Satellites [mean=9.0, >35dB-Hz=4.0]")
        self.assertEqual([list(line.get_ydata()) for line in sats.lines], [[8, 10, 9], [4, 3, 5]])
        self.assertEqual(list(sats.lines[0].get_xdata()), [86399.0, 86400.0, 86401.0])
        for ax in (*bands.axes, sats):
            self.assertEqual(ax.get_ylim()[0], 0)
            self.assertEqual(ax.xaxis.get_major_formatter()(86400), "00:00:00")

    def test_case_charts_combine_available_track_error_and_signal_series(self) -> None:
        if not _HAS_MATPLOTLIB:
            self.skipTest("matplotlib not installed")
        from matplotlib.figure import Figure

        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            for truth in (False, True):
                with self.subTest(truth=truth):
                    save.reset_mock()
                    charts = generate_case_charts(temp, track_dataset=_dataset(has_truth=truth),
                                                  signal_dataset=_signal_dataset())
                    names = {"track", "quality_overview", "signal_cn0_bands", "signal_tracked_sats"}
                    if truth:
                        names.update((
                            "gnss_error",
                            "error_cdf_horizontal", "error_cdf_vertical",
                            "error_cdf_speed", "error_cdf_heading",
                        ))
                    self.assertEqual(charts, {key: f"{key}.png" for key in names})
                    figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
                    trajectory, = figures["track"].axes
                    self.assertEqual(len(trajectory.collections), 6)
                    quality, satellites = figures["quality_overview"].axes
                    self.assertFalse(quality.lines)
                    self.assertEqual(
                        sorted(collection.get_offsets()[0, 0] for collection in quality.collections),
                        [0.0, 0.1, 0.2, 0.5],
                    )
                    self.assertEqual(satellites.xaxis.get_major_formatter()(43200), "12:00:00")
            no_band_data = _signal_dataset()
            no_band_data["series"]["bands"] = {band: [None] * 3 for band in ("L1", "L2", "L5")}
            self.assertEqual(generate_case_charts(temp, signal_dataset=no_band_data), {
                "signal_tracked_sats": "signal_tracked_sats.png",
            })

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_quality_and_track_break_gaps_and_use_standard_quality_order(self) -> None:
        from math import isfinite, isnan

        from matplotlib.colors import to_hex
        from matplotlib.figure import Figure

        dataset = _dataset(has_truth=False)
        dataset["series"].update(
            time_s=[0.0, 5.0, 11.0, 11.0], quality=["rtk_fixed", "estimated_dr", "dgps", "code_99"],
            satellite_count=[8, 10, 12, 14], diff_age_s=[0.5, 1.5, float("inf"), 2.5],
        )
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            generate_case_charts(temp, track_dataset=dataset)
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        track, = figures["track"].axes
        self.assertEqual(track.get_aspect(), 1.0)
        self.assertEqual(track.get_adjustable(), "box")
        self.assertEqual(track.lines[0].get_color(), "darkgrey")
        self.assertEqual([i for i, value in enumerate(track.lines[0].get_xdata()) if isnan(value)], [2, 4])
        self.assertEqual([collection.get_sizes()[0] for collection in track.collections[:4]], [6] * 4)

        quality, sats, age = figures["quality_overview"].axes
        self.assertFalse(quality.lines)
        self.assertEqual(
            [(int(group.get_offsets()[0, 1]), to_hex(group.get_facecolors()[0])) for group in quality.collections],
            [(2, "#00bfff"), (4, "#32cd32"), (5, "#8b5cf6"), (6, "#64748b")],
        )
        self.assertFalse(any("%" in label.get_text() for label in quality.get_legend().get_texts()))
        for ax in (track, quality):
            legend_texts = [label.get_text() for label in ax.get_legend().get_texts()]
            self.assertFalse(any("RTK" in text or "PPP" in text for text in legend_texts), legend_texts)
        for ax, samples in ((sats, [8, 10, 12, 14]), (age, [0.5, 1.5, 2.5])):
            line, = ax.lines
            self.assertEqual(ax.get_xlim(), (0.0, 11.0))
            self.assertEqual(ax.get_ylim()[0], 0)
            self.assertEqual(line.get_linewidth(), 1.1)
            self.assertEqual([i for i, value in enumerate(line.get_xdata()) if isnan(value)], [2, 4])
            self.assertEqual([value for value in line.get_ydata() if isfinite(value)], samples)

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_position_error_time_axis_has_zero_horizontal_margin(self) -> None:
        from matplotlib.figure import Figure

        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            render_png_charts(_dataset(has_truth=True), Path(temp))
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        self.assertEqual(figures["position_error"].axes[0].get_xlim(), (0.0, 0.5))

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_case_primary_and_secondary_are_distinct_overlays(self) -> None:
        from matplotlib.figure import Figure

        primary, secondary = (_dataset(has_truth=True) for _ in range(2))
        secondary["series"].update(time_s=[86399.0, 86400.0, 86401.0, 86402.0], diff_age_s=[None, 0.0, None, None])
        primary["series"].update(time_s=[0.0, 1.0, 2.0, 3.0])
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            generate_case_charts(temp, track_dataset=primary, secondary_dataset=secondary)
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        track, = figures["track"].axes
        primary_line, secondary_line, *reference_lines = track.lines
        primary_label, secondary_label = primary_line.get_label(), secondary_line.get_label()
        self.assertIn((primary_label, secondary_label), (("主轨迹", "对比轨迹"), ("Primary", "Secondary")))
        reference_line, = reference_lines
        self.assertEqual(reference_line.get_linestyle(), "--")
        self.assertNotEqual(primary_line.get_color(), secondary_line.get_color())
        self.assertEqual(len(track.collections), 4)
        quality, sats, age = figures["quality_overview"].axes
        self.assertEqual(list(sats.lines[1].get_xdata()), [-1.0, 0.0, 1.0, 2.0])
        for ax in (quality, sats):
            labels = [label.get_text() for label in ax.get_legend().get_texts()]
            self.assertTrue(any(primary_label in label for label in labels))
            self.assertTrue(any(secondary_label in label for label in labels))
            self.assertFalse(any("Device" in label for label in labels))
        self.assertIn(secondary_label, age.lines[0].get_label())

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_wide_trajectory_figure_matches_data_aspect_without_excess_whitespace(self) -> None:
        from matplotlib.figure import Figure

        dataset = _dataset(has_truth=False)
        dataset["series"].update(
            time_s=[0.0, 1.0, 2.0, 3.0],
            east_m=[0.0, 8000.0, 16000.0, 22000.0],
            north_m=[0.0, 1500.0, 4000.0, 5000.0],
        )
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            generate_case_charts(temp, track_dataset=dataset)
        track_call = next(call for call in save.call_args_list if call.args[1].stem == "track")
        width, height = track_call.args[0].get_size_inches()
        self.assertGreater(width / height, 2.5)
        self.assertEqual(track_call.kwargs.get("bbox_inches"), "tight")

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_cdf_clips_extreme_outliers_and_quality_overview_separates_device_lanes(self) -> None:
        from matplotlib.figure import Figure
        from fae_plot import generate_eval_charts

        samples = [0.05] * 999 + [180.0]
        dev_a = _dataset(has_truth=True)
        dev_a["series"].update(
            time_s=list(range(len(samples))),
            east_m=[float(i) for i in range(len(samples))],
            north_m=[0.0] * len(samples),
            horizontal_m=samples,
            quality=["rtk_fixed"] * len(samples),
            satellite_count=[20] * len(samples),
            diff_age_s=[1.0] * len(samples),
        )
        dev_b = _dataset(has_truth=True)
        dev_b["series"].update(
            time_s=list(range(len(samples))),
            east_m=[float(i) for i in range(len(samples))],
            north_m=[1.0] * len(samples),
            horizontal_m=[0.08] * 999 + [150.0],
            quality=["rtk_fixed"] * len(samples),
            satellite_count=[18] * len(samples),
            diff_age_s=[1.2] * len(samples),
        )
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
            generate_eval_charts([("A", dev_a), ("B", dev_b)], temp)
        figures = {call.args[1].stem: call.args[0] for call in save.call_args_list}
        cdf_ax, = figures["error_cdf_horizontal"].axes
        self.assertLess(cdf_ax.get_xlim()[1], 1.0)
        quality_ax = figures["quality_overview"].axes[0]
        y_values = {float(col.get_offsets()[0, 1]) for col in quality_ax.collections if len(col.get_offsets())}
        self.assertEqual(len(y_values), 2)

    @unittest.skipUnless(_HAS_MATPLOTLIB, "matplotlib not installed")
    def test_case_charts_use_gnss_error_and_omit_track_frame(self) -> None:
        from matplotlib.figure import Figure

        for mode in ("rtk", "ppp", "ort"):
            with self.subTest(mode=mode):
                dataset = _dataset(has_truth=True)
                dataset["mode"] = mode
                with TemporaryDirectory(dir=Path.cwd()) as temp, patch.object(Figure, "savefig", autospec=True) as save:
                    names = generate_case_charts(temp, track_dataset=dataset)
                self.assertIn("gnss_error", names)
                self.assertNotIn("ins_error", names)
                self.assertNotIn("error_cdf_along_track", names)
                self.assertNotIn("error_cdf_cross_track", names)

    def test_empty_case_series_do_not_require_matplotlib(self) -> None:
        with TemporaryDirectory(dir=Path.cwd()) as temp, patch.dict(sys.modules, {"matplotlib": None}):
            self.assertEqual(generate_case_charts(
                temp, track_dataset={"series": {"time_s": []}}, signal_dataset={"series": {"utc_s": []}},
            ), {})
