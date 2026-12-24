"""Generate headless PNG charts from a GNSS position log."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fae.accuracy import TRUTH_FORMATS
from fae.modes import VALID_MODES
from fae.positioning import POSITIONING_FORMATS, VALID_STREAMS
from fae.visualize import collect_plot_dataset

from .charts import PlotDependencyError, render_png_charts


def _static_lla(value: str) -> tuple[float, float, float]:
    try:
        latitude, longitude, altitude = map(float, value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected three comma-separated numbers: LAT,LON,ALT") from exc
    return latitude, longitude, altitude


def main(argv: list[str] | None = None) -> int:
    """Run the standalone plotting CLI."""
    parser = argparse.ArgumentParser(
        prog="python -m fae_plot", description=__doc__, epilog="Requires Matplotlib: uv pip install matplotlib",
    )
    parser.add_argument("--input", type=Path, required=True, help="Position log.")
    reference = parser.add_mutually_exclusive_group()
    reference.add_argument("--truth", type=Path, help="Truth track file.")
    reference.add_argument(
        "--static-lla", type=_static_lla, metavar="LAT,LON,ALT",
        help="Static WGS84 reference. For a negative latitude, use --static-lla=LAT,LON,ALT.",
    )
    parser.add_argument("--truth-format", choices=TRUTH_FORMATS, default="auto")
    parser.add_argument("--input-format", choices=POSITIONING_FORMATS, default="auto")
    parser.add_argument("--stream", choices=VALID_STREAMS, default="auto")
    parser.add_argument("--mode", choices=VALID_MODES)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dpi", type=int, default=150)
    parser.add_argument("--prefix", default="")
    args = parser.parse_args(argv)
    if args.dpi <= 0:
        parser.error("--dpi must be positive")

    try:
        dataset = collect_plot_dataset(
            args.input, truth_path=args.truth, static_lla=args.static_lla, truth_format=args.truth_format,
            input_format=args.input_format, stream=args.stream, mode=args.mode,
        )
        chart_paths = render_png_charts(dataset, args.output_dir, dpi=args.dpi, prefix=args.prefix)
    except (OSError, ValueError, PlotDependencyError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")

    summary = {key: value for key, value in dataset.items() if key not in ("series", "quality_labels")}
    summary["charts"] = [str(path) for path in chart_paths]
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
