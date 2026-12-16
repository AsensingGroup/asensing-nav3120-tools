"""Optional headless PNG plotting for FAE series."""

from .charts import PlotDependencyError, generate_case_charts, generate_eval_charts, generate_signal_charts, render_png_charts

__all__ = ["PlotDependencyError", "generate_case_charts", "generate_eval_charts", "generate_signal_charts", "render_png_charts"]
