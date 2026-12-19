"""Unit tests for the bottom-dock registration metric plotter."""

from __future__ import annotations

import numpy.testing as npt
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from napari.components import ViewerModel

from confusius._napari._registration._metric_plotter import RegistrationMetricPlotter


@pytest.fixture
def viewer():
    """Viewer model; the plotter only follows the viewer's theme."""
    return ViewerModel()


@pytest.fixture
def metric_plotter(qtbot, viewer):
    """Registration metric plotter attached to `viewer`."""
    widget = RegistrationMetricPlotter(viewer)
    qtbot.addWidget(widget)
    return widget


def _get_metric_line(plotter):
    """Return the plotted metric curve.

    Parameters
    ----------
    plotter : RegistrationMetricPlotter
        Plotter widget.

    Returns
    -------
    matplotlib.lines.Line2D
        The single line of the plotter's axes.
    """
    (line,) = plotter.findChild(FigureCanvasQTAgg).figure.axes[0].lines
    return line


def test_metric_curve_plots_values_against_iteration_number(qtbot, metric_plotter):
    """Each metric value is drawn at its 1-based iteration number."""
    for value in (0.5, 0.25, 0.1):
        metric_plotter.add_metric(value)

    line = _get_metric_line(metric_plotter)
    qtbot.waitUntil(lambda: len(line.get_xdata()) == 3)
    npt.assert_array_equal(line.get_xdata(), [1, 2, 3])
    npt.assert_array_equal(line.get_ydata(), [0.5, 0.25, 0.1])
    snapshot = metric_plotter.metric_values
    snapshot.append(99.0)
    assert metric_plotter.metric_values == [0.5, 0.25, 0.1]


def test_reset_starts_a_new_curve(qtbot, metric_plotter):
    """Reset clears the curve, and the next run starts again at iteration 1."""
    metric_plotter.add_metric(0.5)
    metric_plotter.add_metric(0.25)
    metric_plotter.reset()

    line = _get_metric_line(metric_plotter)
    assert len(line.get_xdata()) == 0
    assert metric_plotter.metric_values == []

    metric_plotter.add_metric(0.1)

    qtbot.waitUntil(lambda: len(line.get_xdata()) == 1)
    npt.assert_array_equal(line.get_xdata(), [1])
    npt.assert_array_equal(line.get_ydata(), [0.1])
    assert metric_plotter.metric_values == [0.1]
