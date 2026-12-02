"""Tests for the click-to-navigate feature.

Left-clicking on a matplotlib plot (signals or QC carpet) navigates the napari viewer
to the clicked time. Clicks are real matplotlib mouse events dispatched through the
plot canvases, so the canvas callbacks are exercised as in the GUI.
"""

from __future__ import annotations

import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent

from confusius._napari._qc._panel import QCPanel
from confusius._napari._signals._plotter import SignalPlotter
from confusius.plotting import plot_napari


def _click(canvas, ax, xdata: float, button: MouseButton = MouseButton.LEFT) -> None:
    """Press a mouse button on `ax` at x-axis value `xdata`, mid-height.

    Parameters
    ----------
    canvas : matplotlib.backend_bases.FigureCanvasBase
        Canvas holding `ax`, through which the event is dispatched.
    ax : matplotlib.axes.Axes
        Axes to click on.
    xdata : float
        X-axis value at the click position, in data coordinates.
    button : matplotlib.backend_bases.MouseButton, default: MouseButton.LEFT
        Mouse button to press.
    """
    x, y = ax.transData.transform((xdata, np.mean(ax.get_ylim())))
    event = MouseEvent("button_press_event", canvas, x, y, button=button)
    canvas.callbacks.process(event.name, event)


@pytest.fixture
def viewer(make_napari_viewer):
    """Return a napari viewer for the plot under test."""
    return make_napari_viewer()


@pytest.fixture
def plotter(viewer) -> SignalPlotter:
    """Return a drawn signal plotter whose x-axis spans 10 to 12 s."""
    plotter = SignalPlotter(viewer)
    plotter.resize(400, 300)
    plotter._axes.set_xlim(10.0, 12.0)
    plotter._canvas.draw()
    return plotter


def test_plotter_left_click_emits_clicked_x_value(plotter):
    """A left click emits the clicked x-axis (world) value, not a frame index.

    Regression: the clicked value used to be converted to a data index, which the
    signals panel then converted again, so a click at 300 s navigated to 300 / fps
    when a video layer changed the time slider's step.
    """
    received: list[float] = []
    plotter.frame_clicked.connect(received.append)

    _click(plotter._canvas, plotter._axes, 10.5)

    assert received == [pytest.approx(10.5)]


def test_plotter_ignores_right_outside_and_zoom_clicks(plotter):
    """Right clicks, clicks outside the axes and zoom-mode clicks do not navigate."""
    received: list[float] = []
    plotter.frame_clicked.connect(received.append)

    _click(plotter._canvas, plotter._axes, 10.5, button=MouseButton.RIGHT)
    # The bottom-left canvas corner lies in the margin, outside the axes.
    outside = MouseEvent(
        "button_press_event", plotter._canvas, 1, 1, button=MouseButton.LEFT
    )
    plotter._canvas.callbacks.process(outside.name, outside)
    plotter._toolbar.zoom()
    _click(plotter._canvas, plotter._axes, 10.5)

    assert received == []


def test_carpet_click_moves_viewer_to_clicked_time(
    viewer, qtbot, rng, sample_voxeldata_3dt
):
    """Clicking the QC carpet moves the time slider, even with a video layer active."""
    plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    panel = QCPanel(viewer)
    panel._dvars_check.setChecked(False)
    panel._carpet_check.setChecked(True)
    panel._compute_btn.click()
    qtbot.waitUntil(panel._compute_btn.isEnabled, timeout=10_000)
    carpet = panel._qc_plots
    assert carpet is not None
    # Docking the carpet schedules a dock resize 200 ms later, which raises if the
    # viewer has been torn down by then; let it run first.
    qtbot.wait(250)
    # A video-like layer with its own frame count and time scale changes the time
    # slider's step, which used to make clicks land on the wrong frame.
    video = viewer.add_image(rng.random((20, 4, 6, 8)), name="video")
    viewer.layers.selection.active = video

    # Frame times are 10.0 to 14.5 s, every 0.5 s.
    assert viewer.dims.point[0] != pytest.approx(13.5)
    _click(carpet._carpet_canvas, carpet._carpet_ax, 13.5)

    assert viewer.dims.point[0] == pytest.approx(13.5)

    # Clicks while panning the carpet do not navigate.
    carpet._carpet_toolbar.pan()
    _click(carpet._carpet_canvas, carpet._carpet_ax, 11.0)

    assert viewer.dims.point[0] == pytest.approx(13.5)
