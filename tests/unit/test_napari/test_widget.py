"""Unit tests for the main napari widget."""

from __future__ import annotations

from qtpy.QtCore import QPoint, QRect, QTimer
from qtpy.QtWidgets import QWIDGETSIZE_MAX, QApplication, QGroupBox

from confusius._napari._data._load_panel import DataPanel
from confusius._napari._tour import build_default_tour
from confusius._napari._video._video_panel import VideoPanel
from confusius._napari._widget import ConfUSIusWidget


def test_docked_widget_fills_height_and_groups_video_with_data_io(
    make_napari_viewer,
):
    """The docked sidebar fills its height, and video loading sits in Data I/O."""
    viewer = make_napari_viewer()
    widget = ConfUSIusWidget(viewer)
    dock = viewer.window.add_dock_widget(widget, area="right")

    QTimer.singleShot(0, lambda: None)
    QApplication.processEvents()

    # No blank band below the sidebar under napari 0.9.
    assert dock.maximumHeight() == QWIDGETSIZE_MAX
    labels = [button.text() for button, _icon in widget._accordion_btns]
    assert labels == [
        "Data I/O",
        "Atlas",
        "Signals",
        "Registration",
        "Events",
        "Quality Control",
    ]
    video_panel = widget.findChild(VideoPanel)
    assert video_panel is not None
    data_io = widget._accordion_panels["Data I/O"]
    assert data_io.isAncestorOf(video_panel)
    data_panel = widget.findChild(DataPanel)
    assert data_panel is not None
    assert data_panel.video_panel is video_panel
    assert [group.title() for group in data_io.findChildren(QGroupBox)] == [
        "Load Data",
        "Layer Export",
    ]


def test_data_tour_highlights_video_reopen_buttons(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = ConfUSIusWidget(viewer)
    viewer.window.add_dock_widget(widget, name="ConfUSIus")
    window = widget.window()
    assert window is not None
    window.setUpdatesEnabled(False)
    window.resize(1600, 900)
    window.show()
    QApplication.processEvents()
    tour = build_default_tour(widget)
    try:
        steps = {step.title: step for step in tour._steps}
        load_step = steps["Load Data"]
        data_panel = widget.findChild(DataPanel)
        assert data_panel is not None
        assert load_step.target() is data_panel._file_group
        assert "fUSI" in load_step.body
        assert "videos" in load_step.body

        video_step = steps["Video Viewer and List"]
        assert video_step.pre_action is not None
        assert video_step.spotlight_rect is not None
        video_step.pre_action()
        panel = widget.findChild(VideoPanel)
        assert panel is not None
        assert video_step.target() is panel
        buttons = (panel._show_viewer_btn, panel._show_layer_list_btn)
        rects = [
            QRect(button.mapTo(window, QPoint(0, 0)), button.size())
            for button in buttons
        ]
        assert video_step.spotlight_rect() == rects[0].united(rects[1])
        for button in buttons:
            assert button.text() in video_step.body
        load_index = tour._steps.index(load_step)
        assert tour._steps[load_index + 1] is video_step
    finally:
        tour.close_tour()
