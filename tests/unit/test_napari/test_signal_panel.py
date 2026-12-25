"""Unit tests for the SignalPanel controls.

The x-axis combo must offer exactly the *non-displayed* (slider) axes with more
than one element. Displayed axes (the two on screen) and singleton axes are
never valid x-axis choices.
"""

from __future__ import annotations

import numpy as np
import pytest
from napari.components import ViewerModel

from confusius._napari._signals._panel import SignalPanel
from confusius._napari._signals._plotter import SignalPlotter
from confusius.plotting import plot_napari


@pytest.fixture
def viewer():
    """Viewer model; the panel only needs a window to dock its plot."""
    return ViewerModel()


@pytest.fixture
def panel(qtbot, viewer):
    """Signal panel attached to `viewer`."""
    widget = SignalPanel(viewer)
    qtbot.addWidget(widget)
    return widget


def _get_xaxis_choices(panel):
    """Return the entries of the panel's x-axis combo.

    Parameters
    ----------
    panel : SignalPanel
        Panel whose combo is read.

    Returns
    -------
    list[str]
        Combo entries, in order.
    """
    combo = panel._xaxis_combo
    return [combo.itemText(i) for i in range(combo.count())]


def _add_video(viewer):
    """Add a video-like layer: 4D, no xarray metadata, 30 fps time scale.

    Parameters
    ----------
    viewer : napari.components.ViewerModel
        Viewer to add the layer to.

    Returns
    -------
    napari.layers.Image
        The new layer, which becomes the active one.
    """
    return viewer.add_image(
        np.zeros((20, 4, 6, 8), dtype=np.uint8),
        name="Video: test",
        scale=(1 / 30.0, 1.0, 1.0, 1.0),
        metadata={"fps": 30.0, "time_units": "s"},
    )


@pytest.mark.parametrize(
    ("scan", "expected_choices", "expected_default"),
    [
        ("sample_voxeldata_3d", ["k"], "k"),
        ("sample_voxeldata_3dt", ["time", "k"], "time"),
        ("single_time_volume", ["k"], "k"),
    ],
    ids=["3D volume: only k slides", "time series", "singleton time is skipped"],
)
def test_xaxis_combo_offers_multi_element_slider_axes(
    request, qtbot, viewer, panel, scan, expected_choices, expected_default
):
    """Only slider axes with more than one element are offered; time is default."""
    if scan == "single_time_volume":
        data = request.getfixturevalue("sample_voxeldata_3dt").isel(time=[0])
    else:
        data = request.getfixturevalue(scan)

    viewer.add_image(data.values, metadata={"displayed_xarray": data})

    qtbot.waitUntil(lambda: panel._xaxis_combo.count() > 0)
    assert _get_xaxis_choices(panel) == expected_choices
    assert panel._xaxis_combo.currentText() == expected_default


def test_xaxis_combo_falls_back_to_scan_while_video_is_active(
    qtbot, viewer, panel, sample_voxeldata_3dt
):
    """With a video layer active, the x-axis choices come from the fUSI scan.

    Without any scan, there is nothing to choose from and the combo is disabled.
    """
    video = _add_video(viewer)
    qtbot.wait(0)
    assert _get_xaxis_choices(panel) == []
    assert not panel._xaxis_combo.isEnabled()

    plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    viewer.layers.selection.active = video
    qtbot.wait(0)

    assert _get_xaxis_choices(panel) == ["time", "k"]
    assert panel._xaxis_combo.isEnabled()


def test_clicking_plot_navigates_to_world_time_with_video_loaded(
    make_napari_viewer, sample_voxeldata_3dt
):
    """A click at 12.5 s on the plot moves the time slider to 12.5 s.

    Regression test: with a video loaded, its 1/fps time scale shrinks the time
    step, and the click used to land at `12.5 * step` instead of 12.5 s.
    """
    viewer = make_napari_viewer()
    panel = SignalPanel(viewer)
    plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    _add_video(viewer)
    panel._show_btn.click()
    plotter = panel._plotter
    assert plotter is not None

    plotter.frame_clicked.emit(12.5)

    assert float(viewer.dims.point[0]) == pytest.approx(12.5)


def test_closing_the_viewer_with_the_signal_plot_open_raises_nothing(
    make_napari_viewer, sample_voxeldata_3dt, qtbot
):
    """Closing napari while the signal plot is docked tears down without errors.

    Regression test: the panel kept pushing layer changes to the deleted plotter
    ("wrapped C/C++ object of type QTimer has been deleted"), and the deferred
    layout pass ran on the deleted dock. pytest-qt fails the test on either error.
    """
    viewer = make_napari_viewer()
    panel = SignalPanel(viewer)
    plot_napari(sample_voxeldata_3dt, viewer=viewer, show_colorbar=False)
    panel._show_btn.click()

    viewer.close()
    # Past the 200 ms deferred layout pass.
    qtbot.wait(250)


@pytest.mark.parametrize("button", ["_new_points_btn", "_new_labels_btn"])
def test_new_layer_matches_reference_geometry(
    viewer, panel, sample_voxeldata_3dt, button
):
    """New Points/Labels layers share the scan's spatial scale, units and labels."""
    _, [image_layer] = plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )

    getattr(panel, button).click()

    new_layer = viewer.layers[-1]
    assert new_layer.units == image_layer.units[1:]
    assert new_layer.axis_labels == image_layer.axis_labels[1:]
    assert new_layer.scale.tolist() == image_layer.scale[1:].tolist()
    assert new_layer.translate.tolist() == image_layer.translate[1:].tolist()
    # Consistent units keep napari from dropping units for rendering.
    assert viewer.layers.extent.units is not None


def test_new_labels_carry_label_templates_only_on_a_matching_grid(
    viewer, panel, sample_voxeldata_3dt
):
    """Labels get the grids they are saved on only when they cover the image's grid."""
    panel._new_labels_btn.click()
    # Without an image there is no grid to save the labels on.
    assert "displayed_xarray" not in viewer.layers[-1].metadata

    # The image was cropped since it was opened, so its array has another grid.
    image = viewer.add_image(
        sample_voxeldata_3dt.values[..., :-1],
        # A layer can carry the source key without a source array.
        metadata={"displayed_xarray": sample_voxeldata_3dt, "source_xarray": None},
    )
    panel._new_labels_btn.click()
    assert viewer.layers[-1].data.shape == image.data.shape[1:]
    assert "displayed_xarray" not in viewer.layers[-1].metadata

    image.data = sample_voxeldata_3dt.values
    # The labels cover a single volume, whatever the leading axis of the image.
    for dim in ("time", "component"):
        image.metadata["displayed_xarray"] = sample_voxeldata_3dt.rename({"time": dim})
        panel._new_labels_btn.click()
        for key in ("displayed_xarray", "source_xarray"):
            template = viewer.layers[-1].metadata[key]
            assert template.dims == ("k", "j", "i")
            assert dim not in template.coords
            assert template.dtype == np.int32
            assert not template.values.any()
            np.testing.assert_allclose(
                template.vd.voxel_to_world, sample_voxeldata_3dt.vd.voxel_to_world
            )


@pytest.mark.parametrize("axis", ["time", "component"])
def test_layer_selection_refreshes_mouse_trace_once(
    viewer, panel, sample_voxeldata_3dt, monkeypatch, qapp, axis
):
    """Selecting another layer redraws the mouse trace once, with its own x-axis.

    Regression test: the redraw used to run once per changed setting, the first
    time with the previous layer's x-axis.
    """
    data = sample_voxeldata_3dt.rename({"time": axis})
    target = viewer.add_image(data.values, metadata={"displayed_xarray": data})
    viewer.add_image(
        sample_voxeldata_3dt.values, metadata={"displayed_xarray": sample_voxeldata_3dt}
    )

    qapp.processEvents()
    plotter = SignalPlotter(viewer)
    # Wire a plotter without docking it, to avoid tearing a dock down.
    monkeypatch.setattr(panel, "_plotter", plotter)
    plotter.set_xaxis_dim(panel._xaxis_combo.currentText())
    qapp.processEvents()
    plotter._cursor_pos = np.zeros(4)
    redraws = []

    def record_redraw():
        redraws.append((plotter._current_layer, plotter._xaxis_dim))

    monkeypatch.setattr(plotter, "_update_plot", record_redraw)
    viewer.layers.selection.active = target
    qapp.processEvents()
    assert redraws == [(target, axis)]
