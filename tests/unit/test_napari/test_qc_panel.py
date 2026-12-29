"""Unit tests for the QCPanel widget.

Tests drive the panel like a user (tick metrics, click Compute) and wait for the
background `thread_worker` to hand its results back to the viewer. Navigating from
the carpet plot is tested in `test_click_to_navigate.py`.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

import confusius._napari._qc._panel as qc_module
from confusius._napari._qc._panel import QCPanel
from confusius._napari._signals._store import SignalStore
from confusius.plotting import plot_napari
from confusius.qc import compute_cv, compute_dvars, compute_tsnr
from confusius.xarray import create_voxeldata


@pytest.fixture
def errors(notification_spy) -> list[str]:
    """Messages the panel reports as napari error notifications."""
    return notification_spy(qc_module, "error")["error"]


def _compute(
    panel: QCPanel,
    qtbot,
    *,
    dvars: bool = False,
    carpet: bool = False,
    tsnr: bool = False,
    cv: bool = False,
) -> None:
    """Tick the requested metrics, click Compute and wait for the results.

    Parameters
    ----------
    panel : QCPanel
        Panel to compute with.
    qtbot : pytestqt.qtbot.QtBot
        Qt test helper used to wait for the background worker.
    dvars : bool, default: False
        Whether to compute DVARS.
    carpet : bool, default: False
        Whether to draw the carpet plot.
    tsnr : bool, default: False
        Whether to compute the tSNR map.
    cv : bool, default: False
        Whether to compute the CV map.
    """
    panel._dvars_check.setChecked(dvars)
    panel._carpet_check.setChecked(carpet)
    panel._tsnr_check.setChecked(tsnr)
    panel._cv_check.setChecked(cv)
    panel._compute_btn.click()
    # The button is disabled while the worker runs and re-enabled once its results
    # have been handled.
    qtbot.waitUntil(panel._compute_btn.isEnabled, timeout=10_000)


def test_compute_stores_dvars_and_adds_spatial_maps(
    viewer, qtbot, sample_voxeldata_3dt, errors
):
    """DVARS goes to the signal store; tSNR and CV maps are added as world layers."""
    plot_napari(
        sample_voxeldata_3dt,
        viewer=viewer,
        name="pwd",
        show_colorbar=False,
        show_scale_bar=False,
    )
    axis_labels = viewer.dims.axis_labels
    store = SignalStore()
    opened: list[bool] = []
    panel = QCPanel(
        viewer, signal_store=store, show_signal_plot=lambda: opened.append(True)
    )

    _compute(panel, qtbot, dvars=True, tsnr=True, cv=True)

    assert errors == []
    [dvars] = store.stored_signals()
    assert dvars.name == "DVARS (pwd)"
    npt.assert_array_equal(dvars.x, sample_voxeldata_3dt["time"].values)
    npt.assert_allclose(dvars.y, compute_dvars(sample_voxeldata_3dt).values)
    assert opened == [True]
    assert not panel._show_btn.isHidden()
    for name, expected in (
        ("pwd — tSNR", compute_tsnr(sample_voxeldata_3dt)),
        ("pwd — CV", compute_cv(sample_voxeldata_3dt)),
    ):
        layer = viewer.layers[name]
        npt.assert_allclose(layer.data, expected.values)
        npt.assert_allclose(layer.scale, [0.2, 0.1, 0.05])
        npt.assert_allclose(layer.translate, [1.0, 2.0, 3.0])
    # Adding the 3D maps must not relabel the viewer's time slider.
    assert viewer.dims.axis_labels == axis_labels

    # Recomputing after the layer's data changed (as registration does) updates the
    # stored trace instead of adding a second one.
    viewer.layers["pwd"].metadata["source_xarray"] = sample_voxeldata_3dt * 2
    _compute(panel, qtbot, dvars=True)

    [recomputed] = store.stored_signals()
    npt.assert_allclose(recomputed.y, compute_dvars(sample_voxeldata_3dt * 2).values)
    assert opened == [True, True]

    # "Show QC plots" reopens the signal plot only while the trace is stored.
    panel._show_btn.click()
    assert opened == [True, True, True]
    store.remove_signals([recomputed.id])
    panel._show_btn.click()
    assert opened == [True, True, True]

    # A panel without a signal store computes DVARS without storing it anywhere.
    _compute(QCPanel(viewer), qtbot, dvars=True)
    assert errors == []
    assert store.stored_signals() == []


def test_compute_rejects_layer_without_dataarray(viewer, errors):
    """A layer not loaded through ConfUSIus has nothing to compute QC metrics on."""
    viewer.add_image(np.zeros((10, 4, 6, 8)), name="plain")
    panel = QCPanel(viewer)

    panel._compute_btn.click()

    assert errors == [
        (
            "Selected layer has no DataArray metadata. "
            "Load the file using the Data panel or the File menu."
        )
    ]
    assert panel._compute_btn.isEnabled()


def test_closing_the_dock_before_the_deferred_resize_is_harmless(viewer, qtbot):
    """The deferred dock resize does nothing once its dock is gone.

    Regression test: closing the QC Plots dock within 200 ms of opening it raised
    "wrapped C/C++ object ... has been deleted" from the deferred resize.
    """
    panel = QCPanel(viewer)
    qc_plots = panel._ensure_qc_plots()

    viewer.window.remove_dock_widget(qc_plots)
    # pytest-qt fails the test on an exception raised in a Qt callback.
    qtbot.wait(250)

    assert qc_plots.parent() is None


def test_oblique_recording_metrics_are_computed_on_its_own_grid(
    viewer, qtbot, sample_voxeldata_3d_oblique, errors
):
    """tSNR and CV maps come from the recording itself, not its resampled display."""
    volume = sample_voxeldata_3d_oblique
    offsets = np.random.default_rng(0).random(5)
    recording = create_voxeldata(
        volume.values[None] + offsets[:, None, None, None],
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(np.arange(5.0), dims=("time",), attrs={"units": "s"}),
        voxel_to_world=volume.vd.voxel_to_world,
    )
    _, [layer] = plot_napari(recording, viewer=viewer, name="rec")
    assert layer.data.shape[1:] != volume.shape

    _compute(QCPanel(viewer), qtbot, tsnr=True, cv=True)

    assert errors == []
    for name, metric in (("tSNR", compute_tsnr), ("CV", compute_cv)):
        source = viewer.layers[f"rec — {name}"].metadata["source_xarray"]
        npt.assert_allclose(source.vd.voxel_to_world, volume.vd.voxel_to_world)
        npt.assert_allclose(source.values, metric(recording).values)


def test_compute_falls_back_to_displayed_array_without_source(
    viewer, qtbot, sample_voxeldata_3dt, errors
):
    """A layer whose source array is `None` is computed on the array it displays."""
    viewer.add_image(
        sample_voxeldata_3dt.values,
        name="pwd",
        metadata={"displayed_xarray": sample_voxeldata_3dt, "source_xarray": None},
    )

    _compute(QCPanel(viewer), qtbot, tsnr=True)

    assert errors == []
    npt.assert_allclose(
        viewer.layers["pwd — tSNR"].data, compute_tsnr(sample_voxeldata_3dt).values
    )
