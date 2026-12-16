"""Unit tests for the DataPanel widget.

Loading tests drive the panel like a user (type a path, click Load) and wait for the
background `thread_worker` to hand its arrays back to the viewer.
"""

from __future__ import annotations

import dask.array as da
import numpy as np
import numpy.testing as npt
import pytest
import voxeldata
import xarray as xr
from napari.layers import Image, Labels

import confusius._napari._data._load_panel as load_module
from confusius._napari._data._load_panel import DataPanel


@pytest.fixture
def data_panel(viewer):
    return DataPanel(viewer)


@pytest.fixture
def errors(notification_spy) -> list[str]:
    """Messages the panel reports as napari error notifications."""
    return notification_spy(load_module, "error")["error"]


def test_load_button_requires_nonempty_path(data_panel):
    assert not data_panel._load_btn.isEnabled()
    data_panel._path_edit.setText("scan.nii.gz")
    assert data_panel._load_btn.isEnabled()
    data_panel._path_edit.setText("   ")
    assert not data_panel._load_btn.isEnabled()


def test_video_paths_open_in_video_viewer_without_lazy_option(
    data_panel, viewer, tmp_path, monkeypatch, errors
):
    """Videos go to the video viewer; lazy loading is offered for fUSI data only."""
    paths = [tmp_path / f"clip{suffix}" for suffix in (".mp4", ".mov", ".avi", ".MP4")]
    opened = []
    monkeypatch.setattr(data_panel.video_panel, "add_video", opened.append)
    data_panel._compute_check.setChecked(True)

    for path in paths:
        data_panel._path_edit.setText(str(path))
        assert not data_panel._compute_check.isEnabled()
        data_panel._load_btn.click()

    assert opened == paths
    # The fUSI loader would have reported these missing files.
    assert errors == []
    assert len(viewer.layers) == 0
    data_panel._path_edit.setText("scan.nii.gz")
    assert data_panel._compute_check.isEnabled()
    assert data_panel._compute_check.isChecked()


def test_load_adds_one_layer_per_stored_variable_in_world_space(
    data_panel, viewer, qtbot, tmp_path, sample_voxeldata_3d, sample_roi_labels
):
    """Clicking Load adds the store's arrays as image and labels layers."""
    path = tmp_path / "pair.zarr"
    voxeldata.save(
        xr.Dataset({"power": sample_voxeldata_3d, "labels": sample_roi_labels}), path
    )

    data_panel._path_edit.setText(str(path))
    data_panel._load_btn.click()
    # The panel is locked while the worker runs.
    assert not data_panel._load_btn.isEnabled()
    assert not data_panel._path_edit.isEnabled()
    qtbot.waitUntil(data_panel._path_edit.isEnabled, timeout=10_000)

    assert data_panel._load_btn.isEnabled()
    image, labels = viewer.layers
    assert isinstance(image, Image)
    assert isinstance(labels, Labels)
    # Loaded into memory unless "Load lazily" is checked.
    assert isinstance(image.data, np.ndarray)
    npt.assert_array_equal(image.data, sample_voxeldata_3d.values)
    npt.assert_array_equal(labels.data, sample_roi_labels.values)
    for layer in (image, labels):
        npt.assert_allclose(layer.scale, [0.2, 0.1, 0.05])
        npt.assert_allclose(layer.translate, [1.0, 2.0, 3.0])

    viewer.layers.clear()
    data_panel._compute_check.setChecked(True)
    data_panel._load_btn.click()
    qtbot.waitUntil(data_panel._path_edit.isEnabled, timeout=10_000)

    image, labels = viewer.layers
    assert isinstance(image.data, da.Array)
    npt.assert_array_equal(image.data, sample_voxeldata_3d.values)


def test_atlas_displacement_field_is_not_loaded(
    data_panel, viewer, qtbot, tmp_path, sample_voxeldata_3d
):
    """A nonlinear atlas's `world_to_base` field isn't added as a layer."""
    path = tmp_path / "atlas.zarr"
    voxeldata.save(
        xr.Dataset(
            {"template": sample_voxeldata_3d, "world_to_base": sample_voxeldata_3d}
        ),
        path,
    )

    data_panel._path_edit.setText(str(path))
    data_panel._load_btn.click()
    qtbot.waitUntil(data_panel._path_edit.isEnabled, timeout=10_000)

    assert [layer.name for layer in viewer.layers] == ["atlas.zarr"]


def test_failed_load_reports_error_and_unlocks_panel(
    data_panel, viewer, qtbot, tmp_path, errors
):
    """A missing path or an unreadable file shows an error and keeps the panel usable."""
    missing = tmp_path / "missing.nii.gz"
    data_panel._path_edit.setText(str(missing))
    data_panel._load_btn.click()
    assert errors == [f"Path not found: {missing}"]
    assert data_panel._load_btn.isEnabled()

    unreadable = tmp_path / "unreadable.nii.gz"
    unreadable.write_bytes(b"not a NIfTI file")
    data_panel._path_edit.setText(str(unreadable))
    # napari also re-raises worker errors in the event loop, for its own handler.
    with qtbot.capture_exceptions() as reraised:
        data_panel._load_btn.click()
        assert not data_panel._load_btn.isEnabled()
        qtbot.waitUntil(lambda: len(errors) == 2, timeout=10_000)

    assert len(reraised) == 1
    assert str(reraised[0][1]) == errors[1]
    assert data_panel._load_btn.isEnabled()
    assert len(viewer.layers) == 0
