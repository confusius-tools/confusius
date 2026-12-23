"""Unit tests for the SavePanel widget.

Saving tests drive the panel like a user (pick layers, type a path, click Save), wait
for the background `thread_worker`, and load the file it wrote.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from qtpy.QtCore import Qt
from qtpy.QtWidgets import QComboBox, QFormLayout, QLineEdit

import confusius._napari._data._save_panel as save_module
from confusius._napari._data._save_panel import SavePanel
from confusius._napari._signals._panel import SignalPanel
from confusius.io import load
from confusius.plotting.napari import draw_napari_labels, plot_napari


@pytest.fixture
def save_panel(viewer):
    """Return a SavePanel attached to `viewer`."""
    return SavePanel(viewer)


@pytest.fixture
def notifications(notification_spy) -> dict[str, list[str]]:
    """Messages the panel reports as napari info and error notifications."""
    return notification_spy(save_module, "info", "error")


def _save(panel: SavePanel, qtbot, path) -> None:
    """Type `path` into the panel, click Save, and wait for the save to finish.

    Parameters
    ----------
    panel : SavePanel
        Panel whose selected layer is saved.
    qtbot : pytestqt.qtbot.QtBot
        Qt test helper used to wait for the background worker.
    path : pathlib.Path
        Output path.
    """
    panel._path_edit.setText(str(path))
    panel._save_btn.click()
    qtbot.waitUntil(panel._path_edit.isEnabled, timeout=10_000)


def test_layer_fields_align_with_output_row(save_panel, qtbot):
    """Layer selectors line up with the output path field and grow with the panel."""
    qtbot.addWidget(save_panel)
    save_panel.resize(420, 300)
    save_panel.show()

    form = save_panel.findChild(QFormLayout)
    path = save_panel.findChild(QLineEdit)
    layer, template = save_panel.findChildren(QComboBox)

    for field in (layer, template):
        assert form.labelForField(field).geometry().left() == path.geometry().left()
    assert layer.geometry().left() == template.geometry().left()
    assert layer.width() == template.width()

    initial_width = layer.width()
    save_panel.resize(520, 300)
    assert layer.width() == template.width() == initial_width + 100


def test_save_button_requires_layer_and_output_path(
    viewer, save_panel, sample_voxeldata_3d
):
    """Save is enabled only with both a layer and a non-blank output path."""
    assert not save_panel._save_btn.isEnabled()
    save_panel._path_edit.setText("output.nii.gz")
    assert not save_panel._save_btn.isEnabled()
    plot_napari(sample_voxeldata_3d, viewer=viewer)
    assert save_panel._save_btn.isEnabled()
    save_panel._path_edit.setText("   ")
    assert not save_panel._save_btn.isEnabled()
    save_panel._path_edit.setText("output.zarr")
    assert save_panel._save_btn.isEnabled()
    viewer.layers.clear()
    assert not save_panel._save_btn.isEnabled()


def test_save_writes_layer_and_ignores_layer_changes_while_busy(
    viewer, save_panel, qtbot, tmp_path, sample_voxeldata_3d, notifications
):
    """Save writes the layer; renaming or removing layers meanwhile keeps it locked."""
    plot_napari(sample_voxeldata_3d, viewer=viewer)
    path = tmp_path / "output.zarr"
    save_panel._path_edit.setText(str(path))

    save_panel._save_btn.click()
    # The worker reports back through the Qt event loop, which has not run yet.
    assert not save_panel._save_btn.isEnabled()
    viewer.layers[0].name = "Renamed while saving"
    assert not save_panel._save_btn.isEnabled()
    viewer.layers.clear()
    assert not save_panel._save_btn.isEnabled()
    qtbot.waitUntil(save_panel._path_edit.isEnabled, timeout=10_000)

    assert notifications["info"] == [f"Saved to {path}"]
    assert notifications["error"] == []
    loaded = load(path)
    npt.assert_array_equal(loaded.values, sample_voxeldata_3d.values)
    npt.assert_allclose(loaded.vd.voxel_to_world, sample_voxeldata_3d.vd.voxel_to_world)
    # Unlocked, but there is no layer left to save.
    assert not save_panel._save_btn.isEnabled()
    plot_napari(sample_voxeldata_3d, viewer=viewer)
    assert save_panel._save_btn.isEnabled()


def test_drawn_labels_are_saved_on_the_image_grid(
    viewer,
    save_panel,
    qtbot,
    tmp_path,
    sample_voxeldata_3d,
    sample_voxeldata_3dt,
    notifications,
):
    """Labels drawn over an image keep its grid, from a template or the layer state."""
    _, [image_4d] = plot_napari(sample_voxeldata_3dt, viewer=viewer)
    _, [image_3d] = plot_napari(sample_voxeldata_3d, viewer=viewer)
    SignalPanel(viewer)._new_labels_btn.click()
    labels = viewer.layers["Labels (3D)"]
    painted = np.zeros(labels.data.shape, dtype=np.int32)
    painted[1, 2, 3] = 7
    labels.data = painted
    save_panel._layer_combo.setCurrentText(labels.name)

    # A 4D template lends its spatial grid, a 3D one its whole grid, and without a
    # template the grid is rebuilt from the layer scale and translate.
    for template in (image_4d, image_3d, None):
        if template is None:
            save_panel._template_combo.setCurrentIndex(-1)
        else:
            save_panel._template_combo.setCurrentText(template.name)
        path = tmp_path / f"labels_{template.name if template else 'none'}.zarr"
        _save(save_panel, qtbot, path)

        loaded = load(path)
        assert loaded.dims == ("k", "j", "i")
        npt.assert_array_equal(loaded.values, painted)
        npt.assert_allclose(
            loaded.vd.voxel_to_world, sample_voxeldata_3dt.vd.voxel_to_world
        )
        assert loaded.vd.world_units == "mm"
        # Only a template carries DataArray attributes.
        assert ("long_name" in loaded.attrs) is (template is not None)
    assert notifications["error"] == []


def test_drawn_labels_as_own_template_keep_source_grid(
    viewer, save_panel, qtbot, tmp_path, sample_voxeldata_3d_oblique
):
    """Selecting the labels themselves must not save the resampled display grid."""
    background = sample_voxeldata_3d_oblique
    _, labels = draw_napari_labels(background, viewer=viewer)
    np.asarray(labels.data)[...] = 7
    save_panel._layer_combo.setCurrentText(labels.name)
    save_panel._template_combo.setCurrentText(labels.name)
    assert save_panel._template_combo.currentData() is labels
    path = tmp_path / "labels.nii.gz"
    _save(save_panel, qtbot, path)

    saved = load(path)
    npt.assert_array_equal(saved.values, np.full(background.shape, 7, dtype=np.int32))
    npt.assert_allclose(saved.vd.voxel_to_world, background.vd.voxel_to_world)


def test_image_as_own_template_saves_replaced_data(
    viewer, save_panel, qtbot, tmp_path, sample_voxeldata_3d
):
    """An image processed in the viewer is saved, not the array it was opened from."""
    _, [image] = plot_napari(sample_voxeldata_3d, viewer=viewer)
    processed = np.asarray(sample_voxeldata_3d) * 2 + 1
    image.data = processed  # ty: ignore[invalid-assignment]
    save_panel._layer_combo.setCurrentText(image.name)
    save_panel._template_combo.setCurrentText(image.name)
    assert save_panel._template_combo.currentData() is image
    path = tmp_path / "image.zarr"
    _save(save_panel, qtbot, path)

    saved = load(path)
    npt.assert_array_equal(saved.values, processed)
    npt.assert_allclose(saved.vd.voxel_to_world, sample_voxeldata_3d.vd.voxel_to_world)


def test_loaded_layers_are_saved_from_their_source_with_label_edits(
    viewer,
    save_panel,
    qtbot,
    tmp_path,
    sample_voxeldata_3d_oblique,
    sample_roi_labels,
    notifications,
):
    """Loaded data is saved on its own grid, with the labels painted on its layer."""
    _, [oblique] = plot_napari(sample_voxeldata_3d_oblique, viewer=viewer)
    assert oblique.data.shape != sample_voxeldata_3d_oblique.shape
    _, [labels] = plot_napari(sample_roi_labels, viewer=viewer, layer_type="labels")
    painted = np.array(labels.data)
    painted[3, 0, 0] = 5
    # A new array, unlike in-place painting, leaves the layer metadata untouched, so
    # the edit can only reach the file through the labels-aware save.
    labels.data = painted  # ty: ignore[invalid-assignment]
    save_panel._template_combo.setCurrentIndex(-1)

    save_panel._layer_combo.setCurrentText(oblique.name)
    _save(save_panel, qtbot, tmp_path / "oblique.zarr")
    save_panel._layer_combo.setCurrentText(labels.name)
    _save(save_panel, qtbot, tmp_path / "labels.zarr")

    xr.testing.assert_identical(
        load(tmp_path / "oblique.zarr").compute(), sample_voxeldata_3d_oblique
    )
    expected = sample_roi_labels.values.copy()
    expected[3, 0, 0] = 5
    saved_labels = load(tmp_path / "labels.zarr")
    assert saved_labels.dtype == sample_roi_labels.dtype
    npt.assert_array_equal(saved_labels.values, expected)
    npt.assert_allclose(
        saved_labels.vd.voxel_to_world, sample_roi_labels.vd.voxel_to_world
    )
    assert notifications["error"] == []


def test_invalid_saves_report_an_error_and_unlock_the_panel(
    viewer, save_panel, qtbot, tmp_path, sample_voxeldata_3dt, notifications
):
    """Missing inputs, bad paths, and failed writes are reported, not raised."""
    # Enter in the path field saves even when the Save button is disabled.
    qtbot.keyClick(save_panel._path_edit, Qt.Key.Key_Return)
    save_panel._path_edit.setText(str(tmp_path / "out.zarr"))
    qtbot.keyClick(save_panel._path_edit, Qt.Key.Key_Return)

    _, [image] = plot_napari(sample_voxeldata_3dt, viewer=viewer)
    viewer.add_labels(np.zeros((2, 3), dtype=np.int32), name="mismatched")
    save_panel._layer_combo.setCurrentText("mismatched")
    save_panel._path_edit.setText(str(tmp_path / "out.tif"))
    save_panel._save_btn.click()
    save_panel._template_combo.setCurrentText(image.name)
    _save(save_panel, qtbot, tmp_path / "out.zarr")

    assert notifications["error"] == [
        "Please specify an output path.",
        "No layer selected.",
        "Unsupported file extension. Use one of: .nii.gz, .nii, .zarr.",
        (
            "Shape mismatch: 'mismatched' has shape (2, 3) but template "
            f"'{image.name}' has shape (10, 4, 6, 8)."
        ),
    ]

    # Writing below a regular file fails in the worker.
    blocker = tmp_path / "blocker"
    blocker.touch()
    save_panel._layer_combo.setCurrentText(image.name)
    save_panel._template_combo.setCurrentIndex(-1)
    save_panel._path_edit.setText(str(blocker / "out.zarr"))
    # napari also re-raises worker errors in the event loop, for its own handler.
    with qtbot.capture_exceptions() as reraised:
        save_panel._save_btn.click()
        qtbot.waitUntil(lambda: len(notifications["error"]) == 5, timeout=10_000)

    assert len(reraised) == 1
    assert str(reraised[0][1]) == notifications["error"][-1]
    assert notifications["info"] == []
    assert not (tmp_path / "out.zarr").exists()
    assert save_panel._save_btn.isEnabled()


def test_labels_with_another_shape_report_an_error(
    viewer, save_panel, tmp_path, sample_voxeldata_3d, notifications
):
    """A cropped labels layer is reported by the panel, not raised from its slot."""
    _, labels = draw_napari_labels(sample_voxeldata_3d, viewer=viewer)
    cropped = np.ones(labels.data.shape, dtype=np.int32)[..., :-1]
    labels.data = cropped  # ty: ignore[invalid-assignment]
    save_panel._layer_combo.setCurrentText(labels.name)
    save_panel._template_combo.setCurrentIndex(-1)
    path = tmp_path / "labels.nii.gz"
    save_panel._path_edit.setText(str(path))
    save_panel._save_btn.click()

    assert notifications["error"] == [
        "labels_layer shape does not match its voxel grid."
    ]
    assert notifications["info"] == []
    assert not path.exists()
    assert save_panel._save_btn.isEnabled()
