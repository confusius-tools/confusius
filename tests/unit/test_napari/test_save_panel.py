"""Unit tests for the SavePanel DataArray reconstruction."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
from numpy.testing import assert_allclose
from qtpy.QtWidgets import QComboBox, QFormLayout, QLineEdit

import confusius._napari._data._save_panel as save_module
from confusius.plotting.napari import plot_napari
from confusius.validation import validate_voxeldata
from confusius.xarray import create_voxeldata


@pytest.fixture
def viewer(make_napari_viewer):
    return make_napari_viewer()


@pytest.fixture
def save_panel(viewer):
    from confusius._napari._data._save_panel import SavePanel

    return SavePanel(viewer)


@pytest.fixture
def labels_layer(viewer, sample_voxeldata_3dt):
    """A user-drawn 3D labels layer created from the signals panel button."""
    from confusius._napari._signals._panel import SignalPanel

    plot_napari(sample_voxeldata_3dt, viewer=viewer)
    SignalPanel(viewer)._create_labels_layer()
    return viewer.layers["Labels (3D)"]


def test_layer_fields_align_with_output_row(save_panel, qtbot):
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


def test_layer_changes_do_not_enable_save_while_busy(
    viewer, save_panel, sample_voxeldata_3d, tmp_path, monkeypatch
):
    worker = MagicMock()
    save_data = MagicMock(return_value=worker)
    monkeypatch.setattr(save_module, "_save_data", save_data)
    monkeypatch.setattr(save_module, "show_info", MagicMock())
    plot_napari(sample_voxeldata_3d, viewer=viewer)
    path = tmp_path / "output.nii.gz"
    save_panel._path_edit.setText(str(path))
    save_panel._save_btn.click()
    worker.start.assert_called_once()
    assert not save_panel._save_btn.isEnabled()
    viewer.layers[0].name = "Renamed while saving"
    assert not save_panel._save_btn.isEnabled()
    viewer.layers.clear()
    assert not save_panel._save_btn.isEnabled()
    worker.returned.connect.call_args.args[0](path)
    assert not save_panel._save_btn.isEnabled()
    plot_napari(sample_voxeldata_3d, viewer=viewer)
    assert save_panel._save_btn.isEnabled()


class TestBuildDataArray:
    def test_template_from_4d_image_yields_valid_voxeldata(
        self, viewer, save_panel, labels_layer, sample_voxeldata_3dt
    ):
        save_panel._layer_combo.setCurrentText(labels_layer.name)
        save_panel._template_combo.setCurrentText(viewer.layers[0].name)
        da = save_panel._build_da()
        validate_voxeldata(da)
        assert da.dims == ("k", "j", "i")
        assert da.vd.spacing == sample_voxeldata_3dt.isel(time=0).vd.spacing
        assert da.vd.origin == sample_voxeldata_3dt.isel(time=0).vd.origin

    def test_reconstruct_without_template_yields_valid_voxeldata(
        self, save_panel, labels_layer, sample_voxeldata_3dt
    ):
        save_panel._layer_combo.setCurrentText(labels_layer.name)
        save_panel._template_combo.setCurrentIndex(-1)
        da = save_panel._build_da()
        validate_voxeldata(da)
        assert da.dims == ("k", "j", "i")
        assert da.vd.spacing == sample_voxeldata_3dt.isel(time=0).vd.spacing
        assert da.vd.origin == sample_voxeldata_3dt.isel(time=0).vd.origin
        assert (
            da.coords["x"].attrs["units"]
            == sample_voxeldata_3dt.coords["x"].attrs["units"]
        )

    def test_oblique_layer_is_saved_on_its_own_grid(self, viewer, save_panel):
        """Without a template, oblique data is saved as loaded, not as displayed."""
        angle = np.deg2rad(20)
        affine = np.eye(4)
        affine[:3, :3] = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0],
                [np.sin(angle), np.cos(angle), 0],
                [0, 0, 1],
            ]
        ) @ np.diag([0.4, 0.1, 0.1])
        volume = create_voxeldata(
            np.random.default_rng(0).random((4, 6, 8)),
            dims=("k", "j", "i"),
            voxel_to_world=affine,
            name="oblique",
        )
        _, layers = plot_napari(volume, viewer=viewer)
        assert layers[0].data.shape != volume.shape

        save_panel._layer_combo.setCurrentText(layers[0].name)
        save_panel._template_combo.setCurrentIndex(-1)
        da = save_panel._build_da()

        assert_allclose(da.vd.voxel_to_world, affine)
        assert_allclose(da.values, volume.values)
