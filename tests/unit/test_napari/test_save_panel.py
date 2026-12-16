"""Unit tests for the SavePanel DataArray reconstruction."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
import pytest
import xarray as xr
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


class TestOblique:
    """Layers are saved on the grid of oblique data, not on its resampled display.

    These tests use a headless `ViewerModel`, since a `Viewer` needs OpenGL.
    """

    @pytest.fixture
    def model(self):
        from napari.components import ViewerModel

        return ViewerModel()

    @pytest.fixture
    def recording(self, sample_voxeldata_3d_oblique):
        """Oblique 3D+t recording whose values are linear in world coordinates."""
        volume = sample_voxeldata_3d_oblique
        return create_voxeldata(
            np.stack([volume.values, volume.values]),
            dims=("time", "k", "j", "i"),
            time=xr.DataArray([0.0, 0.5], dims=("time",), attrs={"units": "s"}),
            voxel_to_world=volume.vd.voxel_to_world,
            attrs={"long_name": "Intensity", "units": "a.u."},
        )

    @staticmethod
    def _paint(layer) -> None:
        painted = np.asarray(layer.data)
        painted[..., : painted.shape[-1] // 2] = 3
        layer.refresh()

    def test_signals_panel_labels_are_saved_on_source_grid(
        self, model, qtbot, recording, tmp_path
    ):
        from confusius._napari._io._writers import write_zarr_labels
        from confusius._napari._signals._panel import SignalPanel
        from confusius.io import load
        from confusius.plotting import extract_labels_from_layer

        plot_napari(recording, viewer=model)
        panel = SignalPanel(model)
        qtbot.addWidget(panel)
        panel._create_labels_layer()
        layer = model.layers["Labels (3D)"]
        assert layer.data.shape != recording.shape[1:]
        self._paint(layer)

        path = tmp_path / "labels.zarr"
        write_zarr_labels(str(path), layer.data, {"metadata": layer.metadata})

        saved = load(path).compute()
        source = recording.isel(time=0)
        assert saved.shape == source.shape
        assert_allclose(saved.vd.voxel_to_world, source.vd.voxel_to_world)
        expected = extract_labels_from_layer(layer, source)
        np.testing.assert_array_equal(saved.values, expected.sum("mask").values)
        assert set(np.unique(saved.values)) == {0, 3}

    @pytest.mark.parametrize("template_is_4d", [False, True])
    def test_labels_with_template_are_saved_on_source_grid(
        self, model, qtbot, recording, template_is_4d
    ):
        from confusius._napari._data._save_panel import SavePanel
        from confusius.plotting import extract_labels_from_layer

        template = recording if template_is_4d else recording.isel(time=0)
        _, [image] = plot_napari(template, viewer=model)
        spatial_shape = image.data.shape[-3:]
        assert spatial_shape != recording.shape[1:]
        labels = model.add_labels(np.zeros(spatial_shape, dtype=np.int32))
        self._paint(labels)
        panel = SavePanel(model)
        qtbot.addWidget(panel)
        panel._layer_combo.setCurrentText(labels.name)
        panel._template_combo.setCurrentText(image.name)

        da = panel._build_da()
        assert da is not None

        source = recording.isel(time=0)
        validate_voxeldata(da)
        assert da.dims == ("k", "j", "i")
        assert_allclose(da.vd.voxel_to_world, source.vd.voxel_to_world)
        # `extract_labels_from_layer` reads the layer's own metadata, so give it the
        # template's displayed grid.
        labels.metadata["displayed_xarray"] = image.metadata["displayed_xarray"].isel(
            dict.fromkeys(image.metadata["displayed_xarray"].dims[:-3], 0)
        )
        expected = extract_labels_from_layer(labels, source)
        np.testing.assert_array_equal(da.values, expected.sum("mask").values)
        assert np.issubdtype(da.dtype, np.integer)
        assert da.attrs == {}

    def test_image_with_template_is_saved_on_source_grid(
        self, model, qtbot, recording
    ):
        from confusius._napari._data._save_panel import SavePanel

        source = recording.isel(time=0)
        _, [image] = plot_napari(source, viewer=model)
        # An image layer without DataArray, on the template's displayed grid.
        copy = model.add_image(np.asarray(image.data), name="copy")
        panel = SavePanel(model)
        qtbot.addWidget(panel)
        panel._layer_combo.setCurrentText(copy.name)
        panel._template_combo.setCurrentText(image.name)

        da = panel._build_da()
        assert da is not None

        assert da.shape == source.shape
        assert_allclose(da.vd.voxel_to_world, source.vd.voxel_to_world)
        assert da.attrs == source.attrs
        # Linear interpolation reproduces a field linear in world coordinates, away
        # from the edges where the displayed grid holds fill values.
        assert_allclose(da.values[1:-1, 1:-1, 1:-1], source.values[1:-1, 1:-1, 1:-1])

    def test_axis_aligned_template_keeps_painted_values(
        self, model, qtbot, sample_voxeldata_3dt
    ):
        from confusius._napari._data._save_panel import SavePanel

        _, [image] = plot_napari(sample_voxeldata_3dt, viewer=model)
        labels = model.add_labels(np.zeros(image.data.shape[1:], dtype=np.int32))
        self._paint(labels)
        panel = SavePanel(model)
        qtbot.addWidget(panel)
        panel._layer_combo.setCurrentText(labels.name)
        panel._template_combo.setCurrentText(image.name)

        da = panel._build_da()
        assert da is not None

        np.testing.assert_array_equal(da.values, labels.data)
        assert_allclose(
            da.vd.voxel_to_world, sample_voxeldata_3dt.isel(time=0).vd.voxel_to_world
        )
        assert da.attrs == {}
