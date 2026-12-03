"""Unit tests for confusius._napari._readers module.

Reader functions are plain Python, no napari viewer required. Gate tests verify the
None-vs-callable contract; LayerData tests verify that the
scale/translate/axis_labels/units/colormap values produced for napari are physically
correct.
"""

import warnings
from pathlib import Path

import dask.array as da
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from dask.callbacks import Callback
from napari.layers import Image
from voxeldata.geometry import has_axis_aligned_voxel_to_world_index

from confusius._napari._io._readers import (
    read_iconeus_raw,
    read_nifti,
    read_scan,
    read_zarr,
)
from confusius.io.loadsave import save
from confusius.xarray import create_voxeldata

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def zarr_3d_path(tmp_path: Path, sample_voxeldata_3d: xr.DataArray) -> Path:
    """Zarr store built from the shared sample_voxeldata_3d fixture."""
    path = tmp_path / "vol3d.zarr"
    save(sample_voxeldata_3d, path)
    return path


@pytest.fixture
def zarr_4d_path(tmp_path: Path, sample_voxeldata_3dt: xr.DataArray) -> Path:
    """Zarr store built from the shared sample_voxeldata_3dt fixture."""
    path = tmp_path / "vol4d.zarr"
    save(sample_voxeldata_3dt, path)
    return path


@pytest.fixture
def integer_zarr_path(tmp_path: Path, sample_roi_labels: xr.DataArray) -> Path:
    """Zarr store built from the shared sample_roi_labels fixture.

    Carries `roi_labels` and `rgb_lookup` attrs, like a real atlas mask.
    """
    path = tmp_path / "labels.zarr"
    save(sample_roi_labels, path)
    return path


# ---------------------------------------------------------------------------
# Gate logic: None vs callable
# ---------------------------------------------------------------------------


class TestReaderGating:
    """Readers return None for paths they cannot read, so napari tries other plugins."""

    def test_accepts_single_readable_path_and_declines_path_list(
        self,
        float_nifti_path: Path,
        scan_2d_path: Path,
        zarr_3d_path: Path,
        make_iconeus_raw_files,
    ) -> None:
        """A path is claimed when given alone and rejected when given in a list."""
        raw_path, _, _ = make_iconeus_raw_files()
        for get_reader, path in (
            (read_nifti, float_nifti_path),
            (read_scan, scan_2d_path),
            (read_iconeus_raw, raw_path),
            (read_zarr, zarr_3d_path),
        ):
            assert get_reader(str(path)) is not None
            assert get_reader([str(path)]) is None

    @pytest.mark.parametrize(
        ("get_reader", "filename"),
        [
            (read_nifti, "missing.nii.gz"),
            (read_scan, "missing.scan"),
            (read_iconeus_raw, "missing.raw"),
            (read_zarr, "missing.zarr"),
        ],
    )
    def test_declines_missing_path(
        self, tmp_path: Path, get_reader, filename: str
    ) -> None:
        """A path that does not exist is rejected."""
        assert get_reader(str(tmp_path / filename)) is None

    def test_zarr_declines_dir_without_zarr_indicators(self, tmp_path: Path) -> None:
        """Plain directory with no zarr metadata files is rejected."""
        plain_dir = tmp_path / "not_a_store.zarr"
        plain_dir.mkdir()
        assert read_zarr(str(plain_dir)) is None

    def test_zarr_declines_foreign_zarr_store(self, tmp_path: Path) -> None:
        """A structurally valid but non-ConfUSIus Zarr store defers to other plugins."""
        path = tmp_path / "foreign.zarr"
        xr.Dataset({"data": xr.DataArray(np.zeros((4, 6)))}).to_zarr(path)

        assert read_zarr(str(path)) is None

    def test_iconeus_raw_declines_file_without_hraw_sidecar(
        self, tmp_path: Path
    ) -> None:
        """A `.raw` file from another format defers to other plugins."""
        path = tmp_path / "foreign.raw"
        path.write_bytes(bytes(16))
        assert read_iconeus_raw(str(path)) is None


# ---------------------------------------------------------------------------
# LayerData structure
# ---------------------------------------------------------------------------


class TestReaderLayerData:
    """The ReaderFunction returns physically correct napari LayerData."""

    def test_multivariable_store_gives_one_layer_per_variable(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """Every VoxelData variable of a store becomes a layer, images first."""
        import voxeldata

        path = tmp_path / "pair.zarr"
        labels = (sample_voxeldata_3d > sample_voxeldata_3d.mean()).astype("int32")
        # The label map comes first both in the dataset and alphabetically, so only
        # the images-first ordering puts it last.
        voxeldata.save(
            xr.Dataset({"annotation": labels, "power": sample_voxeldata_3d}), path
        )

        reader = read_zarr(str(path))
        assert reader is not None
        layers = reader(str(path))

        assert [(layer[1]["name"], layer[2]) for layer in layers] == [
            ("pair.zarr [power]", "image"),
            ("pair.zarr [annotation]", "labels"),
        ]
        npt.assert_array_equal(layers[0][0], sample_voxeldata_3d.values)
        npt.assert_array_equal(layers[1][0], labels.values)

    def test_3d_store_opens_as_image_layer_in_world_space(
        self, zarr_3d_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """A 3D store gives one gray image layer placed by its spacing and origin."""
        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        [(data, kwargs, layer_type)] = reader(str(zarr_3d_path))

        assert layer_type == "image"
        assert kwargs["name"] == "vol3d.zarr"
        npt.assert_array_equal(data, sample_voxeldata_3d.values)
        # Coords: z=[1.0..1.6 step 0.2], y=[2.0..2.5 step 0.1], x=[3.0..3.35 step 0.05]
        npt.assert_allclose(kwargs["scale"], [0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [1.0, 2.0, 3.0], rtol=1e-5)
        # Layers are positioned in world space, so the sliders show world names.
        assert kwargs["axis_labels"] == ["z", "y", "x"]
        assert kwargs["units"] == ["mm", "mm", "mm"]
        assert kwargs["colormap"] == "gray"
        # Axis-aligned data is displayed as loaded: both arrays kept for downstream
        # panels are the stored one, on its native voxel dims.
        for key in ("xarray", "source_xarray"):
            xr.testing.assert_identical(
                kwargs["metadata"][key].compute(), sample_voxeldata_3d
            )

    def test_nifti_file_opens_as_layer_with_file_values_and_geometry(
        self, float_nifti_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """A NIfTI file gives a layer holding its values at its header geometry."""
        reader = read_nifti(str(float_nifti_path))
        assert reader is not None
        [(data, kwargs, layer_type)] = reader(str(float_nifti_path))

        assert layer_type == "image"
        assert kwargs["name"] == "power_doppler.nii.gz"
        npt.assert_array_equal(data, sample_voxeldata_3d.values)
        # NIfTI headers store the geometry in single precision.
        npt.assert_allclose(kwargs["scale"], [0.2, 0.1, 0.05], rtol=1e-6)
        npt.assert_allclose(kwargs["translate"], [1.0, 2.0, 3.0], rtol=1e-6)
        assert kwargs["axis_labels"] == ["z", "y", "x"]

    def test_scan_file_opens_as_layer_with_file_values_and_geometry(
        self, scan_2d_path: Path, scan_2d: xr.DataArray
    ) -> None:
        """A SCAN file gives a layer holding its frames at its probe geometry."""
        reader = read_scan(str(scan_2d_path))
        assert reader is not None
        [(data, kwargs, layer_type)] = reader(str(scan_2d_path))

        assert layer_type == "image"
        assert kwargs["name"] == "test_2dscan.scan"
        npt.assert_array_equal(data, scan_2d.values)
        # The synthetic file has 0.05 s frames and 0.4 x 0.2 x 0.3 mm voxels
        # (elevation, axial, lateral).
        npt.assert_allclose(kwargs["scale"], [0.05, 0.4, 0.2, 0.3])
        assert kwargs["axis_labels"] == ["time", "z", "y", "x"]
        assert kwargs["units"] == ["s", "mm", "mm", "mm"]

    def test_multipose_data_returns_one_layer_per_pose_with_shared_contrast(
        self, tmp_path: Path, sample_voxeldata_3dt_pose: xr.DataArray
    ) -> None:
        """Readers split poses and aggregate their automatic contrast limits."""
        data = sample_voxeldata_3dt_pose + xr.DataArray(
            [0.0, 100.0], dims="pose", coords={"pose": sample_voxeldata_3dt_pose.pose}
        )
        path = tmp_path / "multipose.zarr"
        save(data, path)

        reader = read_zarr(str(path))
        assert reader is not None
        layers = reader(str(path))

        assert len(layers) == data.sizes["pose"]
        assert [kwargs["name"] for _, kwargs, _ in layers] == [
            "multipose.zarr [pose 0]",
            "multipose.zarr [pose 1]",
        ]
        # Every pose shares the range of the whole recording.
        for _layer_data, kwargs, _layer_type in layers:
            npt.assert_allclose(
                kwargs["contrast_limits"], (data.min().item(), data.max().item())
            )
        for pose, (layer_data, kwargs, layer_type) in enumerate(layers):
            assert layer_type == "image"
            npt.assert_array_equal(layer_data, data.isel(pose=pose).values)
            assert kwargs["metadata"]["source_xarray"].coords["pose"].item() == pose

    def test_4d_store_places_time_first_with_its_spacing_and_units(
        self, zarr_4d_path: Path
    ) -> None:
        """A 4D layer is scaled and translated along time as well as space."""
        reader = read_zarr(str(zarr_4d_path))
        assert reader is not None
        _, kwargs, _ = reader(str(zarr_4d_path))[0]

        # time: origin=10.0 spacing=0.5; z: origin=1.0 spacing=0.2;
        # y: origin=2.0 spacing=0.1; x: origin=3.0 spacing=0.05
        npt.assert_allclose(kwargs["scale"], [0.5, 0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [10.0, 1.0, 2.0, 3.0], rtol=1e-5)
        assert kwargs["axis_labels"] == ["time", "z", "y", "x"]
        assert kwargs["units"] == ["s", "mm", "mm", "mm"]

    def test_oblique_store_is_displayed_on_axis_aligned_grid(
        self, tmp_path: Path, sample_voxeldata_3d_oblique: xr.DataArray
    ) -> None:
        """Oblique data is resampled for display while its source stays untouched."""
        path = tmp_path / "cti.zarr"
        save(sample_voxeldata_3d_oblique, path)

        reader = read_zarr(str(path))
        assert reader is not None
        [(data, kwargs, layer_type)] = reader(str(path))

        assert layer_type == "image"
        assert kwargs["axis_labels"] == ["z", "y", "x"]
        displayed = kwargs["metadata"]["xarray"]
        assert displayed.dims == ("k", "j", "i")
        assert has_axis_aligned_voxel_to_world_index(displayed)
        # The layer shows the resampled array, not the sheared source.
        npt.assert_array_equal(data, displayed.values)
        # The sheared grid extends from its origin towards positive world axes, so
        # the resampled grid starts at the same corner.
        npt.assert_allclose(kwargs["translate"], [10.0, 20.0, 30.0], rtol=1e-5)
        npt.assert_allclose(displayed.vd.voxel_to_world[:3, 3], [10.0, 20.0, 30.0])
        xr.testing.assert_identical(
            kwargs["metadata"]["source_xarray"].compute(), sample_voxeldata_3d_oblique
        )

    def test_colormap_from_attrs(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """Colormap is read from da.attrs['cmap'] when present."""
        path = tmp_path / "colored.zarr"
        save(sample_voxeldata_3d.assign_attrs(cmap="viridis"), path)

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, _ = reader(str(path))[0]

        assert kwargs["colormap"] == "viridis"

    def test_invalid_colormap_falls_back_to_gray(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        sample_voxeldata_3d: xr.DataArray,
    ) -> None:
        """An unrecognized `cmap` attr (e.g. a stringified colormap object from a
        pre-fix sidecar) falls back to 'gray' with a warning instead of crashing."""
        import confusius._utils.napari as napari_utils

        warnings_seen: list[str] = []
        monkeypatch.setattr(napari_utils, "show_warning", warnings_seen.append)

        path = tmp_path / "invalid_cmap.zarr"
        save(
            sample_voxeldata_3d.assign_attrs(
                cmap="<matplotlib.colors.ListedColormap object at 0x0>"
            ),
            path,
        )

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, _ = reader(str(path))[0]

        assert kwargs["colormap"] == "gray"
        assert len(warnings_seen) == 1
        assert "not a valid napari colormap" in warnings_seen[0]

    def test_non_user_warning_is_reemitted(
        self, zarr_3d_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Non-UserWarnings are re-emitted instead of shown as notifications."""
        import confusius._utils.napari as napari_utils

        warnings_seen: list[str] = []
        monkeypatch.setattr(napari_utils, "show_warning", warnings_seen.append)
        build_layer_data = napari_utils.build_napari_layer_data

        def build_with_runtime_warning(*args, **kwargs):
            warnings.warn("dependency warning", RuntimeWarning)
            return build_layer_data(*args, **kwargs)

        monkeypatch.setattr(
            napari_utils, "build_napari_layer_data", build_with_runtime_warning
        )

        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        with pytest.warns(RuntimeWarning, match="dependency warning"):
            reader(str(zarr_3d_path))

        assert warnings_seen == []

    def test_atlas_colormap_does_not_compute_voxels(
        self, tmp_path: Path, sample_roi_labels: xr.DataArray
    ) -> None:
        """Atlas layer construction stays lazy and colors absent regions too."""
        path = tmp_path / "atlas_subset.zarr"
        save(sample_roi_labels.isel(k=slice(0, 2)).chunk({"k": 1}), path)
        executed_tasks: list[object] = []

        with Callback(posttask=lambda *args: executed_tasks.append(args[0])):
            reader = read_zarr(str(path))
            assert reader is not None
            data, kwargs, layer_type = reader(str(path))[0]

        assert executed_tasks == []
        assert isinstance(data, da.Array)
        assert layer_type == "labels"
        # Region 42 is outside the saved subset but still has its atlas color.
        npt.assert_allclose(
            kwargs["colormap"].map(np.array([0, 3, 7, 42, 999])),
            [
                [0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 1.0],
                [1.0, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
        )

    def test_complex_data_is_displayed_as_magnitude(self, tmp_path: Path) -> None:
        """Complex IQ data opens as its magnitude instead of crashing napari."""
        data = (np.arange(24).reshape(2, 3, 4) * (3 + 4j)).astype(np.complex64)
        path = tmp_path / "iq.zarr"
        save(
            create_voxeldata(data, name="iq", dims=("k", "j", "i"), spacing=(1, 1, 1)),
            path,
        )

        reader = read_zarr(str(path))
        assert reader is not None
        layer_data, _, layer_type = reader(str(path))[0]

        assert layer_type == "image"
        # |n * (3 + 4j)| = 5 * n.
        npt.assert_allclose(
            np.asarray(layer_data), 5.0 * np.arange(24).reshape(2, 3, 4), rtol=1e-6
        )

    def test_iconeus_raw_is_displayed_as_iq_magnitude(
        self, make_iconeus_raw_files
    ) -> None:
        """Iconeus RAW IQ opens as an image layer of its magnitude."""
        raw_path, _, expected_iq = make_iconeus_raw_files()

        reader = read_iconeus_raw(str(raw_path))
        assert reader is not None
        layer_data, kwargs, layer_type = reader(str(raw_path))[0]

        assert layer_type == "image"
        assert kwargs["name"] == "sample.raw"
        npt.assert_allclose(np.asarray(layer_data), np.abs(expected_iq), rtol=1e-6)

    def test_length_three_spatial_axis_not_treated_as_rgb(self, tmp_path: Path) -> None:
        """A last spatial axis of length 3 stays spatial instead of becoming RGB."""
        # napari guesses RGB when the last axis has length 3 or 4 and both displayed
        # axes before it are longer than 30.
        data = np.random.default_rng(0).random((31, 31, 3)).astype(np.float32)
        path = tmp_path / "three_wide.zarr"
        save(
            create_voxeldata(data, name="pwd", dims=("k", "j", "i"), spacing=(1, 1, 1)),
            path,
        )

        reader = read_zarr(str(path))
        assert reader is not None
        layer_data, kwargs, _ = reader(str(path))[0]

        assert not Image(layer_data, **kwargs).rgb

    def test_reversed_spatial_coords_are_sorted(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """Reversed voxel axes are displayed in ascending world order."""
        reversed_data = sample_voxeldata_3d.isel(
            j=slice(None, None, -1), i=slice(None, None, -1)
        )
        path = tmp_path / "reversed.zarr"
        save(reversed_data, path)

        reader = read_zarr(str(path))
        assert reader is not None
        layer_data, kwargs, _ = reader(str(path))[0]

        # Ascending world coordinates start at the fixture origin.
        npt.assert_allclose(kwargs["translate"], [1.0, 2.0, 3.0], rtol=1e-5)
        npt.assert_allclose(np.asarray(layer_data), sample_voxeldata_3d.values)

    def test_integer_dtype_is_labels_layer(
        self, integer_zarr_path: Path, sample_roi_labels: xr.DataArray
    ) -> None:
        """Integer-dtype arrays are returned as a 'labels' layer, not 'image'."""
        from napari.utils.colormaps import DirectLabelColormap

        reader = read_zarr(str(integer_zarr_path))
        assert reader is not None
        data, kwargs, layer_type = reader(str(integer_zarr_path))[0]

        assert layer_type == "labels"
        assert np.issubdtype(data.dtype, np.integer)
        npt.assert_array_equal(data, sample_roi_labels.values)
        # Image-only kwargs must not leak into the labels layer construction.
        assert "blending" not in kwargs
        assert "contrast_limits" not in kwargs

        # sample_roi_labels' rgb_lookup: 3 -> blue, 7 -> red, 42 -> green.
        colormap = kwargs["colormap"]
        assert isinstance(colormap, DirectLabelColormap)
        npt.assert_allclose(colormap.map(np.array([7])), [[1.0, 0.0, 0.0, 1.0]])
        npt.assert_allclose(colormap.map(np.array([0])), [[0.0, 0.0, 0.0, 0.0]])

        # sample_roi_labels' roi_labels attr should populate hover-status features.
        features = kwargs["features"]
        assert dict(zip(features["index"], features["name"]))[7] == "somatosensory"
