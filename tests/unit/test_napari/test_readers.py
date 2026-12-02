"""Unit tests for confusius._napari._readers module.

Reader functions are plain Python, no napari viewer required. Gate tests verify the
None-vs-callable contract; LayerData tests verify that the
scale/translate/axis_labels/units/colormap values produced for napari are physically
correct.
"""

import warnings
from pathlib import Path

import dask.array as da
import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from dask.callbacks import Callback
from napari.layers import Image
from voxeldata.geometry import (
    attach_voxel_to_world_index,
    has_axis_aligned_voxel_to_world_index,
    has_voxel_to_world_index,
)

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
def nifti_path(tmp_path: Path) -> Path:
    """3D NIfTI file (.nii.gz)."""
    data = np.random.default_rng(0).random((4, 6, 8)).astype(np.float32)
    path = tmp_path / "vol.nii.gz"
    nib.Nifti1Image(data, np.eye(4)).to_filename(path)
    return path


@pytest.fixture
def scan_path(tmp_path: Path) -> Path:
    """Placeholder .scan file — content is irrelevant for gate tests."""
    path = tmp_path / "data.scan"
    path.touch()
    return path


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


class TestReadNiftiGating:
    """read_nifti returns None for invalid inputs, a callable for valid files."""

    def test_returns_none_for_list(self, nifti_path: Path) -> None:
        """Path list is rejected — napari should try other readers."""
        assert read_nifti([str(nifti_path)]) is None

    def test_returns_none_for_missing_file(self, tmp_path: Path) -> None:
        """Non-existent path is rejected."""
        assert read_nifti(str(tmp_path / "missing.nii.gz")) is None

    def test_returns_callable_for_valid_nifti(self, nifti_path: Path) -> None:
        """Existing .nii.gz file returns a reader function."""
        assert callable(read_nifti(str(nifti_path)))


class TestReadScanGating:
    """read_scan returns None for invalid inputs, a callable for valid files."""

    def test_returns_none_for_list(self, scan_path: Path) -> None:
        """Path list is rejected."""
        assert read_scan([str(scan_path)]) is None

    def test_returns_none_for_missing_file(self, tmp_path: Path) -> None:
        """Non-existent path is rejected."""
        assert read_scan(str(tmp_path / "missing.scan")) is None

    def test_returns_callable_for_existing_scan_file(self, scan_path: Path) -> None:
        """Existing .scan file returns a reader function."""
        assert callable(read_scan(str(scan_path)))


class TestReadZarrGating:
    """read_zarr returns None for invalid inputs, a callable for valid stores."""

    def test_returns_none_for_list(self, zarr_3d_path: Path) -> None:
        """Path list is rejected."""
        assert read_zarr([str(zarr_3d_path)]) is None

    def test_returns_none_for_missing_path(self, tmp_path: Path) -> None:
        """Non-existent path is rejected."""
        assert read_zarr(str(tmp_path / "missing.zarr")) is None

    def test_returns_none_for_dir_without_zarr_indicators(self, tmp_path: Path) -> None:
        """Plain directory with no zarr metadata files is rejected."""
        plain_dir = tmp_path / "not_a_store.zarr"
        plain_dir.mkdir()
        assert read_zarr(str(plain_dir)) is None

    def test_returns_callable_for_valid_zarr_store(self, zarr_3d_path: Path) -> None:
        """Valid zarr store returns a reader function."""
        assert callable(read_zarr(str(zarr_3d_path)))

    def test_returns_none_for_foreign_zarr_store(self, tmp_path: Path) -> None:
        """A structurally valid but non-ConfUSIus Zarr store defers to other plugins."""
        path = tmp_path / "foreign.zarr"
        xr.Dataset({"data": xr.DataArray(np.zeros((4, 6)))}).to_zarr(path)

        assert read_zarr(str(path)) is None


class TestReadIconeusRawGating:
    """read_iconeus_raw returns a callable only for RAW files with an HRAW sidecar."""

    def test_returns_none_for_list(self, make_iconeus_raw_files) -> None:
        """Path list is rejected."""
        raw_path, _, _ = make_iconeus_raw_files()
        assert read_iconeus_raw([str(raw_path)]) is None

    def test_returns_none_for_missing_file(self, tmp_path: Path) -> None:
        """Non-existent path is rejected."""
        assert read_iconeus_raw(str(tmp_path / "missing.raw")) is None

    def test_returns_none_without_hraw_sidecar(self, tmp_path: Path) -> None:
        """A `.raw` file from another format defers to other plugins."""
        path = tmp_path / "foreign.raw"
        path.write_bytes(bytes(16))
        assert read_iconeus_raw(str(path)) is None

    def test_returns_callable_for_raw_with_hraw_sidecar(
        self, make_iconeus_raw_files
    ) -> None:
        """A `.raw` file next to its `.hraw` sidecar returns a reader function."""
        raw_path, _, _ = make_iconeus_raw_files()
        assert callable(read_iconeus_raw(str(raw_path)))


# ---------------------------------------------------------------------------
# LayerData structure
# ---------------------------------------------------------------------------


class TestReaderLayerData:
    """The ReaderFunction returns physically correct napari LayerData."""

    def test_multivariable_store_gives_one_layer_per_variable(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """Every VoxelData variable of a store becomes a layer named after it."""
        import voxeldata

        path = tmp_path / "pair.zarr"
        labels = (sample_voxeldata_3d > sample_voxeldata_3d.mean()).astype("int32")
        voxeldata.save(
            xr.Dataset({"power": sample_voxeldata_3d, "labels": labels}), path
        )

        reader = read_zarr(str(path))
        assert reader is not None
        layers = reader(str(path))

        assert [(layer[1]["name"], layer[2]) for layer in layers] == [
            ("pair.zarr [power]", "image"),
            ("pair.zarr [labels]", "labels"),
        ]
        npt.assert_array_equal(layers[0][0], sample_voxeldata_3d.values)
        npt.assert_array_equal(layers[1][0], labels.values)

    def test_3d_scale_and_translate(self, zarr_3d_path: Path) -> None:
        """3D scale matches fusi.spacing; translate matches fusi.origin; layer type is image."""
        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        _, kwargs, layer_type = reader(str(zarr_3d_path))[0]

        assert layer_type == "image"

        # Coords: z=[1.0..1.6 step 0.2], y=[2.0..2.5 step 0.1], x=[3.0..3.35 step 0.05]
        npt.assert_allclose(kwargs["scale"], [0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [1.0, 2.0, 3.0], rtol=1e-5)
        assert kwargs["axis_labels"] == ["z", "y", "x"]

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
        for _layer_data, kwargs, _layer_type in layers:
            contrast_limits = kwargs["contrast_limits"]
            assert contrast_limits[0] < 1.0
            assert contrast_limits[1] > 100.0
        for pose, (layer_data, kwargs, layer_type) in enumerate(layers):
            assert layer_type == "image"
            npt.assert_array_equal(layer_data, data.isel(pose=pose).values)
            assert kwargs["metadata"]["source_xarray"].coords["pose"].item() == pose

    def test_4d_scale_uses_time_spacing(self, zarr_4d_path: Path) -> None:
        """4D scale uses fusi.spacing for all dims, including time."""
        reader = read_zarr(str(zarr_4d_path))
        assert reader is not None
        _, kwargs, _ = reader(str(zarr_4d_path))[0]

        # time: origin=10.0 spacing=0.5; z: origin=1.0 spacing=0.2;
        # y: origin=2.0 spacing=0.1; x: origin=3.0 spacing=0.05
        npt.assert_allclose(kwargs["scale"], [0.5, 0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [10.0, 1.0, 2.0, 3.0], rtol=1e-5)
        assert kwargs["axis_labels"] == ["time", "z", "y", "x"]

    def test_time_last_dim_order_is_canonicalized(self, tmp_path: Path) -> None:
        """Zarr reader reports canonical VoxelData order when time is stored last."""
        da = xr.DataArray(
            np.zeros((8, 6, 4, 10), dtype=np.float32),
            dims=["k", "j", "i", "time"],
            coords={
                "k": np.arange(8),
                "j": np.arange(6),
                "i": np.arange(4),
                "time": xr.DataArray(
                    10.0 + np.arange(10) * 0.5,
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 0.5,
                    },
                ),
            },
        )
        da = attach_voxel_to_world_index(
            da,
            np.array(
                [
                    [0.05, 0.0, 0.0, 1.0],
                    [0.0, 0.10, 0.0, 2.0],
                    [0.0, 0.0, 0.20, 3.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        )
        path = tmp_path / "time_last.zarr"
        save(da, path)

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, _ = reader(str(path))[0]

        npt.assert_allclose(kwargs["scale"], [0.5, 0.05, 0.10, 0.20], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [10.0, 1.0, 2.0, 3.0], rtol=1e-5)
        assert kwargs["axis_labels"] == ["time", "z", "y", "x"]
        assert kwargs["units"] == ["s", "mm", "mm", "mm"]

    def test_units_from_coord_attrs(self, zarr_3d_path: Path) -> None:
        """Units are read from coordinate attrs and passed to napari."""
        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        _, kwargs, _ = reader(str(zarr_3d_path))[0]

        assert kwargs["units"] == ["mm", "mm", "mm"]

    def test_voxel_to_world_is_resampled_to_world_grid(
        self, tmp_path: Path, sample_voxeldata_3d_oblique
    ) -> None:
        """Oblique reader output uses an axis-aligned world grid for napari.

        The resampled grid stays on native voxel dims with its voxel-to-world index
        intact (like the axis-aligned case); layers are always positioned in world
        space, so `axis_labels` shows world names regardless -- matching
        plot_napari's display convention.
        """
        path = tmp_path / "cti.zarr"
        save(sample_voxeldata_3d_oblique, path)

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, layer_type = reader(str(path))[0]

        assert layer_type == "image"
        assert kwargs["axis_labels"] == ["z", "y", "x"]
        assert kwargs["metadata"]["xarray"].dims == ("k", "j", "i")
        assert has_voxel_to_world_index(kwargs["metadata"]["xarray"])
        # The displayed layer is actually resampled onto an axis-aligned grid, unlike
        # the sheared source data.
        assert not has_axis_aligned_voxel_to_world_index(sample_voxeldata_3d_oblique)
        assert has_axis_aligned_voxel_to_world_index(kwargs["metadata"]["xarray"])
        assert kwargs["metadata"]["source_xarray"].dims == ("k", "j", "i")
        npt.assert_allclose(kwargs["translate"], [10.0, 20.0, 30.0], rtol=1e-5)

    def test_axis_aligned_voxel_to_world_uses_world_display_by_default(
        self, tmp_path: Path
    ) -> None:
        """Axis-aligned reader output keeps native voxel dims but shows world labels."""
        data = xr.DataArray(
            np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4),
            dims=["k", "j", "i"],
            coords={"k": [0, 1], "j": [0, 1, 2], "i": [0, 1, 2, 3]},
        )
        data = attach_voxel_to_world_index(
            data,
            np.diag([0.4, 0.3, 0.25, 1.0]),
        )
        path = tmp_path / "axis_aligned_cti.zarr"
        save(data, path)

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, layer_type = reader(str(path))[0]

        assert layer_type == "image"
        assert kwargs["axis_labels"] == ["z", "y", "x"]
        npt.assert_allclose(kwargs["scale"], [0.4, 0.3, 0.25], rtol=1e-5)
        npt.assert_allclose(kwargs["translate"], [0.0, 0.0, 0.0], rtol=1e-5)
        assert kwargs["metadata"]["xarray"].dims == ("k", "j", "i")
        assert has_voxel_to_world_index(kwargs["metadata"]["xarray"])
        assert kwargs["metadata"]["source_xarray"].dims == ("k", "j", "i")

    def test_default_colormap_is_gray(self, zarr_3d_path: Path) -> None:
        """Colormap defaults to gray when da.attrs has no 'cmap' key."""
        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        _, kwargs, _ = reader(str(zarr_3d_path))[0]

        assert kwargs["colormap"] == "gray"

    def test_colormap_from_attrs(self, tmp_path: Path) -> None:
        """Colormap is read from da.attrs['cmap'] when present."""
        da = xr.DataArray(
            np.zeros((4, 1, 6), dtype=np.float32),
            dims=["k", "j", "i"],
            coords={
                "k": np.arange(4),
                "j": np.arange(1),
                "i": np.arange(6),
            },
            attrs={"cmap": "viridis"},
        )
        da = attach_voxel_to_world_index(da, np.diag([0.1, 1.0, 0.05, 1.0]))
        path = tmp_path / "colored.zarr"
        save(da, path)

        reader = read_zarr(str(path))
        assert reader is not None
        _, kwargs, _ = reader(str(path))[0]

        assert kwargs["colormap"] == "viridis"

    def test_invalid_colormap_falls_back_to_gray(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An unrecognized `cmap` attr (e.g. a stringified colormap object from a
        pre-fix sidecar) falls back to 'gray' with a warning instead of crashing."""
        import confusius._utils.napari as napari_utils

        warnings_seen: list[str] = []
        monkeypatch.setattr(napari_utils, "show_warning", warnings_seen.append)

        da = xr.DataArray(
            np.zeros((4, 1, 6), dtype=np.float32),
            dims=["k", "j", "i"],
            coords={
                "k": np.arange(4),
                "j": np.arange(1),
                "i": np.arange(6),
            },
            attrs={"cmap": "<matplotlib.colors.ListedColormap object at 0x0>"},
        )
        da = attach_voxel_to_world_index(da, np.diag([0.1, 1.0, 0.05, 1.0]))
        path = tmp_path / "invalid_cmap.zarr"
        save(da, path)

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

    def test_xarray_stored_in_metadata(self, zarr_3d_path: Path) -> None:
        """The original DataArray is stored in metadata for downstream access."""
        reader = read_zarr(str(zarr_3d_path))
        assert reader is not None
        _, kwargs, _ = reader(str(zarr_3d_path))[0]

        assert isinstance(kwargs["metadata"]["xarray"], xr.DataArray)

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

    def test_integer_dtype_is_labels_layer(self, integer_zarr_path: Path) -> None:
        """Integer-dtype arrays are returned as a 'labels' layer, not 'image'."""
        from napari.utils.colormaps import DirectLabelColormap

        reader = read_zarr(str(integer_zarr_path))
        assert reader is not None
        data, kwargs, layer_type = reader(str(integer_zarr_path))[0]

        assert layer_type == "labels"
        assert np.issubdtype(data.dtype, np.integer)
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
