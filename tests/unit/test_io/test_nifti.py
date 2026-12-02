"""Unit tests for confusius.io.nifti module."""

import json
import warnings
from pathlib import Path
from unittest.mock import patch

import dask
import dask.array as da
import nibabel as nib
import numpy as np
import pytest
import xarray as xr
from dask import delayed
from voxeldata.affine import apply_affine
from voxeldata.geometry import (
    attach_voxel_to_world_index,
    get_voxel_to_world_affine,
)

from confusius.io.nifti import (
    convert_from_nifti,
    convert_to_nifti,
    load_nifti,
    save_nifti,
)
from confusius.multipose import stack_poses
from confusius.xarray import create_voxeldata


def _coord_values(coord) -> np.ndarray:
    """Return one-dimensional coordinate values from an array-like test coord."""
    return np.atleast_1d(
        np.asarray(coord.values if hasattr(coord, "values") else coord)
    )


def _regular_world_geometry(
    coords: dict[str, object],
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Infer `(spacing, origin)` from optional `z`/`y`/`x` test coordinates."""
    spacing = []
    origin = []
    for dim in ("z", "y", "x"):
        coord = coords.pop(dim, None)
        if coord is None:
            origin.append(0.0)
            spacing.append(1.0)
            continue
        values = _coord_values(coord).astype(float)
        origin.append(float(values[0]))
        if values.size == 1:
            spacing.append(1.0)
            continue
        diffs = np.diff(values)
        step = float(np.median(diffs))
        if not np.allclose(diffs, step):
            raise ValueError(f"Spacing for dimension {dim!r} is required")
        spacing.append(step)
    return tuple(spacing), tuple(origin)


def _create_nifti_voxeldata(
    data,
    *,
    dims,
    coords=None,
    **kwargs,
) -> xr.DataArray:
    """Create canonical VoxelData for NIfTI tests with unit default geometry."""
    if any(dim in {"z", "y", "x"} for dim in dims):
        raise AssertionError("NIfTI tests must build VoxelData with native k/j/i dims.")
    coords = dict(coords or {})
    core_coords = {
        dim: coords.pop(dim) for dim in ("time", "pose", "k", "j", "i") if dim in coords
    }
    if "time" in dims and "time" not in core_coords:
        kwargs.setdefault("dt", 1.0)
    if "voxel_to_world" not in kwargs:
        spacing, origin = _regular_world_geometry(coords)
        kwargs.setdefault("spacing", spacing)
        kwargs.setdefault("origin", origin)
    else:
        for dim in ("z", "y", "x"):
            coords.pop(dim, None)
    return create_voxeldata(
        data,
        dims=dims,
        extra_coords=coords,
        **core_coords,
        **kwargs,
    )


_VOXEL_DIM_BY_WORLD_NAME = {"z": "k", "y": "j", "x": "i"}


def _world_coord_1d(da: xr.DataArray, name: str) -> np.ndarray:
    """Return a world coordinate's 1D values, reducing other axis-aligned dims."""
    coord = da.coords[name]
    dim = _VOXEL_DIM_BY_WORLD_NAME[name]
    if coord.dims == (dim,):
        return coord.values
    others = {d: 0 for d in coord.dims if d != dim}
    return coord.isel(others).values


def _add_identity_voxel_to_world(data: xr.DataArray) -> xr.DataArray:
    """Attach test voxel-to-world geometry to a k/j/i DataArray."""
    voxel_dims = tuple(dim for dim in ("k", "j", "i") if dim in data.dims)
    return attach_voxel_to_world_index(data, np.eye(len(voxel_dims) + 1))


@pytest.fixture
def nifti_2d_path(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Create a 2D NIfTI file for testing."""
    rng = np.random.default_rng(0)
    data = rng.random((8, 6)).astype(np.float32)
    nifti_path = tmp_path / "test_2d.nii.gz"
    nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)
    return nifti_path, data


@pytest.fixture
def nifti_3d_path(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Create a 3D NIfTI file for testing."""
    rng = np.random.default_rng(0)
    data = rng.random((10, 8, 6)).astype(np.float32)
    nifti_path = tmp_path / "test_3d.nii.gz"
    nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)
    return nifti_path, data


@pytest.fixture
def nifti_4d_path(tmp_path: Path) -> tuple[Path, np.ndarray]:
    """Create a 4D NIfTI file for testing."""
    rng = np.random.default_rng(0)
    data = rng.random((12, 10, 8, 6)).astype(np.float64)
    nifti_path = tmp_path / "test_4d.nii.gz"
    nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)
    return nifti_path, data


@pytest.fixture
def nifti_with_sidecar(tmp_path: Path) -> Path:
    """Create a 3D NIfTI file with JSON sidecar."""
    rng = np.random.default_rng(0)
    data = rng.random((8, 6, 4)).astype(np.float32)
    nifti_path = tmp_path / "test_sidecar.nii.gz"
    nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

    sidecar = {
        "TaskName": "test",
        "RepetitionTime": 1.0,
        "custom_meta": "test_value",
        "acquisition": "test_acq",
    }
    sidecar_path = tmp_path / "test_sidecar.json"
    with open(sidecar_path, "w") as f:
        json.dump(sidecar, f)

    return nifti_path


class TestLoadNifti:
    """Tests for load_nifti function."""

    @pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
    @pytest.mark.parametrize("indices", [(10, 2, 1), (2,)])
    def test_load_chunk_template(self, tmp_path, rng, extension, indices):
        """Templates stack numeric chunks lazily with their geometry and timing."""
        paths = {}
        for index in indices:
            label = "01" if index == 1 else str(index)
            path = tmp_path / f"sub-01_chunk-{label}_pwd{extension}"
            affine = np.eye(4)
            affine[0, 3] = index
            image = nib.Nifti1Image(rng.random((2, 3, 4, 5)).astype(np.float32), affine)
            image.header.set_xyzt_units("mm", "sec")
            image.header["toffset"] = index
            image.to_filename(path)
            paths[index] = path
        # Non-integer chunks and unrelated filenames must not be loaded.
        (tmp_path / f"sub-01_chunk-other_pwd{extension}").touch()
        (tmp_path / f"sub-02_chunk-03_pwd{extension}").touch()
        (tmp_path / f"sub-01_chunk-03_pwd{extension}").mkdir()
        template = tmp_path / f"sub-01_chunk-{{chunk}}_pwd{extension}"
        actual = load_nifti(template, chunks=1, coordinate_affine="sform")
        ordered = sorted(indices)
        expected = stack_poses(
            [
                load_nifti(paths[i], chunks=1, coordinate_affine="sform")
                for i in ordered
            ],
            pose=ordered,
        )
        xr.testing.assert_equal(actual, expected)
        np.testing.assert_array_equal(
            get_voxel_to_world_affine(actual), get_voxel_to_world_affine(expected)
        )
        np.testing.assert_array_equal(actual.vd.affines["world_to_sform"], np.eye(4))
        np.testing.assert_array_equal(actual.pose, ordered)
        assert actual.chunks is not None
        assert max(actual.chunks[0]) == 1

    def test_load_chunk_template_no_matches(self, tmp_path):
        """An unmatched template reports the missing chunks explicitly."""
        with pytest.raises(FileNotFoundError, match="No NIfTI chunks match"):
            load_nifti(tmp_path / "sub-01_chunk-{chunk}_pwd.nii")

    @pytest.mark.parametrize(
        "template", ["{chunk}/pwd.nii", "chunk-{chunk}_{chunk}_pwd.nii"]
    )
    def test_load_chunk_template_invalid(self, tmp_path, template):
        """Only one filename placeholder is supported."""
        with pytest.raises(ValueError, match="exactly one"):
            load_nifti(tmp_path / template)

    def test_load_2d_nifti(self, nifti_2d_path: tuple[Path, np.ndarray]) -> None:
        """Loading 2D NIfTI pads the missing spatial dim to a canonical singleton `k`.

        `create_voxeldata` (the single construction path `load_nifti` now
        uses whenever 2 or 3 spatial dims are present) always builds the full
        canonical `k`/`j`/`i` array, so a genuinely 2D scan gains a size-1 `k`.
        """
        nifti_path, expected_data = nifti_2d_path
        da = load_nifti(nifti_path)

        assert isinstance(da, xr.DataArray)
        assert da.dims == ("k", "j", "i")
        assert da.shape == (1, 6, 8)
        assert da.dtype == np.float32
        np.testing.assert_array_equal(da.values, expected_data.T[np.newaxis])

    def test_load_3d_nifti(self, nifti_3d_path: tuple[Path, np.ndarray]) -> None:
        """Loading 3D NIfTI creates DataArray with spatial dims only."""
        nifti_path, expected_data = nifti_3d_path
        da = load_nifti(nifti_path)

        assert isinstance(da, xr.DataArray)
        assert da.dims == ("k", "j", "i")
        assert da.shape == (6, 8, 10)
        assert da.dtype == np.float32
        np.testing.assert_array_equal(da.values, expected_data.transpose(2, 1, 0))

    def test_load_4d_nifti(self, nifti_4d_path: tuple[Path, np.ndarray]) -> None:
        """Loading 4D NIfTI creates a time coordinate from the NIfTI header TR."""
        nifti_path, expected_data = nifti_4d_path
        da = load_nifti(nifti_path)

        assert isinstance(da, xr.DataArray)
        assert da.dims == ("time", "k", "j", "i")
        assert da.shape == (6, 8, 10, 12)
        assert da.dtype == np.float64
        np.testing.assert_array_equal(
            da.coords["time"].values, np.arange(6, dtype=float)
        )
        np.testing.assert_array_equal(da.values, expected_data.transpose(3, 2, 1, 0))

    @pytest.mark.parametrize(
        ("slope", "expected_values", "expected_dtype"),
        [(1.0, [1, 2, 3], np.int16), (0.5, [0.5, 1.0, 1.5], np.float64)],
    )
    def test_load_nifti_declares_dtype_after_scaling(
        self, tmp_path: Path, slope, expected_values, expected_dtype
    ) -> None:
        """The lazy array declares the dtype its values have after slope scaling."""
        img = nib.Nifti1Image(
            np.array([[[1, 2, 3]]], dtype=np.int16), np.eye(4), dtype=np.int16
        )
        img.header.set_slope_inter(slope, 0.0)
        nifti_path = tmp_path / "scaled.nii"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.dtype == expected_dtype
        computed = da.values
        assert computed.dtype == expected_dtype
        np.testing.assert_array_equal(computed.ravel(), expected_values)

    def test_load_nifti_sizes_auto_chunks_for_scaled_values(
        self, tmp_path: Path
    ) -> None:
        """Auto chunks stay within the chunk-size limit once int16 is scaled to float64."""
        img = nib.Nifti1Image(
            np.zeros((32, 32, 32), dtype=np.int16), np.eye(4), dtype=np.int16
        )
        img.header.set_slope_inter(0.5, 0.0)
        nifti_path = tmp_path / "scaled.nii"
        img.to_filename(nifti_path)

        with dask.config.set({"array.chunk-size": "1KiB"}):
            data = load_nifti(nifti_path, chunks="auto")

        assert data.data.blocks[0, 0, 0].compute().nbytes <= 1024

    def test_load_5d_nifti_uses_dim4_for_extra_dimension(self, tmp_path: Path) -> None:
        """Loading 5D NIfTI preserves an extra dimension as `dim4`."""
        data = np.arange(2 * 3 * 4 * 5 * 6, dtype=np.float32).reshape(2, 3, 4, 5, 6)
        nifti_path = tmp_path / "test_5d.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.dims == ("dim4", "time", "k", "j", "i")
        assert da.shape == (6, 5, 4, 3, 2)
        np.testing.assert_array_equal(da.values, data.transpose(4, 3, 2, 1, 0))

    def test_load_5d_nifti_with_dim4_sidecar_renames_axis(self, tmp_path: Path) -> None:
        """A 5D NIfTI with a degenerate time slot and `ConfUSIusDim4Name` loads with that dim name."""
        data = np.zeros((6, 5, 4, 1, 3), dtype=np.float32)
        nifti_path = tmp_path / "bspline.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "bspline.json", "w") as f:
            json.dump(
                {
                    "ConfUSIusDim4Name": "component",
                    "ConfUSIusDim4Coordinates": [0.0, 1.0, 2.0],
                },
                f,
            )

        da = load_nifti(nifti_path)

        assert da.dims == ("component", "k", "j", "i")
        assert da.shape == (3, 4, 5, 6)
        np.testing.assert_array_equal(
            da.coords["component"].values, np.array([0.0, 1.0, 2.0])
        )

    def test_load_5d_nifti_with_random_dim_name(self, tmp_path: Path) -> None:
        """Any user-defined dim name round-trips through the sidecar."""
        data = np.zeros((5, 4, 3, 1, 2), dtype=np.float32)
        nifti_path = tmp_path / "custom.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "custom.json", "w") as f:
            json.dump(
                {
                    "ConfUSIusDim4Name": "blahblah",
                    "ConfUSIusDim4Coordinates": [10.0, 20.0],
                },
                f,
            )

        da = load_nifti(nifti_path)

        assert da.dims == ("blahblah", "k", "j", "i")
        assert da.sizes["blahblah"] == 2

    def test_load_4d_nifti_without_dim4_sidecar_keeps_time(
        self, tmp_path: Path
    ) -> None:
        """A 4D NIfTI without a `ConfUSIusDim4Name` sidecar maps the 4th axis to time."""
        data = np.arange(3 * 4 * 5 * 6, dtype=np.float32).reshape(3, 4, 5, 6)
        nifti_path = tmp_path / "no_dim4.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.dims == ("time", "k", "j", "i")
        assert "time" in da.coords

    def test_load_6d_nifti_with_dim5_sidecar(self, tmp_path: Path) -> None:
        """A 6D NIfTI (time + 2 extras) uses `ConfUSIusDim5Name` for the 2nd extra."""
        data = np.zeros((6, 5, 3, 4, 2, 3), dtype=np.float32)
        nifti_path = tmp_path / "two_extras.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "two_extras.json", "w") as f:
            json.dump(
                {
                    "ConfUSIusDim4Name": "channel",
                    "ConfUSIusDim5Name": "echo",
                    "ConfUSIusDim4Coordinates": [0.0, 1.0],
                    "ConfUSIusDim5Coordinates": [10.0, 20.0, 30.0],
                },
                f,
            )

        da = load_nifti(nifti_path)

        assert da.dims == ("channel", "echo", "time", "k", "j", "i")
        np.testing.assert_array_equal(da.coords["channel"].values, np.array([0.0, 1.0]))
        np.testing.assert_array_equal(
            da.coords["echo"].values, np.array([10.0, 20.0, 30.0])
        )

    def test_load_5d_nifti_dim4_name_without_coordinates(self, tmp_path: Path) -> None:
        """A `ConfUSIusDim4Name` without `ConfUSIusDim4Coordinates` renames the axis and falls back to `pixdim`."""
        data = np.zeros((6, 5, 4, 1, 3), dtype=np.float32)
        nifti_path = tmp_path / "no_coords.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "no_coords.json", "w") as f:
            json.dump({"ConfUSIusDim4Name": "component"}, f)

        da = load_nifti(nifti_path)

        assert da.dims == ("component", "k", "j", "i")
        np.testing.assert_array_equal(
            da.coords["component"].values, np.array([0.0, 1.0, 2.0])
        )

    def test_load_5d_nifti_dim4_name_with_zero_pixdim_uses_unit_spacing(
        self, tmp_path: Path
    ) -> None:
        """When `pixdim[N]` is 0 and no sidecar coords exist, the fallback uses `arange`."""
        data = np.zeros((6, 5, 4, 1, 3), dtype=np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        zooms = list(img.header.get_zooms())
        zooms[4] = 0.0
        img.header.set_zooms(zooms)
        nifti_path = tmp_path / "zero_pixdim.nii.gz"
        img.to_filename(nifti_path)

        with open(tmp_path / "zero_pixdim.json", "w") as f:
            json.dump({"ConfUSIusDim4Name": "component"}, f)

        da = load_nifti(nifti_path)

        assert da.dims == ("component", "k", "j", "i")
        np.testing.assert_array_equal(
            da.coords["component"].values, np.array([0.0, 1.0, 2.0])
        )

    def test_load_5d_nifti_dim4_name_with_negative_pixdim_preserves_sign(
        self, tmp_path: Path
    ) -> None:
        """The fallback coord preserves the sign of `pixdim[N]`."""
        data = np.zeros((6, 5, 4, 1, 3), dtype=np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        nifti_path = tmp_path / "neg_pixdim.nii.gz"
        img.to_filename(nifti_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(nifti_path)
        loaded.header.structarr["pixdim"][5] = np.float32(-2.0)
        loaded.to_filename(nifti_path)

        with open(tmp_path / "neg_pixdim.json", "w") as f:
            json.dump({"ConfUSIusDim4Name": "component"}, f)

        da = load_nifti(nifti_path)

        assert da.dims == ("component", "k", "j", "i")
        np.testing.assert_array_equal(
            da.coords["component"].values, np.array([0.0, -2.0, -4.0])
        )

    def test_load_4d_nifti_with_zero_pixdim_tr_uses_unit_spacing(
        self, tmp_path: Path
    ) -> None:
        """When `pixdim[4]` is 0 (no TR), the time coord falls back to `arange`."""
        data = np.zeros((4, 6, 4, 5), dtype=np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        zooms = list(img.header.get_zooms())
        zooms[3] = 0.0
        img.header.set_zooms(zooms)
        nifti_path = tmp_path / "no_tr.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.dims == ("time", "k", "j", "i")
        np.testing.assert_array_equal(
            da.coords["time"].values, np.arange(5, dtype=np.float64)
        )

    def test_load_consumes_extra_dim_attrs(self, tmp_path: Path) -> None:
        """After loading, the consumed `dim{N}_*` sidecar entries are not in `attrs`."""
        data = np.zeros((6, 5, 4, 1, 3), dtype=np.float32)
        nifti_path = tmp_path / "consume.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "consume.json", "w") as f:
            json.dump(
                {
                    "ConfUSIusDim4Name": "component",
                    "ConfUSIusDim4Coordinates": [0.0, 1.0, 2.0],
                },
                f,
            )

        da = load_nifti(nifti_path)

        assert "dim4_name" not in da.attrs
        assert "dim4_coordinates" not in da.attrs

    def test_load_nifti_units_from_header(self, tmp_path: Path) -> None:
        """Units on coordinate attrs come from the NIfTI header, not hardcoded."""
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_xyzt_units(xyz="mm", t="sec")
        nifti_path = tmp_path / "with_units.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.coords["z"].attrs["units"] == "mm"
        assert da.coords["y"].attrs["units"] == "mm"
        assert da.coords["x"].attrs["units"] == "mm"

    def test_load_nifti_unknown_units_assumes_mm(self, tmp_path: Path) -> None:
        """Coordinates default to 'mm' when the NIfTI header declares unknown units.

        ConfUSIus world coordinates are always mm; every canonical DataArray carries
        `units` on its world coordinates (see
        [canonicalize_voxeldata][confusius.validation.canonicalize_voxeldata]), regardless of what a source
        NIfTI file's header does or doesn't declare.
        """
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        # Default nibabel image has xyzt_units=0 (unknown).
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_xyzt_units(xyz="unknown", t="unknown")
        nifti_path = tmp_path / "unknown_units.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.coords["z"].attrs["units"] == "mm"
        assert da.coords["y"].attrs["units"] == "mm"

    def test_load_nifti_creates_slice_time_coordinate_from_sidecar(
        self, tmp_path: Path
    ) -> None:
        """Slice timing sidecar metadata becomes a `slice_time` coordinate on load."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "slice_time_sidecar.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "slice_time_sidecar.json", "w") as f:
            json.dump(
                {
                    "RepetitionTime": 1.0,
                    "SliceTiming": [0.0, 0.1, 0.2, 0.3],
                    "SliceEncodingDirection": "k",
                },
                f,
            )

        loaded = load_nifti(path)

        assert loaded.coords["slice_time"].dims == ("time", "k")
        np.testing.assert_allclose(
            loaded.coords["slice_time"].values,
            loaded.coords["time"].values[:, np.newaxis]
            + np.array([0.0, 0.1, 0.2, 0.3]),
        )

    def test_load_nifti_reconstructs_scalar_time_and_slice_time_from_sidecar(
        self, tmp_path: Path
    ) -> None:
        """3D payloads with timing sidecar metadata reconstruct scalar temporal coords."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_sidecar.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_sidecar.json", "w") as f:
            json.dump(
                {
                    "VolumeTiming": [2.05],
                    "FrameAcquisitionDuration": 0.4,
                    "SliceTiming": [0.0, 0.1, 0.2],
                    "SliceEncodingDirection": "k",
                },
                f,
            )

        loaded = load_nifti(path)

        assert loaded.coords["time"].dims == ()
        assert loaded.coords["time"].item() == pytest.approx(2.05)
        assert loaded.coords["time"].attrs["volume_acquisition_reference"] == "start"
        assert loaded.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.4)
        assert "volume_timing" not in loaded.attrs
        assert "volume_acquisition_duration" not in loaded.attrs

        assert loaded.coords["slice_time"].dims == ("k",)
        np.testing.assert_allclose(
            loaded.coords["slice_time"].values,
            np.array([2.05, 2.15, 2.25]),
        )

    @pytest.mark.parametrize(
        ("header_unit", "time_unit", "factor"),
        [
            ("sec", "s", 1),
            ("msec", "ms", 1000),
            ("usec", "us", 1_000_000),
            ("unknown", None, 1),
        ],
    )
    def test_load_nifti_scalar_time_sidecar_converts_to_header_time_units(
        self, tmp_path: Path, header_unit, time_unit, factor
    ) -> None:
        """Timing and processing metadata use the loaded time coordinate's units."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_ms_units.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_xyzt_units(xyz="mm", t=header_unit)
        img.to_filename(path)

        with open(tmp_path / "scalar_time_ms_units.json", "w") as f:
            json.dump(
                {
                    "VolumeTiming": [2.05],
                    "FrameAcquisitionDuration": 0.4,
                    "SliceTiming": [0.0, 0.1, 0.2],
                    "SliceEncodingDirection": "k",
                    "ClutterFilterWindowDuration": 400,
                    "ClutterFilterWindowStride": 300,
                    "PowerDopplerIntegrationDuration": 200,
                    "ConfUSIusAxialVelocityIntegrationDuration": 160,
                    "ConfUSIusBmodeIntegrationDuration": 100,
                },
                f,
            )

        loaded = load_nifti(path)

        assert loaded.coords["time"].attrs.get("units") == time_unit
        assert loaded.coords["time"].item() == pytest.approx(2.05 * factor)
        assert loaded.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.4 * factor)
        np.testing.assert_allclose(
            loaded.coords["slice_time"].values,
            np.array([2.05, 2.15, 2.25]) * factor,
        )
        for attr, seconds in {
            "clutter_filter_window_duration": 0.4,
            "clutter_filter_window_stride": 0.3,
            "power_doppler_integration_duration": 0.2,
            "axial_velocity_integration_duration": 0.16,
            "bmode_integration_duration": 0.1,
        }.items():
            assert loaded.attrs[attr] == pytest.approx(seconds * factor)
        with pytest.warns(UserWarning, match="slice_time.*missing"):
            save_nifti(loaded, tmp_path / "roundtrip.nii.gz")
        with open(tmp_path / "roundtrip.json") as f:
            roundtripped = json.load(f)
        for key, milliseconds in {
            "ClutterFilterWindowDuration": 400,
            "ClutterFilterWindowStride": 300,
            "PowerDopplerIntegrationDuration": 200,
            "ConfUSIusAxialVelocityIntegrationDuration": 160,
            "ConfUSIusBmodeIntegrationDuration": 100,
        }.items():
            assert roundtripped[key] == pytest.approx(milliseconds)

    def test_load_nifti_scalar_time_invalid_slice_direction_preserves_fields(
        self, tmp_path: Path
    ) -> None:
        """Invalid scalar `SliceEncodingDirection` leaves slice fields untouched."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_invalid_slice_direction.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_invalid_slice_direction.json", "w") as f:
            json.dump(
                {
                    "VolumeTiming": [2.05],
                    "SliceTiming": [0.0, 0.1, 0.2],
                    "SliceEncodingDirection": "invalid",
                },
                f,
            )

        with pytest.warns(UserWarning, match="SliceEncodingDirection"):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(2.05)
        assert "slice_time" not in loaded.coords
        assert "slice_timing" in loaded.attrs
        assert "slice_encoding_direction" in loaded.attrs

    def test_load_nifti_scalar_time_multiple_volume_timing_warns(
        self, tmp_path: Path
    ) -> None:
        """Scalar reconstruction uses the first timestamp when `VolumeTiming` is longer."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_multiple_volume_timing.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_multiple_volume_timing.json", "w") as f:
            json.dump({"VolumeTiming": [2.05, 3.05]}, f)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("multiple entries" in str(w.message) for w in caught)
        assert loaded.coords["time"].item() == pytest.approx(2.05)

    def test_load_nifti_scalar_time_invalid_volume_timing_omits_time_coordinate(
        self, tmp_path: Path
    ) -> None:
        """Non-1D scalar `VolumeTiming` metadata is ignored after warning."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_invalid_volume_timing.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_invalid_volume_timing.json", "w") as f:
            json.dump({"VolumeTiming": [[2.05]]}, f)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("VolumeTiming" in str(w.message) for w in caught)
        assert any("not a non-empty 1D array" in str(w.message) for w in caught)
        assert "time" not in loaded.coords

    def test_load_nifti_scalar_delay_after_trigger_without_repetition_time(
        self, tmp_path: Path
    ) -> None:
        """Scalar reconstruction can fall back to `DelayAfterTrigger` alone."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_delay_after_trigger_only.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_delay_after_trigger_only.json", "w") as f:
            json.dump({"DelayAfterTrigger": 1.25}, f)

        with pytest.warns(
            UserWarning,
            match="recommends providing either RepetitionTime or VolumeTiming",
        ):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(1.25)

    def test_load_nifti_scalar_time_invalid_slice_timing_shape_skips_slice_coordinate(
        self, tmp_path: Path
    ) -> None:
        """Non-1D scalar `SliceTiming` metadata is ignored after scalar time recovery."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_invalid_slice_timing_shape.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_invalid_slice_timing_shape.json", "w") as f:
            json.dump(
                {
                    "VolumeTiming": [2.05],
                    "SliceTiming": [[0.0, 0.1, 0.2]],
                    "SliceEncodingDirection": "k",
                },
                f,
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("SliceTiming" in str(w.message) for w in caught)
        assert loaded.coords["time"].item() == pytest.approx(2.05)
        assert "slice_time" not in loaded.coords

    def test_load_nifti_delay_time_greater_than_repetition_time_warns(
        self, tmp_path: Path
    ) -> None:
        """Loading warns when `DelayTime` prevents inferring a positive duration."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "delay_time_too_large.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 1.0))
        img.to_filename(path)

        with open(tmp_path / "delay_time_too_large.json", "w") as f:
            json.dump({"RepetitionTime": 1.0, "DelayTime": 1.5}, f)

        with pytest.warns(UserWarning, match="cannot be inferred"):
            loaded = load_nifti(path)

        # The actual acquisition duration is unknown (`DelayTime` >= `RepetitionTime`
        # makes it non-positive), so `create_voxeldata` backfills a best-effort
        # duration from the time coordinate's own regular spacing (the repetition
        # time) -- the warning above is the only guard against that guess.
        assert loaded.coords["time"].attrs["volume_acquisition_duration"] == 1.0

    def test_load_nifti_scalar_time_reverse_slice_direction_reverses_slice_order(
        self, tmp_path: Path
    ) -> None:
        """Scalar `SliceEncodingDirection` with trailing `-` reverses slice timing."""
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        path = tmp_path / "scalar_time_reverse_slice_direction.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "scalar_time_reverse_slice_direction.json", "w") as f:
            json.dump(
                {
                    "VolumeTiming": [2.0],
                    "SliceTiming": [0.0, 1.0, 2.0],
                    "SliceEncodingDirection": "k-",
                },
                f,
            )

        loaded = load_nifti(path)

        np.testing.assert_allclose(loaded.coords["slice_time"].values, [4.0, 3.0, 2.0])

    def test_load_nifti_derives_volume_duration_from_repetition_time_and_delay_time(
        self, tmp_path: Path
    ) -> None:
        """RepetitionTime and DelayTime imply a volume acquisition duration on load."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "delay_time_sidecar.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 2.0))
        img.to_filename(path)

        with open(tmp_path / "delay_time_sidecar.json", "w") as f:
            json.dump(
                {
                    "RepetitionTime": 2.0,
                    "DelayAfterTrigger": 0.5,
                    "DelayTime": 0.25,
                },
                f,
            )

        loaded = load_nifti(path)

        np.testing.assert_allclose(
            loaded.coords["time"].values, [0.5, 2.5, 4.5, 6.5, 8.5]
        )
        assert loaded.coords["time"].attrs["volume_acquisition_reference"] == "start"
        assert loaded.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1.75)

    def test_load_nifti_sidecar_timing_converts_to_header_time_units(
        self, tmp_path: Path
    ) -> None:
        """Sidecar `RepetitionTime`/`DelayAfterTrigger` follow header time units."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "time_units_sidecar_rt.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 1000.0))
        img.header.set_xyzt_units(xyz="mm", t="msec")
        img.to_filename(path)

        with open(tmp_path / "time_units_sidecar_rt.json", "w") as f:
            json.dump(
                {
                    "RepetitionTime": 1.0,
                    "DelayAfterTrigger": 0.25,
                    "DelayTime": 0.5,
                },
                f,
            )

        loaded = load_nifti(path)

        assert loaded.coords["time"].attrs["units"] == "ms"
        np.testing.assert_allclose(
            loaded.coords["time"].values,
            [250.0, 1250.0, 2250.0, 3250.0, 4250.0],
        )
        assert loaded.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(500.0)

    def test_load_nifti_volume_timing_sidecar_converts_to_header_time_units(
        self, tmp_path: Path
    ) -> None:
        """Sidecar `VolumeTiming` follows header time units when present."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "time_units_sidecar_volume_timing.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_xyzt_units(xyz="mm", t="msec")
        img.to_filename(path)

        with open(tmp_path / "time_units_sidecar_volume_timing.json", "w") as f:
            json.dump({"VolumeTiming": [0.0, 1.5, 2.8, 4.6, 6.0]}, f)

        with pytest.warns(
            UserWarning,
            match="FrameAcquisitionDuration is REQUIRED when VolumeTiming is used",
        ):
            loaded = load_nifti(path)

        assert loaded.coords["time"].attrs["units"] == "ms"
        np.testing.assert_allclose(
            loaded.coords["time"].values,
            [0.0, 1500.0, 2800.0, 4600.0, 6000.0],
        )

    def test_load_nifti_volume_timing_length_mismatch_falls_back_to_header(
        self, tmp_path: Path
    ) -> None:
        """Unrepairable `VolumeTiming` length mismatches are ignored after warning."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "volume_timing_bad_length.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 2.0))
        img.to_filename(path)

        with open(tmp_path / "volume_timing_bad_length.json", "w") as f:
            json.dump({"VolumeTiming": [0.0, 1.0, 2.0]}, f)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("`VolumeTiming` length" in str(w.message) for w in caught)
        assert any("using NIfTI header `pixdim[4]`" in str(w.message) for w in caught)
        np.testing.assert_allclose(loaded.coords["time"].values, [0, 2, 4, 6, 8])

    def test_load_nifti_volume_timing_plus_one_entry_falls_back_to_header(
        self, tmp_path: Path
    ) -> None:
        """An off-by-one `VolumeTiming` sidecar is ignored like any other mismatch."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "volume_timing_plus_one.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 2.0))
        img.to_filename(path)

        with open(tmp_path / "volume_timing_plus_one.json", "w") as f:
            json.dump(
                {"FrameAcquisitionDuration": 0.25, "VolumeTiming": [0, 1, 2, 3, 4, 5]},
                f,
            )

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("`VolumeTiming` length" in str(w.message) for w in caught)
        assert any("using NIfTI header `pixdim[4]`" in str(w.message) for w in caught)

        np.testing.assert_allclose(loaded.coords["time"].values, [0, 2, 4, 6, 8])

    def test_load_nifti_volume_timing_length_mismatch_without_header_tr_uses_indices(
        self, tmp_path: Path
    ) -> None:
        """Mismatched `VolumeTiming` falls back to frame indices when `pixdim[4]` is invalid."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "volume_timing_bad_length_no_header_tr.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 0.0))
        img.to_filename(path)

        with open(tmp_path / "volume_timing_bad_length_no_header_tr.json", "w") as f:
            json.dump({"VolumeTiming": [0.0, 1.0, 2.0]}, f)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("`VolumeTiming` length" in str(w.message) for w in caught)
        assert any("Falling back to frame indices" in str(w.message) for w in caught)
        np.testing.assert_allclose(loaded.coords["time"].values, [0, 1, 2, 3, 4])

    def test_load_nifti_invalid_volume_timing_uses_header_timing(
        self, tmp_path: Path
    ) -> None:
        """Invalid 4D `VolumeTiming` metadata is ignored after warning."""
        data = np.random.default_rng(0).random((2, 3, 4, 5)).astype(np.float32)
        path = tmp_path / "invalid_volume_timing_4d.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms((1.0, 1.0, 1.0, 2.0))
        img.to_filename(path)

        with open(tmp_path / "invalid_volume_timing_4d.json", "w") as f:
            json.dump({"VolumeTiming": [[0.0, 1.0]]}, f)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            loaded = load_nifti(path)

        assert any("VolumeTiming" in str(w.message) for w in caught)
        assert any("not a non-empty 1D array" in str(w.message) for w in caught)
        np.testing.assert_allclose(loaded.coords["time"].values, [0, 2, 4, 6, 8])

    def test_load_nifti_validation_runtime_error_warns(self, tmp_path: Path) -> None:
        """Unexpected sidecar validation failures degrade to a warning when loading."""
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        path = tmp_path / "bad_sidecar_validation.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with open(tmp_path / "bad_sidecar_validation.json", "w") as f:
            json.dump({"RepetitionTime": 1.0}, f)

        with (
            patch(
                "confusius.io.nifti.validate_metadata", side_effect=RuntimeError("boom")
            ),
            pytest.warns(UserWarning, match="validation warning: boom"),
        ):
            load_nifti(path)

    def test_load_nifti_both_affines_stores_qform_attrs(self, tmp_path: Path) -> None:
        """Loading a NIfTI with both valid affines stores qform orientation attr."""
        affine = np.diag([2.0, 3.0, 4.0, 1.0])
        qform = np.diag([1.0, 1.0, 1.0, 1.0])
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, affine)
        img.header.set_sform(affine, code=1)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "both_affines.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        # Primary (z, y, x) coords come from sform.
        assert "z" in da.coords
        assert "y" in da.coords
        assert "x" in da.coords
        # Qform non-dimension coords are no longer created; only the ConfUSIus-
        # convention transform is stored in da.vd.affines.
        assert "z_qform" not in da.coords
        assert "world_to_qform" in da.vd.affines
        assert da.vd.affines["world_to_qform"].shape == (4, 4)

    def test_load_nifti_qform_anchored_to_sform_world_frame(
        self, tmp_path: Path
    ) -> None:
        """world_to_qform maps the sform-defined world frame, not qform's own.

        With qform == identity, qform world coordinates equal voxel indices, so
        world_to_qform applied to a world coordinate must recover that voxel's (z,
        y, x) index.
        """
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        sform[:3, 3] = [10.0, 20.0, 30.0]
        qform = np.eye(4)
        data = np.zeros((5, 4, 3), dtype=np.float32)
        img = nib.Nifti1Image(data, sform)
        img.header.set_sform(sform, code=5)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "anchored.nii"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)
        A = da.vd.affines["world_to_qform"]

        # NIfTI shape is (x=5, y=4, z=3). A is in ConfUSIus (z, y, x) convention.
        x_1d = _world_coord_1d(da, "x")
        y_1d = _world_coord_1d(da, "y")
        z_1d = _world_coord_1d(da, "z")
        for i, j, k in [(0, 0, 0), (4, 3, 2), (2, 1, 0)]:
            px = float(x_1d[i])
            py = float(y_1d[j])
            pz = float(z_1d[k])
            index_zyx = (A @ np.array([pz, py, px, 1.0]))[:3]
            np.testing.assert_allclose(index_zyx, [k, j, i], atol=1e-9)

    def test_load_nifti_qform_only_uses_qform(self, tmp_path: Path) -> None:
        """Loading a NIfTI with only qform valid uses qform for primary coords."""
        qform = np.diag([2.0, 3.0, 4.0, 1.0])
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, qform)
        img.header.set_sform(np.eye(4), code=0)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "qform_only.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert "z" in da.coords
        assert "z_qform" not in da.coords
        # Primary z coord (NIfTI col 2, size 2) should reflect qform spacing of 4.0.
        np.testing.assert_allclose(_world_coord_1d(da, "z"), [0.0, 4.0])
        # qform is primary, so its entry is identity (world frame == qform frame);
        # the invalid sform gets no entry at all.
        np.testing.assert_array_equal(da.vd.affines["world_to_qform"], np.eye(4))
        assert "world_to_sform" not in da.vd.affines

    def test_load_nifti_coordinate_affine_sform_forces_sform(
        self, tmp_path: Path
    ) -> None:
        """`coordinate_affine="sform"` makes sform define coordinate geometry."""
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        qform = np.diag([5.0, 6.0, 7.0, 1.0])
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, sform)
        img.header.set_sform(sform, code=1)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "prefer_sform.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path, coordinate_affine="sform")

        np.testing.assert_allclose(_world_coord_1d(da, "z"), [0.0, 4.0])
        np.testing.assert_allclose(
            get_voxel_to_world_affine(da)[:3, :3], np.diag([4.0, 3.0, 2.0])
        )
        # sform is primary (identity entry); qform is the distinct secondary.
        np.testing.assert_array_equal(da.vd.affines["world_to_sform"], np.eye(4))
        assert "world_to_qform" in da.vd.affines

    def test_load_nifti_coordinate_affine_qform_forces_qform(
        self, tmp_path: Path
    ) -> None:
        """`coordinate_affine="qform"` makes qform define coordinate geometry."""
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        qform = np.diag([5.0, 6.0, 7.0, 1.0])
        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, sform)
        img.header.set_sform(sform, code=1)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "prefer_qform.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path, coordinate_affine="qform")

        np.testing.assert_allclose(_world_coord_1d(da, "z"), [0.0, 7.0])
        np.testing.assert_allclose(
            get_voxel_to_world_affine(da)[:3, :3], np.diag([7.0, 6.0, 5.0])
        )
        # qform is primary (identity entry); sform is the distinct secondary.
        np.testing.assert_array_equal(da.vd.affines["world_to_qform"], np.eye(4))
        assert "world_to_sform" in da.vd.affines

    def test_load_nifti_rotated_affine_voxel_to_world(self, tmp_path: Path) -> None:
        """A rotated sform composes fully into `voxel_to_world` (no decomposition).

        The voxel-to-world index represents rotations exactly, so the sform's 90°
        rotation (mapping voxel x->world y, voxel y->world -x) is not dropped into
        a residual "world_to_sform" entry -- it lands directly in
        `voxel_to_world`, and the primary sform's own entry is identity.
        """
        # 90° rotation around z maps x→y, y→-x with spacing [2, 3, 4].
        spacing = np.array([2.0, 3.0, 4.0])
        origin = np.array([10.0, 20.0, 30.0])
        affine = np.array(
            [
                [0.0, -spacing[1], 0.0, origin[0]],
                [spacing[0], 0.0, 0.0, origin[1]],
                [0.0, 0.0, spacing[2], origin[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        data = np.random.default_rng(0).random((5, 4, 3)).astype(np.float32)
        img = nib.Nifti1Image(data, affine)
        img.header.set_sform(affine, code=1)
        nifti_path = tmp_path / "rotated.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        # NIfTI data shape is (x=5, y=4, z=3); ConfUSIus order is (z=3, y=4, x=5),
        # so permuting the affine's rows/cols 0<->2 gives the expected voxel_to_world.
        expected_voxel_to_world = affine[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(
            get_voxel_to_world_affine(da), expected_voxel_to_world
        )
        np.testing.assert_array_equal(da.vd.affines["world_to_sform"], np.eye(4))

    def test_load_nifti_sheared_affine_correct_spacing(self, tmp_path: Path) -> None:
        """Sheared affine uses decompose44 spacings, not (wrong) column norms."""
        # Pure shear along x for the y axis: world y-spacing is still 1,
        # but the column norm of the y column is sqrt(1 + 0.5^2) ≈ 1.118.
        affine = np.array(
            [
                [1.0, 0.5, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        data = np.random.default_rng(0).random((3, 4, 5)).astype(np.float32)
        img = nib.Nifti1Image(data, affine)
        img.header.set_sform(affine, code=1)
        nifti_path = tmp_path / "sheared.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)

        # NIfTI data shape is (x=3, y=4, z=5); ConfUSIus order is (z=5, y=4, x=3).
        # All voxel spacings should be 1 (true pixdim), not sqrt(1.25) ≈ 1.118.
        np.testing.assert_allclose(_world_coord_1d(da, "x"), [0.0, 1.0, 2.0])
        np.testing.assert_allclose(_world_coord_1d(da, "y"), [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_allclose(_world_coord_1d(da, "z"), [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_load_nifti_rotated_affine_maps_voxel_indices_to_world(
        self, tmp_path: Path
    ) -> None:
        """voxel_to_world correctly maps voxel indices to world-space coordinates."""
        # Affine with rotation (90° around z) + zoom [2, 3, 4] + translation [10, 20, 30].
        spacing = np.array([2.0, 3.0, 4.0])
        origin = np.array([10.0, 20.0, 30.0])
        affine = np.array(
            [
                [0.0, -spacing[1], 0.0, origin[0]],
                [spacing[0], 0.0, 0.0, origin[1]],
                [0.0, 0.0, spacing[2], origin[2]],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        data = np.zeros((5, 4, 3), dtype=np.float32)
        img = nib.Nifti1Image(data, affine)
        img.header.set_sform(affine, code=1)
        nifti_path = tmp_path / "transform_check.nii.gz"
        img.to_filename(nifti_path)

        da = load_nifti(nifti_path)
        voxel_to_world = get_voxel_to_world_affine(da)

        # voxel_to_world uses ConfUSIus (z, y, x) row / (k, j, i) column convention:
        # voxel_to_world @ [k, j, i, 1] → [wz, wy, wx, 1].
        for i, j, k in [(0, 0, 0), (2, 1, 0), (4, 3, 2)]:
            world_xyz = (affine @ np.array([i, j, k, 1.0]))[:3]
            world_expected_zyx = world_xyz[[2, 1, 0]]
            world_actual = (voxel_to_world @ np.array([k, j, i, 1.0]))[:3]
            np.testing.assert_allclose(world_actual, world_expected_zyx, atol=1e-10)

    def test_load_nifti_no_valid_affine_warns(self, tmp_path: Path) -> None:
        """Loading a NIfTI with both codes 0 warns and uses pixdim for coordinates."""
        import struct

        data = np.random.default_rng(0).random((4, 3, 2)).astype(np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms([2.0, 3.0, 4.0])
        # Use uncompressed .nii so we can patch the binary header directly;
        # nibabel resets codes to non-zero values during to_filename().
        nifti_path = tmp_path / "no_affine.nii"
        img.to_filename(nifti_path)

        # Patch qform_code (byte 252) and sform_code (byte 254) to 0.
        # Both are int16 LE per the NIfTI-1 specification.
        with open(nifti_path, "r+b") as f:
            f.seek(252)
            f.write(struct.pack("<hh", 0, 0))

        with pytest.warns(UserWarning, match="sform_code and qform_code are 0"):
            da = load_nifti(nifti_path)

        # No affines stored — neither sform/qform code nor affines dict.
        assert not da.vd.affines
        assert "sform_code" not in da.attrs
        assert "qform_code" not in da.attrs
        # Coordinates built from pixdim only: origin 0, step = voxel size.
        # NIfTI shape is (x=4, y=3, z=2); ConfUSIus order is (z=2, y=3, x=4).
        np.testing.assert_allclose(_world_coord_1d(da, "x"), [0.0, 2.0, 4.0, 6.0])
        np.testing.assert_allclose(_world_coord_1d(da, "y"), [0.0, 3.0, 6.0])
        np.testing.assert_allclose(_world_coord_1d(da, "z"), [0.0, 4.0])

    def test_load_nifti_no_valid_affine_2d_preserves_units(
        self, tmp_path: Path
    ) -> None:
        """Pixdim-only fallback still applies units for present spatial dimensions."""
        import struct

        data = np.arange(12, dtype=np.float32).reshape(4, 3)
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms([2.0, 3.0])
        img.header.set_xyzt_units(xyz="mm", t="sec")
        nifti_path = tmp_path / "no_affine_2d.nii"
        img.to_filename(nifti_path)

        with open(nifti_path, "r+b") as f:
            f.seek(252)
            f.write(struct.pack("<hh", 0, 0))

        with pytest.warns(UserWarning, match="sform_code and qform_code are 0"):
            da = load_nifti(nifti_path)

        # `create_voxeldata` pads the missing spatial dim to a canonical
        # singleton `k`, so `z` is present (with default units) even though only
        # 2 spatial dims were declared in the NIfTI header.
        assert da.dims == ("k", "j", "i")
        assert da.sizes["k"] == 1
        assert "z" in da.coords
        assert da.coords["x"].attrs["units"] == "mm"
        assert da.coords["y"].attrs["units"] == "mm"
        np.testing.assert_allclose(_world_coord_1d(da, "x"), [0.0, 2.0, 4.0, 6.0])
        np.testing.assert_allclose(_world_coord_1d(da, "y"), [0.0, 3.0, 6.0])

    def test_load_nifti_lazy(self, tmp_path: Path) -> None:
        """Loading creates lazy Dask array."""
        import dask.array as dask_array

        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_lazy.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        result = load_nifti(nifti_path)

        assert isinstance(result.data, dask_array.Array)

    @pytest.mark.parametrize(("slope", "inter"), [(1.0, 0.0), (0.5, 2.0), (1.0, -3.0)])
    def test_load_nifti_does_not_materialize_array_proxy(
        self, tmp_path: Path, slope: float, inter: float
    ) -> None:
        """Loading never eagerly reads nibabel's ArrayProxy into memory (issue #329).

        Regression test for the bug where `np.asanyarray(img.dataobj)` converted the
        lazy `ArrayProxy` into a concrete `numpy.memmap` before wrapping it in Dask,
        which then copied the whole array while building the graph. `ArrayProxy.__array__`
        is exactly the method that eager conversion goes through, so it must not be
        called until the resulting Dask array is actually computed.
        """
        from nibabel.arrayproxy import ArrayProxy

        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_no_materialize.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_slope_inter(slope, inter)
        img.to_filename(nifti_path)
        expected = np.asarray(nib.Nifti1Image.from_filename(nifti_path).dataobj).T

        with (
            patch.object(
                ArrayProxy,
                "__array__",
                side_effect=AssertionError("proxy materialized"),
            ),
            patch.object(
                ArrayProxy,
                "__getitem__",
                side_effect=AssertionError("eager voxel read"),
            ),
        ):
            result = load_nifti(nifti_path)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result.data.compute(), expected)

    @pytest.mark.parametrize(
        ("shape", "target", "expected_chunks"),
        [
            ((5, 4), 40, ((1,), (4,), (5,))),
            ((5, 4), 21, ((1,), (2, 2), (5,))),
            ((5, 4), 4, ((1,), (1,) * 4, (2, 2, 1))),
            ((5, 4, 3), 80, ((2, 1), (4,), (5,))),
            ((5, 4, 3), 21, ((1,) * 3, (2, 2), (5,))),
        ],
    )
    def test_auto_chunks_for_spatial_images(
        self,
        tmp_path: Path,
        shape: tuple[int, ...],
        target: int,
        expected_chunks: tuple[tuple[int, ...], ...],
    ) -> None:
        """Spatial images split in disk order when they exceed the byte target."""
        data = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
        path = tmp_path / "image.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": target}):
            result = load_nifti(path)

        assert result.chunks == expected_chunks
        expected = data.T[np.newaxis] if data.ndim == 2 else data.T
        np.testing.assert_array_equal(result.values, expected)

    @pytest.mark.parametrize(
        ("target", "time_chunks"), [(500, (2, 2, 1)), (100, (1,) * 5)]
    )
    def test_auto_chunks_keep_volumes_intact(
        self, tmp_path: Path, target: int, time_chunks: tuple[int, ...]
    ) -> None:
        """Automatic chunks group whole frames up to the configured byte target."""
        data = np.arange(4 * 5 * 6 * 5, dtype=np.int16).reshape(4, 5, 6, 5)
        path = tmp_path / "recording.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": target}):
            result = load_nifti(path)

        assert result.chunks == (time_chunks, (6,), (5,), (4,))
        np.testing.assert_array_equal(result.values, data.T)

    @pytest.mark.parametrize(
        ("outer_shape", "volume_budget", "outer_chunks"),
        [
            ((1, 5), 2, ((2, 2, 1),)),
            ((5, 3), 2, ((1, 1, 1), (2, 2, 1))),
            ((3, 5, 2), 7, ((2, 2, 1), (1, 1), (3,))),
            ((3, 2, 2, 5), 24, ((2,), (2,), (2, 2, 1), (3,))),
        ],
    )
    def test_auto_chunks_follow_disk_order(
        self,
        tmp_path: Path,
        outer_shape: tuple[int, ...],
        volume_budget: int,
        outer_chunks: tuple[tuple[int, ...], ...],
    ) -> None:
        """Chunks span slower axes only after all faster axes fit."""
        shape = (2, 3, 4, *outer_shape)
        data = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
        path = tmp_path / "multidimensional.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": volume_budget * 48}):
            result = load_nifti(path)

        assert result.chunks == (*outer_chunks, (4,), (3,), (2,))
        expected = data.transpose(*range(4, data.ndim), 3, 2, 1, 0)
        np.testing.assert_array_equal(result.values, expected.squeeze())

    def test_load_nifti_explicit_tuple_chunks(self, tmp_path: Path) -> None:
        """Loading with an explicit tuple `chunks` produces the requested chunk shape.

        `chunks` is documented in ConfUSIus (post-transpose) axis order; internally it
        must be reversed before being applied to the pre-transpose `ArrayProxy` so
        the resulting per-axis chunk sizes line up correctly after transposing.
        """
        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_tuple_chunks.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        # ConfUSIus order is (z, y, x) = (4, 6, 8); request chunks of (2, 3, 4).
        result = load_nifti(nifti_path, chunks=(2, 3, 4))

        assert result.data.chunksize == (2, 3, 4)
        np.testing.assert_allclose(result.data.compute(), data.T)

    def test_load_nifti_mismatched_tuple_chunks_length(self, tmp_path: Path) -> None:
        """A wrong-length tuple `chunks` is passed through unchanged; Dask errors."""
        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_bad_chunks.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with pytest.raises(ValueError, match="Chunks and shape must be"):
            load_nifti(nifti_path, chunks=(2, 3))

    def test_load_nifti_rejects_non_nifti_image(
        self, tmp_path: Path, monkeypatch
    ) -> None:
        """Loading rejects objects returned by nibabel that are not NIfTI images."""
        minc_path = tmp_path / "not_really_nifti.mnc"
        minc_path.write_bytes(b"placeholder")

        monkeypatch.setattr(nib, "load", lambda _: object())

        with pytest.raises(ValueError, match="Only NIfTI-1 and NIfTI-2 formats"):
            load_nifti(minc_path)

    def test_load_nifti_with_sidecar(self, nifti_with_sidecar: Path) -> None:
        """Loading with sidecar JSON merges metadata."""
        da = load_nifti(nifti_with_sidecar)

        assert da.attrs.get("custom_meta") == "test_value"
        assert da.attrs.get("acquisition") == "test_acq"

    def test_load_nifti_inherits_bids_sidecars(self, tmp_path: Path) -> None:
        """BIDS sidecars inherit from root to recording-specific JSON files."""
        bids_root = tmp_path / "dataset"
        fusi_dir = bids_root / "rawdata" / "sub-01" / "ses-01" / "fusi"
        fusi_dir.mkdir(parents=True)
        (bids_root / "dataset_description.json").write_text("{}")
        (bids_root / "pwd.json").write_text(
            json.dumps({"TaskName": "rest", "Manufacturer": "root"})
        )
        (bids_root / "task-other_pwd.json").write_text(
            json.dumps({"ignored_task": "ignored"})
        )
        (bids_root / "task-rest_angio.json").write_text(
            json.dumps({"ignored_suffix": "ignored"})
        )
        (fusi_dir / "sub-01_ses-01_task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "local", "custom_meta": "kept"})
        )

        data = np.zeros((2, 3, 4), dtype=np.float32)
        nifti_path = fusi_dir / "sub-01_ses-01_task-rest_acq-3dfusi_pwd.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.attrs["task_name"] == "rest"
        assert da.attrs["manufacturer"] == "local"
        assert da.attrs["custom_meta"] == "kept"
        assert "ignored_task" not in da.attrs
        assert "ignored_suffix" not in da.attrs

    def test_load_nifti_warns_and_ignores_same_level_bids_sidecars(
        self, tmp_path: Path
    ) -> None:
        """Multiple applicable sidecars in the same BIDS folder are ignored."""
        bids_root = tmp_path / "dataset"
        fusi_dir = bids_root / "rawdata" / "sub-01" / "ses-01" / "fusi"
        fusi_dir.mkdir(parents=True)
        (bids_root / "dataset_description.json").write_text("{}")
        (bids_root / "pwd.json").write_text(
            json.dumps({"TaskName": "rest", "Manufacturer": "root"})
        )
        (fusi_dir / "task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "folder", "InstitutionName": "folder"})
        )
        (fusi_dir / "sub-01_ses-01_task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "local", "custom_meta": "ignored"})
        )

        data = np.zeros((2, 3, 4), dtype=np.float32)
        nifti_path = fusi_dir / "sub-01_ses-01_task-rest_acq-3dfusi_pwd.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with pytest.warns(UserWarning, match="Multiple BIDS JSON sidecars"):
            da = load_nifti(nifti_path)

        assert da.attrs["task_name"] == "rest"
        assert da.attrs["manufacturer"] == "root"
        assert "institution_name" not in da.attrs
        assert "custom_meta" not in da.attrs

    def test_load_nifti_with_non_bids_name_reads_local_sidecar(
        self, tmp_path: Path
    ) -> None:
        """Non-BIDS-looking NIfTI names still use the local JSON sidecar."""
        data = np.zeros((2, 3, 4), dtype=np.float32)
        nifti_path = tmp_path / "sub-01.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)
        (tmp_path / "sub-01.json").write_text(json.dumps({"custom_meta": "kept"}))

        da = load_nifti(nifti_path)

        assert da.attrs["custom_meta"] == "kept"

    def test_load_nifti_preserves_sidecar_extra_affines(self, tmp_path: Path) -> None:
        """Sidecar `ConfUSIusAffines` entries survive qform/sform merge (#221)."""
        rng = np.random.default_rng(0)
        data = rng.random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "extra_affines.nii.gz"
        # Both qform and sform valid, so the secondary form produces a named
        # attrs["affines"] entry to merge the sidecar entry alongside.
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_sform(np.eye(4), code=2)
        img.header.set_qform(np.eye(4), code=1)
        img.to_filename(nifti_path)

        extra_affine = [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        sidecar = {"ConfUSIusAffines": {"bspline_initialization": extra_affine}}
        with open(tmp_path / "extra_affines.json", "w") as f:
            json.dump(sidecar, f)

        da = load_nifti(nifti_path)

        assert bool(da.vd.affines)
        assert "bspline_initialization" in da.vd.affines
        np.testing.assert_allclose(
            da.vd.affines["bspline_initialization"], extra_affine
        )
        # The secondary NIfTI header affine (qform, since sform is primary) must
        # still be present alongside the sidecar entry.
        assert "world_to_qform" in da.vd.affines

    def test_load_nifti_invalid_sidecar_warns(self, tmp_path: Path) -> None:
        """Loading warns when the sidecar violates fUSI-BIDS validation rules."""
        data = np.arange(2 * 3 * 4 * 5, dtype=np.float32).reshape(2, 3, 4, 5)
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms([1.0, 1.0, 1.0, 1.0])
        nifti_path = tmp_path / "invalid_sidecar.nii.gz"
        img.to_filename(nifti_path)

        sidecar_path = tmp_path / "invalid_sidecar.json"
        with open(sidecar_path, "w") as f:
            json.dump(
                {"RepetitionTime": 1.0, "VolumeTiming": [0.0, 1.0, 2.0, 3.0, 4.0]},
                f,
            )

        with pytest.warns(UserWarning, match="fUSI-BIDS validation warning"):
            da = load_nifti(nifti_path)

        np.testing.assert_allclose(da.coords["time"].values, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_load_nifti_coordinate_affine_sform_invalid_raises(
        self, tmp_path: Path
    ) -> None:
        """`coordinate_affine="sform"` with an invalid sform raises, even if qform is valid.

        `"sform"` *forces* the sform to define the geometry -- unlike `"auto"`, there
        is no silent fallback to qform or to pixdim when the requested form isn't
        valid.
        """
        qform = np.diag([2.0, 3.0, 4.0, 1.0])
        data = np.zeros((4, 3, 2), dtype=np.float32)
        img = nib.Nifti1Image(data, qform)
        img.header.set_sform(np.eye(4), code=0)
        img.header.set_qform(qform, code=1)
        nifti_path = tmp_path / "sform_invalid.nii.gz"
        img.to_filename(nifti_path)

        with pytest.raises(ValueError, match="coordinate_affine='sform'"):
            load_nifti(nifti_path, coordinate_affine="sform")

    def test_load_nifti_coordinate_affine_qform_invalid_raises(
        self, tmp_path: Path
    ) -> None:
        """`coordinate_affine="qform"` with an invalid qform raises, even if sform is valid.

        Mirrors `test_load_nifti_coordinate_affine_sform_invalid_raises`.
        """
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        data = np.zeros((4, 3, 2), dtype=np.float32)
        img = nib.Nifti1Image(data, sform)
        img.header.set_sform(sform, code=1)
        img.header.set_qform(np.eye(4), code=0)
        nifti_path = tmp_path / "qform_invalid.nii.gz"
        img.to_filename(nifti_path)

        with pytest.raises(ValueError, match="coordinate_affine='qform'"):
            load_nifti(nifti_path, coordinate_affine="qform")

    def test_load_nifti_extra_dims_named_j_i_fall_back_with_warning(
        self, tmp_path: Path
    ) -> None:
        """Extra axes sidecar-named `j`/`i` are rejected, falling back to `dim4`/`dim5`.

        `k`/`j`/`i` (native voxel dims) and `z`/`y`/`x` (their derived world
        coordinate names) are reserved for the canonical spatial axes. A
        sidecar `ConfUSIusDim{N}Name` claiming one of these for an extra
        (non-spatial) axis is rejected with a warning; the axis keeps its
        default `dim{N}` name instead of being promoted to a real spatial dim.
        """
        data = np.arange(1 * 1 * 1 * 1 * 3 * 2, dtype=np.float32).reshape(
            1, 1, 1, 1, 3, 2
        )
        nifti_path = tmp_path / "extra_j_i.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "extra_j_i.json", "w") as f:
            json.dump(
                {"ConfUSIusDim4Name": "j", "ConfUSIusDim5Name": "i"},
                f,
            )

        with pytest.warns(UserWarning, match="reserved canonical spatial dim name"):
            da = load_nifti(nifti_path)

        assert da.dims == ("dim4", "dim5", "k", "j", "i")
        assert da.sizes["dim4"] == 3
        assert da.sizes["dim5"] == 2
        assert da.sizes["k"] == 1
        assert da.sizes["j"] == 1
        assert da.sizes["i"] == 1
        np.testing.assert_allclose(da.coords["dim4"].values, [0.0, 1.0, 2.0])
        np.testing.assert_allclose(da.coords["dim5"].values, [0.0, 1.0])

    def test_load_nifti_1d_data_is_padded_to_canonical_kji(
        self, tmp_path: Path
    ) -> None:
        """A genuinely 1D NIfTI (only `i`) is still a canonical, indexed array.

        `load_nifti` always builds through `create_voxeldata`, which pads
        any missing `k`/`j`/`i` to a singleton -- every loaded array ends up
        indexed, regardless of how many spatial dims the file actually has.
        """
        data = np.arange(5, dtype=np.float32)
        nifti_path = tmp_path / "one_d.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.dims == ("k", "j", "i")
        assert da.sizes["k"] == 1
        assert da.sizes["j"] == 1
        np.testing.assert_array_equal(da.values.reshape(-1), data)

    def test_load_nifti_extra_dim_named_k_falls_back_with_warning(
        self, tmp_path: Path
    ) -> None:
        """An extra axis sidecar-named `k` is rejected, falling back to `dim4`.

        `k` is reserved for the canonical spatial voxel dim on the third NIfTI
        axis, so a sidecar override claiming it for an extra (non-spatial)
        axis is rejected with a warning rather than producing a name
        collision when the array is later built.
        """
        data = np.zeros((3, 1, 1, 1, 2), dtype=np.float32)
        nifti_path = tmp_path / "extra_k.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with open(tmp_path / "extra_k.json", "w") as f:
            json.dump({"ConfUSIusDim4Name": "k"}, f)

        with pytest.warns(UserWarning, match="reserved canonical spatial dim name"):
            da = load_nifti(nifti_path)

        assert da.dims == ("dim4", "k", "j", "i")
        assert da.sizes["dim4"] == 2
        assert da.sizes["i"] == 3


class TestSaveNifti:
    """Tests for `save_nifti` function."""

    @pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
    @pytest.mark.parametrize("nifti_version", [1, 2])
    @pytest.mark.parametrize("single_pose", [False, True])
    def test_save_chunk_template_roundtrip(
        self, tmp_path, sample_voxeldata_3dt_pose, extension, nifti_version, single_pose
    ):
        """Chunks preserve pose labels, voxel values, geometry, timing, and options."""
        # Build the labeled stack through the supported pose constructor.
        original = stack_poses(
            [sample_voxeldata_3dt_pose.isel(pose=p) for p in range(2)],
            pose=[2, 10],
        )
        if single_pose:
            original = original.isel(pose=[0])
        template = tmp_path / f"sub-01_chunk-{{chunk}}_pwd{extension}"
        original.fusi.save(template, nifti_version=nifti_version, sform_code=4)

        actual = load_nifti(template)
        np.testing.assert_array_equal(actual.pose, original.pose)
        np.testing.assert_allclose(actual.values, original.values)
        for position in range(original.sizes["pose"]):
            np.testing.assert_allclose(
                actual.isel(pose=position).time, original.isel(pose=position).time
            )
        np.testing.assert_allclose(
            get_voxel_to_world_affine(actual),
            get_voxel_to_world_affine(original),
            atol=1e-6,
        )
        for label in original.pose.values:
            path = tmp_path / f"sub-01_chunk-{label}_pwd{extension}"
            image = nib.load(path)
            assert isinstance(
                image, nib.Nifti1Image if nifti_version == 1 else nib.Nifti2Image
            )
            assert image.header["sform_code"] == 4
            assert (tmp_path / f"sub-01_chunk-{label}_pwd.json").is_file()
        assert not template.exists()

    @pytest.mark.parametrize(
        "template", ["{chunk}/pwd.nii", "chunk-{chunk}_{chunk}_pwd.nii"]
    )
    def test_save_chunk_template_invalid(
        self, tmp_path, sample_voxeldata_3dt_pose, template
    ):
        """Invalid placeholders fail before creating files."""
        with pytest.raises(ValueError, match="exactly one"):
            save_nifti(sample_voxeldata_3dt_pose, tmp_path / template)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("template", [False, True])
    def test_zero_delay_in_chunk_sidecar(
        self, tmp_path, sample_voxeldata_3dt_pose, template
    ):
        """A zero trigger delay is explicit in both literal and templated chunk files."""
        data = sample_voxeldata_3dt_pose
        time = data.time.copy(data=data.time.values - data.time.values[0, 0])
        time.attrs["volume_acquisition_reference"] = "start"
        data = data.assign_coords(time=time)
        if template:
            save_nifti(data, tmp_path / "sub-01_chunk-{chunk}_pwd.nii")
            later = json.loads((tmp_path / "sub-01_chunk-1_pwd.json").read_text())
            assert later["DelayAfterTrigger"] == pytest.approx(0.25)
        else:
            save_nifti(data.isel(pose=0), tmp_path / "sub-01_chunk-0_pwd.nii")
        first = json.loads((tmp_path / "sub-01_chunk-0_pwd.json").read_text())
        assert first["RepetitionTime"] == pytest.approx(0.5)
        assert first["DelayAfterTrigger"] == 0.0

    def test_save_chunk_template_requires_pose(self, tmp_path, sample_voxeldata_3dt):
        """A template requires an actual pose dimension."""
        with pytest.raises(ValueError, match="requires a 'pose' dimension"):
            save_nifti(sample_voxeldata_3dt, tmp_path / "chunk-{chunk}.nii")
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("labels", [[-1, 2], [0.5, 1.5], ["a", "b"]])
    def test_save_chunk_template_invalid_labels(
        self, tmp_path, sample_voxeldata_3dt_pose, labels
    ):
        """Labels that cannot number files are rejected with the relabelling call."""
        original = sample_voxeldata_3dt_pose.vd.assign_geometry_coords(pose=labels)

        with pytest.raises(ValueError, match=r"assign_geometry_coords\(pose="):
            save_nifti(original, tmp_path / "chunk-{chunk}.nii")
        assert not list(tmp_path.iterdir())

    def test_save_chunk_template_loads_poses_sorted_by_label(
        self, tmp_path, sample_voxeldata_3dt_pose
    ):
        """Unsorted integer labels are valid; chunks come back in numeric order."""
        original = sample_voxeldata_3dt_pose.vd.assign_geometry_coords(pose=[7, 3])
        path = tmp_path / "sub-01_chunk-{chunk}_pwd.nii.gz"

        save_nifti(original, path)
        loaded = load_nifti(path)

        np.testing.assert_array_equal(loaded.pose, [3, 7])
        for label in (3, 7):
            np.testing.assert_allclose(
                loaded.sel(pose=label).values, original.sel(pose=label).values
            )

    def test_save_invalid_extension_raises(self, tmp_path, sample_voxeldata_3d):
        """Saving rejects paths without a NIfTI extension."""
        da = sample_voxeldata_3d.drop_vars("time")

        with pytest.raises(ValueError, match=r"\.nii or \.nii\.gz"):
            save_nifti(da, tmp_path / "not_nifti.json")

    def test_invalid_named_affine_rejected_before_save(
        self, sample_voxeldata_3d
    ) -> None:
        """Invalid named geometry is rejected before it can reach a saver."""
        da = sample_voxeldata_3d.drop_vars("time")
        with pytest.raises(ValueError, match="must have shape"):
            da.vd.set_affine("world_to_qform", np.zeros((3, 3)))

    def test_save_rejects_pose_dimension(
        self, tmp_path, sample_voxeldata_3dt_pose
    ) -> None:
        """A `pose` dimension is rejected; NIfTI has only one spatial qform/sform."""
        with pytest.raises(ValueError, match=r"\{chunk\} placeholder"):
            save_nifti(sample_voxeldata_3dt_pose, tmp_path / "grid.nii.gz")

        save_nifti(
            sample_voxeldata_3dt_pose.isel(pose=0), tmp_path / "single_pose.nii.gz"
        )

    def test_save_2d_dataarray(self, tmp_path) -> None:
        """Saving 2D DataArray inserts only the missing spatial axis."""
        data = np.random.default_rng(0).random((6, 8)).astype(np.float32)
        da = _create_nifti_voxeldata(data, dims=("j", "i"))

        output_path = tmp_path / "output_2d.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        # NIfTI order: (x, y, z) — only the missing z slot is inserted.
        assert loaded.shape == (8, 6, 1)
        np.testing.assert_array_almost_equal(
            np.asarray(loaded.dataobj), data.T[..., None]
        )

    def test_save_3d_dataarray(self, tmp_path):
        """Saving 3D DataArray keeps the payload 3D on disk."""
        data = np.random.default_rng(0).random((6, 8, 10)).astype(np.float32)
        da = _create_nifti_voxeldata(data, dims=("k", "j", "i"))

        output_path = tmp_path / "output_3d.nii"
        save_nifti(da, output_path)

        assert output_path.exists()
        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        # NIfTI order: (x, y, z).
        assert loaded.shape == (10, 8, 6)
        np.testing.assert_array_almost_equal(
            np.asarray(loaded.dataobj), data.transpose(2, 1, 0)
        )

    def test_save_4d_dataarray(self, tmp_path):
        """Saving 4D DataArray creates valid NIfTI file."""
        data = np.random.default_rng(0).random((4, 6, 8, 10)).astype(np.float32)
        da = _create_nifti_voxeldata(data, dims=("time", "k", "j", "i"))

        output_path = tmp_path / "output_4d.nii.gz"
        save_nifti(da, output_path)

        assert output_path.exists()
        assert output_path.suffixes == [".nii", ".gz"]
        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.shape == (10, 8, 6, 4)  # NIfTI order: (x, y, z, time)
        np.testing.assert_array_almost_equal(
            np.asarray(loaded.dataobj), data.transpose(3, 2, 1, 0)
        )

    def test_save_5d_dataarray_preserves_extra_dim_order(self, tmp_path) -> None:
        """Saving with an extra non-standard dim keeps it after `time` in NIfTI order."""
        data = np.arange(2 * 4 * 3 * 5 * 6, dtype=np.float32).reshape(2, 4, 3, 5, 6)
        da = _create_nifti_voxeldata(data, dims=("channel", "time", "k", "j", "i"))

        output_path = tmp_path / "output_5d.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.shape == (6, 5, 3, 4, 2)
        np.testing.assert_array_equal(
            np.asarray(loaded.dataobj), data.transpose(4, 3, 2, 1, 0)
        )

        roundtripped = load_nifti(output_path)
        assert roundtripped.dims == ("channel", "time", "k", "j", "i")
        np.testing.assert_array_equal(roundtripped.values, data)

    def test_save_4d_no_time_writes_dim4_sidecar(self, tmp_path) -> None:
        """Saving a 4D non-time payload writes a 5D NIfTI with degenerate time and `ConfUSIusDim4Name`."""
        data = np.arange(3 * 4 * 5 * 6, dtype=np.float64).reshape(3, 4, 5, 6)
        da = _create_nifti_voxeldata(
            data,
            dims=("component", "k", "j", "i"),
            coords={
                "component": np.arange(3, dtype=np.float64),
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(5, dtype=np.float64),
                "x": np.arange(6, dtype=np.float64),
            },
        )

        output_path = tmp_path / "bspl.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        # NIfTI shape: (x, y, z, time=1, component=3)
        assert loaded.shape == (6, 5, 4, 1, 3)
        # The synthetic time slot does not encode a real TR.
        assert loaded.header.get_zooms()[3] == pytest.approx(0.0)
        # The component coord starts at 0 with regular spacing 1.0, so the
        # sidecar only needs the name (the coord is recoverable from pixdim).
        assert loaded.header.get_zooms()[4] == pytest.approx(1.0)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "component"
        assert "ConfUSIusDim4Coordinates" not in sidecar

    def test_save_non_time_payload_roundtrips_original_dim_layout(
        self, tmp_path
    ) -> None:
        """Missing spatial axes are inserted as singletons on save and preserved on load."""
        data = np.arange(3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6)
        da = _create_nifti_voxeldata(
            data,
            dims=("component", "k", "i"),
            coords={
                "component": np.arange(3, dtype=np.float64),
                "z": np.arange(4, dtype=np.float64),
                "x": np.arange(6, dtype=np.float64),
            },
        )

        output_path = tmp_path / "component_z_x.nii.gz"
        save_nifti(da, output_path)

        roundtripped = load_nifti(output_path)
        # `y` was missing on save; NIfTI requires a length-1 `y` slot, so the
        # roundtrip exposes it as a singleton axis (the loader cannot tell it
        # apart from a genuine unitary `y`).
        assert roundtripped.dims == ("component", "k", "j", "i")
        assert roundtripped.sizes == {"component": 3, "k": 4, "j": 1, "i": 6}
        np.testing.assert_array_equal(
            roundtripped.coords["component"].values, [0, 1, 2]
        )
        np.testing.assert_array_equal(roundtripped.squeeze("j", drop=True).values, data)

    def test_save_string_extra_coord_roundtrips_through_sidecar(self, tmp_path) -> None:
        """String-valued extra-dim coordinates roundtrip through the JSON sidecar."""
        data = np.zeros((3, 4, 6, 8), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("component", "k", "j", "i"),
            coords={
                "component": ["z", "y", "x"],
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(6, dtype=np.float64),
                "x": np.arange(8, dtype=np.float64),
            },
        )

        output_path = tmp_path / "component_strings.nii.gz"
        save_nifti(da, output_path)

        roundtripped = load_nifti(output_path)
        np.testing.assert_array_equal(
            roundtripped.coords["component"].values, ["z", "y", "x"]
        )
        np.testing.assert_array_equal(roundtripped.values, data)

    def test_save_irregular_extra_coord_writes_dim_coordinates(self, tmp_path) -> None:
        """When the extra coord cannot be recovered from `pixdim`, the sidecar stores the values."""
        data = np.zeros((2, 4, 8, 10), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("channel", "k", "j", "i"),
            coords={
                "channel": [3.5, 7.0],  # not 0-based regular spacing
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "irregular.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "channel"
        assert sidecar["ConfUSIusDim4Coordinates"] == [3.5, 7.0]

    def test_save_constant_extra_coord_writes_dim_coordinates(self, tmp_path) -> None:
        """A constant extra-dim coord has a zero step, so the sidecar stores the values."""
        data = np.zeros((3, 4, 6, 8), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("component", "k", "j", "i"),
            coords={
                "component": [0.0, 0.0, 0.0],  # degenerate step = 0
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(6, dtype=np.float64),
                "x": np.arange(8, dtype=np.float64),
            },
        )

        output_path = tmp_path / "constant.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.structarr["pixdim"][5] == pytest.approx(0.0)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "component"
        assert sidecar["ConfUSIusDim4Coordinates"] == [0.0, 0.0, 0.0]

        roundtripped = load_nifti(output_path)
        np.testing.assert_array_equal(
            roundtripped.coords["component"].values, np.array([0.0, 0.0, 0.0])
        )

    def test_save_singleton_extra_coord_roundtrips(self, tmp_path) -> None:
        """A singleton extra-dim coord is treated as vacuously regular and roundtrips."""
        data = np.zeros((1, 4, 6, 8), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("component", "k", "j", "i"),
            coords={
                "component": [0.0],
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(6, dtype=np.float64),
                "x": np.arange(8, dtype=np.float64),
            },
        )

        output_path = tmp_path / "singleton.nii.gz"
        save_nifti(da, output_path)

        roundtripped = load_nifti(output_path)
        assert roundtripped.dims == ("component", "k", "j", "i")
        assert roundtripped.sizes["component"] == 1
        np.testing.assert_array_equal(roundtripped.coords["component"].values, [0.0])

    def test_empty_extra_coord_rejected_by_voxeldata_validation(self) -> None:
        """Zero-length extra dimensions are invalid VoxelData, so they cannot save."""
        with pytest.raises(ValueError, match="zero-length dimensions.*'component'"):
            _create_nifti_voxeldata(
                np.zeros((0, 4, 6, 8), dtype=np.float32),
                dims=("component", "k", "j", "i"),
                coords={
                    "component": np.array([], dtype=np.float64),
                    "z": np.arange(4, dtype=np.float64),
                    "y": np.arange(6, dtype=np.float64),
                    "x": np.arange(8, dtype=np.float64),
                },
            )

    def test_save_extra_dim_coord_attrs_roundtrip_through_sidecar(
        self, tmp_path
    ) -> None:
        """Extra-dim coordinate attrs are preserved through the JSON sidecar."""
        da = _create_nifti_voxeldata(
            np.zeros((2, 4, 8, 10), dtype=np.float32),
            dims=("channel", "k", "j", "i"),
            coords={
                "channel": xr.DataArray(
                    [0.0, 2.0],
                    dims=["channel"],
                    attrs={"units": "a.u.", "long_name": "Channel"},
                ),
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "channel_attrs.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "channel_attrs.json") as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Attrs"] == {
            "units": "a.u.",
            "long_name": "Channel",
        }

        roundtripped = load_nifti(output_path)
        assert roundtripped.coords["channel"].attrs == {
            "units": "a.u.",
            "long_name": "Channel",
        }

    def test_save_5d_with_time_writes_dim4_sidecar(self, tmp_path) -> None:
        """Saving a 5D payload with `time` writes `ConfUSIusDim4Name` (1st extra)."""
        data = np.arange(2 * 6 * 4 * 8 * 10, dtype=np.float32).reshape(2, 6, 4, 8, 10)
        da = _create_nifti_voxeldata(
            data,
            dims=("channel", "time", "k", "j", "i"),
            coords={
                "channel": np.arange(2, dtype=np.float64),
                "time": np.arange(6) * 0.1,
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "vol5d.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "channel"
        assert "ConfUSIusDim4Coordinates" not in sidecar

    def test_save_negative_regular_extra_coord_uses_signed_pixdim(
        self, tmp_path
    ) -> None:
        """Regular zero-based negative extra coords use signed `pixdim`, not sidecar values."""
        da = _create_nifti_voxeldata(
            np.zeros((3, 4, 8, 10), dtype=np.float32),
            dims=("channel", "k", "j", "i"),
            coords={
                "channel": np.array([0.0, -2.0, -4.0]),
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "negative_channel_spacing.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.structarr["pixdim"][5] == pytest.approx(-2.0)

        with open(tmp_path / "negative_channel_spacing.json") as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "channel"
        assert "ConfUSIusDim4Coordinates" not in sidecar

        roundtripped = load_nifti(output_path)
        np.testing.assert_array_equal(
            roundtripped.coords["channel"].values, np.array([0.0, -2.0, -4.0])
        )

    def test_save_too_many_extras_raises(self, tmp_path) -> None:
        """Saving more extra dims than NIfTI supports raises ValueError."""
        data = np.zeros((2, 2, 2, 2, 4, 8, 10), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("a", "b", "c", "d", "k", "j", "i"),
            coords={
                **{
                    name: np.arange(2, dtype=np.float64)
                    for name in ("a", "b", "c", "d")
                },
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        with pytest.raises(ValueError, match="extra dimensions"):
            save_nifti(da, tmp_path / "too_many.nii.gz")

    def test_save_three_extras_no_time_ok(self, tmp_path) -> None:
        """3 extras without `time` is allowed (uses NIfTI axes 4, 5, 6)."""
        data = np.zeros((2, 2, 2, 4, 8, 10), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("a", "b", "c", "k", "j", "i"),
            coords={
                **{name: np.arange(2, dtype=np.float64) for name in ("a", "b", "c")},
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "three_extras.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "a"
        assert sidecar["ConfUSIusDim5Name"] == "b"
        assert sidecar["ConfUSIusDim6Name"] == "c"

    def test_save_three_extras_with_time_ok(self, tmp_path) -> None:
        """3 extras with `time` fit NIfTI's 7-axis limit (uses NIfTI axes 4, 5, 6)."""
        data = np.zeros((2, 2, 2, 6, 4, 8, 10), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("a", "b", "c", "time", "k", "j", "i"),
            coords={
                **{name: np.arange(2, dtype=np.float64) for name in ("a", "b", "c")},
                "time": np.arange(6) * 0.1,
                "z": np.arange(4, dtype=np.float64),
                "y": np.arange(8, dtype=np.float64),
                "x": np.arange(10, dtype=np.float64),
            },
        )

        output_path = tmp_path / "three_extras_with_time.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = output_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["ConfUSIusDim4Name"] == "a"
        assert sidecar["ConfUSIusDim5Name"] == "b"
        assert sidecar["ConfUSIusDim6Name"] == "c"

    def test_save_negative_spatial_coord_roundtrips_via_signed_affine(
        self, tmp_path
    ) -> None:
        """Regular negative spatial coords round-trip through the NIfTI affine."""
        da = _create_nifti_voxeldata(
            np.zeros((2, 3, 4), dtype=np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=np.diag([1.0, 1.0, -1.0, 1.0]),
        )

        output_path = tmp_path / "negative_x.nii.gz"
        save_nifti(da, output_path)

        loaded = load_nifti(output_path)
        np.testing.assert_array_equal(
            _world_coord_1d(loaded, "x"), np.array([0.0, -1.0, -2.0, -3.0])
        )

    def test_save_non_uniform_coords_warns(self, tmp_path):
        """Saving a DataArray with non-uniform coordinate spacing emits a warning."""
        data = np.random.default_rng(0).random((4, 2, 3)).astype(np.float32)
        with pytest.raises(ValueError, match="Spacing for dimension 'z'"):
            _create_nifti_voxeldata(
                data,
                dims=("k", "j", "i"),
                coords={
                    "z": [0.0, 1.0, 3.0, 6.0],
                    "y": [0.0, 1.0],
                    "x": [0.0, 1.0, 2.0],
                },
            )

    def test_save_creates_sidecar(self, tmp_path, sample_voxeldata_3d):
        """Saving always creates a JSON sidecar alongside the NIfTI file."""
        da = sample_voxeldata_3d.drop_vars("time").copy()
        da.attrs["task_name"] = "test"
        da.attrs["custom"] = "value"

        output_path = tmp_path / "with_sidecar.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = tmp_path / "with_sidecar.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["TaskName"] == "test"
        assert sidecar["custom"] == "value"
        assert "RepetitionTime" not in sidecar

    def test_save_drops_non_json_serializable_attrs(
        self, tmp_path, sample_voxeldata_3d
    ) -> None:
        """Non-JSON-serializable attrs (e.g. matplotlib colormaps) are dropped, not
        stringified, and do not prevent the sidecar from being written."""
        from matplotlib.colors import ListedColormap

        da = sample_voxeldata_3d.drop_vars("time").copy()
        da.attrs["cmap"] = ListedColormap(["red", "blue"])
        da.attrs["task_name"] = "test"

        output_path = tmp_path / "non_serializable.nii.gz"
        with pytest.warns(UserWarning, match="non-JSON-serializable"):
            save_nifti(da, output_path)

        sidecar_path = tmp_path / "non_serializable.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert "ConfUSIusCmap" not in sidecar
        assert "cmap" not in sidecar
        assert sidecar["TaskName"] == "test"

    def test_save_maps_processing_metadata_to_sidecar_fields(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Processing metadata uses BIDS fields or ConfUSIus-prefixed equivalents."""
        da = sample_voxeldata_3dt.copy()
        # Use non-uniform time to force VolumeTiming (instead of RepetitionTime) in the
        # sidecar — BIDS disallows FrameAcquisitionDuration alongside RepetitionTime.
        da = da.assign_coords(
            time=xr.DataArray(
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.6],
                dims=["time"],
                attrs={
                    "units": "s",
                    "volume_acquisition_duration": 0.3,
                    "volume_acquisition_reference": "start",
                },
            )
        )
        da.attrs.update(
            {
                "long_name": "Power Doppler intensity",
                "cmap": "gray",
                "compound_sampling_frequency": 500.0,
                "clutter_filters": "Index-based SVD [50, +inf[",
                "clutter_filter_window_duration": 0.6,
                "clutter_filter_window_stride": 0.6,
                "axial_velocity_lag": 2,
                "axial_velocity_spatial_kernel": 3,
            }
        )

        output_path = tmp_path / "processing_metadata.nii.gz"
        with pytest.warns(UserWarning, match="non-uniform sampling"):
            save_nifti(da, output_path)

        sidecar_path = tmp_path / "processing_metadata.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ClutterFilters"] == "Index-based SVD [50, +inf["
        assert sidecar["ClutterFilterWindowDuration"] == pytest.approx(600)
        assert sidecar["ClutterFilterWindowStride"] == pytest.approx(600)
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(0.3)
        assert sidecar["ConfUSIusAxialVelocityLag"] == 2
        assert sidecar["ConfUSIusAxialVelocitySpatialKernel"] == 3
        assert sidecar["ConfUSIusLongName"] == "Power Doppler intensity"
        assert sidecar["ConfUSIusCmap"] == "gray"
        assert "long_name" not in sidecar
        assert "clutter_filters" not in sidecar
        assert "clutter_filter_window_duration" not in sidecar
        assert "volume_acquisition_duration" not in sidecar
        assert "volume_acquisition_reference" not in sidecar

    def test_save_maps_probe_and_beamforming_metadata(
        self, tmp_path, sample_voxeldata_3d
    ) -> None:
        """Canonical probe and beamforming metadata use standard fUSI-BIDS fields."""
        da = sample_voxeldata_3d.drop_vars("time").copy()
        da.attrs["probe_number_of_elements"] = 128
        da.attrs["beamforming_sound_velocity"] = 1520.0

        output_path = tmp_path / "beamforming_metadata.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = tmp_path / "beamforming_metadata.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ProbeNumberOfElements"] == 128
        assert sidecar["BeamformingSoundVelocity"] == 1520.0
        assert "probe_number_of_elements" not in sidecar
        assert "beamforming_sound_velocity" not in sidecar

    def test_save_sidecar_serializes_extra_affines(self, tmp_path, sample_voxeldata_3d):
        """Extra affines that are not qform/sform are written to the sidecar."""
        da = sample_voxeldata_3d.drop_vars("time").copy()
        da.vd.set_voxel_to_world(
            da.vd.voxel_to_world,
            named_affines={
                "world_to_template": np.array(
                    [
                        [1.0, 0.0, 0.0, 4.0],
                        [0.0, 1.0, 0.0, 5.0],
                        [0.0, 0.0, 1.0, 6.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                )
            },
            inplace=True,
        )

        output_path = tmp_path / "extra_affines.nii.gz"
        save_nifti(da, output_path)

        sidecar_path = tmp_path / "extra_affines.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ConfUSIusAffines"]["world_to_template"] == [
            [1.0, 0.0, 0.0, 4.0],
            [0.0, 1.0, 0.0, 5.0],
            [0.0, 0.0, 1.0, 6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def test_save_sidecar_omits_affines_written_to_header(
        self, tmp_path, sample_voxeldata_3d
    ):
        """Affines already written to qform/sform are omitted from the sidecar."""
        template_affine = np.array(
            [
                [1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 5.0],
                [0.0, 0.0, 1.0, 6.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        scanner_affine = np.array(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [1.0, 0.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        lab_affine = np.array(
            [
                [1.0, 0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0, -2.0],
                [0.0, 0.0, 1.0, -3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        da = sample_voxeldata_3d.drop_vars("time").copy()
        da.vd.set_voxel_to_world(
            da.vd.voxel_to_world,
            named_affines={
                "world_to_template": template_affine,
                "world_to_scanner": scanner_affine,
                "world_to_lab": lab_affine,
            },
            inplace=True,
        )

        output_path = tmp_path / "selected_affines.nii.gz"
        save_nifti(
            da,
            output_path,
            sform="world_to_template",
            qform="world_to_scanner",
        )

        sidecar_path = tmp_path / "selected_affines.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ConfUSIusAffines"] == {
            "world_to_lab": [
                [1.0, 0.0, 0.0, -1.0],
                [0.0, 1.0, 0.0, -2.0],
                [0.0, 0.0, 1.0, -3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        }

    def test_save_sidecar_keeps_qform_affine_when_qform_not_written(self, tmp_path):
        """A stored qform affine stays in the sidecar when `qform_code` is 0."""
        qform_affine = np.array(
            [
                [1.0, 0.0, 0.0, 4.0],
                [0.0, 1.0, 0.0, 5.0],
                [0.0, 0.0, 1.0, 6.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        da = _create_nifti_voxeldata(
            np.zeros((4, 3, 2), dtype=np.float32),
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4, dtype=float),
                "y": np.arange(3, dtype=float),
                "x": np.arange(2, dtype=float),
            },
            affines={"world_to_qform": qform_affine},
            attrs={},
        )

        output_path = tmp_path / "qform_not_written.nii.gz"
        save_nifti(da, output_path, qform_code=0)

        sidecar_path = tmp_path / "qform_not_written.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ConfUSIusAffines"]["world_to_qform"] == [
            [1.0, 0.0, 0.0, 4.0],
            [0.0, 1.0, 0.0, 5.0],
            [0.0, 0.0, 1.0, 6.0],
            [0.0, 0.0, 0.0, 1.0],
        ]

    def test_save_rejects_world_units_nifti_cannot_declare(
        self, tmp_path, sample_voxeldata_3d
    ):
        """Units without a NIfTI code raise instead of reloading as millimeters."""
        da = sample_voxeldata_3d.vd.convert_world_units("cm")

        with pytest.raises(ValueError, match="convert_world_units"):
            save_nifti(da, tmp_path / "centimeters.nii.gz")

    def test_save_invalid_time_units_raises(self, tmp_path, sample_voxeldata_3dt):
        """Saving rejects unsupported time units."""
        da = sample_voxeldata_3dt.copy()
        da.coords["time"].attrs["units"] = "fortnight"

        with pytest.raises(ValueError, match="Unknown time unit"):
            save_nifti(da, tmp_path / "invalid_time_units.nii.gz")

    def test_save_single_volume_time_coord_uses_volume_timing(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A single time point is stored via `VolumeTiming`, not `RepetitionTime`."""
        da = sample_voxeldata_3dt.isel(time=slice(0, 1)).copy()
        da.coords["time"].attrs["volume_acquisition_duration"] = 0.25
        output_path = tmp_path / "single_volume.nii.gz"

        save_nifti(da, output_path)

        sidecar_path = tmp_path / "single_volume.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == [10.0]
        assert sidecar["FrameAcquisitionDuration"] == 0.25
        assert "RepetitionTime" not in sidecar

        loaded = load_nifti(output_path)
        np.testing.assert_allclose(loaded.coords["time"].values, [10.0])

    def test_save_single_volume_without_duration_raises(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A single time point without duration metadata cannot be inferred and raises."""
        da = sample_voxeldata_3dt.isel(time=slice(0, 1)).copy()
        da.coords["time"].attrs.pop("volume_acquisition_duration", None)

        output_path = tmp_path / "single_volume_no_duration.nii.gz"
        with pytest.raises(ValueError, match="missing 'volume_acquisition_duration'"):
            save_nifti(da, output_path)

    def test_save_scalar_time_coordinate_without_time_dim(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Saving a 3D slice with scalar `time` coord writes single-volume timing."""
        da = sample_voxeldata_3dt.isel(time=0).copy()
        da.coords["time"].attrs.pop("volume_acquisition_reference", None)
        da.coords["time"].attrs.pop("volume_acquisition_duration", None)
        output_path = tmp_path / "scalar_time_coord.nii.gz"

        with pytest.warns(UserWarning, match="FrameAcquisitionDuration is REQUIRED"):
            save_nifti(da, output_path)

        sidecar_path = tmp_path / "scalar_time_coord.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == [10.0]
        assert "RepetitionTime" not in sidecar

    def test_save_boolean_data_writes_uint8(
        self, tmp_path, sample_voxeldata_3d
    ) -> None:
        """Boolean payloads are stored as uint8 because NIfTI does not support bool."""
        threshold = float(sample_voxeldata_3d.mean().item())
        da = sample_voxeldata_3d.drop_vars("time") > threshold
        output_path = tmp_path / "bool_payload.nii.gz"

        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.get_data_dtype() == np.dtype(np.uint8)
        np.testing.assert_array_equal(
            np.asarray(loaded.dataobj),
            da.values.transpose(2, 1, 0).astype(np.uint8),
        )

    def test_save_nifti2_writes_nifti2_image(
        self, tmp_path, sample_voxeldata_3d
    ) -> None:
        """Saving with `nifti_version=2` produces a NIfTI-2 image."""
        da = sample_voxeldata_3d.drop_vars("time")

        output_path = tmp_path / "output_nifti2.nii"
        save_nifti(da, output_path, nifti_version=2)

        loaded = nib.nifti2.Nifti2Image.from_filename(output_path)
        assert isinstance(loaded, nib.nifti2.Nifti2Image)

    def test_save_valid_derived_metadata_emits_no_validation_warning(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Valid derived timing metadata does not trigger BIDS validation warnings."""
        da = sample_voxeldata_3dt.copy()
        da.coords["time"].attrs["volume_acquisition_duration"] = 0.25

        output_path = tmp_path / "invalid_metadata.nii.gz"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_nifti(da, output_path)

        assert not any("fUSI-BIDS validation warning" in str(w.message) for w in caught)

        sidecar_path = tmp_path / "invalid_metadata.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["RepetitionTime"] == pytest.approx(0.5)
        assert "FrameAcquisitionDuration" not in sidecar

    def test_save_regular_center_reference_converts_delay_to_onset(self, tmp_path):
        """Regular timings with center reference are written as onset-based BIDS timings."""
        time_values = np.array([0.5, 1.0, 1.5, 2.0])
        original = _create_nifti_voxeldata(
            np.random.default_rng(0).random((4, 2, 2, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    time_values,
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "center",
                        "volume_acquisition_duration": 0.5,
                    },
                )
            },
        )

        nifti_path = tmp_path / "center_reference.nii.gz"
        save_nifti(original, nifti_path)

        with open(tmp_path / "center_reference.json") as f:
            sidecar = json.load(f)

        assert sidecar["RepetitionTime"] == pytest.approx(0.5)
        assert sidecar["DelayAfterTrigger"] == pytest.approx(0.25)

    def test_save_irregular_end_reference_converts_volume_timing_to_onset(
        self, tmp_path
    ):
        """Irregular timings with end reference are written as onset-based VolumeTiming."""
        time_values = np.array([1.0, 2.5, 3.8, 5.6])
        original = _create_nifti_voxeldata(
            np.random.default_rng(0).random((4, 2, 2, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    time_values,
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "end",
                        "volume_acquisition_duration": 0.4,
                    },
                ),
                "z": [0.0, 1.0],
                "y": [0.0, 1.0],
                "x": [0.0, 1.0],
            },
        )

        nifti_path = tmp_path / "end_reference_irregular.nii.gz"
        with pytest.warns(UserWarning, match="non-uniform sampling"):
            save_nifti(original, nifti_path)

        with open(tmp_path / "end_reference_irregular.json") as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == pytest.approx([0.6, 2.1, 3.4, 5.2])
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(0.4)

    def test_save_serializes_consistent_2d_slice_time_coordinate(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 2D absolute `slice_time` is exported when onset-relative timing is constant."""
        da = sample_voxeldata_3dt.copy()
        time_values = da.coords["time"].values
        da = da.assign_coords(
            slice_time=xr.DataArray(
                time_values[:, np.newaxis] + np.array([0.0, 0.1, 0.2, 0.3]),
                dims=("time", "k"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        output_path = tmp_path / "slice_time_2d.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "slice_time_2d.json") as f:
            sidecar = json.load(f)

        assert sidecar["SliceTiming"] == pytest.approx([0.0, 0.1, 0.2, 0.3])
        assert sidecar["SliceEncodingDirection"] == "k"

    def test_save_skips_inconsistent_2d_slice_time_coordinate(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 2D `slice_time` is omitted when relative slice timing varies across volumes."""
        da = sample_voxeldata_3dt.copy()
        time_values = da.coords["time"].values
        varying_offsets = np.tile(np.array([0.0, 0.1, 0.2, 0.3]), (da.sizes["time"], 1))
        varying_offsets[1, -1] += 0.05
        da = da.assign_coords(
            slice_time=xr.DataArray(
                time_values[:, np.newaxis] + varying_offsets,
                dims=("time", "k"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        output_path = tmp_path / "slice_time_2d_inconsistent.nii.gz"
        with pytest.warns(UserWarning, match="cannot represent per-volume variation"):
            save_nifti(da, output_path)

        with open(tmp_path / "slice_time_2d_inconsistent.json") as f:
            sidecar = json.load(f)

        assert "SliceTiming" not in sidecar
        assert "SliceEncodingDirection" not in sidecar

    def test_save_serializes_1d_slice_time_with_scalar_time_coordinate(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 1D absolute `slice_time` is exported for scalar-time 3D snapshots."""
        da = sample_voxeldata_3dt.isel(time=0).copy()
        da.coords["time"].attrs["volume_acquisition_duration"] = 0.25
        da.coords["time"].attrs["volume_acquisition_reference"] = "start"
        da = da.assign_coords(
            slice_time=xr.DataArray(
                da.coords["time"].item() + np.array([0.0, 0.1, 0.2, 0.3]),
                dims=("k",),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_scalar_time.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "slice_time_1d_scalar_time.json") as f:
            sidecar = json.load(f)

        assert sidecar["SliceTiming"] == pytest.approx([0.0, 0.1, 0.2, 0.3])
        assert sidecar["SliceEncodingDirection"] == "k"

    def test_save_1d_slice_time_requires_scalar_time_coordinate(self, tmp_path) -> None:
        """A 1D `slice_time` on time-series data is invalid VoxelData."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((2, 4, 3, 2), dtype=np.float32),
                dims=["time", "k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        [0.0, 1.0],
                        dims=["time"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 1.0,
                        },
                    ),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        [0.0, 0.1, 0.2, 0.3],
                        dims=["k"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.1,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_requires_scalar.nii.gz"
        with pytest.raises(ValueError, match="must have dims"):
            save_nifti(da, output_path)

    def test_per_slice_frame_selection_omits_slice_timing(
        self, sample_voxeldata_3dt
    ) -> None:
        """Selecting a different frame per slice leaves no shared volume onset."""
        series = sample_voxeldata_3dt
        offsets = np.arange(series.sizes["k"]) * 0.05
        series = series.assign_coords(
            slice_time=xr.DataArray(
                series.time.values[:, None] + offsets,
                dims=("time", "k"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.05,
                },
            )
        )
        snapshot = series.isel(
            time=xr.DataArray(np.arange(series.sizes["k"]), dims="k")
        )

        with pytest.warns(UserWarning, match="requires a scalar `time`"):
            image, sidecar = convert_to_nifti(snapshot)

        np.testing.assert_array_equal(image.dataobj, snapshot.values.T)
        assert "SliceTiming" not in sidecar
        assert "SliceEncodingDirection" not in sidecar

    def test_save_1d_slice_time_without_time_coordinate_warns(self, tmp_path) -> None:
        """A 1D `slice_time` without `time` cannot be exported to BIDS."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((4, 3, 2), dtype=np.float32),
                dims=["k", "j", "i"],
                coords={
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        [0.0, 0.1, 0.2, 0.3],
                        dims=["k"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.1,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_no_time.nii.gz"
        with pytest.warns(UserWarning, match="without a `time` coordinate"):
            save_nifti(da, output_path)

        with open(tmp_path / "slice_time_1d_no_time.json") as f:
            sidecar = json.load(f)

        assert "SliceTiming" not in sidecar

    def test_save_1d_slice_time_without_frame_duration_warns(self, tmp_path) -> None:
        """A scalar-time snapshot without frame duration cannot export `SliceTiming`."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((4, 3, 2), dtype=np.float32),
                dims=["k", "j", "i"],
                coords={
                    "time": xr.DataArray(10.0, attrs={"units": "s"}),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        [10.0, 10.1, 10.2, 10.3], dims=["k"], attrs={"units": "s"}
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_no_duration.nii.gz"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_nifti(da, output_path)

        assert any(
            "Cannot infer frame acquisition duration for a 1D `slice_time` coordinate"
            in str(w.message)
            for w in caught
        )

        with open(tmp_path / "slice_time_1d_no_duration.json") as f:
            sidecar = json.load(f)

        assert "SliceTiming" not in sidecar

    # NumPy scalars other than float64 are not `float` instances; they were ignored.
    @pytest.mark.parametrize("slice_duration", [0.2, np.float32(0.2)])
    def test_save_1d_slice_time_converts_slice_reference_to_start(
        self, tmp_path, slice_duration
    ) -> None:
        """A 1D `slice_time` honors its own acquisition reference metadata."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((2, 3, 2), dtype=np.float32),
                dims=["k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        10.0,
                        attrs={
                            "units": "s",
                            "volume_acquisition_duration": 0.25,
                            "volume_acquisition_reference": "start",
                        },
                    ),
                    "k": np.arange(2),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        [10.2, 10.4],
                        dims=["k"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_duration": slice_duration,
                            "volume_acquisition_reference": "end",
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_end_reference.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "slice_time_1d_end_reference.json") as f:
            sidecar = json.load(f)

        assert sidecar["SliceTiming"] == pytest.approx([0.0, 0.2], abs=1e-6)

    def test_save_invalid_1d_slice_time_dimension_is_skipped(self, tmp_path) -> None:
        """A 1D `slice_time` on a non-spatial dimension is skipped silently."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((2, 4, 3, 2), dtype=np.float32),
                dims=["channel", "k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        10.0,
                        attrs={
                            "units": "s",
                            "volume_acquisition_duration": 0.25,
                            "volume_acquisition_reference": "start",
                        },
                    ),
                    "channel": [0, 1],
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        [10.0, 10.1],
                        dims=["channel"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.1,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_1d_invalid_dim.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "slice_time_1d_invalid_dim.json") as f:
            sidecar = json.load(f)

        assert "SliceTiming" not in sidecar

    def test_save_invalid_2d_slice_time_shape_warns(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 3D `slice_time` is invalid VoxelData."""
        da = sample_voxeldata_3dt.copy()
        da.coords["time"].attrs["volume_acquisition_reference"] = "start"
        da = da.assign_coords(
            slice_time=xr.DataArray(
                np.zeros(
                    (
                        sample_voxeldata_3dt.sizes["time"],
                        sample_voxeldata_3dt.sizes["k"],
                        sample_voxeldata_3dt.sizes["j"],
                    )
                ),
                dims=("time", "k", "j"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        output_path = tmp_path / "slice_time_invalid_shape.nii.gz"
        with pytest.raises(ValueError, match="must have dims"):
            save_nifti(da, output_path)

    def test_save_2d_slice_time_on_non_spatial_dim_is_skipped(self, tmp_path) -> None:
        """A `slice_time` coordinate must keep `time` first after canonicalization."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((2, 2, 4, 3, 2), dtype=np.float32),
                dims=["channel", "time", "k", "j", "i"],
                coords={
                    "channel": [0, 1],
                    "time": xr.DataArray(
                        [0.0, 1.0],
                        dims=["time"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 1.0,
                        },
                    ),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        np.zeros((2, 2)),
                        dims=("time", "channel"),
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.1,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_2d_non_spatial_dim.nii.gz"
        with pytest.raises(ValueError, match="must have dims"):
            save_nifti(da, output_path)

    def test_save_2d_slice_time_without_time_coordinate_warns(self, tmp_path) -> None:
        """A 2D `slice_time` without a `time` coordinate cannot be exported."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((2, 4, 3, 2), dtype=np.float32),
                dims=["time", "k", "j", "i"],
                coords={
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        np.zeros((2, 4)),
                        dims=("time", "k"),
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.0,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_2d_no_time_coord.nii.gz"
        with pytest.raises(
            ValueError, match="Missing required coordinate for dimension 'time'"
        ):
            save_nifti(da, output_path)

    def test_save_2d_slice_time_without_frame_duration_raises(self, tmp_path) -> None:
        """A `time` dimension without a duration cannot be saved, even with `slice_time`."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((1, 4, 3, 2), dtype=np.float32),
                dims=["time", "k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        [10.0],
                        dims=["time"],
                        attrs={"units": "s", "volume_acquisition_reference": "start"},
                    ),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        np.zeros((1, 4)) + np.array([10.0, 10.1, 10.2, 10.3]),
                        dims=("time", "k"),
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.1,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "slice_time_2d_no_duration.nii.gz"
        with pytest.raises(ValueError, match="missing 'volume_acquisition_duration'"):
            save_nifti(da, output_path)

    def test_save_invalid_time_reference_raises(self, tmp_path) -> None:
        """Saving rejects invalid `volume_acquisition_reference` values."""
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((4, 3, 2), dtype=np.float32),
                dims=["k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        10.0,
                        attrs={
                            "units": "s",
                            "volume_acquisition_duration": 0.25,
                            "volume_acquisition_reference": "middle",
                        },
                    ),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                },
            )
        )

        with pytest.raises(
            ValueError, match="Unknown time volume_acquisition_reference"
        ):
            save_nifti(da, tmp_path / "invalid_time_reference.nii.gz")

    def test_save_nifti_validation_runtime_error_warns(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Unexpected sidecar validation failures degrade to a warning when saving."""
        output_path = tmp_path / "save_validation_runtime_error.nii.gz"

        with (
            patch(
                "confusius.io.nifti.validate_metadata", side_effect=RuntimeError("boom")
            ),
            pytest.warns(UserWarning, match="fUSI-BIDS validation warning: boom"),
        ):
            save_nifti(sample_voxeldata_3dt, output_path)

    def test_named_qform_selects_requested_affine(self, tmp_path):
        """`qform=` selects the requested affine key from `attrs['affines']`."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        selected_affine = np.diag([1.0, 1.0, 1.0, 1.0])
        different_affine = np.diag([9.0, 9.0, 9.0, 1.0])
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={
                "world_to_qform": different_affine,
                "world_to_template": selected_affine,
            },
            attrs={},
        )
        output_path = tmp_path / "selected_qform.nii.gz"
        save_nifti(da, output_path, qform="world_to_template")

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        q = loaded.header.get_qform()
        np.testing.assert_allclose(q[:3, :3], np.eye(3), atol=1e-6)

    def test_default_qform_key_from_attrs_used_when_no_kwarg(self, tmp_path):
        """When `qform` is omitted, `world_to_qform` is used if present."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        world_to_qform = np.eye(4)
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 3.0,
                "y": np.arange(3) * 3.0,
                "x": np.arange(2) * 3.0,
            },
            affines={"world_to_qform": world_to_qform},
            attrs={},
        )
        output_path = tmp_path / "default_qform_key.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        np.testing.assert_allclose(
            loaded.header.get_qform()[:3, :3], np.diag([3.0, 3.0, 3.0]), atol=1e-6
        )

    def test_sheared_coordinate_defining_affine_is_written_to_sform(self, tmp_path):
        """A sheared coordinate-defining affine is written to sform and preserves pixdim."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        sheared_affine = np.array(
            [
                [1.0, 0.25, 0.0, 4.0],
                [0.0, 1.0, 0.0, 5.0],
                [0.0, 0.0, 1.0, 6.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={"world_to_qform": sheared_affine},
            attrs={},
        )
        output_path = tmp_path / "sheared_qform_promoted.nii.gz"
        with pytest.warns(
            UserWarning, match="coordinate-defining affine contains shear"
        ):
            save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_qform(coded=True)[1] == 0
        assert loaded.header.get_sform(coded=True)[1] == 2
        expected_sform = sheared_affine[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(loaded.header.get_sform(), expected_sform, atol=1e-6)
        np.testing.assert_allclose(
            loaded.header.structarr["pixdim"][1:4], [1.0, 1.0, 1.0]
        )

        sidecar_path = tmp_path / "sheared_qform_promoted.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert "ConfUSIusAffines" not in sidecar

    def test_sheared_qform_with_explicit_sform_disables_qform_without_overwriting_sform(
        self, tmp_path
    ):
        """A sheared qform can't be rescued into an already-requested sform.

        Regression test: the sform rescue used to only check whether
        `resolved_keys["sform"]` was `None`, so when a caller explicitly requests
        (or has stored) its own sform, a sheared qform used to be silently dropped
        from both qform and sform, with a misleading warning claiming it was moved
        to sform. It must instead disable qform, leave the explicitly requested
        sform untouched, and keep the sheared geometry recoverable from the
        ConfUSIusAffines sidecar (not written to the NIfTI header).
        """
        data = np.zeros((4, 3, 2), dtype=np.float32)
        sheared_affine = np.array(
            [
                [1.0, 0.25, 0.0, 4.0],
                [0.0, 1.0, 0.0, 5.0],
                [0.0, 0.0, 1.0, 6.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        world_to_template = np.diag([2.0, 2.0, 2.0, 1.0])
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={
                "world_to_qform": sheared_affine,
                "world_to_template": world_to_template,
            },
            attrs={},
        )
        output_path = tmp_path / "sheared_qform_explicit_sform.nii.gz"
        with pytest.warns(
            UserWarning, match="sform is already used for a different affine"
        ):
            save_nifti(da, output_path, sform="world_to_template")

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_qform(coded=True)[1] == 0
        np.testing.assert_allclose(
            loaded.header.get_sform(), world_to_template, atol=1e-6
        )

        sidecar_path = tmp_path / "sheared_qform_explicit_sform.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        np.testing.assert_allclose(
            sidecar["ConfUSIusAffines"]["world_to_qform"], sheared_affine.tolist()
        )

    def test_named_sform_sets_sform_code(self, tmp_path):
        """Providing `sform=` writes a sform with code=2 (ALIGNED_ANAT) by default."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        world_to_sform = np.diag([2.0, 2.0, 2.0, 1.0])
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 2.0,
                "y": np.arange(3) * 2.0,
                "x": np.arange(2) * 2.0,
            },
            affines={"world_to_template": world_to_sform},
            attrs={},
        )
        output_path = tmp_path / "named_sform.nii.gz"
        save_nifti(da, output_path, sform="world_to_template")

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_sform(coded=True)[1] == 2

    def test_named_sform_code_kwarg_overrides_attrs(self, tmp_path):
        """sform_code= kwarg takes precedence over attrs['sform_code']."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        world_to_sform = np.diag([1.0, 1.0, 1.0, 1.0])
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={"world_to_sform": world_to_sform},
            attrs={"sform_code": 1},
        )
        output_path = tmp_path / "sform_code_override.nii.gz"
        save_nifti(da, output_path, sform="world_to_sform", sform_code=2)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_sform(coded=True)[1] == 2

    def test_explicit_qform_code_kwarg_overrides_attrs(self, tmp_path):
        """qform_code= kwarg takes precedence over attrs['qform_code']."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            attrs={"qform_code": 1},
        )
        output_path = tmp_path / "qform_code_override.nii.gz"
        save_nifti(da, output_path, qform_code=2)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_qform(coded=True)[1] == 2

    def test_form_codes_from_attrs_used_when_no_kwarg(self, tmp_path):
        """qform_code and sform_code from attrs are written when no kwarg is given."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        world_to_sform = np.diag([1.0, 1.0, 1.0, 1.0])
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={"world_to_sform": world_to_sform},
            attrs={"qform_code": 2, "sform_code": 2},
        )
        output_path = tmp_path / "codes_from_attrs.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_qform(coded=True)[1] == 2
        assert loaded.header.get_sform(coded=True)[1] == 2

    def test_invalid_qform_key_raises(self, tmp_path):
        """Selecting a missing qform key raises a clear error."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
            affines={"world_to_template": np.eye(4)},
            attrs={},
        )

        with pytest.raises(
            ValueError,
            match=r"qform='world_to_scanner' not found in data_array\.vd\.affines",
        ):
            save_nifti(
                da, tmp_path / "invalid_qform_key.nii.gz", qform="world_to_scanner"
            )

    def test_no_sform_kwarg_falls_back_to_voxel_to_world(self, tmp_path):
        """Without `sform=` and no attrs `world_to_sform`, sform still gets
        written -- falling back to `voxel_to_world` directly with code=2
        (ALIGNED_ANAT), same as qform's own fallback."""
        data = np.zeros((4, 3, 2), dtype=np.float32)
        da = _create_nifti_voxeldata(
            data,
            dims=("k", "j", "i"),
            coords={
                "z": np.arange(4) * 1.0,
                "y": np.arange(3) * 1.0,
                "x": np.arange(2) * 1.0,
            },
        )
        output_path = tmp_path / "no_sform.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.get_sform(coded=True)[1] == 2
        expected_sform = get_voxel_to_world_affine(da)[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(loaded.header.get_sform(), expected_sform, atol=1e-6)

    def test_save_voxel_to_world_data_missing_voxel_dim_inserts_singleton(
        self, tmp_path: Path
    ) -> None:
        """Saving a DataArray built without an explicit middle voxel dim inserts it as size 1.

        `create_voxeldata` canonicalizes `dims=("k", "i")` (missing `j`, unlike
        `test_save_2d_dataarray`'s missing-leading-dim case) by inserting `j` as a
        singleton at construction time -- every canonical fUSI DataArray carries all
        three voxel dims, so `save_nifti` never sees a genuinely dim-less input.
        """
        da = _create_nifti_voxeldata(
            np.arange(4 * 6, dtype=np.float32).reshape(4, 6), dims=("k", "i")
        )
        assert da.sizes["j"] == 1

        output_path = tmp_path / "missing_j.nii.gz"
        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        # NIfTI order (x, y, z) = (i, j, k); the singleton j slot stays size 1.
        assert loaded.shape == (6, 1, 4)
        np.testing.assert_array_equal(np.asarray(loaded.dataobj), da.values.T)

    def test_save_empty_voxel_coordinate_raises(self, tmp_path: Path) -> None:
        """Saving a voxel-to-world DataArray with an empty voxel coordinate raises.

        Caught by `canonicalize_voxeldata`'s zero-length-dimension check, which
        `save_nifti` runs before ever reaching NIfTI-specific serialization logic.
        """
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((0, 4, 6), dtype=np.float32),
                dims=("k", "j", "i"),
                coords={
                    "k": np.array([], dtype=np.int64),
                    "j": np.arange(4),
                    "i": np.arange(6),
                },
            )
        )

        with pytest.raises(ValueError, match="zero-length dimensions.*'k'"):
            save_nifti(da, tmp_path / "empty_k.nii.gz")

    def test_save_irregular_voxel_coordinate_raises(self, tmp_path: Path) -> None:
        """Saving a voxel-to-world DataArray with irregular voxel spacing raises.

        NIfTI's `pixdim`-based grid geometry requires a single regular step per
        axis; a native voxel coordinate that is not regularly sampled cannot be
        represented and must be rejected rather than silently approximated.
        """
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                np.zeros((4, 3, 2), dtype=np.float32),
                dims=("k", "j", "i"),
                coords={
                    "k": np.array([0, 1, 2, 10], dtype=np.int64),
                    "j": np.arange(3),
                    "i": np.arange(2),
                },
            )
        )

        with pytest.raises(
            ValueError, match="requires regularly sampled voxel coordinates.*'k'"
        ):
            save_nifti(da, tmp_path / "irregular_k.nii.gz")


class TestConvertToNifti:
    """Tests for conversion to in-memory NIfTI images and metadata."""

    @pytest.mark.parametrize("nifti_version", [1, 2])
    def test_explicit_zero_transform_codes_survive_writing(
        self, tmp_path, sample_voxeldata_3d, nifti_version
    ):
        """NiBabel keeps both forms disabled when serializing the converted image."""
        img, _ = convert_to_nifti(
            sample_voxeldata_3d.drop_vars("time"),
            nifti_version,
            qform_code=0,
            sform_code=0,
        )
        path = tmp_path / "uncoded.nii"
        img.to_filename(path)
        for image in (img, type(img).from_filename(path)):
            assert (image.header["qform_code"], image.header["sform_code"]) == (0, 0)
            np.testing.assert_allclose(image.affine, image.header.get_best_affine())

    def test_rejects_geometry_stacked_along_a_dimension(self):
        """One affine per run cannot be stored in a single NIfTI header."""
        affines = np.stack([np.eye(4), np.eye(4)])
        affines[1, 0, 3] = 5.0
        data = create_voxeldata(
            np.zeros((2, 2, 3, 4)),
            dims=("run", "k", "j", "i"),
            extra_coords={"run": [0, 1]},
            voxel_to_world=affines,
            geometry_dims=("run",),
        )

        with pytest.raises(ValueError, match="single voxel-to-world affine.*'run'"):
            convert_to_nifti(data)
        # A single run has one affine and converts like a volume built with it.
        img, _ = convert_to_nifti(data.isel(run=1))
        expected, _ = convert_to_nifti(
            create_voxeldata(
                np.zeros((2, 3, 4)), dims=("k", "j", "i"), voxel_to_world=affines[1]
            )
        )
        np.testing.assert_allclose(img.affine, expected.affine)

    def test_invalid_metadata_warns(self, sample_voxeldata_3dt):
        """Object conversion reports the offending BIDS field on export."""
        sample_voxeldata_3dt.attrs["transmit_frequency"] = -42
        with pytest.warns(UserWarning, match="TransmitFrequency"):
            convert_to_nifti(sample_voxeldata_3dt)

    def test_to_nifti_returns_nifti1_image_by_default(self, sample_voxeldata_3d):
        """Conversion defaults to a Nifti1Image, matching save_nifti's default."""
        img, _ = convert_to_nifti(sample_voxeldata_3d.drop_vars("time"))

        assert isinstance(img, nib.Nifti1Image)

    def test_to_nifti_version_2_returns_nifti2_image(self, sample_voxeldata_3d):
        """Version 2 returns a Nifti2Image."""
        img, _ = convert_to_nifti(
            sample_voxeldata_3d.drop_vars("time"), nifti_version=2
        )

        assert isinstance(img, nib.Nifti2Image)

    def test_to_nifti_preserves_data_values_and_affine(self, sample_voxeldata_3d):
        """Conversion preserves voxel values and the coordinate-defining affine."""
        da = sample_voxeldata_3d.drop_vars("time")

        img, _ = convert_to_nifti(da)

        expected_affine = get_voxel_to_world_affine(da)[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(img.affine, expected_affine, atol=1e-6)
        np.testing.assert_array_almost_equal(
            np.asarray(img.dataobj), np.asarray(da).T, decimal=5
        )

    def test_to_nifti_matches_save_nifti_header(self, tmp_path, sample_voxeldata_3d):
        """Conversion and saving agree on header fields, values, and metadata."""
        da = sample_voxeldata_3d.drop_vars("time")

        in_memory_img, metadata = convert_to_nifti(da)
        assert in_memory_img.get_data_dtype() == da.dtype
        assert in_memory_img.header.get_xyzt_units() == ("mm", "sec")
        assert int(in_memory_img.header["qform_code"]) == 2
        assert int(in_memory_img.header["sform_code"]) == 2
        np.testing.assert_allclose(in_memory_img.header.get_zooms(), [0.05, 0.1, 0.2])
        assert metadata["ConfUSIusLongName"] == "Intensity"

        nifti_path = tmp_path / "matches.nii.gz"
        save_nifti(da, nifti_path)
        on_disk_img = nib.nifti1.Nifti1Image.from_filename(nifti_path)
        assert metadata == json.loads((tmp_path / "matches.json").read_text())
        assert in_memory_img.get_data_dtype() == on_disk_img.get_data_dtype()
        assert (
            in_memory_img.header.get_xyzt_units() == on_disk_img.header.get_xyzt_units()
        )
        for field in ("pixdim", "qform_code", "sform_code"):
            np.testing.assert_array_equal(
                in_memory_img.header[field], on_disk_img.header[field]
            )

        np.testing.assert_allclose(
            in_memory_img.header.get_best_affine(),
            on_disk_img.header.get_best_affine(),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            np.asarray(in_memory_img.dataobj), np.asarray(on_disk_img.dataobj)
        )

    @pytest.mark.parametrize("copy", [False, True])
    def test_to_nifti_copy_decouples_image_from_input(self, sample_voxeldata_3d, copy):
        """Editing the image in place reaches the input only when `copy` is False."""
        da = sample_voxeldata_3d.drop_vars("time")
        original = da.values.copy()

        img, _ = convert_to_nifti(da, copy=copy)
        np.testing.assert_array_equal(np.asarray(img.dataobj), original.T)
        np.asarray(img.dataobj)[0, 0, 0] = -1.0

        assert (da.values[0, 0, 0] == -1.0) == (not copy)


class TestConvertFromNifti:
    """Tests for conversion from NiBabel images and fUSI-BIDS metadata."""

    @pytest.mark.parametrize(
        ("storage", "slope", "inter"),
        [
            ("int16", np.float32(0.5), np.float32(0)),
            ("int16", np.float32(1e38), np.float32(0)),
            ("uint32", np.float32(0.5), np.float32(0)),
            ("float32", np.float64(1), np.float32(0.25)),
            ("complex64", np.float32(2), np.float64(0)),
            (">i2", 1, 0),
        ],
    )
    def test_scaled_proxy_dtype_matches_nibabel(self, tmp_path, storage, slope, inter):
        """Chunk metadata matches NiBabel's native precision and overflow promotion."""
        from nibabel.arrayproxy import ArrayProxy

        raw = np.arange(4, dtype=storage).reshape(1, 1, 4)
        path = tmp_path / "voxels.bin"
        raw.tofile(path)
        proxy = ArrayProxy(path, (raw.shape, raw.dtype, 0, slope, inter))
        img = nib.Nifti1Image(proxy, np.eye(4))
        expected = np.asarray(proxy).T

        data = convert_from_nifti(img)
        assert data.dtype == expected.dtype
        np.testing.assert_array_equal(data.values, expected)

    def test_invalid_metadata_warns(self):
        """Object conversion reports conflicting timing fields on import."""
        img = nib.Nifti1Image(np.zeros((2, 2, 2, 3)), np.eye(4))
        with pytest.warns(UserWarning, match="mutually exclusive"):
            convert_from_nifti(
                img, sidecar={"VolumeTiming": [0, 1, 2], "RepetitionTime": 1}
            )

    @pytest.mark.filterwarnings("ignore:'slice_time' coordinate is missing")
    @pytest.mark.parametrize("direction", [None, "i-"])
    def test_header_and_sidecar_slice_axis(self, direction):
        """A missing direction uses the header and an explicit direction takes priority."""
        img = nib.Nifti1Image(np.zeros((2, 3, 2, 3)), np.eye(4))
        img.header.set_dim_info(slice=2)
        sidecar = {"RepetitionTime": 1.0, "SliceTiming": [0.1, 0.2]}
        if direction is None:
            data = convert_from_nifti(img, sidecar=sidecar)
            expected_dim, offsets, axis = "k", [0.1, 0.2], 2
        else:
            sidecar["SliceEncodingDirection"] = direction
            with pytest.warns(UserWarning, match="disagrees with the NIfTI slice axis"):
                data = convert_from_nifti(img, sidecar=sidecar)
            expected_dim, offsets, axis = "i", [0.2, 0.1], 0
        assert data.slice_time.dims == ("time", expected_dim)
        np.testing.assert_allclose(data.slice_time, np.arange(3)[:, None] + offsets)
        exported, metadata = convert_to_nifti(data)
        assert exported.header.get_dim_info()[2] == axis
        assert metadata["SliceEncodingDirection"] == expected_dim
        np.testing.assert_allclose(metadata["SliceTiming"], offsets)

    def test_from_nifti_rejects_non_nifti_image(self):
        """Conversion rejects objects that are not NiBabel NIfTI images."""
        with pytest.raises(TypeError, match="nibabel.Nifti1Image"):
            convert_from_nifti(np.zeros((4, 3, 2)))  # ty: ignore[invalid-argument-type]

    def test_from_nifti_builds_voxeldata_from_in_memory_image(self):
        """Conversion reconstructs VoxelData geometry from an in-memory image."""
        rng = np.random.default_rng(0)
        data = rng.random((8, 6, 4)).astype(np.float32)
        affine = np.diag([0.5, 0.5, 1.0, 1.0])
        affine[:3, 3] = [1.0, 2.0, 3.0]
        img = nib.Nifti1Image(data, affine)

        da = convert_from_nifti(img)

        assert da.dims == ("k", "j", "i")
        np.testing.assert_array_almost_equal(np.asarray(da), data.T, decimal=5)
        expected_z_y_x_affine = affine[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(
            get_voxel_to_world_affine(da), expected_z_y_x_affine, atol=1e-6
        )

    def test_from_nifti_matches_load_nifti(self, tmp_path):
        """Converting an in-memory image matches loading the same file."""
        rng = np.random.default_rng(0)
        data = rng.random((8, 6, 4)).astype(np.float32)
        affine = np.diag([2.0, 1.0, 0.5, 1.0])
        img = nib.Nifti1Image(data, affine)
        nifti_path = tmp_path / "test.nii.gz"
        img.to_filename(nifti_path)

        from_memory = convert_from_nifti(img)
        from_file = load_nifti(nifti_path)

        np.testing.assert_array_almost_equal(
            np.asarray(from_memory), np.asarray(from_file), decimal=5
        )
        np.testing.assert_allclose(
            get_voxel_to_world_affine(from_memory),
            get_voxel_to_world_affine(from_file),
            atol=1e-6,
        )

    @pytest.fixture
    def nifti_4d_with_sidecar(self, tmp_path):
        """Write a 4D NIfTI with 1 s header spacing and a 0.4 s sidecar spacing."""
        path = tmp_path / "test.nii.gz"
        img = nib.Nifti1Image(np.zeros((4, 3, 2, 5), dtype=np.float32), np.eye(4))
        img.header.set_xyzt_units(xyz="mm", t="sec")
        img.to_filename(path)
        (tmp_path / "test.json").write_text(json.dumps({"RepetitionTime": 0.4}))
        return path

    def test_from_nifti_does_not_look_up_sidecar_on_disk(self, nifti_4d_with_sidecar):
        """Without `sidecar`, timing comes from the header even if a JSON file exists."""
        img = nib.nifti1.Nifti1Image.from_filename(nifti_4d_with_sidecar)

        da = convert_from_nifti(img)

        np.testing.assert_allclose(da.time.values, [0.0, 1.0, 2.0, 3.0, 4.0])

    @pytest.mark.filterwarnings("ignore:Sidecar RepetitionTime")
    def test_from_nifti_with_sidecar_matches_load_nifti(self, nifti_4d_with_sidecar):
        """Sidecar attrs passed explicitly reproduce what load_nifti reads from disk."""
        img = nib.nifti1.Nifti1Image.from_filename(nifti_4d_with_sidecar)

        da = convert_from_nifti(img, sidecar={"RepetitionTime": 0.4})

        expected = load_nifti(nifti_4d_with_sidecar)
        np.testing.assert_allclose(da.time.values, [0.0, 0.4, 0.8, 1.2, 1.6])
        xr.testing.assert_identical(da, expected)

    @pytest.mark.parametrize("filename", ["test.nii", "test.nii.gz"])
    def test_from_nifti_names_file_backed_image_like_load_nifti(
        self, tmp_path, filename
    ):
        """A file-backed image is named after its file, without the NIfTI extension."""
        nifti_path = tmp_path / filename
        nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), np.eye(4)).to_filename(
            nifti_path
        )
        img = nib.nifti1.Nifti1Image.from_filename(nifti_path)

        assert convert_from_nifti(img).name == load_nifti(nifti_path).name == "test"

    def test_from_nifti_leaves_in_memory_image_unnamed(self):
        """An image with no backing file has no filename to derive a name from."""
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), np.eye(4))

        assert convert_from_nifti(img).name is None


class TestRoundtrip:
    """Tests for save/load roundtrip consistency."""

    def test_save_evaluates_lazy_payload_once(self, tmp_path, sample_voxeldata_3d):
        """Saving must not evaluate a lazy payload once for preparation and again for writing."""
        evaluations = []

        @delayed(pure=False)
        def get_payload():
            """Return the source values and record each evaluation."""
            evaluations.append(1)
            return sample_voxeldata_3d.values

        data = sample_voxeldata_3d.drop_vars("time").copy(
            data=da.from_delayed(
                get_payload(),
                shape=sample_voxeldata_3d.shape,
                dtype=sample_voxeldata_3d.dtype,
            )
        )
        path = tmp_path / "lazy.nii"
        save_nifti(data, path)

        assert len(evaluations) == 1
        np.testing.assert_array_equal(
            np.asarray(nib.Nifti1Image.from_filename(path).dataobj),
            sample_voxeldata_3d.values.T,
        )

    @pytest.mark.parametrize("units, scale", [("s", 1), ("ms", 1e3), ("us", 1e6)])
    @pytest.mark.parametrize("snapshot", [False, True])
    def test_slice_timing_units(self, sample_voxeldata_3dt, snapshot, units, scale):
        """Center-referenced timestamps export as onset offsets in seconds."""
        data = sample_voxeldata_3dt
        offsets = np.arange(data.sizes["k"]) * 0.1
        data = data.assign_coords(
            slice_time=xr.DataArray(
                (data.time.values[:, None] + offsets + 0.01) * scale,
                dims=("time", "k"),
                attrs={
                    "units": units,
                    "volume_acquisition_reference": "center",
                    "volume_acquisition_duration": 0.02 * scale,
                },
            )
        )
        if snapshot:
            data = data.isel(time=0)
        _, metadata = convert_to_nifti(data)
        np.testing.assert_allclose(metadata["SliceTiming"], offsets, atol=1e-12)

    def test_two_extra_dimensions_roundtrip(self, sample_voxeldata_3dt):
        """Distinct extra axes preserve labels, chunk order and voxel values."""
        data = sample_voxeldata_3dt.expand_dims(channel=["a", "b"], lag=[-1, 0, 1])
        data = data.copy(
            data=np.arange(data.size, dtype=np.float32).reshape(data.shape)
        )
        img, sidecar = convert_to_nifti(data)
        chunks = (1, 3, 2, 1, 2, 4)
        actual = convert_from_nifti(img, chunks=chunks, sidecar=sidecar)
        assert actual.dims == data.dims
        assert actual.data.chunksize == chunks
        np.testing.assert_array_equal(actual.channel, data.channel)
        np.testing.assert_array_equal(actual.lag, data.lag)
        np.testing.assert_array_equal(actual.values, data.values)

    def test_object_roundtrip_preserves_sidecar_metadata(self, sample_voxeldata_3dt):
        """BIDS metadata preserves slice timing, extra coordinates, and processing units."""
        original = sample_voxeldata_3dt.expand_dims(component=["left", "right"])
        original.coords["component"].attrs["long_name"] = "Component"
        original.attrs["task_name"] = "rest"
        original.attrs["bmode_integration_duration"] = 0.08
        slice_times = (
            original.time.values[:, None] + np.arange(original.sizes["k"]) * 0.05
        )
        original = original.assign_coords(
            slice_time=xr.DataArray(
                slice_times,
                dims=("time", "k"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.05,
                },
            )
        )

        img, metadata = convert_to_nifti(original)
        assert metadata["TaskName"] == "rest"
        assert metadata["ConfUSIusBmodeIntegrationDuration"] == pytest.approx(80)
        assert metadata["ConfUSIusDim4Name"] == "component"
        np.testing.assert_allclose(metadata["SliceTiming"], [0, 0.05, 0.1, 0.15])
        assert img.header.get_xyzt_units() == ("mm", "sec")
        assert img.header.get_zooms()[3] == pytest.approx(0.5)
        assert json.loads(json.dumps(metadata)) == metadata

        reloaded = convert_from_nifti(img, sidecar=metadata)
        assert reloaded.dims == original.dims
        np.testing.assert_array_equal(reloaded.values, original.values)
        np.testing.assert_allclose(reloaded.time.values, original.time.values)
        np.testing.assert_allclose(reloaded.slice_time.values, slice_times)
        xr.testing.assert_identical(reloaded.component, original.component)
        assert reloaded.attrs["task_name"] == "rest"
        assert reloaded.attrs["bmode_integration_duration"] == pytest.approx(0.08)

    def test_object_roundtrip_preserves_values_dtype_and_affine(
        self, sample_voxeldata_3dt
    ):
        """An object roundtrip preserves values, dtype, and affine."""
        original = sample_voxeldata_3dt

        img, metadata = convert_to_nifti(original)
        reloaded = convert_from_nifti(img, sidecar=metadata)

        np.testing.assert_array_almost_equal(
            np.asarray(reloaded), original.values, decimal=5
        )
        assert np.asarray(reloaded).dtype == original.values.dtype
        np.testing.assert_allclose(
            get_voxel_to_world_affine(reloaded),
            get_voxel_to_world_affine(original),
            atol=1e-6,
        )

    def test_roundtrip_preserves_differing_qform(self, tmp_path):
        """A load->save->load roundtrip preserves the full qform and sform."""
        # 45° rotation in XY plane + zoom + translation — not a diagonal affine.
        sform = np.array(
            [
                [1.41421356, -1.41421356, 0.0, 10.0],
                [1.41421356, 2.82842712, 0.0, -5.0],
                [0.0, 0.0, 4.0, 2.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        # qform: different orientation (90 deg about x), unit zoom, origin [5, 6, 7].
        qform = np.array(
            [
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, -1.0, 6.0],
                [0.0, 1.0, 0.0, 7.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), sform)
        img.header.set_sform(sform, code=5)
        img.header.set_qform(qform, code=1)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        out_path = tmp_path / "out.nii.gz"
        save_nifti(load_nifti(in_path), out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        # sform survives (primary frame); qform must survive too.
        np.testing.assert_allclose(
            reloaded.header.get_sform(coded=True)[0], sform, atol=1e-4
        )
        np.testing.assert_allclose(
            reloaded.header.get_qform(coded=True)[0], qform, atol=1e-4
        )

    def test_roundtrip_qform_after_apply_affine_with_singleton_dim(self, tmp_path):
        """Applying `world_to_qform` before saving still round-trips the qform.

        Regression (#244): the scan has a singleton spatial axis, whose saved
        spacing cannot come from coordinate steps and falls back to the
        voxel-to-world affine. `apply_affine` must rescale that affine along with
        the coordinates, otherwise the saved qform carries the stale voxel size
        on that axis.

        Sform (primary here) starts with an identity `world_to_sform` entry, which
        `apply_affine` re-expresses against the new qform-anchored world frame, so
        both header forms survive the round trip.
        """
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        sform[:3, 3] = [10.0, -5.0, 2.0]
        qform = np.diag([0.5, 1.5, 2.5, 1.0])
        qform[:3, 3] = [5.0, 6.0, 7.0]
        # NIfTI shape (x, y, z): z is the singleton axis.
        img = nib.Nifti1Image(np.zeros((4, 3, 1), dtype=np.float32), sform)
        img.header.set_sform(sform, code=1)
        img.header.set_qform(qform, code=1)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        da = load_nifti(in_path)
        da = apply_affine(da, da.vd.affines["world_to_qform"])
        out_path = tmp_path / "out.nii.gz"
        save_nifti(da, out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        np.testing.assert_allclose(
            reloaded.header.get_qform(coded=True)[0], qform, atol=1e-4
        )
        np.testing.assert_allclose(
            reloaded.header.get_sform(coded=True)[0], sform, atol=1e-4
        )

    def test_roundtrip_qform_after_applying_added_sform_key(self, tmp_path):
        """Applying a user-added `world_to_sform` by key keeps the original qform.

        Regression (#397): a qform-only file gets a `world_to_sform` entry, which is
        then applied in place. The saved header must still carry the original qform
        (code preserved) alongside the new sform.
        """
        qform = np.diag([1.0, 2.0, 3.0, 1.0])
        qform[:3, 3] = [10.0, 20.0, 30.0]
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), qform)
        img.header.set_qform(qform, code=1)
        img.header.set_sform(None, code=0)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        da = load_nifti(in_path)
        # Sheared world-to-sform in ConfUSIus (z, y, x) order.
        world_to_sform = np.eye(4)
        world_to_sform[0, 1] = 0.3
        world_to_sform[:3, 3] = [1.0, 2.0, 3.0]
        da.vd.set_affine("world_to_sform", world_to_sform, inplace=True)
        da.vd.apply("world_to_sform", inplace=True)
        out_path = tmp_path / "out.nii.gz"
        save_nifti(da, out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        saved_qform, saved_qform_code = reloaded.header.get_qform(coded=True)
        assert saved_qform_code == 1
        np.testing.assert_allclose(saved_qform, qform, atol=1e-4)
        expected_sform = world_to_sform[[2, 1, 0, 3]][:, [2, 1, 0, 3]] @ qform
        np.testing.assert_allclose(
            reloaded.header.get_sform(coded=True)[0], expected_sform, atol=1e-4
        )

    def test_roundtrip_3d(self, tmp_path, sample_voxeldata_3d):
        """Save and load preserves 3D data and attributes."""
        # Drop scalar time coordinate for pure 3D test
        original = sample_voxeldata_3d.drop_vars("time")

        nifti_path = tmp_path / "roundtrip_3d.nii.gz"
        save_nifti(original, nifti_path)

        loaded = load_nifti(nifti_path)

        np.testing.assert_array_almost_equal(
            np.asarray(loaded), original.values, decimal=5
        )

    def test_roundtrip_regular_timing(self, tmp_path):
        """Regular time coord roundtrips via RepetitionTime/DelayAfterTrigger."""
        time_values = np.array([0.5, 1.0, 1.5, 2.0])  # TR=0.5, delay=0.5
        rng = np.random.default_rng(0)
        original = _create_nifti_voxeldata(
            rng.random((4, 6, 4, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={"time": time_values},
        )

        nifti_path = tmp_path / "regular_timing.nii.gz"
        save_nifti(original, nifti_path)

        sidecar_path = tmp_path / "regular_timing.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["RepetitionTime"] == pytest.approx(0.5)
        assert sidecar["DelayAfterTrigger"] == pytest.approx(0.5)
        assert "VolumeTiming" not in sidecar

        loaded = load_nifti(nifti_path)
        np.testing.assert_allclose(loaded.coords["time"].values, time_values)
        assert "RepetitionTime" not in loaded.attrs
        assert "DelayAfterTrigger" not in loaded.attrs

    def test_roundtrip_regular_timing_no_delay(self, tmp_path):
        """Regular time coord starting at 0 omits DelayAfterTrigger."""
        time_values = np.array([0.0, 0.5, 1.0, 1.5])  # TR=0.5, no delay
        rng = np.random.default_rng(0)
        original = _create_nifti_voxeldata(
            rng.random((4, 6, 4, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={"time": time_values},
        )

        nifti_path = tmp_path / "no_delay.nii.gz"
        save_nifti(original, nifti_path)

        sidecar_path = tmp_path / "no_delay.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert "DelayAfterTrigger" not in sidecar

        loaded = load_nifti(nifti_path)
        np.testing.assert_allclose(loaded.coords["time"].values, time_values)

    def test_save_end_referenced_scan_timing_uses_explicit_duration(self, tmp_path):
        """Explicit end-reference duration avoids spurious validation warnings."""
        rng = np.random.default_rng(0)
        time_values = np.array([0.4, 2.8, 5.2, 7.6])
        da = _add_identity_voxel_to_world(
            xr.DataArray(
                rng.random((4, 4, 3, 2)).astype(np.float32),
                dims=["time", "k", "j", "i"],
                coords={
                    "time": xr.DataArray(
                        time_values,
                        dims=["time"],
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "end",
                            "volume_acquisition_duration": 0.4,
                        },
                    ),
                    "k": np.arange(4),
                    "j": np.arange(3),
                    "i": np.arange(2),
                    "slice_time": xr.DataArray(
                        # Absolute timestamps, "start"-referenced: volume onset
                        # (`time_values - 0.4`) plus a small onset-relative offset.
                        # Each slice's own acquisition window is much shorter than
                        # the whole volume's -- must fit within [volume onset,
                        # volume onset + volume duration].
                        (time_values[:, np.newaxis] - 0.4)
                        + np.array([0.0, 0.3, 0.1, 0.2]),
                        dims=("time", "k"),
                        attrs={
                            "units": "s",
                            "volume_acquisition_reference": "start",
                            "volume_acquisition_duration": 0.05,
                        },
                    ),
                },
            )
        )

        output_path = tmp_path / "end_referenced_scan_timing.nii.gz"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_nifti(da, output_path)

        assert not any("fUSI-BIDS validation warning" in str(w.message) for w in caught)

        with open(tmp_path / "end_referenced_scan_timing.json") as f:
            sidecar = json.load(f)

        assert sidecar["RepetitionTime"] == pytest.approx(2.4)
        assert sidecar["DelayTime"] == pytest.approx(2.0)
        assert "DelayAfterTrigger" not in sidecar
        assert sidecar["SliceTiming"] == pytest.approx([0.0, 0.3, 0.1, 0.2])

    def test_save_regular_timing_writes_delay_time_from_duration(self, tmp_path):
        """Regular timing exports dead time when TR exceeds acquisition duration."""
        rng = np.random.default_rng(0)
        da = _create_nifti_voxeldata(
            rng.random((4, 4, 3, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    [0.0, 2.4, 4.8, 7.2],
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 2.2,
                    },
                ),
                "z": xr.DataArray(
                    np.arange(4) * 0.1, dims=["z"], attrs={"units": "mm"}
                ),
                "y": xr.DataArray(
                    np.arange(3) * 0.1, dims=["y"], attrs={"units": "mm"}
                ),
                "x": xr.DataArray(
                    np.arange(2) * 0.1, dims=["x"], attrs={"units": "mm"}
                ),
            },
        )

        output_path = tmp_path / "regular_delay_time.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "regular_delay_time.json") as f:
            sidecar = json.load(f)

        assert sidecar["RepetitionTime"] == pytest.approx(2.4)
        assert sidecar["DelayTime"] == pytest.approx(0.2)
        assert "FrameAcquisitionDuration" not in sidecar

    def test_save_overlapping_acquisition_windows_uses_volume_timing(self, tmp_path):
        """Regular timing whose duration exceeds TR exports VolumeTiming, not DelayTime.

        BIDS's RepetitionTime/DelayTime model can't represent a negative DelayTime,
        so overlapping acquisition windows (`volume_acquisition_duration` > TR) must
        fall back to explicit `VolumeTiming` + `FrameAcquisitionDuration`.
        """
        rng = np.random.default_rng(0)
        da = _create_nifti_voxeldata(
            rng.random((4, 4, 3, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    [0.0, 2.4, 4.8, 7.2],
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 2.6,
                    },
                ),
                "z": xr.DataArray(
                    np.arange(4) * 0.1, dims=["z"], attrs={"units": "mm"}
                ),
                "y": xr.DataArray(
                    np.arange(3) * 0.1, dims=["y"], attrs={"units": "mm"}
                ),
                "x": xr.DataArray(
                    np.arange(2) * 0.1, dims=["x"], attrs={"units": "mm"}
                ),
            },
        )

        output_path = tmp_path / "overlapping_windows.nii.gz"
        save_nifti(da, output_path)

        with open(tmp_path / "overlapping_windows.json") as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == pytest.approx([0.0, 2.4, 4.8, 7.2])
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(2.6)
        assert "RepetitionTime" not in sidecar
        assert "DelayTime" not in sidecar

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.header.structarr["pixdim"][4] == pytest.approx(2.4)

    def test_save_warns_when_time_reference_is_missing(self, tmp_path):
        """Saving warns when time reference metadata is absent and onset is assumed."""
        rng = np.random.default_rng(0)
        da = _create_nifti_voxeldata(
            rng.random((4, 4, 3, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    [0.0, 1.0, 2.0, 3.0],
                    dims=["time"],
                    attrs={"units": "s", "volume_acquisition_duration": 0.5},
                ),
                "z": xr.DataArray(
                    np.arange(4) * 0.1, dims=["z"], attrs={"units": "mm"}
                ),
                "y": xr.DataArray(
                    np.arange(3) * 0.1, dims=["y"], attrs={"units": "mm"}
                ),
                "x": xr.DataArray(
                    np.arange(2) * 0.1, dims=["x"], attrs={"units": "mm"}
                ),
            },
        )

        output_path = tmp_path / "missing_reference.nii.gz"
        save_nifti(da, output_path)

    def test_roundtrip_volume_timing(self, tmp_path):
        """Irregular time coord roundtrips via VolumeTiming; pixdim[4] is 0."""
        time_values = np.array([0.0, 1.5, 2.8, 4.6])  # non-uniform spacing
        rng = np.random.default_rng(0)
        original = _create_nifti_voxeldata(
            rng.random((4, 6, 4, 2)).astype(np.float32),
            dims=("time", "k", "j", "i"),
            coords={
                "time": xr.DataArray(
                    time_values,
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_duration": 4.6,
                        "volume_acquisition_reference": "start",
                    },
                ),
                "z": np.arange(6) * 0.1,
                "y": np.arange(4) * 0.1,
                "x": np.arange(2) * 0.1,
            },
        )

        nifti_path = tmp_path / "volume_timing.nii.gz"
        with pytest.warns(UserWarning, match="non-uniform sampling"):
            save_nifti(original, nifti_path)

        sidecar_path = tmp_path / "volume_timing.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)
        assert sidecar["VolumeTiming"] == pytest.approx(time_values.tolist())
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(4.6)
        assert "RepetitionTime" not in sidecar
        assert nib.nifti1.Nifti1Image.from_filename(nifti_path).header.get_zooms()[
            3
        ] == pytest.approx(0.0)

        loaded = load_nifti(nifti_path)
        np.testing.assert_allclose(loaded.coords["time"].values, time_values)
        assert loaded.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(4.6)

    # NumPy scalars other than float64 are not `float` instances; they were ignored.
    @pytest.mark.parametrize("duration", [1.5, np.float32(1.5), np.int64(2)])
    def test_save_uses_time_coordinate_frame_acquisition_duration(
        self, tmp_path, sample_voxeldata_3dt, duration
    ) -> None:
        """Irregular timings use `time.attrs['volume_acquisition_duration']`."""
        original = sample_voxeldata_3dt.isel(time=slice(0, 4)).copy()
        original = original.assign_coords(
            time=xr.DataArray(
                [0.0, 1.5, 2.8, 4.6],
                dims=["time"],
                attrs={"units": "s", "volume_acquisition_duration": duration},
            )
        )

        nifti_path = tmp_path / "inferred_frame_duration.nii.gz"
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            save_nifti(original, nifti_path)

        assert not any("fUSI-BIDS validation warning" in str(w.message) for w in caught)
        assert not any(
            "'volume_acquisition_duration'] is missing" in str(w.message)
            for w in caught
        )

        sidecar_path = tmp_path / "inferred_frame_duration.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == pytest.approx([0.0, 1.5, 2.8, 4.6])
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(float(duration))

    def test_save_irregular_time_approximates_frame_acquisition_duration_from_spacing(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Irregular timings fall back to median time spacing when no better duration exists."""
        original = sample_voxeldata_3dt.isel(time=slice(0, 4)).copy()
        original = original.assign_coords(
            time=xr.DataArray(
                [0.0, 1.5, 2.8, 4.6],
                dims=["time"],
                attrs={"units": "s", "volume_acquisition_reference": "start"},
            )
        )

        nifti_path = tmp_path / "approx_frame_duration.nii.gz"
        # `canonicalize_voxeldata` (called at `save_nifti` entry) infers the missing
        # `volume_acquisition_duration` from the median `time` spacing before
        # nifti.py's own equivalent fallback ever runs; the non-uniform-sampling
        # warning is unrelated and still fires normally.
        with pytest.warns(UserWarning) as record:
            save_nifti(original, nifti_path)
        messages = [str(w.message) for w in record]
        assert any("volume_acquisition_duration" in m for m in messages)
        assert any("non-uniform sampling" in m for m in messages)

        sidecar_path = tmp_path / "approx_frame_duration.json"
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["VolumeTiming"] == pytest.approx([0.0, 1.5, 2.8, 4.6])
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(1.5)

    def test_load_repetition_time_pixdim_mismatch_warns(self, tmp_path):
        """Mismatched RepetitionTime in sidecar vs pixdim[4] emits a warning."""
        data = np.random.default_rng(0).random((3, 4, 5, 6)).astype(np.float32)
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_zooms([1.0, 1.0, 1.0, 2.0])  # pixdim[4] = 2.0
        nifti_path = tmp_path / "mismatch.nii.gz"
        img.to_filename(nifti_path)

        sidecar = {"RepetitionTime": 1.0}  # contradicts pixdim[4]=2.0
        sidecar_path = tmp_path / "mismatch.json"
        with open(sidecar_path, "w") as f:
            json.dump(sidecar, f)

        with pytest.warns(UserWarning, match="RepetitionTime"):
            loaded = load_nifti(nifti_path)

        # Sidecar value wins: RepetitionTime=1.0, 6 volumes → [0, 1, 2, 3, 4, 5].
        np.testing.assert_allclose(
            loaded.coords["time"].values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        )

    def test_roundtrip_4d(self, tmp_path, sample_voxeldata_3dt):
        """Save/load roundtrip preserves 4D data and non-derived BIDS attrs."""
        original = sample_voxeldata_3dt.copy()
        original.attrs.update(
            {
                "task_name": "rest",
                "manufacturer": "Verasonics",
                "probe_center_frequency": 15.0,
            }
        )

        nifti_path = tmp_path / "roundtrip_4d.nii.gz"
        save_nifti(original, nifti_path)

        loaded = load_nifti(nifti_path)

        np.testing.assert_allclose(np.asarray(loaded), original.values)
        assert loaded.attrs["task_name"] == "rest"
        assert loaded.attrs["manufacturer"] == "Verasonics"
        assert loaded.attrs["probe_center_frequency"] == 15.0

    def test_roundtrip_preserves_units(self, tmp_path, sample_voxeldata_3d):
        """Spatial units survive a save/load roundtrip."""
        da = sample_voxeldata_3d.drop_vars("time").vd.set_world_units("um")

        nifti_path = tmp_path / "units_roundtrip.nii.gz"
        save_nifti(da, nifti_path)

        loaded = load_nifti(nifti_path)

        assert loaded.vd.world_units == "um"

    def test_load_nii_uncompressed_with_sidecar(self, tmp_path):
        """load_nifti reads an uncompressed .nii file and merges its JSON sidecar."""
        rng = np.random.default_rng(0)
        data = rng.random((4, 3, 2)).astype(np.float32)
        nifti_path = tmp_path / "plain.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        sidecar = {
            "TaskName": "test",
            "RepetitionTime": 1.0,
            "instrument": "probe_A",
            "session": 42,
        }
        sidecar_path = tmp_path / "plain.json"
        with open(sidecar_path, "w") as f:
            json.dump(sidecar, f)

        da = load_nifti(nifti_path)

        assert da.attrs.get("instrument") == "probe_A"
        assert da.attrs.get("session") == 42

    def test_save_converts_time_to_seconds(self, tmp_path, sample_voxeldata_3dt):
        """Time values are converted to seconds when saving for BIDS compliance."""
        original = sample_voxeldata_3dt.copy()
        original = original.assign_coords(
            time=xr.DataArray(
                np.arange(original.sizes["time"]) * 1000.0,
                dims=["time"],
                attrs={
                    "units": "ms",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 1000.0,
                },
            )
        )

        nifti_path = tmp_path / "time_ms.nii.gz"
        save_nifti(original, nifti_path)

        # Check sidecar has RepetitionTime in seconds (1.0, not 1000.0).
        sidecar_path = nifti_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["RepetitionTime"] == 1.0  # Converted from 1000 ms to 1 s.
        assert "DelayAfterTrigger" not in sidecar

    @pytest.mark.parametrize(
        ("time_unit", "factor"),
        [("s", 0.001), ("ms", 1), ("us", 1000), (None, 0.001)],
    )
    def test_save_converts_processing_duration_attrs_to_milliseconds(
        self, tmp_path, sample_voxeldata_3dt, time_unit, factor
    ) -> None:
        """JSON processing fields use milliseconds regardless of coordinate units."""
        da = sample_voxeldata_3dt.copy().assign_coords(
            time=xr.DataArray(
                np.arange(sample_voxeldata_3dt.sizes["time"]) * 100.0 * factor,
                dims=["time"],
                attrs={
                    "units": time_unit,
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 100.0 * factor,
                },
            )
        )
        da.attrs.update(
            {
                "clutter_filter_window_duration": 300.0 * factor,
                "clutter_filter_window_stride": 200.0 * factor,
                "power_doppler_integration_duration": 80.0 * factor,
                "axial_velocity_integration_duration": 160.0 * factor,
                "bmode_integration_duration": 100.0 * factor,
            }
        )

        if time_unit is None:
            da = da.isel(time=0, drop=True)

        nifti_path = tmp_path / "processing_duration_ms.nii.gz"
        save_nifti(da, nifti_path)

        sidecar_path = nifti_path.with_suffix("").with_suffix(".json")
        with open(sidecar_path) as f:
            sidecar = json.load(f)

        assert sidecar["ClutterFilterWindowDuration"] == pytest.approx(300)
        assert sidecar["ClutterFilterWindowStride"] == pytest.approx(200)
        assert sidecar["PowerDopplerIntegrationDuration"] == pytest.approx(80)
        assert sidecar["ConfUSIusAxialVelocityIntegrationDuration"] == pytest.approx(
            160
        )
        assert sidecar["ConfUSIusBmodeIntegrationDuration"] == pytest.approx(100)
        loaded = load_nifti(nifti_path)
        if time_unit is None:
            assert "time" not in loaded.coords
        else:
            assert loaded.time.attrs["units"] == "s"
        for attr, seconds in {
            "clutter_filter_window_duration": 0.3,
            "clutter_filter_window_stride": 0.2,
            "power_doppler_integration_duration": 0.08,
            "axial_velocity_integration_duration": 0.16,
            "bmode_integration_duration": 0.1,
        }.items():
            assert loaded.attrs[attr] == pytest.approx(seconds)
