"""Unit tests for confusius._napari._writers module.

Writer functions are plain Python, no napari viewer required. Tests verify:
- Successful write + round-trip when a ConfUSIus DataArray is in layer metadata
  (layers loaded via the ConfUSIus reader — image layers).
- Successful write + round-trip when no DataArray is in metadata and one is
  reconstructed from napari layer properties (user-drawn labels layers).
- Both write_nifti and write_zarr cover both code paths.
"""

from __future__ import annotations

from collections.abc import Hashable
from pathlib import Path
from typing import cast

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

from confusius._napari._io._writers import (
    write_nifti,
    write_nifti_labels,
    write_zarr,
    write_zarr_labels,
)
from confusius._utils.napari import convert_dataarray_to_layer_data
from confusius.xarray import create_voxeldata

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _world_coord_1d(da: xr.DataArray, name: str, dim: str) -> np.ndarray:
    """Return a world coordinate's 1D values, reducing other axis-aligned dims."""
    coord = da.coords[name]
    if coord.dims == (dim,):
        return coord.values
    others = {d: 0 for d in coord.dims if d != dim}
    return coord.isel(others).values


def _meta_with_da(da: xr.DataArray) -> dict:
    """Build napari-style metadata carrying the original DataArray."""
    return {"metadata": {"displayed_xarray": da}}


def _meta_from_layer(
    da: xr.DataArray,
    *,
    include_units: bool = True,
) -> dict:
    """Build napari-style metadata as if the layer was drawn by a user.

    Mirrors what napari populates from a labels layer's `_get_state()`:
    `scale`, `translate`, `axis_labels`, and optionally `units`.
    No `"displayed_xarray"` key is present, so the writer must reconstruct.
    """
    import confusius  # noqa: F401 — registers .fusi accessor

    world_dim = {"k": "z", "j": "y", "i": "x"}
    spacing = da.vd.spacing
    if "time" in da.dims:
        spacing["time"] = da.vd.dt
    scale = [spacing[d] or 1.0 for d in da.dims]

    def _origin(dim: Hashable) -> float:
        name = world_dim.get(str(dim), str(dim))
        coord = da.coords[name]
        others = {d: 0 for d in coord.dims if d != dim}
        return float(coord.isel(others).values.reshape(-1)[0])

    translate = [_origin(d) for d in da.dims]
    units = (
        [da.coords[world_dim.get(str(d), str(d))].attrs.get("units") for d in da.dims]
        if include_units
        else None
    )
    return {
        "axis_labels": list(da.dims),
        "scale": scale,
        "translate": translate,
        "units": units,
        "metadata": {},
    }


# ---------------------------------------------------------------------------
# write_nifti — DataArray path (image layers loaded via reader)
# ---------------------------------------------------------------------------


class TestWriteNiftiWithDataArray:
    def test_returns_path_list(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """write_nifti returns a list containing the output path."""
        path = str(tmp_path / "out.nii.gz")
        result = write_nifti(
            path, sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        assert result == [path]

    def test_file_created(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """NIfTI file is created on disk."""
        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        assert path.exists()

    def test_roundtrip_values(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Data values are preserved through a write → load round-trip."""
        from confusius.io import load

        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        loaded = load(path)
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-5)

    def test_roundtrip_spatial_coordinates(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Spatial coordinates are preserved through a write → load round-trip."""
        from confusius.io import load

        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        loaded = load(path)
        for dim in ("z", "y", "x"):
            npt.assert_allclose(
                loaded[dim].values, sample_voxeldata_3dt[dim].values, rtol=1e-4
            )


# ---------------------------------------------------------------------------
# write_nifti — reconstruction path (user-drawn labels layers)
# ---------------------------------------------------------------------------


class TestWriteNiftiFromReconstruction:
    """Reconstructing from bare napari layer state builds canonical VoxelData."""

    def test_returns_path_list(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """write_nifti returns path list when reconstructing from layer state."""
        path = str(tmp_path / "out.nii.gz")
        result = write_nifti(
            path, sample_voxeldata_3dt.values, _meta_from_layer(sample_voxeldata_3dt)
        )
        assert result == [path]

    def test_file_created(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """NIfTI file is created when reconstructing from layer state."""
        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        assert path.exists()

    def test_roundtrip_values(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Data values are preserved when reconstructing from layer state."""
        from confusius.io import load

        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        loaded = load(path)
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-5)

    def test_roundtrip_spatial_coordinates(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Spatial coordinates are reconstructed correctly from scale/translate."""
        from confusius.io import load

        path = tmp_path / "out.nii.gz"
        write_nifti(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        loaded = load(path)
        for dim in ("z", "y", "x"):
            npt.assert_allclose(
                loaded[dim].values, sample_voxeldata_3dt[dim].values, rtol=1e-4
            )

    def test_integer_labels_preserved(self, tmp_path: Path) -> None:
        """Integer label values survive a write → load round-trip."""
        from confusius.io import load

        rng = np.random.default_rng(42)
        labels = rng.integers(0, 5, size=(4, 6, 8), dtype=np.int32)
        meta = {
            "axis_labels": ["z", "y", "x"],
            "scale": [0.2, 0.1, 0.05],
            "translate": [1.0, 2.0, 3.0],
            "units": ["mm", "mm", "mm"],
            "metadata": {},
        }
        path = tmp_path / "labels.nii.gz"
        write_nifti(str(path), labels, meta)
        loaded = load(path)
        npt.assert_array_equal(loaded.values, labels)


# ---------------------------------------------------------------------------
# write_zarr — DataArray path (image layers loaded via reader)
# ---------------------------------------------------------------------------


class TestWriteZarrWithDataArray:
    def test_returns_path_list(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """write_zarr returns a list containing the output path."""
        path = str(tmp_path / "out.zarr")
        result = write_zarr(
            path, sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        assert result == [path]

    def test_store_created(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Zarr store directory is created on disk."""
        path = tmp_path / "out.zarr"
        write_zarr(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        assert path.is_dir()

    def test_roundtrip_values(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Data values are preserved through a write → load round-trip."""
        from confusius.io import load

        path = tmp_path / "out.zarr"
        write_zarr(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        loaded = load(path)
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-6)

    def test_roundtrip_all_coordinates(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """All coordinates are preserved through a write → load round-trip."""
        from confusius.io import load

        path = tmp_path / "out.zarr"
        write_zarr(
            str(path), sample_voxeldata_3dt.values, _meta_with_da(sample_voxeldata_3dt)
        )
        loaded = load(path)
        for dim in ("time", "z", "y", "x"):
            npt.assert_allclose(
                loaded[dim].values, sample_voxeldata_3dt[dim].values, rtol=1e-6
            )


# ---------------------------------------------------------------------------
# write_zarr — reconstruction path (user-drawn labels layers)
# ---------------------------------------------------------------------------


class TestWriteZarrFromReconstruction:
    """Reconstructing from bare napari layer state builds canonical VoxelData."""

    def test_returns_path_list(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """write_zarr returns path list when reconstructing from layer state."""
        path = str(tmp_path / "out.zarr")
        result = write_zarr(
            path, sample_voxeldata_3dt.values, _meta_from_layer(sample_voxeldata_3dt)
        )
        assert result == [path]

    def test_store_created(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Zarr store directory is created when reconstructing from layer state."""
        path = tmp_path / "out.zarr"
        write_zarr(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        assert path.is_dir()

    def test_roundtrip_values(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Data values are preserved when reconstructing from layer state."""
        from confusius.io import load

        path = tmp_path / "out.zarr"
        write_zarr(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        loaded = load(path)
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-6)

    def test_roundtrip_spatial_coordinates(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray
    ) -> None:
        """Spatial coordinates are reconstructed correctly from scale/translate."""
        from confusius.io import load

        path = tmp_path / "out.zarr"
        write_zarr(
            str(path),
            sample_voxeldata_3dt.values,
            _meta_from_layer(sample_voxeldata_3dt),
        )
        loaded = load(path)
        coord_pairs = (("time", "time"), ("z", "z"), ("y", "y"), ("x", "x"))
        for loaded_dim, sample_dim in coord_pairs:
            npt.assert_allclose(
                loaded[loaded_dim].values,
                sample_voxeldata_3dt[sample_dim].values,
                rtol=1e-6,
            )

    def test_integer_labels_preserved(self, tmp_path: Path) -> None:
        """Integer label values survive a write → load round-trip."""
        from confusius.io import load

        rng = np.random.default_rng(42)
        labels = rng.integers(0, 5, size=(4, 6, 8), dtype=np.int32)
        meta = {
            "axis_labels": ["z", "y", "x"],
            "scale": [0.2, 0.1, 0.05],
            "translate": [1.0, 2.0, 3.0],
            "units": ["mm", "mm", "mm"],
            "metadata": {},
        }
        path = tmp_path / "labels.zarr"
        write_zarr(str(path), labels, meta)
        loaded = load(path)
        npt.assert_array_equal(loaded.values, labels)


# ---------------------------------------------------------------------------
# _convert_layer_to_voxeldata — unit tests for the reconstruction helper
# ---------------------------------------------------------------------------


class TestDaFromNapariLayer:
    def test_default_dims_3d(self) -> None:
        """3D data without axis_labels gets default dims (k, j, i)."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4, 6, 8))
        da = _convert_layer_to_voxeldata(
            data, {"scale": [0.2, 0.1, 0.05], "translate": [1.0, 2.0, 3.0]}
        )
        assert list(da.dims) == ["k", "j", "i"]

    def test_default_dims_4d(self) -> None:
        """4D data without axis_labels gets default dims (time, k, j, i)."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((10, 4, 6, 8))
        da = _convert_layer_to_voxeldata(data, {})
        assert list(da.dims) == ["time", "k", "j", "i"]

    def test_scale_sets_coord_spacing(self) -> None:
        """Scale values produce correct coordinate spacing."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4, 6))
        da = _convert_layer_to_voxeldata(
            data,
            {"axis_labels": ["z", "x"], "scale": [0.2, 0.05], "translate": [1.0, 3.0]},
        )
        npt.assert_allclose(np.diff(_world_coord_1d(da, "z", "k")), 0.2, rtol=1e-10)
        npt.assert_allclose(np.diff(_world_coord_1d(da, "x", "i")), 0.05, rtol=1e-10)

    def test_translate_sets_coord_origin(self) -> None:
        """Translate values set the first coordinate value for each dimension."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4, 6))
        da = _convert_layer_to_voxeldata(
            data,
            {"axis_labels": ["z", "x"], "scale": [0.2, 0.05], "translate": [1.0, 3.0]},
        )
        assert float(_world_coord_1d(da, "z", "k")[0]) == pytest.approx(1.0)
        assert float(_world_coord_1d(da, "x", "i")[0]) == pytest.approx(3.0)

    def test_units_stored_in_coord_attrs(self) -> None:
        """Unit strings from meta are stored in coordinate attrs."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4, 6))
        da = _convert_layer_to_voxeldata(
            data,
            {
                "axis_labels": ["z", "x"],
                "scale": [0.2, 0.05],
                "translate": [0.0, 0.0],
                "units": ["mm", "mm"],
            },
        )
        assert da["z"].attrs["units"] == "mm"
        assert da["x"].attrs["units"] == "mm"

    def test_napari_generic_axis_labels_replaced_by_defaults(self) -> None:
        """Napari's generic default labels are replaced with ConfUSIus dim names."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4, 6, 8))
        da = _convert_layer_to_voxeldata(data, {"axis_labels": ["-3", "-2", "-1"]})
        assert list(da.dims) == ["k", "j", "i"]
        assert da.shape == (4, 6, 8)

    def test_napari_pixel_units_treated_as_absent(self) -> None:
        """Pint pixel/dimensionless units from napari default to VoxelData units."""
        import pint

        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        data = np.zeros((4,))
        da = _convert_layer_to_voxeldata(
            data,
            {
                "axis_labels": ["z"],
                "scale": [0.2],
                "translate": [0.0],
                "units": [pint.Unit("pixel")],
            },
        )
        assert list(da.dims) == ["k", "j", "i"]
        assert da["z"].attrs["units"] == "mm"

    def test_pint_units_use_short_symbol(self) -> None:
        """Pint units from napari layers are written in short form (`mm`)."""
        import pint

        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        da = _convert_layer_to_voxeldata(
            np.zeros((4, 6, 8)),
            {
                "axis_labels": ["z", "y", "x"],
                "units": [pint.Unit("millimeter")] * 3,
            },
        )
        assert da["x"].attrs["units"] == "mm"
        assert da.vd.world_units == "mm"

    def test_pint_micrometers_are_written_um(self) -> None:
        """Micrometers are spelled `um`, as everywhere else in ConfUSIus."""
        import pint

        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        da = _convert_layer_to_voxeldata(
            np.zeros((4, 6, 8)),
            {
                "axis_labels": ["z", "y", "x"],
                "units": [pint.Unit("micrometer")] * 3,
            },
        )
        assert da.vd.world_units == "um"

    def test_mismatched_voxel_axis_units_raise(self) -> None:
        """Voxel axes cannot declare different physical units."""
        from confusius._napari._io._writers import _convert_layer_to_voxeldata

        with pytest.raises(ValueError, match="Voxel axis units must match"):
            _convert_layer_to_voxeldata(
                np.zeros((4, 6)),
                {
                    "axis_labels": ["z", "x"],
                    "scale": [0.2, 0.05],
                    "translate": [0.0, 0.0],
                    "units": ["mm", "um"],
                },
            )


# ---------------------------------------------------------------------------
# Labels layers created from a DataArray — painted edits
# ---------------------------------------------------------------------------


def _oblique_affine() -> np.ndarray:
    """Return a voxel-to-world affine rotated by 20 degrees in the z-y plane."""
    angle = np.deg2rad(20)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([0.4, 0.1, 0.1])
    return affine


class TestWriteEditedLabels:
    """Edits painted on a labels layer reach the saved file."""

    def test_edit_to_boolean_mask_is_saved(self, tmp_path: Path) -> None:
        """A boolean mask is displayed as an integer copy; its edits are saved."""
        from confusius.io import load

        mask = create_voxeldata(
            np.zeros((2, 4, 5), dtype=bool),
            dims=("k", "j", "i"),
            spacing=(0.4, 0.1, 0.1),
        )
        data, meta, _ = convert_dataarray_to_layer_data(mask, "mask")[0]
        painted = np.array(data)
        painted[1, 2, 3] = 1
        expected = np.zeros((2, 4, 5), dtype=bool)
        expected[1, 2, 3] = True

        path = tmp_path / "mask.zarr"
        write_zarr_labels(str(path), painted, dict(meta))

        loaded = load(path)
        assert loaded.dtype == bool
        npt.assert_array_equal(loaded.values, expected)

    def test_edit_to_oblique_labels_is_saved_on_source_grid(
        self, tmp_path: Path
    ) -> None:
        """Labels painted on the resampled display grid come back on the source grid."""
        from confusius.io import load

        labels = create_voxeldata(
            np.zeros((4, 6, 8), dtype=np.int32),
            dims=("k", "j", "i"),
            voxel_to_world=_oblique_affine(),
        )
        data, meta, _ = convert_dataarray_to_layer_data(labels, "labels")[0]
        # napari's paint tool writes into the layer data in place.
        painted = np.asarray(data)
        painted[...] = 3

        path = tmp_path / "labels.zarr"
        write_zarr_labels(str(path), painted, dict(meta))

        loaded = load(path)
        npt.assert_allclose(loaded.vd.voxel_to_world, labels.vd.voxel_to_world)
        npt.assert_array_equal(loaded.values, np.full((4, 6, 8), 3, dtype=np.int32))

    def test_unedited_oblique_labels_keep_source_values(self, tmp_path: Path) -> None:
        """An untouched oblique label map is saved without a resampling round trip."""
        from confusius.io import load

        rng = np.random.default_rng(0)
        labels = create_voxeldata(
            rng.integers(0, 4, size=(4, 6, 8), dtype=np.int32),
            dims=("k", "j", "i"),
            voxel_to_world=_oblique_affine(),
        )
        data, meta, _ = convert_dataarray_to_layer_data(labels, "labels")[0]

        path = tmp_path / "labels.zarr"
        write_zarr_labels(str(path), np.asarray(data), dict(meta))

        npt.assert_array_equal(load(path).values, labels.values)


class TestWriteDrawnLabels:
    """Labels painted on a `draw_napari_labels` layer are saved as a label map."""

    @pytest.mark.parametrize("writer", [write_nifti_labels, write_zarr_labels])
    @pytest.mark.parametrize(
        "background_name", ["sample_voxeldata_3d", "sample_voxeldata_3dt"]
    )
    def test_painted_labels_are_saved_on_background_grid(
        self,
        tmp_path: Path,
        request: pytest.FixtureRequest,
        background_name: str,
        writer,
    ) -> None:
        """The saved file is an integer label map usable for signal extraction."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.io import load
        from confusius.plotting import draw_napari_labels

        background = request.getfixturevalue(background_name)
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)
        # napari's paint tool writes into the layer data in place.
        painted = np.asarray(labels_layer.data)
        painted[0, :3] = 2
        painted[2:, 4:] = 5

        suffix = ".nii.gz" if writer is write_nifti_labels else ".zarr"
        path = tmp_path / f"labels{suffix}"
        writer(str(path), labels_layer.data, {"metadata": labels_layer.metadata})

        loaded = load(path).compute()
        assert loaded.dims == ("k", "j", "i")
        assert np.issubdtype(loaded.dtype, np.integer)
        npt.assert_array_equal(loaded.values, painted)
        npt.assert_allclose(loaded.vd.voxel_to_world, background.vd.voxel_to_world)

        recording = (
            background
            if "time" in background.dims
            else background.expand_dims(time=[0.0])
        )
        signals = recording.vd.extract_with_labels(loaded)
        for label in (2, 5):
            npt.assert_allclose(
                signals.sel(region=label).values,
                recording.where(loaded == label).mean(("k", "j", "i")).values,
            )


class TestBuildLabelsLayerMetadata:
    """Labels drawn over layers without a matching grid get no templates."""

    def test_reference_without_dataarray(self) -> None:
        """A reference layer without a DataArray yields empty metadata."""
        from confusius._utils.napari import build_labels_layer_metadata

        assert build_labels_layer_metadata({}, "labels", (2, 3, 4)) == {}

    def test_shape_mismatch(self, sample_voxeldata_3d: xr.DataArray) -> None:
        """Labels that don't cover the reference grid yield empty metadata."""
        from confusius._utils.napari import build_labels_layer_metadata

        metadata = {"displayed_xarray": sample_voxeldata_3d}
        shape = tuple(n + 1 for n in sample_voxeldata_3d.shape)
        assert build_labels_layer_metadata(metadata, "labels", shape) == {}
