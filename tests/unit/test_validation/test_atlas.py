"""Tests for validate_atlas."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from brainglobe_atlasapi.structure_class import StructuresDict

from confusius.validation import validate_atlas


def test_valid_single_slice_atlas_passes(atlas_ds: xr.Dataset) -> None:
    """A resampled single-slice atlas (singleton k) is accepted."""
    validate_atlas(atlas_ds.isel(k=[0]))


def test_non_dataset_raises_type_error() -> None:
    """Only an xarray Dataset can be an atlas."""
    with pytest.raises(TypeError, match="xarray.Dataset"):
        validate_atlas(xr.DataArray(np.zeros((3, 3, 3))))  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize("name", ["template", "annotation", "hemispheres"])
def test_missing_data_var_raises(atlas_ds: xr.Dataset, name: str) -> None:
    """Each required data variable is reported by name when missing."""
    ds = atlas_ds.drop_vars(name)
    with pytest.raises(ValueError, match=name):
        validate_atlas(ds)


def test_hemispheres_as_coordinate_reported_missing(atlas_ds: xr.Dataset) -> None:
    """hemispheres modelled as a coordinate must fail (it must be a data variable)."""
    ds = atlas_ds.set_coords("hemispheres")
    with pytest.raises(ValueError, match="data variable"):
        validate_atlas(ds)


@pytest.mark.parametrize(
    ("name", "dtype"),
    [("template", np.int32), ("annotation", np.float32), ("hemispheres", np.float32)],
)
def test_wrong_dtype_raises_type_error(
    atlas_ds: xr.Dataset, name: str, dtype: type[np.generic]
) -> None:
    """`template` must be floating-point, `annotation` and `hemispheres` integer."""
    ds = atlas_ds.copy()
    ds[name] = ds[name].astype(dtype)
    with pytest.raises(TypeError, match=name):
        validate_atlas(ds)


def test_missing_structures_attr_raises(atlas_ds: xr.Dataset) -> None:
    """structures is the one unconditionally required attribute."""
    ds = atlas_ds.copy()
    del ds.attrs["structures"]
    with pytest.raises(ValueError, match="structures"):
        validate_atlas(ds)


def test_only_structures_attr_is_required(atlas_ds: xr.Dataset) -> None:
    """Descriptive metadata and, without mesh use, world_to_base are optional."""
    ds = atlas_ds.copy()
    for attr in ("name", "citation", "species", "orientation", "world_to_base"):
        del ds.attrs[attr]
    validate_atlas(ds)


def test_require_mesh_use_passes(atlas_ds: xr.Dataset) -> None:
    """An atlas with world_to_base and a mesh source passes mesh-use checks."""
    validate_atlas(atlas_ds, require_mesh_use=True)


def test_require_mesh_use_missing_world_to_base_raises(atlas_ds: xr.Dataset) -> None:
    """Mesh use requires the world_to_base transform."""
    ds = atlas_ds.copy()
    del ds.attrs["world_to_base"]
    with pytest.raises(ValueError, match="world_to_base"):
        validate_atlas(ds, require_mesh_use=True)


def test_require_mesh_use_without_meshes_raises(
    atlas_ds: xr.Dataset, structure_list: list[dict]
) -> None:
    """An atlas whose structures reference no mesh fails mesh-use validation."""
    ds = atlas_ds.copy()
    ds.attrs["structures"] = StructuresDict(
        [{**structure, "mesh_filename": None} for structure in structure_list]
    )
    with pytest.raises(ValueError, match="mesh"):
        validate_atlas(ds, require_mesh_use=True)


def test_named_frames_shared_by_atlas_variables(atlas_ds: xr.Dataset) -> None:
    """Atlas variables share geometry and named frames through one xarray index."""
    affine = np.eye(4)
    affine[0, 3] = 5.0
    ds = xr.Dataset(
        {
            name: atlas_ds[name].vd.set_affine("world_to_sform", affine)
            for name in atlas_ds.data_vars
        },
        attrs=atlas_ds.attrs,
    )
    validate_atlas(ds)
    for name in ds.data_vars:
        np.testing.assert_array_equal(ds[name].vd.affines["world_to_sform"], affine)
        assert ds[name].vd.index is ds["annotation"].vd.index


@pytest.mark.parametrize(
    ("renamed_dims", "match"),
    [({"i": "w"}, "subset"), ({}, "VoxelToWorldIndex")],
    ids=["non-spatial-dim", "missing-index"],
)
def test_grid_without_voxel_geometry_raises(
    atlas_ds: xr.Dataset, renamed_dims: dict[str, str], match: str
) -> None:
    """Variables must lie on `(k, j, i)` dims and carry a VoxelToWorldIndex.

    A dim outside `(k, j, i)` fails the grid check before an index is required.
    """
    ds = atlas_ds.drop_vars(("z", "y", "x")).rename(renamed_dims)
    with pytest.raises(ValueError, match=match):
        validate_atlas(ds)


def test_mismatched_dims_raise(atlas_ds: xr.Dataset) -> None:
    """All atlas variables must share the template's dimensions."""
    # Give annotation a different (but still valid voxel) dim set than template.
    ds = atlas_ds.assign(
        annotation=xr.DataArray(
            np.zeros((atlas_ds.sizes["j"], atlas_ds.sizes["i"]), dtype=np.int32),
            dims=("j", "i"),
        )
    )
    with pytest.raises(ValueError, match="share dimensions"):
        validate_atlas(ds)


def test_non_structuresdict_structures_raises(atlas_ds: xr.Dataset) -> None:
    """structures stored as anything other than a StructuresDict is invalid."""
    ds = atlas_ds.copy()
    ds.attrs["structures"] = [{"id": 997, "acronym": "root"}]
    with pytest.raises(ValueError, match="StructuresDict"):
        validate_atlas(ds)
