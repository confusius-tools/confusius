"""APIs deprecated by the move to VoxelData warn and keep their former behavior."""

import importlib

import numpy as np
import pytest
import voxeldata.geometry
import xarray as xr

import confusius.extract
from confusius.validation import canonicalize_voxeldata, ensure_voxeldata
from confusius.xarray import create_voxeldata

DEPRECATED = pytest.warns(FutureWarning, match="removed in ConfUSIus 0.12.0")


@pytest.fixture
def mask(sample_voxeldata_3dt):
    """Two-voxel boolean mask on `sample_voxeldata_3dt`'s grid."""
    membership = np.zeros(sample_voxeldata_3dt.shape[-3:], dtype=bool)
    membership[0, 0, 0] = membership[1, 1, 1] = True
    return sample_voxeldata_3dt.isel(time=0, drop=True).copy(data=membership)


@pytest.mark.parametrize(
    ("old", "new", "args"),
    [
        ("translate", "translate", ((1.0, -2.0, 3.0),)),
        ("rotate", "rotate", (30.0, "z")),
        ("zoom", "zoom", (2.0,)),
        ("flip", "flip", ("x",)),
    ],
)
def test_fusi_world_transforms_forward_to_vd(sample_voxeldata_3d, old, new, args):
    with pytest.warns(FutureWarning, match=rf"\.fusi\.{old}\(\).*\.vd\.{new}\(\)"):
        result = getattr(sample_voxeldata_3d.fusi, old)(*args)
    np.testing.assert_allclose(
        result.vd.voxel_to_world,
        getattr(sample_voxeldata_3d.vd, new)(*args).vd.voxel_to_world,
    )


def test_fusi_spacing_keeps_time_step(sample_voxeldata_3dt):
    with DEPRECATED:
        spacing = sample_voxeldata_3dt.fusi.spacing
    assert spacing == {"time": 0.5, "k": 0.2, "j": 0.1, "i": 0.05}


def test_fusi_origin_keeps_nonspatial_origins(sample_voxeldata_3dt):
    with DEPRECATED:
        origin = sample_voxeldata_3dt.fusi.origin
    assert origin == {"time": 10.0, **sample_voxeldata_3dt.vd.origin}


def test_fusi_direction_forwards_to_vd(sample_voxeldata_3d_oblique):
    with DEPRECATED:
        direction = sample_voxeldata_3d_oblique.fusi.direction
    np.testing.assert_array_equal(direction, sample_voxeldata_3d_oblique.vd.direction)


def test_fusi_affine_accessor_forwards_to_vd(sample_voxeldata_3d):
    data = sample_voxeldata_3d.vd.assign_transforms(lab=np.diag([2, 2, 2, 1]))
    shift = np.eye(4)
    shift[0, 3] = 5.0
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.voxel_to_world, data.vd.voxel_to_world
        )
    with DEPRECATED:
        assert data.fusi.affine.units == data.vd.world_units
    with DEPRECATED:
        assert data.fusi.affine.set_units("um").vd.world_units == "um"
    with DEPRECATED:
        assert data.fusi.affine.bounding_box == data.vd.bounding_box
    with DEPRECATED:
        assert data.fusi.affine.geometry_center == data.vd.geometry_center
    with DEPRECATED:
        np.testing.assert_array_equal(data.fusi.affine.to(data, via="lab"), np.eye(4))
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.apply(shift).vd.voxel_to_world,
            data.vd.apply_affine(shift).vd.voxel_to_world,
        )
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.apply("lab").vd.voxel_to_world,
            data.vd.set_world_space("lab").vd.voxel_to_world,
        )
    strided = data.isel(i=slice(None, None, 2))
    with DEPRECATED:
        np.testing.assert_array_equal(
            strided.fusi.affine.reindex_voxels().i, strided.vd.reindex_voxels().i
        )
    with DEPRECATED:
        np.testing.assert_array_equal(
            strided.fusi.affine.reindex_voxels_like(strided).i, strided.i
        )


def test_fusi_affine_accepts_former_world_to_names(sample_voxeldata_3d):
    data = sample_voxeldata_3d.vd.assign_transforms(lab=np.diag([2, 2, 2, 1]))
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.apply("world_to_lab").vd.voxel_to_world,
            data.vd.set_world_space("lab").vd.voxel_to_world,
        )
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.to(data, via="world_to_lab"), np.eye(4)
        )


def test_fusi_affine_keeps_names_starting_with_world_to(sample_voxeldata_3d):
    """A transform really named `world_to_<space>` is not renamed."""
    data = sample_voxeldata_3d.vd.assign_transforms(world_to_lab=np.eye(4))
    with DEPRECATED:
        np.testing.assert_array_equal(
            data.fusi.affine.to(data, via="world_to_lab"), np.eye(4)
        )


def test_fusi_affine_set_voxel_to_world_accepts_pose_stacks():
    stack = np.stack([np.eye(4), np.eye(4)])
    stack[1, 0, 3] = 2.0
    data = create_voxeldata(
        np.zeros((2, 2, 3, 4)), dims=("pose", "k", "j", "i"), voxel_to_world=stack
    )
    shifted = stack.copy()
    shifted[:, 1, 3] += 5.0
    with DEPRECATED:
        result = data.fusi.affine.set_voxel_to_world(shifted)
    np.testing.assert_array_equal(result.vd.voxel_to_world, shifted)


def test_fusi_affine_set_voxel_to_world_rejects_one_affine_for_poses():
    stack = np.stack([np.eye(4), np.eye(4)])
    stack[1, 0, 3] = 2.0
    data = create_voxeldata(
        np.zeros((2, 2, 3, 4)), dims=("pose", "k", "j", "i"), voxel_to_world=stack
    )
    with DEPRECATED, pytest.raises(ValueError, match="one voxel-to-world affine per"):
        data.fusi.affine.set_voxel_to_world(np.eye(4))


def test_fusi_affine_set_voxel_to_world_accepts_plain_arrays():
    """The former API also built the geometry of a DataArray without one."""
    data = xr.DataArray(
        np.zeros((2, 3, 4)),
        dims=("k", "j", "i"),
        coords={"k": [0, 1], "j": [0, 1, 2], "i": [0, 1, 2, 3]},
    )
    with DEPRECATED:
        result = data.fusi.affine.set_voxel_to_world(np.diag([2, 2, 2, 1]))
    np.testing.assert_array_equal(result.vd.voxel_to_world, np.diag([2, 2, 2, 1]))


def test_fusi_affine_set_voxel_to_world_keeps_space_transforms(sample_voxeldata_3d):
    """Unlike `.vd.set_voxel_to_world()`, the former API kept space transforms."""
    data = sample_voxeldata_3d.vd.assign_transforms(lab=np.diag([2, 2, 2, 1]))
    with DEPRECATED:
        result = data.fusi.affine.set_voxel_to_world(np.diag([3, 3, 3, 1]))
    np.testing.assert_array_equal(result.vd.voxel_to_world, np.diag([3, 3, 3, 1]))
    np.testing.assert_array_equal(result.vd.transforms["lab"], np.diag([2, 2, 2, 1]))


def test_fusi_extract_canonicalizes_like_before(sample_voxeldata_3dt, mask):
    """The deprecated accessor still fills in missing acquisition metadata."""
    with DEPRECATED:
        signals = sample_voxeldata_3dt.fusi.extract.with_mask(mask)
    expected = canonicalize_voxeldata(sample_voxeldata_3dt)
    xr.testing.assert_identical(signals, expected.vd.extract_with_mask(mask))
    assert "volume_acquisition_duration" in signals.time.attrs

    with DEPRECATED:
        regions = sample_voxeldata_3dt.fusi.extract.with_labels(mask.astype(int))
    xr.testing.assert_identical(
        regions, expected.vd.extract_with_labels(mask.astype(int))
    )

    with DEPRECATED:
        restored = signals.fusi.extract.unmask(mask, fill_value=-1.0)
    xr.testing.assert_identical(restored, signals.vd.unmask(mask, fill_value=-1.0))


def test_extract_module_canonicalizes_like_before(sample_voxeldata_3dt, mask):
    expected = canonicalize_voxeldata(sample_voxeldata_3dt)
    with DEPRECATED:
        signals = confusius.extract.extract_with_mask(sample_voxeldata_3dt, mask)
    xr.testing.assert_identical(signals, expected.vd.extract_with_mask(mask))
    with DEPRECATED:
        regions = confusius.extract.extract_with_labels(
            sample_voxeldata_3dt, mask.astype(int), "max"
        )
    xr.testing.assert_identical(
        regions, expected.vd.extract_with_labels(mask.astype(int), "max")
    )
    with DEPRECATED:
        restored = confusius.extract.unmask(signals, mask)
    xr.testing.assert_identical(restored, signals.vd.unmask(mask))


@pytest.mark.parametrize(
    ("name", "new"),
    [
        ("apply_flip", "apply_flip"),
        ("apply_rotation", "apply_rotation"),
        ("apply_translation", "apply_translation"),
        ("apply_zoom", "apply_zoom"),
        ("get_bounding_box", "get_bounding_box"),
        ("get_geometry_center", "get_geometry_center"),
        ("reindex_voxels", "reindex_voxels"),
        ("reindex_voxels_like", "reindex_voxels_like"),
    ],
)
def test_xarray_geometry_functions_forward_to_voxeldata(name, new):
    namespace = importlib.import_module("confusius.xarray")
    assert name not in namespace.__all__
    with pytest.warns(FutureWarning, match=rf"voxeldata\.geometry\.{new}\b"):
        function = getattr(namespace, name)
    assert function is getattr(voxeldata.geometry, new)


@pytest.mark.parametrize("lab", ["lab", "world_to_lab"])
def test_xarray_affine_functions_accept_former_names(sample_voxeldata_3d, lab):
    from confusius.xarray import apply_affine, get_relative_affine

    data = sample_voxeldata_3d.vd.assign_transforms(lab=np.diag([2, 2, 2, 1]))
    shift = np.eye(4)
    shift[0, 3] = 5.0
    with DEPRECATED:
        np.testing.assert_array_equal(
            apply_affine(data, shift).vd.voxel_to_world,
            data.vd.apply_affine(shift).vd.voxel_to_world,
        )
    with DEPRECATED:
        np.testing.assert_array_equal(
            apply_affine(data, lab).vd.voxel_to_world,
            data.vd.set_world_space("lab").vd.voxel_to_world,
        )
    with DEPRECATED:
        np.testing.assert_array_equal(get_relative_affine(data, data, lab), np.eye(4))


def test_ensure_voxeldata_forwards_to_canonicalize(sample_voxeldata_3d):
    with DEPRECATED:
        result = ensure_voxeldata(sample_voxeldata_3d.isel(k=0), require_time=False)
    xr.testing.assert_identical(
        result, canonicalize_voxeldata(sample_voxeldata_3d.isel(k=0))
    )
