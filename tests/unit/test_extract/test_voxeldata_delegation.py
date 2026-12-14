"""VoxelData extraction on ConfUSIus arrays and separate acquisition validation."""

import numpy as np
import pytest
import xarray as xr

from confusius.validation import canonicalize_labels, canonicalize_mask


@pytest.mark.parametrize("operation", [canonicalize_mask, canonicalize_labels])
def test_mask_validators_retain_acquisition_validation(sample_voxeldata_3dt, operation):
    """Explicit ConfUSIus validation still rejects invalid acquisition metadata."""
    data = sample_voxeldata_3dt.copy(deep=True)
    data.time.attrs["volume_acquisition_reference"] = "invalid"
    spatial = data.isel(time=0, drop=True).copy(
        data=np.ones(data.shape[-3:], dtype=int)
    )
    with pytest.raises(ValueError, match="volume_acquisition_reference"):
        operation(spatial, data)


@pytest.mark.parametrize("kind", ["mask", "labels"])
@pytest.mark.parametrize("use_flox", [False, True])
def test_voxeldata_accessors_preserve_timestamps_without_defaults(
    sample_voxeldata_3dt, kind, use_flox
):
    """Extraction preserves timestamp metadata without acquisition interpretation."""
    data = sample_voxeldata_3dt.copy(deep=True)
    data.time.attrs = {"units": "s"}
    membership = np.zeros(data.shape[-3:], dtype=int)
    membership[0, 0, 0] = membership[1, 1, 1] = 1
    spatial = data.isel(time=0, drop=True).copy(data=membership)
    operation = (
        data.vd.extract_with_mask if kind == "mask" else data.vd.extract_with_labels
    )
    with xr.set_options(use_flox=use_flox):
        result = operation(spatial)
    if kind == "mask":
        np.testing.assert_array_equal(result, data.values[:, membership != 0])
    else:
        np.testing.assert_allclose(
            result[:, 0], data.values[:, membership != 0].mean(axis=-1)
        )
    assert result.time.attrs == {"units": "s"}
    assert data.time.attrs == {"units": "s"}


def test_voxeldata_unmask_preserves_mask_named_frames(sample_voxeldata_3d_oblique):
    """Delegated reconstruction retains the mask's index-owned world spaces."""
    mask = sample_voxeldata_3d_oblique.copy(
        data=np.zeros(sample_voxeldata_3d_oblique.shape, dtype=bool)
    )
    mask.data.flat[[0, -1]] = True
    frame = np.array(
        [
            [0.0, -1.0, 0.0, 3.0],
            [1.0, 0.0, 0.0, 5.0],
            [0.0, 0.0, 1.0, 7.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    mask = mask.vd.assign_transforms(reference=frame)
    signals = xr.DataArray([3.0, 8.0], dims="space")
    result = signals.vd.unmask(mask, fill_value=-1.0)
    expected = np.full(mask.shape, -1.0)
    expected.flat[[0, -1]] = [3.0, 8.0]
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(result.vd.transforms["reference"], frame)
    np.testing.assert_array_equal(result.vd.voxel_to_world, mask.vd.voxel_to_world)


def test_per_pose_masks_and_labels_extract_across_poses(sample_voxeldata_3dt_pose):
    """Masks and label maps with a `pose` dimension follow each pose's own grid."""
    data = sample_voxeldata_3dt_pose
    membership = np.zeros(data.isel(time=0).shape, dtype=int)
    membership[0, 0, 0, :2] = 1
    membership[1, -1, -1, -2:] = 1
    membership[1, 0, 0, 0] = 2
    labels = data.isel(time=0).drop_vars("time").copy(data=membership)

    signals = data.vd.extract_with_mask(labels > 0)
    regions = data.vd.extract_with_labels(labels)

    assert signals.sizes == {"time": data.sizes["time"], "space": 5}
    np.testing.assert_array_equal(signals, data.values[:, membership > 0])
    assert regions.dims == ("time", "region")
    np.testing.assert_allclose(
        regions.sel(region=1), data.values[:, membership == 1].mean(axis=1)
    )
    np.testing.assert_allclose(
        regions.sel(region=2), data.values[:, membership == 2].mean(axis=1)
    )
