"""VoxelData extraction on ConfUSIus arrays and separate acquisition validation."""

import numpy as np
import pytest

from confusius.validation import (
    canonicalize_labels,
    canonicalize_mask,
    validate_labels,
    validate_mask,
)


@pytest.mark.parametrize(
    "operation",
    [canonicalize_mask, canonicalize_labels, validate_mask, validate_labels],
)
def test_mask_validators_retain_acquisition_validation(sample_voxeldata_3dt, operation):
    """Explicit ConfUSIus validation still rejects invalid acquisition metadata."""
    data = sample_voxeldata_3dt.copy(deep=True)
    data.time.attrs["volume_acquisition_reference"] = "invalid"
    spatial = data.isel(time=0, drop=True).copy(
        data=np.ones(data.shape[-3:], dtype=int)
    )
    with pytest.raises(ValueError, match="volume_acquisition_reference"):
        operation(spatial, data)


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
