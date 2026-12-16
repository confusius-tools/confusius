"""Tests for the acquisition checks ConfUSIus adds to VoxelData's mask validators.

Generic mask and label validation (grids, dimensions, dtypes) is tested in the
`voxeldata` package.
"""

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
def test_mask_validators_reject_invalid_acquisition_metadata(
    sample_voxeldata_3dt, operation
):
    """Mask and label validators also run ConfUSIus's acquisition checks."""
    data = sample_voxeldata_3dt.copy(deep=True)
    data.time.attrs["volume_acquisition_reference"] = "invalid"
    spatial = data.isel(time=0, drop=True).copy(
        data=np.ones(data.shape[-3:], dtype=int)
    )
    with pytest.raises(ValueError, match="volume_acquisition_reference"):
        operation(spatial, data)
