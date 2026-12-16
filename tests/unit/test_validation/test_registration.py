"""Tests for registration transform DataArray validation."""

import numpy as np
import pytest

from confusius.validation import validate_bspline, validate_displacement_field
from confusius.xarray import create_voxeldata


def _make_field(n_components: int, transform_type: str):
    """Build a minimal (component, k, j, i) transform DataArray."""
    data = create_voxeldata(
        np.zeros((n_components, 2, 3, 4), dtype=np.float64),
        dims=("component", "k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
    )
    data.attrs["type"] = transform_type
    data.attrs["transform_type"] = transform_type
    data.attrs["order"] = 3
    return data


@pytest.mark.parametrize(
    ("validate", "transform_type"),
    [
        (validate_bspline, "bspline_transform"),
        (validate_displacement_field, "displacement_field_transform"),
    ],
)
def test_component_count_mismatch_raises(validate, transform_type):
    """A component count not matching the spatial dimensionality is rejected."""
    bad = _make_field(2, transform_type)

    with pytest.raises(ValueError, match="component count must match"):
        validate(bad)
