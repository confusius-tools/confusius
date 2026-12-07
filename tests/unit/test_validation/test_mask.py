"""Tests for confusius.validation.ensure_mask/validate_mask/ensure_labels/validate_labels."""

import numpy as np
import pytest
from numpy.testing import assert_array_equal
from voxeldata.geometry import (
    attach_voxel_to_world_index,
    get_voxel_to_world_affine,
    get_voxel_to_world_units,
    has_voxel_to_world_index,
)

from confusius.validation import (
    ensure_labels,
    ensure_mask,
    validate_labels,
    validate_mask,
)


@pytest.mark.parametrize("coerce_bool", [True, False])
def test_ensure_mask_coerces_integer_label_unless_disabled(
    sample_voxeldata_3dt, make_sample_voxeldata_mask, coerce_bool
):
    """A single-label integer mask becomes boolean unless `coerce_bool=False`.

    Region id 256 is used because casting the raw integer mask to `numpy.uint8`
    would wrap it to 0; the boolean coercion must not depend on the label value.
    """
    mask = make_sample_voxeldata_mask(np.int32)
    mask.values.flat[2:5] = 256

    result = ensure_mask(mask, sample_voxeldata_3dt, coerce_bool=coerce_bool)

    expected = mask.values != 0 if coerce_bool else mask.values
    assert result.dtype == expected.dtype
    assert_array_equal(result.values, expected)


def test_validate_mask_returns_none_for_canonical_aligned_input(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """validate_mask is a pure check: it returns None, not a canonicalized mask."""
    mask = make_sample_voxeldata_mask()

    assert validate_mask(mask, sample_voxeldata_3dt) is None


def test_validate_mask_rejects_scalar_reduced_data(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """validate_mask does not canonicalize: a scalar-reduced data dim is rejected.

    Unlike ensure_mask, which restores data.isel(k=0)'s dropped k dim before
    checking, validate_mask requires both mask and data to already be canonical
    VoxelData arrays.
    """
    mask = make_sample_voxeldata_mask()
    reduced_data = sample_voxeldata_3dt.isel(k=0)

    with pytest.raises(ValueError, match="native voxel dimension"):
        validate_mask(mask, reduced_data)


def test_validate_mask_rejects_misaligned_grid(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """validate_mask rejects a mask whose voxel grid doesn't match data's."""
    mask = make_sample_voxeldata_mask()
    shifted_affine = get_voxel_to_world_affine(sample_voxeldata_3dt).copy()
    shifted_affine[:3, 3] += 1.0
    mask = attach_voxel_to_world_index(
        mask.drop_vars(("z", "y", "x")),
        shifted_affine,
        units=get_voxel_to_world_units(sample_voxeldata_3dt),
    )

    with pytest.raises(ValueError, match="does not share data's voxel grid"):
        validate_mask(mask, sample_voxeldata_3dt)


def test_ensure_labels_canonicalizes_scalar_reduced_dim(
    sample_voxeldata_3dt, sample_roi_labels
):
    """ensure_labels restores a scalar-reduced voxel dim before validating."""
    result = ensure_labels(sample_roi_labels.isel(k=0), sample_voxeldata_3dt.isel(k=0))

    expected = sample_roi_labels.isel(k=[0])

    assert result.dims == ("k", "j", "i")
    assert has_voxel_to_world_index(result)
    assert_array_equal(result.values, expected.values)
    for coord in ("k", "j", "i"):
        assert_array_equal(result.coords[coord].values, expected.coords[coord].values)
    assert_array_equal(
        get_voxel_to_world_affine(result), get_voxel_to_world_affine(expected)
    )
    assert get_voxel_to_world_units(result) == get_voxel_to_world_units(expected)


def test_validate_labels_returns_none_for_canonical_aligned_input(
    sample_voxeldata_3dt, sample_roi_labels
):
    """validate_labels is a pure check: it returns None, not canonicalized labels."""
    assert validate_labels(sample_roi_labels, sample_voxeldata_3dt) is None


def test_validate_labels_rejects_scalar_reduced_data(
    sample_voxeldata_3dt, sample_roi_labels
):
    """validate_labels does not canonicalize: a scalar-reduced data dim is rejected."""
    with pytest.raises(ValueError, match="native voxel dimension"):
        validate_labels(sample_roi_labels, sample_voxeldata_3dt.isel(k=0))
