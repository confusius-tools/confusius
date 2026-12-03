"""Tests for world-unit agreement validation."""

import pytest

from confusius.validation import validate_matching_spatial_units


def test_matching_spatial_units_passes_when_equal(sample_voxeldata_3d) -> None:
    """Arrays sharing world units validate."""
    left = sample_voxeldata_3d
    right = sample_voxeldata_3d.copy()
    validate_matching_spatial_units((("left", left), ("right", right)))


def test_matching_spatial_units_raises_when_lacking_geometry(
    sample_voxeldata_3d,
) -> None:
    """An array without a voxel-to-world index has no world units to compare."""
    left = sample_voxeldata_3d
    right = left.drop_vars(("z", "y", "x"))

    with pytest.raises(ValueError, match="voxel-to-world index"):
        validate_matching_spatial_units((("left", left), ("right", right)))


def test_matching_spatial_units_raises_on_mismatch(sample_voxeldata_3d) -> None:
    """Differing world units raise an error naming each array's units."""
    left = sample_voxeldata_3d
    right = sample_voxeldata_3d.vd.set_world_units("um")

    with pytest.raises(ValueError, match=r"left='mm'.*right='um'"):
        validate_matching_spatial_units((("left", left), ("right", right)))
