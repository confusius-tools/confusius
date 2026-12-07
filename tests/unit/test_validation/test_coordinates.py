"""Tests for coordinate comparison and validation helpers."""

import numpy as np
import pytest
import xarray as xr

from confusius.validation import validate_mask, validate_matching_coordinates


@pytest.mark.parametrize("coord_names", [None, ["time", "region"]])
def test_validate_matching_coordinates_checks_every_selected_coordinate(coord_names):
    """All shared dimension coordinates are checked by default, or those listed."""
    left = xr.DataArray(
        np.arange(6).reshape(3, 2),
        dims=["time", "region"],
        coords={"time": np.arange(3) * 0.1, "region": ["a", "b"]},
    )
    drifted = left.assign_coords(time=left.time + 1e-10)

    validate_matching_coordinates(left, drifted, coord_names)
    with pytest.raises(ValueError, match="Coordinate 'region' does not match"):
        validate_matching_coordinates(
            left, drifted.assign_coords(region=["a", "c"]), coord_names
        )


def test_validate_matching_coordinates_compares_object_coordinates_exactly():
    """Object-valued coordinates use exact equality."""
    region_values = np.empty(2, dtype=object)
    region_values[:] = [("a", 1), ("b", 2)]
    left = xr.DataArray(np.arange(2), dims=["region"], coords={"region": region_values})
    right = xr.DataArray(
        np.arange(2), dims=["region"], coords={"region": region_values.copy()}
    )
    other_values = region_values.copy()
    other_values[1] = ("b", 3)
    other = xr.DataArray(np.arange(2), dims=["region"], coords={"region": other_values})

    validate_matching_coordinates(left, right, "region")
    with pytest.raises(ValueError, match="with exact equality"):
        validate_matching_coordinates(left, other, "region")


def test_validate_matching_coordinates_ignores_unrelated_attached_coords():
    """Attached scalar coordinates do not affect coordinate matching."""
    left = xr.DataArray(
        np.arange(5),
        dims=["time"],
        coords={"time": np.arange(5) * 0.1, "mask": "roi_a"},
    )
    right = xr.DataArray(
        np.arange(5), dims=["time"], coords={"time": np.arange(5) * 0.1}
    )

    validate_matching_coordinates(left, right, "time")


def test_validate_matching_coordinates_raises_on_mismatch():
    """Mismatched coordinate values raise a clear error."""
    left = xr.DataArray(np.arange(5), dims=["time"], coords={"time": np.arange(5)})
    right = xr.DataArray(np.arange(5), dims=["time"], coords={"time": np.arange(5) + 1})

    with pytest.raises(ValueError, match="Coordinate 'time' does not match"):
        validate_matching_coordinates(left, right, "time")


@pytest.mark.parametrize("missing_side", ["left", "right"])
def test_validate_matching_coordinates_raises_for_missing_coordinate(missing_side):
    """A coordinate missing from either array raises an error naming that array."""
    arrays = {
        side: xr.DataArray(
            np.arange(3),
            dims=["time"],
            coords={} if side == missing_side else {"time": np.arange(3)},
        )
        for side in ("left", "right")
    }

    with pytest.raises(
        ValueError, match=f"Coordinate 'time' is missing from {missing_side} array"
    ):
        validate_matching_coordinates(arrays["left"], arrays["right"], "time")


def test_validate_matching_coordinates_uses_custom_array_names_in_errors():
    """Custom left/right names propagate into error messages."""
    left = xr.DataArray(np.arange(3), dims=["time"], coords={"time": np.arange(3)})
    right = xr.DataArray(np.arange(3), dims=["time"], coords={"time": np.arange(3) + 1})

    with pytest.raises(
        ValueError,
        match=r"Coordinate 'time' does not match between run 0 and run 3",
    ):
        validate_matching_coordinates(
            left, right, "time", left_name="run 0", right_name="run 3"
        )

    missing = xr.DataArray(np.arange(3), dims=["time"])
    with pytest.raises(ValueError, match="Coordinate 'time' is missing from run 3"):
        validate_matching_coordinates(left, missing, "time", right_name="run 3")


def test_validate_matching_coordinates_raises_on_shape_mismatch():
    """Different coordinate shapes raise a mismatch error."""
    left = xr.DataArray(np.arange(3), dims=["time"], coords={"time": np.arange(3)})
    right = xr.DataArray(np.arange(2), dims=["time"], coords={"time": np.arange(2)})

    with pytest.raises(ValueError, match="Coordinate 'time' does not match"):
        validate_matching_coordinates(left, right, "time")


def test_validate_mask_accepts_scalar_attached_coordinate(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """Single selected masks validate even if they keep a scalar `mask` coord."""
    mask = make_sample_voxeldata_mask(int).assign_coords(mask="roi_a")
    mask[0, :, :] = 1

    validate_mask(mask, sample_voxeldata_3dt)


def test_validate_mask_require_exact_dims_rejects_extra_data_dims(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """`require_exact_dims=True` requires masks to span all non-time dimensions."""
    mask = make_sample_voxeldata_mask()
    expanded = sample_voxeldata_3dt.expand_dims(channel=[1, 2])

    validate_mask(mask, sample_voxeldata_3dt, require_exact_dims=True)
    validate_mask(mask, expanded)
    with pytest.raises(ValueError, match="dimensions must match all non-time"):
        validate_mask(mask, expanded, require_exact_dims=True)


def test_validate_mask_rejects_noncanonical_mask(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """`validate_mask` rejects masks that were not canonicalized first."""
    mask = make_sample_voxeldata_mask().transpose("j", "k", "i")

    with pytest.raises(ValueError, match="dimensions must end with"):
        validate_mask(mask, sample_voxeldata_3dt, require_exact_dims=True)
