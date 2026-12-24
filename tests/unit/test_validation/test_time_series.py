"""Tests for time series validation utilities."""

import numpy as np
import pytest
import xarray as xr

from confusius.validation.time_series import validate_time_series
from confusius.xarray import create_voxeldata


def test_validate_time_series_returns_time_axis_and_no_spacing_by_default():
    """Default validation should not require uniform spacing."""
    signals = xr.DataArray(
        np.arange(12, dtype=float).reshape(6, 2),
        dims=["time", "space"],
        coords={"time": [0.0, 0.1, 0.2, 0.35, 0.4, 0.5]},
    )

    time_axis, time_spacing = validate_time_series(signals, "filtering")

    assert time_axis == 0
    assert time_spacing is None


def test_validate_time_series_raises_for_single_timepoint():
    """Validation should reject single-timepoint inputs."""
    signals = xr.DataArray(
        np.array([[1.0, 2.0]]),
        dims=["time", "space"],
        coords={"time": [0.0]},
    )

    with pytest.raises(ValueError, match="requires more than 1 timepoint"):
        validate_time_series(signals, "filtering")


def test_validate_time_series_raises_for_unsorted_time_when_required():
    """Sorted-time validation should reject non-increasing coordinates."""
    signals = xr.DataArray(
        [1.0, 3.0, 2.0, 4.0],
        dims=["time"],
        coords={"time": [0.0, 2.0, 1.0, 3.0]},
    )

    with pytest.raises(ValueError, match="strictly increasing"):
        validate_time_series(signals, "resampling", require_sorted_time=True)


def test_validate_time_series_raises_for_pose_dependent_time_when_1d_required(
    sample_voxeldata_3dt_pose,
):
    """1D-time validation should reject a (time, pose)-shaped time coordinate."""
    with pytest.raises(ValueError, match="1D 'time' coordinate.*correct_slice_timings"):
        validate_time_series(
            sample_voxeldata_3dt_pose, "resampling", require_1d_time=True
        )


def test_validate_time_series_allows_pose_dependent_time_by_default(
    sample_voxeldata_3dt_pose,
):
    """1D-time validation should be opt-in, not enforced by default."""
    time_axis, time_spacing = validate_time_series(
        sample_voxeldata_3dt_pose, "resampling"
    )

    assert time_axis == 0
    assert time_spacing is None


def test_validate_time_series_returns_spacing_when_uniform_time_required():
    """Uniform-time validation should return the time spacing."""
    signals = xr.DataArray(
        np.arange(12, dtype=float).reshape(6, 2),
        dims=["time", "space"],
        coords={"time": np.arange(6) * 0.1},
    )

    time_axis, time_spacing = validate_time_series(
        signals,
        "filtering",
        require_uniform_time=True,
    )

    assert time_axis == 0
    assert time_spacing == pytest.approx(0.1)


def test_validate_time_series_raises_for_nonuniform_time_when_required():
    """Uniform-time validation should reject non-uniform coordinates."""
    signals = xr.DataArray(
        np.arange(12, dtype=float).reshape(6, 2),
        dims=["time", "space"],
        coords={"time": [0.0, 0.1, 0.2, 0.35, 0.4, 0.5]},
    )

    with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
        validate_time_series(signals, "filtering", require_uniform_time=True)


def test_validate_time_series_checks_uniform_spacing_for_every_pose():
    """Pose-dependent time must be uniform, with one shared step, for every pose."""
    n_time, n_pose = 5, 3

    def make(time: np.ndarray) -> xr.DataArray:
        return create_voxeldata(
            np.zeros((n_time, n_pose, 2, 3, 4)),
            dims=("time", "pose", "k", "j", "i"),
            time=xr.DataArray(time, dims=("time", "pose")),
            pose=np.arange(n_pose),
            voxel_to_world=np.stack([np.eye(4)] * n_pose),
        )

    shared_step = np.stack(
        [np.arange(n_time) * 2.4 + pose * 0.6 for pose in range(n_pose)], axis=1
    )
    _, spacing = validate_time_series(
        make(shared_step), "testing", require_uniform_time=True
    )
    assert spacing == pytest.approx(2.4)

    # Each pose is uniform on its own; only the last one has a different step.
    differing_step = np.stack(
        [np.arange(n_time) * step for step in (2.4, 2.4, 3.0)], axis=1
    )
    with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
        validate_time_series(make(differing_step), "testing", require_uniform_time=True)
