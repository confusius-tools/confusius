"""Tests for sample censoring and interpolation functions."""

import dask.array as da
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import scipy.interpolate
import xarray as xr
from numpy.testing import assert_allclose

from confusius.signal import censor_samples, interpolate_samples

# ===========================
# Fixtures and helpers
# ===========================


@pytest.fixture
def sample_mask_with_gaps(make_sample_timeseries):
    """Sample mask with several censored gaps."""
    signals = make_sample_timeseries(n_time=100)
    mask_values = np.ones(100, dtype=bool)
    # Censor frames: single (10), consecutive (25-27), and isolated (60, 85).
    mask_values[[10, 25, 26, 27, 60, 85]] = False
    return xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )


@pytest.fixture
def sample_mask_boundary(make_sample_timeseries):
    """Sample mask with censored boundary frames."""
    signals = make_sample_timeseries(n_time=100)
    mask_values = np.ones(100, dtype=bool)
    # Censor first and last frames.
    mask_values[[0, 99]] = False
    return xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )


def _interpolate_reference(
    time: npt.NDArray[np.floating],
    values: npt.NDArray[np.floating],
    keep: npt.NDArray[np.bool_],
    method: str,
) -> npt.NDArray[np.floating]:
    """Interpolate every series in `values` from its kept samples, one at a time.

    Parameters
    ----------
    time : (time,) numpy.ndarray
        Sample times.
    values : (time, ...) numpy.ndarray
        Series to interpolate along the first axis.
    keep : (time,) numpy.ndarray
        Boolean mask of the samples to interpolate from.
    method : {"linear", "nearest"}
        Interpolation method: `numpy.interp` for `"linear"`, a nearest-neighbor
        `scipy.interpolate.interp1d` for `"nearest"`.

    Returns
    -------
    (time, ...) numpy.ndarray
        Interpolated series, sampled at every time in `time`.
    """
    flat = values.reshape(values.shape[0], -1)
    expected = np.empty_like(flat)
    for column in range(flat.shape[1]):
        if method == "linear":
            expected[:, column] = np.interp(time, time[keep], flat[keep, column])
        else:
            expected[:, column] = scipy.interpolate.interp1d(
                time[keep], flat[keep, column], kind=method
            )(time)
    return expected.reshape(values.shape)


# ===========================
# Tests for interpolate_samples
# ===========================


@pytest.mark.parametrize("method", ["linear", "nearest"])
def test_interpolate_matches_reference_interpolation(
    make_sample_timeseries, sample_mask_with_gaps, method
):
    """Censored samples are interpolated from kept ones; kept samples are unchanged."""
    signals = make_sample_timeseries(n_time=100)

    result = interpolate_samples(signals, sample_mask_with_gaps, method=method)

    expected = _interpolate_reference(
        signals.coords["time"].values,
        signals.values,
        sample_mask_with_gaps.values,
        method,
    )
    assert_allclose(result.values, expected, rtol=1e-12)
    xr.testing.assert_identical(result.coords.to_dataset(), signals.coords.to_dataset())


@pytest.mark.parametrize(
    ("method", "kwargs"),
    [
        ("linear", {}),
        ("nearest", {}),
        ("cubic", {}),
        ("quintic", {}),
        ("polynomial", {"order": 2}),
        ("pchip", {}),
        ("akima", {}),
        ("makima", {}),
        ("barycentric", {}),
        ("krogh", {}),
        ("linear", {"fill_value": "extrapolate"}),
    ],
)
def test_interpolate_matches_xarray_interp(make_sample_timeseries, method, kwargs):
    """Every method interpolates, and fills the boundaries, as `DataArray.interp` does.

    The series is short because barycentric and Krogh interpolation fit one polynomial
    through every kept sample, which is ill-conditioned for long series.
    """
    signals = make_sample_timeseries(n_time=12)
    mask = np.ones(12, dtype=bool)
    mask[[0, 4, 5, 11]] = False
    expected = (
        signals.isel(time=mask)
        .interp(time=signals.coords["time"], method=method, kwargs=kwargs)
        .values
    )

    result = interpolate_samples(
        signals,
        xr.DataArray(mask, coords={"time": signals.coords["time"]}),
        method,
        **kwargs,
    )

    assert_allclose(result.values, expected, rtol=1e-9, atol=1e-9)


def test_interpolate_rejects_time_chunks(make_sample_timeseries, sample_mask_with_gaps):
    """Every series needs all its samples, so `time` must hold one chunk."""
    signals = make_sample_timeseries(n_time=100).chunk(time=20)

    with pytest.raises(ValueError, match="chunked along 'time'"):
        interpolate_samples(signals, sample_mask_with_gaps)


def test_interpolate_voxeldata_matches_reference_interpolation(sample_voxeldata_3dt):
    """A `(time, k, j, i)` array is interpolated along `time`, voxel by voxel."""
    mask_values = np.ones(sample_voxeldata_3dt.sizes["time"], dtype=bool)
    mask_values[[2, 5, 8]] = False
    sample_mask = xr.DataArray(
        mask_values,
        dims=["time"],
        coords={"time": sample_voxeldata_3dt.coords["time"]},
    )

    result = interpolate_samples(sample_voxeldata_3dt, sample_mask, method="linear")

    assert result.dims == sample_voxeldata_3dt.dims
    assert_allclose(
        result.values,
        _interpolate_reference(
            sample_voxeldata_3dt.coords["time"].values,
            sample_voxeldata_3dt.values,
            mask_values,
            "linear",
        ),
        rtol=1e-12,
    )


def test_interpolate_extrapolates_boundaries_when_requested(
    make_sample_timeseries, sample_mask_boundary
):
    """`fill_value="extrapolate"` extends the line through the two nearest samples."""
    signals = make_sample_timeseries(n_time=100)

    result = interpolate_samples(
        signals, sample_mask_boundary, method="linear", fill_value="extrapolate"
    )

    # Samples are evenly spaced, so linear extrapolation is 2 * s[1] - s[2].
    values = signals.values
    assert_allclose(result.values[0], 2 * values[1] - values[2], rtol=1e-10)
    assert_allclose(result.values[99], 2 * values[98] - values[97], rtol=1e-10)


def test_interpolate_leaves_boundaries_nan_without_extrapolation(
    make_sample_timeseries, sample_mask_boundary
):
    """`fill_value=np.nan` leaves censored samples outside the kept range as NaN."""
    signals = make_sample_timeseries(n_time=100)
    result = interpolate_samples(
        signals, sample_mask_boundary, method="linear", fill_value=np.nan
    )

    assert np.all(np.isnan(result.values[0, :]))
    assert np.all(np.isnan(result.values[99, :]))


def test_interpolate_missing_time_coords(make_sample_timeseries):
    """Test error when signals have no time coordinates."""
    signals = make_sample_timeseries(n_time=100).drop_vars("time")
    sample_mask = xr.DataArray(np.ones(100, dtype=bool), dims=["time"])

    with pytest.raises(ValueError, match="must have 'time' coordinates"):
        interpolate_samples(signals, sample_mask)


def test_interpolate_rejects_unsorted_time(make_sample_timeseries):
    """Signals whose `time` coordinate is not increasing are rejected."""
    signals = make_sample_timeseries(n_time=20).isel(time=slice(None, None, -1))
    mask = np.ones(20, dtype=bool)
    mask[5] = False

    with (
        pytest.warns(UserWarning, match="cannot be verified"),
        pytest.raises(ValueError, match="must be strictly increasing"),
    ):
        interpolate_samples(signals, mask)


def test_interpolate_pose_dependent_time_matches_per_pose(sample_voxeldata_3dt_pose):
    """Test `(time, pose)` signals are interpolated pose by pose on their own
    timestamps and keep the pose-dependent coordinate."""
    n_time = sample_voxeldata_3dt_pose.sizes["time"]
    mask = np.ones(n_time, dtype=bool)
    mask[[0, 4, 5, n_time - 1]] = False

    with pytest.warns(UserWarning, match="cannot be verified"):
        result = interpolate_samples(sample_voxeldata_3dt_pose, mask)

    assert result.coords["time"].dims == ("time", "pose")
    assert_allclose(
        result.coords["time"].values, sample_voxeldata_3dt_pose.coords["time"].values
    )
    for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
        with pytest.warns(UserWarning, match="cannot be verified"):
            expected = interpolate_samples(
                sample_voxeldata_3dt_pose.sel(pose=grid), mask
            )
        assert_allclose(result.sel(pose=grid).values, expected.values)


# ===========================
# Tests for censor_samples
# ===========================


def test_censor_removes_correct_samples(make_sample_timeseries, sample_mask_with_gaps):
    """Test that censoring removes exactly the specified samples."""
    signals = make_sample_timeseries(n_time=100)
    result = censor_samples(signals, sample_mask_with_gaps)

    mask_bool = sample_mask_with_gaps.values
    assert_allclose(result.values, signals.values[mask_bool, :], rtol=1e-14)
    assert_allclose(
        result.coords["time"].values,
        signals.coords["time"].values[mask_bool],
        rtol=1e-14,
    )


def test_censor_4d_data(sample_voxeldata_3dt):
    """Test censoring on 4D (time, z, y, x) data."""
    n_time = sample_voxeldata_3dt.sizes["time"]
    mask_values = np.ones(n_time, dtype=bool)
    mask_values[[2, 5, 8]] = False
    sample_mask = xr.DataArray(
        mask_values,
        dims=["time"],
        coords={"time": sample_voxeldata_3dt.coords["time"]},
    )

    result = censor_samples(sample_voxeldata_3dt, sample_mask)

    assert result.dims == sample_voxeldata_3dt.dims
    assert_allclose(result.values, sample_voxeldata_3dt.values[mask_values, ...])


def test_numpy_mask_with_pose_dependent_time_coordinates(sample_voxeldata_3dt_pose):
    """Test a NumPy sample_mask works when signals carry `(time, pose)` time coords."""
    mask = np.ones(sample_voxeldata_3dt_pose.sizes["time"], dtype=bool)
    mask[[2, 5]] = False

    with pytest.warns(UserWarning, match="cannot be verified"):
        result = censor_samples(sample_voxeldata_3dt_pose, mask)

    assert_allclose(result.values, sample_voxeldata_3dt_pose.values[mask])


def test_censor_rejects_mismatched_time_coordinate(make_sample_timeseries):
    """Test censoring rejects genuinely mismatched time coordinates."""
    signals = make_sample_timeseries(n_time=100)
    sample_mask = xr.DataArray(
        np.ones(100, dtype=bool),
        dims=["time"],
        coords={"time": signals.coords["time"].values + 1.0},
    )

    with pytest.raises(ValueError, match="time coordinates do not match"):
        censor_samples(signals, sample_mask)


@pytest.mark.parametrize(
    ("func", "chunks"),
    [(interpolate_samples, {"time": -1, "space": 10}), (censor_samples, {"time": 20})],
    ids=["interpolate", "censor"],
)
def test_dask_input_stays_lazy_and_matches_eager(
    make_sample_timeseries, sample_mask_with_gaps, func, chunks
):
    """Dask-backed signals stay lazy and give the eager result once computed."""
    signals = make_sample_timeseries(n_time=100)

    result = func(signals.chunk(chunks), sample_mask_with_gaps)

    assert isinstance(result.data, da.Array)
    assert_allclose(
        result.compute().values, func(signals, sample_mask_with_gaps).values
    )


# ===========================
# Tests shared by both functions
# ===========================


@pytest.mark.parametrize("func", [interpolate_samples, censor_samples])
def test_numpy_mask_matches_dataarray_mask(
    func, make_sample_timeseries, sample_mask_with_gaps
):
    """Test a NumPy sample_mask warns and matches the aligned DataArray result."""
    signals = make_sample_timeseries(n_time=100)
    expected = func(signals, sample_mask_with_gaps)

    with pytest.warns(UserWarning, match="cannot be verified"):
        result = func(signals, sample_mask_with_gaps.values)

    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("func", [interpolate_samples, censor_samples])
def test_time_matching_tolerates_drift_and_unrelated_scalar_coords(
    func, make_sample_timeseries, sample_mask_with_gaps
):
    """Masks match signals despite tiny time drift or an unrelated scalar coordinate."""
    signals = make_sample_timeseries(n_time=100)
    expected = func(signals, sample_mask_with_gaps)
    drifted_mask = sample_mask_with_gaps.assign_coords(
        time=sample_mask_with_gaps.coords["time"].values + 1e-10
    )

    xr.testing.assert_identical(func(signals, drifted_mask), expected)
    # Signals extracted with a single label layer carry its name as a scalar coord.
    xr.testing.assert_identical(
        func(signals.assign_coords(mask="VISp"), sample_mask_with_gaps),
        expected.assign_coords(mask="VISp"),
    )


@pytest.mark.parametrize(
    ("func", "message"),
    [
        (interpolate_samples, "no interpolation was performed"),
        (censor_samples, "no censoring was performed"),
    ],
    ids=["interpolate", "censor"],
)
def test_all_kept_warns_and_returns_input(func, message, make_sample_timeseries):
    """A mask that keeps every sample warns and returns the signals unchanged."""
    signals = make_sample_timeseries(n_time=100)
    sample_mask = xr.DataArray(
        np.ones(100, dtype=bool), dims=["time"], coords={"time": signals.coords["time"]}
    )

    with pytest.warns(UserWarning, match=message):
        result = func(signals, sample_mask)

    xr.testing.assert_identical(result, signals)


@pytest.mark.parametrize("func", [interpolate_samples, censor_samples])
def test_all_censored_raises(func, make_sample_timeseries):
    """A mask that censors every sample raises."""
    signals = make_sample_timeseries(n_time=100)
    sample_mask = xr.DataArray(
        np.zeros(100, dtype=bool),
        dims=["time"],
        coords={"time": signals.coords["time"]},
    )

    with pytest.raises(ValueError, match="All samples are censored"):
        func(signals, sample_mask)


@pytest.mark.parametrize("func", [interpolate_samples, censor_samples])
def test_missing_time_dimension_raises(func, make_sample_timeseries):
    """Signals without a `time` dimension are rejected."""
    signals = make_sample_timeseries(n_time=100).rename({"time": "samples"})
    sample_mask = xr.DataArray(np.ones(100, dtype=bool), dims=["time"])

    with pytest.raises(ValueError, match="must have a 'time' dimension"):
        func(signals, sample_mask)


@pytest.mark.parametrize(
    ("make_mask", "error", "message"),
    [
        (
            lambda time: [True] * 100,
            TypeError,
            "must be an xarray.DataArray or numpy.ndarray",
        ),
        (
            lambda time: pd.DataFrame({"time": time, "keep": np.ones(100, dtype=bool)}),
            TypeError,
            "must be an xarray.DataArray or numpy.ndarray",
        ),
        (
            lambda time: xr.DataArray(np.ones(100, dtype=bool), dims=["sample"]),
            ValueError,
            "sample_mask must have a 'time' dimension",
        ),
        (
            lambda time: xr.DataArray(
                np.ones(100, dtype=int), dims=["time"], coords={"time": time}
            ),
            ValueError,
            "sample_mask must be boolean",
        ),
        (
            lambda time: xr.DataArray(
                np.ones((100, 1), dtype=bool),
                dims=["time", "extra"],
                coords={"time": time},
            ),
            ValueError,
            "sample_mask must be 1D",
        ),
        (
            lambda time: xr.DataArray(np.ones(99, dtype=bool), dims=["time"]),
            ValueError,
            r"sample_mask length \(99\) must match",
        ),
        (
            lambda time: np.ones(99, dtype=bool),
            ValueError,
            r"sample_mask length \(99\) must match",
        ),
    ],
    ids=[
        "list",
        "dataframe",
        "no_time_dimension",
        "not_boolean",
        "not_1d",
        "dataarray_wrong_length",
        "numpy_wrong_length",
    ],
)
@pytest.mark.parametrize("func", [interpolate_samples, censor_samples])
def test_invalid_sample_mask_raises(
    func, make_sample_timeseries, make_mask, error, message
):
    """Masks of the wrong type, dimensions, dtype, or length are rejected."""
    signals = make_sample_timeseries(n_time=100)

    with pytest.raises(error, match=message):
        func(signals, make_mask(signals.coords["time"].values))
