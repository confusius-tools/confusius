"""Tests for detrending functions."""

import dask.array as da
import numpy as np
import numpy.typing as npt
import pytest
import scipy.signal
import xarray as xr
from numpy.testing import assert_allclose

from confusius.signal import detrend


def _reference_detrend(
    data: npt.NDArray[np.floating], order: int, axis: int = 0
) -> npt.NDArray[np.floating]:
    """Detrend with `scipy.signal.detrend` or a per-series polynomial fit.

    Parameters
    ----------
    data : numpy.ndarray
        Series to detrend.
    order : int
        Polynomial order: `scipy.signal.detrend` for 0 and 1, `numpy.polyfit` one
        series at a time above.
    axis : int, default: 0
        Time axis.

    Returns
    -------
    numpy.ndarray
        Detrended series, shaped like `data`.
    """
    if order <= 1:
        return scipy.signal.detrend(
            data, axis=axis, type="constant" if order == 0 else "linear"
        )
    data = np.moveaxis(data, axis, 0)
    flat = data.reshape(data.shape[0], -1)
    time = np.arange(flat.shape[0])
    result = np.empty_like(flat)
    for column in range(flat.shape[1]):
        trend = np.polyval(np.polyfit(time, flat[:, column], order), time)
        result[:, column] = flat[:, column] - trend
    return np.moveaxis(result.reshape(data.shape), 0, axis)


def _add_polynomial_trend(signals: xr.DataArray, order: int) -> xr.DataArray:
    """Add a strong polynomial trend of the given order along `time`.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Signals to add the trend to.
    order : int
        Order of the trend.

    Returns
    -------
    xarray.DataArray
        Trended signals.
    """
    time = xr.DataArray(np.linspace(0.0, 1.0, signals.sizes["time"]), dims=["time"])
    return signals + 100.0 * time**order + 5.0


@pytest.mark.parametrize("order", [0, 1, 2, 3, 4])
def test_detrend_matches_reference(make_sample_timeseries, order):
    """Detrending removes the least-squares polynomial of the requested order."""
    signals = _add_polynomial_trend(make_sample_timeseries(n_time=100), order)

    result = detrend(signals, order=order)

    assert_allclose(result.values, _reference_detrend(signals.values, order), atol=1e-9)
    xr.testing.assert_identical(result.coords.to_dataset(), signals.coords.to_dataset())


def test_detrend_high_order_long_series_matches_reference(make_sample_timeseries):
    """A fifth-order trend is removed from a series long enough to overflow int64."""
    signals = _add_polynomial_trend(make_sample_timeseries(n_time=8000, n_voxels=3), 5)

    result = detrend(signals, order=5)

    assert_allclose(result.values, _reference_detrend(signals.values, 5), atol=1e-6)


def test_detrend_defaults_to_linear(make_sample_timeseries):
    """Without an order, detrending is linear."""
    signals = _add_polynomial_trend(make_sample_timeseries(n_time=100), 2)

    assert_allclose(detrend(signals).values, _reference_detrend(signals.values, 1))


@pytest.mark.parametrize("order", [1, 2])
def test_detrend_voxeldata_matches_reference(sample_voxeldata_3dt, order):
    """A `(time, k, j, i)` array is detrended voxel by voxel, coordinates untouched."""
    signals = _add_polynomial_trend(sample_voxeldata_3dt, order)

    result = detrend(signals, order=order)

    assert_allclose(result.values, _reference_detrend(signals.values, order), atol=1e-9)
    xr.testing.assert_identical(result.coords.to_dataset(), signals.coords.to_dataset())


def test_detrend_polynomial_with_nonleading_time_axis(make_sample_timeseries):
    """Test polynomial detrending when time is not the first axis."""
    signals = _add_polynomial_trend(make_sample_timeseries(n_time=100, n_voxels=20), 2)
    trended = signals.transpose("space", "time")

    result = detrend(trended, order=2)

    assert result.dims == trended.dims
    assert_allclose(
        result.values, _reference_detrend(trended.values, 2, axis=1), atol=1e-9
    )


def test_detrend_multipose_pose_dependent_time_matches_per_pose(
    sample_voxeldata_3dt_pose,
):
    """Test `pose` is just another dimension: joint detrending matches per-pose runs.

    `sample_voxeldata_3dt_pose` has a pose-dependent `(time, pose)` `time`
    coordinate holding each pose's own real acquisition timestamps, but `detrend`
    only relies on positional order along `time`, so detrending every pose jointly
    must equal detrending each pose separately.
    """
    result = detrend(sample_voxeldata_3dt_pose, order=1)

    for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
        expected = detrend(sample_voxeldata_3dt_pose.sel(pose=grid), order=1)
        xr.testing.assert_allclose(result.sel(pose=grid), expected)


@pytest.mark.parametrize("order", [1, 2])
def test_detrend_dask_stays_lazy_and_matches_eager(make_sample_timeseries, order):
    """Dask-backed signals stay lazy and give the eager result once computed."""
    signals = _add_polynomial_trend(make_sample_timeseries(n_time=100), order)

    result = detrend(signals.chunk({"time": -1, "space": 25}), order=order)

    assert isinstance(result.data, da.Array)
    assert_allclose(result.compute().values, detrend(signals, order=order).values)


@pytest.mark.parametrize(
    ("make_invalid", "order", "message"),
    [
        (
            lambda signals: signals.rename(time="sample"),
            1,
            "must have a 'time' dimension",
        ),
        (lambda signals: signals, -1, "order must be non-negative"),
        (lambda signals: signals.isel(time=[0]), 1, "more than 1 timepoint"),
        (
            lambda signals: signals.chunk({"time": 50}),
            1,
            "chunked along the 'time' dimension.*requires the full",
        ),
    ],
    ids=["no_time_dimension", "negative_order", "single_timepoint", "chunked_time"],
)
def test_detrend_rejects_invalid_input(
    make_sample_timeseries, make_invalid, order, message
):
    """Signals without a usable time series and negative orders are rejected."""
    with pytest.raises(ValueError, match=message):
        detrend(make_invalid(make_sample_timeseries(n_time=100)), order=order)
