"""Tests for standardization functions."""

import dask.array as da
import nilearn.signal
import numpy as np
import pytest
import scipy.stats
import xarray as xr
from numpy.testing import assert_allclose

from confusius.signal import standardize


@pytest.mark.parametrize(
    ("method", "nilearn_method", "units"),
    [("zscore", "zscore_sample", "z-score"), ("psc", "psc", "%")],
)
def test_standardize_matches_nilearn(
    make_sample_timeseries, method, nilearn_method, units
):
    """Z-scoring and percent signal change match `nilearn.signal.clean`."""
    # A positive baseline keeps percent signal change well defined.
    signals = make_sample_timeseries(n_time=100, n_voxels=50) + 10.0

    result = standardize(signals, method=method)

    expected = nilearn.signal.clean(
        signals.values,
        detrend=False,
        standardize=nilearn_method,
        standardize_confounds=False,
    )
    assert_allclose(result.values, expected, rtol=1e-10, atol=1e-12)
    assert result.attrs["units"] == units
    xr.testing.assert_identical(result.coords.to_dataset(), signals.coords.to_dataset())


def test_standardize_default_method(make_sample_timeseries):
    """Test default method is zscore."""
    signals = make_sample_timeseries()
    result = standardize(signals)

    # Should be same as explicitly passing method='zscore'.
    expected = standardize(signals, method="zscore")
    assert_allclose(result.values, expected.values)


def test_standardize_voxeldata_matches_scipy(sample_voxeldata_3dt):
    """A `(time, k, j, i)` array is z-scored voxel by voxel, coordinates untouched."""
    result = standardize(sample_voxeldata_3dt, method="zscore")

    assert_allclose(
        result.values, scipy.stats.zscore(sample_voxeldata_3dt.values, ddof=1)
    )
    xr.testing.assert_identical(
        result.coords.to_dataset(), sample_voxeldata_3dt.coords.to_dataset()
    )


def test_standardize_multipose_pose_dependent_time_matches_per_pose(
    sample_voxeldata_3dt_pose,
):
    """Test `pose` is just another dimension: joint standardization matches per-pose runs.

    `sample_voxeldata_3dt_pose` has a pose-dependent `(time, pose)` `time`
    coordinate holding each pose's own real acquisition timestamps, but
    `standardize` only relies on positional order along `time`, so standardizing
    every pose jointly must equal standardizing each pose separately.
    """
    result = standardize(sample_voxeldata_3dt_pose, method="zscore")

    for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
        expected = standardize(
            sample_voxeldata_3dt_pose.sel(pose=grid), method="zscore"
        )
        xr.testing.assert_allclose(result.sel(pose=grid), expected)


@pytest.mark.parametrize(
    ("method", "degenerate", "expected"),
    [
        ("psc", [1.0, -1.0, 0.0], [-50.0, 0.0, 50.0]),
        ("psc", [np.finfo(np.float64).eps / 2] * 3, [-50.0, 0.0, 50.0]),
        ("zscore", [5.0, 5.0, 5.0], [-1.0, 0.0, 1.0]),
    ],
    ids=["psc_zero_mean", "psc_near_zero_mean", "zscore_zero_variance"],
)
def test_standardize_sets_degenerate_voxels_to_nan(method, degenerate, expected):
    """Voxels with a (near-)zero mean for PSC or zero variance for z-scores are NaN."""
    signals = xr.DataArray(
        np.column_stack([degenerate, [1.0, 2.0, 3.0]]), dims=["time", "space"]
    )

    result = standardize(signals, method=method)

    assert np.all(np.isnan(result.values[:, 0]))
    assert_allclose(result.values[:, 1], expected)


def test_standardize_dask_stays_lazy_and_matches_eager(make_sample_timeseries):
    """Dask-backed signals, even chunked in time, stay lazy and match eager results."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)

    result = standardize(signals.chunk({"time": 50, "space": 25}), method="zscore")

    assert isinstance(result.data, da.Array)
    assert_allclose(
        result.compute().values, standardize(signals, method="zscore").values
    )


@pytest.mark.parametrize(
    ("make_invalid", "method", "message"),
    [
        (lambda signals: signals, "invalid", "method must be"),
        (
            lambda signals: signals.rename(time="sample"),
            "zscore",
            "must have a 'time' dimension",
        ),
        (lambda signals: signals.isel(time=[0]), "zscore", "more than 1 timepoint"),
    ],
    ids=["unknown_method", "no_time_dimension", "single_timepoint"],
)
def test_standardize_rejects_invalid_input(
    make_sample_timeseries, make_invalid, method, message
):
    """Unknown methods and signals without a usable time series are rejected."""
    with pytest.raises(ValueError, match=message):
        standardize(make_invalid(make_sample_timeseries()), method=method)
