"""Tests for the signal.clean pipeline."""

import warnings
from typing import Any

import nilearn.signal
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from confusius.signal import (
    censor_samples,
    clean,
    filter_butterworth,
    interpolate_samples,
    regress_confounds,
)

SAMPLING_RATE = 100.0
"""Sampling rate, in hertz, of the signals compared with `nilearn.signal.clean`."""


@pytest.fixture
def drifting_signals(make_sample_timeseries):
    """`(time, space)` noise on a positive offset and a linear drift.

    The offset keeps percent signal change well defined and the drift gives
    detrending something to remove.
    """
    signals = make_sample_timeseries(
        n_time=200, n_voxels=3, sampling_rate=SAMPLING_RATE
    )
    return signals + 100.0 + np.linspace(0.0, 3.0, signals.sizes["time"])[:, None]


@pytest.fixture
def confounds(drifting_signals, rng):
    """Two Gaussian `(time, confound)` regressors on the time grid of the signals."""
    return xr.DataArray(
        rng.standard_normal((drifting_signals.sizes["time"], 2)),
        dims=["time", "confound"],
        coords={"time": drifting_signals.coords["time"]},
    )


@pytest.fixture
def interior_sample_mask(drifting_signals):
    """Sample mask censoring an isolated sample and a run of two, away from the edges."""
    mask_values = np.ones(drifting_signals.sizes["time"], dtype=bool)
    mask_values[[10, 25, 26, 60]] = False
    return xr.DataArray(
        mask_values, dims=["time"], coords={"time": drifting_signals.coords["time"]}
    )


def _clean_with_nilearn(
    signals: xr.DataArray, **kwargs: object
) -> npt.NDArray[np.floating]:
    """Run `nilearn.signal.clean` with every step off unless requested.

    Parameters
    ----------
    signals : (time, space) xarray.DataArray
        Signals sampled at `SAMPLING_RATE`.
    **kwargs : object
        Arguments overriding the disabled defaults of `nilearn.signal.clean`.

    Returns
    -------
    (time, space) numpy.ndarray
        Cleaned signals.
    """
    options = {
        "detrend": False,
        "standardize": None,
        "standardize_confounds": False,
        "t_r": 1.0 / SAMPLING_RATE,
    } | kwargs
    with warnings.catch_warnings():
        # Nilearn warns about unstandardized confounds, which some cases need.
        warnings.simplefilter("ignore")
        return nilearn.signal.clean(signals.values, **options)


@pytest.mark.parametrize(
    ("clean_kwargs", "nilearn_kwargs", "with_confounds", "with_mask"),
    [
        pytest.param(
            {"detrend_order": 1, "standardize_method": "zscore"},
            {"detrend": True, "standardize": "zscore_sample"},
            False,
            False,
            id="detrend_zscore",
        ),
        pytest.param(
            {"low_cutoff": 1.0, "high_cutoff": 5.0},
            {"filter": "butterworth", "high_pass": 1.0, "low_pass": 5.0},
            False,
            False,
            id="butterworth_bandpass",
        ),
        pytest.param(
            {"low_cutoff": 1.0, "standardize_method": "psc"},
            {"filter": "butterworth", "high_pass": 1.0, "standardize": "psc"},
            False,
            False,
            id="psc_after_highpass_uses_original_mean",
        ),
        pytest.param(
            {},
            {"standardize_confounds": True},
            True,
            False,
            id="standardized_confounds",
        ),
        pytest.param(
            {"standardize_confounds": False},
            {"standardize_confounds": False},
            True,
            False,
            id="unstandardized_confounds",
        ),
        pytest.param(
            {},
            {"standardize_confounds": True},
            True,
            True,
            id="censor_without_interpolation",
        ),
        # Nilearn interpolates censored samples with a cubic spline before
        # detrending and filtering.
        pytest.param(
            {"detrend_order": 1, "high_cutoff": 5.0, "interpolate_method": "cubic"},
            {"detrend": True, "filter": "butterworth", "low_pass": 5.0},
            False,
            True,
            id="interpolate_then_censor",
        ),
        pytest.param(
            {
                "detrend_order": 1,
                "high_cutoff": 5.0,
                "standardize_method": "zscore",
                "interpolate_method": "cubic",
            },
            {
                "detrend": True,
                "filter": "butterworth",
                "low_pass": 5.0,
                "standardize": "zscore_sample",
                "standardize_confounds": True,
            },
            True,
            True,
            id="full_pipeline",
        ),
    ],
)
def test_clean_matches_nilearn(
    drifting_signals,
    confounds,
    interior_sample_mask,
    clean_kwargs,
    nilearn_kwargs,
    with_confounds,
    with_mask,
):
    """Each cleaning step, alone or combined, matches `nilearn.signal.clean`."""
    if with_confounds:
        clean_kwargs = clean_kwargs | {"confounds": confounds}
        nilearn_kwargs = nilearn_kwargs | {"confounds": confounds.values}
    if with_mask:
        clean_kwargs = clean_kwargs | {"sample_mask": interior_sample_mask}
        nilearn_kwargs = nilearn_kwargs | {"sample_mask": interior_sample_mask.values}

    result = clean(drifting_signals, **clean_kwargs)

    expected = _clean_with_nilearn(drifting_signals, **nilearn_kwargs)
    assert_allclose(result.values, expected, rtol=1e-10, atol=1e-10)
    if with_mask:
        assert_allclose(
            result.coords["time"],
            drifting_signals.coords["time"][interior_sample_mask.values],
        )


@pytest.mark.parametrize(
    ("with_confounds", "with_mask"),
    [(False, False), (True, False), (True, True)],
    ids=["filter_only", "with_confounds", "with_confounds_and_censoring"],
)
def test_clean_cosine_matches_nilearn_and_removes_mean(
    drifting_signals, confounds, interior_sample_mask, with_confounds, with_mask
):
    """Cosine filtering matches Nilearn's, and also removes the mean.

    Its drift basis includes a constant column, as in the GLM `drift_model="cosine"`
    design matrix, while Nilearn's keeps the mean.
    """
    clean_kwargs: dict[str, Any] = {"low_cutoff": 1.0, "filter_method": "cosine"}
    nilearn_kwargs: dict[str, object] = {"filter": "cosine", "high_pass": 1.0}
    if with_confounds:
        clean_kwargs["confounds"] = confounds
        nilearn_kwargs |= {"confounds": confounds.values, "standardize_confounds": True}
    if with_mask:
        clean_kwargs["sample_mask"] = interior_sample_mask
        nilearn_kwargs["sample_mask"] = interior_sample_mask.values

    result = clean(drifting_signals, **clean_kwargs)

    expected = _clean_with_nilearn(drifting_signals, **nilearn_kwargs)
    assert_allclose(result.values, expected - expected.mean(axis=0), atol=1e-10)


@pytest.mark.parametrize(
    "make_confounds",
    [
        lambda values, time: xr.DataArray(
            values[:, 0], dims=["time"], coords={"time": time}
        ),
        lambda values, time: xr.DataArray(
            values, dims=["time", "component"], coords={"time": time}
        ),
        lambda values, time: xr.DataArray(
            values,
            dims=["time", "component"],
            coords={
                "time": time,
                "component": [0, 1],
                "explained_variance_ratio": ("component", [0.7, 0.3]),
            },
        ),
    ],
    ids=["1d", "unnamed_confound_dim", "auxiliary_coordinates"],
)
def test_clean_cosine_accepts_confound_layouts(
    drifting_signals, confounds, make_confounds
):
    """Cosine drift terms are appended to confounds of any accepted layout."""
    time = drifting_signals.coords["time"]
    layout = make_confounds(confounds.values, time)
    canonical = xr.DataArray(
        layout.values.reshape(layout.sizes["time"], -1),
        dims=["time", "confound"],
        coords={"time": time},
    )

    def run(confounds: xr.DataArray) -> xr.DataArray:
        """Clean `drifting_signals` with cosine filtering and `confounds`."""
        return clean(
            drifting_signals,
            low_cutoff=1.0,
            filter_method="cosine",
            confounds=confounds,
        )

    assert_allclose(run(layout).values, run(canonical).values)


def test_clean_without_steps_returns_input_unchanged(make_sample_timeseries):
    """With every step off, even non-finite values come back untouched."""
    signals = make_sample_timeseries()
    signals.values[0, 0] = np.nan
    signals.values[1, 1] = np.inf

    result = clean(signals)

    xr.testing.assert_identical(result, signals)


def test_clean_leaves_interior_non_finite_uncorrected_when_ensure_finite_false(
    make_sample_timeseries,
):
    """Test an interior non-finite kept sample is not silently repaired."""
    signals = make_sample_timeseries(n_time=100, n_voxels=1, sampling_rate=100.0)
    signals.values[50, 0] = np.nan  # Interior value at a kept (non-censored) index.

    mask_values = np.ones(signals.sizes["time"], dtype=bool)
    mask_values[[0, -1]] = False  # Boundary censoring triggers the pre-scrub path.
    sample_mask = xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )

    result = clean(
        signals,
        detrend_order=None,
        standardize_method=None,
        high_cutoff=5.0,
        sample_mask=sample_mask,
        ensure_finite=False,
    )

    assert not np.any(np.isfinite(result.values))


def test_clean_interpolate_kwargs_match_manual_pipeline(make_sample_timeseries):
    """Test interpolate_kwargs are forwarded to pre-scrubbing interpolation."""
    signals = make_sample_timeseries(n_time=100, sampling_rate=100.0)
    mask_values = np.ones(signals.sizes["time"], dtype=bool)
    mask_values[[0, -1]] = False
    sample_mask = xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )

    interpolated = interpolate_samples(
        signals,
        sample_mask,
        fill_value="extrapolate",
    )
    expected = censor_samples(
        filter_butterworth(interpolated, high_cutoff=5.0), sample_mask
    )
    result = clean(
        signals,
        detrend_order=None,
        standardize_method=None,
        high_cutoff=5.0,
        sample_mask=sample_mask,
        interpolate_kwargs={"fill_value": "extrapolate"},
    )

    assert_allclose(result.values, expected.values)


def test_clean_ensure_finite_interpolates_non_finite_samples(
    drifting_signals, confounds
):
    """Non-finite samples are interpolated in time, edges taking the nearest value."""
    signals = drifting_signals.copy()
    signals.values[0, 0] = np.nan
    signals.values[1, 1] = np.inf
    signals.values[-1, 2] = np.nan
    broken_confounds = confounds.copy()
    broken_confounds.values[0, 0] = np.nan
    broken_confounds.values[-1, 1] = np.inf

    def repair(values: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
        """Interpolate each column from its finite samples with `numpy.interp`."""
        time = np.arange(values.shape[0])
        repaired = values.copy()
        for column in range(values.shape[1]):
            finite = np.isfinite(values[:, column])
            # `numpy.interp` holds the nearest finite value beyond the edges.
            repaired[:, column] = np.interp(time, time[finite], values[finite, column])
        return repaired

    result = clean(
        signals,
        detrend_order=1,
        high_cutoff=5.0,
        confounds=broken_confounds,
        ensure_finite=True,
    )

    expected = clean(
        signals.copy(data=repair(signals.values)),
        detrend_order=1,
        high_cutoff=5.0,
        confounds=confounds.copy(data=repair(broken_confounds.values)),
    )
    assert_allclose(result.values, expected.values)


def test_clean_boundary_fill_uses_nearest_kept_sample(make_sample_timeseries, rng):
    """Test censored boundary samples are filled from the nearest kept sample."""
    signals = make_sample_timeseries(n_time=100, n_voxels=3, sampling_rate=100.0)
    confounds = xr.DataArray(
        rng.standard_normal((100, 2)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )
    mask_values = np.ones(signals.sizes["time"], dtype=bool)
    mask_values[[0, 1, -2, -1]] = False  # Censor two samples at each boundary.
    sample_mask = xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )

    def fill_and_filter(data: xr.DataArray) -> xr.DataArray:
        """Interpolate, clamp the censored edges by indexing, filter, and censor."""
        interpolated = interpolate_samples(data, sample_mask, method="linear")
        first_kept, last_kept = 2, data.sizes["time"] - 3
        interpolated.values[:first_kept] = data.values[first_kept]
        interpolated.values[last_kept + 1 :] = data.values[last_kept]
        return censor_samples(
            filter_butterworth(interpolated, high_cutoff=5.0), sample_mask
        )

    result = clean(
        signals, high_cutoff=5.0, confounds=confounds, sample_mask=sample_mask
    )

    expected = regress_confounds(fill_and_filter(signals), fill_and_filter(confounds))
    assert_allclose(result.values, expected.values)


def test_clean_ensure_finite_raises_for_all_non_finite_series():
    """Test ensure_finite=True fails when a whole series has no finite samples."""
    signals = xr.DataArray(
        np.array(
            [
                [np.nan, 0.0],
                [np.nan, 1.0],
                [np.nan, 2.0],
            ]
        ),
        dims=["time", "space"],
        coords={"time": [0.0, 1.0, 2.0]},
    )

    with pytest.raises(
        ValueError,
        match="signals contains a series with no finite values along time",
    ):
        clean(signals, ensure_finite=True)


def test_clean_forwards_filter_kwargs_to_cosine_filter():
    """A `uniformity_tolerance` below the timestamp jitter rejects the time grid."""
    # Consecutive intervals vary by 3e-3 of the median interval.
    time = np.array([0.0, 0.1001, 0.2002, 0.3000, 0.4001, 0.5002])
    signals = xr.DataArray(
        np.arange(12, dtype=float).reshape(6, 2),
        dims=["time", "space"],
        coords={"time": time},
    )
    clean(signals, low_cutoff=1.0, filter_method="cosine")

    with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
        clean(
            signals,
            low_cutoff=1.0,
            filter_method="cosine",
            filter_kwargs={"uniformity_tolerance": 1e-3},
        )


@pytest.mark.parametrize(
    ("make_kwargs", "error", "message"),
    [
        (
            lambda signals: {"filter_kwargs": 1},
            TypeError,
            "filter_kwargs must be a dict",
        ),
        (
            lambda signals: {"filter_kwargs": {"high_cutoff": 1.0}},
            ValueError,
            "Pass low_cutoff/high_cutoff directly to clean",
        ),
        (
            lambda signals: {"interpolate_kwargs": 1},
            TypeError,
            "interpolate_kwargs must be a dict",
        ),
        (
            lambda signals: {"interpolate_kwargs": {"method": "nearest"}},
            ValueError,
            "Pass interpolate_method directly to clean, not in interpolate_kwargs",
        ),
        (
            lambda signals: {"low_cutoff": 0.1, "filter_method": "invalid"},
            ValueError,
            "filter_method must be 'butterworth' or 'cosine'",
        ),
        (
            lambda signals: {"high_cutoff": 1.0, "filter_method": "cosine"},
            ValueError,
            "Cosine filtering only supports low_cutoff",
        ),
        (
            lambda signals: {
                "low_cutoff": 0.1,
                "filter_method": "cosine",
                "filter_kwargs": {"order": 3},
            },
            TypeError,
            "unexpected keyword argument 'order'",
        ),
        (
            lambda signals: {
                "low_cutoff": 0.1,
                "filter_method": "cosine",
                "confounds": xr.DataArray(
                    np.zeros((signals.sizes["time"], 2, 2)),
                    dims=["time", "a", "b"],
                    coords={"time": signals.coords["time"]},
                ),
            },
            ValueError,
            "confounds must be 1D or 2D",
        ),
        (
            lambda signals: {"low_cutoff": 0.1, "filter_method": "cosine"},
            ValueError,
            "Non-uniform 'time' coordinates",
        ),
    ],
    ids=[
        "filter_kwargs_not_dict",
        "cutoff_in_filter_kwargs",
        "interpolate_kwargs_not_dict",
        "method_in_interpolate_kwargs",
        "unknown_filter_method",
        "cosine_high_cutoff",
        "cosine_butterworth_kwargs",
        "cosine_3d_confounds",
        "cosine_nonuniform_time",
    ],
)
def test_clean_rejects_invalid_arguments(
    make_sample_timeseries, make_kwargs, error, message
):
    """Invalid argument types, combinations, or time grids are rejected."""
    signals = make_sample_timeseries(n_time=100, n_voxels=3, sampling_rate=10.0)
    if message.startswith("Non-uniform"):
        signals = signals.assign_coords(
            time=np.concatenate([np.arange(50), np.arange(51, 101)]) / 10.0
        )

    with pytest.raises(error, match=message):
        clean(signals, **make_kwargs(signals))


@pytest.mark.parametrize("filter_method", ["butterworth", "cosine"])
def test_clean_numpy_inputs_match_dataarray_inputs(
    make_sample_timeseries, rng, filter_method
):
    """Test NumPy sample_mask/confounds match aligned DataArrays through every step."""
    signals = make_sample_timeseries(n_time=100, sampling_rate=100.0)
    signals[5, 0] = np.nan
    mask_values = np.ones(100, dtype=bool)
    mask_values[[10, 25, 26, 60]] = False
    confound_values = rng.standard_normal((100, 2))
    confound_values[40, 1] = np.nan
    sample_mask = xr.DataArray(
        mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    )
    confounds = xr.DataArray(
        confound_values,
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )

    def run(sample_mask, confounds):
        return clean(
            signals,
            detrend_order=1,
            low_cutoff=1.0,
            filter_method=filter_method,
            ensure_finite=True,
            standardize_method="zscore",
            sample_mask=sample_mask,
            confounds=confounds,
        )

    expected = run(sample_mask, confounds)
    with pytest.warns(UserWarning, match="cannot be verified") as record:
        result = run(mask_values, confound_values)

    # One warning per NumPy argument; downstream steps receive DataArrays.
    assert sum("cannot be verified" in str(w.message) for w in record) == 2
    xr.testing.assert_allclose(result, expected)


def test_clean_dataframe_confounds_match_dataarray_confounds(
    make_sample_timeseries, rng
):
    """Test DataFrame confounds with a time column match DataArray confounds."""
    signals = make_sample_timeseries(n_time=100, sampling_rate=100.0)
    values = rng.standard_normal((100, 2))
    confounds = xr.DataArray(
        values, dims=["time", "confound"], coords={"time": signals.coords["time"]}
    )
    frame = pd.DataFrame(
        {"time": signals.coords["time"].values, "a": values[:, 0], "b": values[:, 1]}
    )

    expected = clean(
        signals,
        detrend_order=1,
        low_cutoff=1.0,
        filter_method="cosine",
        confounds=confounds,
    )
    result = clean(
        signals,
        detrend_order=1,
        low_cutoff=1.0,
        filter_method="cosine",
        confounds=frame,
    )

    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("filter_method", ["butterworth", "cosine"])
def test_clean_multipose_numpy_inputs_match_per_pose(
    rng, sample_voxeldata_3dt_pose, filter_method
):
    """Test pose-dependent signals clean like each pose separately: NumPy confounds
    and sample_mask apply to every pose and the `(time, pose)` time coord survives."""
    n_time = sample_voxeldata_3dt_pose.sizes["time"]
    confounds = rng.standard_normal((n_time, 2))
    sample_mask = np.ones(n_time, dtype=bool)
    sample_mask[[0, 4, n_time - 1]] = False
    time_coord = sample_voxeldata_3dt_pose.coords["time"].values

    # order=1 to stay within the fixture's 10 timepoints (sosfiltfilt requires
    # more samples than its padlen, which grows with order); cutoffs kept below
    # the fixture's 1 Hz Nyquist frequency (dt=0.5s). clean() mutates filter_kwargs
    # in place, so each call gets its own dict.
    def run(data):
        return clean(
            data,
            detrend_order=1,
            low_cutoff=0.05,
            high_cutoff=0.3 if filter_method == "butterworth" else None,
            filter_method=filter_method,
            filter_kwargs={"order": 1} if filter_method == "butterworth" else None,
            confounds=confounds,
            sample_mask=sample_mask,
        )

    with pytest.warns(UserWarning) as record:
        result = run(sample_voxeldata_3dt_pose)
    messages = [str(warning.message) for warning in record]
    # One alignment warning per NumPy input at entry, none from internal steps.
    assert sum("cannot be verified" in m for m in messages) == 2
    assert sum("regressed from every pose" in m for m in messages) == 1
    assert result.coords["time"].dims == ("time", "pose")
    assert_allclose(result.coords["time"].values, time_coord[sample_mask])

    for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
        with pytest.warns(UserWarning, match="cannot be verified"):
            expected = run(sample_voxeldata_3dt_pose.sel(pose=grid))
        xr.testing.assert_allclose(result.sel(pose=grid), expected)
