"""Tests for confound regression functions."""

import warnings

import dask.array as da
import nilearn.signal
import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from confusius.signal import compute_compcor_confounds, regress_confounds


def _regress_with_nilearn(
    signals: npt.NDArray[np.floating],
    confounds: npt.NDArray[np.floating],
    standardize_confounds: bool = True,
) -> npt.NDArray[np.floating]:
    """Regress confounds out of `(time, ...)` signals with `nilearn.signal.clean`.

    Parameters
    ----------
    signals : (time, ...) numpy.ndarray
        Signals, with time along the first axis.
    confounds : (time,) or (time, n_confounds) numpy.ndarray
        Confound regressors.
    standardize_confounds : bool, default: True
        Whether to z-score confounds before regression.

    Returns
    -------
    (time, ...) numpy.ndarray
        Residuals, shaped like `signals`.
    """
    with warnings.catch_warnings():
        # Nilearn warns when confounds are neither detrended nor standardized.
        warnings.simplefilter("ignore")
        residuals = nilearn.signal.clean(
            signals.reshape(signals.shape[0], -1),
            confounds=confounds,
            detrend=False,
            standardize=None,
            standardize_confounds=standardize_confounds,
        )
    return residuals.reshape(signals.shape)


@pytest.mark.parametrize("standardize_confounds", [True, False])
@pytest.mark.parametrize(
    "make_confounds",
    [
        lambda time, rng: rng.standard_normal((time.size, 3)),
        lambda time, rng: np.linspace(-1, 1, time.size) ** 2,
        # Standardizing zeroes the constant column; without it, the mean goes too.
        lambda time, rng: np.column_stack([np.ones(time.size), time]),
        lambda time, rng: np.outer(time, [1.0, 2.0, 3.0]),
    ],
    ids=["random", "single_1d", "with_constant", "collinear"],
)
def test_regress_confounds_matches_nilearn(
    make_sample_timeseries, rng, make_confounds, standardize_confounds
):
    """Residuals match `nilearn.signal.clean`, including degenerate confounds."""
    signals = make_sample_timeseries(n_time=50, n_voxels=10)
    values = make_confounds(signals.coords["time"].values, rng)
    confounds = xr.DataArray(
        values,
        dims=["time", "confound"][: values.ndim],
        coords={"time": signals.coords["time"]},
    )

    cleaned = regress_confounds(
        signals, confounds, standardize_confounds=standardize_confounds
    )

    assert_allclose(
        cleaned.values,
        _regress_with_nilearn(signals.values, values, standardize_confounds),
        atol=1e-12,
    )
    xr.testing.assert_identical(
        cleaned.coords.to_dataset(), signals.coords.to_dataset()
    )


def test_regress_confounds_standardizes_confounds_by_default():
    """Default confound standardization removes only confound fluctuations."""
    n_time = 20
    time = np.arange(n_time)
    baseline = np.array([10.0, 20.0])
    confound = xr.DataArray(
        100.0 + np.linspace(-1, 1, n_time),
        dims=["time"],
        coords={"time": time},
    )
    signals = xr.DataArray(
        baseline + 2.0 * confound.values[:, np.newaxis],
        dims=["time", "space"],
        coords={"time": time},
    )

    cleaned = regress_confounds(signals, confound)

    assert_allclose(cleaned.mean("time"), signals.mean("time"))
    assert_allclose(cleaned.std("time"), 0.0, atol=1e-10)


def test_regress_confounds_voxeldata_matches_nilearn(sample_voxeldata_3dt, rng):
    """A `(time, k, j, i)` array is regressed voxel by voxel, coordinates untouched."""
    confounds = rng.standard_normal((sample_voxeldata_3dt.sizes["time"], 3))

    cleaned = regress_confounds(
        sample_voxeldata_3dt,
        xr.DataArray(
            confounds,
            dims=["time", "confound"],
            coords={"time": sample_voxeldata_3dt.coords["time"]},
        ),
    )

    assert_allclose(
        cleaned.values,
        _regress_with_nilearn(sample_voxeldata_3dt.values, confounds),
        atol=1e-12,
    )
    xr.testing.assert_identical(
        cleaned.coords.to_dataset(), sample_voxeldata_3dt.coords.to_dataset()
    )


def test_regress_confounds_nonleading_time_axis(make_sample_timeseries, rng):
    """Test confound regression when time is not the leading axis."""
    signals = make_sample_timeseries(n_time=100, n_voxels=20)
    confounds = xr.DataArray(
        rng.standard_normal((100, 3)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )

    expected = regress_confounds(signals, confounds)
    transposed = signals.transpose("space", "time")
    result = regress_confounds(transposed, confounds).transpose("time", "space")

    assert_allclose(result.values, expected.values)


def test_regress_confounds_dask_stays_lazy_and_matches_eager(
    make_sample_timeseries, rng
):
    """Dask-backed signals stay lazy and give the eager result once computed."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    confounds = xr.DataArray(
        rng.standard_normal((100, 6)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )

    cleaned = regress_confounds(signals.chunk({"time": -1, "space": 25}), confounds)

    assert isinstance(cleaned.data, da.Array)
    assert_allclose(cleaned.compute().values, regress_confounds(signals, confounds))


def test_regress_confounds_accepts_small_time_coordinate_drift(
    make_sample_timeseries, rng
):
    """Small numeric drift in time coordinates is tolerated."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    confounds = xr.DataArray(
        rng.standard_normal((100, 3)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"].values},
    )

    cleaned = regress_confounds(
        signals, confounds.assign_coords(time=confounds.coords["time"] + 1e-10)
    )

    xr.testing.assert_identical(cleaned, regress_confounds(signals, confounds))


def test_regress_confounds_dataframe_matches_dataarray(make_sample_timeseries, rng):
    """Test DataFrame confounds with a time column match the DataArray result."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    values = rng.standard_normal((100, 2))
    confounds = xr.DataArray(
        values, dims=["time", "confound"], coords={"time": signals.coords["time"]}
    )
    frame = pd.DataFrame(
        {
            "time": signals.coords["time"].values,
            "motion_x": values[:, 0],
            "motion_y": values[:, 1],
        }
    )

    xr.testing.assert_allclose(
        regress_confounds(signals, frame), regress_confounds(signals, confounds)
    )


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pd.DataFrame({"motion": np.zeros(100)}), "must have a 'time' column"),
        (
            pd.DataFrame({"time": np.arange(100) / 100 + 1.0, "motion": np.zeros(100)}),
            "time coordinates do not match",
        ),
        (pd.DataFrame({"time": np.arange(100) / 100}), "at least one column"),
        (
            pd.DataFrame(
                {"time": np.arange(100) / 100, "label": ["a"] * 100, "motion": 0.0}
            ),
            "columns must be numeric",
        ),
        (
            pd.DataFrame(
                np.zeros((100, 3)), columns=["time", "motion", "motion"]
            ).assign(time=np.arange(100) / 100),
            r"duplicate columns: \['motion'\]",
        ),
    ],
)
def test_regress_confounds_invalid_dataframe(make_sample_timeseries, frame, message):
    """Test DataFrame confounds are validated for a matching time column."""
    signals = make_sample_timeseries(n_time=100)

    with pytest.raises(ValueError, match=message):
        regress_confounds(signals, frame)


def test_regress_confounds_dataframe_bool_column_is_spike_regressor(
    make_sample_timeseries,
):
    """Test a boolean DataFrame column regresses like a 0/1 float regressor."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    spikes = np.zeros(100, dtype=bool)
    spikes[[3, 40]] = True
    frame = pd.DataFrame({"time": signals.coords["time"].values, "spike": spikes})
    expected = regress_confounds(
        signals,
        xr.DataArray(
            spikes.astype(float), dims=["time"], coords={"time": signals.coords["time"]}
        ),
    )

    xr.testing.assert_allclose(regress_confounds(signals, frame), expected)


def test_regress_confounds_multipose_regresses_every_pose_with_same_confounds(
    rng, sample_voxeldata_3dt_pose
):
    """Test `pose` is just another dimension: the joint result matches per-pose runs."""
    confounds = rng.standard_normal((sample_voxeldata_3dt_pose.sizes["time"], 2))

    with pytest.warns(UserWarning) as record:
        result = regress_confounds(sample_voxeldata_3dt_pose, confounds)
    messages = [str(warning.message) for warning in record]
    assert any("regressed from every pose" in message for message in messages)
    assert any("cannot be verified" in message for message in messages)

    for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
        with pytest.warns(UserWarning, match="cannot be verified"):
            expected = regress_confounds(
                sample_voxeldata_3dt_pose.sel(pose=grid), confounds
            )
        xr.testing.assert_allclose(result.sel(pose=grid), expected)


@pytest.mark.parametrize("order", [("time", "pose"), ("pose", "time")])
def test_regress_confounds_multipose_aligns_with_whole_volume_time(
    sample_voxeldata_3dt_pose,
    order,
):
    """Test per-volume confounds carry the whole-volume time: CompCor output is
    accepted without an alignment warning, first-pose timestamps are rejected."""
    # A "center" reference makes the whole-volume time differ from pose 0's.
    time_coord = sample_voxeldata_3dt_pose.coords["time"]
    signals = sample_voxeldata_3dt_pose.assign_coords(
        time=time_coord.assign_attrs(volume_acquisition_reference="center")
    )
    signals = signals.transpose(*order, ...)
    first_pose_time = signals.coords["time"].isel(pose=0, drop=True).values

    confounds = compute_compcor_confounds(
        signals, variance_threshold=0.5, n_components=2
    )
    assert not np.allclose(confounds.coords["time"].values, first_pose_time)

    with pytest.warns(UserWarning, match="regressed from every pose"):
        result = regress_confounds(signals, confounds)
    with pytest.warns(UserWarning) as record:
        expected = regress_confounds(signals, confounds.values)
    assert sum("cannot be verified" in str(w.message) for w in record) == 1
    xr.testing.assert_allclose(result, expected)

    with pytest.raises(ValueError, match="time coordinates do not match"):
        regress_confounds(signals, confounds.assign_coords(time=first_pose_time))


def test_regress_confounds_dataarray_without_time_coordinates_warns(
    make_sample_timeseries, rng
):
    """Test coordinate-less DataArray confounds warn and match the aligned result."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    confounds = xr.DataArray(
        rng.standard_normal((100, 2)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )
    expected = regress_confounds(signals, confounds)

    with pytest.warns(UserWarning, match="cannot be verified"):
        result = regress_confounds(signals, confounds.drop_vars("time"))

    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize("n_confounds", [None, 3])
def test_regress_confounds_numpy_matches_dataarray(
    make_sample_timeseries, rng, n_confounds
):
    """Test NumPy confounds warn and match the aligned DataArray result."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    values = rng.standard_normal((100,) if n_confounds is None else (100, n_confounds))
    confounds = xr.DataArray(
        values,
        dims=["time"] if n_confounds is None else ["time", "confound"],
        coords={"time": signals.coords["time"]},
    )
    expected = regress_confounds(signals, confounds)

    with pytest.warns(UserWarning, match="cannot be verified"):
        result = regress_confounds(signals, values)

    xr.testing.assert_allclose(result, expected)


@pytest.mark.parametrize(
    ("make_confounds", "error", "message"),
    [
        (
            lambda time: "invalid",
            TypeError,
            "must be an xarray.DataArray, numpy.ndarray",
        ),
        (
            lambda time: [0.0] * 100,
            TypeError,
            "must be an xarray.DataArray, numpy.ndarray",
        ),
        (
            lambda time: xr.DataArray(
                np.zeros((50, 3)),
                dims=["time", "confound"],
                coords={"time": np.arange(50) * 0.1},
            ),
            ValueError,
            "time coordinates do not match",
        ),
        (
            lambda time: xr.DataArray(
                np.zeros((100, 3)),
                dims=["time", "confound"],
                coords={"time": time + 1.0},
            ),
            ValueError,
            "time coordinates do not match",
        ),
        (
            lambda time: xr.DataArray(np.zeros((50, 3)), dims=["time", "confound"]),
            ValueError,
            r"confounds length \(50\) must match",
        ),
        (
            lambda time: xr.DataArray(np.zeros((10, 3)), dims=["sample", "confound"]),
            ValueError,
            "must have a 'time' dimension",
        ),
        (
            lambda time: xr.DataArray(
                np.zeros((100, 3, 2)),
                dims=["time", "confound", "extra"],
                coords={"time": time},
            ),
            ValueError,
            "must be 1D or 2D",
        ),
        (lambda time: np.zeros((100, 2, 2)), ValueError, "confounds must be 1D or 2D"),
    ],
    ids=[
        "string",
        "list",
        "shorter_time_coordinate",
        "shifted_time_coordinate",
        "wrong_length_without_coordinates",
        "no_time_dimension",
        "3d_dataarray",
        "3d_numpy",
    ],
)
def test_regress_confounds_rejects_invalid_confounds(
    make_sample_timeseries, make_confounds, error, message
):
    """Confounds of the wrong type, dimensions, length, or time grid are rejected."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)

    with pytest.raises(error, match=message):
        regress_confounds(signals, make_confounds(signals.coords["time"].values))


@pytest.mark.parametrize(
    ("make_invalid", "message"),
    [
        (lambda signals: signals.rename(time="sample"), "must have a 'time' dimension"),
        (lambda signals: signals.isel(time=[0]), "more than 1 timepoint"),
        (
            lambda signals: signals.chunk({"time": 50}),
            "chunked along the 'time' dimension",
        ),
    ],
    ids=["no_time_dimension", "single_timepoint", "chunked_time"],
)
def test_regress_confounds_rejects_invalid_signals(
    make_sample_timeseries, make_invalid, message
):
    """Signals without a usable, unchunked time series are rejected."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    confounds = xr.DataArray(
        np.zeros((100, 3)),
        dims=["time", "confound"],
        coords={"time": signals.coords["time"]},
    )

    with pytest.raises(ValueError, match=message):
        regress_confounds(make_invalid(signals), confounds)
