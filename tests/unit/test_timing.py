"""Unit tests for confusius.timing."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from scipy.interpolate import interp1d

from confusius.timing import (
    convert_time_reference,
    convert_time_units,
    get_representative_time_step,
    get_time_coord_to_seconds_factor,
    resample_time,
    resample_to_uniform_time,
)


@pytest.mark.parametrize(
    ("from_unit", "match"),
    [("fortnight", "Unknown time unit"), (None, "Time unit is missing")],
)
def test_convert_time_units_rejects_bad_units_when_requested(from_unit, match) -> None:
    """Time-unit conversion raises for unknown or missing units when requested."""
    with pytest.raises(ValueError, match=match):
        convert_time_units(
            [1.0, 2.0], from_unit, raise_on_unknown=True, raise_on_missing=True
        )


def test_convert_time_units_converts_between_non_second_units() -> None:
    """Time-unit conversion does not require seconds on either side."""
    converted = convert_time_units([0.1, 0.2], "ms", "us")

    assert_allclose(converted, [100.0, 200.0])


@pytest.mark.parametrize(
    ("attrs", "match"),
    [({}, "no `units` attribute"), ({"units": "fortnight"}, "unknown units")],
    ids=["missing", "unknown"],
)
def test_get_time_coord_to_seconds_factor_assumes_seconds_with_warning(
    attrs, match
) -> None:
    """Missing or unknown time units warn and fall back to seconds."""
    data = xr.DataArray(
        np.arange(3),
        dims=("time",),
        coords={"time": xr.DataArray([0.0, 1.0, 2.0], dims=("time",), attrs=attrs)},
    )

    with pytest.warns(UserWarning, match=match):
        factor = get_time_coord_to_seconds_factor(data)

    assert factor == 1.0


@pytest.mark.parametrize(
    ("values", "source_unit", "target_unit", "expected"),
    [
        ([0.0, 100.0, 200.0, 300.0], "ms", "s", 0.1),
        ([0.0, 0.1, 0.2, 0.3], "s", "ms", 100.0),
    ],
)
def test_get_representative_time_step_converts_units(
    values, source_unit, target_unit, expected
) -> None:
    """Representative time-step estimation returns the step in the requested unit."""
    data = xr.DataArray(
        np.arange(4),
        dims=("time",),
        coords={
            "time": xr.DataArray(values, dims=("time",), attrs={"units": source_unit})
        },
    )

    step, approximate = get_representative_time_step(data, unit=target_unit)

    assert step == pytest.approx(expected)
    assert not approximate


@pytest.mark.parametrize("argument", ["from_reference", "to_reference"])
def test_convert_time_reference_rejects_invalid_reference(argument) -> None:
    """Reference conversion names the invalid reference argument."""
    references = {"from_reference": "start", "to_reference": "start", argument: "x"}
    with pytest.raises(ValueError, match=f"Unknown {argument}"):
        convert_time_reference(np.array([0.0, 1.0]), volume_duration=0.5, **references)


def test_convert_time_reference_shifts_with_reference_factor() -> None:
    """Reference conversion preserves the expected world offset."""
    converted = convert_time_reference(
        np.array([0.0, 1.0]),
        volume_duration=0.2,
        from_reference="start",
        to_reference="center",
    )

    assert_allclose(converted, [0.1, 1.1])


def test_convert_time_reference_supports_per_value_durations() -> None:
    """Reference conversion supports one duration per timing value."""
    converted = convert_time_reference(
        np.array([0.0, 1.0]),
        volume_duration=np.array([0.2, 0.4]),
        from_reference="start",
        to_reference="center",
    )

    assert_allclose(converted, [0.1, 1.2])


def test_resample_time_to_new_coordinates() -> None:
    """Resample data to a new set of time coordinates using linear interpolation."""
    time_values = [0.0, 1.0, 2.0, 3.0]
    data_values = [1.0, 2.0, 3.0, 4.0]
    data = xr.DataArray(
        data_values,
        dims=("time",),
        coords={
            "time": xr.DataArray(time_values, dims=("time",), attrs={"units": "s"})
        },
    )

    new_time = [0.5, 1.5, 2.5]
    result = resample_time(data, new_time)

    ref = interp1d(time_values, data_values, kind="linear")(new_time)
    assert_allclose(result.values, ref)


def test_resample_time_preserves_time_coord_attrs() -> None:
    """Resampling keeps time coordinate metadata on the output grid."""
    data = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims=("time",),
        coords={
            "time": xr.DataArray(
                [0.0, 1.0, 2.0, 3.0],
                dims=("time",),
                attrs={"units": "s", "axis": "T"},
            )
        },
    )

    result = resample_time(data, [0.5, 1.5, 2.5])

    assert result.coords["time"].attrs["units"] == "s"
    assert result.coords["time"].attrs["axis"] == "T"


def test_resample_time_supports_nan_fill_value_alias() -> None:
    """The string fill-value alias `nan` maps to floating NaNs."""
    data = xr.DataArray(
        [1.0, 2.0, 3.0, 4.0],
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.0, 3.0]},
    )

    result = resample_time(data, [-1.0, 1.0, 4.0], fill_value="nan")

    assert np.isnan(result.values[0])
    assert result.values[1] == pytest.approx(2.0)
    assert np.isnan(result.values[2])


def test_resample_time_handles_dask_with_changed_time_length() -> None:
    """Dask-backed inputs resample to a different time length and keep float32."""
    data = xr.DataArray(
        np.array(
            [
                [1.0, 10.0],
                [2.0, 20.0],
                [3.0, 30.0],
                [4.0, 40.0],
            ],
            dtype=np.float32,
        ),
        dims=("time", "x"),
        coords={"time": [0.0, 1.0, 2.0, 3.0], "x": [0, 1]},
    ).chunk({"time": -1, "x": 1})

    lazy = resample_time(data, [0.5, 1.5, 2.5])
    result = lazy.compute()

    assert lazy.dtype == np.float32
    assert result.dtype == np.float32
    assert result.shape == (3, 2)
    assert_allclose(result.sel(x=0).values, [1.5, 2.5, 3.5])
    assert_allclose(result.sel(x=1).values, [15.0, 25.0, 35.0])


def test_resample_time_preserves_float32_dtype() -> None:
    """Float32 inputs stay float32 after resampling."""
    data = xr.DataArray(
        np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32),
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.0, 3.0]},
    )

    result = resample_time(data, [0.5, 1.5, 2.5])

    assert result.dtype == np.float32
    assert_allclose(result.values, [1.5, 2.5, 3.5])


def test_resample_time_warns_and_falls_back_for_short_cubic_series() -> None:
    """Cubic interpolation falls back to linear when there are too few points."""
    data = xr.DataArray(
        [0.0, 1.0, 2.0],
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.0]},
    )

    with pytest.warns(UserWarning, match="falling back to 'linear'"):
        result = resample_time(data, [0.5, 1.5], method="cubic")

    assert_allclose(result.values, [0.5, 1.5])


def test_resample_time_rejects_missing_time_coordinate() -> None:
    """Resample raises when data has no time dimension."""
    data = xr.DataArray(
        np.arange(3),
        dims=("x",),
        coords={"x": [0.0, 1.0, 2.0]},
    )

    with pytest.raises(ValueError, match="'time' dimension"):
        resample_time(data, [0.5, 1.5])


@pytest.mark.parametrize(
    "time_coord", [0.0, ("channel", [10.0, 20.0])], ids=["scalar", "per-channel"]
)
def test_resamplers_require_time_coordinate_along_time(time_coord) -> None:
    """Both resamplers require one timestamp per timepoint."""
    # Equal axis lengths let a misplaced coordinate pass interpolation's size check.
    data = xr.DataArray(
        [[0, 100], [20, 120]], dims=("time", "channel"), coords={"time": time_coord}
    )

    with pytest.raises(
        ValueError, match="1D 'time' coordinate along the 'time' dimension"
    ):
        resample_time(data, [15.0])
    with pytest.raises(
        ValueError, match="1D 'time' coordinate along the 'time' dimension"
    ):
        resample_to_uniform_time(data)


def test_resamplers_reject_pose_dependent_time_coordinate(
    sample_voxeldata_3dt_pose,
) -> None:
    """Both resamplers point (time, pose)-shaped time to `correct_slice_timings`."""
    with pytest.raises(ValueError, match="1D 'time' coordinate.*correct_slice_timings"):
        resample_time(sample_voxeldata_3dt_pose, [10.5, 11.5])
    with pytest.raises(ValueError, match="1D 'time' coordinate.*correct_slice_timings"):
        resample_to_uniform_time(sample_voxeldata_3dt_pose)


def test_resample_to_uniform_time_uses_provided_step() -> None:
    """Resample to uniform time uses provided step and matches scipy reference."""
    time_values = [0.0, 1.0, 2.0, 3.0]
    data_values = [1.0, 2.0, 3.0, 4.0]
    data = xr.DataArray(
        data_values,
        dims=("time",),
        coords={
            "time": xr.DataArray(time_values, dims=("time",), attrs={"units": "s"})
        },
    )

    result = resample_to_uniform_time(data, step=0.5)

    expected_times = np.arange(0.0, 3.0 + 1e-12, 0.5)
    ref = interp1d(time_values, data_values, kind="linear")(expected_times)
    assert_allclose(result.coords["time"].values, expected_times)
    assert_allclose(result.values, ref)


def test_resample_to_uniform_time_auto_computes_step() -> None:
    """Resample to uniform time matches scipy for uniform data."""
    time_values = [0.0, 1.0, 2.0, 3.0]
    data_values = [1.0, 2.0, 3.0, 4.0]
    data = xr.DataArray(
        data_values,
        dims=("time",),
        coords={
            "time": xr.DataArray(time_values, dims=("time",), attrs={"units": "s"})
        },
    )

    result = resample_to_uniform_time(data)

    ref = interp1d(time_values, data_values, kind="linear")(time_values)
    assert_array_equal(result.coords["time"].values, np.asarray(time_values))
    assert_allclose(result.values, ref)


def test_resample_to_uniform_time_warns_for_non_uniform_input() -> None:
    """Automatic step estimation warns and uses the median step for jittered time."""
    data = xr.DataArray(
        [0.0, 1.0, 2.1, 3.1],
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.1, 3.1]},
    )

    with pytest.warns(UserWarning, match="non-uniform"):
        result = resample_to_uniform_time(data)

    assert_allclose(result.coords["time"].values, [0.0, 1.0, 2.0, 3.0])


def test_resample_to_uniform_time_rejects_invalid_bounds() -> None:
    """Uniform resampling validates that start is strictly less than stop."""
    data = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.0]},
    )

    with pytest.raises(ValueError, match="must be less than stop"):
        resample_to_uniform_time(data, start=2.0, stop=2.0, step=1.0)


def test_resample_to_uniform_time_rejects_non_positive_step() -> None:
    """Uniform resampling rejects zero or negative step sizes."""
    data = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims=("time",),
        coords={"time": [0.0, 1.0, 2.0]},
    )

    with pytest.raises(ValueError, match="finite positive"):
        resample_to_uniform_time(data, step=0.0)


def test_resample_to_uniform_time_rejects_invalid_auto_step() -> None:
    """Automatic step estimation raises when time coordinates contain NaNs."""
    data = xr.DataArray(
        [1.0, 2.0, 3.0],
        dims=("time",),
        coords={"time": [0.0, np.nan, 2.0]},
    )

    with pytest.raises(ValueError, match="Cannot compute representative time step"):
        resample_to_uniform_time(data)


@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_resample_time_matches_cpu_on_gpu(sample_voxeldata_3dt, gpu_backend, method):
    """Resampling CuPy data equals NumPy and keeps the result on the GPU."""
    time = sample_voxeldata_3dt.coords["time"].values
    new_time = np.linspace(time[0], time[-1], 2 * time.size)
    expected = resample_time(sample_voxeldata_3dt, new_time, method=method)

    result = resample_time(
        gpu_backend.to_device(sample_voxeldata_3dt), new_time, method=method
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)
