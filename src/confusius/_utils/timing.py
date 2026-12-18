"""Time-series helpers used across the package."""

import warnings
from numbers import Real
from typing import Any, Literal

import numpy as np
import numpy.typing as npt
import xarray as xr

from confusius._dims import TIME_DIM
from confusius._utils.backends import get_array_modules


def get_positive_duration(value: object) -> float | None:
    """Return `value` as a duration when it is a positive real number.

    Accepts NumPy scalars such as `np.float32` or `np.int64`, which are not
    `int`/`float` instances. Booleans are rejected.

    Parameters
    ----------
    value : object
        Candidate duration, typically read from coordinate attributes.

    Returns
    -------
    float or None
        `value` as a float when it is a real number greater than zero, otherwise
        `None`.
    """
    if not isinstance(value, Real) or isinstance(value, bool):
        return None
    duration = float(value)
    return duration if duration > 0 else None


def infer_per_pose_duration(
    per_pose_time: npt.NDArray[np.float64], dt_fallback: float | None
) -> float | None:
    """Infer one pose's own acquisition duration from a `(time, pose)` array.

    `dt` (the shared spacing between successive samples of the *same* pose, i.e. the
    repetition period) is not a safe default: it describes a completely different
    quantity. Instead, default from the smallest nonzero gap between poses' own
    timestamps, per time point -- poses sharing the same timestamp (e.g. a
    stacked-linear-probe pose acquired simultaneously with another) don't count
    toward the gap.

    Parameters
    ----------
    per_pose_time : (n_time, n_pose) numpy.ndarray
        Each pose's own acquisition timestamp, per time point.
    dt_fallback : float, optional
        Value to fall back to when every pose shares the same timestamp at every time
        point, leaving no gap to infer from.

    Returns
    -------
    float or None
        Inferred duration, `dt_fallback`, or `None` when neither is available.
    """
    diffs = np.diff(np.sort(per_pose_time, axis=-1), axis=-1)
    nonzero_diffs = diffs[diffs > 0]
    if nonzero_diffs.size:
        return float(nonzero_diffs.min())
    return dt_fallback


def infer_multidimensional_duration(
    time: xr.DataArray, dt_fallback: float | None
) -> float | None:
    """Infer the volume acquisition duration from timestamps over several dimensions.

    Offsets across `pose` are sequential acquisitions within one volume period, so
    the smallest of them is the duration. Offsets across other dimensions, such as
    runs, say nothing about it, so the duration is the step along `time` instead.

    Parameters
    ----------
    time : xarray.DataArray
        Timestamps with a `time` dimension and at least one other dimension.
    dt_fallback : float, optional
        Value to fall back to when the timestamps leave no gap to infer from.

    Returns
    -------
    float or None
        Inferred duration, `dt_fallback`, or `None` when neither is available.
    """
    if "pose" in time.dims:
        per_pose = time.transpose(TIME_DIM, ..., "pose").values
        return infer_per_pose_duration(
            per_pose.reshape(-1, time.sizes["pose"]), dt_fallback
        )
    steps = np.diff(time.transpose(TIME_DIM, ...).values, axis=0)
    steps = steps[steps > 0]
    return float(steps.min()) if steps.size else dt_fallback


INTERPOLANT_METHODS = {
    "barycentric": "BarycentricInterpolator",
    "krogh": "KroghInterpolator",
    "pchip": "PchipInterpolator",
    "akima": "Akima1DInterpolator",
    "makima": "Akima1DInterpolator",
}
"""Interpolation methods served by a SciPy interpolant class rather than `interp1d`."""


def interpolate_timeseries(
    ts: npt.NDArray[np.number],
    acq_times: npt.NDArray[np.floating],
    target_times: npt.NDArray[np.floating],
    *,
    method: str = "linear",
    fill_value: float
    | tuple[float, float]
    | Literal["extrapolate", "nan"] = "extrapolate",
    **kwargs: Any,
) -> npt.NDArray[np.floating]:
    """Interpolate time series along their last axis, on their own array backend.

    Series sharing their timestamps are interpolated by one vectorized call, so an
    array of many voxels sampled at the same times costs one call. Timestamps may
    differ along some leading axes, such as the pose or slice axis of multi-pose data:
    one call is then made per distinct set of timestamps. The methods and their
    defaults mirror `xarray.DataArray.interp`.

    Parameters
    ----------
    ts : (..., time) numpy.ndarray or cupy.ndarray
        Signal values at acquisition times.
    acq_times : (..., time) numpy.ndarray
        Acquisition timestamps. Leading axes, if any, align with the trailing leading
        axes of `ts` and have either its size or size one.
    target_times : (..., new_time) numpy.ndarray
        Target timestamps to interpolate to, with leading axes like `acq_times`.
    method : str, default: "linear"
        A `scipy.interpolate.interp1d` kind, `"polynomial"` (with an `order`
        keyword), `"quintic"`, or one of `"barycentric"`, `"krogh"`, `"pchip"`,
        `"akima"` and `"makima"`.
    fill_value : float or tuple[float, float] or {"extrapolate", "nan"}, default: "extrapolate"
        How to handle target times that fall outside the range of the input time
        coordinates, for the `interp1d` methods. The interpolant classes follow their
        own `extrapolate` keyword instead.
    **kwargs
        Additional keyword arguments passed to the interpolator.

    Returns
    -------
    (..., new_time) numpy.ndarray or cupy.ndarray
        Interpolated signal at `target_times`, on the backend of `ts`.

    Raises
    ------
    ValueError
        If `method` is `"makima"` and `ts` is a CuPy array.
    """
    xp, xp_scipy = get_array_modules(ts)
    output_dtype = (
        ts.dtype
        if np.issubdtype(ts.dtype, np.floating)
        else np.result_type(ts.dtype, np.float64)
    )
    ts = ts.astype(output_dtype, copy=False)

    # xarray's apply_ufunc drops leading size-one axes; restore them so that the axes
    # of the timestamps line up with those of `ts`.
    def _pad(times: npt.ArrayLike) -> Any:
        times = xp.asarray(times, dtype=np.float64)
        return times.reshape((1,) * (ts.ndim - times.ndim) + times.shape)

    acq_times, target_times = _pad(acq_times), _pad(target_times)

    interp1d_kwargs = {
        "bounds_error": False,
        "fill_value": np.nan if fill_value == "nan" else fill_value,
        "assume_sorted": True,
        "copy": False,
    }
    kind: str | int = method
    if method == "polynomial":
        kind = kwargs.pop("order")
    elif method == "quintic":
        kind = 5
    elif method == "pchip":
        kwargs.setdefault("extrapolate", False)
    elif method == "makima":
        if xp is not np:
            raise ValueError(
                "method='makima' is not available for CuPy arrays: CuPy's Akima "
                "interpolator implements 'akima' only."
            )
        kwargs["method"] = "makima"

    def _interpolate(values: Any, times: Any, new_times: Any, kind: str | int) -> Any:
        if method in INTERPOLANT_METHODS:
            interpolant = getattr(xp_scipy.interpolate, INTERPOLANT_METHODS[method])
            return interpolant(times, values, axis=-1, **kwargs)(new_times)
        return xp_scipy.interpolate.interp1d(
            times, values, kind=kind, axis=-1, **{**interp1d_kwargs, **kwargs}
        )(new_times)

    lead_shape = np.broadcast_shapes(acq_times.shape[:-1], target_times.shape[:-1])
    result = xp.empty(ts.shape[:-1] + target_times.shape[-1:], dtype=output_dtype)
    for index in np.ndindex(lead_shape):
        # Axes where the timestamps have size one are interpolated in the same call.
        selection = tuple(
            i if n > 1 else slice(None) for i, n in zip(index, lead_shape, strict=True)
        )
        times = acq_times[tuple(i % n for i, n in zip(index, acq_times.shape))]
        new_times = target_times[
            tuple(i % n for i, n in zip(index, target_times.shape))
        ]
        try:
            result[selection] = _interpolate(ts[selection], times, new_times, kind)
        except ValueError as e:
            if "derivatives at boundaries" not in str(e):
                raise
            warnings.warn(f"{e}; falling back to 'linear'.", stacklevel=2)
            result[selection] = _interpolate(ts[selection], times, new_times, "linear")
    return result
