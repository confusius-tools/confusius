"""Sample censoring and interpolation for motion scrubbing."""

import warnings

import numpy as np
import xarray as xr
from xarray.core.types import InterpOptions

from confusius._utils.backends import to_numpy
from confusius._utils.stack import find_stack_level
from confusius._utils.timing import interpolate_timeseries
from confusius.validation import ensure_time_aligned, validate_time_series


def _validate_sample_mask(
    signals: xr.DataArray, sample_mask: xr.DataArray | np.ndarray
) -> np.ndarray:
    """Validate `sample_mask` and convert to boolean Numpy array.

    Parameters
    ----------
    signals : xarray.DataArray
        Input signals with time dimension.
    sample_mask : xarray.DataArray or numpy.ndarray
        Boolean sample mask (`True` = keep, `False` = censor), aligned with `signals`
        as described in
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned].

    Returns
    -------
    numpy.ndarray
        Boolean mask with same length as time dimension, where `True` = keep.

    Raises
    ------
    TypeError
        If `sample_mask` is neither a DataArray nor a NumPy array.
    ValueError
        If `sample_mask` has wrong dtype, length, missing time dimension, or mismatched
        coordinates.

    Warns
    -----
    UserWarning
        If `sample_mask` has no `time` coordinates, since alignment cannot be verified.
    """
    mask_values = to_numpy(
        ensure_time_aligned(
            signals, sample_mask, "sample_mask", ndim=1, allow_dataframe=False
        ).data
    )
    if mask_values.dtype != bool:
        raise ValueError(f"sample_mask must be boolean, got dtype {mask_values.dtype}")
    return mask_values


def interpolate_samples(
    signals: xr.DataArray,
    sample_mask: xr.DataArray | np.ndarray,
    method: InterpOptions = "linear",
    **kwargs,
) -> xr.DataArray:
    """Interpolate censored samples from signals.

    This function interpolates values at censored (bad) timepoints using samples marked
    as good. The typical use case is to fill in high-motion volumes before temporal
    filtering, then remove them afterward with `censor_samples`. This allows retaining
    regular time sampling during filtering.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Array to interpolate. Must have a `time` dimension and `time` coordinates.
        Can be any shape, e.g., extracted signals `(time, space)` or VoxelData array
        `(time, k, j, i)`.
    sample_mask : (time,) xarray.DataArray or numpy.ndarray
        Boolean sample mask indicating which timepoints to keep (`True`) vs.
        interpolate (`False`). A DataArray must have a `time` dimension whose coordinates
        match those of `signals` within the default coordinate-comparison tolerance
        (`rtol=1e-5`, `atol=1e-8`); a NumPy array, or a DataArray without `time`
        coordinates, is assumed ordered like `signals` and takes its `time`
        coordinates, with a warning since alignment cannot be verified (see
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]).
    method : {"linear", "nearest", "zero", "slinear", "quadratic", "cubic", "quintic", \
            "polynomial", "pchip", "barycentric", "krogh", "akima", "makima"}, \
            default: "linear"
        Interpolation method, with the meaning and defaults it has in
        `xarray.DataArray.interp`; `"makima"` is not available for CuPy arrays.
        Common options:

        - `"nearest"`: Nearest-neighbor interpolation (fastest, least smooth).
        - `"linear"`: Linear interpolation (faster, less smooth).
        - `"cubic"`: Cubic spline interpolation (slower, smooth).

    **kwargs
        Additional keyword arguments passed to the SciPy interpolator, such as
        `fill_value` (NaN by default) or `order` for `method="polynomial"`.

    Returns
    -------
    xarray.DataArray
        Signals with interpolated values at censored positions. Same shape and
        coordinates as input.

    Raises
    ------
    ValueError
        If `signals` doesn't have a `time` dimension or `time` coordinates.
    TypeError
        If `sample_mask` is neither a DataArray nor a NumPy array.
    ValueError
        If `sample_mask` has wrong dtype, length, missing time dimension, or mismatched
        coordinates.
    ValueError
        If all samples are censored (cannot interpolate).
    ValueError
        If the `time` coordinates of `signals` are not strictly increasing.
    ValueError
        If `signals` is chunked along `time`.

    Warns
    -----
    UserWarning
        If all samples are marked as good (no interpolation needed).
    UserWarning
        If `sample_mask` has no `time` coordinates, since alignment cannot be verified.

    Notes
    -----
    - Kept samples (`sample_mask=True`) are unchanged; only censored samples
      (`sample_mask=False`) are replaced with interpolated values.
    - Dask-backed signals stay lazy; all voxels sampled at the same times are
      interpolated in one vectorized call per chunk.
    - Signals with pose-dependent `(time, pose)` `time` coordinates are interpolated
      pose by pose, each on its own timestamps, but using the same `sample_mask`.

    Examples
    --------
    Interpolate high-motion volumes before filtering:

    >>> import xarray as xr
    >>> import numpy as np
    >>> from confusius.signal import interpolate_samples, filter_butterworth, censor_samples
    >>> # Create signals with time coordinates.
    >>> signals = xr.DataArray(
    ...     np.random.randn(100, 50),
    ...     dims=["time", "space"],
    ...     coords={"time": np.arange(100) / 500}  # 500 Hz.
    ... )
    >>> # Mark high-motion frames (e.g., frames 10, 25, 60 are bad).
    >>> motion_outliers = np.array([10, 25, 60])
    >>> mask_values = np.ones(100, dtype=bool)
    >>> mask_values[motion_outliers] = False  # False = censor.
    >>> sample_mask = xr.DataArray(
    ...     mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    ... )

    Pre-scrubbing workflow (recommended):

    >>> # 1. Interpolate censored samples.
    >>> interpolated = interpolate_samples(signals, sample_mask, method="cubic")
    >>> # 2. Apply temporal filter to complete signal.
    >>> filtered = filter_butterworth(interpolated, high_cutoff=0.1)
    >>> # 3. Remove censored samples after filtering.
    >>> cleaned = censor_samples(filtered, sample_mask)

    Control boundary behavior:

    >>> # Extrapolate at boundaries instead of leaving them as NaN.
    >>> interpolated = interpolate_samples(signals, sample_mask, fill_value="extrapolate")
    >>> # Or explicitly keep NaN outside the kept range.
    >>> interpolated_nan = interpolate_samples(signals, sample_mask, fill_value=np.nan)
    """
    if "time" not in signals.dims:
        raise ValueError("signals must have a 'time' dimension.")

    if "time" not in signals.coords:
        raise ValueError(
            "signals must have 'time' coordinates to perform interpolation."
        )

    boolean_mask = _validate_sample_mask(signals, sample_mask)

    if not np.any(boolean_mask):
        raise ValueError("All samples are censored, cannot interpolate.")

    if np.all(boolean_mask):
        warnings.warn(
            "All samples are marked as good, so no interpolation was performed.",
            stacklevel=find_stack_level(),
        )
        return signals

    # The interpolators assume sorted timestamps and return NaN or wrong values
    # otherwise.
    validate_time_series(
        signals,
        "sample interpolation",
        require_unchunked_time=False,
        require_sorted_time=True,
    )

    if signals.chunksizes.get("time", (0,))[1:]:
        raise ValueError(
            "signals must not be chunked along 'time' to interpolate samples; rechunk "
            "with signals.chunk(time=-1)."
        )

    kept = signals.isel(time=boolean_mask)
    output_dtype = (
        signals.dtype
        if np.issubdtype(signals.dtype, np.floating)
        else np.result_type(signals.dtype, np.float64)
    )
    # Kept and target samples share the `time` dim but not its length, hence
    # exclude_dims. Pose-dependent `(time, pose)` timestamps are passed along with the
    # data, so that each pose is interpolated on its own timestamps.
    interpolated = xr.apply_ufunc(
        interpolate_timeseries,
        kept,
        kept.coords["time"].variable,
        signals.coords["time"].variable,
        input_core_dims=[["time"]] * 3,
        output_core_dims=[["time"]],
        exclude_dims={"time"},
        dask="parallelized",
        dask_gufunc_kwargs={"output_sizes": {"time": signals.sizes["time"]}},
        output_dtypes=[output_dtype],
        kwargs={"method": method, "fill_value": kwargs.pop("fill_value", "nan")}
        | kwargs,
    )
    return signals.copy(data=interpolated.transpose(*signals.dims).data)


def censor_samples(
    signals: xr.DataArray,
    sample_mask: xr.DataArray | np.ndarray,
) -> xr.DataArray:
    """Remove censored samples from signals.

    This function removes timepoints marked as censored (bad) from the signals. After
    censoring, the time series becomes irregular (non-uniform time steps). Be cautious
    with subsequent time-domain analyses that assume uniform sampling.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Array to censor. Must have a `time` dimension. Can be any shape, e.g.,
        extracted signals `(time, space)` or VoxelData array `(time, k, j, i)`.
    sample_mask : (time,) xarray.DataArray or numpy.ndarray
        Boolean sample mask indicating which timepoints to keep (`True`) vs.
        remove (`False`). A DataArray must have a `time` dimension whose coordinates
        match those of `signals` within the default coordinate-comparison tolerance
        (`rtol=1e-5`, `atol=1e-8`); a NumPy array, or a DataArray without `time`
        coordinates, is assumed ordered like `signals` and takes its `time`
        coordinates, with a warning since alignment cannot be verified (see
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]).

    Returns
    -------
    xarray.DataArray
        Signals with censored timepoints removed. Shape is `(n_kept, ...)` where
        `n_kept` is the number of `True` values in `sample_mask`. Time coordinates
        are subsetted to kept samples.

    Raises
    ------
    ValueError
        If `signals` doesn't have a `time` dimension or `time` coordinates.
    TypeError
        If `sample_mask` is neither a DataArray nor a NumPy array.
    ValueError
        If `sample_mask` has wrong dtype, length, missing time dimension, or mismatched
        coordinates.
    ValueError
        If all samples are censored (cannot interpolate).

    Warns
    -----
    UserWarning
        If all samples are kept (no censoring performed).
    UserWarning
        If `sample_mask` has no `time` coordinates, since alignment cannot be verified.

    Examples
    --------
    Remove high-motion volumes:

    >>> import xarray as xr
    >>> import numpy as np
    >>> from confusius.signal import censor_samples
    >>> # Create signals.
    >>> signals = xr.DataArray(
    ...     np.random.randn(100, 50),
    ...     dims=["time", "space"],
    ...     coords={"time": np.arange(100) / 500}
    ... )
    >>> # Mark frames to keep (False = remove).
    >>> mask_values = np.ones(100, dtype=bool)
    >>> mask_values[[10, 25, 60]] = False  # Remove these frames.
    >>> sample_mask = xr.DataArray(
    ...     mask_values, dims=["time"], coords={"time": signals.coords["time"]}
    ... )
    >>> # Remove censored samples.
    >>> censored = censor_samples(signals, sample_mask)
    >>> censored.sizes["time"]  # 97 timepoints (3 removed).
    97

    Complete pre-scrubbing workflow:

    >>> from confusius.signal import interpolate_samples, filter_butterworth
    >>> # 1. Interpolate censored samples.
    >>> interpolated = interpolate_samples(signals, sample_mask)
    >>> # 2. Apply temporal filter.
    >>> filtered = filter_butterworth(interpolated, high_cutoff=0.1)
    >>> # 3. Remove censored samples.
    >>> cleaned = censor_samples(filtered, sample_mask)
    """
    if "time" not in signals.dims:
        raise ValueError("signals must have a 'time' dimension.")

    boolean_mask = _validate_sample_mask(signals, sample_mask)

    if not np.any(boolean_mask):
        raise ValueError("All samples are censored, cannot remove all timepoints.")

    if np.all(boolean_mask):
        warnings.warn(
            "All samples are marked as good, so no censoring was performed.",
            stacklevel=find_stack_level(),
        )
        return signals

    result = signals.isel(time=boolean_mask)

    return result
