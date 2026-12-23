"""Signal cleaning pipeline for fUSI time series."""

from typing import Literal

import numpy as np
import pandas as pd
import xarray as xr
from xarray.core.types import InterpOptions

from confusius._utils.backends import get_array_modules, move_to_host, to_numpy
from confusius._utils.filtering import make_cosine_drift_regressors
from confusius.multipose.timing import consolidate_time_coordinate
from confusius.signal.censor import censor_samples, interpolate_samples
from confusius.signal.confounds import regress_confounds
from confusius.signal.detrending import detrend as detrend_signals
from confusius.signal.filters import filter_butterworth
from confusius.signal.standardization import standardize
from confusius.validation import ensure_time_aligned, validate_time_series


def _interpolate_non_finite(data: xr.DataArray, *, name: str) -> xr.DataArray:
    """Interpolate non-finite values along time and fill boundaries.

    Parameters
    ----------
    data : (time, ...) xarray.DataArray
        Data to sanitize.
    name : str
        Name used in error messages.

    Returns
    -------
    xarray.DataArray
        Data with non-finite values replaced by time interpolation, with leading and
        trailing gaps filled from the nearest finite sample.

    Raises
    ------
    ValueError
        If any series remains entirely non-finite after interpolation.
    """
    finite = xr.apply_ufunc(np.isfinite, data, dask="allowed")
    if not bool(finite.any(dim="time").all().compute().item()):
        raise ValueError(
            f"{name} contains a series with no finite values along time, so "
            "ensure_finite=True cannot repair it."
        )

    # xarray fills gaps with numbagg or bottleneck, which only take host arrays, so
    # GPU data make a round trip through the host.
    repaired = move_to_host(data.where(finite))
    repaired = repaired.interpolate_na(dim="time", method="linear")
    repaired = repaired.ffill("time").bfill("time")

    xp, _ = get_array_modules(data.data)
    if xp is np:
        return repaired
    if hasattr(repaired.data, "map_blocks"):
        meta = xp.empty((0,) * repaired.ndim, dtype=repaired.dtype)
        return repaired.copy(data=repaired.data.map_blocks(xp.asarray, meta=meta))
    return repaired.copy(data=xp.asarray(repaired.data))


def _fill_interpolated_boundary_non_finite(
    signals: xr.DataArray, sample_mask: xr.DataArray
) -> xr.DataArray:
    """Fill boundary non-finite values from the nearest kept sample.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Interpolated signals.
    sample_mask : xarray.DataArray
        Boolean sample mask already validated by `interpolate_samples`.

    Returns
    -------
    xarray.DataArray
        Signals with any non-finite values left on censored boundaries replaced by the
        nearest kept sample.
    """
    boolean_mask = to_numpy(sample_mask.data)
    first_kept = int(np.argmax(boolean_mask))
    last_kept = len(boolean_mask) - int(np.argmax(boolean_mask[::-1])) - 1
    n_time = signals.sizes["time"]

    # Work without the `time` coordinate: a pose-dependent (time, pose) one can
    # neither sit on the (time,) boundary masks nor survive the broadcasting below.
    result = signals.drop_vars("time")
    finite = xr.apply_ufunc(np.isfinite, result, dask="allowed")
    # On the backend of the signals, since CuPy rejects NumPy operands.
    xp, _ = get_array_modules(signals.data)
    for boundary, kept in (
        (xp.arange(n_time) < first_kept, first_kept),
        (xp.arange(n_time) > last_kept, last_kept),
    ):
        if boundary.any():
            missing = xr.DataArray(boundary, dims=["time"]) & ~finite
            result = xr.where(missing, result.isel(time=kept), result)
    return result.assign_coords(time=signals.coords["time"])


def _append_cosine_drift_confounds(
    signals: xr.DataArray,
    confounds: xr.DataArray | None,
    *,
    low_cutoff: float,
    uniformity_tolerance: float = 1e-2,
) -> xr.DataArray:
    """Append cosine drift regressors to an existing confound matrix.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Signals defining the time grid.
    confounds : xarray.DataArray or None
        Existing confounds to augment. Can have shape `(time,)` or
        `(time, n_confounds)`. If not provided, only cosine drift regressors are
        returned.
    low_cutoff : float
        High-pass cutoff frequency in hertz.
    uniformity_tolerance : float, default: 1e-2
        Maximum allowed relative range of consecutive time intervals, defined as
        `(max_interval - min_interval) / median_interval`.

    Returns
    -------
    (time, confound) xarray.DataArray
        Confound matrix including cosine drift regressors.

    Raises
    ------
    ValueError
        If `signals` is not uniformly sampled within the specified tolerance or if
        `confounds` is not 1D or 2D.
    """
    _, time_spacing = validate_time_series(
        signals,
        "cosine filtering",
        require_unchunked_time=False,
        require_uniform_time=True,
        uniformity_tolerance=uniformity_tolerance,
    )

    regressors, names = make_cosine_drift_regressors(
        signals.sizes["time"],
        low_cutoff,
        time_spacing,
    )
    cosine_confounds = xr.DataArray(
        regressors,
        dims=["time", "confound"],
        coords={
            "time": consolidate_time_coordinate(signals.coords["time"]).variable,
            "confound": names,
        },
    ).reset_coords(drop=True)

    if confounds is None:
        return cosine_confounds

    if confounds.ndim == 1:
        existing_confounds = xr.DataArray(
            to_numpy(confounds.data)[:, None],
            dims=["time", "confound"],
            coords={
                "time": confounds.coords["time"],
                "confound": ["confound_0"],
            },
        ).reset_coords(drop=True)
    elif confounds.ndim == 2:
        existing_confounds = confounds.transpose("time", ...)
        if "confound" not in existing_confounds.dims:
            other_dim = next(dim for dim in existing_confounds.dims if dim != "time")
            existing_confounds = existing_confounds.rename({other_dim: "confound"})
        if "confound" not in existing_confounds.coords:
            existing_confounds = existing_confounds.assign_coords(
                confound=np.arange(existing_confounds.sizes["confound"])
            )
        existing_confounds = existing_confounds.reset_coords(drop=True)
    else:
        raise ValueError(f"confounds must be 1D or 2D, got {confounds.ndim}D")

    return xr.concat([existing_confounds, cosine_confounds], dim="confound")


def clean(
    signals: xr.DataArray,
    *,
    detrend_order: int | None = None,
    standardize_method: Literal["zscore", "psc"] | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    filter_method: Literal["butterworth", "cosine"] = "butterworth",
    filter_kwargs: dict | None = None,
    confounds: xr.DataArray | np.ndarray | pd.DataFrame | None = None,
    standardize_confounds: bool = True,
    ensure_finite: bool = False,
    sample_mask: xr.DataArray | np.ndarray | None = None,
    interpolate_method: InterpOptions = "linear",
    interpolate_kwargs: dict | None = None,
) -> xr.DataArray:
    """Clean signals with detrending, filtering, confound regression, and scrubbing.

    Cleaning steps are applied in the following order, according to recommendations by
    Lindquist _et al._ (2019):

    1. Interpolate censored samples (pre-scrubbing).
    2. Detrend.
    3. Temporal filtering (Butterworth or cosine high-pass).
    4. Censor samples.
    5. Regress confounds.
    6. Standardize.

    This function is inspired by `nilearn.signal.clean`.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Signals to clean. Must have a `time` dimension. Can be any shape, e.g.,
        extracted signals `(time, space)` or VoxelData array `(time, k, j, i)`.

        !!! warning "Chunking along time is not supported"
            The `time` dimension must NOT be chunked, except when using
            standardization or scrubbing only. Chunk only spatial dimensions:
            `data.chunk({'time': -1})`.

    detrend_order : int, optional
        Polynomial order for detrending:

        - `0`: Remove mean (constant detrending).
        - `1`: Remove linear trend using least squares regression (default).
        - `2+`: Remove polynomial trend of specified order.

        If not provided, no detrending is applied.
    standardize_method : {"zscore", "psc"}, optional
        Standardization method. If not provided, no standardization is applied.
    low_cutoff : float, optional
        Low cutoff frequency in Hz. Frequencies below this are attenuated (acts as
        high-pass filter). If not provided, no high-pass filtering is applied.
    high_cutoff : float, optional
        High cutoff frequency in Hz. Frequencies above this are attenuated (acts as
        low-pass filter). If not provided, no low-pass filtering is applied.
    filter_method : {"butterworth", "cosine"}, default: "butterworth"
        Filtering method used when `low_cutoff` or `high_cutoff` is provided.
        Butterworth filtering supports low-pass, high-pass, and band-pass filtering.
        Cosine filtering supports high-pass filtering only.
    filter_kwargs : dict, optional
        Extra keyword arguments passed to the selected filtering function. This means
        [`filter_butterworth`][confusius.signal.filter_butterworth] when
        `filter_method="butterworth"` and
        [`filter_cosine`][confusius.signal.filter_cosine] when `filter_method="cosine"`.
    confounds : (time, n_confounds) xarray.DataArray, numpy.ndarray, or \
            pandas.DataFrame, optional
        Confound regressors to remove. Can have shape `(time,)` for a single
        confound. When provided, confounds are detrended and filtered along with
        signals before regression. A DataArray must have a `time` dimension; a
        DataFrame must have a `time` column, its other numeric columns being the
        confounds; a NumPy array must have time along its first axis. `time`
        coordinates must match those of `signals` within the default
        coordinate-comparison tolerance (`rtol=1e-5`, `atol=1e-8`); an input without
        `time` coordinates is assumed ordered like `signals` and takes its `time`
        coordinates, with a warning since alignment cannot be verified (see
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]). If not
        provided, no confound regression is applied.
    standardize_confounds : bool, default: True
        Whether to z-score confounds before regression. If `False`, confounds are
        divided by their maximum absolute value for numerical stability without
        centering. When `filter_method="cosine"`, confounds are not z-scored because
        the cosine drift matrix includes a constant column.
    ensure_finite : bool, default: False
        Whether to repair non-finite values (`NaN`, `Inf`) in `signals` and
        `confounds` before cleaning by interpolating each series along `time` and
        filling boundary gaps from the nearest finite sample. If `False`, non-finite
        values are left unchanged.
    sample_mask : (time,) xarray.DataArray or numpy.ndarray, optional
        Boolean sample mask indicating which timepoints to keep (`True`) vs.
        remove (`False`). A DataArray must have a `time` dimension whose coordinates
        match those of `signals` within the default coordinate-comparison tolerance
        (`rtol=1e-5`, `atol=1e-8`); a NumPy array, or a DataArray without `time`
        coordinates, is assumed ordered like `signals` and takes its `time`
        coordinates, with a warning since alignment cannot be verified (see
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]). If not
        provided, no scrubbing is applied.
    interpolate_method : {"linear", "nearest", "zero", "slinear", "quadratic", \
            "cubic", "quintic", "polynomial", "pchip", "barycentric", "krogh", \
            "akima", "makima"}, default: "linear"
        Interpolation method passed to `confusius.signal.interpolate_samples` when using
        pre-scrubbing interpolation. Ignored if `sample_mask` is not provided or if no
        detrending or filtering is applied. Common options:

        - `"nearest"`: Nearest-neighbor interpolation (fastest, least smooth).
        - `"linear"`: Linear interpolation (faster, less smooth).
        - `"cubic"`: Cubic spline interpolation (slower, smooth).

        See `xarray.DataArray.interp` for all available methods.
    interpolate_kwargs : dict, optional
        Extra keyword arguments forwarded to
        `confusius.signal.interpolate_samples` during pre-scrubbing interpolation.
        Ignored if `sample_mask` is not provided or if no detrending or filtering is
        applied. Cannot contain `method`, which must be passed via
        `interpolate_method`.

    Returns
    -------
    xarray.DataArray
        Cleaned signals.

    Warns
    -----
    UserWarning
        If `confounds` or `sample_mask` has no `time` coordinates, since alignment
        with `signals` cannot be verified.
    UserWarning
        If `confounds` is given and `signals` has a `pose` dimension, since the same
        confounds are regressed from every pose.

    Notes
    -----
    Signals with pose-dependent `(time, pose)` `time` coordinates are cleaned pose by
    pose along `time`. `confounds` and `sample_mask` are per-volume quantities and
    align with the whole-volume time (see
    [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]), so the same
    confounds and mask apply to every pose.

    References
    ----------
    [^1]:
        Lindquist, Martin A., et al. “Modular Preprocessing Pipelines Can Reintroduce
        Artifacts into fMRI Data.” Human Brain Mapping, vol. 40, no. 8, June 2019, pp.
        2358–76. DOI.org (Crossref), <https://doi.org/10.1002/hbm.24528>.
    """
    validate_time_series(signals, operation_name="clean", require_unchunked_time=False)

    # The sample mask and the confounds are small and consumed on the host, where they
    # are moved once so that the steps below never mix them with GPU signals.
    if sample_mask is not None:
        sample_mask = move_to_host(
            ensure_time_aligned(
                signals, sample_mask, "sample_mask", ndim=1, allow_dataframe=False
            )
        )
    if confounds is not None:
        confounds = move_to_host(
            ensure_time_aligned(signals, confounds, "confounds", ndim=2)
        )

    if filter_kwargs is not None and not isinstance(filter_kwargs, dict):
        raise TypeError("filter_kwargs must be a dict or None")

    if filter_kwargs:
        if "low_cutoff" in filter_kwargs or "high_cutoff" in filter_kwargs:
            raise ValueError(
                "Pass low_cutoff/high_cutoff directly to clean, not in filter_kwargs."
            )
    else:
        filter_kwargs = {}

    if interpolate_kwargs is not None and not isinstance(interpolate_kwargs, dict):
        raise TypeError("interpolate_kwargs must be a dict or None")

    if interpolate_kwargs and "method" in interpolate_kwargs:
        raise ValueError(
            "Pass interpolate_method directly to clean, not in interpolate_kwargs."
        )

    interpolate_kwargs = {} if interpolate_kwargs is None else interpolate_kwargs.copy()

    do_filter = low_cutoff is not None or high_cutoff is not None
    if filter_method not in {"butterworth", "cosine"}:
        raise ValueError(
            f"filter_method must be 'butterworth' or 'cosine', got {filter_method}."
        )

    if filter_method == "cosine":
        if high_cutoff is not None:
            raise ValueError(
                "Cosine filtering only supports low_cutoff; pass high_cutoff only "
                "with filter_method='butterworth'."
            )
    else:
        filter_kwargs.update({"low_cutoff": low_cutoff, "high_cutoff": high_cutoff})

    if ensure_finite:
        signals = _interpolate_non_finite(signals, name="signals")
        if confounds is not None:
            confounds = _interpolate_non_finite(confounds, name="confounds")

    original_mean = signals.mean(dim="time") if standardize_method == "psc" else None

    # Pre-scrubbing interpolation is performed when scrubbing is requested and either
    # detrending or Butterworth filtering is applied. Cosine filtering is handled as
    # a regression step, so it follows Nilearn and censors without interpolation.
    if sample_mask is not None and (
        detrend_order is not None or (do_filter and filter_method == "butterworth")
    ):
        signals = interpolate_samples(
            signals,
            sample_mask=sample_mask,
            method=interpolate_method,
            **interpolate_kwargs,
        )
        signals = _fill_interpolated_boundary_non_finite(signals, sample_mask)
        if confounds is not None:
            confounds = interpolate_samples(
                confounds,
                sample_mask=sample_mask,
                method=interpolate_method,
                **interpolate_kwargs,
            )
            confounds = _fill_interpolated_boundary_non_finite(confounds, sample_mask)

    if detrend_order is not None:
        signals = detrend_signals(signals, order=detrend_order)
        if confounds is not None:
            confounds = detrend_signals(confounds, order=detrend_order)

    if do_filter:
        if filter_method == "butterworth":
            signals = filter_butterworth(signals, **filter_kwargs)
            if confounds is not None:
                confounds = filter_butterworth(confounds, **filter_kwargs)
        else:
            assert low_cutoff is not None
            confounds = _append_cosine_drift_confounds(
                signals,
                confounds,
                low_cutoff=low_cutoff,
                **filter_kwargs,
            )

    if sample_mask is not None:
        signals = censor_samples(signals, sample_mask=sample_mask)
        if confounds is not None:
            confounds = censor_samples(confounds, sample_mask=sample_mask)

    if confounds is not None:
        # Cosine filtering uses a constant drift regressor to match filter_cosine.
        # Z-scoring would zero that column and stop removing the mean.
        regress_standardized_confounds = (
            standardize_confounds and filter_method != "cosine"
        )
        signals = regress_confounds(
            signals,
            confounds,
            standardize_confounds=regress_standardized_confounds,
        )

    if standardize_method is None:
        return signals

    if standardize_method == "psc" and original_mean is not None:
        filtered_mean_check = (
            np.abs(signals.mean(dim="time")).mean() / np.abs(original_mean).mean()
            < 1e-1
        )
        if filtered_mean_check:
            return standardize(signals + original_mean, method="psc")

    return standardize(signals, method=standardize_method)
