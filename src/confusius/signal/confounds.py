"""Confound regression functions for signal preprocessing.

Portions of this file are derived from Nilearn, which is licensed under the BSD-3-Clause
License. See `NOTICE` file for details.
"""

import warnings
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import scipy.linalg
import xarray as xr
from sklearn.utils.extmath import randomized_svd

from confusius._utils.backends import get_array_modules, to_numpy
from confusius._utils.mask import validate_spatial_or_feature_mask
from confusius._utils.stack import find_stack_level
from confusius.multipose.timing import consolidate_time_coordinate
from confusius.signal._utils import remove_zero_variance_voxels
from confusius.signal.detrending import detrend as detrend_signals
from confusius.signal.standardization import standardize
from confusius.validation import ensure_time_aligned, validate_time_series

if TYPE_CHECKING:
    import dask.array as da


def _prepare_confounds_for_regression(
    confounds: np.ndarray,
    standardize_confounds: bool,
) -> np.ndarray:
    """Prepare confounds for regression.

    Parameters
    ----------
    confounds : numpy.ndarray
        Confound regressors, shape `(time, n_confounds)`.
    standardize_confounds : bool
        Whether to z-score confounds. If `False`, confounds are divided by their
        maximum absolute value without centering.

    Returns
    -------
    numpy.ndarray
        Prepared confound regressors. Standardized constant columns are returned as
        zeros; unstandardized columns are divided by their maximum absolute value.
    """
    if standardize_confounds:
        confounds = confounds - confounds.mean(axis=0)
        confound_scale = confounds.std(axis=0, ddof=1)
        confound_scale[confound_scale < np.finfo(np.float64).eps] = 1
        return confounds / confound_scale

    confound_scale = np.max(np.abs(confounds), axis=0)
    confound_scale[confound_scale == 0] = 1
    return confounds / confound_scale


def _compute_confound_basis(
    confounds: np.ndarray,
    standardize_confounds: bool = True,
) -> np.ndarray:
    """Compute an orthonormal basis of the confound space.

    Uses QR decomposition with column pivoting for numerical stability, and drops
    the directions of rank-deficient confounds.

    Parameters
    ----------
    confounds : numpy.ndarray
        Confound regressors, shape `(time, n_confounds)`.
    standardize_confounds : bool, default: True
        Whether to z-score confounds before regression. If `False`, confounds are
        divided by their maximum absolute value for numerical stability without
        centering.

    Returns
    -------
    (time, rank) numpy.ndarray
        Orthonormal basis of the confound space.

    Notes
    -----
    Based on nilearn.signal.clean implementation which follows
    Friston et al. (1994) for confound removal via projection onto
    the orthogonal of the signal space.
    """
    confounds = _prepare_confounds_for_regression(confounds, standardize_confounds)

    qr_result = scipy.linalg.qr(confounds, mode="economic", pivoting=True)
    Q, R, _ = cast(tuple[np.ndarray, np.ndarray, np.ndarray], qr_result)

    tol = np.finfo(np.float64).eps * 100.0
    rank = np.sum(np.abs(np.diag(R)) > tol)
    return Q[:, :rank]


def _regress_confounds_wrapper(
    data: npt.NDArray, axis: int, basis: np.ndarray
) -> npt.NDArray:
    """Project confounds out of signals, for `xarray.apply_ufunc`.

    Parameters
    ----------
    data : numpy.ndarray or cupy.ndarray
        Signals array of any shape.
    axis : int
        Axis along which to apply regression (should be time axis).
    basis : (time, rank) numpy.ndarray
        Orthonormal basis of the confound space, from `_compute_confound_basis`.

    Returns
    -------
    numpy.ndarray or cupy.ndarray
        Residuals after confound regression, same shape and array type as `data`.
    """
    xp, _ = get_array_modules(data)
    # The basis is small; it follows the data to the GPU when the data live there.
    Q = xp.asarray(basis)

    signals = xp.moveaxis(data, axis, 0)
    signals_2d = signals.reshape(signals.shape[0], -1)

    # Parentheses enforce the low-cost order: compute (rank, n_voxels) first,
    # then map back to (time, n_voxels), avoiding a large (time, time) product.
    residuals_2d = signals_2d - Q @ (Q.T @ signals_2d)

    return xp.moveaxis(residuals_2d.reshape(signals.shape), 0, axis)


def regress_confounds(
    signals: xr.DataArray,
    confounds: xr.DataArray | np.ndarray | pd.DataFrame,
    standardize_confounds: bool = True,
) -> xr.DataArray:
    """Remove confounds from signals via linear regression.

    This function performs confound regression by projecting the signals onto the
    orthogonal complement of the confound space. This removes variance in the signals
    that can be explained by the confounds.

    This function was adapted from `nilearn.signal.clean`.

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Signals to clean. Must have a `time` dimension. Can be any shape, e.g.,
        extracted signals `(time, space)` or VoxelData array `(time, k, j, i)`.

        !!! warning "Chunking along time is not supported"
            The `time` dimension must NOT be chunked. Chunk only spatial dimensions:
            `data.chunk({'time': -1})`.

    confounds : (time, n_confounds) xarray.DataArray, numpy.ndarray, or \
            pandas.DataFrame
        Confound regressors to remove. Can have shape `(time,)` for a single
        confound. A DataArray must have a `time` dimension; a
        DataFrame must have a `time` column, its other numeric columns being the
        confounds; a NumPy array must have time along its first axis. `time`
        coordinates must match those of `signals` within the default
        coordinate-comparison tolerance (`rtol=1e-5`, `atol=1e-8`); an input without
        `time` coordinates is assumed ordered like `signals` and takes its `time`
        coordinates, with a warning since alignment cannot be verified (see
        [`ensure_time_aligned`][confusius.validation.ensure_time_aligned]).
    standardize_confounds : bool, default: True
        Whether to z-score confounds before regression. If `False`, confounds are
        divided by their maximum absolute value for numerical stability without
        centering.

    Returns
    -------
    xarray.DataArray
        Residuals after confound regression, same shape and coordinates as input
        signals.

    Raises
    ------
    ValueError
        If `signals` does not have a `time` dimension, or if `confounds` have
        mismatched time dimension or invalid shape.
    TypeError
        If `confounds` is not a DataArray, NumPy array, or DataFrame.

    Warns
    -----
    UserWarning
        If `confounds` has no `time` coordinates, since alignment cannot be verified.
    UserWarning
        If `signals` has a `pose` dimension, since the same confounds are regressed
        from every pose.

    Notes
    -----
    - Uses QR decomposition with column pivoting for numerical stability.
    - Handles rank-deficient confound matrices (e.g., collinear confounds) by removing
      redundant columns.
    - Based on the projection method from Friston et al. (1994).

    References
    ----------
    [^1]:
        Friston, K. J., Holmes, A. P., Worsley, K. J., Poline, J. P., Frith, C. D., &
        Frackowiak, R. S. (1994). Statistical parametric maps in functional imaging: a
        general linear approach. Human brain mapping, 2(4), 189-210.

    Examples
    --------
    Remove motion parameters from extracted signals:

    >>> import xarray as xr
    >>> import numpy as np
    >>> from confusius.signal import regress_confounds
    >>> # Create signals (100 timepoints, 50 voxels)
    >>> signals = xr.DataArray(
    ...     np.random.randn(100, 50),
    ...     dims=["time", "space"],
    ...     coords={"time": np.arange(100) * 0.1}
    ... )
    >>> # Create motion confounds (6 motion parameters)
    >>> motion_params = xr.DataArray(
    ...     np.random.randn(100, 6),
    ...     dims=["time", "confound"],
    ...     coords={"time": signals.coords["time"]},
    ... )
    >>> # Remove motion effects
    >>> cleaned = regress_confounds(signals, motion_params)

    Works on 3D+t imaging data:

    >>> imaging_data = xr.DataArray(
    ...     np.random.randn(100, 10, 20, 30),
    ...     dims=["time", "k", "j", "i"]
    ... )
    >>> cleaned_imaging = regress_confounds(
    ...     imaging_data, motion_params
    ... )
    """
    time_axis, _ = validate_time_series(signals, "confound regression")

    # Confounds are small, and the QR decomposition of them runs on the host.
    confounds_array = to_numpy(
        ensure_time_aligned(signals, confounds, "confounds", ndim=2).data
    )
    if "pose" in signals.dims:
        warnings.warn(
            "signals have a 'pose' dimension: the same confounds are regressed from "
            "every pose. To use per-pose confounds, regress each pose separately.",
            stacklevel=find_stack_level(),
        )

    result = xr.apply_ufunc(
        _regress_confounds_wrapper,
        signals,
        kwargs={
            "axis": time_axis,
            "basis": _compute_confound_basis(confounds_array, standardize_confounds),
        },
        dask="parallelized",
        output_dtypes=[signals.dtype],
    )

    return result


def _compute_left_singular_vectors_via_eigh(
    values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the left singular vectors/values of `values` via a Gram-matrix eigh.

    Equivalent to `scipy.linalg.svd(values, full_matrices=False)`, but eigendecomposes
    whichever of `values @ values.T` or `values.T @ values` is smaller instead of the
    full SVD of `values` — cheaper here since CompCor's noise signals are usually far
    wider or taller than square (timepoints versus selected noise voxels), matching
    nilearn's CompCor implementation.

    Parameters
    ----------
    values : (n_time, n_voxels) numpy.ndarray
        Standardized noise signals.

    Returns
    -------
    U : (n_time, k) numpy.ndarray
        Left singular vectors, `k = min(n_time, n_voxels)`, ordered by
        descending singular value.
    s : (k,) numpy.ndarray
        Singular values, descending.
    """
    n_time, n_voxels = values.shape
    xp, _ = get_array_modules(values)
    # scipy.linalg.eigh skips NumPy's finiteness check; CuPy has no such option.
    eigh = (
        partial(scipy.linalg.eigh, check_finite=False) if xp is np else xp.linalg.eigh
    )

    if n_time <= n_voxels:
        eigvals, U = eigh(values @ values.T)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[order], 0.0, None)
        U = U[:, order]
    else:
        eigvals, V = eigh(values.T @ values)
        order = np.argsort(eigvals)[::-1]
        eigvals = np.clip(eigvals[order], 0.0, None)
        V = V[:, order]
        s = np.sqrt(eigvals)
        # u_i = X @ v_i / s_i; guard s_i == 0 (rank-deficient / zero-variance
        # directions) instead of dividing by zero.
        safe_s = np.where(s > 0, s, 1.0)
        U = np.where(s > 0, (values @ V) / safe_s, 0.0)
        return U, s

    return U, np.sqrt(eigvals)


_RANDOMIZED_SVD_SIZE_THRESHOLD = 500 * 500
"""Matrix size above which the randomized-SVD path is used, if `n_components` also
clears `_RANDOMIZED_SVD_COMPONENT_FRACTION`. Mirrors `sklearn.decomposition.PCA`'s
"randomized" solver heuristic.
"""

_RANDOMIZED_SVD_COMPONENT_FRACTION = 0.8
"""`n_components` must stay below this fraction of `min(values.shape)` for the
randomized-SVD path to apply — otherwise there's little work left to save.
"""


def _compute_top_left_singular_vectors(
    values: np.ndarray, n_components: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the top `n_components` left singular vectors/values of `values`.

    Uses `sklearn.utils.extmath.randomized_svd` above a size/`n_components`
    threshold: CompCor keeps only a handful of components (5-30) out of
    potentially thousands of timepoints/voxels, so targeting those directly is
    cheaper than `_compute_left_singular_vectors_via_eigh`'s full spectrum. Falls
    back to the exact eigendecomposition otherwise (validated against exact SVD in
    `tests/unit/test_signal/test_compcor.py`).

    Parameters
    ----------
    values : (n_time, n_voxels) numpy.ndarray
        Standardized noise signals.
    n_components : int
        Number of components to keep.

    Returns
    -------
    U : (n_time, n_components) numpy.ndarray
        Top left singular vectors, descending by singular value.
    s : (n_components,) numpy.ndarray
        Top singular values, descending.
    """
    min_dim = min(values.shape)

    if (
        # scikit-learn's randomized SVD only takes NumPy arrays.
        isinstance(values, np.ndarray)
        and values.size > _RANDOMIZED_SVD_SIZE_THRESHOLD
        and n_components < _RANDOMIZED_SVD_COMPONENT_FRACTION * min_dim
    ):
        U, s, _Vt = randomized_svd(values, n_components=n_components, random_state=0)
        return U, s

    U, s = _compute_left_singular_vectors_via_eigh(values)
    return U[:, :n_components], s[:n_components]


def _compute_top_left_singular_vectors_dask(
    values: "da.Array", n_components: int
) -> tuple["da.Array", "da.Array"]:
    """Return the top `n_components` left singular vectors/values of a dask array.

    Dask's randomized-SVD counterpart to `_compute_top_left_singular_vectors`, for
    the same reason and above the same threshold — `svd_compressed`'s
    `n_power_iter=4` matches `randomized_svd`'s default accuracy; `seed=0` keeps
    results reproducible. Falls back to a full (chunked) SVD otherwise.

    Parameters
    ----------
    values : (n_time, n_voxels) dask.array.Array
        Standardized noise signals.
    n_components : int
        Number of components to keep.

    Returns
    -------
    U : (n_time, n_components) dask.array.Array
        Top left singular vectors, descending by singular value.
    s : (n_components,) dask.array.Array
        Top singular values, descending.
    """
    import dask.array as da

    min_dim = min(values.shape)

    if (
        values.size > _RANDOMIZED_SVD_SIZE_THRESHOLD
        and n_components < _RANDOMIZED_SVD_COMPONENT_FRACTION * min_dim
    ):
        U, s, _V = da.linalg.svd_compressed(
            values, k=n_components, n_power_iter=4, seed=0
        )
        return U, s

    svd = cast(Callable[..., tuple["da.Array", "da.Array", "da.Array"]], da.linalg.svd)
    U, s, _Vt = svd(values)
    return U[:, :n_components], s[:n_components]


def _extract_compcor_components(
    noise_signals: xr.DataArray,
    n_components: int,
    do_detrend: bool,
) -> xr.DataArray:
    """Core CompCor extraction using PCA (SVD on standardized signals).

    Parameters
    ----------
    noise_signals : (time, space) xarray.DataArray
        Selected signals.
    n_components : int
        Number of components to extract.
    do_detrend : bool
        Whether to linearly detrend before PCA.

    Returns
    -------
    (time, component) xarray.DataArray
        Principal components (loadings) with:

        - `time` dimension with coordinates from input `noise_signals`
        - `component` dimension (0 to n_components-1)
        - `explained_variance_ratio` coordinate on `component` dimension

    Notes
    -----
    This function performs PCA by:

    1. Removing zero-variance voxels.
    2. Detrending (if requested).
    3. Standardizing (z-score) to give equal weight to each space.
    4. Computing the top `n_components` left singular vectors/values (see
       `_compute_top_left_singular_vectors`/`_compute_top_left_singular_vectors_dask`).
    5. Computing explained variance from the total variance in the data (the
       Frobenius norm identity `trace(X^T X) = sum(x_ij^2) = sum(s_i^2)`, read
       directly off the data since only the top singular values are kept) and the
       kept singular values.
    """
    noise_signals = remove_zero_variance_voxels(noise_signals)

    if do_detrend:
        noise_signals = detrend_signals(noise_signals, order=1)

    noise_signals = standardize(noise_signals, method="zscore")

    if hasattr(noise_signals.data, "chunks"):
        components, s = _compute_top_left_singular_vectors_dask(
            noise_signals.data, n_components
        )
        total_variance = (noise_signals.data**2).sum()
    else:
        components, s = _compute_top_left_singular_vectors(
            noise_signals.data, n_components
        )
        total_variance = float((noise_signals.data**2).sum())

    # Singular vectors have arbitrary signs, which LAPACK and cuSOLVER pick
    # differently. As scikit-learn's svd_flip, make each component's largest-magnitude
    # entry positive, so results agree across backends.
    # Only the first such entry sets the sign: summing all entries tied for the largest
    # magnitude cancelled out for components such as a square wave, zeroing them.
    xp, _ = get_array_modules(components)
    rows = xp.arange(components.shape[0])[:, None]
    peaks = (components * (rows == abs(components).argmax(axis=0))).sum(axis=0)
    # Not `sign`, which would zero a component whose peak is zero.
    components = components * (1 - 2 * (peaks < 0))
    # A coordinate, so it lives on the host whatever the backend of the components.
    explained_variance_ratio = to_numpy((s**2) / total_variance)

    result = xr.DataArray(
        components,
        dims=["time", "component"],
        coords={
            "time": noise_signals.coords["time"],
            "component": np.arange(n_components),
            "explained_variance_ratio": (["component"], explained_variance_ratio),
        },
    )

    return result


def compute_compcor_confounds(
    signals: xr.DataArray,
    noise_mask: xr.DataArray | None = None,
    variance_threshold: float | None = None,
    n_components: int = 5,
    detrend: bool = False,
    skipna: bool = False,
) -> xr.DataArray:
    """Extract noise components using the CompCor method.

    CompCor (Component-based Noise Correction) extracts principal components from
    noise regions (aCompCor) or high-variance voxels (tCompCor) to use as confound
    regressors [^1].

    Parameters
    ----------
    signals : (time, ...) xarray.DataArray
        Signals from which to extract components. Must have a `time` dimension.
        For extracted signals, shape is typically `(time, space)`. For a full
        VoxelData array, shape is typically `(time, k, j, i)`.

        !!! warning "Chunking along time is not supported"
            The `time` dimension must NOT be chunked. Chunk only spatial dimensions:
            `data.chunk({'time': -1})`.

    noise_mask : xarray.DataArray, optional
        Binary mask indicating voxels to consider. Must be on the same voxel grid
        as `signals` (excluding time). Can be combined
        with `variance_threshold` for hybrid selection.
    variance_threshold : float, optional
        Variance percentile threshold (0-1) for selecting high-variance voxels.
        For example, 0.02 selects the top 2% highest-variance voxels from the
        voxels selected by `noise_mask` (if provided) or all voxels. Can be
        combined with `noise_mask` for hybrid selection.
    n_components : int, default: 5
        Number of principal components to extract.
    detrend : bool, default: False
        Whether to linearly detrend the selected voxels before SVD. Can improve
        component quality by removing slow drifts.
    skipna : bool, default: False
        Whether to skip NaN values when computing variance quantiles for tCompCor. If
        `False`, uses fast quantile calculation. If `True`, uses slower NaN-aware
        quantile calculation. Set to `True` only if your data contains NaN values.

    Returns
    -------
    (time, component) xarray.DataArray
        Extracted CompCor components. Each column (component) is a principal component
        that can be used as a confound regressor. The DataArray includes:

        - `time` dimension with coordinates matching the input signals.
        - `component` dimension (0 to `n_components - 1`).
        - `explained_variance_ratio` coordinate on `component` dimension, containing
          the proportion of total variance explained by each component.

    Raises
    ------
    ValueError
        If `signals` does not have a `time` dimension.
    ValueError
        If mask doesn't have the right dtype or its dimensions/coordinates don't match
        signal spatial dimensions.
    ValueError
        If both `noise_mask` and `variance_threshold` are `None` (must specify at
        least one).
    ValueError
        If `variance_threshold` is not in range `(0, 1)`.
    ValueError
        If `n_components` is not positive.
    ValueError
        If no voxels are selected (empty mask or threshold too high).

    Notes
    -----
    - **aCompCor**: Specify only `noise_mask` to extract components from
      anatomically-defined noise regions (e.g., white matter, CSF). Useful when
      anatomical segmentation is available.
    - **tCompCor**: Specify only `variance_threshold` to extract components from
      high-variance voxels. Useful when no anatomical masks are available.
    - **Hybrid**: Specify both `noise_mask` and `variance_threshold` to extract
      components from high-variance voxels within a specific anatomical region
      (e.g., high-variance white matter voxels).

    References
    ----------
    [^1]:
        Behzadi, Yashar, et al. “A Component Based Noise Correction Method (CompCor) for
        BOLD and Perfusion Based fMRI.” NeuroImage, vol. 37, no. 1, Aug. 2007, pp.
        90–101. DOI.org (Crossref), <https://doi.org/10.1016/j.neuroimage.2007.04.042>.

    Examples
    --------
    Extract aCompCor components from white matter:

    >>> import xarray as xr
    >>> import numpy as np
    >>> from confusius.signal import compute_compcor_confounds, regress_confounds
    >>> signals = xr.DataArray(
    ...     np.random.randn(100, 50),
    ...     dims=["time", "space"],
    ...     coords={"time": np.arange(100) * 0.1}
    ... )
    >>> wm_mask = xr.DataArray(
    ...     np.zeros(50, dtype=bool),
    ...     dims=["space"]
    ... )
    >>> wm_mask.values[:10] = True
    >>> a_compcor = compute_compcor_confounds(
    ...     signals,
    ...     noise_mask=wm_mask,
    ...     n_components=5,
    ...     detrend=True
    ... )
    >>> a_compcor.shape
    (100, 5)

    Extract tCompCor from high-variance voxels:

    >>> t_compcor = compute_compcor_confounds(
    ...     signals,
    ...     variance_threshold=0.2,
    ...     n_components=5,
    ...     detrend=True
    ... )

    Hybrid mode - high-variance WM voxels only:

    >>> hybrid_compcor = compute_compcor_confounds(
    ...     signals,
    ...     noise_mask=wm_mask,
    ...     variance_threshold=0.5,
    ...     n_components=5
    ... )

    Combine different CompCor variants for cleaning:

    >>> all_compcor = xr.concat([a_compcor, t_compcor, hybrid_compcor], dim="component")
    >>> cleaned = regress_confounds(signals, all_compcor)
    """
    validate_time_series(signals, "CompCor computation")

    if noise_mask is None and variance_threshold is None:
        raise ValueError(
            "Must specify at least one of 'noise_mask' or 'variance_threshold'."
        )

    if n_components <= 0:
        raise ValueError(f"'n_components' must be positive, got {n_components}.")

    if signals.ndim == 2 and "space" in signals.dims:
        signals_flat = signals
        spatial_dims = ["space"]
    else:
        time_dim = "time"
        spatial_dims = [d for d in signals.dims if d != time_dim]
        signals_flat = signals.stack(space=spatial_dims)

        time_coord = signals.coords.get("time")
        if time_coord is not None and set(time_coord.dims) == {"time", "pose"}:
            # Folding `pose` into `space` above breaks the per-pose (time, pose)
            # `time` coordinate: stacking broadcasts it to (time, space), one
            # timestamp per voxel instead of one per timepoint. CompCor pools
            # voxels across poses into a single PCA, so replace it with one
            # consolidated whole-array time value per timepoint, using the same
            # reference/duration accounting as consolidate_poses.
            signals_flat = signals_flat.assign_coords(
                time=consolidate_time_coordinate(time_coord)
            )

    n_voxels = signals_flat.sizes["space"]

    selected_voxels = np.ones(n_voxels, dtype=bool)

    if noise_mask is not None:
        noise_mask = validate_spatial_or_feature_mask(
            signals, noise_mask, "noise_mask", require_exact_dims=True
        )
        noise_mask_flat = to_numpy(noise_mask.data).flatten()

        if noise_mask_flat.shape[0] != n_voxels:
            raise ValueError(
                f"Noise mask size ({noise_mask_flat.shape[0]}) does not match "
                f"signals spatial size ({n_voxels})."
            )

        selected_voxels = np.logical_and(selected_voxels, noise_mask_flat)

    if variance_threshold is not None:
        if not (0 < variance_threshold < 1):
            raise ValueError(
                f"'variance_threshold' must be in range (0, 1), got {variance_threshold}."
            )

        masked_signals = signals_flat.isel(space=selected_voxels)
        variances = masked_signals.var(dim="time")

        threshold_value = float(
            to_numpy(
                variances.quantile(
                    1 - variance_threshold, method="linear", skipna=skipna
                ).data
            )
        )

        high_var_mask = np.zeros(n_voxels, dtype=bool)
        high_var_mask[selected_voxels] = to_numpy(variances.data) >= threshold_value
        selected_voxels = high_var_mask

    n_selected = np.sum(selected_voxels)
    if n_selected == 0:
        raise ValueError(
            "No voxels selected for CompCor. Check your mask or variance_threshold."
        )

    if n_selected < n_components:
        raise ValueError(
            f"Number of selected voxels ({n_selected}) is less than "
            f"n_components ({n_components}). Reduce n_components or adjust selection."
        )

    signals_selected = signals_flat.isel(space=selected_voxels)

    result = _extract_compcor_components(signals_selected, n_components, detrend)

    return result
