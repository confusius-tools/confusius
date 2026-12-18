"""Spatial smoothing functions for fUSI volumetric data."""

import warnings

import numpy as np
import xarray as xr

from confusius._dims import VOXEL_DIMS
from confusius._utils.backends import get_array_modules
from confusius.validation import canonicalize_voxeldata

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
"""FWM to Gaussian sigma conversion factor."""


def _gaussian_smooth(
    arr: np.ndarray, sigmas: list[float], ensure_finite: bool
) -> np.ndarray:
    """Apply a Gaussian filter to a NumPy or CuPy array.

    Parameters
    ----------
    arr : numpy.ndarray or cupy.ndarray
        Input array.
    sigmas : list of float
        Gaussian sigma in voxel units for each axis. Zero means no smoothing.
    ensure_finite : bool
        If True, replace non-finite values with zero before filtering.
    """
    _, xp_scipy = get_array_modules(arr)
    if ensure_finite:
        arr = arr.copy()
        arr[~np.isfinite(arr)] = 0.0
    return xp_scipy.ndimage.gaussian_filter(arr, sigma=sigmas)


def smooth_volume(
    data: xr.DataArray,
    fwhm: float | dict[str, float],
    ensure_finite: bool = False,
) -> xr.DataArray:
    """Smooth a DataArray spatially using a Gaussian kernel.

    FWHM values are specified in world units and converted to voxel-space sigma
    values using the world spacing of each voxel dimension (`.vd.spacing`). Only the native voxel dimensions
    `k`, `j`, and `i` are smoothed; other dimensions, such as `time` or `pose`, are
    never smoothed.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to smooth. Can have any number of dimensions,
        including a `time` dimension.

        !!! warning "Chunking along smoothed dimensions is not supported"
            Dimensions selected for smoothing must NOT be chunked. Chunk only along other
            dimensions, e.g. `data.chunk({"time": 10})` when smoothing spatial axes.

    fwhm : float or dict[str, float]
        Full width at half maximum of the Gaussian kernel in world unit. A scalar
        applies the same FWHM to `k`, `j`, and `i`. A dict maps voxel dimension
        names to per-dimension FWHM values, e.g. `{"k": 0.5, "j": 0.2, "i": 0.2}`;
        only the listed dimensions are smoothed. Dimensions of length 1 are left
        untouched.
    ensure_finite : bool, default: False
        Whether to replace non-finite values (`NaN`, `Inf`) with zero before filtering.
        This prevents `NaN`s from propagating to neighbouring voxels through the
        Gaussian kernel.

    Returns
    -------
    xarray.DataArray
        Smoothed data with the same shape, dimensions, coordinates, and attributes as
        the input.

    Raises
    ------
    TypeError
        If `data` is not an `xarray.DataArray`.
    ValueError
        If `fwhm` is a dict and any key is not one of `k`, `j`, `i`, if any
        smoothed dimension has irregular voxel labels (undefined spacing) or is
        chunked (for Dask-backed arrays), or if voxel spacing differs across
        geometry dimensions such as `pose`.

    Notes
    -----
    The Gaussian sigma in voxel units is computed as:

    $$
        \\sigma_{\\text{vox}} = \\frac{\\text{FWHM}}{
            2 \\sqrt{2 \\ln 2} \\cdot \\Delta}
    $$

    where $\\Delta$ is the world spacing of that voxel dimension (`.vd.spacing`), in
    the same world units as `fwhm`.

    Smoothing is applied via
    [`scipy.ndimage.gaussian_filter`][scipy.ndimage.gaussian_filter] with zero sigma for
    non-smoothed dimensions, making the operation separable and efficient.

    Examples
    --------
    Smooth isotropically with a 0.3 (world-unit) FWHM kernel:

    >>> import xarray as xr
    >>> import numpy as np
    >>> import confusius  # noqa: F401
    >>> from confusius.xarray import create_voxeldata
    >>> data = create_voxeldata(
    ...     np.random.randn(5, 10, 1, 20),
    ...     dims=("time", "k", "j", "i"),
    ...     dt=0.2,
    ...     spacing=(0.1, 0.1, 0.1),
    ... )
    >>> smoothed = smooth_volume(data, fwhm=0.3)

    Smooth with anisotropic kernels:

    >>> smoothed = smooth_volume(data, fwhm={"k": 0.5, "j": 0.2, "i": 0.2})

    Smooth only selected dimensions:

    >>> smoothed = smooth_volume(data, fwhm={"k": 0.3, "i": 0.3})

    Suppress NaN propagation when some voxels are masked:

    >>> smoothed = smooth_volume(data, fwhm=0.3, ensure_finite=True)
    """
    data = canonicalize_voxeldata(data)

    all_dims = [str(d) for d in data.dims]

    smooth_dims = list(fwhm) if isinstance(fwhm, dict) else list(VOXEL_DIMS)

    invalid = [d for d in smooth_dims if d not in VOXEL_DIMS]
    if invalid:
        raise ValueError(
            f"smooth_volume only smooths the voxel dimensions {VOXEL_DIMS}; got "
            f"{invalid}."
        )

    smooth_dims = [dim for dim in smooth_dims if data.sizes[dim] > 1]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        spacing = data.vd.spacing

    smooth_spacing: dict[str, float] = {}
    for dim in smooth_dims:
        s = spacing[dim]
        if s is None:
            raise ValueError(
                f"Dimension '{dim}' has non-uniform or undefined voxel spacing. "
                "Gaussian smoothing requires regularly sampled voxels. "
                "Check that its voxel labels are regularly spaced, or pass 'fwhm' as "
                "a dict to explicitly select only the dimensions to smooth, e.g. "
                f"fwhm={{'{dim}': value}} to include or omit '{dim}'."
            )
        smooth_spacing[dim] = s

    if hasattr(data.data, "chunks"):
        for dim in smooth_dims:
            axis = all_dims.index(dim)
            if len(data.data.chunks[axis]) > 1:
                raise ValueError(
                    f"Dimension '{dim}' is chunked, which would cause boundary "
                    "artifacts during Gaussian smoothing. Rechunk so that smoothed "
                    f"dimensions are not split: data.chunk({{'{dim}': -1}})."
                )

    # Non-smoothed dims get sigma=0 (identity, no filtering applied).
    sigmas = []
    for dim in all_dims:
        if dim in smooth_dims:
            fwhm_val = float(fwhm[dim]) if isinstance(fwhm, dict) else float(fwhm)
            sigma_vox = fwhm_val * _FWHM_TO_SIGMA / smooth_spacing[dim]
            sigmas.append(sigma_vox)
        else:
            sigmas.append(0.0)

    return xr.apply_ufunc(
        _gaussian_smooth,
        data,
        kwargs={"sigmas": sigmas, "ensure_finite": ensure_finite},
        dask="parallelized",
        output_dtypes=[data.dtype],
        keep_attrs=True,
    )
