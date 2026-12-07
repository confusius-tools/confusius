"""Deprecated extraction functions, forwarding to `voxeldata.extract`.

They canonicalize their VoxelData inputs with
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] first, as they
did before the move to VoxelData, so missing acquisition metadata is still filled in.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

import voxeldata.extract

from confusius._utils.deprecation import warn_deprecated
from confusius.validation import canonicalize_voxeldata

if TYPE_CHECKING:
    import numpy as np
    import xarray as xr

__all__ = ["extract_with_labels", "extract_with_mask", "unmask"]


def extract_with_mask(data: xr.DataArray, mask: xr.DataArray) -> xr.DataArray:
    """Extract masked voxels. Deprecated: use `voxeldata.extract_with_mask`.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to extract from.
    mask : xarray.DataArray
        Binary VoxelData mask on `data`'s grid.

    Returns
    -------
    xarray.DataArray
        Masked voxels stacked along `space`.
    """
    warn_deprecated(
        "confusius.extract.extract_with_mask",
        "voxeldata.extract_with_mask",
        removed_in="0.12.0",
    )
    return voxeldata.extract.extract_with_mask(
        canonicalize_voxeldata(data),
        canonicalize_voxeldata(mask),
    )


def extract_with_labels(
    data: xr.DataArray,
    labels: xr.DataArray,
    reduction: Literal["mean", "sum", "median", "min", "max", "var", "std"] = "mean",
) -> xr.DataArray:
    """Reduce voxels per region. Deprecated: use `voxeldata.extract_with_labels`.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to extract from.
    labels : xarray.DataArray
        Integer VoxelData label map on `data`'s grid.
    reduction : {"mean", "sum", "median", "min", "max", "var", "std"}, default: "mean"
        Reduction applied over each region's voxels.

    Returns
    -------
    xarray.DataArray
        One signal per region along `region`.
    """
    warn_deprecated(
        "confusius.extract.extract_with_labels",
        "voxeldata.extract_with_labels",
        removed_in="0.12.0",
    )
    return voxeldata.extract.extract_with_labels(
        canonicalize_voxeldata(data),
        canonicalize_voxeldata(labels),
        reduction,
    )


def unmask(
    signals: np.ndarray | xr.DataArray,
    mask: xr.DataArray,
    new_dims: list[str] | None = None,
    new_dims_coords: dict[str, np.ndarray] | None = None,
    attrs: dict[str, Any] | None = None,
    fill_value: float = 0.0,
) -> xr.DataArray:
    """Put masked signals back on the voxel grid. Deprecated: use `voxeldata.unmask`.

    Parameters
    ----------
    signals : numpy.ndarray or xarray.DataArray
        Signals whose last dimension holds the masked voxels.
    mask : xarray.DataArray
        Binary VoxelData mask used for extraction.
    new_dims : list[str], optional
        Names of the leading dimensions of a NumPy `signals`.
    new_dims_coords : dict[str, numpy.ndarray], optional
        Coordinates for `new_dims`.
    attrs : dict, optional
        Attributes of the result.
    fill_value : float, default: 0.0
        Value of voxels outside the mask.

    Returns
    -------
    xarray.DataArray
        VoxelData array on `mask`'s grid.
    """
    warn_deprecated("confusius.extract.unmask", "voxeldata.unmask", removed_in="0.12.0")
    return voxeldata.extract.unmask(
        signals,
        canonicalize_voxeldata(mask),
        new_dims=new_dims,
        new_dims_coords=new_dims_coords,
        attrs=attrs,
        fill_value=fill_value,
    )
