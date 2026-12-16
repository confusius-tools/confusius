"""Acquisition-aware validation layered on VoxelData's mask and label helpers."""

import xarray as xr
from voxeldata.masks import canonicalize_labels as canonicalize_generic_labels
from voxeldata.masks import canonicalize_mask as canonicalize_generic_mask
from voxeldata.masks import validate_labels as validate_generic_labels
from voxeldata.masks import validate_mask as validate_generic_mask

from confusius.validation.voxeldata import canonicalize_voxeldata, validate_voxeldata

__all__ = [
    "canonicalize_labels",
    "canonicalize_mask",
    "validate_labels",
    "validate_mask",
]


def validate_mask(
    mask: xr.DataArray,
    data: xr.DataArray,
    mask_name: str = "mask",
    require_exact_dims: bool = False,
) -> None:
    """Validate a mask against `data` and ConfUSIus's rules.

    Runs [`voxeldata.masks.validate_mask`][voxeldata.masks.validate_mask], then
    [`validate_voxeldata`][confusius.validation.validate_voxeldata] on `mask` and
    `data`.

    Parameters
    ----------
    mask : xarray.DataArray
        Canonical VoxelData mask with boolean or finite binary numeric values.
    data : xarray.DataArray
        Canonical reference VoxelData array.
    mask_name : str, default: "mask"
        Name of the mask parameter in errors.
    require_exact_dims : bool, default: False
        Whether to require all non-time dimensions in the same order as `data`.

    Raises
    ------
    TypeError
        If `mask` is not a boolean or binary numeric DataArray.
    ValueError
        If model, grid, dimensions, or acquisition metadata are invalid.
    """
    validate_generic_mask(mask, data, mask_name, require_exact_dims=require_exact_dims)
    validate_voxeldata(mask, allow_extra_dims=True)
    validate_voxeldata(data, allow_extra_dims=True)


def canonicalize_mask(
    mask: xr.DataArray,
    data: xr.DataArray,
    mask_name: str = "mask",
    require_exact_dims: bool = False,
    coerce_bool: bool = True,
) -> xr.DataArray:
    """Canonicalize a mask and validate it against `data` and ConfUSIus's rules.

    Runs [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] on
    `mask` and `data`, then
    [`voxeldata.masks.canonicalize_mask`][voxeldata.masks.canonicalize_mask].

    Parameters
    ----------
    mask : xarray.DataArray
        VoxelData mask with boolean or finite binary numeric values.
    data : xarray.DataArray
        Reference VoxelData array.
    mask_name : str, default: "mask"
        Name of the mask parameter in errors.
    require_exact_dims : bool, default: False
        Whether to require all non-time dimensions in the same order as `data`.
    coerce_bool : bool, default: True
        Whether to coerce validated numeric foreground values to booleans.

    Returns
    -------
    xarray.DataArray
        Canonical mask, optionally coerced to boolean dtype.

    Raises
    ------
    TypeError
        If `mask` is not a boolean or binary numeric DataArray.
    ValueError
        If model, grid, dimensions, or acquisition metadata are invalid.
    """
    mask = canonicalize_voxeldata(mask, allow_extra_dims=True)
    data = canonicalize_voxeldata(data, allow_extra_dims=True)
    return canonicalize_generic_mask(
        mask,
        data,
        mask_name,
        require_exact_dims=require_exact_dims,
        coerce_bool=coerce_bool,
    )


def validate_labels(
    labels: xr.DataArray,
    data: xr.DataArray,
    labels_name: str = "labels",
) -> None:
    """Validate a label map against `data` and ConfUSIus's rules.

    Runs [`voxeldata.masks.validate_labels`][voxeldata.masks.validate_labels], then
    [`validate_voxeldata`][confusius.validation.validate_voxeldata] on `labels` and
    `data`.

    Parameters
    ----------
    labels : xarray.DataArray
        Canonical integer VoxelData labels, optionally stacked along `mask`. They
        may also span nonspatial dimensions of `data`, such as `pose`.
    data : xarray.DataArray
        Canonical reference VoxelData array.
    labels_name : str, default: "labels"
        Name of the labels parameter in errors.

    Raises
    ------
    TypeError
        If labels are not an integer DataArray.
    ValueError
        If model, voxel grid, or acquisition metadata are invalid.
    """
    validate_generic_labels(labels, data, labels_name)
    validate_voxeldata(labels, allow_extra_dims=True)
    validate_voxeldata(data, allow_extra_dims=True)


def canonicalize_labels(
    labels: xr.DataArray,
    data: xr.DataArray,
    labels_name: str = "labels",
) -> xr.DataArray:
    """Canonicalize a label map and validate it against `data` and ConfUSIus's rules.

    Runs [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] on
    `labels` and `data`, then
    [`voxeldata.masks.canonicalize_labels`][voxeldata.masks.canonicalize_labels].

    Parameters
    ----------
    labels : xarray.DataArray
        Integer VoxelData labels, optionally stacked along `mask`. They may also
        span nonspatial dimensions of `data`, such as `pose`.
    data : xarray.DataArray
        Reference VoxelData array.
    labels_name : str, default: "labels"
        Name of the labels parameter in errors.

    Returns
    -------
    xarray.DataArray
        Canonical integer label array on the reference voxel grid.

    Raises
    ------
    TypeError
        If labels are not an integer DataArray.
    ValueError
        If model, voxel grid, or acquisition metadata are invalid.
    """
    labels = canonicalize_voxeldata(labels, allow_extra_dims=True)
    data = canonicalize_voxeldata(data, allow_extra_dims=True)
    return canonicalize_generic_labels(labels, data, labels_name)
