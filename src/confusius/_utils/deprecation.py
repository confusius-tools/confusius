"""Helpers for deprecated APIs."""

import warnings

import xarray as xr

from confusius._utils.stack import find_stack_level


def warn_deprecated(old: str, new: str, *, removed_in: str) -> None:
    """Warn that `old` is deprecated in favour of `new`.

    `FutureWarning` is used rather than `DeprecationWarning` because Python hides the
    latter outside `__main__`, so end users would never see it.

    Parameters
    ----------
    old : str
        Deprecated API, as users call it.
    new : str
        Replacement API, as users should call it.
    removed_in : str
        ConfUSIus version that removes `old`.
    """
    warnings.warn(
        f"{old} is deprecated and will be removed in ConfUSIus {removed_in}. "
        f"Use {new} instead.",
        FutureWarning,
        stacklevel=find_stack_level(),
    )


def move_legacy_affines_attr(data: xr.DataArray) -> xr.DataArray:
    """Move space transforms from the legacy `attrs["affines"]` onto the VoxelData index.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array, possibly carrying `attrs["affines"]`.

    Returns
    -------
    xarray.DataArray
        `data` unchanged when it has no `attrs["affines"]`. Otherwise a copy with
        those transforms set on the index under their current names (`"world_to_lab"`
        becomes `"lab"`), except names the index already holds, and the attribute
        removed.

    Warns
    -----
    FutureWarning
        If `data` carries `attrs["affines"]`.
    """
    if "affines" not in data.attrs:
        return data
    warn_deprecated(
        'Storing space transforms in attrs["affines"]',
        ".vd.assign_transforms()",
        removed_in="0.12.0",
    )
    legacy = data.attrs["affines"]
    result = data.copy(deep=False)
    result.attrs = {k: v for k, v in data.attrs.items() if k != "affines"}
    for legacy_name, affine in legacy.items():
        name = legacy_name.removeprefix("world_to_")
        if name not in result.vd.transforms:
            result = result.vd.assign_transforms({name: affine})
    return result
