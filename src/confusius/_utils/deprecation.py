"""Helpers for deprecated APIs."""

import warnings
from collections.abc import Mapping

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


def strip_legacy_transform_prefix(
    name: str, *, hint: str = "Use the new name instead."
) -> str:
    """Drop the `world_to_` prefix that space transform names had before 0.11.0.

    Parameters
    ----------
    name : str
        Space transform name, possibly in the former `world_to_<space>` form.
    hint : str, default: "Use the new name instead."
        Sentence telling users how to stop seeing the warning.

    Returns
    -------
    str
        `name` without its `world_to_` prefix.

    Warns
    -----
    FutureWarning
        If `name` starts with `world_to_`.
    """
    new_name = name.removeprefix("world_to_")
    if new_name != name:
        warnings.warn(
            f"Space transform names no longer start with 'world_to_' since "
            f"ConfUSIus 0.11.0, so {name!r} was renamed {new_name!r}. {hint} This "
            "renaming will be removed in ConfUSIus 0.12.0.",
            FutureWarning,
            stacklevel=find_stack_level(),
        )
    return new_name


def rename_legacy_transforms[T](
    transforms: Mapping[str, T], *, hint: str = "Use the new names instead."
) -> dict[str, T]:
    """Drop the pre-0.11.0 `world_to_` prefix from space transform names.

    Parameters
    ----------
    transforms : mapping[str, Any]
        Space transforms keyed by name.
    hint : str, default: "Use the new names instead."
        Sentence telling users how to stop seeing the warning.

    Returns
    -------
    dict[str, Any]
        `transforms` with every `world_to_<space>` name renamed `<space>`, except
        when `<space>` is also a key, so no transform is overwritten.

    Warns
    -----
    FutureWarning
        For each renamed transform.
    """
    return {
        name
        if name.removeprefix("world_to_") in transforms
        else strip_legacy_transform_prefix(name, hint=hint): value
        for name, value in transforms.items()
    }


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
    for name, affine in rename_legacy_transforms(legacy).items():
        if name not in result.vd.transforms:
            result = result.vd.assign_transforms({name: affine})
    return result
