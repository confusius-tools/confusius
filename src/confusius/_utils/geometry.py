"""Checks on VoxelData geometry shared across ConfUSIus modules."""

import xarray as xr
from voxeldata import VoxelToWorldIndex


def has_voxel_to_world_index(data: xr.DataArray) -> bool:
    """Return whether `data` carries a voxel-to-world index.

    Unlike validation, this never raises, so dual-input consumers can use it to tell
    VoxelData arrays from already-reduced signals tables.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray to inspect.

    Returns
    -------
    bool
        Whether `data` has a `VoxelToWorldIndex` on its world coordinates.
    """
    return isinstance(data.xindexes.get("z"), VoxelToWorldIndex)


def require_single_geometry(data: xr.DataArray, context: str) -> None:
    """Require `data` to have one voxel-to-world affine, not a stack.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.
    context : str
        Short description of the calling operation, used in the error message.

    Raises
    ------
    ValueError
        If `data` has geometry dimensions.
    """
    if data.vd.geometry_dims:
        raise ValueError(
            f"{context} requires a single geometry; select scalar values for "
            f"geometry dimensions {data.vd.geometry_dims!r} first."
        )
