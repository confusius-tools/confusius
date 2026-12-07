"""Named affine frame helpers shared across ConfUSIus modules."""

import xarray as xr


def use_named_affines_like(target: xr.DataArray, source: xr.DataArray) -> xr.DataArray:
    """Return `target` carrying the named affine frames of `source`.

    Reconstruction through `unmask` takes named frames from the mask, so a mask
    built without frames would strip those of the data it reconstructs. Both arrays
    must already be on the same physical grid.

    Parameters
    ----------
    target : xarray.DataArray
        Canonical VoxelData array, typically a mask, whose frames are replaced.
    source : xarray.DataArray
        VoxelData array providing the named frames.

    Returns
    -------
    xarray.DataArray
        `target` with the frames of `source`. Returned unchanged when `source` has
        geometry-dependent frames that `target`'s geometry dimensions cannot index.
    """
    frames = source.vd.affines
    if target.vd.geometry_dims != source.vd.geometry_dims and any(
        frame.ndim > 2 for frame in frames.values()
    ):
        return target
    return target.vd.set_voxel_to_world(
        target.vd.index.voxel_to_world,
        geometry_dims=target.vd.geometry_dims,
        named_affines=frames,
    )
