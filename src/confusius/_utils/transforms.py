"""Space transform helpers shared across ConfUSIus modules."""

import xarray as xr


def use_transforms_like(target: xr.DataArray, source: xr.DataArray) -> xr.DataArray:
    """Return `target` carrying the space transforms of `source`.

    Reconstruction through `unmask` takes space transforms from the mask, so a mask
    built without space transforms would strip those of the data it reconstructs. Both arrays
    must already be on the same physical grid.

    Parameters
    ----------
    target : xarray.DataArray
        Canonical VoxelData array, typically a mask, whose space transforms are replaced.
    source : xarray.DataArray
        VoxelData array providing the space transforms.

    Returns
    -------
    xarray.DataArray
        `target` with the space transforms of `source`. Returned unchanged when `source` has
        geometry-dependent transforms that `target`'s geometry dimensions cannot index.
    """
    transforms = source.vd.transforms
    if target.vd.geometry_dims != source.vd.geometry_dims and any(
        transform.ndim > 2 for transform in transforms.values()
    ):
        return target
    return target.vd.set_voxel_to_world(
        target.vd.index.voxel_to_world,
        geometry_dims=target.vd.geometry_dims,
        transforms=transforms,
    )
