"""Space transform helpers shared across ConfUSIus modules."""

import numpy as np
import xarray as xr


def use_transforms_like(
    target: xr.DataArray,
    source: xr.DataArray,
    *,
    description: str = "The mask and the data",
) -> xr.DataArray:
    """Return `target` carrying its own space transforms and those of `source`.

    Reconstruction through `unmask` takes space transforms from the mask, so a mask
    built without space transforms would strip those of the data it reconstructs. Both
    arrays must already be on the same physical grid. As when VoxelData aligns arrays,
    the transforms are merged by union, and a space both arrays map to must have the
    same transform in each.

    Parameters
    ----------
    target : xarray.DataArray
        Canonical VoxelData array, typically a mask, that receives the space transforms.
    source : xarray.DataArray
        VoxelData array providing the space transforms.
    description : str, default: "The mask and the data"
        Subject of the error message raised on a clash.

    Returns
    -------
    xarray.DataArray
        `target` with the space transforms of both arrays. Returned unchanged when
        `source` has geometry-dependent transforms that `target`'s geometry dimensions
        cannot index.

    Raises
    ------
    ValueError
        If `target` and `source` have different transforms to the same space.
    """
    transforms = source.vd.transforms
    if target.vd.geometry_dims != source.vd.geometry_dims and any(
        transform.ndim > 2 for transform in transforms.values()
    ):
        return target
    target_transforms = target.vd.transforms
    clashes = sorted(
        name
        for name in target_transforms.keys() & transforms.keys()
        if target_transforms[name].shape != transforms[name].shape
        or not np.allclose(target_transforms[name], transforms[name])
    )
    if clashes:
        raise ValueError(
            f"{description} have different space transforms to {clashes}. Make "
            "them agree with .vd.assign_transforms(), or remove them with "
            ".vd.drop_transforms(), first."
        )
    return target.vd.assign_transforms(transforms)
