"""Upgrade a ConfUSIus Zarr store written before v0.11 to VoxelData metadata.

Usage: `python migrate_voxeldata_zarr.py store.zarr`. Works in place on recordings
and atlases, with the store closed. Only metadata changes; run it on a copy first if
the store is precious. Stores without `voxel_to_world` attributes, such as those
written before v0.7, are left untouched and need to be re-created instead.
"""

import sys
import warnings

import numpy as np
import zarr
from zarr.errors import ZarrUserWarning

# Atlas mesh folders and Zarr v3 consolidated metadata only trigger notices.
warnings.simplefilter("ignore", ZarrUserWarning)

path = sys.argv[1]
consolidated = zarr.open_group(path, mode="r").metadata.consolidated_metadata
root = zarr.open_group(path, mode="r+", use_consolidated=False)
arrays = [array for _, array in root.arrays()]

for node in (root, *arrays):
    attrs = node.attrs.asdict()
    if "voxel_to_world" not in attrs or "voxel_to_world_geometry_dims" in attrs:
        continue
    # Recordings kept named frames beside the affine; atlases, on each variable.
    frames = attrs.pop("affines", {})
    if node is root:
        for array in arrays:
            variable_attrs = array.attrs.asdict()
            frames |= variable_attrs.pop("affines", {})
            array.attrs.put(variable_attrs)
    stacked = np.ndim(attrs["voxel_to_world"]) == 3
    attrs["voxel_to_world_geometry_dims"] = ["pose"] if stacked else []
    attrs["voxel_to_world_named_affines"] = frames
    node.attrs.put(attrs)

if consolidated is not None:
    zarr.consolidate_metadata(path)
