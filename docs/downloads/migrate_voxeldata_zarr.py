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

if len(sys.argv) != 2:
    sys.exit("Usage: python migrate_voxeldata_zarr.py store.zarr")
path = sys.argv[1]
consolidated = zarr.open_group(path, mode="r").metadata.consolidated_metadata
root = zarr.open_group(path, mode="r+", use_consolidated=False)
arrays = [array for _, array in root.arrays()]
migrated = set()

# Atlases kept one affine on the store and space transforms on each variable. Move both
# onto every spatial variable, where recordings keep them.
store = root.attrs.asdict()
if "voxel_to_world" in store:
    geometry = {key: store.pop(key) for key in list(store) if "voxel_to_world" in key}
    geometry.pop("voxel_to_world_geometry_dims", None)
    geometry["affines"] = geometry.pop("voxel_to_world_named_transforms", {})
    for array in arrays:
        geometry["affines"] |= array.attrs.asdict().get("affines", {})
    for array in arrays:
        if array.ndim >= 3:
            array.attrs.update(geometry)
            migrated.add(array.basename)
    root.attrs.put(store)

for array in arrays:
    attrs = array.attrs.asdict()
    if "voxel_to_world" not in attrs or "voxel_to_world_geometry_dims" in attrs:
        continue
    stacked = np.ndim(attrs["voxel_to_world"]) == 3
    attrs["voxel_to_world_geometry_dims"] = ["pose"] if stacked else []
    # Transform keys name their target space since v0.11: "world_to_lab" is now "lab",
    # unless the store already has a "lab" transform.
    affines = attrs.pop("affines", {})
    attrs["voxel_to_world_named_transforms"] = {
        name
        if name.removeprefix("world_to_") in affines
        else name.removeprefix("world_to_"): transform
        for name, transform in affines.items()
    }
    array.attrs.put(attrs)
    migrated.add(array.basename)

if not migrated:
    print(f"Nothing to migrate in {path}.")
    sys.exit()
if consolidated is not None:
    zarr.consolidate_metadata(path)
print(f"Migrated {', '.join(sorted(migrated))} in {path}.")
