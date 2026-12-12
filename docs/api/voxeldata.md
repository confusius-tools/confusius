---
icon: lucide/move-3d
---

# VoxelData geometry (`.vd`)

Spatial geometry is implemented by the standalone
[`voxeldata`](https://github.com/confusius-tools/voxeldata) package, which ConfUSIus
installs. Use the flat `.vd` accessor, available on every DataArray once `confusius`
is imported. ConfUSIus does not re-export the module-level functions below: import
them from `voxeldata`.

```python
data.vd.voxel_to_world      # (4, 4) affine, or a stack for per-pose geometry.
data.vd.spacing             # {"k": ..., "j": ..., "i": ...}
moved = data.vd.translate([0.0, 0.0, 1.0])
```

See [The VoxelData Model](../user-guide/voxeldata.md) for the concepts, and
[Signal extraction](extract.md) for masks and label maps.

::: voxeldata.accessors.VoxelDataAccessor

The index behind the world coordinates `z`, `y`, and `x`, returned by `.vd.index`.
Most code never needs it: the accessor exposes its affine, units, geometry
dimensions, and space transforms.

::: voxeldata.geometry.VoxelToWorldIndex

The functions below are the module-level forms of the accessor methods.

::: voxeldata.affine.apply_affine

::: voxeldata.affine.apply_translation

::: voxeldata.affine.apply_rotation

::: voxeldata.affine.apply_zoom

::: voxeldata.affine.apply_flip

::: voxeldata.affine.get_bounding_box

::: voxeldata.affine.get_geometry_center

::: voxeldata.affine.get_relative_transform

::: voxeldata.affine.reindex_voxels

::: voxeldata.affine.reindex_voxels_like

::: voxeldata.geometry.get_array_origin

::: voxeldata.geometry.get_array_spacing

ConfUSIus functions use
[`validate_voxeldata`][confusius.validation.validate_voxeldata] and
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata], which add
fUSI acquisition checks such as time metadata and one affine per `pose`. The generic
versions below, also reached through `.vd.validate()` and `.vd.canonicalize()`, check
the data model only.

::: voxeldata.validation.validate_voxeldata

::: voxeldata.validation.canonicalize_voxeldata
