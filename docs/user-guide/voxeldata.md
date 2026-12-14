---
icon: lucide/move-3d
---

# The VoxelData Model

ConfUSIus represents all spatial data, from beamformed IQ and fUSI recordings to atlas
volumes, decomposition maps, and displacement fields, as **VoxelData arrays**:
[xarray.DataArray](https://docs.xarray.dev/en/stable/getting-started-guide/why-xarray.html#core-data-structures)
objects whose voxels are located in physical space by a voxel-to-world index. The model
comes from the [VoxelData](https://confusius.tools/voxeldata/) package, whose
[user guide](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/) explains its dimensions, geometry, spaces, world units, and selection
by world coordinate. This page covers what ConfUSIus adds for fUSI data.

Importing ConfUSIus registers two accessors on every DataArray: VoxelData's **`.vd`**
for geometry, extraction, and reconstruction, and **`.fusi`** for fUSI-specific
operations.

## fUSI Data

### Dimensions

A VoxelData array has dimensions `(*nonspatial_dims, k, j, i)`: the voxel dimensions
are last, and other dimensions keep the order you give them. In fUSI data, dimensions
have these usual meanings:

| Dimension | Coordinate dtype | Optional | Typical axis meaning | Typical size |
|---|---|---|---|---|
| `...` | any | Yes | Components, regions, ... | Any  |
| `time` | float | Yes | Acquisition time | Thousands |
| `pose` | any unique labels | Yes | Probe poses | Tens |
| `k` | int | No | Elevation (stacking direction) | One to tens |
| `j` | int | No | Axial / depth | Tens to hundreds |
| `i` | int | No | Lateral | Tens to hundreds |

VoxelData [orders the voxel
dimensions](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#dimension-ordering)
`(k, j, i)` so that NIfTI-style data maps onto NumPy without copying, and keeps them last
so that flattening them gives a `(samples, features)` matrix. For fUSI, this order also
puts the imaging plane, depth `j` by lateral `i`, last: tools that display the last two
axes, such as napari, show `(time, k, j, i)` data as correctly oriented `(j, i)` slices
with `time` and `k` sliders. For coronal acquisitions, it also matches the
anterior–posterior, superior–inferior, left–right axes of
[BrainGlobe](https://brainglobe.info) atlases.

### Probe Poses

ConfUSIus reserves **`pose`** for probe positions. A `pose` dimension is always a
[geometry dimension](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#geometry-dimensions): the array carries one affine per pose,
shared by every time point and other leading dimension. Identical matrices are allowed,
but a single shared affine is rejected; use another dimension name for axes that are
not probe positions. Unlike generic VoxelData, ConfUSIus infers the geometry dimension
from the name `pose`:

```pycon
>>> import numpy as np
>>> import confusius as cf
>>> pose_affines = np.stack([np.diag([0.4, 0.05, 0.1, 1.0])] * 3)
>>> pose_affines[:, 0, 3] = [0.0, 0.4, 0.8]  # Each pose is shifted along z.
>>> multipose = cf.create_voxeldata(
...     np.zeros((3, 5, 1, 4, 6)),
...     dims=("pose", "time", "k", "j", "i"),
...     dt=0.6,
...     voxel_to_world=pose_affines,
... )
>>> multipose.vd.geometry_dims
('pose',)
```

Select a pose before selecting by world coordinate, and relabel poses with
`.vd.assign_geometry_coords(pose=[...])` rather than `.assign_coords()`. See the
[Multi-Pose Imaging guide](multipose.md) for a full example.

### Time Metadata

ConfUSIus requires three attributes on a `time` coordinate, which generic VoxelData
does not:

| Attribute | Meaning |
|---|---|
| `units` | Physical unit of the `time` coordinate values (`"s"` is typical). |
| `volume_acquisition_reference` | Which point of the acquisition window each `time` value marks: `"start"`, `"center"`, or `"end"`. |
| `volume_acquisition_duration` | Duration to acquire the whole `(k, j, i)` grid, in the same units as `time`. |

### Creating and Validating VoxelData Arrays

To build a VoxelData array from raw arrays (NumPy, CuPy, etc.), use
[`create_voxeldata`][confusius.xarray.create_voxeldata]. If you then modified a
VoxelData array and want to check that it still satisfies the VoxelData model and the
fUSI requirements above, use
[`validate_voxeldata`][confusius.validation.validate_voxeldata].

ConfUSIus consumers use
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] to restore voxel
dimensions collapsed by [`.isel`][xarray.DataArray.isel], fill in missing acquisition
metadata, and validate the array.

## Temporal Conventions

The `time` coordinate marks when each volume was acquired, in the units named by its
`units` attribute (seconds, typically). Because a volume is acquired over a nonzero
window rather than instantaneously, `time` alone doesn't say which point of that window
the value refers to—`volume_acquisition_reference` disambiguates this: `"start"`,
`"center"`, or `"end"` of the acquisition window. `volume_acquisition_duration` gives
the window's length, in the same units as `time`. Together, these three attributes let
downstream code (e.g. GLM HRF convolution) reconstruct the exact acquisition window of
every volume rather than treating `time` as an instantaneous sample.

The rest of this section covers how these definitions adapt for [multi-pose
data](multipose.md), where poses making up one volume are swept through sequentially
rather than acquired simultaneously.

### Unconsolidated Multi-Pose Data

While a VoxelData array still carries a `pose` dimension, `time` may be pose-dependent
with shape `(time, pose)` instead of the plain 1D coordinate above. `time` then
describes each pose's acquisition timestamp. Poses acquired simultaneously may share a
plain 1D `time` coordinate.

In this shape, `volume_acquisition_duration` and `volume_acquisition_reference` describe
**one pose's own `(k, j, i)` acquisition window**, not the time it takes to sweep
through every pose. Resolving a single real timestamp requires selecting a scalar `pose`
first, which reduces `time` back to the plain 1D case. Until then, select along `time`
by position with `.isel`: label-based `.sel(time=...)` raises on a pose-dependent
`time`.

### Consolidated Multi-Pose Data

[`consolidate_poses`][confusius.multipose.consolidate_poses] merges `pose` into the
sweep voxel dimension the poses were stepped along (`i`, `j`, or `k`, detected
automatically), so the result has no `pose` dimension left. Two things happen to
timing:

- `time` becomes an ordinary whole-array 1D coordinate again, but
  `volume_acquisition_duration`/`volume_acquisition_reference` are recomputed to
  describe the full sweep across every pose—from the earliest pose's onset to the
  latest pose's offset—rather than one pose's window.
- Each slice's own real timestamp survives separately as a new `slice_time` coordinate,
  with dims `(time, <sweep_dim>)` (or a single dim when `time` is scalar or absent),
  inheriting the pre-consolidation `time`'s `volume_acquisition_duration`/
  `volume_acquisition_reference`. `slice_time` requires the same three attributes as
  `time` and [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] fills in
  missing ones the same way, defaulting `volume_acquisition_duration` from the median
  consecutive gap between slices along `<sweep_dim>`.

[`validate_voxeldata`][confusius.validation.validate_voxeldata] checks that every
slice's `slice_time` falls within its own volume's acquisition window, as defined by
`time` and its `volume_acquisition_duration`/`volume_acquisition_reference`.

This doesn't forbid overlap between consecutive volumes:
`volume_acquisition_duration` may exceed the spacing between `time` values, for example
with sliding-window beamformed IQ processing. It only constrains a slice against its
own volume's window.

### Slice Timing Correction

[`correct_slice_timings`][confusius.multipose.correct_slice_timings] uses `slice_time`
(or an unconsolidated pose-dependent `time`) to resample each slice's or pose's time
series onto the shared, whole-array `time` reference—working on both unconsolidated and
consolidated data. See the [Multi-Pose Imaging guide](multipose.md#pose-consolidation)
for a full example.

## Spatial Conventions

VoxelData locates an array through [array, voxel, world, and reference
spaces](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#spaces). This section covers the spaces ConfUSIus
loaders use.

### World Space

World space is whatever space the voxel-to-world affine currently encodes. A freshly
loaded recording is typically expressed in scanner space: the space of the first
acquired probe pose, with origin at the probe surface and axes along lateral,
depth, and elevation. Once the data is resampled or registered, world space becomes
whatever space that operation targeted instead: an atlas template (e.g. Allen CCFv3),
another recording's grid, or any other space you choose.

World coordinates are set when attaching a
[`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex] to the DataArray.
Different loaders derive them in different ways:

- **EchoFrame**: Lateral and axial coordinates are read from the acquisition metadata
  file.
- **AUTC**: Spacing must be supplied explicitly to
  [`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr]—AUTC files carry
  no spacing metadata of their own. Origin is optional and defaults to a probe-centered,
  surface-referenced position when omitted.
- **Iconeus SCAN**: Coordinates are derived from Iconeus' laboratory space, reordered
  and rotated by 90 degrees about the axial axis so typical coronal recordings have `z`
  elevation, `y` depth, and `x` lateral. The laboratory space's axial axis is flipped so
  that it is always positive and increases with depth.
- **NIfTI**: Coordinates are derived from the "best" affine transformation found in the
  file header, or from whichever one [`load_nifti`][confusius.io.load_nifti]'s
  `coordinate_affine` argument selects explicitly.

!!! tip "The "best" NIfTI affine"
    NIfTI files can store two affine transforms in their header: `qform` and a
    `sform`, each with an associated integer code indicating whether the affine is
    valid (`code > 0`) and which space it points to.

    - `qform` cannot contain shears and is typically used to encode transforms from
      voxel space to scanner space. 
    - `sform` can be any arbitrary affine transformation and is typically used to encode
      transforms from voxel space to "standard" reference spaces, such as a recording's
      world space or an atlas space.

    By default, ConfUSIus follows the [same logic as
    NiBabel](https://nipy.org/nibabel/nifti_images.html#choosing-the-image-affine): if
    `sform_code > 0` the `sform` is used to define the world coordinates; otherwise, if
    `qform_code > 0` the `qform` is used. If both codes are zero a warning is emitted
    and coordinates fall back to a diagonal affine built from the NIfTI `pixdim` field.
    Pass `coordinate_affine="sform"`/`"qform"` to force one explicitly.

Hand-constructed DataArrays get whatever voxel-to-world affine the user provides via
[`create_voxeldata`][confusius.xarray.create_voxeldata].

### World Units

fUSI recordings are usually in millimeters, the default of every ConfUSIus loader;
NIfTI files keep the unit declared in their header. Arrays in different [world
units](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#world-units) cannot be combined: convert one with
[`.vd.convert_world_units`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
first.

### Reference Spaces

[Space transforms](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#reference-spaces)
relate an array's world space to other named spaces. Several loaders populate
`.vd.transforms` automatically:

- **NIfTI**: The world space is whichever affine (`sform` or `qform`) was selected; its
  own entry (`"sform"` or `"qform"`) is the identity. When the other one is also
  valid, it is stored under the other key, so the world space can be switched between
  the two. [`save_nifti`][confusius.io.save_nifti] can write any
  space transform in `.vd.transforms` back to the header via its `qform=`/`sform=`
  arguments, defaulting to `"qform"`/`"sform"` when not specified. It composes the
  stored transform with the current voxel-to-world affine at save time.
- **Iconeus SCAN**: [`load_scan`][confusius.io.load_scan] uses the modified Iconeus
  laboratory space (see [World Space](#world-space)) as world space, so its
  `"lab"` entry is the identity. A `"probe"` entry maps world
  coordinates to the first pose's probe space (`z` elevation, `y` depth, `x` lateral),
  so the world space can be switched to the probe and back. When `bps_path` is supplied,
  the `"brain"` entry maps world coordinates to the Iconeus brain space defined
  by the BPS file.

Registration transforms are handled separately from `.vd.transforms`.
[`register_volume`][confusius.registration.register_volume] returns the estimated
transform explicitly but does not store it in `.vd.transforms`.

To make one of these spaces the world space, for example to express a NIfTI recording
in its `qform` space, use `data.vd.set_world_space("qform")`; see [Switching World
Spaces](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#switching-world-spaces).
