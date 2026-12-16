---
icon: lucide/move-3d
---

# The VoxelData Model

ConfUSIus represents all spatial data, from beamformed IQ and fUSI recordings to atlas
volumes, decomposition maps, and displacement fields, as **VoxelData arrays**. VoxelData
arrays are
[xarray.DataArray](https://docs.xarray.dev/en/stable/getting-started-guide/why-xarray.html#core-data-structures)
objects whose voxels are located in physical space by a voxel-to-world index. The model
is defined by the [VoxelData](https://confusius.tools/voxeldata/) package, which
ConfUSIus extends with fUSI-specific conventions for time, probe poses, and world units
(see VoxelData's [user
guide](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/) for the full
model). This page covers what ConfUSIus adds for fUSI data.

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
`(k, j, i)` so that NIfTI-style data maps onto NumPy without copying, and keeps them
last so that flattening them gives a `(samples, features)` matrix. For fUSI, this order
also puts the imaging plane, depth `j` by lateral `i`, last: tools that display the last
two axes, such as napari, show `(time, k, j, i)` data as correctly oriented `(j, i)`
slices with `time` and `k` sliders.

### Probe Poses

ConfUSIus reserves **`pose`** for probe positions[^pose]. A `pose` dimension is always a
[geometry
dimension](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#geometry-dimensions):
the array carries one affine per pose, shared by every time point and other leading
dimension. Unlike generic VoxelData, ConfUSIus infers the geometry dimension from the
name `pose`:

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

See the [Multi-Pose Imaging guide](multipose.md) for a full example.

### Time Metadata

ConfUSIus requires three attributes on a `time` coordinate, which generic VoxelData
does not:

| Attribute | Meaning |
|---|---|
| `units` | Physical unit of the `time` coordinate values (`"s"` is typical). |
| `volume_acquisition_reference` | Which point of the acquisition window each `time` value marks: `"start"`, `"center"`, or `"end"`. |
| `volume_acquisition_duration` | Duration to acquire the whole `(k, j, i)` grid, in the same units as `time`. |

### Creating and Validating VoxelData Arrays

Use [`create_voxeldata`][confusius.xarray.create_voxeldata] to build a VoxelData array
from raw arrays (NumPy, CuPy, etc.), and
[`validate_voxeldata`][confusius.validation.validate_voxeldata] to check that an array
you modified still satisfies the VoxelData model and the fUSI requirements above.

ConfUSIus functions call
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] on their
inputs. It restores voxel dimensions collapsed by [`.isel`][xarray.DataArray.isel],
fills in missing acquisition metadata, and validates the array.

## Temporal Conventions

A volume is acquired over a window of time, not at an instant, so a `time` value alone
doesn't say which point of that window it marks. `volume_acquisition_reference` says
which (`"start"`, `"center"`, or `"end"`), and `volume_acquisition_duration` gives the
window's length. With `time`, they give the exact acquisition window of every volume.

These attributes always describe the acquisition of the array's own `(k, j, i)` grid.
In [multi-pose data](multipose.md), where the poses of one volume are acquired one
after another, that grid covers one pose before consolidation and the whole sweep
after it.

### Unconsolidated Multi-Pose Data

While an array still has a `pose` dimension, `time` can depend on the pose, with dims
`(time, pose)`, and give each pose's own timestamps. Poses acquired simultaneously can
share a 1D `time` coordinate.

Here, the `(k, j, i)` grid is one pose, so `volume_acquisition_duration` and
`volume_acquisition_reference` describe one pose's acquisition window. To get 1D
timestamps, select a single `pose` first. Until then,
select along `time` by position with [`.isel`][xarray.DataArray.isel]:
[`.sel(time=...)`][xarray.DataArray.sel] raises on a pose-dependent `time`.

### Consolidated Multi-Pose Data

[`consolidate_poses`][confusius.multipose.consolidate_poses] merges `pose` into the
voxel dimension the poses were stepped along (`i`, `j`, or `k`, detected automatically),
so the result has no `pose` dimension left. This changes timing in two ways:

- `time` becomes a 1D coordinate again. The `(k, j, i)` grid now spans every pose, so
  `volume_acquisition_duration` and `volume_acquisition_reference` are recomputed for
  the full sweep, from the earliest pose's onset to the latest pose's offset.
- Each slice keeps its own timestamp in a new `slice_time` coordinate, with dims
  `(time, <sweep_dim>)`, or a single dimension when `time` is scalar or absent. It
  inherits the `volume_acquisition_duration` and `volume_acquisition_reference` of
  `time` before consolidation. `slice_time` requires the same three attributes as
  `time`, and [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata]
  fills in missing ones the same way, taking the default `volume_acquisition_duration`
  from the median gap between consecutive slices along `<sweep_dim>`.

[`validate_voxeldata`][confusius.validation.validate_voxeldata] checks that each slice's
`slice_time` falls within its volume's acquisition window, given by `time`,
`volume_acquisition_duration`, and `volume_acquisition_reference`. Consecutive volumes
may still overlap: `volume_acquisition_duration` can exceed the spacing between `time`
values, for example with sliding-window beamformed IQ processing.

### Slice Timing Correction

[`correct_slice_timings`][confusius.multipose.correct_slice_timings] resamples each
slice's or pose's time series onto the whole-array `time` coordinate. It reads
`slice_time` in consolidated data and the pose-dependent `time` in unconsolidated data.
See the [Multi-Pose Imaging guide](multipose.md#pose-consolidation) for a full example.

## Spatial Conventions

VoxelData places an array in four kinds of space: [array](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#array-space),
[voxel](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#voxel-space), [world](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#world-space), and
[reference](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#reference-spaces) spaces, defined in [VoxelData's
guide](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#spaces). This section covers how ConfUSIus loaders set the world and
reference spaces.

### World Space

World space is whatever space the voxel-to-world affine currently encodes. A freshly
loaded recording is typically expressed in scanner space: the space of the first
acquired probe pose, with origin at the probe surface and axes along lateral, depth,
and elevation. After resampling or registration, world space is the space that
operation targeted: an atlas template (e.g. Allen CCFv3), another recording's grid, or
any other space you choose.

Each loader sets the world coordinates in its own way when it attaches the
[`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex]:

- **EchoFrame**: Lateral and axial coordinates are read from the acquisition metadata
  file.
- **AUTC**: AUTC files carry no spacing metadata, so pass the spacing to
  [`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr]. The origin is
  optional and defaults to a probe-centered, surface-referenced position.
- **Iconeus SCAN**: Coordinates are derived from Iconeus' laboratory space, reordered
  and rotated by 90 degrees about the axial axis so typical coronal recordings have `z`
  elevation, `y` depth, and `x` lateral. The laboratory space's axial axis is flipped so
  that it is always positive and increases with depth.
- **NIfTI**: Coordinates are derived from the "best" affine in the file header, or from
  the one chosen by passing
  [`coordinate_affine`][confusius.io.load_nifti(coordinate_affine)] to
  [`cf.load`][confusius.io.load].

!!! tip "The "best" NIfTI affine"
    A NIfTI header can store two affines, a `qform` and an `sform`, each with an integer
    code that says whether the affine is valid (`code > 0`) and which space it points
    to.

    - `qform` can't contain shears and typically maps voxel space to scanner space.
    - `sform` can be any affine and typically maps voxel space to a "standard"
      reference space, such as a recording's world space or an atlas space.

    By default, ConfUSIus chooses [like
    NiBabel](https://nipy.org/nibabel/nifti_images.html#choosing-the-image-affine): the
    `sform` if `sform_code > 0`, otherwise the `qform` if `qform_code > 0`. If both
    codes are zero, ConfUSIus warns and builds a diagonal affine from the NIfTI `pixdim`
    field. Pass `coordinate_affine="sform"` or `"qform"` to choose one explicitly.

Arrays built with [`create_voxeldata`][confusius.xarray.create_voxeldata] use the
voxel-to-world affine you pass.

### World Units

fUSI recordings are usually in millimeters, the default of every ConfUSIus loader;
NIfTI files keep the unit declared in their header. Arrays in different [world
units](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#world-units)
cannot be combined: convert one with
[`.vd.convert_world_units`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
first.

### Reference Spaces

[Space
transforms](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#reference-spaces)
in [`.vd.transforms`][voxeldata.accessors.VoxelDataAccessor.transforms] map world
coordinates to other named spaces. Loaders store an identity entry for the space they
use as world space, so it stays reachable after you [switch world
spaces](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#switching-world-spaces),
plus the other spaces the file describes:

- **NIfTI**: The selected affine defines the world space, so its entry (`"sform"` or
  `"qform"`) is the identity. The other one is stored too, if valid.

    !!! note "Space transforms aren't NIfTI header affines"
        The header's `qform` and `sform` map voxels to world coordinates, while a
        space transform maps world coordinates to another space: with the `sform`
        selected, the `"qform"` entry is `qform @ inv(sform)`. Saving to NIfTI with
        [`cf.save`][confusius.io.save] does the reverse, composing the entries named
        by its [`qform`][confusius.io.save_nifti(qform)] and
        [`sform`][confusius.io.save_nifti(sform)] arguments with the voxel-to-world
        affine.

- **Iconeus SCAN**: The modified Iconeus laboratory space (see [World
  Space](#world-space)) is the world space, so its `"lab"` entry is the identity. A
  `"probe"` entry maps world coordinates to the first pose's probe space (`z`
  elevation, `y` depth, `x` lateral). If you pass
  [`bps_path`][confusius.io.load_scan(bps_path)] to [`cf.load`][confusius.io.load], a
  `"brain"` entry maps them to the Iconeus brain space defined by the BPS file.

To make one of these spaces the world space, use for example
[`data.vd.set_world_space("qform")`][voxeldata.accessors.VoxelDataAccessor.set_world_space].

[^pose]:
    As in robotics and computer vision, a pose is a position together with an
    orientation: here, where the probe is and how it is oriented. In multi-pose fUSI,
    typically the probe moves through several poses to cover a larger field of view; see
    the [Multi-Pose Imaging guide](multipose.md).
