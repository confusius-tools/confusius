---
icon: lucide/brackets
---

# Working with Xarray

VoxelData arrays, described in [The VoxelData Model](voxeldata.md), are
[Xarray](https://xarray.dev/) objects. If you haven't used Xarray before, this page is a
quick guide to the parts you need for ConfUSIus: its data structures, basic operations,
and the accessors through which ConfUSIus and VoxelData add their functions. The [Xarray
quick overview](https://docs.xarray.dev/en/stable/getting-started-guide/quick-overview.html)
covers the rest.

## Why Xarray?

A fUSI recording is typically a 4D array indexed by time and the voxel dimensions `k`,
`j`, and `i`, or 5D with a `pose` dimension when the probe moves between positions. As
a plain NumPy array, its axes are anonymous integers, and the world coordinates `z`,
`y`, and `x` must be tracked separately and kept in sync after every crop or average.

Xarray names the dimensions and attaches the coordinates to the array, while staying
[compatible](https://xarray.dev/#ecosystem) with the scientific Python ecosystem. You
reduce and select by name, and the coordinates stay with the data:

```python
mean_volume = pwd.mean("time")  # Rather than pwd.mean(axis=0).
band = pwd.sel(y=slice(3, 5))  # Depths between 3 and 5 mm.
band.y  # Coordinates of the selected depths only.
```

ConfUSIus has no array class of its own: its data stays in plain Xarray objects, which
other libraries accept as they are.

## DataArrays, Datasets, and DataTrees

Xarray has three data structures. ConfUSIus uses each following the
[VoxelData](voxeldata.md) model.

A **[DataArray][xarray.DataArray]** is a single array with dimensions, coordinates, and
attributes. Loading a recording with [`cf.load`][confusius.load], for example a power
Doppler file from the [Nunez-Elizalde 2022
dataset][confusius.datasets.fetch_nunez_elizalde_2022], gives a **VoxelData array**:

```pycon
>>> import confusius as cf
>>> pwd = cf.load("sub-CR022_ses-20201011_task-spontaneous_acq-slice03_pwd.nii.gz")
>>> pwd
<xarray.DataArray 'sub-CR022_ses-20201011_task-spontaneous_acq-slice03_pwd'
    (time: 751, k: 1, j: 114, i: 80)> Size: 27MB
dask.array<transpose, shape=(751, 1, 114, 80), dtype=float32, chunksize=(751, 1, 114, 80), chunktype=numpy.ndarray>
Coordinates:
  * time     (time) float64 6kB 10.61 10.91 11.21 11.51 ... 235.1 235.4 235.7
  * k        (k) int64 8B 0
  * j        (j) int64 912B 0 1 2 3 4 5 6 7 ... 106 107 108 109 110 111 112 113
  * i        (i) int64 640B 0 1 2 3 4 5 6 7 8 9 ... 71 72 73 74 75 76 77 78 79
  * z        (k, j, i) float64 73kB 1.0 1.0 1.0 1.0 1.0 ... 1.0 1.0 1.0 1.0 1.0
  * y        (k, j, i) float64 73kB 2.73 2.73 2.73 2.73 ... 8.19 8.19 8.19 8.19
  * x        (k, j, i) float64 73kB -3.95 -3.85 -3.75 -3.65 ... 3.75 3.85 3.95
Indexes:
  ┌ z        VoxelToWorldIndex
  │ y
  └ x
Attributes: (12/24)
    qform_code:                          1
    manufacturer:                        Verasonics
    manufacturers_model_name:            Vantage 128
    ...                                  ...
    compound_sampling_frequency:         500.0
    plane_wave_angles:                   [-10.0, -7.9, -5.8, -3.6999999999999...
    ProbeVoltage:                        25.0
```

From top to bottom:

- **Dimensions** `(time, k, j, i)`, with the voxel dimensions last; see
  [Dimensions](voxeldata.md#dimensions).
- **Data**: a [Dask](https://www.dask.org/) array, as ConfUSIus loaders read values
  only when you ask for them. [`.data`][xarray.DataArray.data] returns this underlying
  array, and [`.values`][xarray.DataArray.values] a NumPy array, reading the values
  from disk if needed. [`.compute()`][xarray.DataArray.compute] loads them but keeps a
  DataArray.
- **Coordinates**: timestamps in seconds, integer voxel labels `k`, `j`, and `i`, and
  world coordinates `z`, `y`, and `x` in millimeters. The
  [`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex] under `Indexes` computes the
  world coordinates from the voxel labels.
- **Attributes**: acquisition metadata. Most ConfUSIus functions keep them, and some
  need them, such as `transmit_frequency` for velocity estimation.

A **[Dataset][xarray.Dataset]** groups DataArrays that share dimensions and coordinates.
An atlas from
[`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] is a **VoxelData
dataset**: its `template`, `annotation`, and `hemispheres` variables share one voxel
grid. Select a variable, as in `atlas["template"]`, to get a VoxelData array.

A **[DataTree][xarray.DataTree]** nests Datasets in groups, which may use different
grids. A **VoxelData tree** keeps results on several grids together, such as registered
images and the transforms that produced them.

The VoxelData user guide explains [datasets and
trees](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#voxeldata-datasets-and-trees)
in more detail. Most ConfUSIus functions take DataArrays.

## Basic Operations

A DataArray mostly behaves like a NumPy array, and NumPy functions such as
`np.sqrt(pwd)` return a DataArray. The difference is that Xarray works with dimension
names instead of axis positions:

- Broadcasting matches dimensions by name, whatever their order. Adding a `(time,)`
  array to `pwd` adds one value per time point.
- Arithmetic between two arrays first aligns their coordinates. Two VoxelData arrays
  must cover the same voxels of the same grid: otherwise Xarray raises, and you need to
  crop or resample one of them first.
- `@` sums over every dimension the two arrays share, not over the last and first
  axes.
- Reductions and indexing take dimension names.

[`.isel`][xarray.DataArray.isel] indexes by integer position, and
[`.sel`][xarray.DataArray.sel] by coordinate value:

```python
mean_volume = pwd.mean("time")
first_50_volumes = pwd.isel(time=slice(0, 50))
band = pwd.sel(y=slice(3, 5))  # Depths 3-5 mm.
```

Selecting by world coordinate has a few rules of its own; see [Selecting by World
Coordinate](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#selecting-by-world-coordinate).
With a `pose` dimension, world coordinates and possibly `time` depend on the pose:
select a pose first, as in `multipose.sel(pose=0).sel(y=slice(3, 5))`. See
[Unconsolidated Multi-Pose Data](voxeldata.md#unconsolidated-multi-pose-data).

Scalar indexing such as `pwd.isel(k=0)` drops the `k` dimension but keeps its label as
a scalar coordinate.
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] restores it,
and ConfUSIus functions do so automatically. To keep the dimension, index with a list:
`pwd.isel(k=[0])`.

## Accessors

An **accessor** is Xarray's way of adding a namespace to every DataArray or Dataset,
such as [`.fusi`][confusius.xarray.FUSIAccessor], so that related functions are
reachable from the data itself. See [Extending
Xarray](https://docs.xarray.dev/en/stable/internals/extending-xarray.html). Importing
ConfUSIus registers three:

```python
import confusius as cf  # Makes .vd, .fusi, and .atlas available.
```

**[`.vd`][voxeldata.accessors.VoxelDataAccessor]** comes from VoxelData and works on any
VoxelData array:

| Topic | Methods |
|---|---|
| [Measuring a Grid](https://confusius.tools/voxeldata/latest/user-guide/geometry/#measuring-a-grid) | [`spacing`][voxeldata.accessors.VoxelDataAccessor.spacing], [`origin`][voxeldata.accessors.VoxelDataAccessor.origin], [`direction`][voxeldata.accessors.VoxelDataAccessor.direction], [`voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.voxel_to_world], [`bounding_box`][voxeldata.accessors.VoxelDataAccessor.bounding_box], [`geometry_center`][voxeldata.accessors.VoxelDataAccessor.geometry_center] |
| [Moving a Grid](https://confusius.tools/voxeldata/latest/user-guide/geometry/#moving-a-grid) | [`translate`][voxeldata.accessors.VoxelDataAccessor.translate], [`rotate`][voxeldata.accessors.VoxelDataAccessor.rotate], [`zoom`][voxeldata.accessors.VoxelDataAccessor.zoom], [`flip`][voxeldata.accessors.VoxelDataAccessor.flip], [`apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine], [`set_voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world] |
| [Reference Spaces](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#reference-spaces) | [`transforms`][voxeldata.accessors.VoxelDataAccessor.transforms], [`assign_transforms`][voxeldata.accessors.VoxelDataAccessor.assign_transforms], [`drop_transforms`][voxeldata.accessors.VoxelDataAccessor.drop_transforms], [`set_world_space`][voxeldata.accessors.VoxelDataAccessor.set_world_space], [`get_relative_transform`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform] |
| [Voxel Space](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#voxel-space) | [`reindex_voxels`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels], [`reindex_voxels_like`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like] |
| [World Units](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#world-units) | [`world_units`][voxeldata.accessors.VoxelDataAccessor.world_units], [`convert_world_units`][voxeldata.accessors.VoxelDataAccessor.convert_world_units] |
| [Geometry Dimensions](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#geometry-dimensions) | [`geometry_dims`][voxeldata.accessors.VoxelDataAccessor.geometry_dims], [`assign_geometry_coords`][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords] |
| [Time](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#time) | [`dt`][voxeldata.accessors.VoxelDataAccessor.dt] |
| [Signal Extraction](https://confusius.tools/voxeldata/latest/user-guide/extraction/) | [`extract_with_mask`][voxeldata.accessors.VoxelDataAccessor.extract_with_mask], [`extract_with_labels`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels], [`unmask`][voxeldata.accessors.VoxelDataAccessor.unmask] |

**[`.fusi`][confusius.xarray.FUSIAccessor]** holds the fUSI-specific operations:

| Topic | Accessor | Purpose |
|---|---|---|
| [Beamformed IQ](beamformed-iq.md) | [`.fusi.iq`][confusius.xarray.FUSIIQAccessor] | Process beamformed IQ into power Doppler, axial velocity, or B-mode. |
| [Visualization](visualization.md) | [`.fusi.plot`][confusius.xarray.FUSIPlotAccessor], [`.fusi.scale`][confusius.xarray.FUSIScaleAccessor] | napari, volume, contour, and carpet plots; decibel, log, and power scaling. |
| [Registration](registration.md) | [`.fusi.register`][confusius.xarray.FUSIRegistrationAccessor] | Motion correction and registration to a reference volume. |
| [Functional Connectivity](connectivity.md) | [`.fusi.connectivity`][confusius.xarray.FUSIConnectivityAccessor] | Seed-based functional connectivity maps. |
| [Input/Output](io.md#saving-data) | [`.fusi.save`][confusius.xarray.FUSIAccessor.save], [`.fusi.to_nifti`][confusius.xarray.FUSIAccessor.to_nifti] | Save to NIfTI or Zarr, or build an in-memory NIfTI image. |

**[`.atlas`][confusius.atlas.AtlasAccessor]** works on atlas datasets; see the [Atlases
guide](atlas.md).

Most accessor methods have a function counterpart in ConfUSIus or VoxelData, for
example
[`.fusi.register.volumewise()`][confusius.xarray.FUSIRegistrationAccessor.volumewise]
and [`register_volumewise`][confusius.registration.register_volumewise]. The exceptions
are properties such as [`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing],
which exist only on the accessor, and
[`.fusi.connectivity.seed_map()`][confusius.xarray.FUSIConnectivityAccessor.seed_map],
which wraps the [`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps] estimator.
Accessors are handy for quick exploration; functions can read more clearly in longer
pipelines.

## API Reference

For full parameter documentation, see the [Xarray Integration API
reference](../api/xarray.md).
