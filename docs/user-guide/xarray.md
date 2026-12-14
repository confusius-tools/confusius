---
icon: lucide/brackets
---

# Working with Xarray

## Why Xarray?

A typical fUSI recording is a 4D array indexed by time and native voxel dimensions (`i`,
`j`, `k`). Some experimental paradigms acquire data at multiple probe poses, adding a
`pose` dimension and making the recording 5D. World coordinates corresponding to the
voxel dimensions are (`x`, `y`, `z`). Storing this as a plain NumPy array means losing
all of that structure: axes become anonymous integers, world coordinates must be tracked
separately, and keeping them in sync with the data after slicing or averaging is
error-prone. A custom wrapper class would address the labeling and coordinate tracking,
but at the cost of needing a complex reimplementation of many array operations and
losing access to the broader scientific Python ecosystem.

[Xarray](https://xarray.dev/) solves this by wrapping arrays with named dimensions and
world coordinates, while [maintaining compatibility](https://xarray.dev/#ecosystem)
with the Python scientific ecosystem. With Xarray, operations become self-documenting:

```python
# NumPy: what does axis 0 mean here?
mean_volume = pwd.mean(axis=0)

# Xarray: unambiguous.
mean_volume = pwd.mean("time")
```

Coordinates also carry metadata through transformations, so voxel sizes, timestamps, and
acquisition parameters travel with the data rather than being stored separately.

```python
# Select depths between 3 and 5 mm by world coordinate.
band = pwd.sel(y=slice(3, 5))

# Coordinates are updated automatically, no manual bookkeeping needed.
band.y
```

ConfUSIus leverages Xarray to provide a robust data model for fUSI recordings while
staying interoperable with other scientific Python libraries. Thus, ConfUSIus can add
fUSI-specific conventions and functionality without trapping the data in a
ConfUSIus-specific object.

## DataArrays and Datasets

Xarray has two core data structures: **DataArrays** and **Datasets**.

A **[DataArray][xarray.DataArray]** is a single array with its own dimensions,
coordinates, and attributes. You get a DataArray whenever you load a single fUSI
recording, for example a power Doppler NIfTI file from the [Nunez-Elizalde 2022
dataset][confusius.datasets.fetch_nunez_elizalde_2022] via
[`confusius.load`][confusius.load]. Such a DataArray follows **VoxelData**,
ConfUSIus's canonical model for any spatially referenced voxel array—see [The
VoxelData Model](voxeldata.md#the-voxeldata-model) for the full
definition:

```pycon
>>> import confusius as cf
>>>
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
    software_version:                    Alan Urban Technology & Consulting (...
    probe_manufacturer:                  Vermon
    probe_type:                          linear
    ...                                  ...
    task_description:                    Spontaneous activity without explici...
    depth:                               [0.0, 5.46016]
    UltrasoundTransmitFrequency:         15625000.0
    compound_sampling_frequency:         500.0
    plane_wave_angles:                   [-10.0, -7.9, -5.8, -3.6999999999999...
    ProbeVoltage:                        25.0
```

Reading the output from top to bottom, a DataArray has four components:

- **Dimensions** `(time, k, j, i)`: native voxel axes in the order they appear in the
  underlying array. `time` is the temporal axis; `i`, `j`, and `k` index the voxel grid.

    !!! question "Why `(time, k, j, i)` instead of `(i, j, k, time)`?"
        Neuroimaging formats such as NIfTI conventionally order axes `(x, y, z, time,
        ...)`, with the first axis varying fastest in storage. NumPy uses the opposite
        convention: its default memory layout has the last axis varying fastest.
        ConfUSIus therefore uses `(..., time, k, j, i)`, which maps NIfTI data naturally
        onto the memory layout used throughout the Python scientific ecosystem, often
        without copying or rearranging the data. In practice, this ordering is usually
        transparent because Xarray operations refer to dimensions by name rather than by
        position. See [The VoxelData
        Model](voxeldata.md#dimension-ordering) for the full
        explanation.

- **Data**: the underlying array. ConfUSIus loaders return
  [Dask](https://www.dask.org/)-backed data, meaning values are not loaded into memory
  until you explicitly request them (e.g., by calling `.compute()` or accessing
  `.values`).
- **Coordinates**: timestamps, integer voxel labels (`k`, `j`, `i`), and world
  positions, typically in seconds and millimeters. The world coordinates `z`, `y`, and
  `x` are derived from the voxel labels and the voxel-to-world geometry (via the
  [`VoxelToWorldIndex`][voxeldata.index.VoxelToWorldIndex] shown under `Indexes`) and
  enable slicing to work in physical units rather than array indices.
- **Attributes**: acquisition metadata as a flat key-value dictionary. Attributes are
  preserved through most ConfUSIus operations, and some are required for certain
  functions (for example, `transmit_frequency` is needed for velocity calculations).

A **[Dataset][xarray.Dataset]** is a dictionary-like container of multiple DataArrays
that share some dimensions and coordinates. It shows up when a source naturally groups
several co-registered variables together, rather than one array per file. An atlas is a
good example: loading one with
[`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] gives you a
Dataset with `template`, `annotation`, and `hemispheres` variables sharing the same
voxel grid and world coordinates:

```pycon
>>> atlas = cf.datasets.fetch_brainglobe_atlas("allen_mouse_100um")
>>> atlas
<xarray.Dataset> Size: 40MB
Dimensions:      (k: 132, j: 80, i: 114)
Coordinates:
  * k            (k) int64 1kB 0 1 2 3 4 5 6 7 ... 125 126 127 128 129 130 131
  * j            (j) int64 640B 0 1 2 3 4 5 6 7 8 ... 71 72 73 74 75 76 77 78 79
  * i            (i) int64 912B 0 1 2 3 4 5 6 7 ... 107 108 109 110 111 112 113
  * z            (k, j, i) float64 10MB 0.0 0.0 0.0 0.0 ... 13.1 13.1 13.1 13.1
  * y            (k, j, i) float64 10MB 0.0 0.0 0.0 0.0 0.0 ... 7.9 7.9 7.9 7.9
  * x            (k, j, i) float64 10MB 0.0 0.1 0.2 0.3 ... 11.0 11.1 11.2 11.3
Data variables:
    template     (k, j, i) float32 5MB dask.array<chunksize=(128, 80, 114), meta=np.ndarray>
    annotation   (k, j, i) int32 5MB dask.array<chunksize=(128, 80, 114), meta=np.ndarray>
    hemispheres  (k, j, i) int8 1MB dask.array<chunksize=(132, 80, 57), meta=np.ndarray>
Indexes:
  ┌ z        VoxelToWorldIndex
  │ y
  └ x
Attributes:
    name:           allen_mouse
    citation:       Wang et al 2020, https://doi.org/10.1016/j.cell.2020.04.007
    species:        Mus musculus
    orientation:    asr
    structures:     root (997)\n├── VS (73)\n│   ├── AQ (140)\n│   ├── V3 (12...
    world_to_base:  [[1. 0. 0. 0.]\n [0. 1. 0. 0.]\n [0. 0. 1. 0.]\n [0. 0. 0...
```

ConfUSIus mostly operates on DataArray objects. Datasets are a convenient way to group
several DataArrays together when they naturally belong together, as with the atlas
above—pull out a single variable (e.g. `atlas["template"]`) to get a DataArray back.

## Basic Operations

!!! question "New to Xarray?"
    If you are not yet familiar with Xarray, the [Xarray quick
    overview](https://docs.xarray.dev/en/stable/getting-started-guide/quick-overview.html)
    is the best place to start. Understanding indexing, selection, and broadcasting will
    make working with ConfUSIus much easier.

A DataArray behaves like a NumPy array in most respects. Arithmetic and broadcasting
work as usual, and thanks to NumPy's [array
protocol](https://numpy.org/doc/stable/reference/arrays.classes.html), NumPy functions
can be called directly on a DataArray and return a DataArray back:

```python
pwd_sqrt = np.sqrt(pwd)  # np.sqrt dispatches to Xarray, returns a DataArray.
```

The main difference is that reductions and indexing use dimension names instead of
axis positions:

```python
mean_volume = pwd.mean("time")  # reduction by name, not axis=0.
```

Indexing comes in two flavors: [`.isel`][xarray.DataArray.isel] indexes by integer
position, like plain NumPy indexing, while [`.sel`][xarray.DataArray.sel] indexes by
coordinate value:

```python
first_50_volumes = pwd.isel(time=slice(0, 50))  # first 50 volumes, by position.
band = pwd.sel(y=slice(3, 5))                   # depths 3-5 mm, by coordinate.
```

Selection by world coordinate follows a few rules of its own, such as when a value
must match a voxel center exactly; see [Selecting by world
coordinate](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#selecting-by-world-coordinate).

!!! warning "Multi-pose caveat"
    For recordings with a `pose` dimension, world coordinates are pose-dependent.
    Select a single pose before slicing in world space, in a separate call:

    ```python
    pose0 = multipose.sel(pose=0)      # First select the pose.
    band = pose0.sel(y=slice(3, 5))    # Then select in world space.
    ```

    Likewise, pose-dependent `time` coordinates must be reduced to a single pose before
    label-based time selection. `.sel(time=slice(...))` is not supported for
    pose-dependent time, use `.isel(time=slice(...))` instead or select a single pose
    first.

Scalar indexing (e.g. `.isel(k=0)`) drops the indexed dimension but keeps its voxel
label as a scalar coordinate. The world coordinates still cover the remaining voxels:

```python
slice_movie = pwd.isel(k=0)
slice_movie.dims
# ('time', 'j', 'i')

slice_movie.coords["k"].item()
# 0: the scalar voxel label

slice_movie.coords["z"].dims
# ('j', 'i')
```

The collapsed voxel dimension is not lost: `.vd` geometry methods and
[`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] restore it as
a singleton dimension (see [World Space](voxeldata.md#world-space)). To keep `k` as a
dimension from the start, index with a list instead: `pwd.isel(k=[0])`.

## Creating VoxelData arrays from Raw Arrays

Use [`create_voxeldata`][confusius.xarray.create_voxeldata] when you already
have a NumPy, Dask, or array-like object and want to create a VoxelData
array. This is useful when you have raw data from a custom acquisition system or a
non-standard file format. The function will attach VoxelData dimensions, coordinates,
and metadata. The constructor preserves leading dimension order and places `(k, j, i)`
last.

```python
import confusius as cf

recording = cf.create_voxeldata(
    raw_power,  # shape: (i, j, k, time)
    dims=("i", "j", "k", "time"),
    dt=0.6,  # seconds
    spacing=(0.4, 0.05, 0.1),  # k, j, i (elevation, depth, lateral), in mm.
    attrs={"description": "Power Doppler from my system"},
)
```

Single-slice recordings can be provided by omitting the relevant voxel dimension in the
`dims` argument. ConfUSIus will automatically add the missing singleton dimension and
its corresponding world coordinate. Note that you must still provide the spacing for
the missing dimension in `spacing`, since a fUSI slice still has a physical thickness
in the missing dimension.

```python
single_slice = cf.create_voxeldata(
    raw_power,  # shape: (i, j, time)
    dims=("i", "j", "time"),
    dt=0.6,
    spacing=(0.4, 0.05, 0.1),  # k, j, i (elevation, depth, lateral), in mm.
)
```

Acquisition metadata that describes the whole recording belongs in the DataArray
`attrs`. Coordinate metadata such as `units` is added automatically.

### Multi-Pose Data

Multi-pose data has a `pose` dimension and needs a stacked `(npose, 4, 4)`
`voxel_to_world`, with one affine per pose: `spacing` describes a single grid and is
rejected. Timestamps may be shared by all poses or pose-dependent, given either as a
2D `(time, pose)` time coordinate or as one `t0` per pose:

```python
multipose = cf.create_voxeldata(
    raw_power,
    dims=("i", "j", "k", "pose", "time"),
    dt=2.4,
    t0=[0.0, 0.6, 1.2, 1.8],
    voxel_to_world=pose_affines,
)
```

See [Probe Poses](voxeldata.md#probe-poses) for the resulting geometry
and the [Multi-Pose Data guide](multipose.md) for a full example.

### Beamformed IQ Data

For beamformed IQ data, use [`create_voxeldata`][confusius.xarray.create_voxeldata] the
same way and put IQ-specific metadata in `attrs`:

```python
iq = cf.create_voxeldata(
    raw_iq,  # shape: (time, j, i)
    dims=("time", "j", "i"),
    dt=1 / 500,
    spacing=(0.4, 0.05, 0.1),  # k, j, i (elevation, depth, lateral), in mm.
    attrs={
        "transmit_frequency": 15.625e6,
        "beamforming_sound_velocity": 1540.0,
    },
)
```

## Accessors

Most of the functions you have seen so far (`cf.load`, `create_voxeldata`, etc.)
are module-level, imported explicitly from `confusius`. An **accessor** is Xarray's
mechanism for attaching a custom namespace directly to a DataArray or Dataset instead,
so related functionality is reachable straight off the data—for example,
`pwd.fusi.scale.db()`. This also keeps the boundary between Xarray's own API and
library-specific functionality explicit; see [Xarray's guide to extending
Xarray](https://docs.xarray.dev/en/stable/internals/extending-xarray.html) for the
general mechanism.

Importing ConfUSIus registers three accessors:

```python
import confusius as cf  # Makes .vd, .fusi, and .atlas available.
```

**`.vd`** comes from the VoxelData package and works on any VoxelData array. It
covers geometry, extraction, and reconstruction:

| Accessor | Description |
|---|---|
| `.vd.spacing`, `.vd.origin`, `.vd.direction`, `.vd.voxel_to_world`, `.vd.bounding_box`, `.vd.geometry_center` | [Read the geometry](#reading-geometry) of the voxel grid. |
| `.vd.transforms`, `.vd.assign_transforms`, `.vd.drop_transforms`, `.vd.set_world_space`, `.vd.apply_affine`, `.vd.get_relative_transform` | Manage [reference spaces](#reference-spaces) and switch world space. |
| `.vd.translate`, `.vd.rotate`, `.vd.zoom`, `.vd.flip`, `.vd.set_voxel_to_world` | [Move the grid](#world-space-transforms-without-resampling) without resampling. |
| `.vd.reindex_voxels`, `.vd.reindex_voxels_like` | [Rebase voxel labels](#rebasing-voxel-coordinates-to-dense-positions). |
| `.vd.world_units`, `.vd.convert_world_units`, `.vd.geometry_dims`, `.vd.assign_geometry_coords` | [Units and geometry labels](#units-and-geometry-labels). |
| `.vd.extract_with_mask`, `.vd.extract_with_labels`, `.vd.unmask` | [Extraction](#extraction-with-vd) with masks and label maps, and reconstruction. |

**`.fusi`** holds the fUSI-specific operations:

| Accessor | Description |
|---|---|
| [`.fusi.iq`][confusius.xarray.FUSIIQAccessor] | Process beamformed IQ into power Doppler, axial velocity, or B-mode volumes. |
| [`.fusi.scale`][confusius.xarray.FUSIScaleAccessor] | Scaling transformations: decibel, log, and power scaling. |
| [`.fusi.register`][confusius.xarray.FUSIRegistrationAccessor] | Motion correction and registration to a reference volume. |
| [`.fusi.connectivity`][confusius.xarray.FUSIConnectivityAccessor] | Seed-based functional connectivity maps. |
| [`.fusi.plot`][confusius.xarray.FUSIPlotAccessor] | Visualization: napari, volume and composite plots, contours, statistical maps, and carpet plots. |
| [`.fusi.save`][confusius.xarray.FUSIAccessor.save] | Save data to file (NIfTI or Zarr), dispatching by extension. |
| [`.fusi.to_nifti`][confusius.xarray.FUSIAccessor.to_nifti] | Return an in-memory NiBabel NIfTI image and fUSI-BIDS metadata, with no file I/O. |

**`.atlas`** works on atlas Datasets such as those returned by
[`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] and is covered
in the [Atlases guide](atlas.md).

The `.fusi` sub-accessors offer the same functions as the ConfUSIus module-level API,
and the `.vd` methods the same functions as the `voxeldata` package, with a syntax
that allows quick operations directly on DataArray objects. They are designed for easy
exploration and quick analyses, while the module-level functions are available for
more complex workflows where you might prefer explicit function calls for readability.

## Geometry with `.vd`

The [`.vd`][voxeldata.accessors.VoxelDataAccessor] accessor inspects and changes the
geometry described in [The VoxelData Model](voxeldata.md#spatial-conventions). This
section shows the operations; the model page explains the concepts behind them.

### Reading Geometry

`.vd.spacing`, `.vd.origin`, and `.vd.direction` describe the voxel-to-world affine in
the form most imaging tools expect; see [Origin, Spacing,
Direction](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#origin-spacing-direction)
for how the three combine.

- [`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing] returns the step size
  along each voxel dimension as a dictionary in world units:

    ```pycon
    >>> pwd.vd.spacing
    {'k': 0.4000000059604645, 'j': 0.04831999912858009, 'i': 0.10000000149011612}
    ```

    The trailing digits come from the single-precision values stored in the NIfTI
    header. Spacing is derived from the affine and the voxel labels, even for singleton
    voxel axes; an axis with irregular voxel labels returns `None`.

- [`.vd.origin`][voxeldata.accessors.VoxelDataAccessor.origin] returns the world
  position of the first sampled voxel as a dictionary:

    ```pycon
    >>> pwd.vd.origin
    {'z': 1.0, 'y': 2.7300798892974854, 'x': -3.950000047683716}
    ```

- [`.vd.direction`][voxeldata.accessors.VoxelDataAccessor.direction] returns the
  `(3, 3)` world-space direction matrix of the voxel axes:

    ```pycon
    >>> pwd.vd.direction
    array([[1., 0., 0.],
           [0., 1., 0.],
           [0., 0., 1.]])
    ```

    This is the identity for axis-aligned data (the common case).

For multi-pose data, select a scalar pose before reading the origin or the direction.

[`.vd.voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.voxel_to_world] returns
the same geometry as a `(4, 4)` matrix—use whichever form suits the task: the matrix
for composing with other affines, the decomposed form for sanity-checking or
constructing SimpleITK/ITK images.
[`.vd.bounding_box`][voxeldata.accessors.VoxelDataAccessor.bounding_box] gives the
extent of the data in world space, enclosing the full extent of every voxel (half a
voxel beyond the outermost voxel centers), and `.vd.geometry_center` its midpoint.
Both return world-axis dictionaries in world units and enclose all grids for multi-pose
data; select a pose first for grid-specific results.

```python
voxel_to_world = pwd.vd.voxel_to_world  # (4, 4) array.
bbox = pwd.vd.bounding_box
xmin, xmax = bbox["x"]
center = pwd.vd.geometry_center
```

Time sampling is read with `.vd.dt`. It returns `None` for irregular sampling or
fewer than two timestamps, and never substitutes the acquisition duration. The
example recording is such a case: its time steps vary between 0.300 and 0.387 s, so
`pwd.vd.dt` is `None`. For a pose-dependent `time`, select a pose first.

### Reference spaces

Space transforms mapping the world space to [reference
spaces](voxeldata.md#reference-spaces) are read from `.vd.transforms` and managed with
[`assign_transforms`][voxeldata.accessors.VoxelDataAccessor.assign_transforms] and
[`drop_transforms`][voxeldata.accessors.VoxelDataAccessor.drop_transforms].
[`set_world_space`][voxeldata.accessors.VoxelDataAccessor.set_world_space] makes a stored space [the world
space](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#switching-world-spaces),
and [`apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine] moves the grid by any `(4, 4)` world-space
affine:

```python
list(pwd.vd.transforms)
# ['qform']

# The "qform" reference space becomes the world space.
in_qform = pwd.vd.set_world_space("qform")

# Move the grid by an arbitrary (4, 4) world-space affine.
shifted = pwd.vd.apply_affine(my_affine)

# Add a space of your own.
pwd = pwd.vd.assign_transforms(lab=world_to_lab)
```

To compute the affine relating two DataArrays' world spaces through a space they both
carry (e.g. a shared `"lab"` from two poses of the same acquisition), use
[`get_relative_transform`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform]:

```python
moving_to_fixed = moving.vd.get_relative_transform(fixed, via="lab")
```

It raises `KeyError` when either array lacks the frame and `ValueError` when their
[world units](voxeldata.md#world-units) differ.

### World-space transforms without resampling

`.vd` can move the grid in world space without touching the samples:

```python
shifted = pwd.vd.translate((0, 0, 1.5))
rotated = pwd.vd.rotate((30, 20, 10), "zyx")
zoomed = pwd.vd.zoom((1, 2, 2))
flipped = pwd.vd.flip("x")
```

Only geometry changes: samples, voxel labels, and lazy signal data are untouched.
Space transforms are re-expressed in the new world space. Rotation, zoom, and flip
use the center of the box enclosing all grids by default. Pass `center="origin"`
for the first sampled voxel (select geometry dimensions first), an explicit
world `(z, y, x)` point, or an axis-keyed mapping such as `.vd.origin` or
`.vd.geometry_center`. Rotations follow the right-hand rule in ordered world
`(z, y, x)` coordinates; axis names apply left to right about fixed world axes.
Use `degrees=False` for radians. Translations and pivots use world units.

These operations return a new array unless `inplace=True`, which requires all voxel
dimensions to be present. See the [Transforms 101
example](../examples/_built/io/transforms_101.md) for geometric intuition.

To replace a DataArray's voxel-to-world geometry outright (e.g. after computing a new
affine by hand), use
[`set_voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world]. It
drops the space transforms, with a warning, unless they are passed again through
`transforms`:

```python
pwd = pwd.vd.set_voxel_to_world(new_voxel_to_world)
```

### Rebasing voxel coordinates to dense positions

Cropping or striding a DataArray doesn't renumber its `k`/`j`/`i` coordinates—slicing
`i=slice(3, 6)` keeps the labels `[3, 4, 5]`, not `[0, 1, 2]`:

```pycon
>>> cropped = pwd.isel(i=slice(3, 6))
>>> cropped.coords["i"].values
array([3, 4, 5])
>>> cropped.coords["x"].isel(k=0, j=0).values
array([-3.65000004, -3.55000004, -3.45000004])
```

That's correct as long as you keep indexing by *label*. But tools that assume dense,
zero-based voxel indices (ITK, nilearn, ...) read array *position* 0 as voxel 0—which
would silently place this cropped array at the wrong spot in world space.
[`reindex_voxels`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels] relabels `k`/`j`/`i`
back to `0, 1, ..., dim - 1` and adjusts the affine to compensate, so the world
coordinates stay exactly the same:

```pycon
>>> dense = cropped.vd.reindex_voxels()
>>> dense.coords["i"].values
array([0, 1, 2])
>>> dense.coords["x"].isel(k=0, j=0).values  # unchanged
array([-3.65000004, -3.55000004, -3.45000004])
```

The reverse problem shows up when two DataArrays occupy the exact same world grid but
carry different voxel labels—for example one was cropped from a larger array and the
other was freshly built with dense labels. Since `.sel()`, arithmetic, and
[`xarray.align`][xarray.align] all match by coordinate *label*, combining two such
arrays raises despite them describing the same physical space.
[`reindex_voxels_like`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like] first
verifies the two DataArrays already occupy the same world grid, then relabels one
DataArray's voxel coordinates and affine to match the other's:

```python
aligned = data.vd.reindex_voxels_like(reference)
```

### Units and geometry labels

Arrays in different [world units](voxeldata.md#world-units) cannot be combined.
[`convert_world_units`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
converts one of them, rescaling its affine and space transforms:

```python
pwd_um = pwd.vd.convert_world_units("um")
pwd_um.vd.spacing
# {'k': 400.0000059604645, 'j': 48.31999912858009, 'i': 100.00000149011612}
```

The labels of a [geometry dimension](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#geometry-dimensions) such as `pose`
are tied to the affines. Select or reorder them with `.isel()`/`.sel()`, and relabel
them with
[`assign_geometry_coords`][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords]
rather than `.assign_coords()`:

```python
multipose = multipose.vd.assign_geometry_coords(pose=["left", "center", "right"])
```

## Extraction with `.vd`

`.vd` also provides extraction and reconstruction methods, making it easy to pass fUSI
data to scikit-learn, pandas, or other tools that expect a 2D matrix of shape
`(samples, features)`.

### Mask-based extraction

[`extract_with_mask`][voxeldata.extract.mask.extract_with_mask] flattens all voxels selected
by a boolean (or single-label integer) mask into a `space` dimension:

```python
mask = cf.load("brain_mask.zarr")

# signals has dims (time, space).
signals = registered.vd.extract_with_mask(mask)
```

For a quick round-trip,
[`.unstack("space")`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.unstack.html)
reconstructs the spatial dimensions within the bounding box of the mask. To reconstruct
the full spatial volume, use
[`.vd.unmask()`][voxeldata.accessors.VoxelDataAccessor.unmask] with the
original mask:

```python
# reconstructed is a VoxelData array.
reconstructed = signals.vd.unmask(mask)
```

### Label-based extraction

[`extract_with_labels`][voxeldata.extract.labels.extract_with_labels] aggregates signals by
brain region using an integer label map. It accepts two label formats:

- **Flat label map** `(k, j, i)`: each unique non-zero integer identifies a distinct,
  non-overlapping region (e.g., from an atlas annotation volume).
- **Stacked mask format** `(mask, k, j, i)`: one layer per region, with values in
  `{0, region_id}`. Regions may overlap. This is the format returned by
  [`get_masks`][confusius.atlas.AtlasAccessor.get_masks].

```python
# Using a flat label map (e.g., atlas annotations).
label_map = cf.load("atlas_labels.zarr")

# region_signals has dims (time, region).
region_signals = registered.vd.extract_with_labels(label_map)

# Use a different aggregation (default is "mean").
region_signals = registered.vd.extract_with_labels(label_map, reduction="sum")
```

### Masks and label maps across poses

A mask or label map must share the voxel grid of the data it is applied to. A spatial
`(k, j, i)` mask can therefore be used on data with a `pose` dimension only when every
pose has the same grid; otherwise select a pose first, or give one mask per pose. A
mask or label map may carry nonspatial dimensions of the data, such as
`(pose, k, j, i)`:

```python
# One mask per pose: the selected voxels of every pose are flattened together.
signals = multipose.vd.extract_with_mask(pose_masks)  # dims (time, space)

# One label map per pose: each region pools its voxels across poses.
region_signals = multipose.vd.extract_with_labels(pose_labels)  # dims (time, region)
```

## fUSI operations with `.fusi`

### IQ Processing

The [`.fusi.iq`][confusius.xarray.FUSIIQAccessor] accessor lets you access the
[`process_iq_to_power_doppler`][confusius.iq.process_iq_to_power_doppler] and
[`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity] functions
directly on a DataArray containing beamformed IQ data. Refer to the [Beamformed IQ
guide](beamformed-iq.md) for background IQ processing.

```python
import dask

import confusius as cf

iq = cf.load("iq.zarr")

# Power Doppler with SVD clutter filtering (default).
pwd = iq.fusi.iq.process_to_power_doppler(
    clutter_window_width=200,
    doppler_window_width=100,
    low_cutoff=40,
)

# Axial velocity (in m/s).
velocity = iq.fusi.iq.process_to_axial_velocity(
    clutter_window_width=200,
    velocity_window_width=100,
)

(pwd, velocity) = dask.compute(pwd, velocity)  # Compute both in a single pass.
```

### Scaling

The [`.fusi.scale`][confusius.xarray.FUSIScaleAccessor] accessor provides common
scaling transformations: decibel, natural log, and power scaling.

```python
import numpy as np

pwd_db = pwd.fusi.scale.db()  # Default factor=10 for power quantities.
iq_db = np.abs(iq).fusi.scale.db(factor=20)  # Use factor=20 for amplitude quantities.

pwd_log = pwd.fusi.scale.log()

pwd_sqrt = pwd.fusi.scale.power(exponent=0.5)
```

Because the accessor returns a DataArray, it chains naturally with standard Xarray
operations:

```python
pwd_db = pwd.where(pwd > 0).fusi.scale.db()
```

### Registration

The [`.fusi.register`][confusius.xarray.FUSIRegistrationAccessor] accessor provides easy
access to the [`register_volumewise`][confusius.registration.register_volumewise]
function for motion correction.

```python
registered = pwd.fusi.register.volumewise(reference_time=0)
```

Pass `fixed` to register every frame to any spatial-only volume on the same grid
instead of a frame index, for example the mean of a few low-motion frames:

```python
fixed = pwd.isel(time=slice(0, 10)).mean("time")
registered = pwd.fusi.register.volumewise(fixed=fixed)
```

Registration operates on a single spatial grid. For multi-pose data, select one pose
first or consolidate poses before registering.

By default, rigid registration allows translation and rotation. Pass
`transform="translation"` for translation-only correction. For rigid registration,
set the first three `optimizer_weights` values to `0` to freeze rotation.

### Functional Connectivity

The [`.fusi.connectivity`][confusius.xarray.FUSIConnectivityAccessor] accessor fits
seed-based correlation maps, wrapping
[`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps]. Provide either a seed mask
(voxels averaged into a seed signal) or a pre-computed seed signal directly:

```python
seed_masks = cf.load("seed_masks.zarr")

mapper = registered.fusi.connectivity.seed_map(seed_masks=seed_masks)

# spatial correlation maps, one per seed, and the seed signals used.
correlation_maps = mapper.maps_
seed_signals = mapper.seed_signals_
```

### Visualization

The [`.fusi.plot`][confusius.xarray.FUSIPlotAccessor] accessor provides easy access to
visualization functions for quick data inspection and quality control.

For example, to display data in [napari](https://napari.org/):

```python
viewer, layers = registered.fusi.plot.napari(gamma=0.5)
```

Or to show standardized time series in a carpet plot, useful for quality control:

```python
fig, ax = registered.fusi.plot.carpet(mask=mask)
```

### Saving

The [`.fusi.save`][confusius.xarray.FUSIAccessor.save] accessor allows saving a
DataArray to NIfTI or Zarr. For NIfTI, an accompanying fUSI-BIDS JSON sidecar is always
written alongside, storing converted metadata fields, custom attributes, and timing
fields derived from the `time` coordinate when available:

```python
# Creates sub-01_task-awake_pwd.nii.gz and sub-01_task-awake_pwd.json
registered.fusi.save("sub-01_task-awake_pwd.nii.gz")
```

A single NIfTI file stores one spatial affine. Multi-pose data is therefore either
consolidated first, or saved as one file per pose with a `{chunk}` placeholder in the
filename, which requires non-negative integer `pose` labels. Zarr stores the whole
array, whatever its geometry dimensions:

```python
# Creates sub-01_task-awake_pose-0_pwd.nii.gz, sub-01_task-awake_pose-1_pwd.nii.gz, ...
multipose.fusi.save("sub-01_task-awake_pose-{chunk}_pwd.nii.gz")

# Loads every pose back into one (pose, time, k, j, i) array.
multipose = cf.load("sub-01_task-awake_pose-{chunk}_pwd.nii.gz")
```

## Complete Workflow Example

The following example shows a typical fUSI analysis from raw IQ to saved results:

```python
import confusius as cf
from confusius.decomposition import PCA

# 1. Load beamformed IQ data and corresponding brain mask.
iq = cf.load("iq.zarr")
brain_mask = cf.load("brain_mask.zarr")

# 2. Process IQ into power Doppler.
pwd = iq.fusi.iq.process_to_power_doppler(
    clutter_window_width=200,
    doppler_window_width=100,
    clutter_mask=brain_mask,
    low_cutoff=40,
)

# 3. Inspect in napari.
viewer, layers = pwd.fusi.plot.napari(gamma=0.5)

# 4. Motion correction.
registered = pwd.fusi.register.volumewise()

# 5. Quick quality check with a carpet plot.
fig, ax = registered.fusi.plot.carpet(mask=brain_mask)

# 6. Save registered power Doppler to NIfTI with a fUSI-BIDS JSON sidecar.
registered.fusi.save("sub-01_task-awake_pwd.nii.gz")

# 7. Extract global signal using the (boolean) brain mask.
global_signal = registered.vd.extract_with_mask(brain_mask).mean("space")

# 8. Denoise and standardize power Doppler signals.
pwd_denoised = cf.signal.clean(
    registered, low_cutoff=0.01, confounds=global_signal, standardize_method="zscore"
)

# 9. Decompose brain signals with PCA.
pca = PCA(n_components=5, random_state=0)
component_signals = pca.fit_transform(pwd_denoised)
spatial_maps = pca.maps_
```

## API Reference

For full parameter documentation, see the [Xarray Integration API
reference](../api/xarray.md).
