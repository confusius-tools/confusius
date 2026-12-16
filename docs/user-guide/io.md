---
icon: lucide/file-input
---

# Input/Output

## Overview

This guide shows how to load the formats ConfUSIus supports, which format to save your
data to, and how to convert beamformed IQ data to Zarr. Every loader returns a
[VoxelData array](voxeldata.md), whatever the file format.

## Storage Formats

Beamformed IQ data, the complex-valued output of beamforming, takes tens of gigabytes to
terabytes per session, in layouts specific to each acquisition system (Iconeus, AUTC,
EchoFrame, etc.). Signals derived from it, such as power Doppler or velocity, are
usually 10 to 100 times smaller. ConfUSIus saves VoxelData arrays to two formats suited
to these sizes:

=== "NIfTI"

    [NIfTI](https://nifti.nimh.nih.gov/) is the standard format for regular recordings,
    such as power Doppler or velocity. Use it to share data following
    [fUSI-BIDS](https://bids-specification.readthedocs.io/en/stable/), or with
    neuroimaging tools such as [Nilearn](https://nilearn.github.io/),
    [ANTsPy](https://antspy.readthedocs.io/en/stable/), and
    [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/).

=== "Zarr"

    [Zarr](https://zarr.readthedocs.io/) stores large arrays as compressed chunks, so
    you can process data larger than memory, read and write chunks in parallel, and keep
    data on cloud storage such as S3. Use it for beamformed IQ data and large volumetric
    recordings.

## Loading Data

[`confusius.load`][confusius.load] loads VoxelData arrays from NIfTI, Zarr, EchoFrame
DAT, Iconeus SCAN, and other formats. It detects the file format and dispatches to the
matching loader ([`load_nifti`][confusius.io.load_nifti],
[`load_echoframe_dat`][confusius.io.load_echoframe_dat],
[`load_scan`][confusius.io.load_scan], etc.).

All ConfUSIus loaders return **lazy** DataArrays backed by Dask: data stays on disk
until an operation needs it.

!!! tip "Load into memory when it fits"
    Lazy loading lets you work with datasets larger than your RAM, but every operation
    pays Dask's scheduling overhead, and operations that don't suit the chunk layout can
    be slow or awkward. If your data fits comfortably in memory (leaving enough
    headroom for intermediate results), load it eagerly with
    [`.compute()`][xarray.DataArray.compute] for better performance:

    ```python
    pwd = cf.load("sub-01_task-awake_pwd.nii.gz").compute()
    ```

    For data that stays lazy and is read repeatedly, prefer Zarr or uncompressed `.nii`
    to `.nii.gz`, whose reads can decompress the file again each time.

### Loading Zarr Files

[`load`][confusius.load] opens a Zarr store written by [`save`][confusius.save] as a
lazy DataArray, keeping the store's chunks unless you pass `chunks`:

```pycon
>>> import confusius as cf
>>>
>>> iq = cf.load("sub-01_task-awake_iq.zarr")
>>> iq
<xarray.DataArray 'iq' (time: 1168500, k: 1, j: 118, i: 52)> Size: 57GB
dask.array<open_dataset-iq, shape=(1168500, 1, 118, 52), dtype=complex64, chunksize=(300, 1, 118, 52), chunktype=numpy.ndarray>
Coordinates:
  * time     (time) float64 9MB 5.551 5.553 5.555 ... 2.355e+03 2.355e+03
  * k        (k) int64 8B 0
  * j        (j) int64 944B 0 1 2 3 4 5 6 7 ... 111 112 113 114 115 116 117
  * i        (i) int64 416B 0 1 2 3 4 5 6 7 8 ... 43 44 45 46 47 48 49 50 51
  * z        (k, j, i) float64 49kB 0.0 0.0 0.0 0.0 0.0 ... 0.0 0.0 0.0 0.0 0.0
  * y        (k, j, i) float64 49kB 4.656 4.656 4.656 ... 10.33 10.33 10.33
  * x        (k, j, i) float64 49kB -2.671 -2.57 -2.469 ... 2.278 2.379 2.48
Indexes:
  ┌ z        VoxelToWorldIndex
  │ y
  └ x
Attributes:
    transmit_frequency:             15625000.0
    probe_number_of_elements:       128
    probe_pitch:                    0.0001
    beamforming_sound_velocity:     1510.0
    plane_wave_angles:              [-10.0, -9.310344696044922, -8.620689392089...
    compound_sampling_frequency:    500.0
    pulse_repetition_frequency:     15000.0
    beamforming_method:             Fourier
```

!!! question "Loading a full Dataset"
    [`confusius.load`][confusius.load] always returns a single DataArray; from a store
    with several variables, pick one with `variable`. To load them all as a VoxelData
    dataset, use [`voxeldata.load_dataset`][voxeldata.io.load_dataset]:

    ```python
    import voxeldata as vd

    results = vd.load_dataset("sub-01_task-awake_results.zarr")
    ```

!!! warning "Stores written by earlier versions"
    Zarr recordings and atlases written before ConfUSIus 0.11 keep their geometry
    metadata in an older layout. Upgrade each store once, in place, with the
    [metadata migration script](../downloads/migrate_voxeldata_zarr.py):

    ```bash
    python migrate_voxeldata_zarr.py store.zarr
    ```

    Without it, atlases and multi-pose recordings fail to load, and other recordings
    load without their space transforms.

### Loading EchoFrame DAT Files

For one-time processing, load EchoFrame DAT files directly with
[`confusius.load`][confusius.load]:

```python
import confusius as cf

# Uses ScanParameters.mat next to the DAT file by default.
iq = cf.load("path/to/data.dat")

# Or pass the sidecar path explicitly.
iq = cf.load("path/to/data.dat", meta_path="path/to/metadata.mat")
```

When you expect to process the same recording repeatedly, [save it to
Zarr](#converting-beamformed-iq-data-to-zarr) instead for better performance.

### Loading Iconeus Files

#### RAW Files

Iconeus beamformed IQ data is stored as a binary `.raw` payload paired with an HDF5
`.hraw` metadata sidecar. Load it with [`confusius.load`][confusius.load], which finds
the matching `.hraw` file next to the payload:

```python
import confusius as cf

iq = cf.load("path/to/acquisition.raw")
```

Acquisition blocks are preserved as Dask chunks (one chunk per block along `time`), so
`iq.chunks[0]` gives the number of frames per block. IQ metadata is attached to
`iq.attrs` using fUSI-BIDS field names where they exist. Iconeus-specific metadata is
stored with the `iconeus_` prefix.

!!! warning "Iconeus RAW timestamps are theoretical"
    Iconeus RAW files do not store acquisition timestamps, so the `time` coordinate is
    computed from the compound sampling frequency metadata in the HRAW file. If you
    know the real acquisition timings (e.g. from external triggers), replace the `time`
    coordinate after loading, keeping its attributes:
    `iq.assign_coords(time=("time", real_times, iq.time.attrs))`.

When you expect to process the same recording repeatedly, [save it to
Zarr](#converting-beamformed-iq-data-to-zarr) instead for better performance.

#### SCAN Files

Iconeus SCAN files use two formats depending on the IcoScan version: **SCAN v1**
(HDF5, before IcoScan 2.0) and **SCAN v2** (binary, IcoScan 2.0 and later).
[`confusius.load`][confusius.load] automatically detects the format:

```pycon
>>> import confusius as cf
>>> pwd = cf.load("sub-01_task-awake_pwd.source.scan")
>>> pwd
<xarray.DataArray 'sub-01_task-awake_pwd' (time: 800, k: 1, j: 92, i: 128)> Size: 84MB
dask.array<getitem, shape=(800, 1, 92, 128), dtype=float64, chunksize=(800, 1, 92, 128), chunktype=numpy.ndarray>
Coordinates:
  * time     (time) float64 6kB 0.4 0.8 1.2 1.6 2.0 ... 318.8 319.2 319.6 320.0
  * k        (k) int64 8B 0
  * j        (j) int64 736B 0 1 2 3 4 5 6 7 8 9 ... 83 84 85 86 87 88 89 90 91
  * i        (i) int64 1kB 0 1 2 3 4 5 6 7 8 ... 120 121 122 123 124 125 126 127
  * z        (k, j, i) float64 94kB 0.7 0.7 0.7 0.7 0.7 ... 0.7 0.7 0.7 0.7 0.7
  * y        (k, j, i) float64 94kB 1.0 1.0 1.0 1.0 ... 9.969 9.969 9.969 9.969
  * x        (k, j, i) float64 94kB -9.585 -9.475 -9.365 ... 4.165 4.275 4.385
Indexes:
  ┌ z        VoxelToWorldIndex
  │ y
  └ x
Attributes:
    iconeus_scan_format:               v2
    iconeus_acquisition_mode:          2Dscan
    iconeus_datetime:                  2026-07-14T05:00:00+00:00
    device_serial_number:              XXXXXXX
    iconeus_hardware:                  Hardware_1_0-0123
    ...                                ...
    probe_pitch:                       0.11
    probe_focal_depth:                 8.0
    depth:                             (1.0, 10.0)
    transmit_frequency:                15625000.0
    pulse_repetition_frequency:        5500.0
    plane_wave_angles:                 [-10.0, -8.0, -6.0, -4.0, -2.0, 0.0, 2...
```

Both formats load lazily, with acquisition timing, geometry, and provenance metadata.
SCAN v2 also stores more acquisition parameters, such as probe specifications, transmit
frequency, and plane-wave angles.

!!! warning "Parallel processing with SCAN v1"
    SCAN v1 files are HDF5-backed, and h5py datasets **cannot be pickled**. Operations
    using separate worker processes, such as
    [`register_volumewise`][confusius.registration.register_volumewise] with `n_jobs >
    1`, therefore require loading the data into memory first:

    ```python
    pwd = cf.load("recording.scan").compute()
    ```

    Alternatively, use `n_jobs=1` for serial processing. This limitation does not apply
    to SCAN v2.

World coordinates `(z, y, x)` are expressed in millimeters in the Iconeus laboratory
space, rotated by 90° about the axial axis. For typical coronal acquisitions, this gives
`z` elevation, `y` depth, and `x` lateral. `.vd.transforms` contains `lab`
(identity) and `probe` (the transformation to the first pose's probe space).

!!! note "Why the 90° rotation?"
    The Iconeus laboratory space is defined relative to the motors' initial position,
    which typically corresponds to sagittal orientation. Since most fUSI acquisitions
    are coronal, they require rotating the probe by 90° to align with the brain's
    coronal plane. To avoid confusion, ConfUSIus always rotates the Iconeus laboratory
    space by 90° so that coronal images align with the voxel grid. This rotation is
    constant across recordings, preserving their relative positions and orientations,
    including those acquired at other probe angles.

For multi-pose recordings, ConfUSIus preserves the acquisition timing and spatial
geometry of each pose. See [Multi-Pose Data](multipose.md) for details on handling
these recordings and the differences between SCAN v1 and v2.

#### BPS Files

Iconeus' BPS files are HDF5 containers produced by Iconeus' Brain Positioning System.
They contain an affine matrix that maps Iconeus "brain space" coordinates `(x_brain,
y_brain, z_brain, 1)` to Iconeus laboratory space coordinates `(x_lab, y_lab, z_lab,
1)` in meters. ConfUSIus transforms the laboratory space by reordering it to `(z_lab,
y_lab, x_lab)` (in millimeters), and rotating it by 90 degrees about the axial axis (see
[Why the 90° rotation?](#scan-files)).

Load the affine with [`confusius.io.load_bps`][confusius.io.load_bps] and store it as a
space transform, in `data.vd.transforms`:

```python
import confusius as cf
import numpy as np

pwd = cf.load("sub-01_task-awake_pwd.source.scan")

brain_to_world = cf.io.load_bps("sub-01_task-awake_pwd.bps")
# Space transforms map world coordinates to the named space, so invert brain-to-world.
pwd = pwd.vd.assign_transforms(brain=np.linalg.inv(brain_to_world))
```

Or pass the BPS file to [`bps_path`][confusius.io.load_scan(bps_path)] when loading the
SCAN file:

```python
import confusius as cf

pwd = cf.load(
    "sub-01_task-awake_pwd.source.scan", bps_path="sub-01_task-awake_pwd.bps",
)
```

The `brain` transform is a single `(4, 4)` affine, even for multi-pose files, since
every pose shares lab space. Compose it with brain-side affines (e.g. brain-to-CCFv3
from a brain atlas) to register fUSI data into atlas space directly.

### Loading NIfTI Files

When loading NIfTI files, ConfUSIus also reads their
[fUSI-BIDS](https://bids-specification.readthedocs.io/en/stable/) JSON sidecars. Inside
a BIDS folder tree, sidecars are inherited from the dataset root (the folder containing
`dataset_description.json`) down to the recording folder, and more specific sidecars
override shared values. Fields are read with the fUSI-BIDS naming conventions and
renamed to the usual ConfUSIus attribute names. Timing metadata in the sidecar takes
precedence over the NIfTI header.

```pycon
>>> import confusius as cf
>>>
>>> # Load with automatic fUSI-BIDS sidecar metadata.
>>> pwd = cf.load("sub-CR020_ses-20191122_task-checkerboard_acq-slice01_pwd.nii.gz")
>>> pwd
<xarray.DataArray 'sub-CR020_ses-20191122_task-checkerboard_acq-slice01_pwd' (
                                                                              time: 1280,
                                                                              k: 1,
                                                                              j: 125,
                                                                              i: 80)> Size: 51MB
dask.array<transpose, shape=(1280, 1, 125, 80), dtype=float32, chunksize=(1280, 1, 125, 80), chunktype=numpy.ndarray>
Coordinates:
  * time     (time) float64 10kB 10.42 10.72 11.02 11.32 ... 393.6 393.9 394.2
  * k        (k) int64 8B 0
  * j        (j) int64 1kB 0 1 2 3 4 5 6 7 8 ... 117 118 119 120 121 122 123 124
  * i        (i) int64 640B 0 1 2 3 4 5 6 7 8 9 ... 71 72 73 74 75 76 77 78 79
  * z        (k, j, i) float64 80kB 0.3 0.3 0.3 0.3 0.3 ... 0.3 0.3 0.3 0.3 0.3
  * y        (k, j, i) float64 80kB 2.996 2.996 2.996 ... 8.988 8.988 8.988
  * x        (k, j, i) float64 80kB -3.95 -3.85 -3.75 -3.65 ... 3.75 3.85 3.95
Indexes:
  ┌ z        VoxelToWorldIndex
  │ y
  └ x
Attributes: (12/24)
    sform_code:                          2
    qform_code:                          2
    manufacturer:                        Verasonics
    manufacturers_model_name:            Vantage 128
    software_version:                    Alan Urban Technology & Consulting (...
    probe_manufacturer:                  Vermon
    ...                                  ...
    task_description:                    Visual stimulation using a flickerin...
    depth:                               [0.0, 5.991680000000001]
    transmit_frequency:                  15625000.0
    compound_sampling_frequency:         500.0
    plane_wave_angles:                   [-10.0, -7.9, -5.8, -3.6999999999999...
    transmit_voltage:                    25.0
```

World coordinates come from the header's `sform` when it is valid, and from its `qform`
otherwise; pass `coordinate_affine="qform"` or `"sform"` to choose. The other valid
header affine is kept as a space transform, `qform` or `sform`, in `.vd.transforms`. See
[World Space](voxeldata.md#world-space) for details.

To load multiple probe poses that were split into multiple NIfTI files using the
fUSI-BIDS `chunk` entity, put `{chunk}` in the filename:

```python
import confusius as cf

pwd = cf.load("sub-01_ses-01_chunk-{chunk}_pwd.nii")
```

The chunks are sorted by index and stacked lazily with
[`stack_poses`][confusius.multipose.stack_poses], so they need equal time lengths and
compatible voxel grids. [Saving to NIfTI](#saving-to-nifti) writes such files with the
same pattern.

!!! note "Headers without orientation"
    A NIfTI header with both `sform_code` and `qform_code` set to 0 has no orientation.
    For such files, and for such NiBabel images passed to
    [`convert_from_nifti`][confusius.io.convert_from_nifti], ConfUSIus warns and follows
    the [NIfTI-1
    standard](https://github.com/NIFTI-Imaging/nifti_clib/blob/master/niftilib/nifti1.h):
    the affine only scales by the voxel sizes, with the first voxel at the origin.
    NiBabel-based tools such as nilearn use NiBabel's `img.affine` instead, which
    follows SPM: it puts the central voxel at the origin and flips the x axis (see
    [NiBabel's fall-back affine](https://nipy.org/nibabel/nifti_images.html#the-fall-back-header-affine)).
    World coordinates from ConfUSIus and from those tools therefore differ for these
    files.

### Loading Other Formats

For unsupported formats, such as lab-specific MAT-files, load the array with the
appropriate Python tool and use [`create_voxeldata`][confusius.xarray.create_voxeldata]
to attach dimensions, coordinates, and metadata:

```python
import confusius as cf

# Replace this with scipy.io.loadmat, h5py, mat73, or your lab's loader.
raw_pwd = load_my_mat_file("path/to/power_doppler.mat")  # source array, (i, j, time)

pwd = cf.create_voxeldata(
    raw_pwd,
    dims=("i", "j", "time"),  # missing k is added as a singleton voxel dimension
    dt=1 / 2.5,  # 2.5 Hz frame rate
    spacing=(0.4, 0.05, 0.1),  # world spacing in z/y/x order, in mm.
    attrs={"description": "Power Doppler from my system"},
)
```

See the [Create a VoxelData array from a MAT
file](../examples/_built/io/create_voxeldata_from_mat.md) example for a complete
walkthrough, from a real lab-specific MAT file to motion correction and a task GLM.

## Converting Beamformed IQ Data to Zarr

When you expect to process the same beamformed IQ recording repeatedly, convert it to
Zarr for better performance. For EchoFrame DAT and Iconeus RAW files, call
[`confusius.load`][confusius.load] then [`confusius.save`][confusius.save], which
streams the data chunk by chunk. AUTC DAT folders need the dedicated
[`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr] converter.

=== "AUTC DATs"

    This format consists of a series of binary `.dat` files (often split into parts),
    where each file contains multiple acquisition blocks.

    Convert a folder of AUTC DAT files to Zarr with
    [`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr]. ConfUSIus
    can't load them lazily, because the split across many binary files makes parallel
    Dask processing impractical.

    ```python
    from confusius.io import convert_autc_dats_to_zarr

    convert_autc_dats_to_zarr(
        dats_root="path/to/data_folder",
        output_path="sub-01_task-awake_iq.zarr",
        # AUTC files carry no calibration: voxel spacing along k/j/i, in mm.
        spacing=(0.4, 0.05, 0.1),
        # Optional: block start times, origin, and acquisition metadata (see API for
        # details).
        block_times=block_times,
        compound_sampling_frequency=500.0,
        transmit_frequency=15.625e6,
        beamforming_sound_velocity=1510.0,
    )
    ```

    Load the result with [`confusius.load`][confusius.load], like any other Zarr store.

=== "EchoFrame DAT"

    This format consists of a binary `.dat` file containing the beamformed data and a
    `.mat` file containing metadata (sequence parameters).

    ```python
    import numpy as np

    import confusius as cf

    # Finds ScanParameters.mat next to the DAT file by default.
    iq = cf.load("path/to/data.dat")

    # Replace the theoretical time coordinate with external trigger timestamps when
    # available.
    n_volumes = iq.chunks[0][0]  # Volumes in the first acquisition block.
    block_starts = np.asarray(measured_block_start_times)  # One per block, in seconds.
    time = np.concatenate(
        [
            start
            + np.arange(n_volumes) / iq.attrs["compound_sampling_frequency"]
            for start in block_starts
        ]
    )
    iq = iq.assign_coords(time=("time", time, iq.coords["time"].attrs))

    cf.save(iq, "sub-01_task-awake_iq.zarr")
    ```

=== "Iconeus RAW"

    This format consists of a binary `.raw` payload paired with an HDF5 `.hraw`
    metadata sidecar.

    ```python
    import numpy as np

    import confusius as cf

    # Finds the matching .hraw file next to the payload.
    iq = cf.load("path/to/acquisition.raw")

    # Replace the theoretical time coordinate with external trigger timestamps when
    # available.
    n_volumes = iq.chunks[0][0]  # Volumes in the first acquisition block.
    block_starts = np.asarray(measured_block_start_times)  # One per block, in seconds.
    time = np.concatenate(
        [
            start
            + np.arange(n_volumes) / iq.attrs["compound_sampling_frequency"]
            for start in block_starts
        ]
    )
    iq = iq.assign_coords(time=("time", time, iq.coords["time"].attrs))

    cf.save(iq, "sub-01_task-awake_iq.zarr")
    ```

### Optional: Sharding

To reduce the number of Zarr files, bundle several acquisition blocks into each shard.
The encoding key must match the DataArray name, so name it `iq` first. Dask chunks must
align with shard boundaries, which `align_chunks=True` handles:

```python
n_volumes = iq.chunks[0][0]  # Frames in the first acquisition block.
shard_volumes = 4 * n_volumes

iq.name = "iq"
cf.save(
    iq,
    "sub-01_task-awake_iq.zarr",
    encoding={
        "iq": {
            "chunks": (n_volumes, 1, *iq.shape[2:]),
            "shards": (shard_volumes, 1, *iq.shape[2:]),
        }
    },
    align_chunks=True,
)
```

Sharding increases the amount of data held by each write task to one shard. To keep only
one chunk or shard in flight, add `chunkmanager_store_kwargs={"scheduler":
"single-threaded"}` to `cf.save`.

### Other Systems

For beamformed IQ data from a system other than AUTC, EchoFrame, or Iconeus, load the
complex array with the tool appropriate for your file format, then wrap it as a
VoxelData array with
[`create_voxeldata`][confusius.xarray.create_voxeldata]. Put IQ-specific metadata
such as `transmit_frequency` and `beamforming_sound_velocity` in `attrs`:

```python
import confusius as cf
from confusius.validation import validate_voxeldata

raw_iq = load_my_iq_file("path/to/iq.mat")  # complex array, (time, k, j, i)

iq = cf.create_voxeldata(
    raw_iq,
    dims=("time", "k", "j", "i"),
    dt=1 / 500,
    spacing=(0.4, 0.05, 0.1),  # world spacing in z/y/x order, in mm.
    volume_acquisition_duration=1 / 500,
    attrs={
        "transmit_frequency": 15.625e6,
        "beamforming_sound_velocity": 1540.0,
    },
)
validate_voxeldata(iq, require_velocity_attrs=True)
```

See [Processing Beamformed IQ Data](beamformed-iq.md#data-format-and-metadata) for the
required dimensions, metadata fields, and processing assumptions.

## Saving Data

Save VoxelData arrays with [`confusius.save`][confusius.save]. The file extension
picks the format:

```python
cf.save(pwd, "sub-01_task-awake_pwd.nii.gz")
cf.save(pwd, "sub-01_task-awake_pwd.zarr")
```

The [`.fusi.save`][confusius.xarray.FUSIAccessor.save] accessor method does the same,
as in `pwd.fusi.save(path)`.

Both formats keep the voxel-to-world geometry, the world units, and the space transforms
of `.vd.transforms`. Arrays without VoxelData geometry are rejected: build them with
[`create_voxeldata`][confusius.xarray.create_voxeldata] first.

!!! warning "Save and load with ConfUSIus, not Xarray"
    Xarray's own writers and readers don't handle VoxelData geometry.
    [`DataArray.to_zarr`][xarray.DataArray.to_zarr] and
    [`DataArray.to_netcdf`][xarray.DataArray.to_netcdf] lose it, and
    [`cf.load`][confusius.load] rejects the result.
    [`xarray.open_zarr`][xarray.open_zarr] opens a store written by
    [`cf.save`][confusius.save] without world coordinates.

### Saving to NIfTI

Saving to NIfTI also writes a
[fUSI-BIDS](https://bids-specification.readthedocs.io/en/stable/) JSON sidecar with the
timing and other metadata; the header holds the geometry and units.

A NIfTI header holds a single voxel-to-world geometry, in meters, millimeters, or
micrometers. Convert other world units with `.vd.convert_world_units("mm")` before
saving (see [World units](voxeldata.md#world-units)).

Multi-pose data has one geometry per pose, so it doesn't fit in one file. Either merge
the poses into one volume with
[`consolidate_poses`][confusius.multipose.consolidate_poses] (see [Multi-Pose
Data](multipose.md)), or write one file per pose by putting the fUSI-BIDS `{chunk}`
entity in the filename:

```python
cf.save(pwd, "sub-01_ses-01_chunk-{chunk}_pwd.nii")
```

Each pose gets its own NIfTI file and JSON sidecar, with its geometry and timing.
Chunk indices come from the `pose` labels, which must be unique non-negative integers;
relabel other poses with
[`.vd.assign_geometry_coords(pose=[...])`][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords]
first. `{chunk}` must appear exactly once, in the filename and not in a directory name.

To write space transforms from `.vd.transforms` into the header, name them:

```python
cf.save(pwd, "sub-01_task-awake_pwd.nii.gz", qform="scanner", sform="template")
```

By default, [`save`][confusius.save] uses the transforms named `qform` and `sform`, if
present, and otherwise the array's own voxel-to-world affine. After reloading, the
header affines come back as `qform` and `sform`, whatever they were called when saving;
the other space transforms keep their names.

### Saving to Zarr

Zarr stores are written by VoxelData, so its [saving
rules](https://confusius.tools/voxeldata/latest/user-guide/io/) apply: saving onto an
existing store raises unless you pass `mode="w"`, appending isn't supported, and
attributes JSON can't encode are dropped with a warning. Save atlases with
[`save_atlas`][confusius.io.save_atlas], and VoxelData datasets with and trees with
[`voxeldata.save`][voxeldata.io.save].

## Format Conversion Reference

| From | To | Function |
|------|-----|----------|
| AUTC DATs | Zarr | [`confusius.io.convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr] |
| EchoFrame DAT | VoxelData array | [`confusius.load`][confusius.load] |
| EchoFrame DAT | Zarr | [`confusius.load`][confusius.load] then [`confusius.save`][confusius.save] |
| Iconeus RAW | VoxelData array | [`confusius.load`][confusius.load] |
| Iconeus RAW | Zarr | [`confusius.load`][confusius.load] then [`confusius.save`][confusius.save] |
| Iconeus SCAN | VoxelData array | [`confusius.load`][confusius.load] |
| NIfTI | VoxelData array | [`confusius.load`][confusius.load] |
| Zarr | VoxelData array or Dataset | [`confusius.load`][confusius.load] / [`voxeldata.load_dataset`][voxeldata.io.load_dataset] (Dataset) |
| VoxelData array | NIfTI | [`confusius.save`][confusius.save] / [`.fusi.save`][confusius.xarray.FUSIAccessor.save] |
| VoxelData array | Zarr | [`confusius.save`][confusius.save] / [`.fusi.save`][confusius.xarray.FUSIAccessor.save] |
