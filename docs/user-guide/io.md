---
icon: lucide/file-input
---

# Input/Output

## Overview

ConfUSIus is designed to handle large-scale fUSI datasets efficiently. This guide
explains how to load supported formats directly in ConfUSIus, choose appropriate storage
formats for your workflow, and convert beamformed IQ data when needed.

## VoxelData Arrays and Storage Formats

ConfUSIus uses [Xarray](https://docs.xarray.dev/) as its core data structure for
representing multi-dimensional fUSI data. Xarray provides several advantages over raw
NumPy arrays:

- **Named dimensions**: Access data using meaningful names (e.g., `i`, `j`, `k`, `pose`,
  `time`) instead of remembering axis indices.
- **Coordinates**: Associate time and world coordinates with the native dimensions
  (e.g., `x`, `y`, and `z` in millimeters).
- **Metadata storage**: Keep acquisition parameters, units, and other metadata alongside
  your data.
- **Unified API**: Use the same operations regardless of the underlying storage format.

Every loader in this guide returns **VoxelData arrays**: DataArrays with `(k, j, i)`
voxel dimensions backed by a `VoxelToWorldIndex`, which derives world coordinates `(z,
y, x)` from voxel-to-world affine transformations. See [The VoxelData
Model](voxeldata.md) for details on the coordinate model.

### Loading and Saving with Geometry

The voxel-to-world affine of a VoxelData array, its world units, and its named
reference frames live in that index, not in stored coordinate arrays.
[`confusius.load`][confusius.load] and [`confusius.save`][confusius.save] read and
write them for NIfTI and Zarr. Xarray's own readers and writers do not:

- [`DataArray.to_zarr`][xarray.DataArray.to_zarr] and
  [`DataArray.to_netcdf`][xarray.DataArray.to_netcdf] write dense `z`, `y`, and `x`
  arrays and lose the affine, units, and named frames. `confusius.load` rejects such
  stores.
- [`xarray.open_zarr`][xarray.open_zarr] opens a store written by `confusius.save` as
  plain arrays without world coordinates.

For NetCDF files, or Datasets holding several variables, use `voxeldata.save`,
`voxeldata.load_array`, and `voxeldata.load_dataset` from the
[`voxeldata`](https://github.com/confusius-tools/voxeldata) package, which store the
same geometry metadata.

### Recommended Formats for fUSI

ConfUSIus saves VoxelData arrays to two formats, each suited to a different part of
a fUSI workflow:

=== "NIfTI for Sharing and Interoperability"

    [NIfTI](https://nifti.nimh.nih.gov/) is the standard format for:

    - **fUSI-BIDS compliance**: Required for sharing datasets following the BIDS
      specification.
    - **Neuroimaging pipelines**: Compatible with tools like
      [Nilearn](https://nilearn.github.io/),
      [ANTsPy](https://antspy.readthedocs.io/en/stable/), and
      [FSL](https://fsl.fmrib.ox.ac.uk/fsl/docs/), which have been used in some fUSI
      studies.
    - **Regular recordings**: Power Doppler, velocity, and other processed signals.

    Use NIfTI when you need to share data, ensure BIDS compliance, or integrate with
    existing neuroimaging analysis tools.

=== "Zarr for Large-Scale Processing"

    [Zarr](https://zarr.readthedocs.io/) excels at handling massive datasets through:

    - **Out-of-core processing**: Work with datasets larger than memory by loading only
      needed chunks.
    - **Compression**: Reduce storage footprint without sacrificing access speed.
    - **Concurrent chunk access**: Multiple workers can read or write different
      chunks efficiently.
    - **Cloud compatibility**: Store and access data on remote object storage (S3, GCS,
      etc.).

    Use Zarr for beamformed IQ data, large-scale analyses, and cloud-based processing
    workflows. ConfUSIus converts beamformed IQ data to Zarr by default for optimal
    performance with large-scale datasets.

## fUSI Data Types

fUSI workflows involve two main categories of data:

=== "Beamformed IQ Data"

    Complex-valued signals resulting from ultrasound beamforming of RF signals. These
    signals are typically further processed to extract derived signals such as power
    Doppler or velocity. Beamformed IQ datasets are typically very large (10s to 100s of
    GB per acquisition session), and stored in system-specific layouts depending on the
    acquisition system (e.g., Iconeus, AUTC, EchoFrame).

=== "Power Doppler, velocity, etc."

    Processed data such as power Doppler, velocity, or other signals derived from
    beamformed IQ data. These datasets are generally much smaller than the original IQ
    data (often 10-100x smaller) and are frequently stored in standardized formats like
    NIfTI for interoperability and BIDS compliance. 

    !!! tip "Zarr for large recordings"
        Large-scale fUSI recordings (e.g., using matrix probes) can also benefit from
        storage in Zarr for efficient processing.

## Loading Data

The universal [`confusius.load`][confusius.load] function allows loading VoxelData
arrays from multiple formats, including NIfTI, Zarr, EchoFrame DAT, and Iconeus
SCAN files. It automatically detects the file format and dispatches to the
appropriate loader ([`load_nifti`][confusius.io.load_nifti],
[`load_echoframe_dat`][confusius.io.load_echoframe_dat],
[`load_scan`][confusius.io.load_scan], etc.).

All ConfUSIus loaders return **lazy** DataArrays backed by Dask—data stays on disk until
an operation requires it.

!!! tip "Load into memory when it fits"
    Lazy loading is essential for datasets larger than available RAM, but it introduces
    Dask scheduling overhead on every operation and can make things difficult if your
    data chunking layout doesn't fit your operation. If your data fits comfortably in
    memory (leaving enough headroom for intermediate results), load it eagerly with
    [`.compute()`][xarray.DataArray.compute] for better performance:

    ```python
    da = cf.load("sub-01_task-awake_pwd.nii.gz").compute()
    ```

    For gzip-compressed NIfTI files (`.nii.gz`), repeated lazy partial reads such as
    per-frame loops may decompress the file again for each independent Dask computation.
    Use `.compute()` for ordinary eager processing, or `.persist()` before many
    downstream Dask operations that should stay chunked and parallel:

    ```python
    da = cf.load("sub-01_task-awake_pwd.nii.gz").persist()
    ```

    For larger repeated random-access workloads, prefer Zarr or uncompressed `.nii`.

### Loading Zarr Files

A Zarr store can hold several variables. [`load`][confusius.load] returns a single
DataArray: the only variable when the store has one, otherwise the one named by
`variable`, which is then required. The array keeps the chunks of the store unless
you pass `chunks`.

```pycon
>>> import confusius as cf
>>>
>>> # Load beamformed IQ data from a store with a single variable.
>>> iq_data = cf.load("sub-01_task-awake_iq.zarr")
>>>
>>> # Name the variable when the store holds several.
>>> iq_data = cf.load("sub-01_task-awake_iq.zarr", variable="iq")
>>>
>>> iq_data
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
    [`confusius.load`][confusius.load] always returns a single DataArray. To load all
    variables in a Zarr store as a Dataset that keeps its geometry, use VoxelData
    directly:

    ```python
    import voxeldata as vd

    ds = vd.load_dataset("sub-01_task-awake_iq.zarr")
    ```

!!! warning "Stores written by earlier versions"
    Zarr recordings and atlases written before ConfUSIus 0.11 keep their geometry
    metadata in an older layout. Upgrade each store once, in place, with the
    [metadata migration script](../downloads/migrate_voxeldata_zarr.py):

    ```bash
    python migrate_voxeldata_zarr.py store.zarr
    ```

    Without it, atlases and multi-pose recordings fail to load, and other recordings
    load without their named frames.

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

### Loading Iconeus RAW Files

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

### Loading Iconeus Files

#### SCAN Files

Iconeus SCAN files use two formats depending on the IcoScan version: **SCAN v1**
(HDF5, before IcoScan 2.0) and **SCAN v2** (binary, IcoScan 2.0 and later).
[`confusius.load`][confusius.load] automatically detects the format:

```pycon
>>> import confusius as cf
>>> da = cf.load("sub-01_task-awake_pwd.source.scan")
>>> da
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

Both formats are loaded lazily as [VoxelData](voxeldata.md) arrays, preserving
acquisition timing, spatial geometry, and provenance metadata in `.attrs`. SCAN v2
additionally provides more detailed acquisition parameters, such as probe
specifications, transmit frequency, and plane-wave angles.

!!! warning "Parallel processing with SCAN v1"
    SCAN v1 files are HDF5-backed, and h5py datasets **cannot be pickled**. Operations
    using separate worker processes, such as
    [`register_volumewise`][confusius.registration.register_volumewise] with `n_jobs >
    1`, therefore require loading the data into memory first:

    ```python
    da = cf.load("recording.scan").compute()
    ```

    Alternatively, use `n_jobs=1` for serial processing. This limitation does not apply
    to SCAN v2.

World coordinates `(z, y, x)` are expressed in millimeters in the Iconeus laboratory
space, rotated by 90° about the axial axis. For typical coronal acquisitions, this gives
`z` elevation, `y` depth, and `x` lateral. `.vd.affines` contains `world_to_lab`
(identity) and `world_to_probe` (the transformation to the first pose's probe space).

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

#### Converting SCAN to NIfTI

Since [`load`][confusius.load] returns a VoxelData array, you can save it directly to
NIfTI using [`save`][confusius.save] or the Xarray accessor.

For **2Dscan** data, save it directly:

```python
import confusius as cf

da = cf.load("sub-01_task-awake_pwd.scan")
cf.save(da, "sub-01_task-awake_pwd.nii.gz")
# Or equivalently:
da.fusi.save("sub-01_task-awake_pwd.nii.gz")
```

For **3Dscan** and **4Dscan** data, consolidate the poses into a single volume before
saving, or save each pose separately if you want to retain the multi-pose structure. See
[Multi-Pose Data](multipose.md) for details on working with multi-pose
acquisitions.

=== "Consolidation"

    ```python
    import confusius as cf

    anat = cf.load("sub-01_acq-anat_pwd.scan")
    volume = cf.multipose.consolidate_poses(anat)
    cf.save(volume, "sub-01_acq-anat_pwd.nii.gz")
    ```

=== "Separate pose files"

    ```python
    import confusius as cf

    anat = cf.load("sub-01_acq-anat_pwd.scan")
    for pose in anat.pose:
        pose_da = anat.sel(pose=pose)
        cf.save(pose_da, f"sub-01_acq-anat_pose-{pose.values}.nii.gz")
    ```

#### BPS Files

Iconeus' BPS files are HDF5 containers produced by Iconeus' Brain Positioning System.
They contain an affine matrix that maps Iconeus "brain space" coordinates `(x_brain,
y_brain, z_brain, 1)` to Iconeus laboratory space coordinates `(x_lab, y_lab, z_lab,
1)` in meters. ConfUSIus transforms the laboratory space by reordering it to `(z_lab,
y_lab, x_lab)` (in millimeters), and rotating it by 90 degrees about the axial axis (see
[Why the 90° rotation?](#scan-files)).

The affine matrix in the BPS file can be loaded with
[`confusius.io.load_bps`][confusius.io.load_bps]. It is generally a good idea to store
it on the VoxelData index, accessible through `data.vd.affines`:

```python
import confusius as cf
import numpy as np

da = cf.load("sub-01_task-awake_pwd.source.scan")

brain_to_world = cf.io.load_bps("sub-01_task-awake_pwd.bps")
da = da.vd.set_affine("world_to_brain", np.linalg.inv(brain_to_world))
```

Passing the BPS file path using the `bps_path` argument when loading a SCAN file offers
a convenient shortcut:

```python
import confusius as cf

da = cf.load(
    "sub-01_task-awake_pwd.source.scan",
    bps_path="sub-01_task-awake_pwd.bps",
)
```

Compose it with brain-side affines (e.g. brain-to-CCFv3 from a brain atlas) to register
fUSI data into atlas space directly. It is a single `(4, 4)` affine, even for multi-pose
files (`3Dscan`, `4Dscan`), since lab space is shared by every pose.

### Loading NIfTI Files

When loading NIfTI files, ConfUSIus automatically loads
[fUSI-BIDS](https://bids-specification.readthedocs.io/en/stable/) metadata. For files 
inside a BIDS folder tree, matching sidecars are inherited from the dataset root (the 
folder containing `dataset_description.json`) down to the recording folder, with more 
specific sidecars overriding shared values. Metadata fields are interpreted using the 
fUSI-BIDS naming conventions and converted back to the usual ConfUSIus attribute names 
on the loaded DataArray. Timing metadata in the sidecar takes precedence over the 
NIfTI header when both are available.

```pycon
>>> import confusius as cf
>>>
>>> # Load with automatic fUSI-BIDS sidecar metadata.
>>> da = cf.load("sub-CR020_ses-20191122_task-checkerboard_acq-slice01_pwd.nii.gz")
>>> da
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

World coordinates come from the header's `sform` when it is valid, and from its
`qform` otherwise; pass `coordinate_affine="qform"` or `"sform"` to choose. The other
valid header affine is kept as a named frame, `world_to_qform` or `world_to_sform`,
in `.vd.affines`. See [World Space](voxeldata.md#world-space) for details.

To load multiple probe poses that were split into multiple NIfTI files using the
fUSI-BIDS `chunk` entity, put `{chunk}` in the filename:

```python
import confusius as cf

da = cf.load("sub-01_ses-01_chunk-{chunk}_pwd.nii")
```

Matching integer chunk indices are sorted numerically then combined lazily with
[`stack_poses`][confusius.multipose.stack_poses]. The chunks must meet `stack_poses`'
requirements, including equal time lengths and compatible voxel grids.

Use the same pattern to save a multi-pose VoxelData array back to separate files:

```python
da.fusi.save("sub-01_ses-01_chunk-{chunk}_pwd.nii")
```

Each pose gets its own NIfTI file and JSON sidecar, preserving its geometry and
timing. Chunk indices come from the `pose` labels, which must be unique
non-negative integers; relabel other poses with
`.vd.assign_geometry_coords(pose=[...])` first. Without `{chunk}`, select a single pose before saving to
NIfTI, since one file cannot represent distinct per-pose affines.

!!! note "Headers without orientation"
    When both `sform_code` and `qform_code` are 0, a NIfTI header stores no
    orientation. When loading such a file, or converting such a NiBabel image with
    [`convert_from_nifti`][confusius.io.convert_from_nifti], ConfUSIus follows the
    [NIfTI-1 standard](https://github.com/NIFTI-Imaging/nifti_clib/blob/master/niftilib/nifti1.h)
    and builds the voxel-to-world affine from the voxel sizes alone: the first voxel
    sits at the origin and no axis is rotated or flipped. A warning is emitted.
    NiBabel's `img.affine`, used by nilearn and other NiBabel-based tools, follows SPM
    instead: it puts the central voxel at the origin and negates the x axis (see
    [NiBabel's fall-back affine](https://nipy.org/nibabel/nifti_images.html#the-fall-back-header-affine)).
    World coordinates from ConfUSIus and from those tools therefore differ for such
    files.

### Loading Other Formats

For unsupported formats, such as lab-specific MAT-files, load the array with the
appropriate Python tool and use [`create_voxeldata`][confusius.xarray.create_voxeldata]
to attach dimensions, coordinates, and metadata:

```python
import confusius as cf

# Replace this with scipy.io.loadmat, h5py, mat73, or your lab's loader.
raw_power = load_my_mat_file("path/to/power_doppler.mat")  # source array, (i, j, time)

power = cf.create_voxeldata(
    raw_power,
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

Beamformed IQ exports are often stored as large binary files together with acquisition
metadata. When you expect to process the same recording repeatedly, converting it to
Zarr is recommended for better performance. Zarr is a chunked, compressed format that
allows efficient out-of-core processing and parallel access to large datasets.

ConfUSIus loads AUTC DAT, EchoFrame DAT, and Iconeus RAW files directly. AUTC DAT
folders are split across multiple binary files, so they use the dedicated
[`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr] converter.
EchoFrame DAT and Iconeus RAW files load lazily as VoxelData arrays, so conversion to
Zarr is as simple as loading the data with [`confusius.load`][confusius.load] followed
by [`confusius.save`][confusius.save]; data is streamed chunk by chunk.

=== "AUTC DATs"

    This format consists of a series of binary `.dat` files (often split into parts),
    where each file contains multiple acquisition blocks.

    To convert a folder of AUTC DAT files to Zarr, use the
    [`convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr] function.
    ConfUSIus does not provide direct lazy loading for AUTC DAT acquisitions because
    they are split across multiple binary files, which makes practical Dask parallel
    processing difficult.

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

    This will create a Zarr group containing:

    - `iq`: Beamformed IQ data with native dimensions `(time, k, j, i)`.
    - `time`, `k`, `j`, `i`: Native time and voxel-space dimension coordinates.
    - `voxel_to_world` and `voxel_to_world_units`: Attributes on `iq` used to restore
      the `VoxelToWorldIndex` and derive `z`/`y`/`x` world coordinates.
    - Metadata attributes (e.g., `transmit_frequency`, `plane_wave_angles`)
      as provided via keyword arguments.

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

You can save VoxelData arrays to NIfTI and Zarr using the universal
[`confusius.save`][confusius.save] function or the Xarray accessor:

=== "`confusius.save`"

    ```python
    import confusius as cf

    # Save to NIfTI with automatic fUSI-BIDS JSON sidecar creation.
    cf.save(data_array, "output.nii.gz")

    # Save to Zarr.
    cf.save(data_array, "output.zarr")
    ```

=== "Xarray accessor"

    ```python
    import confusius

    # Save to NIfTI with automatic fUSI-BIDS JSON sidecar creation.
    data_array.fusi.save("output.nii.gz")

    # Save to Zarr.
    data_array.fusi.save("output.zarr")
    ```

Both formats keep the voxel-to-world geometry, the world units, and the named frames
of `.vd.affines`. Arrays without VoxelData geometry are rejected: build them with
[`create_voxeldata`][confusius.xarray.create_voxeldata] first.

### Saving to NIfTI

When saving to NIfTI, a
[fUSI-BIDS](https://bids-specification.readthedocs.io/en/stable/) JSON sidecar file
will be automatically created in fUSI-BIDS style. Spatial coordinates and units are
encoded in the NIfTI header itself; the sidecar stores converted metadata fields, custom
attributes, and timing metadata such as `RepetitionTime`, `DelayAfterTrigger`, or
`VolumeTiming`. When possible, `RepetitionTime` is inferred directly from the `time`
coordinate so the sidecar stays consistent with the data being saved.

A NIfTI header holds a single voxel-to-world geometry, in meters, millimeters, or
micrometers:

- Save multi-pose data with a `{chunk}` filename to write one file per pose (see
  [Loading NIfTI Files](#loading-nifti-files)), or consolidate the poses first.
- Convert other world units with `.vd.convert_world_units("mm")` before saving (see
  [World units](voxeldata.md#world-units)).

If `data_array.vd.affines` contains named world-to-reference affines, you can
choose which ones are written into the NIfTI header:

```python
import confusius as cf

cf.save(
    data_array,
    "output.nii.gz",
    qform="world_to_scanner",
    sform="world_to_template",
)
```

When `qform` and/or `sform` are omitted, [`save`][confusius.save] first looks for
`"world_to_qform"` and `"world_to_sform"` in `.vd.affines`. If those keys are not
present, the NIfTI header falls back to the DataArray's coordinate-defining
`voxel_to_world` geometry. Any named affine from `.vd.affines` that is actually
written into the NIfTI `qform` or `sform` header is omitted from the `ConfUSIusAffines`
JSON sidecar field so it is not stored twice.

After reloading, the header affines come back as `world_to_qform` and
`world_to_sform`, whatever the frames were called when saving, and world coordinates
follow the `sform`. The other named frames keep their names.

### Saving to Zarr

A Zarr store keeps the geometry as attributes of the array (`voxel_to_world`,
`voxel_to_world_units`, `voxel_to_world_geometry_dims`, and
`voxel_to_world_named_affines`), not as dense world coordinate arrays. A few rules
follow from this:

- **Whole arrays only.** Appending or writing a region (`append_dim`, `region`, or
  `mode="a"`) raises, since it could leave the geometry inconsistent with the data.
- **Overwriting is explicit.** Saving onto an existing store raises unless you pass
  `mode="w"`.
- **Reserved attributes.** Attributes named like the geometry attributes above are
  rejected. Attributes that JSON cannot encode, such as Matplotlib colormaps, are
  dropped with a warning.
- **One DataArray per call.** Save atlases with
  [`save_atlas`][confusius.io.save_atlas], and other Datasets with `voxeldata.save`.

## Format Conversion Reference

Quick reference for converting between formats:

| From | To | Function |
|------|-----|----------|
| AUTC DATs | Zarr | [`confusius.io.convert_autc_dats_to_zarr`][confusius.io.convert_autc_dats_to_zarr] |
| EchoFrame DAT | VoxelData array | [`confusius.io.load_echoframe_dat`][confusius.io.load_echoframe_dat] |
| EchoFrame DAT | Zarr | [`confusius.load`][confusius.load] then [`confusius.save`][confusius.save] |
| Iconeus RAW | VoxelData array | [`confusius.load`][confusius.load] |
| Iconeus RAW | Zarr | [`confusius.load`][confusius.load] then [`confusius.save`][confusius.save] |
| Iconeus SCAN | VoxelData array | [`confusius.load`][confusius.load] |
| NIfTI | VoxelData array | [`confusius.load`][confusius.load] |
| Zarr | VoxelData array or Dataset | [`confusius.load`][confusius.load] / `voxeldata.load_dataset` (Dataset) |
| VoxelData array | NIfTI | [`confusius.save`][confusius.save] / [`.fusi.save`][confusius.xarray.FUSIAccessor.save] |
| VoxelData array | Zarr | [`confusius.save`][confusius.save] / [`.fusi.save`][confusius.xarray.FUSIAccessor.save] |
