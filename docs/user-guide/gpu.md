---
icon: lucide/cpu
---

# GPU Processing

ConfUSIus runs most of its analyses on an NVIDIA GPU when the samples of a VoxelData
array are [CuPy](https://cupy.dev/) arrays, eager or in Dask chunks. There is no option
to set: functions follow the data. Results match the CPU computation to floating-point
precision, and Dask inputs stay lazy wherever they do on the CPU.

## Setting Up

Install the CuPy wheel matching the CUDA version of your driver, which `nvidia-smi`
reports:

```bash
pip install cupy-cuda13x  # Or cupy-cuda12x for CUDA 12 drivers.
```

Then move the samples to the GPU. Coordinates, attributes, and VoxelData geometry are
kept:

```python
import cupy as cp
import confusius as cf

pwd = cf.load("power_doppler.zarr")

# Lazy: each chunk is copied to the GPU when the graph executes.
pwd_gpu = pwd.copy(data=pwd.data.map_blocks(cp.asarray))

# Eager: copies an in-memory recording at once.
pwd_gpu = pwd.copy(data=cp.asarray(pwd.data))
```

From there, call ConfUSIus as usual. [`confusius.save`][confusius.save] writes
GPU-backed results without copying them back first.

## What Runs Where

Functions fall into three groups.

**Computed on the GPU, results stay there:**

- Beamformed IQ processing:
  [`process_iq_to_power_doppler`][confusius.iq.process_iq_to_power_doppler],
  [`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity],
  [`process_iq_to_bmode`][confusius.iq.process_iq_to_bmode], the clutter filters, and
  [`compute_svd_cumulative_energy_threshold`][confusius.iq.compute_svd_cumulative_energy_threshold].
  See [Beamformed IQ](beamformed-iq.md#gpu-processing).
- Signal processing: [`detrend`][confusius.signal.detrend],
  [`standardize`][confusius.signal.standardize],
  [`filter_butterworth`][confusius.signal.filter_butterworth],
  [`filter_cosine`][confusius.signal.filter_cosine],
  [`regress_confounds`][confusius.signal.regress_confounds],
  [`compute_compcor_confounds`][confusius.signal.compute_compcor_confounds],
  [`censor_samples`][confusius.signal.censor_samples], and
  [`clean`][confusius.signal.clean]. With `ensure_finite=True`,
  [`clean`][confusius.signal.clean] repairs non-finite samples on the host before
  copying the signals back to the GPU.
- Quality control maps: [`compute_tsnr`][confusius.qc.compute_tsnr] and
  [`compute_cv`][confusius.qc.compute_cv].
- Spatial smoothing: [`smooth_volume`][confusius.spatial.smooth_volume].
- Seed-based connectivity: [`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps],
  except with `labels_reduction="median"` on lazy data (see below).
- General linear models: [`FirstLevelModel`][confusius.glm.FirstLevelModel] and
  [`SecondLevelModel`][confusius.glm.SecondLevelModel]. Fitting and contrasts run on
  the GPU; only the conversion of statistics to *p*-values and *z*-scores, one value
  per voxel, goes through the host.
- Multi-pose imaging: [`stack_poses`][confusius.multipose.stack_poses],
  [`consolidate_poses`][confusius.multipose.consolidate_poses], and
  [`correct_slice_timings`][confusius.multipose.correct_slice_timings].
- Temporal interpolation:
  [`interpolate_samples`][confusius.signal.interpolate_samples], except with
  `method="makima"`, which CuPy lacks, and
  [`resample_time`][confusius.timing.resample_time].
- Signal extraction with
  [`.vd.extract_with_mask`][voxeldata.accessors.VoxelDataAccessor.extract_with_mask],
  [`.vd.extract_with_labels`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels],
  and [`.vd.unmask`][voxeldata.accessors.VoxelDataAccessor.unmask], and intensity
  scaling with [`.fusi.scale`][confusius.xarray.FUSIScaleAccessor].

!!! warning "Median reductions need eager GPU data"
    Dask cannot compute a median over CuPy chunks, so `reduction="median"` in
    [`.vd.extract_with_labels`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels]
    and `labels_reduction="median"` in
    [`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps] raise an error on lazy
    GPU data. Call `.compute()` on the data first: the median of an eager CuPy array
    runs on the GPU.

**Accept GPU data, computed on the host:** these work on small inputs or rely on
SciPy, scikit-learn, Matplotlib, or napari, which need host arrays. They copy what they
need to the host and return host results.

- [`compute_dvars`][confusius.qc.compute_dvars]: the per-voxel work runs on the GPU,
  and the DVARS trace is returned on the host.
- [`ConnectivityMatrix`][confusius.connectivity.ConnectivityMatrix].
- [`adjust_pvalues`][confusius.stats.adjust_pvalues] and
  [`apply_statistical_threshold`][confusius.stats.apply_statistical_threshold].
- [`PCA`][confusius.decomposition.PCA], [`FastICA`][confusius.decomposition.FastICA],
  [`NMF`][confusius.decomposition.NMF], and
  [`SearchLight`][confusius.decoding.SearchLight].
- Plotting, such as [`plot_volume`][confusius.plotting.plot_volume],
  [`plot_stat_map`][confusius.plotting.plot_stat_map],
  [`plot_contours`][confusius.plotting.plot_contours],
  [`plot_composite`][confusius.plotting.plot_composite],
  [`plot_carpet`][confusius.plotting.plot_carpet], and
  [`plot_napari`][confusius.plotting.plot_napari].

**CPU only:** [registration](registration.md) raises an error on GPU data. Move the
data back to the host first.

## Moving Results Back to the Host

Both ways keep coordinates, attributes, and VoxelData geometry:

```python
# Lazy: each chunk is copied back when the graph executes.
pwd_cpu = pwd_gpu.copy(data=pwd_gpu.data.map_blocks(cp.asnumpy))

# Eager: computes the result and copies it back at once.
pwd_cpu = pwd_gpu.as_numpy()
```

`.values` raises a `TypeError` on GPU data, since CuPy never copies to the host
implicitly.

## Performance

The GPU pays off where the work is heavy: clutter filtering of beamformed IQ, and
voxel-wise models and filters on large recordings. Small arrays, such as region
signals, gain little, since moving data and launching GPU kernels has a fixed cost.

!!! note "GPU memory"
    Under Dask, every task holds its chunk on the GPU, and several tasks run at once.
    If the GPU runs out of memory, use smaller chunks or fewer workers, for example
    `dask.config.set(num_workers=2)`.
