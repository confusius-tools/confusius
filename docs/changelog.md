---
hide:
    - navigation
icon: lucide/history
---

# Changelog

## 0.12.0.dev0

Current development version for the next ConfUSIus release.

### :boom: Breaking changes

- Resampling settings for oblique data are given per plotting call instead of being
  stored on the plotter
  ([#497](https://github.com/confusius-tools/confusius/pull/497)):
    - [`VolumePlotter`][confusius.plotting.VolumePlotter] no longer accepts
      `resample_interpolation` and `resample_fill_value`. Pass them to
      [`add_volume`][confusius.plotting.VolumePlotter.add_volume],
      [`add_stat_map`][confusius.plotting.VolumePlotter.add_stat_map], or
      [`add_composite`][confusius.plotting.VolumePlotter.add_composite] instead.
      [`add_contours`][confusius.plotting.VolumePlotter.add_contours] accepts only
      `resample_fill_value`, since it always resamples with `"nearest"`.
    - The settings given to [`plot_volume`][confusius.plotting.plot_volume],
      [`plot_stat_map`][confusius.plotting.plot_stat_map],
      [`plot_composite`][confusius.plotting.plot_composite], or
      [`plot_contours`][confusius.plotting.plot_contours] no longer carry over to
      later `add_*` calls on the returned plotter: repeat them in each call that
      needs them.
    - `resample_interpolation` defaults to `"auto"` instead of `"linear"`, so
      integer volumes are resampled with `"nearest"`. Composites use `"nearest"`
      only if both volumes are integer.
    - [`add_contours`][confusius.plotting.VolumePlotter.add_contours] and
      [`plot_contours`][confusius.plotting.plot_contours] fill voxels outside the
      mask's field of view with `0` by default instead of the mask's minimum.
- [`extract_labels_from_layer`][confusius.plotting.extract_labels_from_layer]
  now returns a single integer label map matching the saved layer. The extra
  `mask` dimension is gone. Replace `labels.sel(mask=2)` with
  `labels.where(labels == 2, 0)` to isolate label 2
  ([#652](https://github.com/confusius-tools/confusius/pull/652)).

### :bug: Fixes

- [`add_contours`][confusius.plotting.VolumePlotter.add_contours] no longer raises
  when an integer mask is drawn over an oblique volume plotted with
  `resample_fill_value=np.nan`, and no longer outlines the field of view when that
  fill value is a non-zero number
  ([#497](https://github.com/confusius-tools/confusius/pull/497)).
- [`plot_composite`][confusius.plotting.plot_composite] no longer shows red/cyan
  fringes between an integer and a float copy of the same oblique volume, and scales
  `resample_fill_value` like the data in `slice_mode="pose"` panels
  ([#497](https://github.com/confusius-tools/confusius/pull/497)).
- [`plot_composite`][confusius.plotting.plot_composite] draws finite colours around
  the `-inf` voxels of oblique volumes, such as zero-power voxels after dB scaling,
  and no longer raises for them with B-spline interpolation
  ([#497](https://github.com/confusius-tools/confusius/pull/497)).

### :frame_photo: Napari plugin

- Saving a Labels layer created by
  [`draw_napari_labels`][confusius.plotting.draw_napari_labels] from the napari
  UI now writes the painted integer labels on the background's original grid,
  even when the layer itself is selected under **Coordinates from**. The saved
  map excludes the background image and its acquisition timing
  ([#652](https://github.com/confusius-tools/confusius/pull/652)).

## 0.11.2

Released 2026-12-23.

### :wrench: Maintenance

- The test checking that wheel scrolling over a combo box scrolls the napari sidebar
  no longer fails intermittently when the machine is under load
  ([#675](https://github.com/confusius-tools/confusius/pull/675)).
- Parallel tests no longer hang when an idle loky worker times out during a run
  ([#679](https://github.com/confusius-tools/confusius/pull/679)).
- The oldest supported version of each direct dependency is now tested on every pull
  request. ConfUSIus now requires scikit-learn 1.7.2 and nibabel 5.2.0 or later
  ([#698](https://github.com/confusius-tools/confusius/pull/698)).

### :frame_photo: Napari plugin

- The video panel reads videos itself and works alongside napari-video 0.3. ConfUSIus
  no longer installs napari-video or OpenCV, and variable frame rate videos are decoded
  at the right frame ([#682](https://github.com/confusius-tools/confusius/pull/682)).
- Closing the guided tour no longer risks crashing napari with PyQt6 6.12
  ([#696](https://github.com/confusius-tools/confusius/pull/696)).
- The test checking the layout of the video canvas is skipped on macOS, where it
  failed intermittently ([#697](https://github.com/confusius-tools/confusius/pull/697)).

## 0.11.1

Released 2026-12-21.

### :frame_photo: Napari plugin

- The ConfUSIus widget opens again on fresh installs. It failed with an `ImportError`
  when napari-video 0.3.0 was installed, so ConfUSIus now requires napari-video below
  0.3 ([#680](https://github.com/confusius-tools/confusius/pull/680)).

## 0.11.0

Released 2026-12-20.

### :boom: Breaking changes

- ConfUSIus now builds on the standalone
  [VoxelData](https://confusius.tools/voxeldata/) package: geometry, space transforms,
  mask and label extraction, and Zarr persistence move to its
  [`.vd`][voxeldata.accessors.VoxelDataAccessor] accessor and functions, while
  [`.fusi`][confusius.xarray.FUSIAccessor] keeps fUSI analysis, plotting, and I/O. The
  earlier calls still work but raise a `FutureWarning` and will be removed in 0.12.0
  ([#569](https://github.com/confusius-tools/confusius/pull/569)):

    | Before | Now |
    |---|---|
    | `.fusi.affine.voxel_to_world`, `.fusi.affine.set_voxel_to_world()` | [`.vd.voxel_to_world`][voxeldata.accessors.VoxelDataAccessor.voxel_to_world], [`.vd.set_voxel_to_world()`][voxeldata.accessors.VoxelDataAccessor.set_voxel_to_world] |
    | `.fusi.affine.units`, `.fusi.affine.set_units()` | [`.vd.world_units`][voxeldata.accessors.VoxelDataAccessor.world_units], [`.vd.set_world_units()`][voxeldata.accessors.VoxelDataAccessor.set_world_units] |
    | `.fusi.affine.apply()` | [`.vd.set_world_space()`][voxeldata.accessors.VoxelDataAccessor.set_world_space] for a space name, [`.vd.apply_affine()`][voxeldata.accessors.VoxelDataAccessor.apply_affine] for a matrix |
    | `.fusi.affine.to(other, via=...)` | [`.vd.get_relative_transform(other, via=...)`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform] |
    | `.fusi.affine.bounding_box`, `.fusi.affine.geometry_center` | [`.vd.bounding_box`][voxeldata.accessors.VoxelDataAccessor.bounding_box], [`.vd.geometry_center`][voxeldata.accessors.VoxelDataAccessor.geometry_center] |
    | `.fusi.affine.reindex_voxels()`, `.fusi.affine.reindex_voxels_like()` | [`.vd.reindex_voxels()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels], [`.vd.reindex_voxels_like()`][voxeldata.accessors.VoxelDataAccessor.reindex_voxels_like] |
    | `.fusi.translate()`, `.fusi.rotate()`, `.fusi.zoom()`, `.fusi.flip()` | [`.vd.translate()`][voxeldata.accessors.VoxelDataAccessor.translate], [`.vd.rotate()`][voxeldata.accessors.VoxelDataAccessor.rotate], [`.vd.zoom()`][voxeldata.accessors.VoxelDataAccessor.zoom], [`.vd.flip()`][voxeldata.accessors.VoxelDataAccessor.flip] |
    | `.fusi.origin`, `.fusi.spacing`, `.fusi.direction` | [`.vd.origin`][voxeldata.accessors.VoxelDataAccessor.origin], [`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing], [`.vd.direction`][voxeldata.accessors.VoxelDataAccessor.direction] |
    | `.fusi.spacing["time"]` | [`.vd.dt`][voxeldata.accessors.VoxelDataAccessor.dt] |
    | `.fusi.extract.with_mask()`, `.fusi.extract.with_labels()`, `.fusi.extract.unmask()` | [`.vd.extract_with_mask()`][voxeldata.accessors.VoxelDataAccessor.extract_with_mask], [`.vd.extract_with_labels()`][voxeldata.accessors.VoxelDataAccessor.extract_with_labels], [`.vd.unmask()`][voxeldata.accessors.VoxelDataAccessor.unmask] |
    | `confusius.extract.extract_with_mask()`, `extract_with_labels()`, `unmask()` | [`voxeldata.extract_with_mask()`][voxeldata.extract_with_mask], [`extract_with_labels()`][voxeldata.extract_with_labels], [`unmask()`][voxeldata.unmask] |
    | `confusius.xarray.apply_affine()`, `apply_translation()`, `apply_rotation()`, `apply_zoom()`, `apply_flip()`, `get_bounding_box()`, `get_geometry_center()`, `reindex_voxels()`, `reindex_voxels_like()` | The same functions in `voxeldata`, such as [`voxeldata.apply_affine()`][voxeldata.apply_affine] |
    | `confusius.xarray.get_relative_affine()` | [`voxeldata.get_relative_transform()`][voxeldata.get_relative_transform] |
    | `ensure_voxeldata()` | [`canonicalize_voxeldata()`][confusius.validation.canonicalize_voxeldata] |

    The deprecated functions are only importable from `confusius.extract` and
    `confusius.xarray`: the `confusius.extract.mask`, `confusius.extract.labels`, and
    `confusius.extract.reconstruction` submodules are removed, and
    `confusius.xarray.affine` no longer holds the geometry functions. The
    `FUSIAffineAccessor` and `FUSIExtractAccessor` classes are no longer importable
    from `confusius.xarray`. `check_mask_dtype` and `check_spatial_alignment` are
    removed without deprecation and now live in `voxeldata`, as
    [`voxeldata.check_mask_dtype`][voxeldata.check_mask_dtype] and
    [`voxeldata.check_spatial_alignment`][voxeldata.check_spatial_alignment].

- `ensure_mask` and `ensure_labels` are renamed
  [`canonicalize_mask`][confusius.validation.canonicalize_mask] and
  [`canonicalize_labels`][confusius.validation.canonicalize_labels], matching
  [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata].
  [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] now also
  validates its result, like `ensure_voxeldata` did, and takes the same validation
  flags, such as
  [`require_time`][confusius.validation.validate_voxeldata(require_time)], so it
  raises for invalid input such as non-monotonic time
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Space transforms live on the VoxelData index
  ([`.vd.transforms`][voxeldata.accessors.VoxelDataAccessor.transforms]) instead of
  `attrs["affines"]`, and their keys name the target space without the `world_to_`
  prefix: NIfTI headers load as `qform` and `sform`, and SCAN recordings carry `lab`,
  `probe`, and `brain`. Use
  [`.vd.assign_transforms()`][voxeldata.accessors.VoxelDataAccessor.assign_transforms]
  and [`.vd.drop_transforms()`][voxeldata.accessors.VoxelDataAccessor.drop_transforms]
  to change them. NIfTI sidecars saved with 0.10, the
  [`sform`][confusius.io.save_nifti(sform)] and
  [`qform`][confusius.io.save_nifti(qform)] arguments of
  [`save_nifti`][confusius.io.save_nifti], and the deprecated geometry functions get
  the same renaming
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Leading dimensions keep their input order:
  [`create_voxeldata`][confusius.xarray.create_voxeldata],
  [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata], and saving
  no longer move them to `(..., time, pose, k, j, i)`, and validation accepts any
  order. Multi-pose SCAN v2 files and
  [`stack_poses`][confusius.multipose.stack_poses], including chunked NIfTI loading,
  now return `(pose, time, k, j, i)`, the order of the data in memory
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`.vd`][voxeldata.accessors.VoxelDataAccessor] extraction neither fills in missing
  acquisition metadata nor validates fUSI timing; call
  [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] first when
  that is needed
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Relabel poses with
  [`.vd.assign_geometry_coords()`][voxeldata.accessors.VoxelDataAccessor.assign_geometry_coords]:
  on multi-pose data, `.assign_coords(pose=...)` no longer works, and `.reindex()`
  along `pose` no longer returns mismatched geometry. Both raise at the next geometry
  access
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`stack_poses`][confusius.multipose.stack_poses] requires every pose to carry the
  same space transform names. A transform that differs between poses is stacked per
  pose instead of taken from the first pose, and must be removed with
  [`.vd.drop_transforms()`][voxeldata.accessors.VoxelDataAccessor.drop_transforms]
  before [`consolidate_poses`][confusius.multipose.consolidate_poses]. Poses whose
  slice timing differs, including chunked NIfTI files, raise instead of giving an
  array that failed validation
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Arrays in different world units no longer combine silently: arithmetic,
  extraction,
  [`.vd.get_relative_transform()`][voxeldata.accessors.VoxelDataAccessor.get_relative_transform],
  and plot overlays or contours raise. Convert one with
  [`.vd.convert_world_units()`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Arrays with different transforms to the same space no longer combine silently:
  arithmetic and [`xr.concat`][xarray.concat] raise, as do estimators given such a
  mask, [`FirstLevelModel`][confusius.glm.FirstLevelModel] given such runs, and
  [`SecondLevelModel`][confusius.glm.SecondLevelModel] given such maps. Arithmetic
  and the GLM models dropped the transforms, and [`xr.concat`][xarray.concat] kept
  those of the first array. Make them agree with
  [`.vd.assign_transforms()`][voxeldata.accessors.VoxelDataAccessor.assign_transforms]
  or remove them with
  [`.vd.drop_transforms()`][voxeldata.accessors.VoxelDataAccessor.drop_transforms]
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`cf.save`][confusius.io.save] no longer writes to an existing Zarr store
  incrementally: `append_dim`, `region`, and `mode="a"`, `"a-"`, or `"r+"` raise.
  Save the complete array instead
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Zarr atlases, recordings with per-pose geometry, and recordings holding space
  transforms written by an earlier version must be upgraded with the
  [metadata migration script](downloads/migrate_voxeldata_zarr.py)
  (`python migrate_voxeldata_zarr.py store.zarr`, store closed). Only metadata
  changes. Without it, atlases and per-pose recordings fail to load, and other
  recordings load their space transforms with a warning until ConfUSIus 0.12.0
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Loading a Zarr store with several data variables with
  [`cf.load`][confusius.io.load] without
  [`variable`][confusius.io.load(variable)] returns the first one with a warning;
  ConfUSIus 0.12.0 will require it
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`smooth_volume`][confusius.spatial.smooth_volume] only smooths `k`, `j`, and `i`:
  a scalar [`fwhm`][confusius.spatial.smooth_volume(fwhm)] no longer smooths `pose`
  or other leading dimensions, and a
  [`fwhm`][confusius.spatial.smooth_volume(fwhm)] dict naming any other dimension
  raises
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`plot_napari`][confusius.plotting.plot_napari] and
  [`.fusi.plot.napari()`][confusius.xarray.FUSIPlotAccessor.napari] take world axis
  names in [`dim_order`][confusius.plotting.plot_napari(dim_order)], such as
  `("y", "z", "x")`, matching the axes the viewer shows. Voxel names (`k`, `j`, `i`)
  now raise; for oblique data they used to select axes of the resampled display grid
  rather than the array's own voxel axes
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).

### :sparkles: Enhancements

- [`create_voxeldata`][confusius.xarray.create_voxeldata] takes space transforms
  as [`transforms`][confusius.xarray.create_voxeldata(transforms)], and timestamps
  that depend on several dimensions, such as one series per run. Zarr round-trips
  keep both. The volume acquisition duration is only inferred from offsets between
  poses, not between runs
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Poses may have different voxel spacing:
  [`create_voxeldata`][confusius.xarray.create_voxeldata] and
  [`validate_voxeldata`][confusius.validation.validate_voxeldata] no longer require
  every pose affine to share the same spatial scale. Select a single pose before
  reading [`.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing] or calling
  [`smooth_volume`][confusius.spatial.smooth_volume] on such data
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Atlas stores written by [`save_atlas`][confusius.io.save_atlas] are VoxelData
  Dataset stores: [`voxeldata.load_dataset`][voxeldata.load_dataset] reads their
  arrays with their geometry
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- `pose` labels only need to be unique: they may be strings or unsorted numbers,
  including in [`stack_poses`][confusius.multipose.stack_poses]. Saving poses as
  NIfTI chunks still requires non-negative integers, and its error names the
  relabelling call
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).

### :bug: Fixes

- [`apply_statistical_threshold`][confusius.stats.apply_statistical_threshold] leaves
  voxels excluded by
  [`skipzero`][confusius.stats.apply_statistical_threshold(skipzero)] or
  [`skipna`][confusius.stats.apply_statistical_threshold(skipna)] out of the
  multiple-comparison correction, and accepts Dask-backed maps. They raised
  ([#601](https://github.com/confusius-tools/confusius/pull/601)).
- On oblique grids, world-coordinate selection with
  [`.sel(method="nearest")`][xarray.DataArray.sel] honours `tolerance`, accepts
  scalar labels, and raises for points outside the grid instead of matching the
  nearest edge voxel
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Arrays whose affine is axis-aligned up to single-precision noise, such as those
  loaded from a NIfTI qform, are treated as axis-aligned: they support single-axis
  and range selection by world coordinate. Selecting a range on a genuinely oblique
  grid raises an error that says so
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`plot_volume`][confusius.plotting.plot_volume] with
  [`slice_mode="pose"`][confusius.plotting.plot_volume(slice_mode)] accepts data
  whose `i` dimension was selected with a scalar index. It raised
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Acquisition durations stored as NumPy scalars, such as `np.float32`, are no longer
  ignored: [`save_nifti`][confusius.io.save_nifti] wrote the median time step as
  `FrameAcquisitionDuration` and skipped the slice-timing reference conversion, and
  multi-pose time consolidation warned that the duration was missing
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`plot_volume`][confusius.plotting.plot_volume] with a world
  [`slice_mode`][confusius.plotting.plot_volume(slice_mode)] on oblique data that
  cannot be resampled (an irregularly spaced voxel axis, or an affine singular along a
  world axis) raises a `ValueError` that says why, like
  [`plot_napari`][confusius.plotting.plot_napari], instead of an unrelated `TypeError`
  or `ZeroDivisionError`
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`plot_carpet`][confusius.plotting.plot_carpet] labels the time axis of a VoxelData
  array "Time (s)" rather than "Time in-plane (mm)"
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`save_nifti`][confusius.io.save_nifti] raises for world units a NIfTI header
  cannot declare, such as `cm` or `nm`. The file was written without a unit and
  reloaded as millimeters with unchanged numbers; convert with
  [`.vd.convert_world_units("mm")`][voxeldata.accessors.VoxelDataAccessor.convert_world_units]
  first
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`consolidate_poses`][confusius.multipose.consolidate_poses] keeps voxels at their
  world positions when a non-swept voxel dimension was flipped or strided. Its labels
  were renumbered from zero, which mirrored or rescaled the consolidated volume
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`consolidate_poses`][confusius.multipose.consolidate_poses] keeps the name of its
  input instead of renaming the result `scan_data`
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`register_volumewise`][confusius.registration.register_volumewise] accepts a slice
  selected with a scalar index, such as `data.isel(k=0)`, and returns it with the
  voxel dimension restored. It raised
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`plot_carpet`][confusius.plotting.plot_carpet] keeps every non-zero voxel of an
  integer label map. Even labels were dropped, and a map holding only even labels
  raised
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`atlas.get_meshes`][confusius.atlas.AtlasAccessor.get_meshes] with
  [`sides="left"`][confusius.atlas.AtlasAccessor.get_meshes(sides)] or
  [`sides="right"`][confusius.atlas.AtlasAccessor.get_meshes(sides)] keeps one
  hemisphere on an atlas resampled onto a grid whose voxel axes are permuted relative
  to the world axes. Every vertex was kept, duplicated
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`resample_like`][confusius.registration.resample_like] accepts a reference
  selected from a time series with a scalar index, such as `data.isel(time=0)`: the
  output keeps the moving data's own time. It raised for a moving time series, and
  gained the reference's scalar `time` otherwise
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- An atlas can be resampled with a B-spline, or with a displacement field on another
  grid, and saved.
  [`atlas.resample_like`][confusius.atlas.AtlasAccessor.resample_like] raised an
  unrelated error about voxel grid shapes, and
  [`save_atlas`][confusius.io.save_atlas] one about conflicting dimension sizes after
  [`atlas.resample`][confusius.atlas.AtlasAccessor.resample]
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity] with a
  [`spatial_kernel`][confusius.iq.process_iq_to_axial_velocity(spatial_kernel)]
  larger than the volume filters with the largest odd kernel that fits each axis,
  without SciPy warning that the kernel exceeds the volume extent. Even axis sizes
  got a kernel one voxel too large
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`create_voxeldata`][confusius.xarray.create_voxeldata] raises an error asking for
  [`dt`][confusius.xarray.create_voxeldata(dt)] or
  [`volume_acquisition_duration`][confusius.xarray.create_voxeldata(volume_acquisition_duration)]
  when it can't infer the volume acquisition duration, such as from a single
  timestamp, instead of reporting that the `time` coordinate lacks
  `volume_acquisition_duration`
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- [`register_volume`][confusius.registration.register_volume] and
  [`register_volumewise`][confusius.registration.register_volumewise] with
  [`initialization="center_moments"`][confusius.registration.register_volume(initialization)]
  align centers of mass of the original intensities, so
  [`fixed_intensity_scaling="db"`][confusius.registration.register_volume(fixed_intensity_scaling)]
  and
  [`moving_intensity_scaling="db"`][confusius.registration.register_volume(moving_intensity_scaling)]
  no longer pull the initial alignment towards dim voxels. They now warn when inputs
  contain negative values, such as data already in dB
  ([#651](https://github.com/confusius-tools/confusius/pull/651)).
- [`plot_carpet`][confusius.plotting.plot_carpet] keeps one-frame events such as
  motion spikes visible when it downsamples long recordings: each block of frames
  shows its value of largest magnitude instead of only its first frame
  ([#647](https://github.com/confusius-tools/confusius/pull/647)).
- Hovering a plot drawn from a label map or mask that holds NaN or infinite values,
  such as a mask resampled with NaN fill, no longer raises; those voxels show no
  label ([#648](https://github.com/confusius-tools/confusius/pull/648)).
- [`load_nifti`][confusius.io.load_nifti] re-expresses the space transforms kept in
  the JSON sidecar, such as the `lab` and `probe` transforms of SCAN data, relative to
  the world space it loads. Before, a file saved with an `sform` transform reloaded
  them unchanged, relative to the wrong world space. Files saved by ConfUSIus 0.10.0
  or earlier with both an `sform` transform and sidecar transforms still hold the old
  values: load them, right-multiply each sidecar transform by
  [`da.vd.transforms["qform"]`][voxeldata.accessors.VoxelDataAccessor.transforms],
  and save them again
  ([#666](https://github.com/confusius-tools/confusius/pull/666)).
- [`plot_napari`][confusius.plotting.plot_napari] and the napari plugin draw volumes
  with reversed axes, such as after a flip or a 180° rotation, at their world position
  and orientation. The `scale` of these layers is negative along reversed axes
  ([#667](https://github.com/confusius-tools/confusius/pull/667)).

### :books: Documentation

- The Working with Xarray page is now a short introduction to Xarray for new users,
  with accessor tables pointing to the relevant ConfUSIus and VoxelData guides
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The Input/Output guide is shorter and follows The VoxelData Model and Working with
  Xarray in the user guide. Saving multi-pose data to NIfTI is explained under Saving
  to NIfTI ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The Visualization guide is easier to read and ends with a table of the plotting
  functions
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The Multi-Pose Imaging guide describes the pose rules of the VoxelData model and
  lists which operations need a single pose first
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The home page shows the DOI badge of the ConfUSIus preprint and the quick start
  before the features, and its quick start code reproduces the figure next to it.
  Documentation for AI assistants is now only in the Agents guide
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Each example page lists the ConfUSIus functions and classes it uses, linked to the
  API reference, and each API entry shows the examples that use it as cards
  ([#519](https://github.com/confusius-tools/confusius/pull/519)).

### :wrench: Maintenance

- Adding the `docs-preview` label deploys a PR preview again, and a nightly job
  deletes previews of closed PRs and of PRs without the label
  ([#638](https://github.com/confusius-tools/confusius/pull/638)).
- Releases are published to PyPI from the release tag, and the release documentation
  is deployed only after linting and tests pass
  ([#603](https://github.com/confusius-tools/confusius/pull/603)).
- The documentation is deployed to the
  [confusius-tools.github.io](https://github.com/confusius-tools/confusius-tools.github.io)
  repository, the renamed `confusius-docs`
  ([#641](https://github.com/confusius-tools/confusius/pull/641)).
- The examples gallery is built with the
  [zallery](https://github.com/confusius-tools/zallery) package, extracted from
  ConfUSIus ([#519](https://github.com/confusius-tools/confusius/pull/519)).
- The test suite checks results against reference implementations (nilearn, SciPy,
  scikit-learn, SimpleITK) instead of shapes, drops duplicated tests and tests of
  behavior VoxelData owns, and runs in about a third less time; pre-commit now also
  lints and type-checks the tests
  ([#627](https://github.com/confusius-tools/confusius/pull/627)).

### :frame_photo: Napari plugin

- The registration panel's modes are renamed **Align layers** (formerly "Between
  scans") and **Correct motion** (formerly "Within-scan")
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Zarr stores holding several variables, such as atlases, open as one layer per
  variable from the Data I/O panel, drag and drop, and the `confusius` command,
  with label maps on top. A nonlinear atlas's displacement field isn't shown. Only
  the first variable was opened
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Saving keeps edits painted on a Labels layer opened from a boolean mask or from a
  label map with an oblique affine, which were silently dropped. The Data I/O panel
  also keeps oblique data on its own grid, as **File > Save Selected Layer** does,
  instead of saving the resampled copy shown in the viewer
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Labels drawn in napari on data in micrometers are saved in `um`, the unit name
  ConfUSIus uses, instead of `µm`. Saved to NIfTI, they lost their unit and reloaded
  as millimeters
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The registration panel lists only Image layers as moving and fixed images. Labels
  layers, such as an atlas opened from a file or a mask drawn in the viewer, were
  offered too; they remain available as masks
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Closing the QC Plots dock, or the viewer, right after the dock opens no longer
  raises an error about a deleted object
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Closing the viewer while the Signal Plot is docked no longer raises errors about
  deleted Qt objects
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- Signals exported from the signal plot name their first column after the plot's
  x-axis dimension, such as `component`, instead of always `time`
  ([#569](https://github.com/confusius-tools/confusius/pull/569)).
- The signal plot always shows the x-axis cursor, so traces show the current slider
  position; the **Show x-axis cursor** option is gone
  ([#650](https://github.com/confusius-tools/confusius/pull/650)).
- The registration panel uses the latest edits to fixed and moving masks, including
  masks drawn on cropped or strided images. It now flags masks on a different grid
  before registration starts
  ([#670](https://github.com/confusius-tools/confusius/pull/670)).

## 0.10.0

Released 2026-11-27.

### :boom: Breaking changes

- IQ processing functions and their xarray accessors now require window widths,
  strides, filter cutoffs, masks, and other optional settings to be passed by
  keyword. This also applies to the required window settings in
  [`compute_processed_volume_timings`][confusius.iq.compute_processed_volume_timings].
  For example, use `iq.fusi.iq.process_to_bmode(bmode_window_width=300)`
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- Custom [`process_iq_blocks`][confusius.iq.process_iq_blocks] calls now require
  `output_shape` and `output_dtype` for one processing window. Callbacks must return
  NumPy arrays matching both declarations and retain the leading output-time axis.
  Execution options are keyword-only, non-temporal axes are inferred automatically,
  and callback settings must be bound with `functools.partial` instead of forwarded
  keywords. The Dask-specific `drop_axis` and `new_axis` options are removed
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- [`compute_axial_velocity_volume`][confusius.iq.compute_axial_velocity_volume],
  [`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity], and
  the corresponding xarray accessor now default `spatial_kernel` to `1`, disabling
  spatial median filtering unless requested
  ([#576](https://github.com/confusius-tools/confusius/pull/576)).
- `get_bounding_box` and
  `.fusi.affine.bounding_box` now
  return a dictionary mapping world coordinate names to `(min, max)` bounds instead
  of a DataArray. Access bounds with `bbox["z"]` instead of `.sel`; pose-dependent
  data now returns one box enclosing all poses, so select a pose first for its own
  box ([#556](https://github.com/confusius-tools/confusius/pull/556)).
- [`plot_stat_map`][confusius.plotting.plot_stat_map] and
  [`plot_matrix`][confusius.plotting.plot_matrix] default to the `"berlin"`
  colormap for signed data on dark backgrounds (`"coolwarm"` stays the default on
  light ones), judged from `bg_color`
  ([#518](https://github.com/confusius-tools/confusius/pull/518)).
- Seed-based correlation maps, decomposition maps, GLM contrast maps and
  [`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity] outputs
  carry `attrs["cmap"] = "berlin"`, the colormap
  [`plot_volume`][confusius.plotting.plot_volume] and
  [`plot_napari`][confusius.plotting.plot_napari] draw them with
  ([#518](https://github.com/confusius-tools/confusius/pull/518)).
- `plot_napari` and its xarray accessors always return `(viewer, layers)`;
  use `viewer, [layer] = ...` for single-layer results
  ([#562](https://github.com/confusius-tools/confusius/pull/562)).
- Python 3.11 is no longer supported; ConfUSIus now requires Python 3.12 or newer,
  following BrainGlobe's move to Python 3.12-3.14 and
  [SPEC 0](https://scientific-python.org/specs/spec-0000/)
  ([#561](https://github.com/confusius-tools/confusius/pull/561)).

### :sparkles: Enhancements

- Control Butterworth clutter-filter padding with `padtype`/`padlen`, also exposed
  as `butterworth_padtype`/`butterworth_padlen` in IQ processing functions and
  accessors. Existing defaults remain unchanged
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- Tune execution batching in
  [`process_iq_blocks`][confusius.iq.process_iq_blocks] with `windows_per_task`,
  independently of scientific window sizes. Existing overlap-safe defaults remain
  unchanged ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- Stream the Landemard beamformed IQ sample lazily and open HTTP(S) Zarr stores with
  `cf.load`, including stores that require query parameters on each request
  ([#576](https://github.com/confusius-tools/confusius/pull/576)).
- New [`ThresholdedColormap`][confusius.plotting.ThresholdedColormap], the gray-banded
  colormap stat maps are drawn with, which remembers its source colormap and
  threshold and can be rebuilt on another colormap with `with_source`
  ([#518](https://github.com/confusius-tools/confusius/pull/518)).
- Load multi-pose arrays split into several NIfTI files using `{chunk}` in the filename,
  stacking them along `pose` in numeric chunk order while preserving geometry and timing
  ([#564](https://github.com/confusius-tools/confusius/pull/564)).
- Add [`convert_from_nifti`][confusius.io.convert_from_nifti] and
  [`convert_to_nifti`][confusius.io.convert_to_nifti] to convert directly between
  VoxelData and NiBabel NIfTI images without a temporary file. Conversion returns
  fUSI-BIDS metadata alongside the image to preserve timing and named extra dimensions.
  Conversion to NIfTI is also available on the `.fusi` accessor,
  as [`data.fusi.to_nifti`][confusius.xarray.FUSIAccessor.to_nifti]
  ([#421](https://github.com/confusius-tools/confusius/pull/421)).
- Add `apply_translation`,
  `apply_rotation`,
  `apply_zoom` and
  `apply_flip`, plus the matching `.fusi.translate()`,
  `.fusi.rotate()`, `.fusi.zoom()` and `.fusi.flip()` accessor methods, to move
  VoxelData in world space without resampling
  ([#556](https://github.com/confusius-tools/confusius/pull/556)).
- Add `get_geometry_center` and
  `.fusi.affine.geometry_center`
  to get the world-space center of a VoxelData array
  ([#556](https://github.com/confusius-tools/confusius/pull/556)).
- Save multi-pose VoxelData arrays to separate NIfTI files and JSON sidecars with a
  `{chunk}` filename template, preserving each pose's geometry and timing
  ([#579](https://github.com/confusius-tools/confusius/pull/579)).

### :zap: Performance

- Automatic NIfTI chunks follow disk order, reducing fragmented reads on network
  drives. Large 2D and 3D images split along their slowest axes first, and
  4D through 7D files group complete spatial volumes
  ([#597](https://github.com/confusius-tools/confusius/pull/597)).
- IQ processing and cumulative-energy threshold calibration construct their Dask
  graphs without reading IQ samples, including for Zarr recordings opened with
  `chunks=None`. Processing reuses existing Dask chunks or the storage chunk sizes
  when available. NumPy-backed inputs share their sample buffer with the pending
  computation, avoiding a full recording copy. Keep the samples unchanged until
  computation finishes ([#586](https://github.com/confusius-tools/confusius/pull/586)).

### :bug: Fixes

- `resample_time` and `resample_to_uniform_time` now require one timestamp per
  timepoint along the `time` dimension. For multi-pose recordings with a
  `(time, pose)`-shaped `time` coordinate, resample the poses onto a shared grid with
  [`correct_slice_timings`][confusius.multipose.correct_slice_timings]
  ([#424](https://github.com/confusius-tools/confusius/pull/424)).
- Signal Butterworth filtering checks the actual padding requirement, accepting
  short signals with custom or disabled padding and accounting correctly for
  odd-order and band-pass filters. Dask-backed results report the filtered dtype
  before computation. Both signal and IQ Butterworth filters require a positive
  filter order when filtering is requested
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- IQ window counting avoids integer overflow on long recordings, and axial
  velocity calculations use consistent precision across integer lag types
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- Adaptive SVD filtering retains consistent output precision even when a window
  selects no clutter components, preventing other windows from being silently
  downcast during Dask assembly
  ([#586](https://github.com/confusius-tools/confusius/pull/586)).
- SVD clutter filters and cumulative-energy threshold calibration now raise `ValueError`
  when a supplied mask selects no voxels, preventing silently unfiltered outputs or
  invalid thresholds. Omitting the mask still uses all voxels
  ([#576](https://github.com/confusius-tools/confusius/pull/576)).
- [`plot_motion_diagnostics`][confusius.plotting.plot_motion_diagnostics] draws the
  iteration count in a darker turquoise, readable on light backgrounds
  ([#518](https://github.com/confusius-tools/confusius/pull/518)).
- `apply_affine` and
  `reindex_voxels` now accept scalar-indexed VoxelData
  arrays and restore the indexed voxel dimension in their result. `inplace=True` raises a
  `ValueError` on such arrays
  ([#558](https://github.com/confusius-tools/confusius/pull/558)).
- [`load_nifti`][confusius.io.load_nifti] and
  [`convert_from_nifti`][confusius.io.convert_from_nifti] declare the dtype of scaled
  values (`scl_slope`/`scl_inter`) and size `"auto"` chunks for it
  ([#421](https://github.com/confusius-tools/confusius/pull/421)).
- NIfTI round trips preserve the order of extra dimensions. Saving with both transform
  codes explicitly set to zero preserves those codes on disk. Slice timing respects the
  NIfTI slice axis and the acquisition duration's units, and zero-delay BIDS chunks
  include `DelayAfterTrigger`
  ([#421](https://github.com/confusius-tools/confusius/pull/421)).

### :books: Documentation

- Add a beamformed IQ processing example covering B-mode, power Doppler, and axial
  velocity ([#576](https://github.com/confusius-tools/confusius/pull/576)).
- Cite the ConfUSIus preprint as the preferred reference, link to the Zenodo software
  archive, and simplify dataset and template citations
  ([#565](https://github.com/confusius-tools/confusius/pull/565)).
- Add the [Transforms 101](examples/_built/io/transforms_101.md) example, which shows
  how to translate, rotate and zoom a VoxelData array and what the `center` argument
  does ([#556](https://github.com/confusius-tools/confusius/pull/556)).
- Added the [Use nilearn on a VoxelData
  array](examples/_built/interoperability/nilearn.md) example, which shows how to use
  [`convert_from_nifti`][confusius.io.convert_from_nifti] and
  [`convert_to_nifti`][confusius.io.convert_to_nifti] for easier interoperability
  with [nilearn](https://nilearn.github.io)
  ([#421](https://github.com/confusius-tools/confusius/pull/421)).
- Link the [online explorer](https://confusius-datasets.s3.amazonaws.com/index.html)
  of the dataset collection from the [datasets guide](user-guide/datasets.md) and the
  dataset collection example
  ([#598](https://github.com/confusius-tools/confusius/pull/598)).

### :wrench: Maintenance

- Documentation deployments share identical images across versions and previews.
  PR previews are now opt-in via the `docs-preview` GitHub label and refresh
  automatically after successful documentation builds
  ([#581](https://github.com/confusius-tools/confusius/pull/581)).
- The examples gallery runs each example once and renders its light and dark
  figures from that single run
  ([#518](https://github.com/confusius-tools/confusius/pull/518)).
- [`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] now uses
  BrainGlobe's public lazy-loading API instead of reimplementing its Zarr internals,
  so atlas arrays stay lazy without depending on private upstream code
  ([#377](https://github.com/confusius-tools/confusius/issues/377)).
- Test that every function in the napari plugin manifest can be imported
  ([#555](https://github.com/confusius-tools/confusius/pull/555)).
- Use the released xarray 2026.9.0 instead of a git pin now that it ships the
  required fixes ([#559](https://github.com/confusius-tools/confusius/pull/559)).

### :frame_photo: Napari plugin

- Switching image layers in Signals mouse mode now redraws the voxel trace once,
  avoiding repeated reads from lazily loaded images
  ([#596](https://github.com/confusius-tools/confusius/pull/596)).
- Videos open in a separate, time-synchronized viewer with their own layer list. Load
  recordings and videos from **Data I/O**
  ([#521](https://github.com/confusius-tools/confusius/pull/521)).
- `confusius --video PATH` opens a video without a data file
  ([#521](https://github.com/confusius-tools/confusius/pull/521)).
- Fix video synchronization with recordings timed in milliseconds or microseconds
  ([#521](https://github.com/confusius-tools/confusius/pull/521)).
- Open multipose arrays as one positioned layer per pose in `plot_napari`, its
  xarray accessors, and the CLI, with pose values in layer names
  ([#562](https://github.com/confusius-tools/confusius/pull/562)).
- Align the layer selectors in **Data I/O** with the output path on macOS
  ([#592](https://github.com/confusius-tools/confusius/pull/592)).

## 0.9.0

Released 2026-10-31.

### :boom: Breaking changes

- Iconeus SCAN world coordinates are now computed from a modified Iconeus laboratory
  frame, reordered to `(z, y, x)` and rotated by 90 degrees about the axial axis. This
  aligns typical coronal recordings have `z` elevation, `y` depth, and `x` lateral.
  [`load_bps`][confusius.io.load_bps] applies the same modification so the resulting
  affine can be composed with the modified laboratory space
  ([#526](https://github.com/confusius-tools/confusius/pull/526)).
- `convert_echoframe_dat_to_zarr` was removed. EchoFrame DAT files load lazily with
  [`confusius.load`][confusius.load], so save them with
  [`confusius.save`][confusius.save] using the I/O guide's conversion recipes for
  measured time coordinates and sharding. The EchoFrame loader no longer stores
  `n_volumes_per_block` in attrs; use `data.chunks[0]` for acquisition block sizes
  ([#551](https://github.com/confusius-tools/confusius/pull/551)).
- Iconeus SCAN metadata now uses fUSI-BIDS field names and units:
  `iconeus_scan_mode` becomes `iconeus_acquisition_mode`, `imaging_depth` becomes
  `depth`, and `probe_center_frequency`/`transmit_frequency` are reported in hertz.
  Nonstandard scanner metadata now consistently uses the `iconeus_` prefix,
  including probe model numbers, ADC sampling frequency (in native MHz),
  stimulation toggle times, filter types, SVD cutoffs, and velocity-band limits
  ([#548](https://github.com/confusius-tools/confusius/pull/548)).
- Fix matrix initialization incorrectly allowing full affine optimization for
  rigid/translation registration. Refinement now respects the requested transform;
  in 3D, use 6 rigid or 3 translation optimizer weights instead of 12. Results may differ
  ([#547](https://github.com/confusius-tools/confusius/pull/547)).
- Matrix-initialized rigid/affine registration now optimizes around the fixed image's
  physical center rather than the world origin. Initial alignment is unchanged,
  but convergence and final results may differ; recheck tuned optimizer settings
  ([#543](https://github.com/confusius-tools/confusius/pull/543)).
- [`compute_dvars`][confusius.qc.compute_dvars] now defaults to median-based relative
  DVARS, following the empirical baseline estimator recommended by Afyouni and Nichols
  (2018). The median is less sensitive to unusually large DVARS values, and their
  simulations found it reliable under heterogeneous voxel variances. The previous
  mean-SD normalization used in 0.8.0 and earlier has been removed. Choose
  `baseline_estimator="ar1"` for the alternative RMS-based model baseline. **Existing
  DVARS thresholds must be adjusted for the new normalization**. The `standardize`
  argument was removed: use `variant="raw"` instead of `standardize=False`. The first
  output value is now `NaN` for all variants and estimators. Robust SDs retain lower
  IQR interpolation, following Nipype's FSL-compatible convention also used by
  fMRIPrep. All variants preserve Dask laziness. Relative DVARS and unnormalized raw
  DVARS reduce spatial blocks; raw
  intensity normalization gathers the full recording at compute time to preserve the
  exact global median ([#540](https://github.com/confusius-tools/confusius/pull/540)).
- Use
  [`fetch_template_brunner_grillet_2021`][confusius.datasets.fetch_template_brunner_grillet_2021]
  instead of `fetch_template_huang_2025` for the vascular mouse template. The fetcher
  uses the published Brunner, Grillet 2021 release, with paper and dataset citations
  and a CC BY 4.0 license. Voxel values and Allen-grid geometry are unchanged;
  downloads use a new `brunner-grillet-2021-template` cache directory
  ([#517](https://github.com/confusius-tools/confusius/pull/517)).
- Rename `labels_from_layer` to `extract_labels_from_layer`, including the
  `.fusi.plot` accessor
  ([#512](https://github.com/confusius-tools/confusius/pull/512)).
- Atlas Datasets use `template` instead of `reference`, matching BrainGlobe's naming.
  Use `atlas.atlas.template` or `atlas["template"]`; update custom atlas Datasets and
  regenerate previously saved atlas stores
  ([#510](https://github.com/confusius-tools/confusius/pull/510)).
- [`plot_napari`][confusius.plotting.plot_napari] and its `data.fusi.plot.napari()`
  and `data.fusi.plot()` accessors default to `layer_type="auto"` instead of
  `"image"`: integer and boolean data open as a labels layer,
  other data as an image layer. Pass `layer_type="image"` to display integer data
  as an image ([#504](https://github.com/confusius-tools/confusius/pull/504)).

### :sparkles: Enhancements

- [`load_scan`][confusius.io.load_scan] stores `world_to_lab` (the identity, since
  lab space is the world space) and `world_to_probe` affines in `attrs["affines"]`,
  so `da.fusi.affine.apply("world_to_probe")` switches to the first pose's probe
  space (`z` elevation, `y` depth, `x` lateral) and `apply("world_to_lab")` returns
  to lab space ([#526](https://github.com/confusius-tools/confusius/pull/526)).
- Add Agent Skills support with `confusius skills list` and `confusius skills install`.
  The first skill, `confusius-load-data`, helps agents load custom data into `VoxelData`
  ([#539](https://github.com/confusius-tools/confusius/pull/539)).
- [`confusius.load`][confusius.load] now loads compounded Iconeus RAW/HRAW
  beamformed IQ files as lazy VoxelData arrays, preserving acquisition blocks as
  Dask chunks ([#548](https://github.com/confusius-tools/confusius/pull/548)).

### :zap: Performance

- [`plot_napari`][confusius.plotting.plot_napari] opens labels data carrying an
  `rgb_lookup` attribute, such as atlas annotations, faster by building the
  colormap from the lookup instead of scanning the whole volume
  ([#504](https://github.com/confusius-tools/confusius/pull/504)).

### :bug: Fixes

- SCAN v2 files negate the stored probe-pose Euler angles when loading
  so their lab-space world coordinates match SCAN v1 for the same
  acquisition ([#526](https://github.com/confusius-tools/confusius/pull/526)).
- Labels painted over oblique or sheared data in napari now return to the original
  reference voxel grid using nearest-neighbor interpolation, rather than retaining
  the display grid or being assigned incorrect geometry. The drawing documentation
  explains interpolation limits and recommends an existing axis-aligned frame
  ([#512](https://github.com/confusius-tools/confusius/pull/512)).
- Fetching a cached BrainGlobe atlas no longer warns or checks the network repeatedly
  for regions with no upstream mesh, such as Allen mouse RSPd4. Mesh availability is
  remembered per annotation-set version; available meshes deleted locally are still
  downloaded again ([#508](https://github.com/confusius-tools/confusius/pull/508)).

### :books: Documentation

- Document how to convert EchoFrame DAT and Iconeus RAW recordings to Zarr with
  [`confusius.load`][confusius.load] and [`confusius.save`][confusius.save], including
  measured time coordinates, sharding, and memory-bounded writes
  ([#551](https://github.com/confusius-tools/confusius/pull/551)).
- The documentation site publishes [`llms.txt`](https://confusius.tools/latest/llms.txt)
  and `llms-full.txt` for AI assistants, along with a Markdown copy of every page
  and a "Copy as Markdown" button in the page header
  ([#513](https://github.com/confusius-tools/confusius/pull/513)).

### :frame_photo: Napari plugin

- Boolean arrays open as labels layers
  ([#504](https://github.com/confusius-tools/confusius/pull/504)).
- Files opened with **File > Open** or by drag-and-drop now display the same way as
  with [`plot_napari`][confusius.plotting.plot_napari]: complex data shows its
  magnitude, reversed axes are shown in ascending order, a last axis of length 3 or 4
  is never read as RGB colors, and image layers use napari's default blending
  ([#549](https://github.com/confusius-tools/confusius/pull/549)).
- Iconeus RAW files open from the Data I/O panel, the `confusius` command, **File >
  Open**, or by drag-and-drop, when their `.hraw` metadata file is in the same folder
  ([#549](https://github.com/confusius-tools/confusius/pull/549)).

## 0.8.0

Released 2026-10-13.

### :boom: Breaking changes

- Dataset and template fetchers now download immutable, SHA-256-verified releases
  from S3, with hosting sponsored by AWS Open Data, instead of OSF or the Edmond
  archive. Releases are cached under `<recipe>/<version>/`; `refresh=True` selects
  the latest published release without overwriting earlier versions. Delete old
  OSF dataset/template cache directories and fetch again to reclaim space and use
  the new layouts. Only remove downloaded collection caches under your `data_dir`,
  `CONFUSIUS_DATA`, or platform cache directory—not personal recordings, analysis
  outputs, or BrainGlobe caches. Angiography datatype directories and filters now
  use `susi` instead of `angio`, and the Huang template filename uses `2025`
  ([#490](https://github.com/confusius-tools/confusius/pull/490)).
- fUSI-BIDS metadata now follows draft v0.0.14: renamed frequency/voltage fields,
  including internal attributes `probe_central_frequency` → `probe_center_frequency`
  and `probe_voltage` → `transmit_voltage`, updated probe/virtual-source validation,
  and removal of redundant integration-stride attributes for Power Doppler,
  B-mode, and axial velocity. JSON processing windows use milliseconds, including
  ConfUSIus-prefixed B-mode and axial-velocity durations; internal attributes use
  the time coordinate's units. JSON acquisition timing remains in seconds.
  No legacy JSON aliases or automatic legacy-unit detection are provided
  ([#486](https://github.com/confusius-tools/confusius/pull/486)).
- [`resample_volume`][confusius.registration.resample_volume] and
  [`resample_like`][confusius.registration.resample_like]'s `interpolation`
  parameter defaults to `"auto"` instead of `"linear"`: `"nearest"` is picked for
  integer-dtype data (e.g. atlas region labels) and `"linear"` otherwise, so
  resampling an integer mask no longer silently blends label values unless
  `interpolation` is explicitly overridden
  ([#436](https://github.com/confusius-tools/confusius/pull/436)).
- [`register_volumewise`][confusius.registration.register_volumewise]'s
  `intensity_scaling` is renamed to `moving_intensity_scaling`, and a new
  `fixed_intensity_scaling` scales a user-provided `fixed` volume separately (only
  allowed together with `fixed`; it defaults to `moving_intensity_scaling`). Both are
  now also exposed on `data.fusi.register.volumewise`
  ([#437](https://github.com/confusius-tools/confusius/pull/437)).
- [`get_meshes`][confusius.atlas.AtlasAccessor.get_meshes] /
  [`get_atlas_meshes`][confusius.atlas.get_atlas_meshes] take `regions`/`sides` instead of
  `region`/`side` and return a `{acronym: (vertices, faces)}` dict with one entry per
  requested region, under `_L`/`_R`-suffixed keys for single-hemisphere requests
  ([#448](https://github.com/confusius-tools/confusius/pull/448)).
- [`load_scan`][confusius.io.load_scan] stores SCAN v2 probe aperture as
  `probe_aperture` instead of `probe_elevation_aperture`, so BIDS sidecars export
  it as `ProbeAperture`
  ([#478](https://github.com/confusius-tools/confusius/pull/478)).
- [`load_scan`][confusius.io.load_scan] stores the SCAN v1 acquisition date as
  `iconeus_datetime` in ISO 8601 format (e.g. `2021-10-22T14:14:12+00:00`),
  matching SCAN v2, instead of `iconeus_date`
  ([#478](https://github.com/confusius-tools/confusius/pull/478)).

### :sparkles: Enhancements

- [`load_scan`][confusius.io.load_scan] now supports SCAN v2 `4Dscan` recordings
  acquired with the Iconeus IcoPrime-4D MultiArray probe, preserving multi-pose
  geometry and acquisition timing
  ([#478](https://github.com/confusius-tools/confusius/pull/478)).
- Masks are no longer required to be strictly boolean dtype: any binary numeric mask
  (0 and at most one non-zero value, e.g. `{0, 1}` or `{0.0, 5.0}`) is now accepted
  and coerced to boolean, covering masks written by tools without a boolean dtype
  (e.g. FSL/NiBabel NIfTI masks stored as float)
  ([#418](https://github.com/confusius-tools/confusius/pull/418)).
- [`register_volumewise`][confusius.registration.register_volumewise] and
  `data.fusi.register.volumewise` accept a `fixed` VoxelData volume (for example the
  mean of a few low-motion frames) to register every frame to, as an alternative to
  `reference_time` ([#436](https://github.com/confusius-tools/confusius/pull/436)).
- [`FirstLevelModel`][confusius.glm.FirstLevelModel] accepts `show_progress=True` to
  display a progress bar over the runs being fitted
  ([#442](https://github.com/confusius-tools/confusius/pull/442)).
- New `get_bounding_box`, also available as
  `data.fusi.affine.bounding_box`,
  returning a VoxelData array's world-space bounding box enclosing the full extent of
  its voxels, one per pose for pose-dependent geometry
  ([#446](https://github.com/confusius-tools/confusius/pull/446)).
- [`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] downloads every
  region mesh in one batched call on the first fetch, so meshes are available offline
  afterwards ([#448](https://github.com/confusius-tools/confusius/pull/448)).

### :zap: Performance

- EchoFrame DAT loading is faster and uses less resident memory by reopening
  read-only memory maps per Dask chunk instead of copying each acquisition block,
  addressing slow DAT-based IQ processing
  ([#479](https://github.com/confusius-tools/confusius/issues/479)). SCAN v2 uses the
  same worker-side reader, keeping payloads lazy without caching whole-file mappings
  ([#478](https://github.com/confusius-tools/confusius/pull/478)).
- `fetch_brainglobe_atlas`'s `reference`/`annotation` are now backed by lazy
  `dask.array.Array` data instead of being eagerly materialized to
  `numpy.ndarray` at fetch time, since `BrainGlobeAtlas`'s v3 API forces this
  even when only metadata or a small region is needed
  ([#415](https://github.com/confusius-tools/confusius/pull/415)).
- [`FirstLevelModel.fit`][confusius.glm.FirstLevelModel.fit] is roughly twice as fast,
  with the larger gain on the default `noise_model="ar1"`
  ([#442](https://github.com/confusius-tools/confusius/pull/442)).
- [`get_atlas_meshes`][confusius.atlas.get_atlas_meshes] with `clip=True` no longer
  materializes the full world-coordinate grid of an oblique atlas
  ([#446](https://github.com/confusius-tools/confusius/pull/446)).

### :bug: Fixes

- Nunez-Elizalde dataset task and acquisition filters now retain session-level
  derivatives without those entities, including registered atlas labels needed
  by the GUI documentation images
  ([#490](https://github.com/confusius-tools/confusius/pull/490)).
- [`resample_volume`][confusius.registration.resample_volume] and
  [`register_volume`][confusius.registration.register_volume] now raise a `ValueError`
  when `fill_value` cannot be represented as an integer, but `moving` is an
  integer-dtype ([#481](https://github.com/confusius-tools/confusius/pull/481)).
- [`register_volume`][confusius.registration.register_volume]'s live progress plot no
  longer draws every slice in the composite overlay for volumes with many slices,
  which made the mosaic slow to render and hard to read. The composite now shows at
  most 9 evenly spaced slices by default (a 3x3 grid), configurable via the new
  `max_composite_slices` parameter (`None` restores the previous behaviour of
  plotting every slice)
  ([#368](https://github.com/confusius-tools/confusius/issues/368)).
- [`consolidate_poses`][confusius.multipose.consolidate_poses]'s regularity check no
  longer rejects realistic stage jitter on small pose steps (e.g. a 100 um step
  previously tolerated only ~1 um of jitter under a pure 1% relative tolerance). The
  check now combines a new `atol` parameter (default: 5 um, converted to the array's own
  world units) with `rtol`, matching typical stepper-motor stage repeatability at small
  step sizes while keeping `rtol` in control at larger ones
  ([#363](https://github.com/confusius-tools/confusius/issues/363)).
- [`plot_stat_map`][confusius.plotting.plot_stat_map] and
  [`plot_matrix`][confusius.plotting.plot_matrix] now honor a `vmin` or `vmax` passed
  on its own under `auto_range=True`: a lone bound sets the symmetric range to
  `[-|bound|, |bound|]`
  ([#445](https://github.com/confusius-tools/confusius/pull/445)).
- [`FirstLevelModel.compute_contrast`][confusius.glm.FirstLevelModel.compute_contrast]
  no longer emits a divide-by-zero `RuntimeWarning` on recordings containing voxels with
  no variance over time, such as those outside the recorded field of view
  ([#442](https://github.com/confusius-tools/confusius/pull/442)).
- `apply_affine` keeps the applied key in
  `.attrs["affines"]` as the identity when the affine is given by key
  ([#463](https://github.com/confusius-tools/confusius/pull/463)).
- `convert_echoframe_dat_to_zarr` now preserves time coordinate attributes when
  passing `block_times` ([#473](https://github.com/confusius-tools/confusius/pull/473)).

### :books: Documentation

- Docs now build with Zensical 0.0.69 (up from 0.0.55), which validates cross-reference
  links in strict mode; the broken autoref links that surfaced are fixed, and docstring
  types such as `xarray.DataArray` link to the xarray docs instead of resolving to the
  `confusius.xarray` subpackage
  ([#500](https://github.com/confusius-tools/confusius/pull/500)).

### :frame_photo: Napari plugin

- Renaming a layer now immediately updates selectors in Registration, Signals,
  Quality Control, Video, and Data → Save without changing the selected layer
  ([#493](https://github.com/confusius-tools/confusius/pull/493)).
- The registration panel's within-scan mode can register every frame to a fixed
  layer, with its own intensity scaling, as an alternative to a reference time index
  ([#376](https://github.com/confusius-tools/confusius/issues/376)).
- The signal plotter's mouse source now updates when Shift is pressed while the
  cursor is already resting on a voxel, not only while moving; a live signal
  (mouse voxel, a point, or a label region) can now be pinned so it persists
  across source-mode switches instead of being dropped, reusable wherever stored
  signals are — imported and pinned signals now share one concept
  (`StoredSignal`) throughout the signal store, plotter, and manager
  ([#429](https://github.com/confusius-tools/confusius/pull/429)).
- Mouse-driven signal plotting no longer lags or jitters on large recordings —
  updates are now throttled to the display refresh rate instead of running
  unbounded on every raw mouse-move event
  ([#429](https://github.com/confusius-tools/confusius/pull/429)).
- A DVARS trace computed in the Quality Control panel is now plotted in the
  Signals panel as a stored signal, opening that plot if needed, instead of in a
  separate QC plot tab
  ([#429](https://github.com/confusius-tools/confusius/pull/429)).

## 0.7.1

Released 2026-09-16.

### :zap: Performance

- [`compute_compcor_confounds`][confusius.signal.compute_compcor_confounds] no
  longer computes a full SVD, extracting components several times faster on
  large recordings or broad noise masks
  ([#434](https://github.com/confusius-tools/confusius/pull/434)).

### :books: Documentation

- Fixed Rich table alignment in gallery examples while preserving wrapped citations
  ([#490](https://github.com/confusius-tools/confusius/pull/490)).
- Added a Dataset Collection tour covering public S3 releases, fUSI-BIDS metadata,
  verified subset downloads, a structural image preview, and links to worked
  analyses, with footnote links from the other examples
  ([#490](https://github.com/confusius-tools/confusius/pull/490)).
- Clarified when to use `.compute()` or `.persist()` before repeated partial reads from
  gzip-compressed NIfTI files
  ([#441](https://github.com/confusius-tools/confusius/pull/441)).

### :frame_photo: Napari plugin

- Scrolling the sidebar with the mouse wheel no longer gets hijacked by whichever
  combo box or spin box the cursor happens to be over
  ([#431](https://github.com/confusius-tools/confusius/pull/431)).
- New Points/Labels layers created from the signals panel now copy the reference
  image's units and axis labels, so napari keeps rendering units instead of
  warning about inconsistent units
  ([#459](https://github.com/confusius-tools/confusius/pull/459)).
- The Save panel now saves a 3D labels layer with a 4D recording as template
  instead of failing with a `VoxelToWorldIndex` error
  ([#459](https://github.com/confusius-tools/confusius/pull/459)).
- Saving a user-drawn layer without a template now recognises napari 0.9's default
  axis names and writes units in short form (`mm`), so the saved file matches the
  image it was drawn on
  ([#459](https://github.com/confusius-tools/confusius/pull/459)).
- Loading a video next to a single-slice recording no longer adds a spurious `z`
  slider when the slice sits at a nonzero world position, and the video layer now
  uses the same world axis labels as the recording. Rolling the displayed axes
  (Ctrl+E) onto a single-slice axis with a video loaded no longer crashes
  ([#452](https://github.com/confusius-tools/confusius/pull/452)).

## 0.7.0

Released 2026-08-31.

### :boom: Breaking changes

**VoxelData model ([#278](https://github.com/confusius-tools/confusius/pull/278)):**

- **ConfUSIus' canonical dims changed from `(...extra, time, pose, z, y, x)` to
  `(...extra, time, pose, k, j, i)`.** World coordinates `z`/`y`/`x` are no longer
  stored dimensions: they're derived lazily, per voxel, from a single
  voxel-to-world affine owned by a custom xarray index
  (`VoxelToWorldIndex`) attached to native voxel dims `k`/`j`/`i`. This lets ConfUSIus
  represent oblique, rotated, or sheared acquisitions and registration outputs exactly,
  without resampling onto an axis-aligned grid. Every loader (`load_scan`, `load_nifti`,
  AUTC, EchoFrame), registration function, plotting path, napari layer, and I/O round
  trip (Zarr, NIfTI) was migrated to this model;
  `confusius.validation.validate_voxeldata`/`ensure_voxeldata` enforce it
  unconditionally.
- World-space `units` moved off the `z`/`y`/`x` coordinates' `.attrs` onto
  `VoxelToWorldIndex` as a single shared property, exposed via
  `data.fusi.affine.units` and set with
  `data.fusi.affine.set_units`. Setting
  `data.coords["z"].attrs["units"]` directly no longer has any effect: world coordinates
  are always regenerated fresh from the index.
- Multi-pose data now carries pose-dependent voxel-to-world geometry. Sequentially
  acquired multi-pose data correspondingly carries a pose-dependent, `(time,
  pose)`-shaped `time` coordinate holding each pose's own real acquisition timestamps
  directly, replacing the old 1D `time` + `pose_time` sidecar coordinate convention. New
  [`stack_poses`][confusius.multipose.stack_poses] assembles independently loaded
  single-pose grids (e.g. one NIfTI file per probe position) into a single
  pose-dependent DataArray; `load_scan`'s `3Dscan`/`4Dscan` modes,
  [`consolidate_poses`][confusius.multipose.consolidate_poses] (which also dropped its
  `affines_key` parameter and now always reads per-pose positions from the primary
  voxel-to-world geometry), and
  [`correct_slice_timings`][confusius.multipose.correct_slice_timings] all build on
  this.
- `extract_with_mask`/`extract_with_labels` now require canonical VoxelData input
  for both `data` and `mask`/`labels`, and check alignment via the full
  voxel-to-world affine (not just matching `k`/`j`/`i` integer ranges) — two
  arrays on different physical grids that happened to share voxel-index ranges no
  longer silently pass as aligned. `validate_atlas` similarly no longer accepts a
  plain, non-indexed atlas shape.
- Split `validate_mask`/`validate_labels` into a pure check (`mask`/`data` must
  already be canonical VoxelData; returns `None`) and new
  `ensure_mask`/
  `ensure_labels` (canonicalize via
  `ensure_voxeldata`, then validate; returns the canonicalized/coerced array) —
  mirroring `validate_voxeldata`/`ensure_voxeldata`. Callers that relied on
  `validate_mask`/`validate_labels`'s return value should switch to
  `ensure_mask`/`ensure_labels`.
- [`PCA`][confusius.decomposition.PCA]/[`FastICA`][confusius.decomposition.FastICA]/
  [`NMF`][confusius.decomposition.NMF] are now VoxelData-only; the previously
  documented dual-input support for an already-reduced `(time, region)` signals
  table (e.g. `extract_with_labels`
  output) is removed, along with the resulting `feature_names_in_` attribute.
  Decomposing a signals table is regular tabular PCA/ICA/NMF with no spatial
  structure to track, so use scikit-learn directly for that instead.
  `unmask` correspondingly now always requires a
  VoxelData mask and always returns a VoxelData array.
- `cf.io.load`'s `.zarr` branch and the napari Zarr reader now reject stores that don't
  contain `attrs["voxel_to_world"]`, instead of silently loading them as non-canonical
  data. Use `xarray.open_zarr` directly for a foreign Zarr store.
- Renamed "physical" to "world" throughout the public API (`attrs["affines"]`
  keys such as `world_to_sform`, function/parameter names, docs) to describe the
  coordinate *space*, reserving "physical units" for the mm-vs-voxel-index unit
  distinction (standard ITK/NIfTI usage). `affine_to` was renamed to
  `get_relative_affine`.

**Follow-on API cleanup ([#322](https://github.com/confusius-tools/confusius/pull/322)):**

- Renamed `create_fusi_dataarray` to
  [`create_voxeldata`][confusius.xarray.create_voxeldata], `validate_fusi` to
  [`validate_voxeldata`][confusius.validation.validate_voxeldata], `ensure_fusi` to
  `ensure_voxeldata`, and
  `canonicalize_fusi` to `canonicalize_voxeldata`. Removed the separate
  `create_iq_dataarray`, `validate_iq`, and `ensure_iq` APIs; IQ data is now built
  with `create_voxeldata`, with `transmit_frequency` and
  `beamforming_sound_velocity` passed via `attrs` and validated using
  `require_velocity_attrs=True`.
- Removed [`consolidate_poses`][confusius.multipose.consolidate_poses]'s
  `sweep_dim` parameter. The swept voxel dimension is now always auto-detected
  from the per-pose voxel-to-world geometry (the pose-translation direction
  matched against each voxel dimension's world-space direction); a sweep that
  isn't cleanly aligned with a single voxel dimension can never form the
  regular grid consolidation requires, so no override was needed.

**Other:**

- DataFrame `confounds` passed to
  [`FirstLevelModel.fit`][confusius.glm.FirstLevelModel.fit] or
  [`make_first_level_design_matrix`][confusius.glm.make_first_level_design_matrix] must
  now have a `time` column matching the run's `time` coordinates. `confound_names` can
  no longer be combined with `confounds` that already carry names
  ([#398](https://github.com/confusius-tools/confusius/pull/398)).

### :sparkles: Enhancements

**VoxelData model:**

- Added `reindex_voxels`/
  `reindex_voxels_like` to `.fusi.affine`,
  rebasing voxel-space coordinates to dense positions via plain 4x4 matrix
  composition ([#278](https://github.com/confusius-tools/confusius/pull/278)).
- `plot_volume` (and napari layers) always displays in world space, like
  nilearn: an axis-aligned world plane (`z`/`y`/`x`), or a non-spatial dim
  (e.g. `slice_mode="pose"` facets a multi-pose array over its poses). Oblique
  voxel-to-world data is always resampled onto the world-axis-aligned frame for
  display, each volume keeping its own native per-axis resolution, controllable
  via new `resample_interpolation`/`resample_fill_value` parameters on
  `plot_volume`/`plot_composite`/`plot_stat_map`/`VolumePlotter`/
  `.fusi.plot.napari`; `transpose=True` swaps which display dim is drawn on rows
  versus columns ([#278](https://github.com/confusius-tools/confusius/pull/278)).
- NIfTI and Zarr I/O round-trip oblique/rotated/sheared voxel-to-world geometry
  exactly; `load_nifti` composes the full primary qform/sform affine into
  `voxel_to_world` instead of decomposing it into axis-aligned scale/origin
  ([#278](https://github.com/confusius-tools/confusius/pull/278)).
- Added `ensure_voxeldata` to canonicalize
  and validate VoxelData inputs with one call, and added
  [`create_voxeldata`][confusius.xarray.create_voxeldata] to build VoxelData from a
  raw array plus higher-level metadata (`dt`, spacing, axis origins, attrs). It
  attaches regularly spaced world coordinates, `units` metadata, and validates the
  result before returning it
  ([#322](https://github.com/confusius-tools/confusius/pull/322)).

**Other:**

- Added [`VolumePlotter.add_stat_map`][confusius.plotting.VolumePlotter.add_stat_map],
  the overlay-only counterpart of
  [`plot_stat_map`][confusius.plotting.plot_stat_map]
  ([#392](https://github.com/confusius-tools/confusius/pull/392)).
- [`clean`][confusius.signal.clean],
  [`regress_confounds`][confusius.signal.regress_confounds],
  [`censor_samples`][confusius.signal.censor_samples], and
  [`interpolate_samples`][confusius.signal.interpolate_samples] now accept NumPy
  `confounds` and `sample_mask` (time along the first axis); they take the signals'
  `time` coordinates and warn since alignment cannot be verified, as do DataArrays
  without `time` coordinates. `confounds` can also be a DataFrame with a `time`
  column, validated like DataArray `time` coordinates; its other columns must be
  numeric and unique. [`FirstLevelModel.fit`][confusius.glm.FirstLevelModel.fit] and
  [`make_first_level_design_matrix`][confusius.glm.make_first_level_design_matrix]
  now accept `confounds` as a `(time, n_confounds)` DataArray, validated against the
  run's `time` coordinates
  ([#398](https://github.com/confusius-tools/confusius/pull/398)).
- [`register_volume`][confusius.registration.register_volume] now supports random
  metric sampling via `metric_sampling_percentage` (`None` by default, disabling
  random sampling), with optional deterministic seeding via `metric_sampling_seed`,
  to speed up large affine or B-spline registrations
  ([#396](https://github.com/confusius-tools/confusius/issues/396)).
- [`register_volume`][confusius.registration.register_volume] gained
  `fixed_intensity_scaling`/`moving_intensity_scaling` and
  [`register_volumewise`][confusius.registration.register_volumewise] gained
  `intensity_scaling` (all `"none"` by default) to rescale the images passed to
  the registration optimizer without affecting the returned/resampled data:
  `"db"`, `"sqrt"` (an alias for `0.5`), or any positive float exponent for power
  scaling. **[Napari plugin]** The Registration panel exposes the same selectors
  ([#405](https://github.com/confusius-tools/confusius/pull/405)).
- [`db_scale`][confusius.xarray.scale.db_scale] and
  `data.fusi.scale.db` now default `factor` to `20` for complex-valued
  (amplitude) data and `10` otherwise, instead of always defaulting to `10`
  ([#414](https://github.com/confusius-tools/confusius/pull/414)).
- [`load_nifti`][confusius.io.load_nifti] now follows the BIDS inheritance principle
  for matching JSON sidecars, so shared metadata stored at the dataset root or parent
  folders is preserved when loading recordings
  ([#359](https://github.com/confusius-tools/confusius/pull/359)).

### :zap: Performance

- `Atlas.get_masks`/`get_atlas_masks` no longer forces `xarray.concat` to recompute
  and compare the full lazily derived world-coordinate grid across every requested
  region (all layers share one grid by construction), the dominant cost for
  multi-region calls; it also now scans the annotation volume once per 8-region batch
  via a bitmask lookup instead of once per region. Together, a `get_masks([...])` call
  over dozens of regions (e.g. combining all of an ontology's major divisions into one
  coarse map) is over an order of magnitude faster
  ([#412](https://github.com/confusius-tools/confusius/pull/412)).

### :bug: Fixes

- [`clean`][confusius.signal.clean], [`regress_confounds`][confusius.signal.regress_confounds],
  [`censor_samples`][confusius.signal.censor_samples], and
  [`interpolate_samples`][confusius.signal.interpolate_samples] now handle signals with
  pose-dependent `(time, pose)` `time` coordinates: `confounds` and `sample_mask` are
  aligned with the whole-volume time (as
  [`consolidate_poses`][confusius.multipose.consolidate_poses] computes
  it), NumPy inputs take that time, and signals are interpolated pose by pose
  ([#398](https://github.com/confusius-tools/confusius/pull/398)).
- `plot_volume`/`plot_composite` now default planar VoxelData arrays to their
  singleton world dimension and preserve singleton display axes for explicit
  spatial slicing. `plot_napari`/`fusi.plot.napari` now default singleton spatial
  axes to sliders instead of the canvas, regardless of how the voxel-to-world
  affine maps them ([#407](https://github.com/confusius-tools/confusius/pull/407)).
- `save_nifti` now always writes both a qform and sform (previously sform was
  silently dropped when no secondary affine had been explicitly recorded)
  ([#278](https://github.com/confusius-tools/confusius/pull/278)).
- `load_scan` now opens Iconeus SCAN v1 files marked as `4DscanCustom`
  ([#406](https://github.com/confusius-tools/confusius/pull/406)).
- `plot_composite` no longer produces a blank/NaN composite when either input has
  been scaled with `.fusi.scale.db()`; the `-inf` values `db_scale` assigns to
  zero-valued voxels are now excluded from the normalization bounds
  ([#370](https://github.com/confusius-tools/confusius/pull/370)).
- `.fusi.scale.db()` and `.fusi.scale.log()` no longer emit a `RuntimeWarning` for
  zero/negative values when applied to Dask-backed data
  ([#379](https://github.com/confusius-tools/confusius/issues/379)).
- `FirstLevelModel.fit` no longer errors on multi-pose data. Its implicit
  all-True mask (used when no `mask` is passed) now covers `pose` when the
  input has it, instead of collapsing to a single pose; the explicit-`mask`
  path no longer rejects a `pose`-carrying mask either
  ([#278](https://github.com/confusius-tools/confusius/pull/278)).
- `plot_napari` and the napari plugin no longer crash on a non-spatial dimension
  with string coordinates (e.g. a recording-id stack dim); such a dimension now
  falls back to scale 1/origin 0 like any other missing world geometry
  ([#409](https://github.com/confusius-tools/confusius/pull/409)).

### :wrench: Maintenance

- **[Napari plugin]** ConfUSIus now requires napari 0.9.0 or newer
  ([#413](https://github.com/confusius-tools/confusius/pull/413)).

### :wrench: Maintenance

- Bumped the `brainglobe-atlasapi` dependency to v3
  ([#412](https://github.com/confusius-tools/confusius/pull/412)).

## 0.6.1

Released 2026-08-07.

### :sparkles: Enhancements

- Added [`fetch_pereira_2025`][confusius.datasets.fetch_pereira_2025] and
  [`fetch_pepe_mariani_2026`][confusius.datasets.fetch_pepe_mariani_2026] for the new
  OSF-hosted fUSI-BIDS re-exports
  ([#361](https://github.com/confusius-tools/confusius/pull/361)).
- `load_echoframe_dat` now returns a ConfUSIus-ordered `(time, z, y, x)` DataArray and
  defaults `meta_path` to the sibling `ScanParameters.mat` file
  ([#343](https://github.com/confusius-tools/confusius/pull/343)).
- New `confusius.decoding` module with [`SearchLight`][confusius.decoding.SearchLight],
  which maps how well a cross-validated scikit-learn estimator predicts a target from
  the local neighborhood of each voxel
  ([#334](https://github.com/confusius-tools/confusius/pull/334)).

### :bug: Fixes

- Time resampling now keeps floating-point input dtypes and avoids unnecessary SciPy
  interpolation copies, reducing memory use for large `float32` arrays
  ([#353](https://github.com/confusius-tools/confusius/pull/353)).
- NIfTI loading now keeps nibabel data lazy under Dask, EchoFrame `.dat` loading is now
  lazily chunked, and EchoFrame metadata reads current `xAxis`/`zAxis` fields
  ([#343](https://github.com/confusius-tools/confusius/pull/343)).
- Confound regression now z-scores confounds when `standardize_confounds=True`, so
  motion-confound cleaning removes fluctuations without regressing baseline-related
  signal by default ([#351](https://github.com/confusius-tools/confusius/pull/351)).

## 0.6.0

Released 2026-07-18.

### :boom: Breaking changes

- The `Atlas` class has been replaced by an [`xarray.Dataset`][xarray.Dataset] with a
  registered `.atlas` accessor. Fetch an atlas by name with
  [`fetch_brainglobe_atlas`][confusius.datasets.fetch_brainglobe_atlas] and call operations
  through `ds.atlas.*` (`ds.atlas.get_masks`, `ds.atlas.get_meshes`, `ds.atlas.search`,
  `ds.atlas.ancestors`, `ds.atlas.resample_like`); `resample_like` now returns a Dataset.
  Name-based loading moved to `confusius.datasets`; atlas construction from a loaded
  BrainGlobe atlas is now internal to the datasets module
  ([#274](https://github.com/confusius-tools/confusius/pull/274)).
- [`resample_volume`][confusius.registration.resample_volume] and
  [`resample_like`][confusius.registration.resample_like] now use `fill_value`
  instead of `default_value` for out-of-field-of-view resampling, matching
  [`register_volume`][confusius.registration.register_volume] and the progress-plot
  resampling API.
- Motion diagnostics helpers now require actual affine matrices:
  [`extract_motion_parameters`][confusius.registration.extract_motion_parameters],
  [`compute_framewise_displacement`][confusius.registration.compute_framewise_displacement],
  and [`create_motion_dataframe`][confusius.registration.create_motion_dataframe] no
  longer accept `None` placeholders in their affine lists
  ([#302](https://github.com/confusius-tools/confusius/pull/302)).
- Renamed the public BIDS table I/O helpers to match the rest of ConfUSIus:
  [`read_events`][confusius.bids.load_events] →
  [`load_events`][confusius.bids.load_events], and
  [`write_events`][confusius.bids.save_events] →
  [`save_events`][confusius.bids.save_events]
  ([#294](https://github.com/confusius-tools/confusius/pull/294)).
- [`fetch_landemard_2026`][confusius.datasets.fetch_landemard_2026] now resolves the
  dataset from OSF project `7cf9g` instead of `dkseb`. Existing local caches may need a
  one-time `refresh=True` to replace the cached OSF file index before downloading or
  checking for upstream updates ([#311](https://github.com/confusius-tools/confusius/pull/311)).
- Axial velocity processing now always uses the standard Kasai estimator (`arg(mean(R1))`);
  the `estimation_method` and `absolute_velocity` arguments were removed, the
  corresponding metadata fields were dropped, and `spatial_kernel` now defaults to `3`
  and accepts explicit `(z, y, x)` sizes ([#313](https://github.com/confusius-tools/confusius/pull/313)).

### :sparkles: Enhancements

- Atlases are now serializable: save and reload a complete atlas, including its structure
  hierarchy and region meshes, with [`save_atlas`][confusius.io.save_atlas] /
  [`load_atlas`][confusius.io.load_atlas]. The region `.obj` meshes are bundled into the
  Zarr store, so a reloaded atlas renders meshes without the BrainGlobe cache
  ([#274](https://github.com/confusius-tools/confusius/pull/274)).
- [`validate_atlas_dataset`][confusius.validation.validate_atlas] checks that a
  Dataset is a well-formed atlas
  ([#274](https://github.com/confusius-tools/confusius/pull/274)).
- [`load_scan`][confusius.io.load_scan] now opens binary Iconeus SCAN v2 files in
  addition to HDF5 SCAN v1 files, detecting the format automatically. SCAN v2 support is
  experimental: data, timing, voxel spacing, the depth origin, provenance
  (subject/session/project/scan/experimenter, serial number, acquisition datetime), and
  BIDS-corresponding acquisition settings (probe model, center/transmit frequencies,
  pitch, focal depth, imaging depth, PRF, plane-wave angles, SVD low cutoff, power-Doppler
  integration window) are recovered (lateral and elevation axes are centered on zero). A
  `physical_to_lab` affine is derived from a header block read as a 6DOF probe pose
  (experimental, assumed convention), and a BPS sidecar composes a `physical_to_brain`
  affine as for v1. Multi-pose layouts are inferred
  ([#317](https://github.com/confusius-tools/confusius/pull/317)).
- **[Napari plugin]** Added an interactive registration panel for volume alignment in
  napari, including linear and non-linear transforms, progress preview, manual and
  automatic initialization, saving/loading transforms, and forward/inverse transform
  application ([#216](https://github.com/confusius-tools/confusius/pull/216)).
- Added [`plot_motion_diagnostics`][confusius.plotting.plot_motion_diagnostics] to
  visualize motion-correction summaries from `motion_params` tables returned by
  [`register_volumewise`][confusius.registration.register_volumewise]
  ([#302](https://github.com/confusius-tools/confusius/pull/302)).
- Added [`plot_design_matrix`][confusius.plotting.plot_design_matrix] to visualize a
  first-level GLM design matrix as a heatmap, with regressor names along the top and an
  optional acquisition-time y-axis (`index_yaxis`)
  ([#331](https://github.com/confusius-tools/confusius/pull/331)).
- Added [`plot_contrast_matrix`][confusius.plotting.plot_contrast_matrix] to visualize a
  GLM contrast, given as a string expression or a numeric vector/matrix, as a weight strip
  aligned with the design regressors
  ([#331](https://github.com/confusius-tools/confusius/pull/331)).
- [`create_motion_dataframe`][confusius.registration.create_motion_dataframe] now always
  reports all named rotation / translation axes exposed by the affine dimensionality,
  even when one spatial axis is singleton
  ([#302](https://github.com/confusius-tools/confusius/pull/302)).
- Added [`load_physio`][confusius.bids.load_physio] to load BIDS physio TSV files with
  column names and metadata from the JSON sidecar, synthesizing a `time` column when
  needed; the napari plugin now uses it for imported signal tables
  ([#294](https://github.com/confusius-tools/confusius/pull/294)).
- Added [`fetch_khallaf_2026`][confusius.datasets.fetch_khallaf_2026] for downloading
  the Khallaf et al. (2026) naked mole-rat fUSI dataset from Edmond, with `datasets`,
  `subjects`, `sessions`, `runs`, `reconstruction`, and `sourcedata` filters
  ([#319](https://github.com/confusius-tools/confusius/pull/319)).
- Added standalone cosine high-pass filtering via
  [`filter_cosine`][confusius.signal.filter_cosine], and
  [`clean`][confusius.signal.clean] can now use it with `filter_method="cosine"`
  ([#321](https://github.com/confusius-tools/confusius/pull/321)).

### :bug: Fixes

- Axial velocity estimation now scales the Kasai phase increment by the requested
  autocorrelation `lag`, so multi-volume lags no longer overestimate velocity
  ([#313](https://github.com/confusius-tools/confusius/pull/313)).
- NIfTI loading no longer crashes when a sidecar `VolumeTiming` length disagrees with
  the actual data. ConfUSIus now ignores the malformed sidecar timing, falls back to
  `pixdim[4]` when available, and otherwise warns before using frame indices
  ([#304](https://github.com/confusius-tools/confusius/pull/304)).
- Motion parameter tables from
  [`create_motion_dataframe`][confusius.registration.create_motion_dataframe] now label
  rotations and translations by the coordinate names `x`/`y`/`z` instead of by raw
  transform-component order, so canonical ConfUSIus arrays stored as `(z, y, x)` no
  longer mislabel in-plane motion
  ([#301](https://github.com/confusius-tools/confusius/pull/301)).
- **[Napari plugin]** The signal import dialog now finds BIDS physio files ending in
  `.tsv.gz`, keeps the x-axis cursor visible for imported-only plots when enabled, and
  lets you import multiple signal files in one go
  ([#294](https://github.com/confusius-tools/confusius/pull/294)).
- Opening a `.scan` file that is not the legacy HDF5-based Iconeus format now raises a
  clear error that points users to newer SCAN v2 files and to converting them to NIfTI
  with Iconeus tools first ([#297](https://github.com/confusius-tools/confusius/pull/297)).
- Plotting functions now accept a slice dimension reduced to a scalar coordinate by a
  single-index selection, so `plot_contours(atlas.annotation.sel(z=6))` works like
  `sel(z=[6])` ([#296](https://github.com/confusius-tools/confusius/pull/296)).

### :books: Documentation

- Fixed velocity sign interpretation in [Beamformed IQ user
  guide](user-guide/beamformed-iq.md)
  ([#313](https://github.com/confusius-tools/confusius/pull/313)).
- Added a [searchlight decoding example](examples/_built/decoding/searchlight_speed.md)
  that decodes locomotion speed from a single fUSI plane and compares the searchlight map
  against a matched GLM
  ([#334](https://github.com/confusius-tools/confusius/pull/334)).
- Added a first-level GLM example that fits a voxel-wise first-level model to
  a stimulus-evoked olfactory task with the
  [Khallaf et al. 2026](https://doi.org/10.1038/s41586-026-10772-5) fUSI dataset
  ([#320](https://github.com/confusius-tools/confusius/pull/320)).

### :wrench: Maintenance

- [Example Gallery]: pandas DataFrame outputs in the example gallery now render with
  clean, theme-aware notebook styling instead of a fully-bordered table
  ([#307](https://github.com/confusius-tools/confusius/pull/307)).
- [Example Gallery]: Cells can now hide their code behind a collapsed callout with a
  `collapse` cell tag, with optional custom title and type (`collapse[<type>]:
  <title>`), i.e. `# %% tags=["collapse[warning]: Collapsed warning"]`
  ([#309](https://github.com/confusius-tools/confusius/pull/309)).
- [Example Gallery]: Hovering a gallery card reveals the example's first paragraph as
  an overlay over the card
  ([#327](https://github.com/confusius-tools/confusius/pull/327)).

## 0.5.2

Released 2026-07-10.

### :wrench: Maintenance

- Python 3.14 now keeps `xarray[accel]` everywhere except macOS Intel, where ConfUSIus
  falls back to plain `xarray` to avoid a `numba` / `llvmlite` build failure caused by
  napari's macOS Intel `numba<=0.62.1` cap.

## 0.5.1

Released 2026-07-10.

### :sparkles: Enhancements

- **[Napari plugin]** Added a `File > Open Sample` entries for a [Nunez-Elizalde
  2022](citing.md#nunez-elizalde-et-al-2022) mouse recording and for a pair of [Cybis
  Pereira 2026](citing.md#cybis-pereira-et-al-2026) rat recordings. Samples are fetched on
  demand, shows download progress with an abort button, and only downloads the matching
  raw fUSI files instead of the full dataset
  ([#273](https://github.com/confusius-tools/confusius/pull/273)).
- Dataset fetchers now print the citation to use for the fetched data and accept a
  `print_citation` argument to silence it. The template fetchers
  `fetch_template_huang_2025` and
  [`fetch_template_pepe_mariani_2026`][confusius.datasets.fetch_template_pepe_mariani_2026]
  also expose the citation on the returned DataArray as `da.attrs["citation"]`
  ([#279](https://github.com/confusius-tools/confusius/pull/279)).
- Dataset fetchers called with `refresh=True` now re-download cached files whose upstream
  MD5 changed, comparing the cached dataset index against the freshly fetched one instead
  of only checking whether the file exists; downloads are additionally verified against
  the index MD5. A locally cached dataset whose `dataset_index.json` predates this format
  is detected on fetch and reported with a clear error naming the directory to delete and
  re-fetch, rather than being silently mishandled. Affects
  [`fetch_cybis_pereira_2026`][confusius.datasets.fetch_cybis_pereira_2026],
  [`fetch_nunez_elizalde_2022`][confusius.datasets.fetch_nunez_elizalde_2022], and
  [`fetch_landemard_2026`][confusius.datasets.fetch_landemard_2026]
  ([#261](https://github.com/confusius-tools/confusius/pull/261)).
- Added [`sample_displacement_field`][confusius.registration.sample_displacement_field],
  [`sample_displacement_field_like`][confusius.registration.sample_displacement_field_like],
  and [`invert_displacement_field`][confusius.registration.invert_displacement_field]
  to sample a B-spline (or composite affine + B-spline) registration transform into a
  dense displacement field and invert it via SimpleITK's
  `InvertDisplacementFieldImageFilter`.
  [`resample_volume`][confusius.registration.resample_volume] and
  [`resample_like`][confusius.registration.resample_like] now also accept displacement
  fields directly, so a saved B-spline transform's inverse can be applied without a
  closed-form inverse
  ([#235](https://github.com/confusius-tools/confusius/pull/235)).

### :bug: Fixes

- Saving to Zarr (via [`save`][confusius.io.save] or `DataArray.fusi.save`) now works
  for data carrying affines or other numpy-valued attributes: nested numpy arrays are
  stored as lists and non-serializable attrs (e.g. matplotlib colormaps) are dropped
  with a warning, matching the NIfTI sidecar behaviour
  ([#284](https://github.com/confusius-tools/confusius/pull/284)).
- B-spline control-point DataArrays returned by
  [`register_volume`][confusius.registration.register_volume] no longer have their
  per-axis grid geometry (spacing, origin, domain) swapped between axes on anisotropic
  images. The bug was invisible on isotropic data, which is why it went unnoticed since
  it shipped [#235](https://github.com/confusius-tools/confusius/pull/235).
- [`plot_napari`][confusius.plotting.plot_napari] no longer sets
  `viewer.scale_bar.unit` (and the napari 0.7.0 `FutureWarning` is gone for good).
  The previous workaround in
  [#271](https://github.com/confusius-tools/confusius/pull/271) is no longer needed:
  napari ≥ 0.7.1 infers the scale bar unit from the layer's `units` attribute, which
  `plot_napari` already forwards from the spatial coordinates.
- [`plot_volume`][confusius.plotting.plot_volume] and friends no longer crash on
  matplotlib ≥ 3.11 when a `threshold` is set. `LinearSegmentedColormap.from_list`
  now requires strictly monotonic `(value, color)` pairs, and the threshold gray
  band could collide with neighbouring cmap entries at the boundary values.
- [`plot_volume`][confusius.plotting.plot_volume],
  [`plot_stat_map`][confusius.plotting.plot_stat_map],
  [`plot_composite`][confusius.plotting.plot_composite], and
  [`VolumePlotter.add_contours`][confusius.plotting.VolumePlotter.add_contours] no
  longer silently reorder panels when `slice_mode`'s own coordinate isn't already
  sorted (e.g. a `region` dimension built from an arbitrary list of acronyms, or a
  descending `z`). Only the two display dimensions are sorted for plotting geometry now
  ([#268](https://github.com/confusius-tools/confusius/pull/268)).

### :books: Documentation

- The [same-subject registration
  example](examples/_built/registration/register_volume_same_subject.md) now follows
  the rigid registration step with a B-spline refinement, showing the extra local
  correction it adds and how its parameters differ from the rigid step's
  ([#235](https://github.com/confusius-tools/confusius/pull/235)).
- Long output in gallery examples—warnings, text reprs, tracebacks, and rich-rendered
  text such as the dataset citation banner—now wraps instead of showing a horizontal
  scrollbar ([#285](https://github.com/confusius-tools/confusius/pull/285)).

### :wrench: Maintenance

- Raised the minimum supported versions to **napari 0.7.1** and
  **matplotlib 3.11**.
- The example-gallery build tool now accepts specific example scripts as arguments
  (`uv run python tools/build_gallery.py docs/examples/01_io/01_confusius_xarray_101.py`),
  running only those; the rest of the gallery is still rendered, taken from cache if
  present or built without outputs
  ([#285](https://github.com/confusius-tools/confusius/pull/285)).

## 0.5.0

Released 2026-07-07.

### :boom: Breaking changes

- Registration now takes a single `initialization` parameter in place of
  `centering_initialization` and `initial_transform`. `initialization` accepts
  `"center_geometry"`, `"center_moments"`, a homogeneous affine matrix or `None` for an
  identity initialization. Affects
  [`register_volume`][confusius.registration.register_volume],
  [`register_volumewise`][confusius.registration.register_volumewise], and the
  `data.fusi.register` accessor
  ([#215](https://github.com/confusius-tools/confusius/pull/215)).

### :sparkles: Enhancements

- Added [`plot_matrix`][confusius.plotting.plot_matrix] for plotting 2D matrices
  (e.g. connectivity or correlation matrices), with optional lower/diagonal triangle
  masking, grid lines, and a `groups` parameter that annotates contiguous label runs
  with colored rectangle strips—useful for marking anatomical groupings (e.g. cortex,
  thalamus) when there are too many individual labels to read
  ([#243](https://github.com/confusius-tools/confusius/pull/243)).
- **[Napari plugin]** Integer-dtype files (e.g. atlas annotations, ROI masks) opened via
  the `confusius` CLI, the Data Panel, or the native napari file readers (drag-and-drop /
  **File > Open**) are now added as a `Labels` layer with per-label colors, instead of an
  `Image` layer with the wrong colormap
  ([#257](https://github.com/confusius-tools/confusius/pull/257)).
- **[Napari plugin]** Added **Events** panel to annotate temporal events within Napari.
  Events shade the signal plot; active event names appear in the time overlay; load
  from / save to a BIDS `.tsv`
  ([#176](https://github.com/confusius-tools/confusius/pull/176)).
- [`confusius.bids`][confusius.bids] module is now public with new
  [`load_events`][confusius.bids.load_events] and
  [`save_events`][confusius.bids.save_events]
  ([#176](https://github.com/confusius-tools/confusius/pull/176)).
- Added a `datasets` CLI namespace, listed in `confusius --help`:
  `confusius datasets --list` prints the table of available datasets, their sizes,
  and whether each is cached on disk. A bare `confusius PATH...` still launches the
  viewer ([#234](https://github.com/confusius-tools/confusius/pull/234)).
- Added [`NMF`][confusius.decomposition.NMF] for non-negative matrix factorization
  of fUSI time series, wrapping `sklearn.decomposition.NMF` with the same
  xarray-aware `fit`/`transform`/`inverse_transform` interface as
  [`PCA`][confusius.decomposition.PCA] and [`FastICA`][confusius.decomposition.FastICA].
  Both `mode='temporal'` and `mode='spatial'` are supported
  ([#211](https://github.com/confusius-tools/confusius/pull/211)).
- Added [`adjust_pvalues`][confusius.stats.adjust_pvalues] for generic
  multiple-comparison correction of p-value maps, and
  [`apply_statistical_threshold`][confusius.stats.apply_statistical_threshold] to
  threshold z-scaled statistical DataArrays with the same family-wise-error
  (Bonferroni, Šidák, Holm, Holm-Šidák, Simes-Hochberg, Hommel) or
  false-discovery-rate (Benjamini-Hochberg, Benjamini-Yekutieli) corrections, plus an
  optional cluster-extent threshold
  ([#204](https://github.com/confusius-tools/confusius/pull/204)).
- Added [`fetch_landemard_2026`][confusius.datasets.fetch_landemard_2026] for
  downloading the Landemard et al. (2026) fUSI-BIDS dataset from OSF, with
  `datasets`, `subjects`, `acqs`, and `datatypes` filters
  ([#228](https://github.com/confusius-tools/confusius/pull/230)).
- Added [`plot_stat_map`][confusius.plotting.plot_stat_map] (and the matching
  `data.fusi.plot.stat_map` accessor) for plotting statistical maps, optionally
  overlaid fully opaque on a background anatomical volume. `vmin`/`vmax` default to
  the data's actual min/max, and `auto_range=True` (default) picks both the
  colormap range and colormap from the data's sign: diverging symmetric
  `[-m, m]` with `"coolwarm"` when both signed, sequential `[0, vmax]` with
  `"viridis"` when non-negative, or `[vmin, 0]` with `"viridis_r"` when
  non-positive ([#242](https://github.com/confusius-tools/confusius/pull/242)).
- [`plot_volume`][confusius.plotting.plot_volume] and
  [`plot_stat_map`][confusius.plotting.plot_stat_map] (and their `data.fusi.plot.*`
  accessors) now accept `cbar_kwargs`, forwarded to
  [`matplotlib.figure.Figure.colorbar`][matplotlib.figure.Figure.colorbar]—useful to
  shrink a shared colorbar down to size on a multi-panel grid
  ([#242](https://github.com/confusius-tools/confusius/pull/242)).
- `apply_affine` and the
  `data.fusi.affine.apply` accessor now accept a string naming a key in
  `attrs["affines"]`, instead of requiring the affine matrix itself
  ([#247](https://github.com/confusius-tools/confusius/pull/247)).
- Plotting functions that slice along `slice_mode` (
  [`plot_volume`][confusius.plotting.plot_volume],
  [`plot_contours`][confusius.plotting.plot_contours],
  [`plot_composite`][confusius.plotting.plot_composite], and the
  [`VolumePlotter`][confusius.plotting.VolumePlotter] methods) now support non-numeric
  coordinates (e.g. region/mask labels), so a single call can slice a stacked
  connectivity or ROI map by label instead of looping over `.sel()` per panel
  ([#250](https://github.com/confusius-tools/confusius/pull/250)).

### :bug: Fixes

- [`plot_volume`][confusius.plotting.plot_volume] and other image plotting functions now
  raise a clear `ValueError` when `vmin`/`vmax` (or a passed-in `norm`) resolve to a
  non-finite value, instead of crashing deep inside
  `matplotlib.colors.LinearSegmentedColormap.from_list` with an opaque `IndexError`
  ([#259](https://github.com/confusius-tools/confusius/pull/259)).
- [`save_nifti`][confusius.io.save_nifti] now drops attrs that cannot be serialized to
  JSON as-is (e.g. matplotlib `ListedColormap`/`BoundaryNorm` objects) instead of
  writing their `str()` repr into the sidecar, which could corrupt fields such as `cmap`
  on reload. A warning lists the dropped keys. [`confusius.load`][confusius.io.load] now
  rebuilds `cmap`/`norm` from `rgb_lookup` when they are missing, so atlas-derived masks
  and annotations keep their canonical colors after a save/load round-trip. **[Napari
  plugin]** The reader now falls back to the `"gray"` colormap (with a napari warning)
  instead of crashing when a layer's `cmap` attr is not a valid napari colormap name
  ([#255](https://github.com/confusius-tools/confusius/pull/255)).
- `Atlas.get_masks` now suffixes the `mask`
  coordinate with `_L`/`_R` for `sides="left"`/`"right"`, so requesting the same region
  on both hemispheres no longer produces duplicate `mask` values.
  `extract_with_labels` no longer requires
  unique region ids across stacked mask layers—a layer is already identified by its
  position along `mask`—so `get_masks` output can be passed straight through without
  manual relabeling ([#249](https://github.com/confusius-tools/confusius/pull/249)).
- `apply_affine` now rescales the `voxdim` attribute
  of the spatial coordinates along with the coordinate values
  ([#245](https://github.com/confusius-tools/confusius/pull/245)).
- [`clean`][confusius.signal.clean] now supports `ensure_finite=True` to repair
  non-finite `signals` and `confounds` by interpolating along time, fills censored
  boundary samples from the nearest kept sample before filtering, and accepts
  `interpolate_kwargs` for pre-scrubbing interpolation
  ([#239](https://github.com/confusius-tools/confusius/pull/239)).
- Image plotting functions now leave `alpha` unset by default (`None`), so a
  colormap's built-in alpha channel is respected
  ([#225](https://github.com/confusius-tools/confusius/pull/225)).
- [`load_nifti`][confusius.io.load_nifti] no longer drops affines loaded from the JSON
  sidecar (e.g. `bspline_initialization` written by the registration pipeline) when
  merging in the NIfTI qform/sform affines
  ([#222](https://github.com/confusius-tools/confusius/pull/222)).
- [`save_nifti`][confusius.io.save_nifti] no longer maps non-time additional axes to the
  NIfTI 4th slot. When additional axes are present in the DataArray, a degenerate
  length-1 `time` axis is inserted at NIfTI axis 4 (NIfTI's conventional time slot) so
  non-time additional axes always land at NIfTI axes 5, 6, 7. The original dim name for
  each additional axis is always written to the sidecar as `ConfUSIusDim{N}Name` (with
  `N` in 4, 5, 6, matching the 0-based NIfTI axis of the extra dim). The matching
  `ConfUSIusDim{N}Coordinates` entry is only written when the coord cannot be
  reconstructed from `pixdim` (i.e. when the coord does not start at 0 with regular
  spacing); otherwise the spacing is stored in `pixdim` and the coord is rebuilt as
  `step * arange(size)` on load. Attributes are preserved in `ConfUSIusDim{N}Attributes`
  entries. ([#223](https://github.com/confusius-tools/confusius/pull/223)).

### :books: Documentation

- Add an [NMF example](examples/_built/decomposition/nmf_single_recording.md) to the
  gallery, demonstrating the z-score + absolute-value standardization that makes
  signed fUSI signals NMF-compatible.
- Add an [atlas-based region correlation matrix
  example](examples/_built/connectivity/atlas_correlation_matrix.md) to the gallery,
  demonstrating registration to the Pepe-Mariani 2026 template, resampling the Allen
  Mouse Brain Atlas onto a recording's native grid, and plotting a region correlation
  matrix with [`plot_matrix`][confusius.plotting.plot_matrix]'s `groups` annotation
  ([#243](https://github.com/confusius-tools/confusius/pull/243)).

### :wrench: Maintenance

- Simplified the NIfTI save path: time and extra-dimension voxel spacings are now
  written directly to the header `pixdim` instead of through nibabel's `set_zooms` (that
  was overwritten anyways), dropping a redundant spatial write that the qform
  immediately overwrote. Behavior is unchanged.
  ([#253](https://github.com/confusius-tools/confusius/pull/253)).

## 0.4.0

*Released 2026-06-25.*

### :sparkles: Enhancements

- The `confusius` CLI now accepts multiple fUSI data files in a single
  invocation (e.g. `confusius fixed.nii moving.nii`). Each file is added as its
  own image layer, named after the file's basename
  ([#206](https://github.com/confusius-tools/confusius/pull/206)).
- `data.fusi.affine.apply` now accepts affines with rotation and shear. The
  axis-aligned part updates the 1D `z`/`y`/`x` coordinates and the method returns
  the residual orientation as a 4x4 affine (the identity for diagonal affines)
  for the caller to use as they wish
  ([#188](https://github.com/confusius-tools/confusius/pull/188)).
- Add `smoothing_fwhm` parameter to [`FirstLevelModel`][confusius.glm.FirstLevelModel].
  Smoothing is applied to each run before model fitting
  ([#201](https://github.com/confusius-tools/confusius/pull/201)).

### :zap: Performance

- [`process_iq_blocks`][confusius.iq.process.process_iq_blocks] now uses
  `dask.array.map_blocks` for non-overlapping outer IQ windows and batches
  overlapping windows with explicit overlap before mapping blocks, reducing Dask
  overhead in common blockwise processing workflows
  ([#190](https://github.com/confusius-tools/confusius/pull/190)).

### :bug: Fixes

- Masks are now coerced to boolean by `validate_mask` (added `return_dtype_as_bool`
  parameter that defaults to `True`) to avoid DataArrays using *positional indexing*.
  Previously these masks could select the wrong voxels or, for `register_volume`,
  silently disable the metric mask
  ([#197](https://github.com/confusius-tools/confusius/pull/197)).
- `process_iq_blocks` now handles strongly overlapping IQ windows without corrupting
  the output time dimension, so power Doppler and related IQ reducers work when
  `window_stride < window_width / 2`
  ([#192](https://github.com/confusius-tools/confusius/pull/192)).
- `load_nifti` now anchors `physical_to_qform` to the same physical frame as the
  primary (sform) coordinates, so the stored qform affine maps the array's
  physical coordinates to qform world space
  ([#187](https://github.com/confusius-tools/confusius/pull/187)).
- `save_nifti` now preserves each affine's own translation, so a NIfTI file with sform
  and qform round-trips through `load_nifti`/`save_nifti` without corrupting the qform
  ([#187](https://github.com/confusius-tools/confusius/pull/187)).
- **[Napari plugin]** Fixed the Signals plot x-axis for volumes without a time
  dimension. It now follows the slider axis world coordinates, with a matching label and
  dropdown option ([#180](https://github.com/confusius-tools/confusius/pull/180)).

## 0.3.0

*Released 2026-05-27.*

### :boom: Breaking changes

- `register_volume` now also returns a
  [`RegistrationDiagnostics`][confusius.registration.RegistrationDiagnostics] dataclass
  with the per-iteration metric values, final metric value, iteration count, optimizer
  stop condition, and the metric name. `register_volumewise` always adds per-frame
  `final_metric_value` and `n_iterations` columns to `motion_params`, and exposes the
  full per-frame diagnostics list under `attrs["registration_diagnostics"]` only when
  called with `keep_diagnostics=True` to avoid retaining the full optimizer metric
  trace by default ([#139](https://github.com/confusius-tools/confusius/pull/139)).
- Renamed `validate_voxeldata` to
  [`validate_fusi_dataarray`][confusius.validation.validate_voxeldata]
  ([#153](https://github.com/confusius-tools/confusius/pull/153)).

### :sparkles: Enhancements

- Added a `mask` argument to the [`PCA`][confusius.decomposition.PCA],
  [`FastICA`][confusius.decomposition.FastICA],
  [`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps], and
  [`FirstLevelModel`][confusius.glm.FirstLevelModel] estimators, restricting fitting
  and projection to the selected voxels. Output maps retain the full spatial geometry,
  with voxels outside the mask set to `0`
  ([#155](https://github.com/confusius-tools/confusius/pull/155)).
- Added `plot_composite`, `VolumePlotter.add_composite`, and a matching
  `data.fusi.plot.composite` accessor that render two volumes as a red/cyan
  RGB overlay ([#145](https://github.com/confusius-tools/confusius/pull/145)).
- Added `datatypes` filter to `fetch_cybis_pereira_2026`, allowing downloads to be
  scoped to specific BIDS datatype directories (`"fusi"`, `"angio"`, `"motion"`)
  ([#141](https://github.com/confusius-tools/confusius/pull/141)).
- Added `fetch_template_huang_2025` for downloading and loading the Huang et al.
  vascular mouse template from OSF, with cache/refresh behavior matching existing
  template fetchers ([#162](https://github.com/confusius-tools/confusius/pull/162)).
- Added `show_progress` to volumewise registration so joblib progress output can be
  disabled in scripted or quiet workflows
  ([#126](https://github.com/confusius-tools/confusius/pull/126)).
- Added a reusable [`validate_fusi_dataarray`][confusius.validation.validate_voxeldata]
  validator and refactored IQ/registration validation to use it. Core dimension
  coordinates are now validated as 1D, numeric, finite, and strictly increasing, while
  extra/non-dimension coordinates remain allowed
  ([#153](https://github.com/confusius-tools/confusius/pull/153)).
- Added shared `fontsize` parameter to `plot_volume`, `plot_contours`, and carpet
  plotting entry points so text sizing is consistent across all plotting APIs
  ([#128](https://github.com/confusius-tools/confusius/pull/128)).
- Replaced plotting `black_bg` with explicit `bg_color` and `fg_color` controls for
  clearer visual customization ([#124](https://github.com/confusius-tools/confusius/pull/124)).
- Added [`FastICA`][confusius.decomposition.FastICA] transformer for independent
  component analysis of fUSI recordings, with the same xarray-aware `fit` /
  `transform` / `inverse_transform` API as [`PCA`][confusius.decomposition.PCA]
  ([#118](https://github.com/confusius-tools/confusius/pull/118)).
- Added example gallery helper utilities to streamline writing and maintaining docs
  examples ([#102](https://github.com/confusius-tools/confusius/pull/102)).

### :zap: Performance

- Top-level `confusius` and `confusius.xarray` namespaces now use
  [SPEC-0001](https://scientific-python.org/specs/spec-0001/) PEP 562 lazy loading.
  Submodules and exported functions are only imported on first access, reducing `import
  confusius` overhead for workflows that use a subset of the package.

### :bug: Fixes

- Fixed `resample_like` and `resample_volume` filling out-of-FOV voxels with `0.0`
  when resampling onto a larger grid. This caused a bright background artifact for
  dB-scaled data (where 0 is maximum intensity). The `default_value` parameter now
  defaults to `float(moving.min())` instead of `0.0`. `register_volume` gains a
  `fill_value` parameter that overrides the default for both the final resampled output
  and the live progress composite overlay
  ([#138](https://github.com/confusius-tools/confusius/pull/138)).
- Fixed plotting hover information silently disappearing when the returned
  `VolumePlotter` was not held in a variable (e.g. `obj.fusi.plot.volume().show()`). The
  hover manager is now kept alive until the figure is closed
  ([#148](https://github.com/confusius-tools/confusius/pull/148)).
- Fixed napari x-axis extent computation to ignore the interactive cursor guide line,
  preventing incorrect plot bounds
  ([#111](https://github.com/confusius-tools/confusius/pull/111)).

### :books: Documentation

- Added a [Registration of two sessions from the same
  subject](examples/registration/register_volume_same_subject.py) example
  demonstrating `register_volume`, the new diagnostics, and confusius's
  [`plot_composite`][confusius.plotting.plot_composite] overlay pattern for
  inspecting alignment before and after registration
  ([#139](https://github.com/confusius-tools/confusius/pull/139)).

### :wrench: Maintenance

- Switched documentation hosting to GitHub Pages with `mike` versioning and automatic
  PR preview deployments
  ([#134](https://github.com/confusius-tools/confusius/pull/134)).

## 0.2.0

*Released 2026-05-05.*

First official public beta release of ConfUSIus.

### :sparkles: Highlights

- ConfUSIus now covers the core alpha roadmap, including I/O, beamformed IQ processing,
  registration, quality control, atlas integration, signal processing, decomposition,
  functional connectivity, and general linear model workflows.
- The package provides both a Python API and a napari plugin for interactive data
  loading, visualization, signal inspection, and quality control.

### :memo: Notes

- `0.1.0` was used only to reserve the `confusius` project name on PyPI and is not a
  supported public release. `0.2.0` is therefore the first official public release
  series for ConfUSIus.
