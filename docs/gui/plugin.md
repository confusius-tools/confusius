---
icon: lucide/app-window
---

# Using the Plugin

The ConfUSIus sidebar has six panels, each expanded or collapsed by clicking its
header. For an in-app introduction, click **Take a Tour** in the sidebar header.

- [**Data I/O**](#data-io-panel): load and save fUSI files (NIfTI, Zarr, Iconeus SCAN,
  Iconeus RAW) and load behavioral videos.
- [**Atlas**](#atlas-panel): load brain atlases and fUSI templates, browse the structure
  tree, and get ROI masks.
- [**Signals**](#signals-panel): plot voxel, point, or label-region signals in a bottom
  dock.
- [**Events**](#events-panel): annotate periods of time (BIDS events) and shade them on
  the signal plot.
- [**QC**](#qc-panel): compute DVARS, carpet plots, CV, and tSNR for a selected layer.
- [**Registration**](#registration-panel): align layers or correct motion, inspect
  progress, and save or apply transforms.

## Data I/O Panel

The Data I/O Panel loads and saves fUSI files, and loads behavioral videos.

![ConfUSIus Data I/O panel](../images/gui/plugin-data-io.png)

### Loading data

**Load Data** opens both fUSI files and behavioral videos. Enable **Load lazily** before
loading large fUSI files to keep them Dask-backed; the option is disabled for videos,
which already decode frames on demand. Zarr stores
holding several variables, such as atlases, open as one layer per variable, and
[multi-pose recordings](overview.md#multi-pose-recordings) open as one layer per pose.

!!! info "Time overlay"
    When a recording has a time dimension, the bottom-left corner of the canvas shows
    the current time, with its units, and updates as you scrub the time slider. With
    several recordings open, it follows the selected layer, or the last selected one
    when none or several are selected.

### Loading a video

Videos (`.mp4`, `.mov`, `.avi`) open in a second napari viewer shown between the
main canvas and the ConfUSIus sidebar. Drag the handle between the two canvases to
resize the video viewer; the sidebar keeps its width. The video viewer has its own
layers, axes and camera, so a video never changes how your fUSI layers are displayed.
The two viewers share only time: moving one viewer's time slider moves the other's, and
while one viewer plays, pressing the play button in the other stops it.

!!! tip "Launch with a video from the CLI"
    Pass `--video` to open a video at launch, with or without data files:
    ```bash
    confusius path/to/recording.nii.gz --video path/to/camera.mp4
    confusius --video path/to/camera.mp4
    ```

When multiple videos are loaded, the video viewer shows them side by side in its grid.
Frame `n` of a video is shown at `n / fps` seconds, so a video lines up with a recording
whose time coordinate starts at the first video frame.

!!! warning "Irregular recording or video times"
    Synchronization assumes regularly sampled fUSI data and videos. Napari approximates
    irregular fUSI timestamps using the median sample interval; videos are timed from
    frame indices and the reported frame rate, not individual frame timestamps.
    Irregular sampling can therefore misalign the displayed frames, so don't rely on
    frame-accurate synchronization.

![ConfUSIus playing a video in sync with a fUSI recording](../images/gui/plugin-video.gif)

Video layers are listed in a **video layer list** dock under napari's own layer list,
and behave like any other napari layer. The dock's controls are:

| Control | Description |
|---------|-------------|
| **Frame step** | Show every *N*-th frame of the videos. Higher values skip frames for lighter playback of long or high-frame-rate recordings. The effective frame rate becomes `fps / N`, and the time slider still reports time in seconds. |
| **Transpose** | Swap the two displayed axes of the video viewer. |
| **Grid** | Toggle the grid of the video viewer. Without it, the videos are drawn on top of each other. Right-click the button to set the grid stride, width, height and spacing. |
| **Delete** | Remove the selected videos. |

napari's **Home** button and ++ctrl+r++ reset the view of both viewers. Removing the
last video hides the video viewer.

!!! tip "Napari playback performance"
    Napari plays animations smoothly up to about 30 to 50 FPS, more on some hardware and
    operating systems. If playback is choppy or buffering, use **Frame step** to lower
    the effective frame rate.

### Exporting data

1. Select the layer to save from the **Save layer** dropdown.
2. Optionally select a layer in the **Coordinates from** dropdown to borrow its physical
   coordinates and attributes. This helps when saving a labels layer drawn over a fUSI
   image: picking the image as the template keeps its full coordinate system. If the
   labels layer has fewer dimensions than the template (e.g. a 3D labels layer against
   a 4D image), the template's trailing spatial dimensions are used.
3. Type an output path or click **Browse**. The format is inferred from the extension:
   `.nii` / `.nii.gz` for NIfTI and `.zarr` for Zarr.
4. Click **Save**. A notification confirms success.

!!! info "Multi-pose recordings"
    Each [pose layer](overview.md#multi-pose-recordings) is saved on its own, as a
    single-pose file. To write every pose to one file, use the Python API.

The panel picks one of three save modes:

| Mode | When applied |
|------|-------------|
| **Direct** | The layer was loaded via ConfUSIus (DataArray in metadata). That DataArray is saved with its coordinates and attributes, including edits painted on a Labels layer. Oblique data keeps its own grid, even though it is displayed resampled. |
| **Template** | A template layer is selected. Coordinates and attributes are borrowed from the template DataArray. |
| **Reconstruct** | No template and no DataArray in metadata (e.g. a freshly drawn labels layer). Coordinates are reconstructed from the napari layer state (`scale`, `translate`, `axis_labels`, `units`). |

## Atlas Panel

The Atlas Panel loads brain atlases and fUSI templates into the viewer. The panel has
two pages, **Atlases** and **fUSI templates**. The two buttons at the top of the panel
switch between them.

![ConfUSIus Atlas panel](../images/gui/plugin-atlas.png)

### Atlases

The **Atlas** dropdown lists every atlas that
[BrainGlobe](https://brainglobe.info/documentation/brainglobe-atlasapi/index.html)
knows. The atlases that are already in cache come first, marked `(downloaded)`. The
mark changes to `(downloaded, update available)` when BrainGlobe has a newer version
than the cached one. The plugin always loads the cached version. The command
`brainglobe update -a <atlas>` updates an atlas.

The plugin gets the list from BrainGlobe the first time you open the panel. Without a
network connection, the dropdown shows the cached list from BrainGlobe. If there is no
cached list, it shows only the downloaded atlases.

1. Select an atlas in the dropdown. The buttons below become active if the atlas can be
   found in cache.
2. If the atlas is not downloaded, click **Download atlas**. The download is done via
   BrainGlobe. Large atlases can take several minutes. The atlas then loads and moves to
   the downloaded group of the dropdown.
3. Click **Template**, **Annotation** or **Hemispheres** to add that volume as a
   layer. The layers are `<atlas> template` (Image), `<atlas> annotation` (Labels,
   with the atlas colors) and `<atlas> hemispheres` (Labels).
4. Click **Structure tree** to show the structure hierarchy in a dock on the right.
   The dock is named `Atlas structures: <atlas>`. Each row shows the acronym, name,
   id and color of one region. Click the button again to hide the dock. The tree is
   for browsing only.

The **Make layers lazily** box controls how a volume layer reads its data. Checked
(the default), napari reads only the displayed slices from disk. This keeps memory low
for large atlases. Unchecked, the plugin reads the whole volume into memory before it
creates the layer.

The panel holds one atlas, the selected one. When you select a different atlas, the
panel removes the current one. It closes the structure tree, empties the **Region
masks** group and frees the memory. Layers already in the viewer stay in the viewer.

The three volumes share one voxel grid in millimeters. After you register a recording
to the atlas space, its layer aligns with the atlas layers.

!!! warning "Memory"
    Loading an atlas reads no voxels. While **Make layers lazily** is checked, the
    volume layers read only the slices on screen. **Load masks** reads the whole
    annotation and hemispheres volumes into memory the first time. For
    high-resolution atlases such as `allen_mouse_10um`, this needs several gigabytes.

### Region masks

With a loaded atlas, the **Region masks** group lists the structures of the atlas.

1. Type a pattern in **Search** to filter the structures. The pattern is a
   case-insensitive regular expression, as in
   [`search`][confusius.atlas.AtlasAccessor.search]. It matches the acronym and the
   name. For an exact acronym, use anchors, for example `^VISp$`. An empty field lists
   every structure.
2. Select one or more rows and click **▼ Add** to move them to the lower table. A
   double-click on a row does the same. To move a row back, select it and click
   **▲ Remove**, or double-click it. Each region appears once in the lower table.
3. Select a **Side**: `both`, `left` or `right`. The side applies to every region in
   the lower table.
4. Click **Load masks**. The plugin adds one Labels layer per region, named with the
   acronym of the region. Single-hemisphere masks get an `_L` or `_R` suffix. Each
   voxel of the region and its descendants holds the region id, as in
   [`get_masks`][confusius.atlas.AtlasAccessor.get_masks].

### fUSI templates

The **Template** dropdown lists the templates available through the
[`confusius.datasets`][confusius.datasets]. Each template is named after its fetcher,
for example `brunner_grillet_2021` for `fetch_template_brunner_grillet_2021`. The line
under the dropdown names the reference atlas of the selected template.

![ConfUSIus Atlas panel, fUSI templates page](../images/gui/plugin-templates.png)

Click **Load template** to add the template as an Image layer with the same name. The
template is downloaded if not found in the cache. With **Load lazily** unchecked (the
default), the plugin reads the voxels into memory. Checked, napari reads each displayed
slice from disk.

!!! tip "Launch with an atlas or templates from the CLI"
    `--atlas` takes one atlas name. `--template` takes one or more template names.
    The plugin opens with the atlas and its three volume layers loaded, and with each
    template as an Image layer.
    ```bash
    confusius --atlas allen_mouse_25um --template brunner_grillet_2021
    ```
    Put data files before `--template`, because it takes every name that follows it.

## Signals Panel

The Signals Panel plots signals extracted from image layers along any non-spatial
dimension, such as time, lag, or feature. Click **Show Signal Plot** to open the plot in
a bottom dock.

### Choosing a data source

Pick one of three source modes in the **Source** group:

**Mouse**
: Hold ++shift++ and move the mouse over the canvas. The plot updates live with the
  single-voxel signal at the cursor position.

![ConfUSIus Signals panel — hover mode](../images/gui/plugin-signals.png)

**Points**
: Select a Points layer from the dropdown (or click **+** to create one). Each point
  is plotted as a separate line colored by its face color. Add or remove points in
  napari and the plot updates automatically.

![ConfUSIus Signals panel — points mode](../images/gui/plugin-signals-points.png)

**Labels**
: Select a Labels layer from the dropdown (or click **+** to create one). The mean
  signal is extracted for each distinct non-zero label and plotted as a separate line,
  colored by the label's color in the napari colormap. Paint ROIs with napari's brush
  tool to compare their average signals.

![ConfUSIus Signals panel — labels mode](../images/gui/plugin-signals-labels.png)

In Points and Labels modes, the **Reference** dropdown selects which image layer to
extract signals from. It defaults to **All image layers**, which plots each layer as a
separate line (distinguished by line style).

### Axis parameters

| Option | Description |
|--------|-------------|
| ***x*-axis** | Choose which non-spatial dimension to plot on the horizontal axis. Defaults to `time` when available, otherwise the first non-spatial dimension. |
| ***y* min / *y* max** | Manual limits for the vertical axis (disabled while autoscale is on). |
| **Autoscale *y*-axis** | When enabled, the vertical axis rescales to fit the data automatically. Disabling it captures the current limits so you can fine-tune them. |

### Display options

| Option | Description |
|--------|-------------|
| **Show grid** | Show or hide the background grid. |
| **Z-score signal** | Normalize each signal to zero mean and unit variance before plotting. The *y*-axis label changes from "Intensity" to "Z-score". |

!!! tip "Click to navigate"
    Left-click anywhere on the signal plot to jump the napari viewer to the
    corresponding time slice. Clicks are ignored while a zoom or pan tool is active
    in the plot toolbar.

### Managing signals

Click **Manage Signals** to open a floating dialog where you can customize both live
signals (from the current source mode) and imported signals:

- **Rename**: Double-click a signal's name to edit it.
- **Recolor**: Click the color swatch to pick a new color. Changes are synced back to
  the napari layer (point face color or label colormap).
- **Show / Hide**: Toggle individual signal visibility with the checkbox.

### Importing and exporting signals

**Import**
: In the Manage Signals dialog, click **Import** to load one or more signal files at
  once. Standard CSV / TSV files must contain a column whose header matches the
  current *x*-axis dimension name (e.g. `time`) plus one or more numeric value
  columns. BIDS physio files ending in `_physio.tsv.gz` are also supported: ConfUSIus
  reads their JSON sidecar, uses the declared column names, and synthesizes `time`
  from `SamplingFrequency` and `StartTime` when needed. Each value column becomes a
  separate signal overlaid on the plot.

**Export**
: Click the **Export** button in the plot toolbar to export all currently plotted
  signals, live and imported, to a CSV or TSV file.

## Events Panel

The Events Panel annotates *periods of time*, not individual frames, following the
[BIDS
events](https://bids-specification.readthedocs.io/en/stable/modality-agnostic-files/events.html)
convention (`onset`, `duration`, and an optional `trial_type`). Annotated events shade
the [signal plot](#signals-panel) and are named in the time overlay while they are
active.

![Creating events with the Start/End workflow](../images/gui/plugin-events-create.gif)

### Annotating events

1. Type a name for the event in the **Event** field (defaults to `event`).
2. Press **Start (S)** to mark the onset at the current time step, scrub the time
   slider forward, then press **End (E)** to mark the offset. **Cancel (Esc)** discards
   an in-progress annotation. The shortcuts are active whenever the panel is open.
3. The event appears in the table with its trial type, onset, end, and duration.

The End time must not be before the Start time. Ending at the Start time creates an
instantaneous (zero-duration) event, as allowed by BIDS; it is drawn as a vertical line
instead of a shaded band.

### Loading and saving

Use **Load** to import a BIDS events `.tsv` file (`onset` and `duration` are required; a
missing `trial_type` defaults to `event`) and **Save** to write the current events back
out as a BIDS events `.tsv`.

!!! tip "Straight into analysis"
    An events `.tsv` saved here is a standard BIDS events table, so it can be read back
    with [`load_events`][confusius.bids.load_events] and passed to either
    [`make_first_level_design_matrix`][confusius.glm.make_first_level_design_matrix] or
    the `fit` method of a [`FirstLevelModel`][confusius.glm.first_level.FirstLevelModel]:

    ```python
    from confusius.bids import load_events
    from confusius.glm import FirstLevelModel

    events = load_events("sub-01_task-rest_events.tsv")
    model = FirstLevelModel(hrf_model="glover").fit(pwd, events=events)
    ```

### Display options

| Option | Description |
|--------|-------------|
| **Shade events on signal plot** | Draw each event as a colored band spanning its interval on the bottom-dock signal plot, colored by trial type. |
| **Show active events in time overlay** | Append each active event to the time overlay as `name [onset, end)`. An event is active while the current frame's acquisition window overlaps it. The window comes from the layer's `volume_acquisition_reference`/`volume_acquisition_duration` metadata, using the frame spacing as the duration when only the reference is present, and the frame's timestamp alone when neither is; an event too short to be sampled by any frame is shown on the next frame instead. |

## QC Panel

The QC Panel computes quality control metrics for a selected image layer.

![ConfUSIus QC panel](../images/gui/plugin-qc.png)

Select a layer from the **Layer** dropdown, check the metrics you want, and click
**Compute**.

=== "Temporal metrics"

    **DVARS**
    : Adds the relative DVARS trace to the [signal plot](#signals-panel) as
      `DVARS (<layer>)`, where it behaves like any other signal. See
      [DVARS](../user-guide/quality-control.md#dvars) for interpretation.

    **Carpet plot**
    : Displays the full voxel time series as a 2D raster (time × voxels) in the bottom
      dock. The plot is cached: closing and reopening the dock restores the last
      computed result. See [Carpet Plot](../user-guide/quality-control.md#carpet-plot)
      for interpretation.

    !!! tip "Click to navigate"
        Left-click anywhere on a temporal metric plot (DVARS or carpet) to jump the
        napari viewer to the corresponding time slice. Clicks are ignored while a zoom
        or pan tool is active in the plot toolbar.

=== "Spatial metrics"

    Spatial map metrics are added as new image layers in the napari layer list.

    **CV**
    : Coefficient of variation map.

    **tSNR**
    : Temporal signal-to-noise ratio map.

    !!! warning "Prefer CV over tSNR for fUSI power Doppler data"
        tSNR is misleading for power Doppler: low-signal regions such as gel layers and
        shadow zones behind the skull can appear bright. CV correctly highlights regions
        with high temporal variability. See the [Quality Control
        guide](../user-guide/quality-control.md#temporal-snr) for a full explanation.

## Registration Panel

The Registration Panel runs ConfUSIus registration from napari: **Align layers**
registers one layer onto another, and **Correct motion** corrects motion volume by
volume within one recording. You can adjust the registration parameters, watch a live
preview, and save, load, and reapply the computed transforms.

!!! info "Multi-pose recordings"
    [Multi-pose recordings](overview.md#multi-pose-recordings) open as one layer per
    pose; register the pose layers individually.

### Align Layers

Use **Align layers** to register one layer onto another, for example two
recordings from different animals or a functional recording onto an angiography.

1. Select the **Moving layer** and **Fixed layer**. Both must use the same world
   units.
2. Choose a transform model.
3. Optionally set **Fixed** and **Moving intensity scaling** to compress the intensity
   range.
4. Optionally choose an **Initialization** transform if layers are very misaligned.
5. Click **Run registration**.

Available transform models are:

- `translation` for x/y/z-only shifts,
- `rigid` for translations and rotations,
- `affine` for translations, rotations, scaling, and shear,
- `bspline` for non-linear local deformations.

For `bspline`, a staged workflow usually works best: first run `rigid` or `affine`, then
run `bspline` and select the previous transform in **Initialization**. This lets the
B-spline model refine a good global alignment instead of trying to solve both
large-scale and local deformation at once.

#### Main parameters

| Parameter | What it does | When it is useful |
|---|---|---|
| **Moving mask** / **Fixed mask** | Restricts the similarity metric to the nonzero voxels of a Labels layer. Click **+** to create one aligned to the layer. | Exclude regions that should not drive the alignment, such as the skull or areas outside the brain. |
| **Transform** | Chooses the motion model being optimized. | Start with `translation` or `rigid` for simple alignment; use `affine` for global scale/shear differences; use `bspline` only after a good global initialization. |
| **Mesh size** | Sets the B-spline control-grid density. | Increase it only when `bspline` needs to capture finer local mismatches; too fine a grid can lead to unrealistic warping. |
| **Metric** | Chooses the similarity criterion (`correlation` or `mattes_mi`). | `correlation` is a good default for power Doppler data; `mattes_mi` is more robust when intensity distributions differ. |
| **Fixed / Moving intensity scaling** | Applies optional intensity scaling (`decibel`, `square root`, or `none`) to the fixed and moving layers, only for the optimizer; result layers keep their original intensities. | Useful for power Doppler data where large vessels are typically overbright compared to finer structures. Set them differently when the two layers are already on different scales (e.g. a dB atlas and linear power Doppler). |
| **Initialization** | Sets the starting transform before optimization. | Use `center_geometry` or `center_moments` for coarse setup; reuse a saved/manual affine transform when you already have a good approximate alignment. |
| **Learning rate** | Sets the optimizer step size. | Leave **Auto** enabled to let SimpleITK estimate it each iteration, or untick it to use a fixed value (default `0.01`). |
| **Iterations** | Maximum number of optimizer steps. | Increase it when alignment is still improving near the end of a run. |

#### Advanced parameters

| Parameter | What it does | When it is useful |
|---|---|---|
| **Histogram bins** | Number of bins used by `mattes_mi`. | Tune only when using mutual information; more bins can capture finer intensity structure but may be noisier. |
| **Convergence min** | Minimum optimizer improvement required to keep iterating. | Lower it when you want stricter convergence. |
| **Convergence window** | Number of recent iterations used to test convergence. | Increase it to make convergence detection less sensitive to noise. |
| **Multi-resolution** | Runs registration from coarse to fine scales. | Usually helpful for difficult B-spline alignments or large initial offsets. |
| **Shrink factors** | Downsampling factors for each resolution level. | Use larger coarse levels when the initial mismatch is large. |
| **Smoothing sigmas** | Gaussian smoothing at each resolution level. | Helps emphasize global structure before fine alignment. |
| **Resample interp.** | Interpolation used for the registered output and previews. | `linear` is the usual default; `bspline` can give smoother resampled images. |
| **Fill value** | Value written outside the moving field of view after resampling. | Useful for controlling the appearance of padded background. |
| **ITK Threads** | Number of SimpleITK threads used when aligning layers. | Reduce it when you are running several heavy jobs at once; `-1` uses all CPUs. |
| **Optimizer weights** | Applies per-parameter optimizer weights. | Use it to freeze or down-weight specific affine parameters; not available for B-spline transforms. |

The animation below uses between-session angiography volumes from the same animal across
different days. The original layers stay untouched: preview layers show the run's
progress, and the registered result is added as a new layer when the run completes.

![ConfUSIus Registration panel — rigid between-session angiography run](../images/gui/plugin-registration.gif)

### Correct Motion

Use **Correct motion** for motion correction inside a single time series.

1. Switch **Mode** to **Correct motion**.
2. Select the time-series **Moving layer**.
3. Pick the registration target: either **Reference time**, a time index of the moving
   layer, or **Fixed layer**, another layer on the same grid without a time dimension
   (for example the mean of a few low-motion frames).
4. Pick a transform model (`translation`, `rigid`, or `affine`).
5. Click **Run registration**.

#### Main parameters

| Parameter | What it does | When it is useful |
|---|---|---|
| **Reference time** | Registers every frame to the moving layer's frame at this time index. | Pick a representative, sharp frame with little motion. |
| **Fixed layer** | Registers every frame to another layer on the same grid instead. The layer must have no time dimension. | Use a more stable target than any single frame, for example the mean of a few low-motion frames. |
| **Transform** | Chooses the volume-wise motion model. | `rigid` is the safest starting point; `affine` is available when motion is more complex. |
| **Metric** | Chooses the volume-to-reference similarity criterion. | `correlation` is usually a good default for within-recording motion correction. |
| **Fixed / Moving intensity scaling** | Applies optional intensity scaling (`decibel`, `square root`, or `none`) to the fixed layer and to every frame, only for the optimizer. The fixed scaling is only active with **Fixed layer** selected; the reference frame uses the moving scaling. | Useful when an intensity transform makes anatomy more stable across time for the optimizer, or when the fixed layer is on a different intensity scale than the recording. |
| **Initialization** | Sets the initial volume-wise centering transform. | Most runs can use no initialization. |
| **Learning rate** | Sets the optimizer step size for each frame. | Motion correction uses a fixed value here; the default is `0.01`. Reduce it if updates look unstable; increase it if frames are already close and convergence is too slow. |
| **Iterations** | Maximum optimizer steps per frame. | Increase it for harder motion or more flexible transforms. |

#### Advanced parameters

| Parameter | What it does | When it is useful |
|---|---|---|
| **Histogram bins** | Number of bins used by `mattes_mi`. | Only relevant when using mutual information. |
| **Convergence min** | Minimum optimizer improvement required to keep iterating. | Lower it when you want stricter volume-wise convergence. |
| **Convergence window** | Number of recent iterations used to test convergence. | Increase it when convergence decisions look too jittery. |
| **Multi-resolution** | Runs each frame registration from coarse to fine scales. | Helpful when motion is large or frames are noisy. |
| **Shrink factors** | Downsampling factors for each resolution level. | Useful for coarse-to-fine motion correction. |
| **Smoothing sigmas** | Gaussian smoothing at each resolution level. | Helps stabilize coarse registration before fine refinement. |
| **Resample interp.** | Interpolation used for the motion-corrected output. | Controls output smoothness. |
| **Fill value** | Value used outside the field of view after resampling. | Mostly useful for controlling output background appearance. |
| **Diagnostics** | Stores full volume-wise optimizer traces. | Enable it only when you want detailed debugging or later inspection. |
| **Parallel jobs** | Number of workers used for volume-wise registration. | Increase it to speed up long runs; reduce it if your machine is already busy. `-1` uses all available CPUs. |

This workflow returns a `Motion corrected` layer and updates the progress bar as frames
finish. The animation below uses a short open-field recording chunk and shows the result
filling in progressively.

![ConfUSIus Registration panel — motion correction](../images/gui/plugin-registration-volumewise.gif)

### Transforms

Switch the panel from **Register** to **Transforms** to save, load, and reapply
transforms. The **Transform** dropdown lists registration results, loaded transforms,
and manual napari layer transforms.

| Control | Description |
|---------|-------------|
| **Apply to** | Layer to resample with the selected transform. |
| **Save** | Write the selected transform to disk: `.json` for affine transforms, `.nii.gz` for B-spline transforms. |
| **Load** | Read a transform from a `.json`, `.nii`, `.nii.gz`, or `.zarr` file. |
| **Forward** | Apply the transform onto its target grid. |
| **Inverse** | Apply the inverse transform onto its source grid. For B-spline transforms the inverse is approximate: the transform is sampled on the source grid and the resulting displacement field is inverted. |

B-spline transforms saved by earlier ConfUSIus versions still load with their affine
initialization, with a `FutureWarning`: ConfUSIus 0.12.0 will ignore it. Run the
registration again to save a current file.
