---
icon: lucide/wallpaper
---

# Visualization

ConfUSIus uses [napari](https://napari.org) to explore recordings interactively and
Matplotlib to make static figures. Volume plots take VoxelData arrays and draw them in
world space. Most plotting functions have an [Xarray accessor](xarray.md) counterpart under
`.fusi.plot` that calls the same function. The [Plotting Functions](#plotting-functions)
table at the end lists them all.

??? example "Example dataset setup (Nunez-Elizalde *et al.*, 2022)"
    The figures on this page use the Nunez-Elizalde *et al.* (2022)
    dataset[^nunez2022], fetched with
    [`fetch_nunez_elizalde_2022`][confusius.datasets.fetch_nunez_elizalde_2022]. The
    code below loads the power Doppler, angiography and Allen atlas segmentation of one
    acquisition, and builds a napari colormap from the Allen structure tree. Run it in a
    Jupyter notebook to reproduce the figures as you read.

    ```python
    import csv

    import confusius as cf
    import numpy as np
    from confusius.datasets import fetch_nunez_elizalde_2022
    from napari.utils.colormaps import DirectLabelColormap

    def _nunez_allen_label_colormap(structure_tree_csv, atlas_labels):
        """Build a napari labels colormap from structure-tree colors."""
        with open(structure_tree_csv, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        labels = {int(v) for v in np.unique(atlas_labels.values) if int(v) > 0}
        key = max(
            ("graph_order", "sphinx_id", "id"),
            key=lambda k: len({int(float(r[k])) for r in rows if r.get(k)} & labels),
        )

        rgb = {}
        for r in rows:
            if not r.get(key) or not r.get("color_hex_triplet"):
                continue
            lab = int(float(r[key]))
            if lab not in labels:
                continue
            h = r["color_hex_triplet"].lstrip("#")
            rgb[lab] = tuple(int(h[i : i + 2], 16) / 255 for i in (0, 2, 4))

        return DirectLabelColormap(
            color_dict={
                0: np.zeros(4),
                None: np.zeros(4),
                **{k: np.array([*v, 0.7]) for k, v in rgb.items()},
            }
        )

    bids_root = fetch_nunez_elizalde_2022(
        subjects=["CR022"],
        sessions=["20201011", "20201007"],
        tasks=["spontaneous"],
        acqs=["slice04"],
    )

    pwd = cf.load(
        bids_root
        / "sub-CR022/ses-20201011/fusi"
        / "sub-CR022_ses-20201011_task-spontaneous_acq-slice04_pwd.nii.gz"
    )
    mean_vol = pwd.mean("time").compute()
    angio = cf.load(
        bids_root / "sub-CR022/ses-20201011/susi" / "sub-CR022_ses-20201011_pwd.nii.gz"
    ).compute()
    angio_2 = cf.load(
        bids_root / "sub-CR022/ses-20201007/susi" / "sub-CR022_ses-20201007_pwd.nii.gz"
    ).compute()
    atlas_labels = cf.load(
        bids_root
        / "derivatives/allenccf_align/sub-CR022/ses-20201011/fusi"
        / "sub-CR022_ses-20201011_space-fusi_desc-allenccf_dseg.nii.gz"
    )
    # The segmentation covers the whole angiography stack: keep the slice closest to
    # the recording's elevation, on the recording's grid.
    atlas_labels = atlas_labels.sel(z=[mean_vol.vd.origin["z"]], method="nearest")
    atlas_labels = mean_vol.copy(data=atlas_labels.values)

    label_colormap = _nunez_allen_label_colormap(
        bids_root / "derivatives/allenccf_align/structure_tree_safe_2017.csv",
        atlas_labels,
    )
    ```

## Dimensions and World Coordinates in Plots

VoxelData arrays have voxel dimensions `k`, `j`, `i`. Their world coordinates `z`, `y`,
`x` are derived from the voxel-to-world affine and each have shape `(k, j, i)` (see
[VoxelData](voxeldata.md)). Plots are drawn in world space, which has a few
consequences:

- `slice_mode`, `slice_coords` and napari's `dim_order` take world names and world
  positions, as in [selection by world
  coordinate](https://confusius.tools/voxeldata/latest/user-guide/voxeldata/#selecting-by-world-coordinate).
- Axes are labeled in the array's [world units](voxeldata.md#world-units). Volumes
  that are overlaid or composited must share them: convert one with
  `.vd.convert_world_units()` first.
- Static plots need a 3D array. Reduce `time` first, as in `pwd.mean("time")`, or use
  `slice_mode="time"` to draw one panel per volume.
- Multi-pose arrays open as one napari layer per pose. For static plots, use
  `slice_mode="pose"` or select a pose first.

## Interactive Exploration with napari

Napari loads data lazily, so you can browse 3D+t fUSI data, even beamformed IQ data,
without running out of memory. If napari is new to you, start with the [tour of the
napari viewer](https://napari.org/stable/getting_started/viewer.html).

### Basic Usage

```python
# Same as cf.plotting.plot_napari(pwd).
viewer, layers = pwd.fusi.plot.napari()
```

The viewer opens with a scale bar, a colorbar and world scaling on every axis. Zoom,
pan, and scroll through time and elevation slices with the sliders or the mouse wheel.

It returns `(viewer, layers)`, where `layers` is a list; unpack a single layer with
`viewer, [layer] = ...`. Arrays with a `pose` dimension open as one layer per pose,
placed with that pose's voxel-to-world affine and named `<data name> [pose <pose
value>]`. Pass `name=` to replace the data name.

![napari viewer with a 2D+t power Doppler dataset](../images/visualization/napari-overview.png)

!!! tip "Using napari's annotation tools and plugins"
    Napari's annotation tools let you [draw regions of
    interest](https://napari.org/stable/howtos/layers/labels.html) and [place
    markers](https://napari.org/stable/howtos/layers/points.html) on your fUSI volumes.
    ConfUSIus also provides
    [`draw_napari_labels`][confusius.plotting.draw_napari_labels] to open a viewer with
    an empty Labels layer ready for painting (see the [Manual ROI
    Drawing](#manual-roi-drawing) section below). These annotations can be saved and
    loaded for later analysis. The [napari Hub](https://napari-hub.org/) also hosts
    hundreds of plugins, from segmentation algorithms to tools for other imaging
    modalities such as microscopy or MRI.

### Napari Parameters

[`plot_napari`][confusius.plotting.plot_napari] defaults to `layer_type="auto"`:
integer and boolean data open as labels layers, and other data as image layers. Pass
`layer_type="image"` for integer-valued intensity data, or `layer_type="labels"` to
force a labels layer. The shorthand
[`.fusi.plot()`][confusius.xarray.FUSIPlotAccessor] uses the same default.

Napari scales contrast to the data range by default. Power Doppler is often easier to
read in decibels with fixed limits:

```python
# dB-scaled power Doppler with fixed contrast window.
viewer, layers = cf.plotting.plot_napari(
    pwd.fusi.scale.db(),
    contrast_limits=(-20, 0),
    colormap="hot",
)
```

`contrast_limits`, `colormap`, and any other keyword arguments are passed on to
[`napari.imshow`](https://napari.org/stable/api/napari.html#napari.imshow).

### Overlaying an Atlas as a Labels Layer

Napari's **labels** layer draws integer label maps as filled or outlined regions, which
suits an atlas shown over power Doppler data. The Nunez-Elizalde dataset includes a
precomputed Allen segmentation in `derivatives/allenccf_align`:

```python
# Load power Doppler mean volume and open viewer.
viewer, layers = cf.plotting.plot_napari(
    mean_vol.fusi.scale.db(),
    contrast_limits=(-20, 0),
)

# Add pre-registered Allen labels as a labels layer.
viewer, labels_layers = cf.plotting.plot_napari(
    atlas_labels,
    viewer=viewer,
    layer_type="labels",
    colormap=label_colormap,
    name="Allen atlas",
    opacity=0.6,
)
```

![napari viewer with Allen atlas Labels layer overlaid](../images/visualization/napari-labels.png)

!!! tip "Adding Multiple Image Layers"
    Pass `viewer` to any `plot_napari` call to add a layer to an existing viewer, for
    example to compare data before and after motion correction:

    ```python
    viewer, _ = pwd_before.fusi.plot.napari(name="Before correction")
    pwd_after.fusi.plot.napari(viewer=viewer, name="After correction")
    ```

### Slicing Across Different Spatial Dimensions

Napari shows the last two spatial dimensions as a 2D plane and the others, such as
`time` and `z`, as sliders. To slice along another axis, for example depth (`y`) instead
of elevation (`z`), reorder the spatial axes with `dim_order`:

```python
# Depth becomes the slider axis.
viewer, layers = pwd_3d.fusi.plot.napari(dim_order=("y", "z", "x"))
```

### 3D Rendering

Napari can also render volumes in 3D: press ++ctrl+y++, or click the second icon in the
bottom-left controls. Drag to orbit, scroll to zoom, and use the layer controls to
adjust the rendering.

![3D orbit of the angiography volume](../images/visualization/napari-3d-orbit.gif)

## Manual ROI Drawing

[`draw_napari_labels`][confusius.plotting.draw_napari_labels] opens a napari viewer
with your data as a background image and an empty **Labels** layer on top. Paint on it
with napari's brush tool: each integer you paint becomes a separate region of interest
(ROI).

```python
import confusius as cf

pwd = cf.load("sub-01_task-awake_pwd.zarr")
mean_vol = pwd.mean("time").compute()

# Open viewer with an empty Labels layer ready for painting.
viewer, labels_layer = cf.plotting.draw_napari_labels(
    mean_vol.fusi.scale.db(),
    contrast_limits=(-20, 0),
    colormap="gray",
)
```

The Labels layer shares the image layer's world coordinates, so painted labels line up
with the image whatever its voxel size or origin.

Each voxel holds one label ID. By default, painting over an existing label replaces
it. Enable **Preserve labels** in napari to protect earlier strokes. For regions
that should overlap, paint them on separate Labels layers.

![napari viewer with two painted ROI regions](../images/visualization/napari-draw-labels.png)

When you're done,
[`extract_labels_from_layer`][confusius.plotting.extract_labels_from_layer] converts the
Labels layer into a single integer VoxelData array on the original grid, just like
saving the layer from napari. Use it with
[`extract_with_labels`][voxeldata.extract.labels.extract_with_labels],
[`plot_contours`][confusius.plotting.plot_contours], and
[`VolumePlotter.add_contours`][confusius.plotting.VolumePlotter.add_contours]:

```python
from confusius.plotting import extract_labels_from_layer

# The map has dims ("k", "j", "i"). Zero is background.
label_map = extract_labels_from_layer(labels_layer, mean_vol)

# To display just one region, set the other labels to zero.
label_2 = label_map.where(label_map == 2, 0)

# Each label's color as painted in napari is stored in attrs["rgb_lookup"]
# and will be reused automatically by plot_contours and add_contours.

# Extract region-averaged signals.
region_signals = pwd.vd.extract_with_labels(label_map)
# region_signals has dims (time, region).

# Overlay contours on a volume plot.
plotter = mean_vol.fusi.scale.db().fusi.plot.volume(slice_mode="z", cmap="gray")
plotter.add_contours(label_map)
```

For oblique or sheared data, you paint on an axis-aligned display grid.
Extraction maps the painted labels back onto `mean_vol`'s original voxel grid using
nearest-neighbor interpolation, with zero background outside the display grid.
Label IDs are preserved, but boundaries can change and thin regions can disappear.

When you can, draw in an axis-aligned acquisition or scanner frame instead, then move
both the image and the extracted labels with
[`.vd.apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine], which doesn't
resample.

## Static Volume Plots

[`plot_volume`][confusius.plotting.plot_volume] draws a Matplotlib grid of 2D slices,
one panel per coordinate along the slicing dimension. Use it for static figures of 3D
volumes, activation maps or angiography.

### Basic Usage

```python
import confusius as cf

pwd = cf.load("sub-01_task-awake_pwd.zarr")
mean_vol = pwd.mean("time")

# Planar data defaults to its singleton world dimension; full 3D data defaults to z.
# Same as cf.plotting.plot_volume(mean_vol).
plotter = mean_vol.fusi.plot.volume()
```

It returns a [`VolumePlotter`][confusius.plotting.VolumePlotter], which holds the
Matplotlib [`Figure`][matplotlib.figure.Figure] and [`Axes`][matplotlib.axes.Axes] and
can add overlays (see [Overlaying Contours](#overlaying-contours)).

![Mean power Doppler volume](../images/visualization/plot-volume-grid-light.png#only-light)
![Mean power Doppler volume](../images/visualization/plot-volume-grid-dark.png#only-dark)

Several slices are laid out in a roughly square grid. Pass `slice_mode` to slice along
another world axis:

```python
angio = cf.load("sub-01_acq-angio_pwd.zarr")

plotter = angio.fusi.plot.volume(slice_mode="z", show_colorbar=False)
```

![3D angiography volume shown as an elevation-slice grid](../images/visualization/plot-volume-3d-light.png#only-light)
![3D angiography volume shown as an elevation-slice grid](../images/visualization/plot-volume-3d-dark.png#only-dark)

### Selecting Slices and Colormap

Every coordinate along `slice_mode` is shown unless you pick some with `slice_coords`.
`cmap`, `vmin` and `vmax` set the colormap and contrast, and `nrows`, `ncols` or `axes`
set the layout (see the [API reference](../api/plotting.md#confusius.plotting.plot_volume)).

```python
import numpy as np

# In an axis-aligned volume, world z depends only on k: read it along one voxel line.
z = angio["z"].isel(j=0, i=0).values
margin = max(1, int(round(0.12 * (len(z) - 1))))
slice_coords = tuple(np.linspace(float(z[margin]), float(z[-margin - 1]), 3))

plotter = angio.fusi.scale.db().fusi.plot.volume(
    nrows=1,
    slice_mode="z",
    slice_coords=slice_coords,
    cmap="inferno",
    vmin=-20,
    vmax=0,
    show_colorbar=False,
)
```

![Three selected elevation slices of the angiography volume](../images/visualization/plot-sliced-volume-3d-light.png#only-light)
![Three selected elevation slices of the angiography volume](../images/visualization/plot-sliced-volume-3d-dark.png#only-dark)

### Slicing Over a Non-Spatial Dimension

`slice_mode` can also be a non-spatial dimension, such as `time`, `pose`, or the
`region` dimension of seed-based connectivity maps (see [below](#statistical-maps) and
the [seed-based connectivity example](../examples/_built/connectivity/atlas_seed_map.md)).
Each coordinate along it gets its own panel, as with `z`. Voxel dimensions (`k`, `j`,
`i`) aren't valid slice modes.

Panels are drawn in world space, as when slicing over `z`, `y` or `x`. Axis-aligned data
only needs its dimensions renamed. Oblique data is resampled onto a world-aligned grid at
its native resolution along each axis, so voxels always render as rectangles.

`transpose=True` swaps which remaining spatial dimension is drawn along rows and which
along columns.

### Thresholding

To hide noise in activation maps or other data, set `threshold`. Voxels whose magnitude
falls below it are transparent:

```python
# Hide values where |data| < 3.0 (noise floor suppression).
plotter = stat_map.fusi.plot.volume(
    slice_mode="z",
    threshold=3.0,
    threshold_mode="lower",
    cmap="coolwarm",
    vmin=-6,
    vmax=6,
)
```

`threshold_mode="upper"` hides values *above* the threshold instead, which helps with
saturation artifacts or decibel-scaled data.

### Saving and Closing

```python
plotter = mean_vol.fusi.plot.volume(slice_mode="z", cmap="hot")
plotter.savefig("sub-01_task-awake_pwd.png", dpi=150)
plotter.close()
```

`savefig` accepts the keyword arguments of
[`matplotlib.figure.Figure.savefig`][matplotlib.figure.Figure.savefig], such as
`bbox_inches="tight"` or `transparent=True`.

## Statistical Maps

[`plot_stat_map`][confusius.plotting.plot_stat_map] draws a statistical map over an
anatomical background volume, and picks the colormap and value range from the
statistic's sign.

### Basic Usage

```python
# Same as cf.plotting.plot_stat_map(t_map, bg_volume=mean_vol, ...).
plotter = t_map.fusi.plot.stat_map(bg_volume=mean_vol, slice_mode="z", threshold=3.0)
```

Omit `bg_volume` to plot the statistical map on its own. Without `alpha`, the map is
opaque wherever it has a value, so the background only shows where the map is masked
out, usually by `threshold`. Pass `alpha < 1` to keep the background visible everywhere.

### Automatic Range and Colormap Selection

By default, `vmin` and `vmax` come from the whole `stat_map`, and `auto_range=True`
picks the range and colormap from its sign:

- Both positive and negative values: diverging, symmetric `[-m, m]` range
  (`m = max(|vmin|, |vmax|)` over the bounds you pass, or the largest magnitude in
  `stat_map` when you pass neither), with `cmap="coolwarm"` by default on light backgrounds and
  `cmap="berlin"` on dark ones (judged from `bg_color`).
- Only non-negative values (for example R² or F-statistics): sequential `[0, vmax]`
  range, with `cmap="viridis"` by default.
- Only non-positive values: sequential `[vmin, 0]` range, with `cmap="viridis_r"`
  by default.

### Customizing the Overlay and Background

Pass `vmin`/`vmax` explicitly to define a custom range, `alpha` or `threshold` to blend
the overlay with the background, and `bg_kwargs` to style the background volume itself:

```python
plotter = t_map.fusi.plot.stat_map(
    bg_volume=mean_vol.fusi.scale.db(),
    slice_mode="z",
    threshold=3.0,
    vmax=6.0,
    cbar_label="t-statistic",
    bg_kwargs={"cmap": "gray", "vmin": -20, "vmax": 0},
)
```

Pass an explicit `cmap` to override the automatic choice, `auto_range=False` to use
`vmin`/`vmax` directly with no zero-anchoring, or a
[`matplotlib.colors.Normalize`][matplotlib.colors.Normalize] instance as `norm` (for
example `TwoSlopeNorm`, `BoundaryNorm`, or `LogNorm`) for a custom mapping. A `norm`
overrides `vmin`, `vmax` and `auto_range`.

To add a statistical map to an existing plot, such as one from
[`plot_volume`][confusius.plotting.plot_volume], call
[`VolumePlotter.add_stat_map`][confusius.plotting.VolumePlotter.add_stat_map] on its
plotter, which picks the colormap and range the same way.
[`VolumePlotter.add_volume`][confusius.plotting.VolumePlotter.add_volume] leaves both to
you.

![Seed-based connectivity maps](../examples/_built/connectivity/atlas_seed_map_thumb_light.png#only-light)
![Seed-based connectivity maps](../examples/_built/connectivity/atlas_seed_map_thumb_dark.png#only-dark)

This figure comes from the [atlas-based seed connectivity maps
example](../examples/_built/connectivity/atlas_seed_map.md), which registers a recording
to an Allen-space template, resamples the [Allen Mouse Brain
Atlas][confusius.datasets.fetch_brainglobe_atlas] onto the recording's native grid, and
computes voxel-wise seed-based correlation maps with
[`SeedBasedMaps`][confusius.connectivity.SeedBasedMaps]. `SeedBasedMaps` stacks one map
per seed along a `region` dimension, so the figure uses `slice_mode="region"` to draw
one panel per seed (see [Slicing Over a Non-Spatial
Dimension](#slicing-over-a-non-spatial-dimension)).

## Overlaying Contours

Atlas outlines or region of interest (ROI) boundaries drawn over a volume plot give it
anatomical context. ConfUSIus represents masks as **integer label maps**: 0 is
background and each positive integer is a region.

### Contours on top of a Volume

!!! question "Registering your data to an atlas"
    This example assumes your fUSI data has already been registered to the Allen Mouse
    Brain atlas. See the [Atlases](atlas.md) guide for loading and working with brain
    atlases, and the [register a recording to an Allen fUSI
    template](../examples/_built/registration/register_to_allen_fusi_template.md)
    example for how to obtain the `transform` used in `atlas.atlas.resample_like` below.

The [`VolumePlotter`][confusius.plotting.VolumePlotter] returned by
[`plot_volume`][confusius.plotting.plot_volume] remembers which coordinate each panel
shows, so [`add_contours`][confusius.plotting.VolumePlotter.add_contours] draws each
outline on the matching panel. Masks from
[`get_masks`][confusius.atlas.AtlasAccessor.get_masks] carry their Allen colors in
`attrs["rgb_lookup"]`, so you don't need to pass colors:

```python
from confusius.datasets import fetch_brainglobe_atlas

# Load atlas and resample to fUSI space (see the registration example linked above).
atlas = fetch_brainglobe_atlas("allen_mouse_100um")
atlas_fusi = atlas.atlas.resample_like(mean_vol, transform)

# Step 1: display an average power Doppler volume.
plotter = cf.plotting.plot_volume(mean_vol.fusi.scale.db(), show_colorbar=False)

# Step 2: overlay contours. Allen colors are read from
# atlas_fusi.annotation.attrs["rgb_lookup"] automatically.
plotter.add_contours(atlas_fusi.annotation)
```

![Power Doppler volume with Allen atlas region contours overlaid](../examples/_built/registration/register_to_allen_fusi_template_thumb_light.png#only-light)
![Power Doppler volume with Allen atlas region contours overlaid](../examples/_built/registration/register_to_allen_fusi_template_thumb_dark.png#only-dark)

This figure comes from the [register a recording to an Allen fUSI template
example](../examples/_built/registration/register_to_allen_fusi_template.md), which
covers the full registration and atlas-resampling workflow.

Contours match panels by the plotter's `slice_mode` coordinate: by world position, within
half the mask's slice spacing, for `z`/`y`/`x`, or exactly, such as a region label, for a
non-spatial `slice_mode`. Mask slices missing from the volume are skipped with a
warning.

### Contours-only Grid

[`plot_contours`][confusius.plotting.plot_contours] draws contours without a
background image. Use it to check mask or atlas coverage across slices, or to draw
contours on your own [`Axes`][matplotlib.axes.Axes] without the panel matching of
[`VolumePlotter`][confusius.plotting.VolumePlotter]:

```python
# Contours on a black background (default).
# Same as cf.plotting.plot_contours(atlas_fusi.annotation, slice_mode="z").
plotter = atlas_fusi.annotation.fusi.plot.contours(slice_mode="z")

# Specific colors per region.
plotter = atlas_fusi.annotation.fusi.plot.contours(
    slice_mode="z", colors={1: "cyan", 2: "magenta"}
)
```

## Composite Plots

[`plot_composite`][confusius.plotting.plot_composite] overlays two volumes as a
**red/cyan composite**: the first volume sets the red channel and the second the cyan
(green and blue) channels. The live [registration progress
preview][confusius.registration.register_volume] uses the same colors. It's a quick way
to check how well two volumes line up: two sessions of one subject, a moving image and
its reference, or a registered output and its target.

### Basic Usage

```python
# Every third elevation slice keeps the figure compact while still showing the
# anatomical depth range.
composite_slices = list(angio["z"].isel(j=0, i=0).values[::3][:-1])

# Two angiography volumes from different sessions of the same subject.
# Same as cf.plotting.plot_composite(angio, angio_2, ...).
plotter = angio.fusi.plot.composite(
    angio_2, slice_coords=composite_slices, normalize_strategy="per_slice"
)
```

By default (`resample=True`), `angio_2` is resampled onto `angio`'s grid, so the
volumes don't need the same coordinates, only the same [world
units](voxeldata.md#world-units). The returned
[`VolumePlotter`][confusius.plotting.VolumePlotter] can draw atlas outlines over the
composite with [`add_contours`][confusius.plotting.VolumePlotter.add_contours].

![Red/cyan composite of two angiography sessions](../images/visualization/composite-light.png#only-light)
![Red/cyan composite of two angiography sessions](../images/visualization/composite-dark.png#only-dark)

### Normalization Strategies

`normalize_strategy` controls how voxel intensities are mapped into the `[0, 1]`
range that drives each channel:

| Strategy | Per-array range | When to use |
|---|---|---|
| `"per_volume"` (default) | one range per volume | Each input is shown at its own contrast; preserves within-volume relative brightness. |
| `"per_slice"` | one range per slice | Maximizes contrast per slice; improves within-slice comparability. |
| `"shared"` | one range across volumes | Preserves absolute intensity differences between the two inputs. |

### Skipping Resampling

If the volumes already share a grid, for example because one was registered onto the
other, pass `resample=False` to skip resampling:

```python
plotter = fixed.fusi.plot.composite(registered_moving, resample=False)
```

The two arrays must then have the same dimensions and shape, and coordinates that
match within `numpy.allclose`-style tolerances (`rtol=1e-5` and `atol=1e-8` by default).
`data2` then takes `data1`'s coordinates exactly. Widen `rtol` or `atol` for grids you
know are equivalent despite a small offset.

## Carpet Plots

A **carpet plot**, also called a grayplot or Power plot[^power2017], draws each voxel's
time series as one row of an image, with time along the x-axis. Rows are z-scored by
default, so motion artifacts, global signal transients and outlier volumes show up as
vertical stripes or abrupt changes in intensity. Carpet plots are mostly used for
quality control; the [Quality Control](quality-control.md) guide covers other QC
metrics.

### Basic Usage

```python
import confusius as cf

brain_mask = cf.load("brain_mask.zarr")

# Same as cf.plotting.plot_carpet(pwd, mask=brain_mask).
fig, ax = pwd.fusi.plot.carpet(mask=brain_mask)
```

Without a `mask`, the plot shows every non-zero voxel. With one, it shows the voxels
where the mask is `True`, or non-zero for an integer label map. See
[`plot_carpet`][confusius.plotting.plot_carpet] for other options.

![Carpet plot of power Doppler voxel time-series](../images/visualization/carpet-plot-light.png#only-light)
![Carpet plot of power Doppler voxel time-series](../images/visualization/carpet-plot-dark.png#only-dark)

## Matrix Plots

[`plot_matrix`][confusius.plotting.plot_matrix] plots any square 2D matrix: a
region-by-region correlation or connectivity matrix, a confusion matrix, or any other
`(n, n)` array. `triangle` shows only the lower or upper triangle, and `grid` draws grid
lines. `groups` marks contiguous blocks of rows and columns with colored strips, which
labels anatomical groups such as cortex and thalamus without coloring every region.
Calling `plot_matrix` twice with complementary `triangle` values shows two matrices on
the same axes, for example an estimate below the diagonal and its significance mask
above it.

```python
import confusius as cf

fig, ax = cf.plotting.plot_matrix(
    connectivity,
    labels=region_order,
    groups=group_labels,
    group_colors=group_colors,
    grid="gray",
    cbar_label="correlation",
)
```

![Region correlation matrix](../examples/_built/connectivity/atlas_correlation_matrix_thumb_light.png#only-light)
![Region correlation matrix](../examples/_built/connectivity/atlas_correlation_matrix_thumb_dark.png#only-dark)

This figure comes from the [atlas-based region correlation matrix
example](../examples/_built/connectivity/atlas_correlation_matrix.md), which registers a
recording to an Allen-space template, resamples the [Allen Mouse Brain
Atlas][confusius.datasets.fetch_brainglobe_atlas] onto the recording's native grid, and
extracts region signals. Its `group_colors` come from the atlas, so each area has its
official Allen color.

## Plotting Functions

| Tool | Backend | Best for |
|---|---|---|
| [`plot_napari`][confusius.plotting.plot_napari] / [`.fusi.plot.napari()`][confusius.xarray.FUSIPlotAccessor.napari] | napari | Interactive exploration of 3D+t datasets |
| [`draw_napari_labels`][confusius.plotting.draw_napari_labels] / [`.fusi.plot.draw_napari_labels()`][confusius.xarray.FUSIPlotAccessor.draw_napari_labels] + [`extract_labels_from_layer`][confusius.plotting.extract_labels_from_layer] / [`.fusi.plot.extract_labels_from_layer()`][confusius.xarray.FUSIPlotAccessor.extract_labels_from_layer] | napari | Interactive manual ROI drawing |
| [`plot_volume`][confusius.plotting.plot_volume] / [`.fusi.plot.volume()`][confusius.xarray.FUSIPlotAccessor.volume] | Matplotlib | Static slice grids |
| [`plot_contours`][confusius.plotting.plot_contours] / [`.fusi.plot.contours()`][confusius.xarray.FUSIPlotAccessor.contours] | Matplotlib | Contour-only grids (masks or atlas outlines) |
| [`plot_composite`][confusius.plotting.plot_composite] / [`.fusi.plot.composite()`][confusius.xarray.FUSIPlotAccessor.composite] | Matplotlib | Composite plots of two volumes |
| [`plot_stat_map`][confusius.plotting.plot_stat_map] / [`.fusi.plot.stat_map()`][confusius.xarray.FUSIPlotAccessor.stat_map] | Matplotlib | Statistical overlays on an anatomical background |
| [`plot_carpet`][confusius.plotting.plot_carpet] / [`.fusi.plot.carpet()`][confusius.xarray.FUSIPlotAccessor.carpet] | Matplotlib | Voxel time-series raster (quality control) |
| [`plot_matrix`][confusius.plotting.plot_matrix] | Matplotlib | Any square 2D matrix (e.g. correlation, connectivity, or statistical matrices) |

See the [Plotting API reference](../api/plotting.md) and the [Xarray Integration API
reference](../api/xarray.md) for every parameter.

[^power2017]:
    Power, Jonathan D. "A Simple but Useful Way to Assess fMRI Scan Qualities."
    NeuroImage, vol. 154, July 2017, pp. 150–58. DOI.org (Crossref),
    <https://doi.org/10.1016/j.neuroimage.2016.08.009>.

[^nunez2022]:
    Nunez-Elizalde, A. O., et al. "A Neurophysiological fUSI-BIDS dataset from awake,
    behaving mice." figshare dataset, 2022. DOI.org (Datacite),
    <https://doi.org/10.6084/m9.figshare.19316228>; the fUSI-BIDS re-export is hosted
    in the [ConfUSIus dataset collection](https://github.com/confusius-tools/confusius-datasets).
