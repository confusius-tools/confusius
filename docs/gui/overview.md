---
icon: lucide/layout-dashboard
---

# ConfUSIus Graphical Interface

ConfUSIus ships a [napari](https://napari.org) plugin for exploring fUSI data,
inspecting signals and checking data quality without writing code.

!!! question "New to napari?"
    This guide only covers ConfUSIus features. If napari is new to you, start with the
    official [napari tutorials](https://napari.org/stable/tutorials/index.html), which
    cover the viewer, layers, and annotation tools. The napari [plugin
    hub](https://napari-hub.org) also lists plugins for loading videos, multimodal
    recordings and more, all usable alongside ConfUSIus.

![ConfUSIus plugin overview](../images/gui/plugin-signals.png)

## Launching the Plugin

The `confusius` command is available in any Python environment where ConfUSIus is
installed (see the [Installation guide](../user-guide/installation.md)).
[`uvx`](https://docs.astral.sh/uv/guides/tools/) can also fetch and run ConfUSIus
without installing it first.

There are two ways to start the plugin:

=== "From inside napari"

    Open napari, then go to **Plugins > ConfUSIus**. The ConfUSIus sidebar docks on the
    right side of the viewer.

=== "From the terminal"

    Run `confusius` to open napari with the ConfUSIus sidebar:

    ```bash
    confusius
    ```

    Or run it with `uvx`, without installing it:

    ```bash
    uvx -p 3.14 confusius
    ```

The sidebar has six panels, [Data I/O](plugin.md#data-io-panel),
[Atlas](plugin.md#atlas-panel), [Signals](plugin.md#signals-panel),
[Events](plugin.md#events-panel), [QC](plugin.md#qc-panel), and
[Registration](plugin.md#registration-panel), each of which expands or collapses on its
own. For a walkthrough inside napari, click **Take a Tour** in the upper-right corner of
the sidebar header.

!!! tip "Running napari programmatically"
    To open napari from a Python script or Jupyter notebook, see the
    [Visualization](../user-guide/visualization.md#interactive-exploration-with-napari)
    guide, which covers [`plot_napari`][confusius.plotting.plot_napari] and related
    functions.

## Opening Data

!!! tip "Try the built-in samples"
    To follow along without your own data, open **File > Open Sample**, which lists
    recordings from [ConfUSIus' dataset fetchers][confusius.datasets].

### Recommended: Data Panel and CLI

Open files from the [Data Panel](plugin.md#data-io-panel), or pass one or more paths to
the `confusius` command on launch:

```bash
confusius path/to/data.zarr path/to/other/data.zarr
```

Both use [`confusius.load()`][confusius.load], so each layer keeps the full
[VoxelData array](../user-guide/voxeldata.md), with its dimensions, coordinates and file
metadata, for the Signals and QC panels to use. Integer and boolean files, such as atlas
annotations or ROI masks, open as `Labels` layers with one color per label; other files
open as `Image` layers.

The whole array is loaded into memory by default, so scrubbing through time stays
responsive. For files that don't fit in RAM, lazy loading keeps the array Dask-backed:
the layer appears at once and slices are read from disk as needed. Enable it with **Load
lazily** in the Data Panel, or with `--lazy` on the command line:

```bash
confusius --lazy path/to/data.zarr
```

A Zarr store holding several variables, such as an atlas written by
[`save_atlas`][confusius.io.save_atlas], opens as one layer per variable, named after
the file with a `[<variable>]` suffix. Images are added first, so label maps such as
the atlas annotation are drawn on top.

### Multi-pose recordings

A recording with a `pose` dimension opens as one layer per pose, named after the file
with a `[pose <label>]` suffix and positioned with that pose's own voxel-to-world
affine. The image layers of a recording share their contrast limits. Each layer then
behaves like a single-pose recording: it can be inspected, registered, and saved on its
own.

### Alternative: napari file readers

ConfUSIus also registers native napari file readers for NIfTI, Iconeus SCAN and RAW,
and Zarr files: drag files onto the canvas, or use **File > Open** (++ctrl+o++), without
switching to the Data Panel. As with the Data Panel, integer files open as `Labels`
layers. An Iconeus RAW file opens
only when its `.hraw` metadata file is in the same folder, and its complex IQ data is
shown as its magnitude.

## Saving Data

### Recommended: Data I/O Panel

The save section of the [Data I/O Panel](plugin.md#exporting-data) exports any layer to
NIfTI or Zarr. Select the layer, optionally pick a template layer to borrow physical
coordinates from, enter an output path, and click **Save**.

!!! info "Multi-pose recordings"
    Each pose layer is saved on its own, as a single-pose file. To write every pose to
    one file, use the Python API.

### Alternative: napari file writers

ConfUSIus also registers native napari writers for NIfTI and Zarr files: save any image
or labels layer with **File > Save Selected Layer** (++ctrl+s++) without switching to
the Data I/O Panel. They save a layer as the Data I/O Panel does without a
template: the layer's own DataArray when it has one, otherwise coordinates rebuilt from
the layer's scale, translation, axis labels, and units. They cannot borrow coordinates
from another layer.

## Next Steps

- [Using the Plugin](plugin.md): a walkthrough of each panel, including loading and
  saving.
- [Visualization](../user-guide/visualization.md): programmatic napari and Matplotlib
  plotting from Python.
- [Quality Control](../user-guide/quality-control.md): background and interpretation of
  the QC metrics computed by the plugin.
- [napari tutorials](https://napari.org/stable/tutorials/index.html): official guides
  covering the viewer, layer system, and annotation tools.
- [napari hub](https://napari-hub.org): community plugins for loading additional data
  types and extending the viewer.
