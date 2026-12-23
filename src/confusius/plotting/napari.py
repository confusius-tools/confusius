"""Napari-based visualization utilities for fUSI data.

ConfUSIus loads SCAN and NIfTI volumes with native voxel dimensions such as `k/j/i`
and linked world coordinates such as `z/y/x`, defined by a voxel-to-world affine.
Displayed data keeps its native voxel dims and voxel-to-world index throughout --
napari's `axis_labels` layer parameter supplies the world-name (`z`/`y`/`x`) display
labels, so there is no need to rename the array's own dims. Oblique/sheared data is
resampled onto an axis-aligned world grid first, since napari's `scale`/`translate`
model can't represent oblique geometry; axis-aligned data needs no resampling.
"""

from typing import TYPE_CHECKING, Any, Literal, cast

import napari
import numpy as np
import xarray as xr

from confusius._dims import CORE_DIMS, POSE_DIM, TIME_DIM, VOXEL_DIMS, WORLD_DIMS
from confusius._utils.napari import (
    build_napari_layer_data,
    get_napari_layer_geometry,
    share_image_contrast_limits,
)
from confusius.registration import resample_like
from confusius.validation import canonicalize_voxeldata
from confusius.xarray import create_voxeldata

if TYPE_CHECKING:
    from napari import Viewer
    from napari.layers import Image, Labels


def _add_layer(
    viewer: "Viewer | None",
    built_layer: tuple[Any, dict[str, Any], Literal["image", "labels"]],
    show_colorbar: bool,
    dim_order: tuple[str, ...] | None,
    layer_kwargs: dict[str, Any],
) -> "tuple[Viewer, Image | Labels]":
    """Add one built layer to a napari viewer.

    Parameters
    ----------
    viewer : napari.Viewer, optional
        Viewer to add the layer to. If not provided, a new viewer is created.
    built_layer : tuple[Any, dict[str, Any], Literal["image", "labels"]]
        Layer payload, keyword arguments, and resolved layer type, as returned by
        `build_napari_layer_data`.
    show_colorbar : bool
        Whether to show the colorbar. Only applies to image layers.
    dim_order : tuple[str, ...], optional
        Dimension ordering for the spatial axes, given as world axis names
        (`z`/`y`/`x`). If not provided, singleton spatial dimensions are placed
        first so the canvas always shows the two axes that actually vary.
    layer_kwargs : dict[str, Any]
        Caller-provided keyword arguments for the layer creation method. They take
        precedence over the built ones and are not modified.

    Returns
    -------
    viewer : napari.Viewer
        Viewer holding the new layer.
    layer : napari.layers.Image or napari.layers.Labels
        The layer added to the viewer.

    Raises
    ------
    ValueError
        If `dim_order` does not list every world axis (and every other non-time
        dimension) exactly once.
    """
    plot_data, built_kwargs, resolved_layer_type = built_layer
    layer_kwargs = dict(layer_kwargs)
    data = built_kwargs["metadata"]["xarray"]

    all_dims = [str(dim) for dim in data.dims]
    time_dim = TIME_DIM if TIME_DIM in all_dims else None
    spatial_dims = [d for d in all_dims if d != time_dim]

    if dim_order is not None:
        # The display grid is world-aligned (see build_napari_layer_data), so its
        # native dims k/j/i run along world z/y/x.
        world_to_voxel = dict(zip(WORLD_DIMS, VOXEL_DIMS, strict=True))
        expected = [
            dict(zip(VOXEL_DIMS, WORLD_DIMS, strict=True)).get(d, d)
            for d in spatial_dims
        ]
        if len(dim_order) != len(spatial_dims) or set(dim_order) != set(expected):
            raise ValueError(
                f"dim_order {tuple(dim_order)} does not match the displayed axes "
                f"{tuple(expected)}."
            )
        dim_order = tuple(world_to_voxel.get(d, d) for d in dim_order)
    else:
        # Planar data has one or more singleton spatial dims (e.g. the elevation
        # axis of a single-slice acquisition). Default to displaying those as
        # sliders rather than relying on napari's "last two axes are the canvas"
        # convention, so the canvas always shows the two axes that actually vary,
        # regardless of how the voxel-to-world affine maps them.
        dim_order = tuple(sorted(spatial_dims, key=lambda d: data.sizes[d] != 1))

    # Caller-provided layer kwargs take precedence over the built ones, except for
    # `metadata["xarray"]`, which always holds the displayed DataArray.
    built_metadata = built_kwargs.pop("metadata")
    for key, value in built_kwargs.items():
        layer_kwargs.setdefault(key, value)
    layer_kwargs["metadata"] = {
        **built_metadata,
        **layer_kwargs.get("metadata", {}),
        "xarray": data,
    }

    if resolved_layer_type == "image":
        # The last 2 (2D) or 3 (3D) dimensions are the displayed spatial axes.
        order = []
        if time_dim:
            order.append(all_dims.index(time_dim))
        for dim in dim_order:
            if dim in all_dims:
                order.append(all_dims.index(dim))
        layer_kwargs["order"] = tuple(order)

        viewer, layer = napari.imshow(plot_data, viewer=viewer, **layer_kwargs)
        # napari.imshow stubs declare list[Image] but at runtime returns Image
        # directly: cast to silence the type checker.
        layer = cast("Image", layer)

        if show_colorbar:
            layer.colorbar.visible = True

    else:
        if viewer is None:
            viewer = napari.Viewer()
        layer = viewer.add_labels(plot_data, **layer_kwargs)

    return viewer, layer


def plot_napari(
    data: xr.DataArray,
    show_colorbar: bool = True,
    show_scale_bar: bool = True,
    dim_order: tuple[str, ...] | None = None,
    viewer: "Viewer | None" = None,
    layer_type: Literal["image", "labels", "auto"] = "auto",
    resample_interpolation: Literal["linear", "nearest", "bspline"] | None = None,
    resample_fill_value: float | None = None,
    **layer_kwargs,
) -> "tuple[Viewer, list[Image | Labels]]":
    """Display fUSI data using the napari viewer.

    Parameters
    ----------
    data : xarray.DataArray
        Input data array to visualize. Must carry a `VoxelToWorldIndex` (native
        voxel dimensions `(..., k, j, i)` deriving world `z/y/x`
        coordinates). Use `dim_order` to specify a different displayed spatial
        ordering. Can be image data or label/mask data (e.g., ROIs, segmentations).
        Arrays with a `pose` dimension are split into one layer per pose, each
        positioned using its own voxel-to-world affine.
    show_colorbar : bool, default: True
        Whether to show the colorbar. Only applies to image layers.
    show_scale_bar : bool, default: True
        Whether to show the scale bar.
    dim_order : tuple[str, ...], optional
        Dimension ordering for the spatial axes (last three dimensions), given as
        world axis names, e.g. `("y", "z", "x")` to slice along depth. If not
        provided, singleton spatial dimensions (e.g. the elevation axis of a
        single-slice acquisition) are placed first so the canvas always shows the
        two axes that actually vary; otherwise the `(z, y, x)` order is used.
    viewer : napari.Viewer, optional
        Existing napari viewer to add the layer to. If not provided, a new viewer
        is created.
    layer_type : {"image", "labels", "auto"}, default: "auto"
        Type of layer to create. Use "image" for fUSI data and "labels" for
        ROI masks, segmentations, or other label data. "auto" picks "labels" for integer
        or boolean data and "image" otherwise.
    resample_interpolation : {"linear", "nearest", "bspline"}, optional
        Interpolation method used when resampling oblique (non-axis-aligned)
        voxel-to-world `data` onto an axis-aligned world grid for display. If not
        provided, defaults to `"nearest"` for labels layers (including those
        inferred with `layer_type="auto"`; blending distinct integer labels
        together is never meaningful) and `"linear"` for image layers.
    resample_fill_value : float, optional
        Value assigned to voxels outside `data`'s field of view after resampling
        oblique data. If not provided, defaults to `data`'s own minimum value.
    **layer_kwargs
        Additional keyword arguments passed to the layer creation method
        (`napari.imshow` for images or `viewer.add_labels` for labels).
        For image layers, if `data.attrs` contains `"cmap"` and `"colormap"`
        is not in `layer_kwargs`, the attribute is used as the colormap.
        For labels layers, if `data.attrs` contains `"cmap"` and `"norm"`
        (as set by atlas functions) and `"colormap"` is not in `layer_kwargs`,
        a per-label color dict is built automatically from those attributes.
        An explicit `name` overrides `data.name`. Multipose layers append
        `" [pose {pose}]"` using each pose's coordinate value. Unnamed multipose
        arrays use `"data"` as the base name.

    Returns
    -------
    viewer : napari.Viewer
        The napari viewer instance with the layer added.
    layers : list of napari.layers.Image or napari.layers.Labels
        Layers added to the viewer, in pose order. Always a list, including when
        the input has no `pose` dimension or contains only one pose.

    Notes
    -----
    Complex-valued data is converted to magnitude (`abs(data)`) before display.

    Napari's axis labels always show world `z`/`y`/`x` names, even though the
    displayed layer keeps `data`'s native voxel dims and index. Oblique or sheared
    data is resampled to an axis-aligned world grid first, because this display path
    does not yet pass `data.vd`'s rotation/shear through as a napari layer
    `affine`.

    The layer's `scale` and `translate` come from the array's voxel-to-world
    geometry: the world spacing of each voxel dimension (`.vd.spacing`), including
    singleton ones such as the elevation axis of a single-slice acquisition, and
    the world origin (`.vd.origin`). `scale` is negative along a voxel dimension that
    runs against its world axis, such as after a flip or a 180° rotation. Datasets with
    different fields of view therefore overlay correctly when added to the same viewer.
    Other displayed dimensions, such as `time`, use the median step and first value of
    their own coordinate, with a warning when it is not uniformly sampled; a
    single-point coordinate gets unit spacing.

    The world units (`.vd.world_units`) and the `time` coordinate's units are
    forwarded to napari as the `units` layer parameter, which populates the status
    bar with world coordinates and sets the scale bar unit.

    Examples
    --------
    >>> import confusius as cf
    >>> from confusius.plotting import plot_napari
    >>> data = cf.load("output.nii.gz")
    >>> viewer, layers = plot_napari(data)

    >>> # Custom contrast limits
    >>> viewer, layers = plot_napari(data, contrast_limits=(0, 100))

    >>> # Different dimension ordering (e.g., depth, elevation, lateral)
    >>> viewer, layers = plot_napari(data, dim_order=("y", "z", "x"))

    >>> # Add a second dataset as a new layer in an existing viewer
    >>> viewer, layers = plot_napari(data1)
    >>> viewer, layers = plot_napari(data2, viewer=viewer)

    >>> # Display ROI labels (e.g., segmentation mask)
    >>> roi_mask = cf.load("roi_mask.nii.gz")
    >>> viewer, layers = plot_napari(roi_mask, layer_type="labels")

    >>> # Overlay labels on existing image
    >>> viewer, layers = plot_napari(data)
    >>> viewer, layers = plot_napari(roi_mask, viewer=viewer, layer_type="labels")
    """
    built_layers = build_napari_layer_data(
        data,
        name=layer_kwargs.pop("name", None),
        layer_type=layer_type,
        resample_interpolation=resample_interpolation,
        resample_fill_value=resample_fill_value,
    )
    # Automatic contrast limits are computed up front and passed at layer creation,
    # so all poses share one display range. This also avoids napari 0.6.6+ leaving
    # them at (0, 1) for non-numpy data (Dask), whose own computation is deferred to
    # the async slice worker. See https://github.com/napari/napari/pull/8756.
    if layer_kwargs.get("contrast_limits") is None:
        layer_kwargs.pop("contrast_limits", None)
        share_image_contrast_limits(built_layers)

    layers: list[Image | Labels] = []
    for built_layer in built_layers:
        viewer, layer = _add_layer(
            viewer, built_layer, show_colorbar, dim_order, layer_kwargs
        )
        layers.append(layer)

    assert viewer is not None
    viewer.canvas.overlays.scale_bar.visible = show_scale_bar

    return viewer, layers


def _make_label_template(data: xr.DataArray, name: str) -> xr.DataArray:
    """Return an all-zero int32 label map on the spatial grid of a VoxelData array.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array whose spatial grid the label map uses.
    name : str
        Name of the label map.

    Returns
    -------
    xarray.DataArray
        All-zero label map, without the time dimension or attributes of `data`.
    """
    # Selecting a single frame leaves a scalar time and a slice_time coordinate
    # indexed only by the sweep dimension. Neither belongs on a label map.
    data = data.drop_vars(
        [
            coord_name
            for coord_name, coord in data.coords.items()
            if coord_name in (TIME_DIM, "slice_time") or TIME_DIM in coord.dims
        ]
    )
    if TIME_DIM in data.dims:
        data = data.isel({TIME_DIM: 0})
    template = data.copy(data=np.zeros(data.shape, dtype=np.int32))
    template.attrs = {}
    return template.rename(name)


def draw_napari_labels(
    data: xr.DataArray,
    labels_layer_name: str = "labels",
    viewer: "Viewer | None" = None,
    **kwargs,
) -> "tuple[Viewer, Labels]":
    """Open a napari viewer to interactively paint integer labels over fUSI data.

    Displays the data as an image layer and adds an empty Labels layer on top. The user
    can paint integer labels directly on the image using napari's brush tool. After
    painting, call [`extract_labels_from_layer`][confusius.plotting.extract_labels_from_layer] with the
    returned Labels layer and the original data to obtain an integer label map as a
    DataArray on the same voxel grid.

    Parameters
    ----------
    data : xarray.DataArray
        Input data array to display as the background image. Typically a time-averaged
        power Doppler frame, e.g. `data.mean("time")`. Select a single pose first
        for multipose data.
    labels_layer_name : str, default: "labels"
        Name assigned to the Labels layer added to the viewer.
    viewer : napari.Viewer, optional
        Existing napari viewer to add layers to. If not provided, a new viewer
        is created via [`plot_napari`][confusius.plotting.plot_napari].
    **kwargs
        Additional keyword arguments forwarded to
        [`plot_napari`][confusius.plotting.plot_napari] for the image layer
        (e.g. `colormap`, `contrast_limits`).

    Returns
    -------
    viewer : napari.Viewer
        The napari viewer instance with the image and Labels layers.
    labels_layer : napari.layers.Labels
        The empty Labels layer initialised to zeros. After the user paints
        labels in the viewer, pass this layer to
        [`extract_labels_from_layer`][confusius.plotting.extract_labels_from_layer] to obtain
        an integer label map.

    Raises
    ------
    ValueError
        If `data` is not a VoxelData array or still has a `pose` dimension.
        Select one pose with `data.isel(pose=p)` before drawing labels.

    Notes
    -----
    The Labels layer is initialised with the same `scale` and `translate`
    parameters as the image layer so that the napari canvas shows a consistent
    world coordinate frame regardless of voxel spacing or data origin.

    Oblique or sheared input is interpolated onto an axis-aligned grid for display;
    extraction then uses nearest-neighbor interpolation to return painted labels
    to the original grid. Thin regions and boundaries can change in this round trip.
    Prefer drawing in an existing axis-aligned acquisition/scanner frame when
    available. A known world-space transform can be applied with
    [`.vd.apply_affine`][voxeldata.accessors.VoxelDataAccessor.apply_affine] without
    resampling voxels; labels must be transformed consistently when changing frames.

    Examples
    --------
    >>> import confusius as cf
    >>> pwd = cf.load("power_doppler.nii.gz")
    >>> # Display the time-averaged image and add an interactive Labels layer.
    >>> viewer, labels_layer = draw_napari_labels(pwd.mean("time"))
    >>> # … paint labels in the viewer …
    >>> # Convert painted labels to an integer label map DataArray.
    >>> label_map = extract_labels_from_layer(labels_layer, pwd.mean("time"))
    """
    data = canonicalize_voxeldata(data)
    if POSE_DIM in data.dims:
        raise ValueError("Select a single pose before drawing labels.")
    # The painting background is an intensity image, regardless of its dtype.
    kwargs["layer_type"] = "image"
    viewer, [image_layer] = plot_napari(data, viewer=viewer, **kwargs)
    display_data = cast(xr.DataArray, image_layer.metadata["xarray"])

    all_dims = [str(dim) for dim in display_data.dims]
    time_dim = TIME_DIM if TIME_DIM in all_dims else None
    spatial_dims = [dim for dim in all_dims if dim != time_dim]
    spatial_indices = [all_dims.index(dim) for dim in spatial_dims]
    scale, translate, axis_labels, all_units, _, _ = get_napari_layer_geometry(
        display_data
    )

    labels_array = np.zeros(
        tuple(display_data.sizes[dim] for dim in spatial_dims), dtype=np.int32
    )
    labels_kwargs: dict[str, Any] = {
        "scale": [scale[i] for i in spatial_indices],
        "translate": [translate[i] for i in spatial_indices],
        "axis_labels": [axis_labels[i] for i in spatial_indices],
        # The napari writers save the layer's `source_xarray` with the painted edits,
        # so the metadata holds label templates rather than the background image,
        # which would otherwise be saved in place of the labels.
        "metadata": {
            "xarray": _make_label_template(display_data, labels_layer_name),
            "source_xarray": _make_label_template(data, labels_layer_name),
        },
    }
    units = [all_units[i] for i in spatial_indices]
    if any(unit is not None for unit in units):
        labels_kwargs["units"] = units

    # napari injects `add_labels` onto `ViewerModel` as a plain function, so ty reads
    # the first argument as `self`.
    labels_layer = viewer.add_labels(
        labels_array,  # ty: ignore[invalid-argument-type]
        name=labels_layer_name,
        **labels_kwargs,
    )

    return viewer, labels_layer


def extract_labels_from_layer(
    labels_layer: "Labels",
    data: xr.DataArray,
) -> xr.DataArray:
    """Convert a napari Labels layer to an integer label map DataArray.

    Reads the integer array painted in `labels_layer` and wraps it in a VoxelData
    array on `data`'s voxel grid. The result is compatible with
    [`extract_with_labels`][voxeldata.extract.labels.extract_with_labels],
    [`plot_contours`][confusius.plotting.plot_contours], and
    [`VolumePlotter.add_contours`][confusius.plotting.VolumePlotter.add_contours].

    Parameters
    ----------
    labels_layer : napari.layers.Labels
        A Labels layer populated by the user (e.g. via
        [`draw_napari_labels`][confusius.plotting.draw_napari_labels]). Integer values
        identify distinct regions; zero is the background and is excluded from
        downstream analyses.
    data : xarray.DataArray
        Reference VoxelData array. Its voxel grid defines the shape, labels, and
        geometry of the output. A time dimension, if present, is ignored: the
        label map is purely spatial.

    Returns
    -------
    xarray.DataArray
        Stacked integer VoxelData array where the `mask` coordinate holds each unique
        non-zero label integer. Each layer has values `m` where the user painted label
        `m` and `0` elsewhere. This format is directly compatible with
        [`extract_with_labels`][voxeldata.extract.labels.extract_with_labels],
        [`plot_contours`][confusius.plotting.plot_contours], and
        [`VolumePlotter.add_contours`][confusius.plotting.VolumePlotter.add_contours],
        and can be sliced by label (e.g. `label_map.sel(mask=2)`) for per-label display.
        The `attrs` dict carries:

        - `"long_name"`: "Drawn label map"
        - `"labels_layer_name"`: name of the source napari layer.
        - `"rgb_lookup"`: `dict[int, list[int]]` mapping each non-zero label to its
          `[r, g, b]` color (0–255) as painted in napari.

    Raises
    ------
    ValueError
        If the layer shape does not match its voxel grid, or no non-zero labels
        remain on the reference grid.

    Notes
    -----
    Painted labels are read on the display grid stored in the layer's `xarray`
    metadata, then resampled onto `data`'s grid with nearest-neighbor interpolation
    and zero background when the grids differ. Without that metadata, the layer
    is assumed to use `data`'s grid. Nearest-neighbor interpolation preserves label
    IDs but can change boundaries or remove thin regions. Prefer drawing on an
    existing axis-aligned grid to avoid this interpolation round trip.

    Per-label colors are read from `labels_layer.get_color(label)`, which works for both
    the default cyclic colormap and any `DirectLabelColormap` set on the layer.

    Examples
    --------
    >>> import confusius as cf
    >>> pwd = cf.load("output.zarr", variable="power_doppler").compute()
    >>> viewer, labels_layer = draw_napari_labels(pwd.mean("time"))
    >>> # … paint labels in the viewer …
    >>> label_map = extract_labels_from_layer(labels_layer, pwd.mean("time"))
    >>> label_map.dims
    ('mask', 'k', 'j', 'i')
    >>> # Slice a single label for display alongside a seed map.
    >>> label_map.sel(mask=2)
    >>> # Use the label map for region-based analysis.
    >>> from voxeldata.extract import extract_with_labels
    >>> signals = extract_with_labels(pwd, label_map)
    """
    data = canonicalize_voxeldata(data)

    label_array = np.asarray(labels_layer.data)
    all_dims = [str(dim) for dim in data.dims]
    time_dim = TIME_DIM if TIME_DIM in all_dims else None
    spatial_dims = [d for d in all_dims if d != time_dim]
    metadata_data = labels_layer.metadata.get("xarray")
    display_data = (
        canonicalize_voxeldata(metadata_data)
        if isinstance(metadata_data, xr.DataArray)
        else data
    )
    display_dims = [str(dim) for dim in display_data.dims if dim != TIME_DIM]
    if label_array.shape != tuple(display_data.sizes[dim] for dim in display_dims):
        raise ValueError("labels_layer shape does not match its voxel grid.")

    # Equal array shapes do not imply equal physical grids after display resampling.
    if not display_data.xindexes["z"].equals(data.xindexes["z"]):
        painted = create_voxeldata(
            label_array,
            dims=display_dims,
            k=display_data.coords["k"],
            j=display_data.coords["j"],
            i=display_data.coords["i"],
            pose=display_data.coords.get(POSE_DIM)
            if POSE_DIM in display_dims
            else None,
            voxel_to_world=display_data.vd.voxel_to_world,
            units=display_data.vd.world_units,
        )
        label_array = resample_like(
            painted, data, np.eye(4), interpolation="nearest", fill_value=0
        ).values

    # Copy auxiliary spatial coordinates only. Native voxel coords and `pose` are
    # passed through `create_voxeldata`; derived `z`/`y`/`x` are rebuilt from the index.
    aux_coords = {
        name: coord
        for name, coord in data.coords.items()
        if set(coord.dims).issubset(spatial_dims)
        and name not in WORLD_DIMS
        and name not in CORE_DIMS
    }

    # Build a color lookup from the napari layer so downstream consumers
    # (plot_napari, VolumePlotter.add_volume, add_contours) can render each
    # label with exactly the color the user painted in the viewer.
    # get_color() returns RGBA in [0, 1] for any non-zero label and works for
    # both the default CyclicLabelColormap and any DirectLabelColormap.
    unique_labels = np.unique(label_array)
    unique_labels = unique_labels[unique_labels != 0]
    rgb_lookup: dict[int, list[int]] = {}
    for label in unique_labels:
        label_id = np.int64(label).item()
        rgba = labels_layer.get_color(label_id)
        if rgba is not None:
            # Store 0-255 RGB (drop alpha) to match the atlas annotation convention.
            rgb_lookup[label_id] = [round(c * 255) for c in rgba[:3]]

    # Build one layer per label so the output matches the stacked mask format
    # returned by the atlas accessor's get_masks: dims=["mask", *spatial_dims] with the
    # mask coordinate holding integer label IDs. This allows per-label slicing
    # (e.g. label_map.sel(mask=2)) and is directly accepted by
    # extract_with_labels, plot_contours, and add_contours.
    if len(unique_labels) == 0:
        raise ValueError("No non-zero labels remain on the reference grid.")

    layers = [np.where(label_array == k, k, 0).astype(np.int32) for k in unique_labels]
    stacked = np.stack(layers, axis=0)

    label_map = create_voxeldata(
        stacked,
        dims=["mask", *spatial_dims],
        extra_coords={"mask": unique_labels.astype(np.int32)},
        pose=data.coords.get(POSE_DIM) if POSE_DIM in spatial_dims else None,
        k=data.coords.get("k") if "k" in spatial_dims else None,
        j=data.coords.get("j") if "j" in spatial_dims else None,
        i=data.coords.get("i") if "i" in spatial_dims else None,
        voxel_to_world=data.vd.voxel_to_world,
        units=data.vd.world_units,
        attrs={
            "long_name": "Drawn label map",
            "labels_layer_name": labels_layer.name,
            "rgb_lookup": rgb_lookup,
        },
    )
    return label_map.assign_coords(aux_coords) if aux_coords else label_map
