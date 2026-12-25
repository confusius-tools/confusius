"""Napari layer-construction helpers shared by the CLI, GUI panels, and file readers."""

import warnings
from collections import defaultdict
from collections.abc import Hashable
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from napari.layers.utils.layer_utils import calc_data_range
from napari.types import FullLayerData
from napari.utils.colormaps import DirectLabelColormap, ensure_colormap
from napari.utils.notifications import show_warning

from confusius._dims import POSE_DIM, TIME_DIM, VOXEL_DIMS
from confusius._utils.atlas import build_atlas_cmap_and_norm
from confusius._utils.coordinates import (
    get_coordinate_origins,
    get_coordinate_spacings_best_effort,
)
from confusius._utils.stack import find_stack_level


def format_napari_unit(unit: Any) -> str | None:
    """Format a napari axis unit for a VoxelData array.

    Parameters
    ----------
    unit : pint.Unit or str or None
        Unit reported by the layer for one axis.

    Returns
    -------
    str or None
        Short symbol for a Pint unit, such as `mm` or `um`, or the original
        string. Missing units and napari's default `pixel` yield `None`.
    """
    if unit is None or str(unit) == "pixel":
        return None
    if isinstance(unit, str):
        return unit
    return format(unit, "~").replace("\u00b5", "u").replace("\u03bc", "u")


def load_voxeldata_arrays(path: str | Path) -> dict[str, xr.DataArray]:
    """Load every VoxelData array a file holds, keyed by layer name.

    Most files hold one array, named after the file. A Zarr store holding several
    VoxelData variables, such as an atlas, gives one array per variable, named
    `"<file> [<variable>]"`, with images before label maps.

    Parameters
    ----------
    path : str or pathlib.Path
        File or Zarr store to load with [`confusius.load`][confusius.load].

    Returns
    -------
    dict[str, xarray.DataArray]
        Loaded arrays keyed by the name to give their napari layers.
    """
    from confusius.io import load

    path = Path(path)
    name = path.name
    if name.endswith(".zarr"):
        with xr.open_zarr(path) as stored:
            dtypes = {
                str(variable): data.dtype
                for variable, data in stored.data_vars.items()
                # A nonlinear atlas stores its displacement field as a variable, but
                # it isn't something to display.
                if "voxel_to_world" in data.attrs and variable != "world_to_base"
            }
        # Images first, so that label maps such as an atlas annotation are added
        # last and drawn on top of them.
        variables = sorted(
            dtypes, key=lambda variable: infer_layer_type(dtypes[variable]) == "labels"
        )
        if len(variables) > 1:
            return {
                f"{name} [{variable}]": load(path, variable=variable)
                for variable in variables
            }
        if variables:
            return {name: load(path, variable=variables[0])}
    return {name: load(path)}


def infer_layer_type(dtype: npt.DTypeLike) -> Literal["image", "labels"]:
    """Infer the napari layer type to use for an array's dtype.

    Parameters
    ----------
    dtype : numpy.typing.DTypeLike
        Dtype of the array to be displayed.

    Returns
    -------
    {"image", "labels"}
        `"labels"` for integer or boolean dtypes (e.g. atlas annotations, ROI masks),
        which should render with per-label colors rather than a continuous colormap.
        `"image"` for all other dtypes.
    """
    # Dtype kinds: "b" boolean, "i" signed integer, "u" unsigned integer
    return "labels" if np.dtype(dtype).kind in "biu" else "image"


def build_direct_label_colormap(data: xr.DataArray) -> DirectLabelColormap | None:
    """Build a per-label `DirectLabelColormap` from a labels DataArray's attrs.

    Parameters
    ----------
    data : xarray.DataArray
        Labels array. Uses `data.attrs["cmap"]` / `data.attrs["norm"]` when present
        (as set by atlas functions), or reconstructs them from
        `data.attrs["rgb_lookup"]` when `cmap`/`norm` are absent (e.g. after a
        Zarr round-trip, since they are not serializable).

    Returns
    -------
    napari.utils.colormaps.DirectLabelColormap or None
        Colormap mapping each non-zero label to its atlas color, with
        unknown/background labels transparent. Labels are taken from the keys of
        `data.attrs["rgb_lookup"]` when present, so labels absent from `data` are
        colored too; otherwise from the unique values of `data`, which loads it
        into memory. `None` if `data.attrs` carries neither a `cmap`/`norm` pair
        nor `rgb_lookup`.
    """
    cmap_attr = data.attrs.get("cmap")
    norm_attr = data.attrs.get("norm")
    rgb_lookup = data.attrs.get("rgb_lookup")
    if cmap_attr is None or norm_attr is None:
        if rgb_lookup is None:
            return None
        cmap_attr, norm_attr = build_atlas_cmap_and_norm(rgb_lookup)

    color_dict: defaultdict[int | None, np.ndarray] = defaultdict(
        lambda: np.zeros(4, dtype=np.float32)  # unknown labels → transparent.
    )
    if rgb_lookup:
        labels = sorted(int(k) for k in rgb_lookup if int(k) != 0)
    else:
        labels = sorted(int(label) for label in np.unique(data.values) if label != 0)
    for label in labels:
        color_dict[int(label)] = np.array(
            cmap_attr(norm_attr(int(label))), dtype=np.float32
        )
    return DirectLabelColormap(color_dict=color_dict, background_value=0)


def get_napari_layer_geometry(
    data: xr.DataArray,
) -> tuple[
    list[float], list[float], list[str], list[str | None], list[str], dict[str, float]
]:
    """Return napari layer geometry metadata for `data`.

    `data` must carry a voxel-to-world index: `build_napari_layer_data` validates
    this before reaching this point. Spacing is read from `.vd.spacing`, falling back to
    the plain-coordinate best-effort median only for irregularly spaced coordinates
    (`.vd.spacing` returns `None` there).

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to compute napari layer geometry for.

    Returns
    -------
    scale : list[float]
        Per-dimension scale, in `data.dims` order. Negative for a voxel dimension that
        runs against its world axis, such as after a flip or a 180° rotation. Always
        positive for data that isn't axis-aligned, whose orientation a scale can't
        describe.
    translate : list[float]
        Per-dimension translation, in `data.dims` order.
    axis_labels : list[str]
        Per-dimension display label, in `data.dims` order: the linked world
        coordinate name (`z`/`y`/`x`) for a native voxel dim that has one, otherwise
        the dimension's own name.
    units : list[str | None]
        Per-dimension units, in `data.dims` order.
    non_uniform : list[str]
        Dimension names whose coordinates were non-uniform (median spacing used).
    spacing : dict[str, float]
        Spacing per dimension name, the magnitude of `scale`.
    """
    all_dims = [str(dim) for dim in data.dims]

    coordinate_spacing, non_uniform = get_coordinate_spacings_best_effort(data)
    fusi_spacing = data.vd.spacing
    spacing = {
        dim: fusi_spacing[dim] if fusi_spacing.get(dim) is not None else fallback
        for dim, fallback in coordinate_spacing.items()
    }
    # `.vd.spacing` is a length, so the direction of each axis has to come from
    # `.vd.direction`: without it, flipped axes were drawn the wrong way from their
    # first voxel (#658). Its diagonal only gives that direction for axis-aligned
    # data: elsewhere its sign can be rounding noise, such as after a 270° rotation.
    signs: dict[str, int] = {}
    if data.vd.is_axis_aligned:
        signs = {
            dim: -1 if cosine < 0 else 1
            for dim, cosine in zip(VOXEL_DIMS, np.diag(data.vd.direction), strict=True)
        }
    origin = {**get_coordinate_origins(data), **data.vd.origin}
    world_dim = {"k": "z", "j": "y", "i": "x"}
    scale: list[float] = []
    translate: list[float] = []
    axis_labels: list[str] = []
    units: list[str | None] = []
    for dim in all_dims:
        coord_name = world_dim.get(dim, dim)
        coord = data.coords.get(coord_name)
        # Spatial origins come from geometry; other axes use their own labels.
        is_world_coord = (
            coord is not None
            and coord.dims == (dim,)
            and np.issubdtype(coord.dtype, np.number)
        )
        scale.append(signs.get(dim, 1) * spacing[dim])
        translate.append(
            np.float64(coord.values[0]).item() if is_world_coord else origin[coord_name]
        )
        axis_labels.append(coord_name if coord_name in data.coords else dim)
        units.append(
            data.coords[coord_name].attrs.get("units")
            if coord_name in data.coords
            else None
        )
    return scale, translate, axis_labels, units, non_uniform, spacing


def build_napari_layer_data(
    data: xr.DataArray,
    name: str | None = None,
    layer_type: Literal["image", "labels", "auto"] = "auto",
    resample_interpolation: Literal["linear", "nearest", "bspline"] | None = None,
    resample_fill_value: float | None = None,
) -> list[tuple[Any, dict[str, Any], Literal["image", "labels"]]]:
    """Build napari layer data for a VoxelData array.

    This is the single DataArray-to-layer conversion shared by `plot_napari` and the
    napari plugin readers, so data looks the same however it is opened. Viewer-level
    settings (displayed dimension order, colorbar, scale bar) and contrast limits are
    left to the caller.

    Arrays with a `pose` dimension produce one layer per pose so every layer keeps
    its own voxel-to-world affine. Otherwise, returns one layer.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to display.
    name : str, optional
        Layer name. If not provided, `data.name` is used. With a `pose` dimension,
        every layer name ends with `" [pose {pose}]"`, built from the pose coordinate
        value, and unnamed arrays use `"data"` as the base name.
    layer_type : {"image", "labels", "auto"}, default: "auto"
        Type of layer to build. "auto" picks "labels" for integer or boolean data and
        "image" otherwise.
    resample_interpolation : {"linear", "nearest", "bspline"}, optional
        Interpolation method used when resampling oblique (non-axis-aligned)
        voxel-to-world `data` onto an axis-aligned world grid. If not provided,
        defaults to `"nearest"` for labels layers and `"linear"` for image layers.
    resample_fill_value : float, optional
        Value assigned to voxels outside `data`'s field of view after resampling
        oblique data. If not provided, defaults to `data`'s own minimum value.

    Returns
    -------
    list[tuple[Any, dict[str, Any], Literal["image", "labels"]]]
        One `(data, kwargs, layer_type)` tuple per layer: one per pose when `data`
        has a `pose` dimension, otherwise a single one. `data` is the layer payload:
        the magnitude of complex image data, and integer values for labels. `kwargs`
        holds the keyword arguments for the napari layer constructor: the layer name,
        world-space `scale`/`translate`, world `axis_labels`, `units` when the
        coordinates carry them, a `colormap` (from `data.attrs` for images, falling
        back to `"gray"`, or a per-label colormap for labels when available), and
        `metadata` with the displayed (`"displayed_xarray"`) and input
        (`"source_xarray"`) DataArrays. Image layers also get `rgb=False`, and labels
        carrying `roi_labels` attrs get matching `features`. `layer_type` is the
        napari layer type that was built, `"image"` or `"labels"`.

    Raises
    ------
    TypeError
        If `data` is not an `xarray.DataArray`.
    ValueError
        If `data` is not a VoxelData array, or if `layer_type` is not one of the
        supported values.

    Warns
    -----
    UserWarning
        If a dimension has non-uniform spacing, if complex data is converted to its
        magnitude, or if `data.attrs["cmap"]` is not a valid napari colormap.
    """
    from confusius._utils.plotting import (
        coerce_complex_to_magnitude,
        resample_to_axis_aligned_world_grid,
        sort_coords_for_plot,
    )
    from confusius.validation import canonicalize_voxeldata

    data = canonicalize_voxeldata(data)
    resolved_layer_type = layer_type
    if resolved_layer_type == "auto":
        resolved_layer_type = infer_layer_type(data.dtype)
    if resolved_layer_type not in ("image", "labels"):
        raise ValueError(
            f"Unknown layer_type: {layer_type!r}. Expected 'image', 'labels' or 'auto'."
        )
    resolved_interpolation = resample_interpolation or (
        "nearest" if resolved_layer_type == "labels" else "linear"
    )

    if POSE_DIM in data.dims:
        base_name = name if name is not None else data.name or "data"
        sources: list[tuple[xr.DataArray, str | None]] = [
            (data.isel({POSE_DIM: index}), f"{base_name} [pose {pose}]")
            for index, pose in enumerate(data.coords[POSE_DIM].values)
        ]
    else:
        sources = [(data, name)]

    layers: list[tuple[Any, dict[str, Any], Literal["image", "labels"]]] = []
    for source_data, layer_name in sources:
        # Resampling an oblique input onto an axis-aligned world grid keeps the
        # voxel-to-world index (see resample_to_axis_aligned_world_grid); already
        # axis-aligned input is returned unchanged. Either way the displayed array
        # stays on its native dims here. Layers are always positioned in world space
        # (scale/translate are real physical spacing/origin), so axis_labels shows
        # world names (z/y/x) to honestly reflect what the dims slider actually
        # scrubs through.
        display_data = resample_to_axis_aligned_world_grid(
            source_data,
            interpolation=resolved_interpolation,
            fill_value=resample_fill_value,
        )
        display_data = sort_coords_for_plot(
            display_data, [dim for dim in display_data.dims if dim != TIME_DIM]
        )

        scale, translate, axis_labels, all_units, non_uniform, spacing = (
            get_napari_layer_geometry(display_data)
        )
        for dim in non_uniform:
            warnings.warn(
                f"'{dim}' has non-uniform spacing; using median {spacing[dim]:.4g} "
                "(positions along this axis may be approximate).",
                stacklevel=find_stack_level(),
            )

        kwargs: dict[str, Any] = {
            "name": display_data.name if layer_name is None else layer_name,
            "scale": scale,
            "translate": translate,
            "axis_labels": axis_labels,
            "metadata": {
                "displayed_xarray": display_data,
                "source_xarray": source_data,
            },
        }
        if any(u is not None for u in all_units):
            kwargs["units"] = all_units

        if resolved_layer_type == "labels":
            # Keep label conversion lazy for Dask-backed data.
            if not np.issubdtype(display_data.dtype, np.integer):
                display_data = display_data.astype(np.int32)
            else:
                # napari paints into the layer data in place. Sharing that buffer
                # with `metadata["displayed_xarray"]` hid edits from the writers, which
                # compare the two to detect them.
                display_data = display_data.copy()
            colormap = build_direct_label_colormap(display_data)
            if colormap is not None:
                kwargs["colormap"] = colormap
            if (roi_labels := display_data.attrs.get("roi_labels")) is not None:
                kwargs["features"] = build_roi_labels_features(roi_labels)
        else:
            display_data = coerce_complex_to_magnitude(display_data, caller="napari")
            colormap = display_data.attrs.get("cmap", "gray")
            try:
                ensure_colormap(colormap)
            except (KeyError, TypeError):
                warnings.warn(
                    f"{colormap!r} is not a valid napari colormap; falling back to "
                    "'gray'.",
                    stacklevel=find_stack_level(),
                )
                colormap = "gray"
            kwargs["colormap"] = colormap
            # VoxelData arrays are scalar fields; prevent napari from auto-interpreting
            # a trailing axis of length 3/4 as RGB channels.
            kwargs["rgb"] = False

        layers.append((display_data.data, kwargs, resolved_layer_type))
    return layers


def map_layer_to_source(
    data: Any,
    display: xr.DataArray,
    source: xr.DataArray,
    interpolation: Literal["linear", "nearest"],
) -> xr.DataArray:
    """Return napari layer data on the grid of the array the layer was created from.

    Displaying an array sorts its coordinates and resamples oblique geometry onto an
    axis-aligned grid. This undoes both: values are put back in the order of `source`,
    and resampled only when its grid still differs.

    Parameters
    ----------
    data : array-like
        Layer data, on the grid of `display`.
    display : xarray.DataArray
        VoxelData array describing the grid of the napari layer.
    source : xarray.DataArray
        VoxelData array defining the output grid and metadata.
    interpolation : {"linear", "nearest"}
        Interpolation used when the grids differ: `"nearest"` keeps label IDs intact,
        `"linear"` suits intensities.

    Returns
    -------
    xarray.DataArray
        Copy of `source` holding `data`, without the storage encoding of `source`.
        Voxels outside the display grid are zero. Data that needs no resampling is not
        loaded when lazy, nor copied when already in the order of `source`.

    Raises
    ------
    ValueError
        If the layer shape does not match the display grid.
    """
    from confusius.registration.resampling import resample_like

    if np.shape(data) != display.shape:
        raise ValueError("Labels layer shape does not match its voxel grid.")
    layer_data = display.copy(data=data)
    # `source` lends its grid and metadata, not how its own values were stored: an
    # integer dtype on disk would round the layer data when it is saved to Zarr.
    source = source.drop_encoding()

    # Positions in the sorted display of the entries of `source`. Comparing ranks rather
    # than looking labels up supports repeated labels.
    order: dict[Hashable, npt.NDArray[np.intp]] = {}
    for dim in source.dims:
        if dim not in display.dims:
            continue
        labels, displayed = source.get_index(dim), display.get_index(dim)
        if labels.equals(displayed):
            continue
        ranks = np.argsort(labels, kind="stable")
        if labels[ranks].equals(displayed):
            order[dim] = np.argsort(ranks)
    layer_data = layer_data.isel(
        {dim: index for dim, index in order.items() if dim not in VOXEL_DIMS}
    )

    # Equal shapes can hide a physical offset, so compare the grids themselves.
    reordered = layer_data.isel(
        {dim: index for dim, index in order.items() if dim in VOXEL_DIMS}
    )
    if reordered.xindexes["z"].equals(source.xindexes["z"]):
        return source.copy(data=reordered.data)
    mapped = resample_like(
        layer_data,
        # The reference only provides the spatial grid.
        source.isel(
            {dim: 0 for dim in source.dims if dim not in VOXEL_DIMS}, drop=True
        ),
        np.eye(4),
        interpolation=interpolation,
        fill_value=0,
    )
    return source.copy(data=mapped.values)


def build_labels_layer_metadata(
    metadata: dict[str, Any], name: str, shape: tuple[int, ...]
) -> dict[str, xr.DataArray]:
    """Return the metadata of a labels layer drawn over a layer built from a DataArray.

    The napari writers save a labels layer's `"source_xarray"` holding the painted
    labels, mapped back from the displayed grid with nearest-neighbor interpolation,
    so oblique data keeps its own grid. This builds all-zero integer label templates
    on the displayed and source grids of the reference layer: without them, labels
    drawn over oblique data are saved on the resampled display grid, and the reference
    image would be saved in place of the labels.

    Parameters
    ----------
    metadata : dict
        Metadata of the reference layer, holding the displayed
        (`"displayed_xarray"`) and, optionally, the source (`"source_xarray"`)
        VoxelData arrays.
    name : str
        Name of the label maps.
    shape : tuple[int, ...]
        Shape of the labels layer data.

    Returns
    -------
    dict[str, xarray.DataArray]
        Label templates keyed `"displayed_xarray"` and `"source_xarray"`, without the
        time dimension or attributes of the reference arrays, nor the extra dimensions
        that the labels layer does not have. Empty when the reference layer has no
        DataArray or when the labels layer does not cover its grid.
    """
    display = metadata.get("displayed_xarray")
    if display is None:
        return {}
    # The key can be present with no source array, so `get` with a default would not
    # fall back to the displayed one.
    source = metadata.get("source_xarray")
    templates = {
        key: _make_label_template(data, name, len(shape))
        for key, data in (
            ("displayed_xarray", display),
            ("source_xarray", display if source is None else source),
        )
    }
    if templates["displayed_xarray"].shape != tuple(shape):
        return {}
    return templates


def get_label_grid(data: xr.DataArray) -> xr.DataArray:
    """Remove acquisition timing and storage encoding from a reference grid.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array used as the painting background.

    Returns
    -------
    xarray.DataArray
        VoxelData array without time, timing coordinates, or storage encoding.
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
    # Labels must not be stored with the dtype, scale, or fill value of the background.
    return data.drop_encoding()


def _make_label_template(data: xr.DataArray, name: str, ndim: int) -> xr.DataArray:
    """Return an all-zero int32 label map on the spatial grid of a VoxelData array.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array whose spatial grid the label map uses.
    name : str
        Name of the label map.
    ndim : int
        Number of dimensions of the labels layer. Extra leading dimensions of `data`,
        such as `component`, are dropped.

    Returns
    -------
    xarray.DataArray
        All-zero label map, without the time dimension or attributes of `data`.
    """
    data = get_label_grid(data)
    # 3D labels cover a single volume of an image with extra dimensions.
    extra_dims = [dim for dim in data.dims[:-ndim] if dim not in VOXEL_DIMS]
    data = data.isel(dict.fromkeys(extra_dims, 0), drop=True)
    template = data.copy(data=np.zeros(data.shape, dtype=np.int32))
    template.attrs = {}
    return template.rename(name)


def share_image_contrast_limits(
    layers: list[tuple[Any, dict[str, Any], Literal["image", "labels"]]],
) -> None:
    """Set contrast limits spanning the data range of all image layers.

    One display range shared by every layer keeps intensities comparable across the
    poses of a recording. The data range of each layer is computed once, before the
    layers are created.

    Parameters
    ----------
    layers : list[tuple[Any, dict[str, Any], Literal["image", "labels"]]]
        Layer payloads, keyword arguments, and resolved layer types, as returned by
        `build_napari_layer_data`. `"contrast_limits"` is set in place in the
        keyword arguments of every image layer. Labels layers are left untouched.
    """
    # Layers built from one array all share its resolved layer type.
    if layers[0][2] != "image":
        return
    data_ranges = [calc_data_range(data) for data, _kwargs, _layer_type in layers]
    contrast_limits = (
        min(low for low, _high in data_ranges),
        max(high for _low, high in data_ranges),
    )
    for _data, kwargs, _layer_type in layers:
        kwargs["contrast_limits"] = contrast_limits


def convert_dataarray_to_layer_data(da: xr.DataArray, name: str) -> list[FullLayerData]:
    """Convert a ConfUSIus DataArray to napari FullLayerData tuples.

    Used by the napari plugin readers and sample data, which hand the tuples to napari
    instead of adding the layers themselves. Wraps `build_napari_layer_data`, shows
    its warnings as napari notifications, and shares image contrast limits across
    all layers with `share_image_contrast_limits`, so every pose has a consistent
    display range.

    Parameters
    ----------
    da : xarray.DataArray
        DataArray to convert.
    name : str
        Layer name to assign in napari.

    Returns
    -------
    list[napari.types.FullLayerData]
        Napari layer data tuples, one per pose when `da` has a `pose` dimension.
    """
    # napari only routes Python warnings to its notifications inside
    # `notification_manager`, which a reader call is not, so warnings would otherwise
    # only reach the terminal.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        layers = build_napari_layer_data(da, name=name)
    for caught_warning in caught:
        if issubclass(caught_warning.category, UserWarning):
            show_warning(str(caught_warning.message))
        else:
            warnings.warn_explicit(
                caught_warning.message,
                caught_warning.category,
                caught_warning.filename,
                caught_warning.lineno,
            )
    share_image_contrast_limits(layers)
    return cast("list[FullLayerData]", layers)


def build_roi_labels_features(roi_labels: dict[int, str]) -> pd.DataFrame:
    """Build a napari `features` table reporting ROI names in the status bar.

    Parameters
    ----------
    roi_labels : dict[int, str]
        Mapping from integer ROI id to display name, as stored in
        `data.attrs["roi_labels"]`.

    Returns
    -------
    pandas.DataFrame
        Table with `"index"` and `"name"` columns, suitable for a
        `napari.layers.Labels.features` assignment (or the `features` constructor
        argument). Napari's built-in `Labels.get_status` then appends `name: <roi
        name>` to the status bar (and cursor tooltip) whenever the cursor is over a
        labelled voxel. A row for label `0` is included with a NaN name so
        background hovers do not show napari's default `[No Properties]`
        placeholder.
    """
    ids: list[int] = [0]
    names: list[float | str] = [float("nan")]
    for sid, name in roi_labels.items():
        sid_int = int(sid)
        if sid_int != 0:
            ids.append(sid_int)
            names.append(str(name))
    return pd.DataFrame({"index": ids, "name": names})
