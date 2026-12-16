"""File writers for ConfUSIus data formats (npe2).

These are called by napari when layers are saved via File → Save, File → Save As, or the
CLI.

Each public function is a `write` command: it receives the output path, the layer data
array, and the layer metadata dict, and writes the data to disk.

When a layer was created from a DataArray, that DataArray is stored in
`meta["metadata"]` and saved, with the edits painted on labels layers. Otherwise—for
example, labels layers drawn by the user—a DataArray is reconstructed from the napari
layer properties (`scale`, `translate`, `axis_labels`, `units`).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from confusius._dims import TIME_DIM, WORLD_DIMS

_NAPARI_GENERIC_AXIS = re.compile(r"^-?\d+$")
"""Matches napari's default generic axis labels ('-3', '-2', '-1', ...)."""

_NAPARI_NON_PHYSICAL_UNITS = frozenset({"pixel"})
"""Napari units that indicate the absence of physical units."""

if TYPE_CHECKING:
    import xarray as xr


def _convert_layer_to_voxeldata(data: Any, meta: dict[str, Any]) -> xr.DataArray:
    """Reconstruct a VoxelData array from raw napari layer properties.

    Builds uniform coordinates for each dimension using `scale` (spacing) and
    `translate` (origin) from the napari layer state. `axis_labels` and `units` are used
    when present; sensible defaults are applied otherwise.

    Parameters
    ----------
    data : array-like
        Layer data array (numpy or dask).
    meta : dict
        Napari layer metadata dict as passed to a writer. Expected keys:
        `axis_labels`, `scale`, `translate`, `units`.

    Returns
    -------
    xarray.DataArray
        VoxelData array with world coordinates derived from the layer state.
    """
    import xarray as xr

    from confusius._dims import VOXEL_DIMS
    from confusius.xarray import create_voxeldata

    data_array = np.asarray(data)
    ndim = data_array.ndim

    _default_dims: dict[int, tuple[str, ...]] = {
        1: WORLD_DIMS[-1:],  # ("x",)
        2: WORLD_DIMS[-2:],  # ("y", "x")
        3: WORLD_DIMS,  # ("z", "y", "x")
        4: (TIME_DIM, *WORLD_DIMS),  # ("time", "z", "y", "x")
    }
    raw_labels = meta.get("axis_labels")
    if raw_labels and not all(
        _NAPARI_GENERIC_AXIS.match(str(lbl)) for lbl in raw_labels
    ):
        axis_labels: tuple[str, ...] = tuple(str(lbl) for lbl in raw_labels)
    else:
        axis_labels = _default_dims.get(ndim, tuple(f"dim{i}" for i in range(ndim)))

    scale = list(meta.get("scale") or [1.0] * ndim)
    translate = list(meta.get("translate") or [0.0] * ndim)

    # Napari may pass pint Unit objects rather than strings. Use pint's short form
    # (`mm`, not `millimeter`) so units round-trip unchanged through napari, spelling
    # micro as `u` like the rest of ConfUSIus, and treat non-physical units ('pixel')
    # as absent.
    raw_units = meta.get("units") or [None] * ndim
    units: list[str | None] = [
        None
        if u is None or str(u) in _NAPARI_NON_PHYSICAL_UNITS
        else (
            u
            if isinstance(u, str)
            else format(u, "~").replace("\u00b5", "u").replace("\u03bc", "u")
        )
        for u in raw_units
    ]

    voxel_to_world_name = dict(zip(VOXEL_DIMS, WORLD_DIMS, strict=True))
    world_to_voxel_name = dict(zip(WORLD_DIMS, VOXEL_DIMS, strict=True))
    spatial_scale = dict.fromkeys(VOXEL_DIMS, 1.0)
    spatial_translate = dict.fromkeys(VOXEL_DIMS, 0.0)
    spatial_units: list[str] = []
    dims: list[str] = []
    extra_coords: dict[str, xr.DataArray] = {}
    time_coord: xr.DataArray | None = None

    for axis, label in enumerate(axis_labels):
        dim = world_to_voxel_name.get(label, label)
        unit = units[axis]
        if dim in voxel_to_world_name:
            dims.append(dim)
            spatial_scale[dim] = float(scale[axis])
            spatial_translate[dim] = float(translate[axis])
            if unit is not None:
                spatial_units.append(unit)
            continue

        dims.append(label)
        attrs = {"units": unit} if unit is not None else {}
        coord = xr.DataArray(
            float(translate[axis])
            + np.arange(data_array.shape[axis]) * float(scale[axis]),
            dims=[label],
            attrs=attrs,
        )
        if label == TIME_DIM:
            time_coord = coord
        else:
            extra_coords[label] = coord

    if len(set(spatial_units)) > 1:
        raise ValueError(
            "Voxel axis units must match because VoxelData has one shared world "
            f"unit, got {tuple(spatial_units)!r}."
        )
    world_units = spatial_units[0] if spatial_units else "mm"

    affine = np.eye(4, dtype=float)
    for index, dim in enumerate(VOXEL_DIMS):
        affine[index, index] = spatial_scale[dim]
        affine[index, -1] = spatial_translate[dim]

    return create_voxeldata(
        data_array,
        dims=dims,
        extra_coords=extra_coords,
        time=time_coord,
        voxel_to_world=affine,
        units=world_units,
    )


def resample_layer_values(
    data: Any,
    display: xr.DataArray,
    source: xr.DataArray,
    interpolation: Literal["linear", "nearest"],
) -> np.ndarray:
    """Map napari layer data from its displayed grid onto its source grid.

    Parameters
    ----------
    data : array-like
        Layer data, on the grid of `display`.
    display : xarray.DataArray
        DataArray on the grid the layer displays: `source` itself, or `source`
        resampled onto an axis-aligned grid when its geometry is oblique.
    source : xarray.DataArray
        DataArray on the grid to map `data` onto.
    interpolation : {"linear", "nearest"}
        Interpolation used when the grids differ: `"nearest"` keeps label values
        intact, `"linear"` suits intensities.

    Returns
    -------
    numpy.ndarray
        `data` on the grid of `source`, unchanged when both grids are the same.
    """
    from confusius.registration.resampling import resample_like

    values = np.asarray(data)
    if display.xindexes["z"].equals(source.xindexes["z"]):
        return values
    return resample_like(
        display.copy(data=values),
        source,
        np.eye(4),
        interpolation=interpolation,
        fill_value=0,
    ).values


def _restore_edited_labels(
    data: Any, display: xr.DataArray, source: xr.DataArray
) -> xr.DataArray:
    """Return `source` with the labels currently painted on its napari layer.

    Parameters
    ----------
    data : array-like
        Current data of the labels layer, on the grid of `display`.
    display : xarray.DataArray
        DataArray the layer displays: `source` itself, or `source` resampled onto an
        axis-aligned grid when its geometry is oblique.
    source : xarray.DataArray
        DataArray the layer was created from.

    Returns
    -------
    xarray.DataArray
        `source` when the layer was not edited. Otherwise a copy of `source` holding
        the painted labels in the dtype of `source`, resampled onto its grid with
        nearest-neighbor interpolation when the displayed grid differs.
    """
    painted = np.asarray(data)
    if painted.shape != display.shape:
        return source
    # Boolean masks are displayed as an integer copy, and oblique label maps as a
    # resampled one, so edits never reach the stored DataArrays: compare the layer
    # with what it was created from. Unedited layers keep their source untouched,
    # which avoids a needless resampling round trip.
    if np.array_equal(painted, np.asarray(display.values).astype(painted.dtype)):
        return source
    values = resample_layer_values(painted, display, source, interpolation="nearest")
    if source.dtype == bool:
        return source.copy(data=values != 0)
    return source.copy(data=values.astype(source.dtype))


def get_layer_voxeldata(
    data: Any, meta: dict[str, Any], *, labels: bool = False
) -> xr.DataArray:
    """Return the VoxelData array to save for a napari layer.

    Layers created from a DataArray keep it in `meta["metadata"]`: the array they
    were created from (`"source_xarray"`) and the array they display (`"displayed_xarray"`),
    which differ when oblique data is resampled for display. The source is saved, so
    oblique data keeps its own grid. Other layers, such as labels drawn by the user,
    are reconstructed with `_convert_layer_to_voxeldata`.

    Parameters
    ----------
    data : array-like
        Layer data array as passed by napari to the writer.
    meta : dict
        Layer metadata dict as passed by napari to the writer.
    labels : bool, default: False
        Whether the layer is a labels layer, whose painted edits are saved.

    Returns
    -------
    xarray.DataArray
        DataArray ready for saving.
    """
    metadata = meta.get("metadata", {})
    display: xr.DataArray | None = metadata.get("displayed_xarray")
    source: xr.DataArray | None = metadata.get("source_xarray")
    if source is None:
        source = display
    if source is None:
        return _convert_layer_to_voxeldata(data, meta)
    if labels and display is not None:
        return _restore_edited_labels(data, display, source)
    return source


def write_nifti(
    path: str, data: Any, meta: dict[str, Any], *, labels: bool = False
) -> list[str]:
    """Write an image or labels layer to a NIfTI file (`.nii` / `.nii.gz`).

    If the layer was created from a DataArray, that DataArray (stored in
    `meta["metadata"]`) is saved with its coordinates and attributes, on its own grid
    even when oblique data is displayed resampled. Otherwise the DataArray is
    reconstructed from the napari layer state (`scale`, `translate`, `axis_labels`,
    `units`), which is the typical case for user-drawn labels layers.

    A BIDS-style JSON sidecar is written alongside the NIfTI file by
    [`confusius.io.save_nifti`][confusius.io.save_nifti].

    Parameters
    ----------
    path : str
        Output file path (e.g. `/data/volume.nii.gz`).
    data : Any
        Layer data array as passed by napari.
    meta : dict
        Layer metadata dict as passed by napari.
    labels : bool, default: False
        Whether the layer is a labels layer, whose painted edits are saved.

    Returns
    -------
    list[str]
        List of paths written (the NIfTI file path).
    """
    from confusius.io import save

    da = get_layer_voxeldata(data, meta, labels=labels)
    save(da, path)
    return [path]


def write_zarr(
    path: str, data: Any, meta: dict[str, Any], *, labels: bool = False
) -> list[str]:
    """Write an image or labels layer to a Zarr store (`.zarr`).

    If the layer was created from a DataArray, that DataArray (stored in
    `meta["metadata"]`) is saved with its coordinates and attributes, on its own grid
    even when oblique data is displayed resampled. Otherwise the DataArray is
    reconstructed from the napari layer state (`scale`, `translate`, `axis_labels`,
    `units`), which is the typical case for user-drawn labels layers.

    Parameters
    ----------
    path : str
        Output path for the Zarr store directory (e.g. `/data/labels.zarr`).
    data : Any
        Layer data array as passed by napari.
    meta : dict
        Layer metadata dict as passed by napari.
    labels : bool, default: False
        Whether the layer is a labels layer, whose painted edits are saved.

    Returns
    -------
    list[str]
        List of paths written (the Zarr store path).
    """
    from confusius.io import save

    da = get_layer_voxeldata(data, meta, labels=labels)
    save(da, path)
    return [path]


def write_nifti_labels(path: str, data: Any, meta: dict[str, Any]) -> list[str]:
    """Write a labels layer, including painted edits, to a NIfTI file.

    Parameters
    ----------
    path : str
        Output file path (e.g. `/data/labels.nii.gz`).
    data : Any
        Layer data array as passed by napari.
    meta : dict
        Layer metadata dict as passed by napari.

    Returns
    -------
    list[str]
        List of paths written (the NIfTI file path).
    """
    return write_nifti(path, data, meta, labels=True)


def write_zarr_labels(path: str, data: Any, meta: dict[str, Any]) -> list[str]:
    """Write a labels layer, including painted edits, to a Zarr store.

    Parameters
    ----------
    path : str
        Output path for the Zarr store directory (e.g. `/data/labels.zarr`).
    data : Any
        Layer data array as passed by napari.
    meta : dict
        Layer metadata dict as passed by napari.

    Returns
    -------
    list[str]
        List of paths written (the Zarr store path).
    """
    return write_zarr(path, data, meta, labels=True)
