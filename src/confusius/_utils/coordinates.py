"""Coordinate spacing and origin helpers shared across modules."""

import warnings
from collections.abc import Mapping, Sequence
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import xarray as xr
from voxeldata.coordinates import get_coordinate_spacing_info
from voxeldata.geometry import get_voxel_to_world_spatial_dims

from confusius._utils.stack import find_stack_level


def get_coordinate_spacings_best_effort(
    da: xr.DataArray, uniformity_tolerance: float = 1e-2
) -> tuple[dict[str, float], list[str]]:
    """Compute coordinate spacing, falling back to median diff for non-uniform dims.

    For each dimension, returns the median step size if the coordinate has two or
    more points and is uniformly sampled. Otherwise it returns the median
    consecutive difference as a best-effort approximation rather than `None`. This
    is appropriate when a single representative spacing is required (e.g. for
    napari's `scale` parameter) even though the coordinate is not perfectly
    uniform. No warnings are emitted; the caller is responsible for issuing
    context-appropriate messages for the dims listed in `non_uniform`.

    Parameters
    ----------
    da : xarray.DataArray
        DataArray whose coordinate spacing to compute.
    uniformity_tolerance : float, default: 1e-2
        Passed through to the uniformity check (see
        `voxeldata.coordinates.get_representative_step`).

    Returns
    -------
    spacing : dict[str, float]
        Spacing per dimension. Always a `float`; never `None`. Falls back to
        `1.0` for dimensions with missing, non-numeric, or single-point coordinates.
    non_uniform : list[str]
        Names of dimensions whose coordinates were non-uniform. The median diff
        was used as the spacing for these dims.
    """
    spacing: dict[str, float] = {}
    non_uniform: list[str] = []
    for dim in (str(d) for d in da.dims):
        r = get_coordinate_spacing_info(dim, da, uniformity_tolerance)
        if r.value is not None:
            spacing[dim] = r.value
        elif r.median is not None:
            spacing[dim] = r.median
            non_uniform.append(dim)
        else:
            spacing[dim] = 1.0
    return spacing, non_uniform


def get_coordinate_origins(data: xr.DataArray) -> dict[str, float]:
    """Return the world origin (first coordinate value) for each dimension.

    For each dimension, returns the first coordinate value. If a coordinate is missing,
    falls back to `0.0` with a warning. If a coordinate is non-numeric (e.g.
    string-based), falls back to `0.0` without a warning.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray whose coordinate origins to compute.

    Returns
    -------
    dict[str, float]
        Origin per dimension in DataArray dimension order.
    """
    result: dict[str, float] = {}
    for dim in (str(d) for d in data.dims):
        if dim not in data.coords:
            warnings.warn(
                f"Dimension '{dim}' has no coordinate; origin defaults to 0.0.",
                stacklevel=find_stack_level(),
            )
            result[dim] = 0.0
        else:
            coord = data.coords[dim]
            if not np.issubdtype(coord.dtype, np.integer) and not np.issubdtype(
                coord.dtype, np.floating
            ):
                # Non-numeric coordinate (e.g., strings); fall back to 0.0.
                result[dim] = 0.0
            else:
                result[dim] = float(coord.values.flat[0])
    return result


def get_dim_keyed_origin(data: xr.DataArray) -> dict[str, float]:
    """Return `data.vd.origin`, re-keyed by dimension name for voxel-to-world data.

    `data.vd.origin` keys voxel-to-world spatial dims by their world coordinate
    name (e.g. `"z"`), not by the native voxel dimension name (e.g. `"k"`) used
    elsewhere (e.g. `data.vd.spacing`, `data.dims`). This aligns the two
    conventions, supplementing spatial geometry with the first nonspatial
    coordinate values for consumers such as napari and resampling.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.

    Returns
    -------
    dict[str, float]
        Origin keyed by `data`'s own dimension names.

    Raises
    ------
    ValueError
        If `data` does not carry a voxel-to-world index.
    """
    from confusius._dims import WORLD_DIMS

    origin = data.vd.origin
    voxel_dims = get_voxel_to_world_spatial_dims(data)
    return {
        **get_coordinate_origins(data),
        **origin,
        **{
            voxel_dim: origin[world_name]
            for voxel_dim, world_name in zip(voxel_dims, WORLD_DIMS, strict=True)
        },
    }


class GridKwargs(TypedDict):
    """Output grid specification for SimpleITK-based resampling.

    Bundles the keyword arguments (`shape`, `spacing`, `origin`, `dims`) that
    resampling helpers accept, each a list in DataArray dimension order.
    """

    shape: list[int]
    spacing: list[float]
    origin: list[float]
    dims: list[str]


def get_grid_info_from_dataarray(
    data: xr.DataArray,
    dims: Sequence[str] | None = None,
    *,
    error_prefix: str = "Cannot build grid kwargs because spacing is undefined",
) -> GridKwargs:
    """Return the resampling grid specification extracted from a VoxelData array.

    Bundles the `shape`, `spacing`, `origin`, and `dims` that a VoxelData array
    defines into one `dims`-ordered specification, reconciling
    [`data.vd.spacing`][voxeldata.accessors.VoxelDataAccessor.spacing] (keyed by
    native voxel dimension name) with
    [`data.vd.origin`][voxeldata.accessors.VoxelDataAccessor.origin] (keyed by
    world coordinate name) into a single triple per dimension. Nonspatial
    origins and spacing are read from their coordinate labels.
    Each requested dimension must have defined spacing; a singleton non-spatial
    dimension has no defined spacing.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array.
    dims : sequence[str], optional
        Dimensions to extract, in the desired output order. Must be a subset of
        `data`'s dimensions. If not provided, all of `data`'s dimensions are used.
    error_prefix : str, default: "Cannot build grid kwargs because spacing is undefined"
        Start of the error message raised when spacing is undefined for any of the
        requested dimensions, stating what could not be built.

    Returns
    -------
    GridKwargs
        Dictionary with `shape`, `spacing`, `origin`, and `dims` keys, each a list in
        the requested dimension order.

    Raises
    ------
    ValueError
        If `data` is not a valid VoxelData array, or if spacing is undefined for any
        requested dimension.
    """
    from confusius.validation.voxeldata import canonicalize_voxeldata

    data = canonicalize_voxeldata(data)
    dims = [str(dim) for dim in data.dims] if dims is None else list(dims)

    spacings = data.vd.spacing
    spacings.update(
        {
            dim: get_coordinate_spacing_info(dim, data, 1e-2).value
            for dim in dims
            if dim not in spacings
        }
    )
    origin = get_dim_keyed_origin(data)
    missing_spacing = [dim for dim in dims if spacings[dim] is None]
    if missing_spacing:
        raise ValueError(
            f"{error_prefix} for dimensions {missing_spacing!r}. Provide regular "
            "(2+ point, uniformly sampled) coordinates for these dimensions."
        )
    return {
        "shape": [int(data.sizes[dim]) for dim in dims],
        "spacing": [float(spacings[dim]) for dim in dims],
        "origin": [float(origin[dim]) for dim in dims],
        "dims": dims,
    }


def get_axis_aligned_affine(
    translation: npt.NDArray[np.floating],
    zoom: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Build the axis-aligned homogeneous affine `[[diag(zoom), translation]]`.

    Parameters
    ----------
    translation : (3,) numpy.ndarray
        Translation vector placed in the last column.
    zoom : (3,) numpy.ndarray
        Per-axis scaling.

    Returns
    -------
    (4, 4) numpy.ndarray
        Homogeneous affine with `diag(zoom)` and `translation` as its last column.
    """
    affine = np.eye(4)
    affine[:3, :3] = np.diag(np.asarray(zoom, dtype=np.float64))
    affine[:3, 3] = np.asarray(translation, dtype=np.float64)
    return affine


def get_probe_surface_origin(
    sizes: Mapping[str, int], spacing: tuple[float, float, float]
) -> tuple[float, float, float]:
    """Return the default world origin for ConfUSIus probe geometry.

    Elevation (`k`) and lateral (`i`) are centered on the probe; depth (`j`) is
    referenced to the probe surface, starting half a voxel below it.

    Parameters
    ----------
    sizes : mapping[str, int]
        Spatial voxel sizes keyed by native `k`/`j`/`i` dimension name.
    spacing : tuple[float, float, float]
        World spacing in `k`/`j`/`i` order.

    Returns
    -------
    tuple[float, float, float]
        Default origin in `z`/`y`/`x` order.
    """
    return (
        -spacing[0] * (sizes["k"] - 1) / 2,
        spacing[1] / 2,
        -spacing[2] * (sizes["i"] - 1) / 2,
    )
