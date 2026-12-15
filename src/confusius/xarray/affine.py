"""Deprecated geometry API, forwarding to VoxelData."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from voxeldata.geometry import apply_affine as voxeldata_apply_affine
from voxeldata.geometry import get_relative_transform, set_world_space

from confusius._utils.deprecation import (
    strip_legacy_transform_prefix,
    warn_deprecated,
)
from confusius._utils.geometry import has_voxel_to_world_index

if TYPE_CHECKING:
    import numpy.typing as npt
    import xarray as xr


def _resolve_transform_name(da: xr.DataArray, name: str) -> str:
    """Return the current name of a space transform given by its former name.

    Space transforms lost their `world_to_` prefix in 0.11.0, and the deprecated API
    keeps accepting the former names.

    Parameters
    ----------
    da : xarray.DataArray
        VoxelData array holding the space transform.
    name : str
        Space transform name, possibly in the former `world_to_<space>` form.

    Returns
    -------
    str
        `name` if `da` has a transform by that name, otherwise `name` without its
        `world_to_` prefix.
    """
    if name in da.vd.transforms:
        return name
    return strip_legacy_transform_prefix(name)


def apply_affine(
    da: xr.DataArray, affine: npt.ArrayLike | str, inplace: bool = False
) -> xr.DataArray:
    """Apply an affine. Deprecated: use `voxeldata.geometry.apply_affine()`.

    Parameters
    ----------
    da : xarray.DataArray
        VoxelData array.
    affine : numpy.typing.ArrayLike or str
        Affine, or the name of a space transform to make the world space. A former
        `world_to_` name, such as `"world_to_probe"`, is also accepted.
    inplace : bool, default: False
        Whether to modify the array in place.

    Returns
    -------
    xarray.DataArray
        Array with the transformed geometry.
    """
    if isinstance(affine, str):
        warn_deprecated(
            "confusius.xarray.apply_affine()",
            "voxeldata.geometry.set_world_space()",
            removed_in="0.12.0",
        )
        return set_world_space(da, _resolve_transform_name(da, affine), inplace=inplace)
    warn_deprecated(
        "confusius.xarray.apply_affine()",
        "voxeldata.geometry.apply_affine()",
        removed_in="0.12.0",
    )
    return voxeldata_apply_affine(da, affine, inplace=inplace)


def get_relative_affine(da: xr.DataArray, other: xr.DataArray, via: str) -> np.ndarray:
    """Relative affine. Deprecated: use `voxeldata.geometry.get_relative_transform()`.

    Parameters
    ----------
    da : xarray.DataArray
        Source VoxelData array.
    other : xarray.DataArray
        Target VoxelData array.
    via : str
        Space transform shared by both arrays. A former `world_to_` name, such as
        `"world_to_lab"`, is also accepted.

    Returns
    -------
    numpy.ndarray
        Affine from `da`'s world space to `other`'s.
    """
    warn_deprecated(
        "confusius.xarray.get_relative_affine()",
        "voxeldata.geometry.get_relative_transform()",
        removed_in="0.12.0",
    )
    return get_relative_transform(da, other, _resolve_transform_name(da, via))


class FUSIAffineAccessor:
    """Deprecated geometry accessor; use the `.vd` accessor instead.

    Parameters
    ----------
    xarray_obj : xarray.DataArray
        The VoxelData array to wrap.
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    @property
    def voxel_to_world(self) -> np.ndarray:
        """Voxel-to-world affine. Deprecated: use `.vd.voxel_to_world`.

        Returns
        -------
        numpy.ndarray
            Voxel-to-world affine.
        """
        warn_deprecated(
            ".fusi.affine.voxel_to_world", ".vd.voxel_to_world", removed_in="0.12.0"
        )
        return self._obj.vd.voxel_to_world

    def set_voxel_to_world(
        self,
        voxel_to_world: npt.ArrayLike,
        *,
        units: str | None = None,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Set the voxel-to-world affine. Deprecated: use `.vd.set_voxel_to_world()`.

        Parameters
        ----------
        voxel_to_world : numpy.typing.ArrayLike
            New voxel-to-world affine.
        units : str, optional
            World units. If not provided, the current units are kept.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Array with the new affine.
        """
        warn_deprecated(
            ".fusi.affine.set_voxel_to_world()",
            ".vd.set_voxel_to_world()",
            removed_in="0.12.0",
        )
        is_voxeldata = has_voxel_to_world_index(self._obj)
        # Unlike `.vd.set_voxel_to_world()`, the former API worked out which
        # dimensions index a stacked affine.
        geometry_dims = None
        if np.ndim(voxel_to_world) > 2:
            geometry_dims = (is_voxeldata and self._obj.vd.geometry_dims) or ("pose",)
        elif "pose" in self._obj.dims:
            raise ValueError(
                "Data with a 'pose' dimension needs one voxel-to-world affine per pose."
            )
        return self._obj.vd.set_voxel_to_world(
            voxel_to_world,
            units=units,
            geometry_dims=geometry_dims,
            transforms=dict(self._obj.vd.transforms) if is_voxeldata else None,
            inplace=inplace,
        )

    @property
    def units(self) -> str:
        """World units. Deprecated: use `.vd.world_units`.

        Returns
        -------
        str
            World units.
        """
        warn_deprecated(".fusi.affine.units", ".vd.world_units", removed_in="0.12.0")
        return self._obj.vd.world_units

    def set_units(self, units: str, *, inplace: bool = False) -> xr.DataArray:
        """Relabel the world units. Deprecated: use `.vd.set_world_units()`.

        Parameters
        ----------
        units : str
            New world units.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Array with relabelled units.
        """
        warn_deprecated(
            ".fusi.affine.set_units()", ".vd.set_world_units()", removed_in="0.12.0"
        )
        return self._obj.vd.set_world_units(units, inplace=inplace)

    @property
    def bounding_box(self) -> dict[str, tuple[float, float]]:
        """World bounding box. Deprecated: use `.vd.bounding_box`.

        Returns
        -------
        dict[str, tuple[float, float]]
            `(min, max)` bounds per world coordinate.
        """
        warn_deprecated(
            ".fusi.affine.bounding_box", ".vd.bounding_box", removed_in="0.12.0"
        )
        return self._obj.vd.bounding_box

    @property
    def geometry_center(self) -> dict[str, float]:
        """World center. Deprecated: use `.vd.geometry_center`.

        Returns
        -------
        dict[str, float]
            Center per world coordinate.
        """
        warn_deprecated(
            ".fusi.affine.geometry_center", ".vd.geometry_center", removed_in="0.12.0"
        )
        return self._obj.vd.geometry_center

    def to(self, other: xr.DataArray, via: str) -> np.ndarray:
        """Relative affine. Deprecated: use `.vd.get_relative_transform()`.

        Parameters
        ----------
        other : xarray.DataArray
            Target VoxelData array.
        via : str
            Space transform shared by both arrays. A former `world_to_` name, such
            as `"world_to_lab"`, is also accepted.

        Returns
        -------
        numpy.ndarray
            Affine from this array's world space to `other`'s.
        """
        warn_deprecated(
            ".fusi.affine.to()", ".vd.get_relative_transform()", removed_in="0.12.0"
        )
        return self._obj.vd.get_relative_transform(
            other, via=_resolve_transform_name(self._obj, via)
        )

    def apply(self, affine: Any, inplace: bool = False) -> xr.DataArray:
        """Apply an affine. Deprecated: use `.vd.apply_affine()` or `.vd.set_world_space()`.

        Parameters
        ----------
        affine : numpy.ndarray or str
            Affine, or the name of a space transform. A former `world_to_` name, such
            as `"world_to_probe"`, is also accepted.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Array with the transformed geometry.
        """
        if isinstance(affine, str):
            warn_deprecated(
                ".fusi.affine.apply()", ".vd.set_world_space()", removed_in="0.12.0"
            )
            return self._obj.vd.set_world_space(
                _resolve_transform_name(self._obj, affine), inplace=inplace
            )
        warn_deprecated(
            ".fusi.affine.apply()", ".vd.apply_affine()", removed_in="0.12.0"
        )
        return self._obj.vd.apply_affine(affine, inplace=inplace)

    def reindex_voxels(self, *, inplace: bool = False) -> xr.DataArray:
        """Rebase voxel coordinates. Deprecated: use `.vd.reindex_voxels()`.

        Parameters
        ----------
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Array with dense voxel coordinates.
        """
        warn_deprecated(
            ".fusi.affine.reindex_voxels()", ".vd.reindex_voxels()", removed_in="0.12.0"
        )
        return self._obj.vd.reindex_voxels(inplace=inplace)

    def reindex_voxels_like(
        self, reference: xr.DataArray, *, atol: float = 1e-6, inplace: bool = False
    ) -> xr.DataArray:
        """Rebase voxel coordinates. Deprecated: use `.vd.reindex_voxels_like()`.

        Parameters
        ----------
        reference : xarray.DataArray
            VoxelData array whose voxel coordinates to match.
        atol : float, default: 1e-6
            Absolute tolerance on the grid match.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Array with voxel coordinates matching `reference`.
        """
        warn_deprecated(
            ".fusi.affine.reindex_voxels_like()",
            ".vd.reindex_voxels_like()",
            removed_in="0.12.0",
        )
        return self._obj.vd.reindex_voxels_like(reference, atol=atol, inplace=inplace)
