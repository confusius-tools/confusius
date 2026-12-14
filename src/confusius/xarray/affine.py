"""Deprecated `.fusi.affine` accessor, forwarding to VoxelData's `.vd` accessor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from confusius._utils.deprecation import warn_deprecated

if TYPE_CHECKING:
    import numpy as np
    import numpy.typing as npt
    import xarray as xr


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
        return self._obj.vd.set_voxel_to_world(
            voxel_to_world,
            units=units,
            transforms=dict(self._obj.vd.transforms),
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
            Space transform shared by both arrays.

        Returns
        -------
        numpy.ndarray
            Affine from this array's world space to `other`'s.
        """
        warn_deprecated(
            ".fusi.affine.to()", ".vd.get_relative_transform()", removed_in="0.12.0"
        )
        return self._obj.vd.get_relative_transform(other, via=via)

    def apply(self, affine: Any, inplace: bool = False) -> xr.DataArray:
        """Apply an affine to the geometry. Deprecated: use `.vd.set_world_space()` or `.vd.apply_affine()`.

        Parameters
        ----------
        affine : numpy.ndarray or str
            Affine, or the name of a space transform.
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
            return self._obj.vd.set_world_space(affine, inplace=inplace)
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
