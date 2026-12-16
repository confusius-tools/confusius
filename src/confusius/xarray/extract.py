"""Deprecated `.fusi.extract` accessor, forwarding to VoxelData's `.vd` accessor."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal

from confusius._utils.deprecation import warn_deprecated
from confusius.validation import canonicalize_voxeldata

if TYPE_CHECKING:
    import xarray as xr


class FUSIExtractAccessor:
    """Deprecated extraction accessor; use the `.vd` accessor instead.

    Inputs are canonicalized with
    [`canonicalize_voxeldata`][confusius.validation.canonicalize_voxeldata] first, as
    before the move to VoxelData.

    Parameters
    ----------
    xarray_obj : xarray.DataArray
        The VoxelData array to wrap.
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    def with_mask(self, mask: xr.DataArray) -> xr.DataArray:
        """Extract masked voxels. Deprecated: use `.vd.extract_with_mask()`.

        Parameters
        ----------
        mask : xarray.DataArray
            Binary VoxelData mask on the array's grid.

        Returns
        -------
        xarray.DataArray
            Masked voxels stacked along `space`.
        """
        warn_deprecated(
            ".fusi.extract.with_mask()", ".vd.extract_with_mask()", removed_in="0.12.0"
        )
        data = canonicalize_voxeldata(self._obj)
        return data.vd.extract_with_mask(canonicalize_voxeldata(mask))

    def with_labels(
        self,
        labels: xr.DataArray,
        reduction: Literal[
            "mean", "sum", "median", "min", "max", "var", "std"
        ] = "mean",
    ) -> xr.DataArray:
        """Reduce voxels per region. Deprecated: use `.vd.extract_with_labels()`.

        Parameters
        ----------
        labels : xarray.DataArray
            Integer VoxelData label map on the array's grid.
        reduction : {"mean", "sum", "median", "min", "max", "var", "std"}, default: "mean"
            Reduction applied over each region's voxels.

        Returns
        -------
        xarray.DataArray
            One signal per region along `region`.
        """
        warn_deprecated(
            ".fusi.extract.with_labels()",
            ".vd.extract_with_labels()",
            removed_in="0.12.0",
        )
        data = canonicalize_voxeldata(self._obj)
        return data.vd.extract_with_labels(canonicalize_voxeldata(labels), reduction)

    def unmask(self, mask: xr.DataArray, fill_value: float = 0.0) -> xr.DataArray:
        """Put signals back on the voxel grid. Deprecated: use `.vd.unmask()`.

        Parameters
        ----------
        mask : xarray.DataArray
            Binary VoxelData mask used for extraction.
        fill_value : float, default: 0.0
            Value of voxels outside the mask.

        Returns
        -------
        xarray.DataArray
            VoxelData array on `mask`'s grid.
        """
        warn_deprecated(".fusi.extract.unmask()", ".vd.unmask()", removed_in="0.12.0")
        return self._obj.vd.unmask(canonicalize_voxeldata(mask), fill_value=fill_value)
