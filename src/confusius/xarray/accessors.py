"""Xarray accessor for fUSI-specific operations."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import xarray as xr

if TYPE_CHECKING:
    import nibabel as nib
    import numpy as np
    import numpy.typing as npt
    from voxeldata import TransformCenter

    from confusius.io.nifti import NiftiVersion
    from confusius.xarray.affine import FUSIAffineAccessor
    from confusius.xarray.connectivity import FUSIConnectivityAccessor
    from confusius.xarray.extract import FUSIExtractAccessor
    from confusius.xarray.iq import FUSIIQAccessor
    from confusius.xarray.plotting import FUSIPlotAccessor
    from confusius.xarray.registration import FUSIRegistrationAccessor
    from confusius.xarray.scale import FUSIScaleAccessor


@xr.register_dataarray_accessor("fusi")
class FUSIAccessor:
    """Xarray accessor for fUSI-specific operations.

    Provides convenient methods for functional ultrasound imaging data analysis.

    Parameters
    ----------
    xarray_obj : xarray.DataArray
        The `DataArray` to wrap.

    Examples
    --------
    >>> import xarray as xr
    >>> import numpy as np
    >>> from confusius import xarray as cxr  # Registers the accessor
    >>> data = xr.DataArray([1, 10, 100, 1000])
    >>> data.fusi.scale.db(factor=20)
    <xarray.DataArray (dim_0: 4)>
    array([-60., -40., -20.,   0.])
    """

    def __init__(self, xarray_obj: xr.DataArray) -> None:
        self._obj = xarray_obj

    @property
    def connectivity(self) -> FUSIConnectivityAccessor:
        """Access connectivity analysis operations.

        Returns
        -------
        FUSIConnectivityAccessor
            Accessor for seed-based functional connectivity maps.

        Examples
        --------
        >>> import confusius as cf
        >>> import numpy as np
        >>> data = cf.load("recording.zarr", variable="power_doppler")
        >>> seed_masks = cf.load("seed_masks.zarr", variable="masks")
        >>> mapper = data.fusi.connectivity.seed_map(seed_masks=seed_masks)
        """
        from confusius.xarray.connectivity import FUSIConnectivityAccessor

        return FUSIConnectivityAccessor(self._obj)

    @property
    def scale(self) -> FUSIScaleAccessor:
        """Access scaling operations.

        Returns
        -------
        FUSIScaleAccessor
            Accessor for scaling transformations.

        Examples
        --------
        >>> data = xr.DataArray([1, 10, 100, 1000])
        >>> data.fusi.scale.db(factor=10)
        <xarray.DataArray (dim_0: 4)>
        array([-30., -20., -10.,   0.])
        """
        from confusius.xarray.scale import FUSIScaleAccessor

        return FUSIScaleAccessor(self._obj)

    @property
    def plot(self) -> FUSIPlotAccessor:
        """Access plotting operations.

        Returns
        -------
        FUSIPlotAccessor
            Accessor for plotting methods.

        Examples
        --------
        >>> import confusius as cf
        >>> data = cf.load("output.zarr", variable="iq")
        >>> viewer, layers = data.fusi.plot.napari()
        """
        from confusius.xarray.plotting import FUSIPlotAccessor

        return FUSIPlotAccessor(self._obj)

    @property
    def register(self) -> FUSIRegistrationAccessor:
        """Access registration operations.

        Returns
        -------
        FUSIRegistrationAccessor
            Accessor for registration methods.

        Examples
        --------
        >>> import confusius as cf
        >>> data = cf.load("output.zarr", variable="power_doppler")
        >>> registered = data.fusi.register.volumewise(reference_time=0)
        """
        from confusius.xarray.registration import FUSIRegistrationAccessor

        return FUSIRegistrationAccessor(self._obj)

    @property
    def iq(self) -> FUSIIQAccessor:
        """Access IQ processing operations.

        Returns
        -------
        FUSIIQAccessor
            Accessor for IQ processing methods.

        Examples
        --------
        >>> import confusius as cf
        >>> iq = cf.load("output.zarr", variable="iq")
        >>> pwd = iq.fusi.iq.process_to_power_doppler()
        >>> velocity = iq.fusi.iq.process_to_axial_velocity()
        """
        from confusius.xarray.iq import FUSIIQAccessor

        return FUSIIQAccessor(self._obj)

    @property
    def affine(self) -> FUSIAffineAccessor:
        """Deprecated geometry accessor; use `.vd` instead.

        Returns
        -------
        FUSIAffineAccessor
            Accessor forwarding to `.vd` with a `FutureWarning`.
        """
        from confusius.xarray.affine import FUSIAffineAccessor

        return FUSIAffineAccessor(self._obj)

    @property
    def extract(self) -> FUSIExtractAccessor:
        """Deprecated extraction accessor; use `.vd.extract_with_*()` instead.

        Returns
        -------
        FUSIExtractAccessor
            Accessor forwarding to `.vd` with a `FutureWarning`.
        """
        from confusius.xarray.extract import FUSIExtractAccessor

        return FUSIExtractAccessor(self._obj)

    @property
    def spacing(self) -> dict[str, float | None]:
        """Spacing of every dimension. Deprecated: use `.vd.spacing` and `.vd.dt`.

        Returns
        -------
        dict[str, float | None]
            `.vd.spacing` for `k`/`j`/`i`, and the regular coordinate step of other
            dimensions such as `time`, or `None` when it is not uniform.
        """
        from voxeldata import get_coordinate_spacing_info

        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.spacing", ".vd.spacing and .vd.dt", removed_in="0.12.0")
        voxel_spacing = self._obj.vd.spacing
        return {
            dim: voxel_spacing[dim]
            if dim in voxel_spacing
            else get_coordinate_spacing_info(dim, self._obj, 1e-2).value
            for dim in (str(d) for d in self._obj.dims)
        }

    @property
    def origin(self) -> dict[str, float]:
        """Origin of every dimension. Deprecated: use `.vd.origin`.

        Returns
        -------
        dict[str, float]
            First coordinate value of each nonspatial dimension, followed by
            `.vd.origin`.
        """
        from confusius._utils.coordinates import get_coordinate_origins
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.origin", ".vd.origin", removed_in="0.12.0")
        regular_origin = get_coordinate_origins(self._obj)
        return {
            **{
                dim: value
                for dim, value in regular_origin.items()
                if dim not in ("k", "j", "i")
            },
            **self._obj.vd.origin,
        }

    @property
    def direction(self) -> np.ndarray:
        """World direction matrix. Deprecated: use `.vd.direction`.

        Returns
        -------
        (3, 3) numpy.ndarray
            Unit world directions of the voxel axes, as columns.
        """
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.direction", ".vd.direction", removed_in="0.12.0")
        return self._obj.vd.direction

    def translate(
        self, translation: npt.ArrayLike, *, inplace: bool = False
    ) -> xr.DataArray:
        """Translate in world space. Deprecated: use `.vd.translate()`.

        Parameters
        ----------
        translation : numpy.typing.ArrayLike
            World translation.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Translated array.
        """
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.translate()", ".vd.translate()", removed_in="0.12.0")
        return self._obj.vd.translate(translation, inplace=inplace)

    def rotate(
        self,
        angle: npt.ArrayLike,
        axis: str | npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        degrees: bool = True,
        inplace: bool = False,
    ) -> xr.DataArray:
        """Rotate in world space. Deprecated: use `.vd.rotate()`.

        Parameters
        ----------
        angle : numpy.typing.ArrayLike
            Rotation angle.
        axis : str or numpy.typing.ArrayLike
            World axis name or rotation axis vector.
        center : voxeldata.TransformCenter, default: "geometry"
            Rotation center.
        degrees : bool, default: True
            Whether `angle` is in degrees rather than radians.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Rotated array.
        """
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.rotate()", ".vd.rotate()", removed_in="0.12.0")
        return self._obj.vd.rotate(
            angle, axis, center=center, degrees=degrees, inplace=inplace
        )

    def zoom(
        self,
        zoom: npt.ArrayLike,
        *,
        center: TransformCenter = "geometry",
        inplace: bool = False,
    ) -> xr.DataArray:
        """Scale in world space. Deprecated: use `.vd.zoom()`.

        Parameters
        ----------
        zoom : numpy.typing.ArrayLike
            Scale factor, scalar or per world axis.
        center : voxeldata.TransformCenter, default: "geometry"
            Scaling center.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Scaled array.
        """
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.zoom()", ".vd.zoom()", removed_in="0.12.0")
        return self._obj.vd.zoom(zoom, center=center, inplace=inplace)

    def flip(
        self,
        axis: str,
        *,
        center: TransformCenter = "geometry",
        inplace: bool = False,
    ) -> xr.DataArray:
        """Mirror in world space. Deprecated: use `.vd.flip()`.

        Parameters
        ----------
        axis : str
            World axis to mirror.
        center : voxeldata.TransformCenter, default: "geometry"
            Mirror center.
        inplace : bool, default: False
            Whether to modify the array in place.

        Returns
        -------
        xarray.DataArray
            Mirrored array.
        """
        from confusius._utils.deprecation import warn_deprecated

        warn_deprecated(".fusi.flip()", ".vd.flip()", removed_in="0.12.0")
        return self._obj.vd.flip(axis, center=center, inplace=inplace)

    def save(self, path: str | Path, **kwargs: Any) -> None:
        """Save the DataArray to file, dispatching by extension.

        Supported formats:

        - **NIfTI** (`.nii`, `.nii.gz`): saved via
          [`save_nifti`][confusius.io.save_nifti].
        - **Zarr** (`.zarr`): saved via [`save`][confusius.io.save], which stores
          the voxel-to-world geometry and named frames in the array attributes.

        This is a convenience wrapper around [`save`][confusius.io.save].

        Parameters
        ----------
        path : str or pathlib.Path
            Output path. The extension determines the format.
        **kwargs
            Additional keyword arguments forwarded to the underlying saver.

        Raises
        ------
        ValueError
            If the array is not valid VoxelData, the file extension is not
            supported, or, for Zarr, an attribute is named like persisted geometry
            metadata.

        Examples
        --------
        >>> import numpy as np
        >>> import confusius as cf
        >>> data = cf.xarray.create_voxeldata(
        ...     np.zeros((10, 1, 32, 64)),
        ...     dims=("time", "k", "j", "i"),
        ...     dt=0.5,
        ...     spacing=(0.4, 0.1, 0.1),
        ... )
        >>> data.fusi.save("recording.nii.gz")
        """
        from confusius.io.loadsave import save

        save(self._obj, path, **kwargs)

    def to_nifti(
        self,
        nifti_version: NiftiVersion = 1,
        *,
        qform: str | None = None,
        sform: str | None = None,
        qform_code: int | None = None,
        sform_code: int | None = None,
        copy: bool = False,
    ) -> tuple[nib.nifti1.Nifti1Image | nib.nifti2.Nifti2Image, dict[str, Any]]:
        """Convert the VoxelData array to a NIfTI image and fUSI-BIDS metadata.

        Builds the same image and metadata as [`save_nifti`][confusius.io.save_nifti]
        without writing files. Pass the metadata as `sidecar` to
        [`convert_from_nifti`][confusius.io.convert_from_nifti] to preserve timing and
        named extra dimensions. This is a convenience wrapper around
        [`convert_to_nifti`][confusius.io.convert_to_nifti].

        Parameters
        ----------
        nifti_version : {1, 2}, default: 1
            NIfTI format version to use. Version 2 is a simple extension to support
            larger files and arrays with dimension sizes greater than 32,767.
        qform : str, optional
            Key in `data.vd.affines` to write into the NIfTI qform. If not provided,
            `"world_to_qform"` is used if present; otherwise qform falls back to the
            coordinate-defining voxel geometry (`voxel_to_world`) directly.

            If the coordinate-defining affine contains shear, qform writing is disabled
            because the NIfTI qform cannot represent shear. In that case, the geometry
            is written to sform instead.
        sform : str, optional
            Key in `data.vd.affines` to write into the NIfTI sform. If not provided,
            `"world_to_sform"` is used if present; otherwise sform also falls back to
            `voxel_to_world` directly (like qform), unless disabled via `sform_code=0`
            or `attrs["sform_code"] = 0`.
        qform_code : int, optional
            NIfTI qform code to write. Takes precedence over `attrs["qform_code"]`. If
            not provided, the value from `attrs["qform_code"]` is used if present;
            otherwise defaults to `2` (`NIFTI_XFORM_ALIGNED_ANAT`).
        sform_code : int, optional
            NIfTI sform code to write. Takes precedence over `attrs["sform_code"]`. If
            not provided, the value from `attrs["sform_code"]` is used if present;
            otherwise defaults to `2` (`NIFTI_XFORM_ALIGNED_ANAT`).
        copy : bool, default: False
            Whether to copy the data into the returned image. If not copied, the
            image's data shares memory with a NumPy-backed array, so editing it in
            place (e.g. through `img.dataobj` or `img.get_fdata()`) also modifies the
            array.

        Returns
        -------
        img : nibabel.nifti1.Nifti1Image or nibabel.nifti2.Nifti2Image
            In-memory NIfTI image with spacings, qform/sform, and units in the header.
        metadata : dict[str, Any]
            JSON-serializable sidecar metadata using fUSI-BIDS field names and units.

        Examples
        --------
        >>> import numpy as np
        >>> import confusius as cf
        >>> data = cf.xarray.create_voxeldata(
        ...     np.random.rand(10, 1, 32, 64),
        ...     dims=("time", "k", "j", "i"),
        ...     dt=0.5,
        ...     spacing=(0.4, 0.1, 0.1),
        ... )
        >>> img, metadata = data.fusi.to_nifti()
        """
        from confusius.io.nifti import convert_to_nifti

        return convert_to_nifti(
            self._obj,
            nifti_version,
            qform=qform,
            sform=sform,
            qform_code=qform_code,
            sform_code=sform_code,
            copy=copy,
        )
