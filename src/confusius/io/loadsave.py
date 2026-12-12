"""Generic file loading and saving dispatcher."""

import warnings
from pathlib import Path
from typing import Any

import voxeldata as vd
import xarray as xr

import confusius.io.echoframe as _echoframe
import confusius.io.iconeus_raw as _iconeus_raw
import confusius.io.nifti as _nifti
import confusius.io.scan as _scan
from confusius._utils.atlas import restore_atlas_cmap_and_norm
from confusius.io.utils import check_path
from confusius.validation import canonicalize_voxeldata


def load(path: str | Path, variable: str | None = None, **kwargs: Any) -> xr.DataArray:
    """Load a VoxelData array from file, dispatching by extension.

    Supported formats:

    - **NIfTI** (`.nii`, `.nii.gz`): loaded via [`load_nifti`][confusius.io.load_nifti].
    - **SCAN** (`.scan`): loaded via [`load_scan`][confusius.io.load_scan].
    - **EchoFrame DAT** (`.dat`): loaded via
      [`load_echoframe_dat`][confusius.io.load_echoframe_dat]. If no metadata path is
      provided, [`load_echoframe_dat`][confusius.io.load_echoframe_dat] looks for
      `ScanParameters.mat` next to the DAT file.
    - **Iconeus RAW** (`.raw`): loaded via
      [`load_iconeus_raw`][confusius.io.load_iconeus_raw]. If no metadata path is
      provided, [`load_iconeus_raw`][confusius.io.load_iconeus_raw] looks for the
      matching `.hraw` sidecar next to the RAW file.
    - **Zarr** (`.zarr`): opened via VoxelData's `load_array`, which restores spatial
      geometry and space transforms. Must be a store previously written by
      [`save`][confusius.io.save] or VoxelData (identified by
      `attrs["voxel_to_world"]`); for an
      arbitrary/foreign Zarr store, use [`xarray.open_zarr`][xarray.open_zarr] directly
      and build a VoxelData array yourself (e.g. via
      [`create_voxeldata`][confusius.xarray.create_voxeldata]).

    If `attrs["rgb_lookup"]` is present but `attrs["cmap"]`/`attrs["norm"]` are missing
    (as happens after a save/load round-trip, since matplotlib colormap/norm objects are
    not JSON-serializable and are dropped on save), the colormap and normalization
    are rebuilt from the RGB lookup table so atlas-derived masks and annotations
    keep their canonical colors after reload.

    A Zarr-saved VoxelData array stores `attrs["voxel_to_world"]`
    instead of dense `z`/`y`/`x` coordinate arrays (see
    [`save`][confusius.io.save]); this rebuilds the world coordinates and
    `VoxelToWorldIndex` from that affine.

    Parameters
    ----------
    path : str or pathlib.Path
        Local file path, or HTTP(S) URL to a Zarr store. URL query parameters apply
        to every metadata and chunk request. For local NIfTI files, a `{chunk}` placeholder in the
        filename loads matching integer chunks in numeric order along `pose`;
        see [load_nifti][confusius.io.load_nifti].
    variable : str, optional
        Zarr only. Name of the variable to extract as a DataArray. Required for
        datasets with multiple data variables; a single variable is selected
        automatically. Omitting it for several variables loads the first one with a
        `FutureWarning`; ConfUSIus 0.12.0 will raise instead.
    **kwargs
        Additional keyword arguments forwarded to the underlying loader. Zarr
        defaults to storage-aligned Dask chunks (`chunks={}`); pass `chunks=None`
        for backend lazy indexing without Dask arrays.

    Returns
    -------
    xarray.DataArray
        Loaded VoxelData array.

    Raises
    ------
    ValueError
        If the file extension is not supported, the Zarr store lacks
        `attrs["voxel_to_world"]` or holds invalid geometry metadata (as do
        per-pose stores written by earlier versions that were not migrated).
    KeyError
        If `variable` is not in the Zarr store.

    Warns
    -----
    UserWarning
        If a Zarr store keeps space transforms in the legacy `attrs["affines"]` format,
        which is not read: the array is loaded without space transforms. Upgrade the
        store with the migration script linked from the changelog.

    Notes
    -----
    Gzip-compressed NIfTI files (`.nii.gz`) do not support true random access. Repeated
    lazy partial reads, such as per-frame loops, may decompress the file again for each
    independent Dask computation. If the file fits in memory, use `.compute()` for eager
    processing, or `.persist()` before many downstream Dask operations. For larger
    repeated random-access workloads, prefer Zarr or uncompressed `.nii`.
    """
    if isinstance(path, str) and path.startswith(("https://", "http://")):
        from yarl import URL

        url = URL(path, encoded=True)
        name = url.raw_path.rstrip("/").rsplit("/", 1)[-1]
        if not name.endswith(".zarr"):
            raise ValueError("Remote loading is only supported for Zarr stores.")
        path = str(url.with_query(None).with_fragment(None))
        if url.raw_query_string:
            # Zarr appends object keys to the store path. Send query parameters
            # through fsspec so they follow the key on every HTTP request.
            options = dict(kwargs.get("storage_options") or {})
            options["params"] = list(
                url.extend_query(options.get("params")).query.items()
            )
            kwargs["storage_options"] = options
    else:
        path = check_path(path)
        name = path.name

    if name.endswith((".nii", ".nii.gz")):
        data_array = _nifti.load_nifti(path, **kwargs)
    elif name.endswith(".scan"):
        data_array = _scan.load_scan(path, **kwargs)
    elif name.endswith(".dat"):
        data_array = _echoframe.load_echoframe_dat(path, **kwargs)
    elif name.endswith(".raw"):
        data_array = _iconeus_raw.load_iconeus_raw(path, **kwargs)
    elif name.endswith(".zarr"):
        if variable is None:
            with xr.open_zarr(path, **kwargs) as dataset:
                names = list(dataset.data_vars)
            if len(names) > 1:
                # Deprecated fallback to the first variable; remove in 0.12.0.
                warnings.warn(
                    f"{name} holds several variables {names} and no variable was "
                    f"given, so the first one, {names[0]!r}, is loaded. This is "
                    "deprecated: ConfUSIus 0.12.0 will raise instead. "
                    "Pass variable= explicitly.",
                    FutureWarning,
                    stacklevel=2,
                )
                variable = names[0]
        data_array = vd.load_array(
            path, variable=variable, preserve_dim_order=True, **kwargs
        )
        if "affines" in data_array.attrs and not data_array.vd.transforms:
            warnings.warn(
                f"{name} stores space transforms in the legacy attrs['affines'] "
                "format, which is no longer read: the loaded array has no named "
                "space transforms. Upgrade the store with the migration script "
                "linked from the ConfUSIus 0.11.0 changelog.",
                stacklevel=2,
            )
    else:
        raise ValueError(
            f"Unsupported file extension in {name!r}. Supported"
            " extensions are: .nii, .nii.gz, .scan, .dat, .raw, .zarr."
        )

    restore_atlas_cmap_and_norm(data_array)
    return data_array


def save(data_array: xr.DataArray, path: str | Path, **kwargs: Any) -> None:
    """Save a VoxelData array to file, dispatching by extension.

    Supported formats:

    - **NIfTI** (`.nii`, `.nii.gz`): saved via
      [`save_nifti`][confusius.io.save_nifti].
    - **Zarr** (`.zarr`): saved via VoxelData's `save`. Voxel-to-world geometry is
      stored as `attrs["voxel_to_world"]` rather than dense `z`/`y`/`x` coordinate
      arrays, since those are cheaply derived from the affine on load and, for
      oblique geometry, would otherwise duplicate a full dense array per axis.

    Parameters
    ----------
    data_array : xarray.DataArray
        VoxelData array to save.
    path : str or pathlib.Path
        Output path. The extension determines the format. For NIfTI, a `{chunk}`
        placeholder in the filename saves one file and JSON sidecar per pose,
        using non-negative integer `pose` labels as chunk indices.
    **kwargs
        Additional keyword arguments forwarded to the underlying saver.

    Raises
    ------
    ValueError
        If the file extension is not supported, if `data_array` is not valid
        VoxelData, or, for Zarr, if an attribute is named like persisted geometry
        metadata (for example `voxel_to_world`). See
        [`save_nifti`][confusius.io.save_nifti] for NIfTI-specific errors.
    """
    path = check_path(path)
    name = path.name

    if name.endswith((".nii", ".nii.gz")):
        _nifti.save_nifti(data_array, path, **kwargs)
        return
    if name.endswith(".zarr"):
        vd.save(
            canonicalize_voxeldata(data_array), path, preserve_dim_order=True, **kwargs
        )
        return

    raise ValueError(
        f"Unsupported file extension in {name!r}. Supported"
        " extensions are: .nii, .nii.gz, .zarr."
    )
