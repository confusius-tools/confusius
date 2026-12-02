"""Zarr save/load for atlas Datasets."""

import json
import shutil
import warnings
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from voxeldata.geometry import (
    attach_voxel_to_world_index,
    get_voxel_to_world_affine,
    get_voxel_to_world_units,
)

from confusius._dims import WORLD_DIMS
from confusius._utils.atlas import restore_atlas_cmap_and_norm
from confusius.io._utils import (
    ZARR_V3_CONSOLIDATED_METADATA_WARNING,
    make_attrs_zarr_safe,
)
from confusius.io.utils import check_path
from confusius.validation import validate_atlas

if TYPE_CHECKING:
    from brainglobe_atlasapi.structure_class import StructuresDict

_SERIALIZED_STRUCTURE_FIELDS = (
    "id",
    "acronym",
    "name",
    "rgb_triplet",
    "structure_id_path",
    "mesh_filename",
)
"""Fields kept when serializing a structure to JSON.

These are exactly the fields BrainGlobe's own `structures.json` carries and the minimum
[`brainglobe_atlasapi.structure_class.StructuresDict`][brainglobe_atlasapi.structure_class.StructuresDict]
needs to rebuild its hierarchy tree (`id`, `acronym`, `structure_id_path`) plus the
metadata the atlas surfaces (`name`, `rgb_triplet`, `mesh_filename`).
"""

_NONSERIALIZABLE_ANNOTATION_ATTRS = ("cmap", "norm")
"""`annotation` attrs that are matplotlib objects and cannot be written to Zarr.

They are dropped on save and rebuilt from `rgb_lookup` on load, so an atlas keeps its
canonical region colors across a round-trip without persisting non-serializable objects.
"""

_MESHES_SUBDIR = "meshes"
"""Subdirectory of the Zarr store that holds the bundled region meshes.

The mesh files are written as plain sibling files inside the store directory so they
travel with it when the store is copied or zipped. `load_atlas` re-points each ROI's
`mesh_filename` here, so `get_meshes` works on a loaded atlas without the BrainGlobe cache.
"""


def structures_to_json(structures: "StructuresDict") -> str:
    """Serialize a StructuresDict to a flat BrainGlobe `structures.json` string.

    The `treelib` hierarchy is never serialized directly; it is a derived index that
    [`structures_from_json`][confusius.io.atlas.structures_from_json] rebuilds from the flat
    list. `mesh_filename` is stored verbatim (the complete path), so a freshly fetched atlas
    points straight at the mesh files in the BrainGlobe cache. When the atlas is saved with
    [`save_atlas`][confusius.io.save_atlas], the meshes are bundled into the store and the
    paths are re-pointed there on load.

    Parameters
    ----------
    structures : brainglobe_atlasapi.structure_class.StructuresDict
        BrainGlobe structure dictionary.

    Returns
    -------
    str
        JSON-encoded list of structure dictionaries, each holding
        `id`, `acronym`, `name`, `rgb_triplet`, `structure_id_path`, and
        `mesh_filename` (complete path or `None`).
    """
    structures_list = []
    for info in structures.values():
        record = {field: info[field] for field in _SERIALIZED_STRUCTURE_FIELDS[:-1]}
        mesh_filename = info.get("mesh_filename")
        record["mesh_filename"] = (
            str(mesh_filename) if mesh_filename is not None else None
        )
        structures_list.append(record)
    return json.dumps(structures_list)


def structures_from_json(blob: str) -> "StructuresDict":
    """Rebuild a StructuresDict (and its tree) from a serialized structures list.

    Parameters
    ----------
    blob : str
        JSON string produced by
        [`structures_to_json`][confusius.io.atlas.structures_to_json].

    Returns
    -------
    brainglobe_atlasapi.structure_class.StructuresDict
        Reconstructed structure dictionary with a freshly built hierarchy tree.
    """
    from brainglobe_atlasapi.structure_class import StructuresDict

    structures_list = json.loads(blob)
    # BrainGlobe's Structure lazily reads mesh_filename as a pathlib.Path (calling
    # .exists() on it), so JSON's string round-trip needs undoing here.
    for record in structures_list:
        if record.get("mesh_filename") is not None:
            record["mesh_filename"] = Path(record["mesh_filename"])
    return StructuresDict(structures_list)


def _check_zarr_suffix(path: Path) -> None:
    """Raise ValueError unless `path` carries the `.zarr` suffix.

    Parameters
    ----------
    path : pathlib.Path
        Candidate atlas store path.

    Raises
    ------
    ValueError
        If `path` does not end with the `.zarr` suffix.
    """
    if path.suffix != ".zarr":
        raise ValueError(
            f"Atlas store path must end with the '.zarr' suffix, got '{path.name}'."
        )


def _plan_mesh_bundle(structures_blob: str) -> tuple[str, dict[str, Path]]:
    """Basename each downloaded `mesh_filename` and list the mesh files to copy.

    An undownloaded mesh (BrainGlobe fetches meshes lazily) keeps its original
    BrainGlobe-cache path, so `load_atlas` can still resolve it later. Pure planning
    step: does not touch the filesystem, so the caller can write the Zarr store first
    (the store directory must not already exist) and copy the meshes afterwards.

    Parameters
    ----------
    structures_blob : str
        Serialized structures list (from `structures_to_json`), with complete
        `mesh_filename` paths.

    Returns
    -------
    blob : str
        A new serialized structures list whose downloaded `mesh_filename` entries are
        bare basenames; entries for meshes not yet downloaded are left as their original
        path.
    to_copy : dict[str, pathlib.Path]
        Mapping from basename to source path for every referenced mesh file that exists on
        disk (missing sources are skipped).
    """
    structures = json.loads(structures_blob)
    to_copy: dict[str, Path] = {}
    for record in structures:
        mesh_filename = record.get("mesh_filename")
        if mesh_filename is None:
            continue
        source = Path(mesh_filename)
        # Drop the anchor (e.g. "/") before slicing so a shallow path (fewer than 6
        # parts, common in tests) doesn't reconstruct as the original absolute path.
        relative_parts = [part for part in source.parts if part != source.anchor]
        record["mesh_filename"] = str(Path(*relative_parts[-6:]))
        if source.is_file():
            to_copy[record["mesh_filename"]] = source

    return json.dumps(structures), to_copy


def _rebase_meshes(structures_blob: str, meshes_dir: Path) -> str:
    """Re-point each bundled `mesh_filename` basename into `meshes_dir`.

    An entry missing from `meshes_dir` was never bundled and is left untouched, still
    carrying its original BrainGlobe-cache path.

    Parameters
    ----------
    structures_blob : str
        Serialized structures list read back from a store.
    meshes_dir : pathlib.Path
        Directory holding the bundled mesh files.

    Returns
    -------
    str
        A new serialized structures list whose bundled `mesh_filename` entries are
        complete paths under `meshes_dir`.
    """
    structures = json.loads(structures_blob)
    for record in structures:
        if (mesh_filename := record.get("mesh_filename")) is not None:
            record["mesh_filename"] = str(meshes_dir / Path(mesh_filename))
    return json.dumps(structures)


def save_atlas(ds: xr.Dataset, path: str | Path, **kwargs: Any) -> None:
    """Save an atlas Dataset to a Zarr store, bundling its region meshes.

    The in-memory `attrs["structures"]`
    [`StructuresDict`][brainglobe_atlasapi.structure_class.StructuresDict] is serialized
    to a flat JSON list for storage. Meshes already downloaded into the BrainGlobe cache
    are copied into a `meshes/` subdirectory of the store (as plain sibling files) and
    their `mesh_filename` is stored as a basename, so a loaded atlas can render them
    without the BrainGlobe cache. The non-serializable `cmap`/`norm` matplotlib objects in
    `annotation.attrs` are stripped before writing (the caller's in-memory Dataset is left
    untouched); [`load_atlas`][confusius.io.load_atlas] rebuilds the `StructuresDict`, the
    `cmap`/`norm` from `rgb_lookup`, and re-points the bundled mesh paths on load.

    !!! warning "Undownloaded meshes are not bundled"
        A region whose mesh was never accessed before `save_atlas` keeps its partial
        BrainGlobe-cache path instead of being bundled. `get_meshes` on the loaded atlas
        can still trigger BrainGlobe's lazy download from that path.

    Parameters
    ----------
    ds : xarray.Dataset
        Atlas Dataset to save.
    path : str or pathlib.Path
        Output Zarr store path; must end with the `.zarr` suffix. Must be a filesystem
        path (the meshes are written as sibling files); zarr store objects are not
        supported.
    **kwargs
        Additional keyword arguments forwarded to
        [`xarray.Dataset.to_zarr`][xarray.Dataset.to_zarr].

    Returns
    -------
    None
        The Dataset is written to `path`.

    Raises
    ------
    ValueError
        If `path` does not end with the `.zarr` suffix, or if `ds` is not a well-formed
        atlas Dataset (see
        [`validate_atlas`][confusius.validation.validate_atlas]).
    TypeError
        If `ds` is not a well-formed atlas Dataset (see
        [`validate_atlas`][confusius.validation.validate_atlas]).
    """
    validate_atlas(ds)

    path = check_path(path)
    _check_zarr_suffix(path)

    annotation = ds["annotation"].copy()
    annotation.attrs = {
        k: v
        for k, v in annotation.attrs.items()
        if k not in _NONSERIALIZABLE_ANNOTATION_ATTRS
    }
    to_save = ds.copy()
    to_save["annotation"] = annotation

    # validate_atlas above guarantees every variable carries a VoxelToWorldIndex, so
    # geometry is always stored as attrs["voxel_to_world"] rather than dense z/y/x
    # coordinate arrays, since those are cheaply derived from the affine on load and,
    # for oblique geometry, would otherwise duplicate a full dense array per axis.
    voxel_to_world = get_voxel_to_world_affine(to_save["annotation"])
    units = get_voxel_to_world_units(to_save["annotation"])
    named_affines = to_save["annotation"].vd.affines
    geometry_dims = to_save["annotation"].vd.geometry_dims
    to_save = to_save.drop_vars(WORLD_DIMS)
    to_save.attrs = {
        **to_save.attrs,
        "voxel_to_world": voxel_to_world,
        "voxel_to_world_units": units,
        "voxel_to_world_named_affines": named_affines,
        "voxel_to_world_geometry_dims": geometry_dims,
    }

    # Serialize the in-memory StructuresDict to a flat JSON list and plan the mesh bundle.
    # Done before attr sanitization below, which would otherwise drop the (non-JSON)
    # StructuresDict along with the other non-serializable attrs.
    to_copy: dict[str, Path] = {}
    if "structures" in to_save.attrs:
        blob, to_copy = _plan_mesh_bundle(
            structures_to_json(to_save.attrs["structures"])
        )
        to_save.attrs = {**to_save.attrs, "structures": blob}

    # world_to_base rides in a single attr as either a numpy affine or a displacement
    # field. A DataArray cannot live in JSON attrs, so a displacement field is moved into a
    # data variable of the same name for storage (load_atlas lifts it back into attrs); a
    # numpy affine is left in attrs and JSON-sanitized like any other array below.
    world_to_base = to_save.attrs.get("world_to_base")
    if isinstance(world_to_base, xr.DataArray):
        to_save = to_save.assign(world_to_base=world_to_base)
        to_save.attrs = {k: v for k, v in to_save.attrs.items() if k != "world_to_base"}

    # Sanitize numpy-valued attrs that zarr cannot serialize: the top-level numpy
    # `world_to_base` affine and the geometry metadata set above (affine and named
    # frames, e.g. world_to_sform inherited from the fUSI grid a resampled atlas was
    # warped onto). load_atlas restores them to arrays on load. cmap/norm are stripped
    # above, so nothing is dropped here.
    for name in list(to_save.data_vars):
        var = to_save[name].copy()
        var.attrs = make_attrs_zarr_safe(var.attrs)
        to_save[name] = var
    to_save.attrs = make_attrs_zarr_safe(to_save.attrs)

    # A nonlinear (displacement-field) world_to_base transform carries a decorative
    # string `component` coordinate that zarr v3 cannot serialize stably. Replace it with
    # integer indices, which serialize cleanly and keep `.vd.spacing` defined on load;
    # the transform math uses the dimension order, not the component labels.
    if "world_to_base" in to_save.data_vars and "component" in to_save.coords:
        to_save = to_save.assign_coords(component=np.arange(to_save.sizes["component"]))

    # Write the store first (to_zarr requires the path not to exist yet), then copy the
    # mesh files into its meshes/ subdirectory.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=ZARR_V3_CONSOLIDATED_METADATA_WARNING,
        )
        to_save.to_zarr(path, **kwargs)
    if to_copy:
        meshes_dir = path / _MESHES_SUBDIR
        meshes_dir.mkdir(parents=True, exist_ok=True)
        for basename, source in to_copy.items():
            mesh_filename = meshes_dir / basename
            mesh_filename.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, mesh_filename)


def load_atlas(path: str | Path, **kwargs: Any) -> xr.Dataset:
    """Load an atlas Dataset from a Zarr store.

    The serialized structures are rebuilt into a
    [`StructuresDict`][brainglobe_atlasapi.structure_class.StructuresDict] in
    `attrs["structures"]`. The `cmap`/`norm` colormap objects dropped on save are rebuilt
    into `annotation.attrs` from `rgb_lookup`, and each ROI's `mesh_filename` is re-pointed
    at the meshes bundled under the store's `meshes/` subdirectory, so `get_meshes` works on
    the loaded atlas without the BrainGlobe cache. See the warning on
    [`save_atlas`][confusius.io.save_atlas] for meshes that were not bundled.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the Zarr store; must end with the `.zarr` suffix.
    **kwargs
        Additional keyword arguments forwarded to
        [`xarray.open_zarr`][xarray.open_zarr].

    Returns
    -------
    xarray.Dataset
        The loaded atlas Dataset, with `attrs["structures"]` rebuilt into a
        `StructuresDict`, `attrs["world_to_base"]` restored to a numpy affine or
        displacement-field DataArray, `cmap`/`norm` restored on `annotation.attrs`, and
        `mesh_filename` paths pointing at the bundled meshes.

    Raises
    ------
    ValueError
        If `path` does not end with the `.zarr` suffix.

    Warns
    -----
    UserWarning
        If the store keeps named frames in the legacy per-variable
        `attrs["affines"]` format, which is not read: the atlas is loaded without
        named frames. Upgrade the store with the migration script linked from the
        changelog.
    """
    path = check_path(path)
    _check_zarr_suffix(path)
    ds = xr.open_zarr(path, **kwargs)
    # Voxel-to-world geometry was stored as attrs["voxel_to_world"] rather than dense
    # z/y/x coordinate arrays (see save_atlas); rebuild the world coordinates and
    # VoxelToWorldIndex on each data variable from that affine. `world_to_base`, when
    # a displacement field, is still a data variable at this point (rebuilt below like
    # any other) and lives on the same grid/affine as the rest of the atlas, since it
    # was composed on `reference`'s own grid (see `_compose_world_to_base_transforms`)
    # -- zarr cannot serialize a custom `VoxelToWorldIndex`, so the field's index, like
    # every other variable's, must be reconstructed after loading, not merely
    # preserved.
    if "voxel_to_world" in ds.attrs:
        voxel_to_world = np.asarray(ds.attrs.pop("voxel_to_world"), dtype=np.float64)
        units = ds.attrs.pop("voxel_to_world_units", "mm")
        named_affines = ds.attrs.pop("voxel_to_world_named_affines", None)
        geometry_dims = ds.attrs.pop("voxel_to_world_geometry_dims", None)
        if named_affines is None and any(
            "affines" in variable.attrs for variable in ds.data_vars.values()
        ):
            warnings.warn(
                f"{path.name} stores named affines in the legacy attrs['affines'] "
                "format, which is no longer read: the loaded atlas has no named "
                "affine frames. Upgrade the store with the migration script "
                "linked from the ConfUSIus 0.11.0 changelog.",
                stacklevel=2,
            )
        restored_vars = {
            name: attach_voxel_to_world_index(
                ds[name],
                voxel_to_world,
                units=units,
                named_affines=named_affines,
                geometry_dims=None if geometry_dims is None else tuple(geometry_dims),
            )
            for name in ds.data_vars
        }
        ds = xr.Dataset(restored_vars, attrs=ds.attrs)

    # Restore the world_to_base transform to its single attr: a displacement field was
    # stored as a data variable (lift it back into attrs, index already rebuilt above);
    # a numpy affine was JSON-encoded as a nested list (convert it back to an array).
    if "world_to_base" in ds.data_vars:
        field = ds["world_to_base"]
        ds = ds.drop_vars("world_to_base")
        # `component` was that field's own extra dimension coordinate; drop it once it
        # is orphaned so the loaded atlas keeps only its spatial dims.
        if "component" in ds.coords:
            ds = ds.drop_vars("component")
        ds.attrs["world_to_base"] = field
    elif "world_to_base" in ds.attrs:
        ds.attrs["world_to_base"] = np.asarray(
            ds.attrs["world_to_base"], dtype=np.float64
        )

    restore_atlas_cmap_and_norm(ds["annotation"])

    if "structures" in ds.attrs:
        blob = _rebase_meshes(ds.attrs["structures"], path / _MESHES_SUBDIR)
        ds.attrs["structures"] = structures_from_json(blob)
    return ds
