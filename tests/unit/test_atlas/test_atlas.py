"""Tests for atlas Datasets, the `.atlas` accessor, and atlas I/O.

Reference implementations are used for get_masks and get_meshes to avoid
testing against the implementation itself.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from brainglobe_atlasapi.structure_class import StructuresDict
from voxeldata import load_dataset, reindex_voxels

import confusius as cf
from confusius.io import load_atlas, save_atlas
from confusius.io.atlas import structures_from_json, structures_to_json
from confusius.validation import validate_atlas
from confusius.xarray import create_voxeldata


def _mesh_bundle_tail(path: Path) -> Path:
    """Trailing path components `_plan_mesh_bundle` keeps: last 6, anchor dropped."""
    relative_parts = [part for part in path.parts if part != path.anchor]
    return Path(*relative_parts[-6:])


def _field_on_grid(reference: xr.DataArray, data: np.ndarray) -> xr.DataArray:
    """Build a canonical displacement-field transform DataArray on `reference`'s grid.

    Parameters
    ----------
    reference : xarray.DataArray
        Spatial VoxelData array whose grid the field samples.
    data : (3, ...) numpy.ndarray
        Displacements, one component per spatial dimension of `reference`.

    Returns
    -------
    xarray.DataArray
        Displacement field with a leading `component` dimension.
    """
    dims = [str(dim) for dim in reference.dims]
    return create_voxeldata(
        data,
        dims=("component", *dims),
        extra_coords={"component": np.array(dims, dtype=np.str_)},
        # A strided reference keeps its voxel labels, so rebase them to positions.
        voxel_to_world=reindex_voxels(reference).vd.voxel_to_world,
        attrs={"type": "displacement_field_transform"},
    )


def _with_world_to_base_transform(
    atlas_ds: xr.Dataset, transform: xr.DataArray | np.ndarray
) -> xr.Dataset:
    """Return a copy of `atlas_ds` carrying `transform` as its world_to_base transform."""
    ds = atlas_ds.copy()
    ds.attrs = {**atlas_ds.attrs, "world_to_base": transform}
    return ds


def _with_root_mesh_filename(
    atlas_ds: xr.Dataset, structure_list: list[dict], mesh_filename: Path | str
) -> xr.Dataset:
    """Return a copy of `atlas_ds` whose root region reads its mesh from another file.

    Parameters
    ----------
    atlas_ds : xarray.Dataset
        Atlas to copy.
    structure_list : list[dict]
        Structure records `atlas_ds` was built from.
    mesh_filename : pathlib.Path or str
        Mesh file to assign to region 997.

    Returns
    -------
    xarray.Dataset
        Shallow copy of `atlas_ds` with rebuilt `attrs["structures"]`.
    """
    records = [
        {**record, "mesh_filename": mesh_filename} if record["id"] == 997 else record
        for record in structure_list
    ]
    ds = atlas_ds.copy()
    ds.attrs = {**atlas_ds.attrs, "structures": StructuresDict(records)}
    return ds


_ROOT_MESH_VERTICES_MM = np.array(
    [
        [0.0, 0.0, 0.05],
        [0.1, 0.0, 0.05],
        [0.0, 0.1, 0.05],
        [0.0, 0.0, 0.15],
        [0.1, 0.0, 0.15],
        [0.0, 0.1, 0.15],
    ]
)
"""Vertices of region 997's mesh in `(z, y, x)` millimeters: `mock_mesh`'s microns."""


@pytest.fixture
def split_atlas_ds(atlas_ds: xr.Dataset) -> xr.Dataset:
    """`atlas_ds` with the hemisphere boundary moved through the annotated regions.

    In `atlas_ds` every annotated voxel (`i` from 2 to 5) is in the left hemisphere,
    so right-side masks are empty. Here `i < 4` is right (2) and `i >= 4` is left (1),
    which splits each region in two.
    """
    hemispheres = np.broadcast_to(
        np.where(np.arange(8) < 4, 2, 1).astype(np.int8), (4, 6, 8)
    )
    ds = atlas_ds.copy()
    ds["hemispheres"] = atlas_ds["hemispheres"].copy(data=hemispheres.copy())
    return ds


class TestDataProperties:
    """Tests for the accessor's data properties."""

    def test_properties_return_dataset_variables(self, atlas_ds: xr.Dataset) -> None:
        """`template`, `annotation`, and `hemispheres` are the Dataset's own arrays."""
        for name in ("template", "annotation", "hemispheres"):
            xr.testing.assert_identical(getattr(atlas_ds.atlas, name), atlas_ds[name])


class TestStructuresSerialization:
    """Round-trip the structure hierarchy through JSON."""

    def test_roundtrip_preserves_tree(self, mock_structures: StructuresDict) -> None:
        """Hierarchy levels, id paths, and the acronym map survive serialization."""
        rebuilt = structures_from_json(structures_to_json(mock_structures))
        assert isinstance(rebuilt, StructuresDict)
        ids = [997, 10, 20]
        # Levels, structure_id_path, and acronym↔id map must survive the round-trip.
        assert {i: rebuilt.tree.level(i) for i in ids} == {997: 0, 10: 1, 20: 2}
        for i in ids:
            assert (
                rebuilt[i]["structure_id_path"]
                == mock_structures[i]["structure_id_path"]
            )
        assert rebuilt.acronym_to_id_map == mock_structures.acronym_to_id_map

    def test_mesh_filename_kept_complete(
        self, mock_structures: StructuresDict, obj_path
    ) -> None:
        """The complete mesh path is preserved (fetched atlases read from the cache)."""
        rebuilt = structures_from_json(structures_to_json(mock_structures))
        assert rebuilt[997]["mesh_filename"] == obj_path


class TestStructureMetadata:
    """Tests for accessor metadata properties."""

    def test_lookup_lists_every_structure(self, atlas_ds: xr.Dataset) -> None:
        """The lookup table holds acronym, name, and color, indexed by structure id."""
        expected = pd.DataFrame(
            {
                "acronym": ["root", "ch", "gc"],
                "name": ["whole brain", "child region", "grandchild region"],
                "rgb_triplet": [[200, 200, 200], [255, 0, 0], [0, 255, 0]],
            },
            index=pd.Index([997, 10, 20], name="id"),
        )
        pd.testing.assert_frame_equal(atlas_ds.atlas.lookup, expected)

    def test_lookup_is_built_once_per_accessor(self, atlas_ds: xr.Dataset) -> None:
        """Repeated lookup access on one accessor instance reuses the cached DataFrame."""
        accessor = atlas_ds.atlas
        assert accessor.lookup is accessor.lookup

    def test_cmap_and_norm_render_structure_colors(self, atlas_ds: xr.Dataset) -> None:
        """Each id maps to its `rgb_lookup` color and background (0) to transparent."""
        cmap, norm = atlas_ds.atlas.cmap, atlas_ds.atlas.norm
        np.testing.assert_allclose(cmap(norm(10)), [1, 0, 0, 1])
        np.testing.assert_allclose(cmap(norm(20)), [0, 1, 0, 1])
        np.testing.assert_allclose(cmap(norm(997)), [200 / 255] * 3 + [1])
        # Label 0 falls below the first boundary, so it takes the "under" color.
        np.testing.assert_allclose(cmap(norm(0)), [0, 0, 0, 0])

    def test_missing_structures_attr_raises_clear_error(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """Dropping attrs (as many xarray ops do) must give a clear error, not KeyError obscurity."""
        stripped = atlas_ds.drop_attrs()
        with pytest.raises(KeyError, match="keep_attrs"):
            _ = stripped.atlas.structures


class TestSearch:
    """Tests for the accessor's search."""

    @pytest.mark.parametrize(
        ("pattern", "field", "expected_ids"),
        [
            # "all" searches acronyms and names for a substring.
            ("child", "all", [10, 20]),
            ("no_such_region_xyz", "all", []),
            ("gc", "acronym", [20]),
            # A single field must match in full, ignoring case, so "grandchild region"
            # is left out.
            ("Child Region", "name", [10]),
            (".*child.*", "name", [10, 20]),
        ],
    )
    def test_search_returns_matching_structures(
        self, atlas_ds: xr.Dataset, pattern: str, field: str, expected_ids: list[int]
    ) -> None:
        """Substring, full-match, and regex searches select the expected lookup rows."""
        result = atlas_ds.atlas.search(pattern, field=field)
        assert result.index.tolist() == expected_ids


class TestGetMasks:
    """Tests for the accessor's get_masks, compared against a numpy reference.

    Annotation layout (shape 4, 6, 8):
      - [:2, :, 2:6] = 10   (child, descendant of 997)
      - [2:, :, 2:6] = 20   (grandchild, descendant of 997 and 10)
      - elsewhere    = 0    (background)

    `split_atlas_ds` hemisphere layout:
      - [:, :, :4] = 2   (right)
      - [:, :, 4:] = 1   (left)
    """

    @pytest.mark.parametrize(
        ("region", "side", "labels", "hemisphere_labels", "name"),
        [
            # Root has no voxels of its own: its mask is made of its descendants.
            (997, "both", [10, 20], [1, 2], "root"),
            (10, "both", [10, 20], [1, 2], "ch"),
            (10, "left", [10, 20], [1], "ch_L"),
            (10, "right", [10, 20], [2], "ch_R"),
            (20, "right", [20], [2], "gc_R"),
        ],
    )
    def test_mask_marks_region_and_descendants_on_requested_side(
        self,
        split_atlas_ds: xr.Dataset,
        region: int,
        side: str,
        labels: list[int],
        hemisphere_labels: list[int],
        name: str,
    ) -> None:
        """A mask holds the region id where the region or a descendant is labelled."""
        annotation = split_atlas_ds["annotation"].values
        hemispheres = split_atlas_ds["hemispheres"].values
        expected = np.where(
            np.isin(annotation, labels) & np.isin(hemispheres, hemisphere_labels),
            region,
            0,
        )

        result = split_atlas_ds.atlas.get_masks(region, sides=side)

        assert result.dims == ("mask", "k", "j", "i")
        np.testing.assert_array_equal(result.coords["mask"].values, [name])
        np.testing.assert_array_equal(result.values[0], expected)

    def test_multiple_regions_stack_their_masks(
        self, split_atlas_ds: xr.Dataset
    ) -> None:
        """Regions with per-region sides stack along `mask`, named by acronym and side."""
        regions = [997, 10, 10, 20]
        sides = ["both", "left", "right", "both"]

        result = split_atlas_ds.atlas.get_masks(regions, sides=sides)

        np.testing.assert_array_equal(
            result.coords["mask"].values, ["root", "ch_L", "ch_R", "gc"]
        )
        for layer, (region, side) in enumerate(zip(regions, sides, strict=True)):
            np.testing.assert_array_equal(
                result.values[layer],
                split_atlas_ds.atlas.get_masks(region, sides=side).values[0],
            )

    def test_str_acronym_gives_same_result_as_integer_id(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A region may be named by acronym instead of id."""
        by_id = atlas_ds.atlas.get_masks(10).values[0]
        by_acronym = atlas_ds.atlas.get_masks("ch").values[0]
        np.testing.assert_array_equal(by_id, by_acronym)

    def test_spatial_coords_match_annotation(self, atlas_ds: xr.Dataset) -> None:
        """Masks sit on the annotation's world grid."""
        result = atlas_ds.atlas.get_masks(10)
        for dim in ["z", "y", "x"]:
            np.testing.assert_array_equal(
                result.coords[dim].values, atlas_ds.atlas.annotation.coords[dim].values
            )

    def test_uses_hemisphere_labels_from_attrs(
        self, split_atlas_ds: xr.Dataset
    ) -> None:
        """Relabelling the hemisphere map and its attrs leaves side masks unchanged."""
        ds = split_atlas_ds.copy()
        ds["hemispheres"] = ds["hemispheres"].copy(
            data=np.where(ds["hemispheres"].values == 1, 7, 9).astype(np.int8)
        )
        ds["hemispheres"].attrs = {"left": 7, "right": 9}

        for side in ("left", "right"):
            np.testing.assert_array_equal(
                ds.atlas.get_masks(10, sides=side).values,
                split_atlas_ds.atlas.get_masks(10, sides=side).values,
            )

    def test_2d_slice_preserves_spatial_dims(self, atlas_ds: xr.Dataset) -> None:
        """A sliced atlas yields the matching slice of the volume mask."""
        sliced = atlas_ds.isel(k=0, drop=True)
        result = sliced.atlas.get_masks(10)
        assert result.dims == ("mask", "j", "i")
        np.testing.assert_array_equal(
            result.values, atlas_ds.atlas.get_masks(10).values[:, 0]
        )
        np.testing.assert_array_equal(
            result.coords["j"], sliced["annotation"].coords["j"]
        )
        np.testing.assert_array_equal(
            result.coords["i"], sliced["annotation"].coords["i"]
        )

    def test_sides_length_mismatch_raises(self, atlas_ds: xr.Dataset) -> None:
        """Per-region sides must come one per region."""
        with pytest.raises(ValueError, match="same length"):
            atlas_ds.atlas.get_masks([10, 20], sides=["left"])

    def test_invalid_side_value_raises(self, atlas_ds: xr.Dataset) -> None:
        """A side other than left, right, or both is rejected."""
        with pytest.raises(ValueError, match="Invalid side"):
            atlas_ds.atlas.get_masks(10, sides="center")

    @pytest.mark.parametrize("region", [9999, "NONEXISTENT"])
    def test_unknown_region_raises(
        self, atlas_ds: xr.Dataset, region: int | str
    ) -> None:
        """An id or acronym missing from the atlas is rejected."""
        with pytest.raises(KeyError):
            atlas_ds.atlas.get_masks(region)

    def test_empty_regions_raises(self, atlas_ds: xr.Dataset) -> None:
        """An empty region list is rejected."""
        with pytest.raises(ValueError, match="at least one region"):
            atlas_ds.atlas.get_masks([])


class TestGetMesh:
    """Tests for the accessor's get_meshes.

    Root's mesh (from conftest) has:
      Vertices 0-2 at RL = 50 µm  → right hemisphere (< midline 100 µm)
      Vertices 3-5 at RL = 150 µm → left  hemisphere (≥ midline 100 µm)
      Face 0: triangle (0, 1, 2) — entirely right
      Face 1: triangle (3, 4, 5) — entirely left

    The child region's OBJ mesh has three vertices and one face, all in the right
    hemisphere.

    get_meshes converts µm → mm (factor 1e-3); the identity mesh vertex transform leaves the
    millimetre vertices unchanged.
    """

    def test_mesh_has_mm_vertices_and_int32_faces(self, atlas_ds: xr.Dataset) -> None:
        """The full mesh keeps every face and converts its vertices from µm to mm."""
        vertices, faces = atlas_ds.atlas.get_meshes(997)["root"]
        # Draco is lossy, so the round-tripped mesh is only close, not bit-exact.
        np.testing.assert_allclose(vertices, _ROOT_MESH_VERTICES_MM, atol=1e-6)
        np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 4, 5]])
        assert faces.dtype == np.int32

    @pytest.mark.parametrize(
        ("side", "key", "kept"),
        [("right", "root_R", slice(0, 3)), ("left", "root_L", slice(3, 6))],
    )
    def test_side_clips_mesh_to_that_hemisphere(
        self, atlas_ds: xr.Dataset, side: str, key: str, kept: slice
    ) -> None:
        """One side keeps its three vertices and reindexes the face they form."""
        vertices, faces = atlas_ds.atlas.get_meshes(997, sides=side)[key]
        np.testing.assert_allclose(vertices, _ROOT_MESH_VERTICES_MM[kept], atol=1e-6)
        np.testing.assert_array_equal(faces, [[0, 1, 2]])

    @pytest.mark.parametrize(
        ("side", "key", "kept"),
        [("right", "root_R", slice(0, 3)), ("left", "root_L", slice(3, 6))],
    )
    def test_side_clipping_on_grid_with_permuted_voxel_axes(
        self, atlas_ds: xr.Dataset, side: str, key: str, kept: slice
    ) -> None:
        """Resampling onto a grid whose voxel axes swap world z and y keeps the split.

        Regression test: every vertex was kept, duplicated, for either side.
        """
        s = 0.05
        reference = create_voxeldata(
            np.zeros((6, 4, 8)),
            dims=("k", "j", "i"),
            voxel_to_world=[[0, s, 0, 0], [s, 0, 0, 0], [0, 0, s, 0], [0, 0, 0, 1]],
        )
        resampled = atlas_ds.atlas.resample_like(reference, np.eye(4))

        vertices, faces = resampled.atlas.get_meshes(997, sides=side)[key]
        np.testing.assert_allclose(vertices, _ROOT_MESH_VERTICES_MM[kept], atol=1e-6)
        np.testing.assert_array_equal(faces, [[0, 1, 2]])

    def test_str_acronym_gives_same_result_as_integer_id(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A region may be named by acronym or NumPy integer instead of id."""
        vertices_id, faces_id = atlas_ds.atlas.get_meshes(997)["root"]
        vertices_str, faces_str = atlas_ds.atlas.get_meshes("root")["root"]
        # numpy integer ids (e.g. straight out of a labels array) are accepted too.
        vertices_np, faces_np = atlas_ds.atlas.get_meshes(np.int64(997))["root"]
        np.testing.assert_array_equal(vertices_id, vertices_str)
        np.testing.assert_array_equal(faces_id, faces_str)
        np.testing.assert_array_equal(vertices_id, vertices_np)
        np.testing.assert_array_equal(faces_id, faces_np)

    def test_region_without_mesh_raises(self, atlas_ds: xr.Dataset) -> None:
        """A region whose structure has no mesh file is rejected."""
        with pytest.raises(ValueError, match="No mesh file"):
            atlas_ds.atlas.get_meshes(20)

    def test_unknown_region_raises(self, atlas_ds: xr.Dataset) -> None:
        """An id missing from the atlas is rejected."""
        with pytest.raises(KeyError):
            atlas_ds.atlas.get_meshes(9999)

    def test_empty_regions_raises(self, atlas_ds: xr.Dataset) -> None:
        """An empty region list is rejected."""
        with pytest.raises(ValueError, match="at least one region"):
            atlas_ds.atlas.get_meshes([])

    def test_batched_regions_match_individual_calls(self, atlas_ds: xr.Dataset) -> None:
        """Regions requested together come back exactly as requested one at a time.

        The batch transforms every region's vertices in one pass and splits the result
        back apart, so differently sized meshes catch a mis-split.
        """
        batched = atlas_ds.atlas.get_meshes([997, 10])

        assert list(batched) == ["root", "ch"]
        for acronym, region in zip(["root", "ch"], [997, 10]):
            expected_vertices, expected_faces = atlas_ds.atlas.get_meshes(region)[
                acronym
            ]
            np.testing.assert_array_equal(batched[acronym][0], expected_vertices)
            np.testing.assert_array_equal(batched[acronym][1], expected_faces)

    def test_per_region_sides_disambiguate_keys(self, atlas_ds: xr.Dataset) -> None:
        """The same region on both sides must not collide on a single dict key."""
        meshes = atlas_ds.atlas.get_meshes([997, 997], sides=["left", "right"])

        assert list(meshes) == ["root_L", "root_R"]
        assert np.all(meshes["root_L"][0][:, 2] >= 0.1)
        assert np.all(meshes["root_R"][0][:, 2] < 0.1)


class TestAncestors:
    """Tests for the accessor's ancestors."""

    @pytest.mark.parametrize(
        ("region", "expected_ids"),
        [(997, []), (10, [997]), (20, [997, 10]), ("gc", [997, 10])],
    )
    def test_ancestors_are_ordered_from_root(
        self, atlas_ds: xr.Dataset, region: int | str, expected_ids: list[int]
    ) -> None:
        """Ancestors run from the root down, excluding the region, by id or acronym."""
        result = atlas_ds.atlas.ancestors(region)
        assert [node.identifier for node in result] == expected_ids

    def test_unknown_region_raises(self, atlas_ds: xr.Dataset) -> None:
        """An id missing from the atlas is rejected."""
        with pytest.raises(KeyError):
            atlas_ds.atlas.ancestors(9999)


class TestIO:
    """Zarr save/load round-trip."""

    def test_save_rejects_non_zarr_suffix(self, atlas_ds: xr.Dataset, tmp_path) -> None:
        """An atlas can only be saved to a `.zarr` path."""
        with pytest.raises(ValueError, match="must end with the '.zarr' suffix"):
            save_atlas(atlas_ds, tmp_path / "atlas.zip")

    def test_load_rejects_non_zarr_suffix(self, tmp_path) -> None:
        """An atlas can only be loaded from a `.zarr` path."""
        with pytest.raises(ValueError, match="must end with the '.zarr' suffix"):
            load_atlas(tmp_path / "atlas")

    def test_load_reports_missing_geometry_for_a_plain_zarr_store(
        self, tmp_path
    ) -> None:
        """A store that never held an atlas is not mistaken for a legacy one."""
        path = tmp_path / "plain.zarr"
        xr.Dataset({"annotation": (("k", "j", "i"), np.zeros((2, 2, 2)))}).to_zarr(path)

        with pytest.raises(ValueError, match="Missing attrs\\['voxel_to_world'\\]"):
            load_atlas(path)

    def test_roundtrip_preserves_fields_bit_for_bit(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """Every atlas map reloads with identical values and dtype."""
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)
        loaded = load_atlas(path)

        for name in ("template", "annotation", "hemispheres"):
            assert loaded[name].dtype == atlas_ds[name].dtype
            np.testing.assert_array_equal(loaded[name].values, atlas_ds[name].values)

    def test_saved_store_is_a_voxeldata_dataset(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """VoxelData alone reads an atlas store, with geometry on every variable."""
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)

        loaded = load_dataset(path)

        expected = atlas_ds["annotation"].vd.voxel_to_world
        for name in ("template", "annotation", "hemispheres"):
            np.testing.assert_array_equal(loaded[name].vd.voxel_to_world, expected)
            np.testing.assert_array_equal(loaded[name].values, atlas_ds[name].values)

    def test_save_does_not_mutate_caller_attrs(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """Stripping cmap/norm on save must not touch the caller's in-memory Dataset."""
        # Give the in-memory annotation a cmap so there is something to strip.
        ds = atlas_ds.copy()
        ds["annotation"].attrs["cmap"] = atlas_ds.atlas.cmap
        save_atlas(ds, tmp_path / "atlas.zarr")
        assert "cmap" in ds["annotation"].attrs

    def test_cmap_norm_rebuilt_on_load(self, atlas_ds: xr.Dataset, tmp_path) -> None:
        """cmap/norm are not stored, but reload giving each region its lookup color."""
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)
        attrs = load_atlas(path)["annotation"].attrs
        np.testing.assert_allclose(attrs["cmap"](attrs["norm"](10)), [1, 0, 0, 1])
        np.testing.assert_allclose(attrs["cmap"](attrs["norm"](20)), [0, 1, 0, 1])

    def test_world_to_base_restored_as_array(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """The affine world_to_base reloads as a numpy array, not a JSON list."""
        transform = np.eye(4)
        transform[2, 3] = 0.02
        path = tmp_path / "atlas.zarr"
        save_atlas(_with_world_to_base_transform(atlas_ds, transform), path)
        loaded = load_atlas(path)
        assert isinstance(loaded.attrs["world_to_base"], np.ndarray)
        np.testing.assert_array_equal(loaded.attrs["world_to_base"], transform)

    def test_atlas_resampled_by_off_grid_field_roundtrips(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """A field on another grid is stored on the atlas grid, without NaN."""
        reference = atlas_ds.atlas.template
        coarse = reference.isel(k=slice(None, None, 2), j=slice(None, None, 2))
        field = _field_on_grid(coarse, np.full((3, *coarse.shape), 0.01))
        resampled = atlas_ds.atlas.resample_like(reference, field)

        path = tmp_path / "atlas.zarr"
        save_atlas(resampled, path)
        loaded = load_atlas(path).attrs["world_to_base"]

        assert not np.isnan(loaded.values).any()
        np.testing.assert_allclose(loaded.values, 0.01)

    def test_off_grid_world_to_base_field_raises_on_save(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        reference = atlas_ds.atlas.template
        coarse = reference.isel(k=slice(None, None, 2))
        field = _field_on_grid(coarse, np.zeros((3, *coarse.shape)))
        ds = _with_world_to_base_transform(atlas_ds, field)

        with pytest.raises(ValueError, match="must lie on the atlas grid"):
            save_atlas(ds, tmp_path / "atlas.zarr")

    def test_resampled_atlas_with_affines_roundtrips(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """A resampled atlas inherits an `affines` dict of arrays; it must round-trip."""
        aff = np.array(
            [[1.0, 0, 0, 0.5], [0, 1, 0, -0.2], [0, 0, 1, 0.3], [0, 0, 0, 1.0]]
        )
        reference = atlas_ds.atlas.template.copy()
        reference = reference.vd.assign_transforms(sform=aff)
        resampled = atlas_ds.atlas.resample_like(reference, np.eye(4))
        assert bool(resampled["template"].vd.transforms)  # guards the scenario.

        path = tmp_path / "atlas.zarr"
        save_atlas(resampled, path)
        loaded = load_atlas(path)
        got = loaded["template"].vd.transforms["sform"]
        assert isinstance(got, np.ndarray)
        np.testing.assert_allclose(got, aff)

    def test_structural_queries_work_post_load(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """The rebuilt structure tree answers searches, ancestors, and masks."""
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)
        loaded = load_atlas(path)

        assert loaded.atlas.search("gc", field="acronym").index.tolist() == [20]
        assert [n.identifier for n in loaded.atlas.ancestors(20)] == [997, 10]
        # get_masks post-load must match the pre-save result.
        np.testing.assert_array_equal(
            loaded.atlas.get_masks(10).values, atlas_ds.atlas.get_masks(10).values
        )

    def test_meshes_bundled_into_store(
        self, atlas_ds: xr.Dataset, obj_path: Path, tmp_path
    ) -> None:
        """The region mesh files are copied under the store's meshes/ subdirectory.

        The bundled layout mirrors the source path's trailing components (up to 6, as
        BrainGlobe's own S3-key derivation uses), not a bare basename, so bundling
        meshes from different atlases into the same store can't collide.
        """
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)
        assert (path / "meshes" / _mesh_bundle_tail(obj_path)).is_file()

    def test_loaded_mesh_filename_points_into_store(
        self, atlas_ds: xr.Dataset, obj_path: Path, tmp_path
    ) -> None:
        """Loaded structures read bundled meshes from the store; others stay `None`."""
        path = tmp_path / "atlas.zarr"
        save_atlas(atlas_ds, path)
        loaded = load_atlas(path)
        structures = loaded.attrs["structures"]
        assert structures[997]["mesh_filename"] == path / "meshes" / _mesh_bundle_tail(
            obj_path
        )
        assert structures[20]["mesh_filename"] is None

    def test_get_mesh_reads_bundle_when_source_is_gone(
        self, atlas_ds: xr.Dataset, structure_list: list[dict], obj_path, tmp_path
    ) -> None:
        """A loaded atlas renders meshes from the bundle, without the original source."""
        # Point a copy of the atlas at a throwaway mesh we are free to delete.
        source = tmp_path / "src_997"
        source.write_bytes(obj_path.read_bytes())
        ds = _with_root_mesh_filename(atlas_ds, structure_list, str(source))

        path = tmp_path / "atlas.zarr"
        save_atlas(ds, path)
        source.unlink()  # the BrainGlobe cache / original mesh is now unavailable.

        loaded = load_atlas(path)
        vertices, faces = loaded.atlas.get_meshes(997)["root"]
        # Draco is lossy, so the round-tripped mesh is only close, not bit-exact.
        np.testing.assert_allclose(vertices, _ROOT_MESH_VERTICES_MM, atol=1e-4)
        np.testing.assert_array_equal(faces, [[0, 1, 2], [3, 4, 5]])

    def test_undownloaded_mesh_rebased_for_lazy_download(
        self, atlas_ds: xr.Dataset, structure_list: list[dict], tmp_path
    ) -> None:
        """A mesh never downloaded before save is not bundled, but stays fetchable.

        BrainGlobe fetches meshes lazily; a region whose mesh was never accessed has no
        file to bundle. save_atlas keeps only the trailing path components BrainGlobe
        needs to derive the S3 key, and load_atlas re-points mesh_filename under the
        store's meshes/ subdirectory (same as a bundled mesh) so get_meshes can still
        trigger a lazy download straight into the store, on any machine.
        """
        never_downloaded = tmp_path / "never_downloaded" / "997"
        ds = _with_root_mesh_filename(atlas_ds, structure_list, str(never_downloaded))

        path = tmp_path / "atlas.zarr"
        save_atlas(ds, path)
        expected = path / "meshes" / _mesh_bundle_tail(never_downloaded)
        assert not expected.exists()

        loaded = load_atlas(path)
        assert loaded.attrs["structures"][997]["mesh_filename"] == expected

    def test_get_mesh_wraps_brainglobe_error(
        self, atlas_ds: xr.Dataset, structure_list: list[dict], tmp_path
    ) -> None:
        """A mesh that cannot be found locally or remotely raises a friendly RuntimeError."""
        ds = _with_root_mesh_filename(
            atlas_ds, structure_list, tmp_path / "missing" / "997"
        )

        with pytest.raises(RuntimeError, match="save_atlas"):
            ds.atlas.get_meshes(997)


class TestNonlinearMesh:
    """Nonlinear (displacement-field / B-spline) mesh resampling on the accessor.

    A displacement field's component `i` displaces along DataArray axis `dims[i]` in
    `(z, y, x)` order; mesh vertex columns are likewise `(z, y, x)`. A `+δ` pull on a
    component warps the matching mesh column by `-δ` (the mesh transform is inverted on
    apply). This axis-order convention is load-bearing (it was a real z/x-swap bug).
    """

    def test_field_warps_mesh_x_column(self, atlas_ds: xr.Dataset) -> None:
        """A uniform +0.01 pull on component 2 (x) shifts only the mesh x-column by -0.01."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01  # component 2 == x
        ds = _with_world_to_base_transform(atlas_ds, _field_on_grid(reference, data))

        warped, _ = ds.atlas.get_meshes(997)["root"]
        base, _ = atlas_ds.atlas.get_meshes(997)["root"]
        expected = base.copy()
        expected[:, 2] -= 0.01
        np.testing.assert_allclose(warped, expected, atol=1e-6)

    def test_field_drops_vertices_warped_outside_grid(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """Vertices a nonlinear warp pushes outside the template grid are dropped."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.5  # inverts to a -0.5 shift, pushing every vertex off the grid
        ds = _with_world_to_base_transform(atlas_ds, _field_on_grid(reference, data))

        vertices, faces = ds.atlas.get_meshes(997)["root"]
        assert vertices.shape == (0, 3)
        assert faces.shape == (0, 3)

    def test_bspline_transform_samples_field(
        self, atlas_ds: xr.Dataset, monkeypatch
    ) -> None:
        """A B-spline mesh transform is sampled to a dense field before warping."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01
        field = _field_on_grid(reference, data)
        monkeypatch.setattr(
            "confusius.atlas._world_to_base_transform.sample_displacement_field_like",
            lambda transform, ref: field,
        )
        bspline = xr.zeros_like(field).assign_attrs(type="bspline_transform", order=3)
        ds = _with_world_to_base_transform(atlas_ds, bspline)

        warped, _ = ds.atlas.get_meshes(997)["root"]
        base, _ = atlas_ds.atlas.get_meshes(997)["root"]
        expected = base.copy()
        expected[:, 2] -= 0.01
        np.testing.assert_allclose(warped, expected, atol=1e-6)

    def test_resample_like_field_stores_transform_as_dataarray_attr(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A field resample keeps the field itself in attrs and stays a valid atlas."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01
        field = _field_on_grid(reference, data)
        resampled = atlas_ds.atlas.resample_like(reference, field)
        assert "world_to_base" not in resampled.data_vars
        np.testing.assert_allclose(resampled.attrs["world_to_base"].values, data)
        validate_atlas(resampled)

    def test_resample_like_affine_shifts_mesh(self, atlas_ds: xr.Dataset) -> None:
        """An affine pull translation warps the mesh by its inverse."""
        transform = np.eye(4)
        transform[2, 3] = 0.02  # +0.02 pull on x → mesh x shifted by -0.02
        resampled = atlas_ds.atlas.resample_like(atlas_ds.atlas.template, transform)

        warped, _ = resampled.atlas.get_meshes(997)["root"]
        base, _ = atlas_ds.atlas.get_meshes(997)["root"]
        expected = base.copy()
        expected[:, 2] -= 0.02
        np.testing.assert_allclose(warped, expected, atol=1e-5)

    def test_resample_like_ignores_reference_time_dimension(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A `reference` with a `time` dim still resamples, using only its spatial grid."""
        reference = atlas_ds.atlas.template
        with_time = create_voxeldata(
            reference.data[np.newaxis],
            dims=["time", "k", "j", "i"],
            time=[0.0],
            dt=1.0,
            voxel_to_world=reference.vd.voxel_to_world,
        )
        resampled = atlas_ds.atlas.resample_like(with_time, np.eye(4))
        expected = atlas_ds.atlas.resample_like(reference, np.eye(4))

        assert "time" not in resampled["template"].dims
        xr.testing.assert_allclose(resampled["template"], expected["template"])

    def test_nonlinear_atlas_roundtrips_through_zarr(
        self, atlas_ds: xr.Dataset, tmp_path
    ) -> None:
        """The displacement-field transform serializes and get_meshes still works."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01
        resampled = atlas_ds.atlas.resample_like(
            reference, _field_on_grid(reference, data)
        )

        path = tmp_path / "atlas.zarr"
        save_atlas(resampled, path)
        loaded = load_atlas(path)

        assert isinstance(loaded.attrs["world_to_base"], xr.DataArray)
        assert "world_to_base" not in loaded.data_vars
        np.testing.assert_allclose(
            loaded.atlas.get_meshes(997)["root"][0],
            resampled.atlas.get_meshes(997)["root"][0],
            atol=1e-6,
        )

    def test_resample_matches_resample_like(self, atlas_ds: xr.Dataset) -> None:
        """Grid-spec resample equals resample_like on an equivalent reference."""
        reference = atlas_ds.atlas.template
        by_like = atlas_ds.atlas.resample_like(reference, np.eye(4))
        by_grid = atlas_ds.atlas.resample(
            np.eye(4),
            output_sizes=reference.sizes,
            output_spacing=reference.vd.spacing,
            output_origin=reference.vd.origin,
            output_direction=reference.vd.direction,
        )
        for var in ["template", "annotation", "hemispheres"]:
            np.testing.assert_array_equal(by_like[var].values, by_grid[var].values)

    def test_resample_preserves_output_direction(self, atlas_ds: xr.Dataset) -> None:
        """The explicit-grid API forwards its output direction to every atlas map."""
        direction = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
        result = atlas_ds.atlas.resample(
            np.eye(4),
            output_sizes=atlas_ds.atlas.template.sizes,
            output_spacing=atlas_ds.atlas.template.vd.spacing,
            output_origin=atlas_ds.atlas.template.vd.origin,
            output_direction=direction,
        )

        for name in ["template", "annotation", "hemispheres"]:
            np.testing.assert_allclose(result[name].vd.direction, direction)


class TestTransformComposition:
    """Composing world_to_base pull transforms across successive resamples.

    resample_like composes the atlas's stored pull transform with the new one, so a chain
    of resamples must agree with a single resample by the composed transform. These cover
    the affine·affine, identity, and affine·nonlinear composition paths, plus the
    initialization-seeded field inversion get_meshes uses.
    """

    def test_composed_affine_resamples_match_single_step(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """Two affine resamples compose to the matrix product and the same mesh."""
        reference = atlas_ds.atlas.template
        a = np.eye(4)
        a[2, 3] = 0.02
        b = np.eye(4)
        b[2, 3] = 0.03
        two_step = atlas_ds.atlas.resample_like(reference, a).atlas.resample_like(
            reference, b
        )
        one_step = atlas_ds.atlas.resample_like(reference, a @ b)

        np.testing.assert_allclose(two_step.attrs["world_to_base"], a @ b)
        np.testing.assert_allclose(
            two_step.atlas.get_meshes(997)["root"][0],
            one_step.atlas.get_meshes(997)["root"][0],
            atol=1e-6,
        )

    def test_identity_resample_preserves_existing_transform(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """Resampling an already-transformed atlas by identity leaves the transform intact."""
        reference = atlas_ds.atlas.template
        a = np.eye(4)
        a[2, 3] = 0.02
        once = atlas_ds.atlas.resample_like(reference, a)
        twice = once.atlas.resample_like(reference, np.eye(4))

        np.testing.assert_allclose(twice.attrs["world_to_base"], a)

    def test_affine_then_zero_field_matches_the_affine_mesh(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """An affine followed by a zero field composes to a field giving the affine's mesh."""
        reference = atlas_ds.atlas.template
        a = np.eye(4)
        a[2, 3] = 0.02
        zero_field = _field_on_grid(reference, np.zeros((3, *reference.shape)))

        composed = atlas_ds.atlas.resample_like(reference, a).atlas.resample_like(
            reference, zero_field
        )
        affine_only = atlas_ds.atlas.resample_like(reference, a)

        # A zero field is the identity, so the affine·field composition is stored as a
        # dense displacement field but must warp the mesh exactly like the affine alone.
        assert isinstance(composed.attrs["world_to_base"], xr.DataArray)
        np.testing.assert_allclose(
            composed.atlas.get_meshes(997)["root"][0],
            affine_only.atlas.get_meshes(997)["root"][0],
            atol=1e-5,
        )

    def test_get_mesh_seeds_field_inversion_with_bspline_initialization(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A bspline_initialization affine seeds the field inversion get_meshes runs."""
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01
        field = _field_on_grid(reference, data)
        init = np.eye(4)
        init[2, 3] = 0.01  # its inverse seeds the iteration near the true pre-image
        field = field.vd.assign_transforms(bspline_initialization=init)
        ds = _with_world_to_base_transform(atlas_ds, field)

        warped, _ = ds.atlas.get_meshes(997)["root"]
        base, _ = atlas_ds.atlas.get_meshes(997)["root"]
        expected = base.copy()
        expected[:, 2] -= 0.01
        np.testing.assert_allclose(warped, expected, atol=1e-6)

    def test_compose_stored_bspline_transform_samples_field(
        self, atlas_ds: xr.Dataset, monkeypatch
    ) -> None:
        """Composing a new affine onto a stored bspline transform samples it.

        Unlike `test_bspline_transform_samples_field` (which sets the bspline
        transform directly, only exercising `_apply_world_to_base_transform`'s own
        bspline branch at `get_meshes` time), resampling an atlas whose *stored*
        transform is a bspline_transform by a genuinely new (non-identity) affine
        routes through `_compose_world_to_base_transforms` -> `_transform_points`,
        which has its own equivalent bspline branch for the old transform side.
        """
        reference = atlas_ds.atlas.template
        data = np.zeros((3, *reference.shape))
        data[2] = 0.01
        field = _field_on_grid(reference, data)
        monkeypatch.setattr(
            "confusius.atlas._world_to_base_transform.sample_displacement_field_like",
            lambda transform, ref: field,
        )
        bspline = xr.zeros_like(field).assign_attrs(type="bspline_transform", order=3)
        ds = _with_world_to_base_transform(atlas_ds, bspline)
        affine = np.eye(4)
        affine[2, 3] = 0.02

        composed = ds.atlas.resample_like(reference, affine)

        # The sampled 0.01 pull and the new 0.02 pull add up along x.
        assert isinstance(composed.attrs["world_to_base"], xr.DataArray)
        warped, _ = composed.atlas.get_meshes(997)["root"]
        expected = _ROOT_MESH_VERTICES_MM.copy()
        expected[:, 2] -= 0.03
        np.testing.assert_allclose(warped, expected, atol=1e-5)

    def test_compose_rejects_wrong_shape_stored_affine(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A malformed stored world_to_base affine (e.g. from a foreign/corrupted
        Zarr store, never passed through `resample_like`'s own validation) is
        rejected at composition time rather than propagated silently."""
        ds = _with_world_to_base_transform(atlas_ds, np.eye(3))
        reference = atlas_ds.atlas.template
        # A DataArray new_transform (not an ndarray) forces the full point-based
        # composition path, which is what actually validates the old transform's
        # shape; an all-ndarray composition would instead crash on `@` itself.
        new_transform = _field_on_grid(reference, np.zeros((3, *reference.shape)))

        with pytest.raises(ValueError, match="shape \\(4, 4\\)"):
            ds.atlas.resample_like(reference, new_transform)

    def test_compose_rejects_stored_field_without_voxel_to_world_index(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A stored displacement field with no voxel-to-world index is rejected.

        `_interpolate_displacement_field` requires a real index to derive its
        world-space sampling grid; a plain, non-indexed field DataArray (e.g. from
        a foreign/corrupted store) must raise clearly instead of failing deep in
        `.vd.spacing`/`.vd.origin`.
        """
        reference = atlas_ds.atlas.template
        bad_field = xr.DataArray(
            np.zeros((3, *reference.shape)),
            dims=["component", *reference.dims],
            attrs={"type": "displacement_field_transform"},
        )
        ds = _with_world_to_base_transform(atlas_ds, bad_field)
        new_transform = _field_on_grid(reference, np.zeros((3, *reference.shape)))

        with pytest.raises(ValueError, match="voxel-to-world index"):
            ds.atlas.resample_like(reference, new_transform)

    def test_compose_rejects_unsupported_stored_transform_type_attr(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """A malformed stored DataArray transform (bad attrs['type']) is rejected
        at composition time rather than propagated silently."""
        reference = atlas_ds.atlas.template
        bad = xr.DataArray(
            np.zeros((3, *reference.shape)),
            dims=["comp", *reference.dims],
            attrs={"type": "not_a_real_transform_type"},
        )
        ds = _with_world_to_base_transform(atlas_ds, bad)
        affine = np.eye(4)
        affine[2, 3] = 0.02  # non-identity: composition can't short-circuit on it.

        with pytest.raises(ValueError, match="attrs\\['type'\\]"):
            ds.atlas.resample_like(reference, affine)


class TestGroupbyIntegration:
    """The aligned annotation coordinate plugs into flox groupby."""

    def test_groupby_annotation_mean_matches_naive_loop(
        self, atlas_ds: xr.Dataset
    ) -> None:
        """Grouping data by the annotation array averages each region's voxels."""
        rng = np.random.default_rng(0)
        data = atlas_ds.atlas.annotation.copy(
            data=rng.standard_normal(atlas_ds.atlas.annotation.shape).astype(np.float32)
        )
        grouped = data.groupby(atlas_ds.atlas.annotation.rename("annotation")).mean()

        ann = atlas_ds.atlas.annotation.values
        for label in np.unique(ann):
            expected = data.values[ann == label].mean()
            np.testing.assert_allclose(
                grouped.sel(annotation=label).item(), expected, rtol=1e-6
            )


class TestStandaloneOperations:
    """The module-level atlas helpers take a Dataset and validate it."""

    def test_standalone_helpers_match_accessor(self, atlas_ds: xr.Dataset) -> None:
        """Standalone helpers return the same outputs as the accessor on a valid atlas."""
        assert cf.atlas.search_atlas(
            atlas_ds, "gc", field="acronym"
        ).index.tolist() == [20]
        np.testing.assert_array_equal(
            cf.atlas.get_atlas_masks(atlas_ds, 10).values,
            atlas_ds.atlas.get_masks(10).values,
        )

        vertices, faces = cf.atlas.get_atlas_meshes(atlas_ds, 997)["root"]
        acc_vertices, acc_faces = atlas_ds.atlas.get_meshes(997)["root"]
        np.testing.assert_array_equal(vertices, acc_vertices)
        np.testing.assert_array_equal(faces, acc_faces)
        assert len(faces) == 2  # the fixture mesh has two triangles.

    def test_functions_validate_input(self, atlas_ds: xr.Dataset) -> None:
        """A Dataset missing a required variable is rejected before any work."""
        not_atlas = atlas_ds.drop_vars("hemispheres")
        with pytest.raises(ValueError, match="hemispheres"):
            cf.atlas.get_atlas_meshes(not_atlas, 997)
        with pytest.raises(ValueError, match="hemispheres"):
            cf.atlas.get_atlas_masks(not_atlas, 10)
        with pytest.raises(ValueError, match="hemispheres"):
            cf.atlas.search_atlas(not_atlas, "gc")
