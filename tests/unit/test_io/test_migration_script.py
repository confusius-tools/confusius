"""The Zarr migration script shared with users upgrades legacy stores in place."""

import runpy
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import zarr
from zarr.errors import ZarrUserWarning

from confusius.io import load_atlas, save_atlas
from confusius.io.loadsave import load, save

SCRIPT = Path(__file__).parents[3] / "docs" / "downloads" / "migrate_voxeldata_zarr.py"
"""Migration script linked from the changelog for users to download."""

LAB = np.diag([2.0, 2.0, 2.0, 1.0])
"""Space transform written in the legacy `attrs["affines"]` layout."""


def downgrade(path: Path, transform_owner: str, *, atlas: bool = False) -> None:
    """Rewrite a freshly saved store into the metadata layout used before VoxelData.

    Parameters
    ----------
    path : pathlib.Path
        Store to rewrite.
    transform_owner : str
        Array receiving the legacy `attrs["affines"]` space transforms.
    atlas : bool, default: False
        Whether to move the affine and its units from the variables to the store,
        where atlases kept them.
    """
    with warnings.catch_warnings():
        # An atlas store also holds a mesh folder that is not a Zarr node.
        warnings.simplefilter("ignore", ZarrUserWarning)
        root = zarr.open_group(path, mode="r+", use_consolidated=False)
        for _, array in root.arrays():
            attrs = array.attrs.asdict()
            if "voxel_to_world" not in attrs:
                continue
            del attrs["voxel_to_world_named_transforms"]
            del attrs["voxel_to_world_geometry_dims"]
            if atlas:
                root.attrs["voxel_to_world"] = attrs.pop("voxel_to_world")
                root.attrs["voxel_to_world_units"] = attrs.pop("voxel_to_world_units")
            array.attrs.put(attrs)
        root[transform_owner].attrs["affines"] = {"world_to_lab": LAB.tolist()}
        zarr.consolidate_metadata(path)


def migrate(path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the migration script on a store, as a user would.

    Parameters
    ----------
    path : pathlib.Path
        Store to migrate.
    monkeypatch : pytest.MonkeyPatch
        Fixture used to pass the store as the script's argument.
    """
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), str(path)])
    runpy.run_path(str(SCRIPT), run_name="__main__")


def test_recording_transforms_are_restored(
    tmp_path, monkeypatch, capsys, sample_voxeldata_3d
):
    """A legacy recording loads with a warning until migrated; migrating twice is safe."""
    path = tmp_path / "recording.zarr"
    save(sample_voxeldata_3d.rename("pwd"), path)
    downgrade(path, "pwd")
    with pytest.warns(FutureWarning, match="migration script"):
        np.testing.assert_array_equal(load(path).vd.transforms["lab"], LAB)

    migrate(path, monkeypatch)
    assert capsys.readouterr().out == f"Migrated pwd in {path}.\n"
    with pytest.raises(SystemExit) as exit_info:
        migrate(path, monkeypatch)
    assert not exit_info.value.code
    assert capsys.readouterr().out == f"Nothing to migrate in {path}.\n"

    loaded = load(path)
    assert loaded.vd.geometry_dims == ()
    np.testing.assert_array_equal(loaded.vd.transforms["lab"], LAB)
    np.testing.assert_array_equal(
        loaded.vd.voxel_to_world, sample_voxeldata_3d.vd.voxel_to_world
    )
    np.testing.assert_array_equal(loaded.values, sample_voxeldata_3d.values)


def test_migration_keeps_both_names_of_colliding_transforms(
    tmp_path, monkeypatch, sample_voxeldata_3d
):
    """A former name whose new name is already taken is kept, not overwritten."""
    path = tmp_path / "recording.zarr"
    save(sample_voxeldata_3d.rename("pwd"), path)
    downgrade(path, "pwd")
    root = zarr.open_group(path, mode="r+", use_consolidated=False)
    root["pwd"].attrs["affines"] = {
        "world_to_lab": LAB.tolist(),
        "lab": np.eye(4).tolist(),
    }
    zarr.consolidate_metadata(path)

    migrate(path, monkeypatch)

    transforms = load(path).vd.transforms
    np.testing.assert_array_equal(transforms["world_to_lab"], LAB)
    np.testing.assert_array_equal(transforms["lab"], np.eye(4))


def test_per_pose_recording_loads_after_migration(
    tmp_path, monkeypatch, sample_voxeldata_3dt_pose
):
    """A legacy per-pose recording cannot load until its affine stack is named."""
    path = tmp_path / "poses.zarr"
    save(sample_voxeldata_3dt_pose.rename("pwd"), path)
    downgrade(path, "pwd")
    with pytest.raises(ValueError, match="geometry_dims"):
        load(path)

    migrate(path, monkeypatch)

    loaded = load(path)
    assert loaded.vd.geometry_dims == ("pose",)
    np.testing.assert_array_equal(loaded.vd.transforms["lab"], LAB)
    np.testing.assert_array_equal(
        loaded.vd.voxel_to_world, sample_voxeldata_3dt_pose.vd.voxel_to_world
    )


def test_atlas_transforms_are_restored(tmp_path, monkeypatch, atlas_ds):
    """A legacy atlas, with its affine on the store, cannot load until migrated."""
    path = tmp_path / "atlas.zarr"
    save_atlas(atlas_ds, path)
    downgrade(path, "annotation", atlas=True)
    with pytest.raises(ValueError, match="migration script"):
        load_atlas(path)

    migrate(path, monkeypatch)
    with pytest.raises(SystemExit):
        migrate(path, monkeypatch)

    loaded = load_atlas(path)
    assert "affines" not in loaded["annotation"].attrs
    for name in ("annotation", "template"):
        np.testing.assert_array_equal(loaded[name].vd.transforms["lab"], LAB)
    np.testing.assert_array_equal(
        loaded["annotation"].values, atlas_ds["annotation"].values
    )


def test_missing_store_argument_prints_usage(monkeypatch):
    """Running the script without a store exits with its usage line."""
    monkeypatch.setattr(sys, "argv", [str(SCRIPT)])
    with pytest.raises(SystemExit, match="Usage: python migrate_voxeldata_zarr.py"):
        runpy.run_path(str(SCRIPT), run_name="__main__")
