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
FRAME = np.diag([2.0, 2.0, 2.0, 1.0])


def downgrade(path: Path, geometry_owner: str | None, frame_owner: str) -> None:
    """Rewrite a freshly saved store into the metadata layout used before VoxelData.

    Parameters
    ----------
    path : pathlib.Path
        Store to rewrite.
    geometry_owner : str, optional
        Array holding the affine attributes. If not provided, the root group.
    frame_owner : str
        Array receiving the legacy `attrs["affines"]` frames.
    """
    root = zarr.open_group(path, mode="r+", use_consolidated=False)
    owner = root if geometry_owner is None else root[geometry_owner]
    attrs = owner.attrs.asdict()
    del attrs["voxel_to_world_named_affines"], attrs["voxel_to_world_geometry_dims"]
    owner.attrs.put(attrs)
    root[frame_owner].attrs["affines"] = {"world_to_lab": FRAME.tolist()}
    with warnings.catch_warnings():
        # An atlas store also holds a mesh folder that is not a Zarr node.
        warnings.simplefilter("ignore", ZarrUserWarning)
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


def test_recording_frames_are_restored(tmp_path, monkeypatch, sample_voxeldata_3d):
    """A legacy recording loads without frames until migrated; migrating twice is safe."""
    path = tmp_path / "recording.zarr"
    save(sample_voxeldata_3d.rename("pwd"), path)
    downgrade(path, "pwd", "pwd")
    with pytest.warns(UserWarning, match="legacy attrs\\['affines'\\]"):
        assert load(path).vd.affines == {}

    migrate(path, monkeypatch)
    migrate(path, monkeypatch)

    loaded = load(path)
    assert loaded.vd.geometry_dims == ()
    np.testing.assert_array_equal(loaded.vd.affines["world_to_lab"], FRAME)
    np.testing.assert_array_equal(
        loaded.vd.voxel_to_world, sample_voxeldata_3d.vd.voxel_to_world
    )
    np.testing.assert_array_equal(loaded.values, sample_voxeldata_3d.values)


def test_per_pose_recording_loads_after_migration(
    tmp_path, monkeypatch, sample_voxeldata_3dt_pose
):
    """A legacy per-pose recording cannot load until its affine stack is named."""
    path = tmp_path / "poses.zarr"
    save(sample_voxeldata_3dt_pose.rename("pwd"), path)
    downgrade(path, "pwd", "pwd")
    with pytest.raises(ValueError, match="geometry_dims"):
        load(path)

    migrate(path, monkeypatch)

    loaded = load(path)
    assert loaded.vd.geometry_dims == ("pose",)
    np.testing.assert_array_equal(loaded.vd.affines["world_to_lab"], FRAME)
    np.testing.assert_array_equal(
        loaded.vd.voxel_to_world, sample_voxeldata_3dt_pose.vd.voxel_to_world
    )


def test_atlas_frames_are_restored(tmp_path, monkeypatch, atlas_ds):
    """Legacy atlases keep frames on their variables; migration moves them."""
    path = tmp_path / "atlas.zarr"
    save_atlas(atlas_ds, path)
    downgrade(path, None, "annotation")
    with pytest.warns(UserWarning, match="legacy attrs\\['affines'\\]"):
        assert load_atlas(path)["annotation"].vd.affines == {}

    migrate(path, monkeypatch)

    loaded = load_atlas(path)
    assert "affines" not in loaded["annotation"].attrs
    for name in ("annotation", "template"):
        np.testing.assert_array_equal(loaded[name].vd.affines["world_to_lab"], FRAME)
    np.testing.assert_array_equal(
        loaded["annotation"].values, atlas_ds["annotation"].values
    )
