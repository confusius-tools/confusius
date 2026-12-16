"""Unit tests for confusius.multipose.stack_poses."""

import numpy as np
import pytest
import xarray as xr

from confusius.multipose import stack_poses
from confusius.xarray import create_voxeldata


def _make_pose(affine: np.ndarray, *, time: np.ndarray | None = None) -> xr.DataArray:
    """Build one single-pose VoxelData DataArray."""
    shape = (2, 3, 4) if time is None else (len(time), 2, 3, 4)
    dims = ("k", "j", "i") if time is None else ("time", "k", "j", "i")
    return create_voxeldata(
        np.zeros(shape),
        dims=dims,
        time=time,
        voxel_to_world=affine,
    )


class TestStackPoses:
    """Tests for stack_poses."""

    def test_stacks_geometry_and_data(self):
        """Each pose's affine and data are preserved as one entry of the stack."""
        rng = np.random.default_rng(0)
        affines = [
            np.eye(4),
            np.array(
                [
                    [1.0, 0.0, 0.0, 100.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        ]
        poses = []
        for affine in affines:
            da = _make_pose(affine)
            da.values[:] = rng.random(da.shape)
            poses.append(da)

        result = stack_poses(poses)

        assert result.dims == ("pose", "k", "j", "i")
        assert result.vd.geometry_dims == ("pose",)
        np.testing.assert_array_equal(result.coords["pose"].values, [0, 1])
        np.testing.assert_allclose(result.vd.voxel_to_world, np.stack(affines))
        for i, da in enumerate(poses):
            np.testing.assert_array_equal(result.isel(pose=i).values, da.values)

    @pytest.mark.parametrize("labels", [[2, 0], ["anterior", "posterior"]])
    def test_pose_labels_keep_acquisition_order(self, labels):
        """Labels of any type or order name the poses without reordering them."""
        shifted = np.eye(4)
        shifted[0, 3] = 1.0
        poses = [_make_pose(np.eye(4)), _make_pose(shifted)]

        result = stack_poses(poses, pose=labels)

        assert list(result.coords["pose"].values) == labels
        np.testing.assert_array_equal(
            result.sel(pose=labels[1]).vd.voxel_to_world, shifted
        )

    @pytest.mark.parametrize("labels", [[1, 1], [0.0, np.nan]])
    def test_duplicate_or_non_finite_pose_labels_raise(self, labels):
        """Labels that cannot identify a pose are rejected before stacking."""
        poses = [_make_pose(np.eye(4)), _make_pose(np.eye(4))]
        with pytest.raises(ValueError, match="unique and finite"):
            stack_poses(poses, pose=labels)

    def test_shared_time_stays_one_dimensional(self):
        """Identical per-pose time values keep `time` as a plain 1D coordinate."""
        time = np.arange(5) * 2.4
        poses = [
            _make_pose(np.eye(4), time=time),
            _make_pose(np.eye(4), time=time),
        ]

        result = stack_poses(poses)

        assert result.coords["time"].dims == ("time",)
        assert "time" in result.xindexes
        np.testing.assert_allclose(result.coords["time"].values, time)

    def test_differing_time_becomes_pose_dependent(self):
        """Per-pose time differences produce an unindexed (time, pose) `time`."""
        time0 = np.arange(5) * 2.4
        time1 = time0 + 0.6
        poses = [
            _make_pose(np.eye(4), time=time0),
            _make_pose(
                np.array(
                    [
                        [1.0, 0.0, 0.0, 100.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ),
                time=time1,
            ),
        ]

        result = stack_poses(poses)

        assert result.dims == ("pose", "time", "k", "j", "i")
        assert result.coords["time"].dims == ("time", "pose")
        assert "time" not in result.xindexes
        np.testing.assert_allclose(result.coords["time"].isel(pose=0).values, time0)
        np.testing.assert_allclose(result.coords["time"].isel(pose=1).values, time1)

    def test_empty_poses_raises(self):
        """An empty poses sequence raises ValueError."""
        with pytest.raises(ValueError, match="at least one"):
            stack_poses([])

    def test_mixed_world_units_raise(self):
        """Poses in different world units are rejected with the conversion to use."""
        poses = [
            _make_pose(np.eye(4)),
            _make_pose(np.eye(4)).vd.convert_world_units("um"),
        ]
        with pytest.raises(ValueError, match="convert_world_units"):
            stack_poses(poses)

    def test_pose_label_length_mismatch_raises(self):
        """A mismatched pose label count raises ValueError."""
        poses = [_make_pose(np.eye(4)), _make_pose(np.eye(4))]
        with pytest.raises(ValueError, match="one label per entry"):
            stack_poses(poses, pose=[0])

    def test_mismatched_time_length_raises(self):
        """Poses with different time lengths raise ValueError."""
        poses = [
            _make_pose(np.eye(4), time=np.arange(5) * 2.4),
            _make_pose(np.eye(4), time=np.arange(3) * 2.4),
        ]
        with pytest.raises(ValueError, match="same 'time' length"):
            stack_poses(poses)

    def test_rejects_pose_already_present(self):
        """A pose already carrying a `pose` dimension raises via allow_pose=False."""
        already_stacked = stack_poses([_make_pose(np.eye(4)), _make_pose(np.eye(4))])
        with pytest.raises(ValueError, match="pose"):
            stack_poses([already_stacked])

    @pytest.mark.parametrize(
        "transform_names", [("lab", None), (None, "lab"), ("lab", "atlas")]
    )
    def test_mismatched_transform_names_raise(self, transform_names):
        """Stacking rejects missing or differently named reference spaces."""
        poses = [_make_pose(np.eye(4)), _make_pose(np.eye(4))]
        for position, name in enumerate(transform_names):
            if name is not None:
                poses[position] = poses[position].vd.assign_transforms(
                    {name: np.eye(4)}
                )

        with pytest.raises(ValueError, match="same space transforms"):
            stack_poses(poses)

    def test_distinct_transforms_become_one_per_pose(self):
        """Poses with different transforms of one space keep each its own."""
        shifted = np.eye(4)
        shifted[0, 3] = 5.0
        poses = [
            _make_pose(np.eye(4)).vd.assign_transforms({"lab": np.eye(4)}),
            _make_pose(np.eye(4)).vd.assign_transforms({"lab": shifted}),
        ]

        stacked = stack_poses(poses)

        np.testing.assert_array_equal(
            stacked.vd.transforms["lab"], np.stack([np.eye(4), shifted])
        )

    def test_transforms_equal_up_to_single_precision_are_shared(self):
        """Transforms reloaded from single-precision NIfTI files stay one per stack."""
        tilt = np.eye(4)
        tilt[1:3, 1:3] = [[0.94, -0.34], [0.34, 0.94]]
        noisy = tilt.copy()
        noisy[0, 1] += 4e-8
        poses = [
            _make_pose(np.eye(4)).vd.assign_transforms({"qform": tilt}),
            _make_pose(np.eye(4)).vd.assign_transforms({"qform": noisy}),
        ]

        stacked = stack_poses(poses)

        assert stacked.vd.transforms["qform"].shape == (4, 4)
