"""Unit tests for motion parameter estimation functions."""

from typing import Any, cast

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial.transform import Rotation

from confusius import create_voxeldata
from confusius.registration.motion import (
    compute_framewise_displacement,
    create_motion_dataframe,
    extract_motion_parameters,
)

MOTION_COLUMNS = [
    "rot_x",
    "rot_y",
    "rot_z",
    "trans_x",
    "trans_y",
    "trans_z",
    "mean_fd",
    "max_fd",
    "rms_fd",
]
"""Columns of `create_motion_dataframe`, in order."""


def _translation_affine_3d(tz, ty, tx):
    """Return a (4, 4) translation affine along world `(z, y, x)`."""
    A = np.eye(4)
    A[:3, 3] = [tz, ty, tx]
    return A


def _rotation_affine_3d_first_axis(angle):
    """Return a (4, 4) rotation affine around the first world axis, `z`."""
    A = np.eye(4)
    c = np.cos(angle)
    s = np.sin(angle)
    A[:3, :3] = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, c, -s],
            [0.0, s, c],
        ]
    )
    return A


class TestExtractMotionParameters:
    """Tests for extract_motion_parameters function."""

    @pytest.mark.parametrize(
        ("affines", "error", "match"),
        [
            ([], ValueError, "at least one"),
            (np.empty((0, 4, 4)), ValueError, "at least one"),
            ([np.eye(4).tolist()], TypeError, "numpy.ndarray"),
            ([np.zeros((3, 4))], ValueError, "square 2D array"),
            ([np.eye(3)], ValueError, r"shape \(4, 4\)"),
        ],
        ids=["empty_list", "empty_array", "nested_list", "non_square", "2d_affine"],
    )
    def test_rejects_invalid_affines(self, affines, error, match):
        """Only a non-empty sequence of (4, 4) numpy affines is accepted."""
        with pytest.raises(error, match=match):
            extract_motion_parameters(cast(Any, affines))

    def test_returns_one_row_per_affine(self):
        """Stacked affines give one `(r0, r1, r2, t0, t1, t2)` row each."""
        affines = [np.eye(4), _translation_affine_3d(2.0, 3.0, 4.0)]
        params = extract_motion_parameters(affines)

        assert_allclose(params, [[0.0] * 6, [0.0, 0.0, 0.0, 2.0, 3.0, 4.0]], atol=1e-12)

    def test_rotation_angles_match_voxeldata_rotate_convention(self):
        """Angles recovered from a `.vd.rotate` affine equal the angles applied."""
        angles = np.deg2rad([30.0, 20.0, 10.0])
        volume = create_voxeldata(
            np.zeros((2, 3, 4)), dims=("k", "j", "i"), voxel_to_world=np.eye(4)
        )
        rotated = volume.vd.rotate(angles, "zyx", degrees=False, center=(0, 0, 0))

        params = extract_motion_parameters([rotated.vd.voxel_to_world])

        assert_allclose(params[0, :3], angles, atol=1e-12)
        assert_allclose(params[0, 3:], 0.0, atol=1e-12)

    def test_3d_rotation_matches_xyz_component_order(self):
        """3D rotations stay in raw XYZ component order."""
        angles = np.array([0.2, -0.3, 0.4])
        affine = np.eye(4)
        affine[:3, :3] = Rotation.from_euler("xyz", angles).as_matrix()

        params = extract_motion_parameters([affine])

        assert_allclose(params[0, :3], angles, atol=1e-6)

    def test_3d_gimbal_lock_keeps_stable_angles(self):
        """The gimbal-lock branch still returns stable XYZ angles."""
        affine = np.eye(4)
        affine[:3, :3] = Rotation.from_euler("xyz", [0.4, np.pi / 2, -0.2]).as_matrix()

        params = extract_motion_parameters([affine])

        assert_allclose(params[0, :3], [0.0, np.pi / 2, -0.6], atol=1e-6)


class TestComputeFramewiseDisplacement:
    """Tests for compute_framewise_displacement function."""

    def test_identical_transforms_zero_fd(self, sample_voxeldata_3d_registration):
        """Identical affines produce zero framewise displacement."""
        affines = [np.eye(4), np.eye(4)]
        fd = compute_framewise_displacement(affines, sample_voxeldata_3d_registration)

        assert_allclose(fd["mean_fd"], [0.0, 0.0])
        assert_allclose(fd["max_fd"], [0.0, 0.0])
        assert_allclose(fd["rms_fd"], [0.0, 0.0])

    def test_known_translation_displacement_3d(self, sample_voxeldata_3d_registration):
        """A translation moves every voxel by its norm; the last frame has no successor."""
        affines = [np.eye(4), _translation_affine_3d(1.0, 2.0, 2.0)]
        fd = compute_framewise_displacement(affines, sample_voxeldata_3d_registration)

        assert_allclose(fd["mean_fd"], [3.0, 0.0], atol=1e-12)
        assert_allclose(fd["max_fd"], [3.0, 0.0], atol=1e-12)
        assert_allclose(fd["rms_fd"], [3.0, 0.0], atol=1e-12)

    def test_mask_restricts_displacement_to_masked_voxels(
        self, sample_voxeldata_3d_registration
    ):
        """Under a rotation, statistics only use the world positions of masked voxels."""
        reference = sample_voxeldata_3d_registration
        rotation = _rotation_affine_3d_first_axis(0.1)
        mask = np.zeros(reference.shape, dtype=bool)
        mask[:, 2:8, 2:8] = True

        fd = compute_framewise_displacement([np.eye(4), rotation], reference, mask=mask)

        # Naive oracle: displacement of each masked voxel's world position, which
        # equals its voxel index given the fixture's unit spacing and zero origin.
        displacements = [
            np.linalg.norm((rotation[:3, :3] - np.eye(3)) @ index)
            for index in np.argwhere(mask).astype(float)
        ]
        assert_allclose(fd["mean_fd"][0], np.mean(displacements))
        assert_allclose(fd["max_fd"][0], np.max(displacements))
        assert_allclose(fd["rms_fd"][0], np.sqrt(np.mean(np.square(displacements))))

    def test_reference_with_non_canonical_dim_order(self):
        """A reference whose spatial dims are not in k/j/i order is canonicalized."""
        reference = create_voxeldata(
            np.zeros((2, 3, 4), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        affines = [np.eye(4), _rotation_affine_3d_first_axis(0.1)]

        fd = compute_framewise_displacement(affines, reference.transpose("i", "j", "k"))

        expected = compute_framewise_displacement(affines, reference)
        for key in ("mean_fd", "max_fd", "rms_fd"):
            assert_allclose(fd[key], expected[key])


class TestCreateMotionDataframe:
    """Tests for create_motion_dataframe function."""

    @pytest.mark.parametrize("singleton_dim", [None, "k", "i"])
    def test_translations_follow_world_axis_names(
        self, sample_voxeldata_3d_registration, singleton_dim
    ):
        """Columns name world x/y/z axes, even when a voxel dimension is singleton."""
        reference = sample_voxeldata_3d_registration
        if singleton_dim is not None:
            reference = reference.isel({singleton_dim: [0]})

        df = create_motion_dataframe(
            [np.eye(4), _translation_affine_3d(1.0, 2.0, 3.0)], reference
        )

        assert list(df.columns) == MOTION_COLUMNS
        assert_allclose(
            df[MOTION_COLUMNS[:6]],
            [[0.0] * 6, [0.0, 0.0, 0.0, 3.0, 2.0, 1.0]],
            atol=1e-12,
        )
        # Displacements are reported on the transition's first frame.
        assert_allclose(df["mean_fd"], [np.sqrt(14.0), 0.0])

    def test_3d_dataframe_reorders_rotations_to_named_axes(
        self, sample_voxeldata_3d_registration
    ):
        """3D rotations follow world x/y/z names, not raw voxel axis names."""
        angle = 0.1
        df = create_motion_dataframe(
            [np.eye(4), _rotation_affine_3d_first_axis(angle)],
            sample_voxeldata_3d_registration,
        )

        assert_allclose(df.iloc[1]["rot_x"], 0.0, atol=1e-6)
        assert_allclose(df.iloc[1]["rot_y"], 0.0, atol=1e-6)
        assert_allclose(df.iloc[1]["rot_z"], angle, atol=1e-6)

    def test_time_coords_as_index(self, sample_voxeldata_3d_registration):
        """Time coordinates are used as DataFrame index."""
        affines = [np.eye(4), np.eye(4)]
        time_coords = np.array([0.0, 0.5])
        df = create_motion_dataframe(
            affines, sample_voxeldata_3d_registration, time_coords=time_coords
        )

        assert df.index.name == "time"
        assert_array_equal(df.index, time_coords)

    def test_no_time_coords_uses_frame_index(self, sample_voxeldata_3d_registration):
        """Without time coords, index is named 'frame'."""
        df = create_motion_dataframe([np.eye(4)], sample_voxeldata_3d_registration)
        assert df.index.name == "frame"
