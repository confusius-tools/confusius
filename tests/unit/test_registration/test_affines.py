"""Unit tests for affine matrix decomposition utilities."""

from itertools import permutations

import numpy as np
import pytest
import SimpleITK as sitk
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal
from scipy.spatial.transform import Rotation

from confusius.registration.affines import (
    affine_to_sitk_linear_transform,
    compose_affine,
    decompose_affine,
    sitk_linear_transform_to_affine,
)


class TestCompose:
    """Tests for compose_affine."""

    def test_wrong_R_shape_raises(self):
        """Mismatched rotation matrix shape raises ValueError."""
        T = np.zeros(3)
        R = np.eye(2)
        Z = np.ones(3)
        with pytest.raises(ValueError, match="Expected shape"):
            compose_affine(T, R, Z)

    def test_without_shear_uses_plain_rotation_and_zoom(self):
        """Omitting shear keeps the affine equal to `R @ diag(Z)` plus translation."""
        T = np.array([1.0, 2.0, 3.0])
        R = Rotation.from_euler("xyz", [0.1, 0.2, 0.3]).as_matrix()
        Z = np.array([2.0, 3.0, 4.0])

        affine = compose_affine(T, R, Z)

        assert_array_almost_equal(affine[:3, :3], R @ np.diag(Z))
        assert_array_equal(affine[:3, 3], T)

    def test_invalid_shear_length_raises(self):
        """Shear vectors must have a triangular-number length."""
        T = np.zeros(3)
        R = np.eye(3)
        Z = np.ones(3)

        with pytest.raises(ValueError, match="strange number of shear elements"):
            compose_affine(T, R, Z, np.array([0.1, 0.2]))


class TestSitkLinearTransformToAffine:
    """Tests for `sitk_linear_transform_to_affine`."""

    @staticmethod
    def _assert_maps_points_like(affine, transform):
        """Assert that `affine` maps points as the SimpleITK `transform` does.

        Parameters
        ----------
        affine : (4, 4) numpy.ndarray
            Homogeneous affine under test.
        transform : SimpleITK.Transform
            Reference transform.
        """
        for point in [(0.0, 0.0, 0.0), (1.0, -2.0, 3.0), (-4.0, 0.5, 2.0)]:
            assert_allclose(
                affine[:3, :3] @ point + affine[:3, 3],
                transform.TransformPoint(point),
                atol=1e-12,
            )

    def test_affine_to_sitk_linear_transform_round_trips(self):
        """Affine matrices round-trip through SimpleITK and map points identically."""
        affine = np.array(
            [
                [1.0, 0.1, 0.0, 2.0],
                [0.0, 1.5, 0.2, 3.0],
                [0.0, 0.0, 2.0, 4.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )

        sitk_transform = affine_to_sitk_linear_transform(affine)

        self._assert_maps_points_like(affine, sitk_transform)
        assert_array_almost_equal(
            sitk_linear_transform_to_affine(sitk_transform), affine
        )

    def test_centred_and_composite_transforms_map_points_like_simpleitk(self):
        """Centred and composite transforms convert to affines that map points alike."""
        outer = sitk.TranslationTransform(3)
        outer.SetOffset((1.0, 2.0, 3.0))
        inner = sitk.Euler3DTransform()
        inner.SetCenter((0.5, -1.0, 2.0))
        inner.SetRotation(0.05, -0.1, 0.2)
        inner.SetTranslation((0.5, 0.0, -0.3))

        composite = sitk.CompositeTransform(3)
        composite.AddTransform(outer)
        composite.AddTransform(inner)

        self._assert_maps_points_like(sitk_linear_transform_to_affine(inner), inner)
        self._assert_maps_points_like(
            sitk_linear_transform_to_affine(composite), composite
        )

    def test_identity_transform_returns_identity_affine(self):
        """SimpleITK's identity transform converts to the identity matrix."""
        affine = sitk_linear_transform_to_affine(sitk.Transform(3, sitk.sitkIdentity))

        assert_array_equal(affine, np.eye(4))

    def test_unsupported_transform_type_raises(self):
        """Linear transforms without a matrix conversion raise a clear error."""
        with pytest.raises(ValueError, match="unsupported transform type"):
            sitk_linear_transform_to_affine(sitk.ScaleTransform(3))


class TestDecompose44:
    """Tests for decompose_affine."""

    def test_recovers_composed_components(self):
        """Decomposing a composed affine recovers its translation, rotation, zooms, shears."""
        for trans in permutations([10.0, 20.0, 30.0]):
            for rots in permutations([0.2, 0.3, 0.4]):
                for zooms in permutations([1.1, 1.9, 2.3]):
                    for shears in permutations([0.01, 0.04, 0.09]):
                        Rmat = Rotation.from_euler("xyz", rots).as_matrix()
                        M = compose_affine(
                            np.asarray(trans),
                            Rmat,
                            np.asarray(zooms),
                            np.asarray(shears),
                        )
                        T, R, Z, S = decompose_affine(M)
                        assert_allclose(T, trans)
                        assert_allclose(R, Rmat, atol=1e-12)
                        assert_allclose(Z, zooms)
                        assert_allclose(S, shears, atol=1e-12)

    def test_round_trip_random(self):
        """Decompose and recompose recovers original for random affines."""
        rng = np.random.default_rng(42)
        for _ in range(50):
            M = rng.standard_normal((4, 4))
            M[-1] = [0, 0, 0, 1]
            T, R, Z, S = decompose_affine(M)
            assert_array_almost_equal(compose_affine(T, R, Z, S), M)

    def test_negative_determinant_flips_first_zoom_not_rotation(self):
        """Reflections are represented with a negative zoom and a proper rotation."""
        affine = np.diag([-2.0, 3.0, 4.0, 1.0])

        _T, R, Z, S = decompose_affine(affine)

        assert_allclose(R, np.eye(3))
        assert_allclose(Z, [-2.0, 3.0, 4.0])
        assert_array_equal(S, np.zeros(3))
