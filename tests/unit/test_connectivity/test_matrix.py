"""Tests for confusius.connectivity.ConnectivityMatrix.

Helper function tests (symmetric_matrix_to_vector, vector_to_symmetric_matrix,
precision_to_partial_correlation) verify the public math utilities. ConnectivityMatrix
tests compare every kind with nilearn's `ConnectivityMeasure`, which it is adapted
from, and cover inverse transforms, input validation, and the sklearn interface.

Adapted from nilearn's test_connectivity_matrices.py (BSD-3-Clause License;
see NOTICE for details).
"""

import warnings
from math import sqrt

import numpy as np
import pytest
import xarray as xr
from nilearn.connectome import (
    ConnectivityMeasure,
    sym_matrix_to_vec,
    vec_to_sym_matrix,
)
from numpy.testing import assert_allclose, assert_array_almost_equal, assert_array_equal
from sklearn.covariance import EmpiricalCovariance
from sklearn.exceptions import NotFittedError

from confusius.connectivity import (
    ConnectivityMatrix,
    precision_to_partial_correlation,
    symmetric_matrix_to_vector,
    vector_to_symmetric_matrix,
)

# ---------------------------------------------------------------------------
# Constants and helpers
# ---------------------------------------------------------------------------

N_FEATURES = 20
N_SUBJECTS = 5

CONNECTIVITY_KINDS = (
    "covariance",
    "correlation",
    "partial correlation",
    "tangent",
    "precision",
)


def _make_signals(
    n_subjects: int = N_SUBJECTS,
    n_features: int = N_FEATURES,
    seed: int = 0,
) -> list[xr.DataArray]:
    """Generate zero-mean random (time, regions) DataArrays for each subject.

    Parameters
    ----------
    n_subjects : int, default: N_SUBJECTS
        Number of subjects.
    n_features : int, default: N_FEATURES
        Number of regions.
    seed : int, default: 0
        Seed of the random generator.

    Returns
    -------
    list[xarray.DataArray]
        One `(time, regions)` DataArray per subject, with `100 + k` timepoints for
        subject `k`.
    """
    rng = np.random.default_rng(seed)
    regions = [f"r{i}" for i in range(n_features)]
    signals = []
    for k in range(n_subjects):
        n_samples = 100 + k
        values = rng.standard_normal((n_samples, n_features))
        values -= values.mean(axis=0)
        da = xr.DataArray(
            values,
            dims=["time", "regions"],
            coords={
                "time": np.arange(n_samples) * 0.1,
                "regions": regions,
            },
        )
        signals.append(da)
    return signals


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def signals() -> list[xr.DataArray]:
    """Zero-mean (time, regions) DataArrays for N_SUBJECTS subjects."""
    return _make_signals()


# ---------------------------------------------------------------------------
# Public math utility tests
# ---------------------------------------------------------------------------


class TestSymMatrixToVec:
    """Tests for symmetric_matrix_to_vector and vector_to_symmetric_matrix."""

    def test_known_values(self):
        """Vectorization of an all-ones matrix matches analytical formula."""
        sym = np.ones((3, 3))
        sqrt2 = 1.0 / sqrt(2.0)
        expected = np.array([sqrt2, 1.0, sqrt2, 1.0, 1.0, sqrt2])
        assert_array_almost_equal(symmetric_matrix_to_vector(sym), expected)

    def test_discard_diagonal(self):
        """Off-diagonal vectorization of all-ones matrix gives all ones."""
        sym = np.ones((3, 3))
        assert_array_almost_equal(
            symmetric_matrix_to_vector(sym, discard_diagonal=True), np.ones(3)
        )

    @pytest.mark.parametrize("discard_diagonal", [False, True])
    def test_matches_nilearn_on_batches(self, rng, discard_diagonal):
        """A batch of matrices vectorizes like nilearn's `sym_matrix_to_vec`."""
        halves = rng.standard_normal((3, 5, 5))
        symmetric = halves + halves.swapaxes(-1, -2)

        assert_allclose(
            symmetric_matrix_to_vector(symmetric, discard_diagonal=discard_diagonal),
            sym_matrix_to_vec(symmetric, discard_diagonal=discard_diagonal),
        )

    @pytest.mark.parametrize("separate_diagonal", [False, True])
    def test_vector_to_symmetric_matrix_matches_nilearn(self, rng, separate_diagonal):
        """Batches of vectors rebuild the matrices nilearn's `vec_to_sym_matrix` does."""
        n = 5
        if separate_diagonal:
            vecs, diagonal = rng.random((3, n * (n - 1) // 2)), rng.random((3, n))
        else:
            vecs, diagonal = rng.random((3, n * (n + 1) // 2)), None

        assert_allclose(
            vector_to_symmetric_matrix(vecs, diagonal=diagonal),
            vec_to_sym_matrix(vecs, diagonal=diagonal),
        )

    def test_unsuitable_shape_raises(self):
        """vector_to_symmetric_matrix raises ValueError for a vector with bad length."""
        with pytest.raises(ValueError, match="Vector of unsuitable shape"):
            vector_to_symmetric_matrix(np.ones(31))

    def test_incompatible_diagonal_raises(self):
        """vector_to_symmetric_matrix raises ValueError when diagonal shape is incompatible."""
        vec = np.ones(3)
        diagonal = np.zeros(4)
        with pytest.raises(ValueError, match="incompatible with vector"):
            vector_to_symmetric_matrix(vec, diagonal)


class TestPrecToPartial:
    """Tests for precision_to_partial_correlation."""

    def test_known_values(self):
        """Partial correlation matches analytic result for a small precision matrix."""
        precision = np.array([[2.0, -1.0, 1.0], [-1.0, 2.0, -1.0], [1.0, -1.0, 1.0]])
        expected = np.array(
            [
                [1.0, 0.5, -sqrt(2.0) / 2.0],
                [0.5, 1.0, sqrt(2.0) / 2.0],
                [-sqrt(2.0) / 2.0, sqrt(2.0) / 2.0, 1.0],
            ]
        )
        assert_array_almost_equal(precision_to_partial_correlation(precision), expected)


# ---------------------------------------------------------------------------
# ConnectivityMatrix: validation tests
# ---------------------------------------------------------------------------


class TestValidation:
    """Tests for ConnectivityMatrix input validation."""

    @pytest.mark.parametrize(
        ("X", "error", "message"),
        [
            (1.0, TypeError, "X must be a DataArray or a list of DataArrays"),
            (
                [np.ones((100, N_FEATURES))],
                TypeError,
                "All subjects must be xarray.DataArray",
            ),
            (
                [xr.DataArray(np.ones((100, N_FEATURES)), dims=["samples", "regions"])],
                ValueError,
                "must have a 'time' dimension",
            ),
            (
                [
                    xr.DataArray(
                        np.ones((100, 5, N_FEATURES)), dims=["time", "z", "regions"]
                    )
                ],
                ValueError,
                "exactly one non-time dimension",
            ),
            (
                [
                    xr.DataArray(np.ones((100, N_FEATURES)), dims=["time", "regions"]),
                    xr.DataArray(np.ones((100, N_FEATURES)), dims=["time", "voxels"]),
                ],
                ValueError,
                "features dimension name",
            ),
            (
                [
                    xr.DataArray(np.ones((100, N_FEATURES)), dims=["time", "regions"]),
                    xr.DataArray(
                        np.ones((100, N_FEATURES + 1)), dims=["time", "regions"]
                    ),
                ],
                ValueError,
                "same number of features",
            ),
        ],
        ids=[
            "not_iterable",
            "numpy_subject",
            "no_time_dimension",
            "extra_dimension",
            "inconsistent_feature_names",
            "inconsistent_feature_sizes",
        ],
    )
    def test_fit_rejects_invalid_subjects(self, X, error, message):
        """fit raises for anything but `(time, features)` DataArrays that agree."""
        with pytest.raises(error, match=message):
            ConnectivityMatrix().fit(X)

    def test_invalid_kind_raises(self, signals):
        """fit raises ValueError for an unknown kind."""
        measure = ConnectivityMatrix(kind="unknown")  # ty: ignore[invalid-argument-type]
        with pytest.raises(ValueError, match="kind must be one of"):
            measure.fit(signals)

    def test_tangent_single_subject_raises(self):
        """fit_transform raises ValueError for tangent kind with one subject."""
        measure = ConnectivityMatrix(kind="tangent")
        da = xr.DataArray(np.ones((100, N_FEATURES)), dims=["time", "regions"])
        with pytest.raises(ValueError, match="group of subjects"):
            measure.fit_transform([da])

    @pytest.mark.parametrize(
        ("dims", "n_features", "message"),
        [
            (["time", "voxels"], N_FEATURES, "has features dimension 'voxels'"),
            (["time", "regions"], N_FEATURES + 5, "has 25 features, expected 20"),
        ],
        ids=["dimension_name", "feature_count"],
    )
    def test_transform_rejects_features_unlike_fit(
        self, signals, dims, n_features, message
    ):
        """transform raises when the features dimension differs from fit."""
        measure = ConnectivityMatrix().fit(signals)
        new_signals = [xr.DataArray(np.ones((100, n_features)), dims=dims)]
        with pytest.raises(ValueError, match=message):
            measure.transform(new_signals)


# ---------------------------------------------------------------------------
# ConnectivityMatrix: single DataArray input
# ---------------------------------------------------------------------------


class TestSingleDataArrayInput:
    """Tests for convenience of passing a single DataArray (no list needed)."""

    def test_single_da_equals_list_input(self):
        """A single DataArray produces the same result as a one-element list."""
        da = xr.DataArray(
            np.random.default_rng(0).standard_normal((100, N_FEATURES)),
            dims=["time", "regions"],
        )
        measure = ConnectivityMatrix(kind="covariance")
        out_single = measure.fit_transform(da)
        out_list = ConnectivityMatrix(kind="covariance").fit_transform([da])
        assert_array_almost_equal(out_single, out_list)

    def test_single_da_fit_then_transform_consistent(self):
        """fit then transform a single DataArray matches fit_transform."""
        da = xr.DataArray(
            np.random.default_rng(1).standard_normal((100, N_FEATURES)),
            dims=["time", "regions"],
        )
        measure = ConnectivityMatrix(kind="covariance")
        out_fit_transform = ConnectivityMatrix(kind="covariance").fit_transform([da])
        measure.fit(da)
        out_transform = measure.transform(da)
        assert_array_almost_equal(out_transform, out_fit_transform)


# ---------------------------------------------------------------------------
# ConnectivityMatrix: output correctness
# ---------------------------------------------------------------------------


class TestCorrectness:
    """Tests that ConnectivityMatrix outputs match nilearn's."""

    @pytest.mark.parametrize(
        ("vectorize", "discard_diagonal"),
        [(False, False), (True, False), (True, True)],
        ids=["matrices", "vectors", "vectors_without_diagonal"],
    )
    @pytest.mark.parametrize(
        "cov_estimator",
        [None, EmpiricalCovariance()],
        ids=["default_ledoit_wolf", "empirical"],
    )
    @pytest.mark.parametrize("kind", CONNECTIVITY_KINDS)
    def test_matches_nilearn(
        self, signals, kind, cov_estimator, vectorize, discard_diagonal
    ):
        """Outputs, `mean_`, and `whitening_` match nilearn's `ConnectivityMeasure`."""
        measure = ConnectivityMatrix(
            kind=kind,
            cov_estimator=cov_estimator,
            vectorize=vectorize,
            discard_diagonal=discard_diagonal,
        )
        result = measure.fit_transform(signals)

        arrays = [subject.values for subject in signals]
        if kind == "correlation":
            # The correlation kind z-scores every region first, as nilearn does only
            # when its own standardization is on.
            arrays = [(x - x.mean(axis=0)) / x.std(axis=0) for x in arrays]
        reference = ConnectivityMeasure(
            kind=kind,
            cov_estimator=cov_estimator,
            vectorize=vectorize,
            discard_diagonal=discard_diagonal,
            standardize=False,
        )
        with warnings.catch_warnings():
            # Nilearn warns that the signals it is given are not standardized.
            warnings.simplefilter("ignore")
            expected = reference.fit_transform(arrays)

        assert_allclose(result, expected, atol=1e-12)
        assert_allclose(measure.mean_, reference.mean_, atol=1e-12)
        if kind == "tangent":
            assert measure.whitening_ is not None
            assert_allclose(measure.whitening_, reference.whitening_, atol=1e-12)
        else:
            assert measure.whitening_ is None

    def test_fit_records_feature_dimension(self):
        """`features_dim_in_` and `n_features_in_` describe the features dimension."""
        das = [
            xr.DataArray(
                np.random.default_rng(k).standard_normal((100, 5)),
                dims=["time", "voxels"],
            )
            for k in range(3)
        ]
        measure = ConnectivityMatrix().fit(das)
        assert measure.features_dim_in_ == "voxels"
        assert measure.n_features_in_ == 5


class TestMean:
    """Tests for the mean_ attribute."""

    def test_mean_not_modified_by_transform(self, signals):
        """transform does not overwrite mean_."""
        measure = ConnectivityMatrix(kind="covariance")
        measure.fit(signals[:1])
        mean_before = measure.mean_.copy()
        measure.transform(signals[1:])
        assert_array_equal(mean_before, measure.mean_)


# ---------------------------------------------------------------------------
# ConnectivityMatrix: inverse transform
# ---------------------------------------------------------------------------


class TestInverseTransform:
    """Tests for ConnectivityMatrix.inverse_transform."""

    @pytest.mark.parametrize("vectorize", [False, True])
    @pytest.mark.parametrize(
        "kind",
        ["covariance", "correlation", "partial correlation", "precision"],
    )
    def test_roundtrip(self, signals, kind, vectorize):
        """inverse_transform returns the connectivity matrices, vectorized or not."""
        conns = ConnectivityMatrix(kind=kind).fit_transform(signals)

        measure = ConnectivityMatrix(kind=kind, vectorize=vectorize)
        outputs = measure.fit_transform(signals)

        assert_array_almost_equal(measure.inverse_transform(outputs), conns)

    @pytest.mark.parametrize("kind", ["correlation", "partial correlation"])
    def test_discard_diagonal_roundtrip_corr_kinds(self, signals, kind):
        """Diagonal-discarded correlation/partial correlation can be reconstructed."""
        conns = ConnectivityMatrix(kind=kind).fit_transform(signals)

        measure = ConnectivityMatrix(kind=kind, vectorize=True, discard_diagonal=True)
        vecs = measure.fit_transform(signals)
        assert_array_almost_equal(measure.inverse_transform(vecs), conns)

    @pytest.mark.parametrize("kind", ["covariance", "precision"])
    def test_discard_diagonal_no_diagonal_raises(self, signals, kind):
        """inverse_transform raises for cov/precision when diagonal was discarded."""
        measure = ConnectivityMatrix(kind=kind, vectorize=True, discard_diagonal=True)
        vecs = measure.fit_transform(signals)
        with pytest.raises(ValueError, match="cannot reconstruct"):
            measure.inverse_transform(vecs)

    @pytest.mark.parametrize("vectorize", [False, True])
    def test_tangent_inverse_transform_recovers_covariances(self, signals, vectorize):
        """Tangent inverse_transform reconstructs the original covariance matrices."""
        covariances = ConnectivityMatrix(kind="covariance").fit_transform(signals)

        tangent = ConnectivityMatrix(kind="tangent", vectorize=vectorize)
        displacements = tangent.fit_transform(signals)

        assert_array_almost_equal(tangent.inverse_transform(displacements), covariances)


# ---------------------------------------------------------------------------
# ConnectivityMatrix: sklearn interface
# ---------------------------------------------------------------------------


class TestSklearnInterface:
    """Tests for sklearn BaseEstimator compatibility."""

    def test_get_params(self):
        """get_params returns all constructor parameters."""
        estimator = EmpiricalCovariance()
        measure = ConnectivityMatrix(
            kind="correlation",
            vectorize=True,
            discard_diagonal=True,
            cov_estimator=estimator,
        )
        params = measure.get_params()
        assert params["kind"] == "correlation"
        assert params["vectorize"] is True
        assert params["discard_diagonal"] is True
        assert params["cov_estimator"] is estimator

    def test_not_fitted_raises(self, signals):
        """transform raises NotFittedError before fit."""
        measure = ConnectivityMatrix()
        with pytest.raises(NotFittedError):
            measure.transform(signals)
