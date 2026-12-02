"""Tests for confusius.decomposition.PCA.

Behavior shared with the other decomposers is tested in `test_base.py`.
"""

import numpy as np
import pytest
from sklearn.decomposition import PCA as SklearnPCA

from confusius.decomposition import PCA


@pytest.mark.parametrize(
    "solver_kwargs",
    [
        {},
        # A single oversample and no power iteration leave the randomized range finder
        # seed-dependent, so this case fails unless `random_state` is forwarded.
        {"svd_solver": "randomized", "n_oversamples": 1, "iterated_power": 0},
    ],
    ids=["default_solver", "randomized_solver"],
)
def test_wrapper_matches_sklearn_attributes(sample_voxeldata_3dt, solver_kwargs):
    """Temporal wrapper exposes the same learned quantities as sklearn PCA."""
    stacked = sample_voxeldata_3dt.transpose("time", "k", "j", "i").stack(
        feature=["k", "j", "i"]
    )
    X = np.asarray(stacked.values, dtype=np.float64)

    model = PCA(n_components=4, random_state=0, **solver_kwargs).fit(
        sample_voxeldata_3dt
    )
    sklearn_model = SklearnPCA(n_components=4, random_state=0, **solver_kwargs).fit(X)

    np.testing.assert_allclose(
        model.transform(sample_voxeldata_3dt).values,
        sklearn_model.transform(X),
    )
    np.testing.assert_allclose(
        model.maps_.stack(feature=["k", "j", "i"]).values,
        sklearn_model.components_,
    )
    np.testing.assert_allclose(
        model.mean_.stack(feature=["k", "j", "i"]).values,
        sklearn_model.mean_,
    )
    np.testing.assert_allclose(
        model.explained_variance_.values,
        sklearn_model.explained_variance_,
    )
    np.testing.assert_allclose(
        model.explained_variance_ratio_.values,
        sklearn_model.explained_variance_ratio_,
    )
    np.testing.assert_allclose(
        model.singular_values_.values,
        sklearn_model.singular_values_,
    )
    assert model.n_components_ == sklearn_model.n_components_
    np.testing.assert_allclose(model.noise_variance_, sklearn_model.noise_variance_)


def test_inverse_transform_reconstructs_with_all_components(sample_voxeldata_3dt):
    """Using all components reconstructs the original data."""
    model = PCA(random_state=0)

    signals = model.fit_transform(sample_voxeldata_3dt)
    reconstructed = model.inverse_transform(signals)

    np.testing.assert_allclose(
        reconstructed.values, sample_voxeldata_3dt.values, atol=1e-10
    )


def test_get_params_includes_constructor_arguments():
    """get_params includes all constructor arguments."""
    model = PCA(
        n_components=3,
        whiten=True,
        svd_solver="full",
        tol=1e-3,
        iterated_power=4,
        n_oversamples=12,
        power_iteration_normalizer="LU",
        random_state=42,
        mode="spatial",
    )
    params = model.get_params()

    assert params["n_components"] == 3
    assert params["whiten"] is True
    assert params["svd_solver"] == "full"
    assert params["tol"] == 1e-3
    assert params["iterated_power"] == 4
    assert params["n_oversamples"] == 12
    assert params["power_iteration_normalizer"] == "LU"
    assert params["random_state"] == 42
    assert params["mode"] == "spatial"


def test_spatial_mode_matches_reference_implementation(sample_voxeldata_3dt):
    """Spatial mode matches sklearn PCA fitted on transposed data."""
    stacked = sample_voxeldata_3dt.transpose("time", "k", "j", "i").stack(
        feature=["k", "j", "i"]
    )
    X = np.asarray(stacked.values, dtype=np.float64)

    model = PCA(n_components=4, random_state=0, mode="spatial").fit(
        sample_voxeldata_3dt
    )
    sklearn_model = SklearnPCA(n_components=4, random_state=0).fit(X.T)

    spatial_maps = sklearn_model.transform(X.T).T
    voxel_mean = X.mean(axis=0)
    reference_signals = (X - voxel_mean) @ spatial_maps.T
    reference_reconstructed = reference_signals @ spatial_maps + voxel_mean

    np.testing.assert_allclose(
        model.transform(sample_voxeldata_3dt).values,
        reference_signals,
    )
    np.testing.assert_allclose(
        model.maps_.stack(feature=["k", "j", "i"]).values,
        spatial_maps,
    )
    np.testing.assert_allclose(
        model.mean_.stack(feature=["k", "j", "i"]).values,
        voxel_mean,
    )
    np.testing.assert_allclose(
        model.inverse_transform(model.transform(sample_voxeldata_3dt))
        .stack(feature=["k", "j", "i"])
        .values,
        reference_reconstructed,
    )
