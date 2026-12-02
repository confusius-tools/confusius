"""Tests for confusius.decomposition.NMF.

Behavior shared with the other decomposers is tested in `test_base.py`.
"""

import numpy as np
import pytest
from sklearn.decomposition import NMF as SklearnNMF

from confusius.decomposition import NMF


def test_wrapper_matches_sklearn_attributes(decomposition_volume):
    """Temporal wrapper matches sklearn NMF attributes, signals, and reconstruction."""
    stacked = decomposition_volume.transpose("time", "k", "j", "i").stack(
        feature=["k", "j", "i"]
    )
    X = np.asarray(stacked.values, dtype=np.float64)

    # Shuffled coordinate descent makes the fit seed-dependent, so the comparison
    # fails unless `random_state` and `shuffle` are forwarded.
    model = NMF(n_components=3, random_state=0, shuffle=True, mode="temporal").fit(
        decomposition_volume
    )
    sklearn_model = SklearnNMF(n_components=3, random_state=0, shuffle=True).fit(X)
    signals = model.transform(decomposition_volume)

    np.testing.assert_allclose(signals.values, sklearn_model.transform(X))
    np.testing.assert_allclose(
        model.maps_.stack(feature=["k", "j", "i"]).values,
        sklearn_model.components_,
    )
    assert model.n_components_ == sklearn_model.n_components_
    assert model.n_iter_ == sklearn_model.n_iter_
    np.testing.assert_allclose(
        model.reconstruction_err_, sklearn_model.reconstruction_err_
    )
    np.testing.assert_allclose(
        model.inverse_transform(signals).stack(feature=["k", "j", "i"]).values,
        sklearn_model.inverse_transform(sklearn_model.transform(X)),
    )


def test_fit_raises_for_negative_input(sample_voxeldata_3dt):
    """fit raises ValueError when input data contains negative values."""
    with pytest.raises(ValueError, match="non-negative input data"):
        NMF(n_components=3).fit(sample_voxeldata_3dt - 1.0)


def test_get_params_includes_constructor_arguments():
    """get_params includes all constructor arguments."""
    model = NMF(
        n_components=3,
        init="nndsvda",
        solver="mu",
        beta_loss="kullback-leibler",
        tol=1e-3,
        max_iter=500,
        random_state=42,
        alpha_W=0.1,
        alpha_H=0.1,
        l1_ratio=0.5,
        shuffle=True,
        mode="spatial",
    )
    params = model.get_params()

    assert params["n_components"] == 3
    assert params["init"] == "nndsvda"
    assert params["solver"] == "mu"
    assert params["beta_loss"] == "kullback-leibler"
    assert params["tol"] == 1e-3
    assert params["max_iter"] == 500
    assert params["random_state"] == 42
    assert params["alpha_W"] == 0.1
    assert params["alpha_H"] == 0.1
    assert params["l1_ratio"] == 0.5
    assert params["shuffle"] is True
    assert params["mode"] == "spatial"


def test_spatial_mode_matches_reference_implementation(decomposition_volume):
    """Spatial mode matches sklearn NMF fitted on transposed data."""
    stacked = decomposition_volume.transpose("time", "k", "j", "i").stack(
        feature=["k", "j", "i"]
    )
    X = np.asarray(stacked.values, dtype=np.float64)

    model = NMF(n_components=3, random_state=0, mode="spatial").fit(
        decomposition_volume
    )
    sklearn_model = SklearnNMF(n_components=3, random_state=0).fit(X.T)

    spatial_maps = sklearn_model.transform(X.T).T
    voxel_mean = X.mean(axis=0)
    reference_signals = (X - voxel_mean) @ spatial_maps.T
    reference_reconstructed = reference_signals @ spatial_maps + voxel_mean

    np.testing.assert_allclose(
        model.transform(decomposition_volume).values,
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
        model.inverse_transform(model.transform(decomposition_volume))
        .stack(feature=["k", "j", "i"])
        .values,
        reference_reconstructed,
    )
