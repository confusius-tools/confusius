"""Fixtures for `confusius.decomposition` tests."""

import numpy as np
import pytest
import xarray as xr
from sklearn.base import BaseEstimator
from sklearn.decomposition import NMF as SklearnNMF
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.decomposition import FastICA as SklearnFastICA

from confusius.decomposition import NMF, PCA, FastICA
from confusius.xarray import create_voxeldata

_SKLEARN_REFERENCES: dict[type, type[BaseEstimator]] = {
    PCA: SklearnPCA,
    FastICA: SklearnFastICA,
    NMF: SklearnNMF,
}
"""scikit-learn estimator wrapped by each ConfUSIus decomposer."""


@pytest.fixture
def decomposition_volume() -> xr.DataArray:
    """Non-negative, low-rank `(time, k, j, i)` volume every decomposer converges on.

    Shape is `(40, 4, 6, 8)`, generated as `W @ H` with a temporal `W` and a spatial
    `H` of rank 3 plus a constant offset. FastICA and NMF emit a `ConvergenceWarning`,
    an error in this suite, on unstructured noise, and the shared
    `sample_voxeldata_3dt` draws from the session-wide generator, so its values depend
    on test order. A locally seeded generator keeps convergence deterministic.

    Returns
    -------
    xarray.DataArray
        Canonical `(time, k, j, i)` volume with name and attributes.
    """
    rng = np.random.default_rng(0)
    n_time, n_k, n_j, n_i, rank = 40, 4, 6, 8, 3
    time_courses = rng.random((n_time, rank))
    spatial_maps = rng.random((rank, n_k * n_j * n_i))
    data = (10.0 * (time_courses @ spatial_maps) + 1.0).reshape(n_time, n_k, n_j, n_i)
    return create_voxeldata(
        data,
        name="power_doppler",
        dims=("time", "k", "j", "i"),
        dt=0.5,
        t0=10.0,
        spacing=(0.2, 0.1, 0.05),
        origin=(1.0, 2.0, 3.0),
        attrs={"long_name": "Intensity", "units": "a.u."},
    )


@pytest.fixture(params=[PCA, FastICA, NMF], ids=lambda cls: cls.__name__)
def decomposer_class(request: pytest.FixtureRequest) -> type:
    """ConfUSIus decomposer class, parametrized over PCA, FastICA, and NMF.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Request carrying the parametrized class.

    Returns
    -------
    type
        Decomposer class sharing the `_BaseFUSIDecomposer` behavior under test.
    """
    return request.param


@pytest.fixture
def reference_class(decomposer_class: type) -> type[BaseEstimator]:
    """scikit-learn estimator that `decomposer_class` wraps.

    Parameters
    ----------
    decomposer_class : type
        ConfUSIus decomposer class.

    Returns
    -------
    type[sklearn.base.BaseEstimator]
        Matching scikit-learn class, used as the numerical reference.
    """
    return _SKLEARN_REFERENCES[decomposer_class]
