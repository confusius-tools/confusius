"""Decomposers accept CuPy data and return the NumPy results, on the host."""

import numpy as np
from numpy.testing import assert_allclose


def test_decomposition_of_gpu_data_matches_cpu(
    decomposition_volume, decomposer_class, gpu_backend
):
    """Fitting and transforming CuPy data equals NumPy; scikit-learn runs on host."""
    expected = decomposer_class(n_components=3, random_state=0).fit_transform(
        decomposition_volume
    )

    result = decomposer_class(n_components=3, random_state=0).fit_transform(
        gpu_backend.to_device(decomposition_volume)
    )

    assert isinstance(result.data, np.ndarray)
    assert_allclose(result.values, expected.values, rtol=1e-8, atol=1e-10)
