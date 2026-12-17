"""SearchLight accepts CuPy data and returns the NumPy scores, on the host."""

import numpy as np
from numpy.testing import assert_allclose
from sklearn.linear_model import Ridge

from confusius.decoding import SearchLight


def test_searchlight_on_gpu_data_matches_cpu(
    decoding_volume, full_mask, rng, gpu_backend
):
    """Searchlight scores of CuPy data equal NumPy; scikit-learn runs on the host."""
    y = rng.standard_normal(decoding_volume.sizes["time"])
    expected = SearchLight(mask=full_mask, estimator=Ridge(), radius=0.25, cv=3).fit(
        decoding_volume, y
    )

    result = SearchLight(mask=full_mask, estimator=Ridge(), radius=0.25, cv=3).fit(
        gpu_backend.to_device(decoding_volume), y
    )

    assert isinstance(result.scores_.data, np.ndarray)
    assert_allclose(result.scores_.values, expected.scores_.values, rtol=1e-10)
