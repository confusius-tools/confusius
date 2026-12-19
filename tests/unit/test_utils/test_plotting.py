"""Tests for confusius._utils.plotting."""

import numpy as np
import pytest

from confusius._utils.plotting import scale_min_max


def test_scale_min_max_ignores_inf_but_preserves_nan():
    """Bounds come from finite values; infinities clip to the ends, NaN stays NaN."""
    arr = np.array([-np.inf, 0.0, 5.0, 10.0, np.inf, np.nan])
    result = scale_min_max(arr)

    # -inf/inf are excluded from the bounds and clipped into [0, 1]; nan is
    # excluded from the bounds too but has no position on the scale to clip to.
    np.testing.assert_allclose(result, [0.0, 0.0, 0.5, 1.0, 1.0, np.nan])


def test_scale_min_max_raises_on_no_finite_values():
    """An array without finite values has no bounds to scale by."""
    arr = np.array([-np.inf, np.inf, np.nan])
    with pytest.raises(ValueError, match="no finite values"):
        scale_min_max(arr)
