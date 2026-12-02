"""Tests for tSNR and CV computation."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from confusius.qc import compute_cv, compute_tsnr


class TestReferenceImplementation:
    """Tests comparing against hand-computed values."""

    @pytest.mark.parametrize(
        ("func", "expected"), [(compute_tsnr, [2.0, 1.0]), (compute_cv, [0.5, 1.0])]
    )
    def test_matches_hand_computed_values(self, func, expected):
        """tSNR is mean / std and CV is std / mean, per voxel, with `ddof=0`.

        The voxels have means 2 and 5 and population standard deviations 1 and 5;
        a sample standard deviation (`ddof=1`) would give 2 / sqrt(4 / 3) instead.
        """
        signals = xr.DataArray(
            [[1.0, 0.0], [3.0, 10.0], [1.0, 0.0], [3.0, 10.0]],
            dims=["time", "space"],
            coords={"time": np.arange(4) * 0.1, "space": [7, 9]},
        )

        result = func(signals)

        assert result.dims == ("space",)
        assert_allclose(result.values, expected)
        np.testing.assert_array_equal(result.coords["space"], [7, 9])


class TestEdgeCases:
    """Tests for edge cases with degenerate signals."""

    def test_constant_signal_tsnr_is_inf(self):
        """Constant signal must yield infinite tSNR (zero standard deviation)."""
        data = np.ones((50, 10)) * 5.0
        signals = xr.DataArray(
            data,
            dims=["time", "space"],
            coords={"time": np.arange(50) * 0.1},
        )

        result = compute_tsnr(signals)

        assert np.all(np.isinf(result.values))

    def test_constant_signal_cv_is_zero(self):
        """Constant signal must yield zero CV (zero standard deviation)."""
        data = np.ones((50, 10)) * 5.0
        signals = xr.DataArray(
            data,
            dims=["time", "space"],
            coords={"time": np.arange(50) * 0.1},
        )

        result = compute_cv(signals)

        assert_allclose(result.values, np.zeros(10), atol=1e-15)

    def test_zero_mean_cv_is_inf(self):
        """Zero-mean signal with nonzero variance must yield infinite CV."""
        # Use [1, -1] to guarantee exact zero mean in floating-point arithmetic.
        data = np.vstack([np.ones(10), -np.ones(10)])
        signals = xr.DataArray(
            data,
            dims=["time", "space"],
            coords={"time": np.arange(2) * 0.1},
        )

        result = compute_cv(signals)

        assert np.all(np.isinf(result.values))


class TestInputValidation:
    """Tests for input validation."""

    @pytest.mark.parametrize("func", [compute_tsnr, compute_cv])
    def test_no_time_dimension_raises(self, func):
        """Input without time dimension must raise ValueError."""
        signals = xr.DataArray(np.ones((50, 10)), dims=["sample", "space"])

        with pytest.raises(ValueError, match="must have a 'time' dimension"):
            func(signals)

    @pytest.mark.parametrize("func", [compute_tsnr, compute_cv])
    def test_single_timepoint_raises(self, func):
        """Input with a single timepoint must raise ValueError."""
        signals = xr.DataArray(
            np.ones((1, 10)),
            dims=["time", "space"],
            coords={"time": [0.0]},
        )

        with pytest.raises(ValueError, match="more than 1 timepoint"):
            func(signals)
