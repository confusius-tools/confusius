"""Statistical thresholding accepts CuPy maps and returns host results."""

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy import stats as sp_stats

from confusius.stats import adjust_pvalues, apply_statistical_threshold


@pytest.fixture
def zmap(sample_voxeldata_3d, rng):
    """Z map with a strong cluster on the grid of `sample_voxeldata_3d`.

    Parameters
    ----------
    sample_voxeldata_3d : xarray.DataArray
        Spatial VoxelData array giving the grid.
    rng : numpy.random.Generator
        Seeded random number generator.

    Returns
    -------
    xarray.DataArray
        Z statistics.
    """
    values = rng.standard_normal(sample_voxeldata_3d.shape)
    values[1:3, 1:4, 1:4] += 6
    return sample_voxeldata_3d.copy(data=values)


@pytest.mark.parametrize("method", ["fdr_bh", "bonferroni", "hommel"])
def test_adjust_pvalues_matches_cpu(zmap, gpu_backend, method):
    """P-value adjustment of a CuPy map equals NumPy, on the host."""
    pvalues = zmap.copy(data=sp_stats.norm.sf(zmap.values))
    expected = adjust_pvalues(pvalues, method=method)

    result = adjust_pvalues(gpu_backend.to_device(pvalues), method=method)

    assert isinstance(result.data, np.ndarray)
    assert_allclose(result.values, expected.values, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"method": "fdr_bh"},
        {"method": None, "threshold": 2.0, "cluster_threshold": 3},
    ],
    ids=["fdr", "cluster"],
)
def test_apply_statistical_threshold_matches_cpu(zmap, gpu_backend, kwargs):
    """Thresholding a CuPy map equals NumPy, on the host."""
    expected, expected_threshold = apply_statistical_threshold(zmap, **kwargs)

    result, threshold = apply_statistical_threshold(
        gpu_backend.to_device(zmap), **kwargs
    )

    assert isinstance(result.data, np.ndarray)
    assert_array_equal(result.values, expected.values)
    assert threshold == expected_threshold
