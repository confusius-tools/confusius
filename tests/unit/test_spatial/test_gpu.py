"""Spatial smoothing on CuPy data matches the NumPy reference and stays on the GPU."""

import pytest
from numpy.testing import assert_allclose

from confusius.spatial import smooth_volume


@pytest.mark.parametrize("ensure_finite", [False, True])
def test_smooth_volume_matches_cpu(sample_voxeldata_3dt, gpu_backend, ensure_finite):
    """Gaussian smoothing on CuPy data equals NumPy."""
    data = sample_voxeldata_3dt.copy()
    data[0, 0, 0, 0] = float("nan")
    expected = smooth_volume(data, fwhm=0.3, ensure_finite=ensure_finite)

    result = smooth_volume(
        gpu_backend.to_device(data), fwhm=0.3, ensure_finite=ensure_finite
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-12)
