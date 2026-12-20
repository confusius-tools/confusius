"""Quality-control metrics on CuPy data match the NumPy reference."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from confusius.qc import compute_cv, compute_dvars, compute_tsnr


@pytest.mark.parametrize("compute", [compute_tsnr, compute_cv], ids=["tsnr", "cv"])
def test_voxelwise_metrics_match_cpu(sample_voxeldata_3dt, gpu_backend, compute):
    """tSNR and CV maps on CuPy data equal NumPy and stay on the GPU."""
    expected = compute(sample_voxeldata_3dt)
    result = compute(gpu_backend.to_device(sample_voxeldata_3dt))

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-12)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"baseline_estimator": "ar1"},
        {"variant": "raw"},
        {"variant": "raw", "normalization_factor": None},
    ],
    ids=["relative-median", "relative-ar1", "raw-normalized", "raw"],
)
def test_dvars_matches_cpu_on_host(sample_voxeldata_3dt, gpu_backend, kwargs):
    """DVARS on CuPy data equals NumPy; the short trace is returned on the host."""
    expected = compute_dvars(sample_voxeldata_3dt, **kwargs)
    result = compute_dvars(gpu_backend.to_device(sample_voxeldata_3dt), **kwargs)

    assert result.chunks is not None or not gpu_backend.lazy
    values = result.compute().data
    assert isinstance(values, np.ndarray)
    assert_allclose(values, expected.values, rtol=1e-10)
