"""IQ processing takes its CuPy code path on CUDA arrays, checked without a GPU.

NumPy stands in for CuPy (see the `cupy_stand_in` fixture), so these tests run in CI.
They check that the GPU dispatch reproduces the NumPy results; `test_gpu.py` runs the
same comparisons with real CuPy arrays on a device.
"""

import pytest
from numpy.testing import assert_allclose

from confusius.iq import (
    process_iq_to_axial_velocity,
    process_iq_to_bmode,
    process_iq_to_power_doppler,
)


@pytest.mark.parametrize(
    ("process", "kwargs"),
    [
        (
            process_iq_to_power_doppler,
            {"filter_method": "svd_indices", "low_cutoff": 2},
        ),
        (
            process_iq_to_power_doppler,
            {"filter_method": "butterworth", "low_cutoff": 1.0, "butterworth_order": 2},
        ),
        (process_iq_to_axial_velocity, {"low_cutoff": 2, "spatial_kernel": 3}),
        (process_iq_to_bmode, {}),
    ],
    ids=["power_doppler-svd", "power_doppler-butterworth", "axial_velocity", "bmode"],
)
def test_gpu_dispatch_matches_cpu(
    sample_voxeldata_iq_dataarray, cupy_stand_in, process, kwargs
):
    """The CuPy code path gives the NumPy results."""
    window = (
        {"bmode_window_width": 5}
        if process is process_iq_to_bmode
        else {"clutter_window_width": 10}
    )
    expected = process(sample_voxeldata_iq_dataarray, **window, **kwargs)

    result = process(cupy_stand_in(sample_voxeldata_iq_dataarray), **window, **kwargs)

    assert_allclose(result.values, expected.values, rtol=1e-12)
