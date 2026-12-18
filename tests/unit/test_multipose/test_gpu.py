"""Multi-pose functions keep CuPy data on the GPU."""

import pytest
from numpy.testing import assert_allclose, assert_array_equal

from confusius.multipose import (
    consolidate_poses,
    correct_slice_timings,
    stack_poses,
)


def test_consolidate_poses_matches_cpu(scan_4d, gpu_backend):
    """Consolidating CuPy poses gives the NumPy volume, still on the GPU."""
    scan = scan_4d.load()
    expected = consolidate_poses(scan)

    result = consolidate_poses(gpu_backend.to_device(scan))

    assert_array_equal(gpu_backend.to_host(result), expected.values)


def test_stack_poses_matches_cpu(sample_voxeldata_3dt, gpu_backend):
    """Stacking CuPy poses gives the NumPy stack, still on the GPU."""
    expected = stack_poses([sample_voxeldata_3dt, sample_voxeldata_3dt + 1])

    data = gpu_backend.to_device(sample_voxeldata_3dt)
    result = stack_poses([data, data + 1])

    assert_array_equal(gpu_backend.to_host(result), expected.values)


@pytest.mark.parametrize("timing", ["slice_time", "time"])
@pytest.mark.parametrize("method", ["linear", "cubic"])
def test_correct_slice_timings_matches_cpu(
    scan_4d, consolidated_scan_4d, gpu_backend, timing, method
):
    """Slice-timing correction of CuPy data equals NumPy, from either timing coord."""
    scan = (consolidated_scan_4d if timing == "slice_time" else scan_4d).load()
    expected = correct_slice_timings(scan, method=method)

    result = correct_slice_timings(gpu_backend.to_device(scan), method=method)

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)
