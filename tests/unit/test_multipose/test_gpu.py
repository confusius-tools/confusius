"""Multi-pose stacking and consolidation keep CuPy data on the GPU."""

from numpy.testing import assert_array_equal

from confusius.multipose import consolidate_poses, stack_poses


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
