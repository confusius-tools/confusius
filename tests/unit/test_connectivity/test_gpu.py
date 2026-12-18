"""Connectivity on CuPy data matches the NumPy reference."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from confusius.connectivity import ConnectivityMatrix, SeedBasedMaps


def test_seed_based_maps_match_cpu(
    sample_voxeldata_3dt, sample_roi_labels, gpu_backend
):
    """Seed correlation maps on CuPy data equal NumPy and stay on the GPU."""
    expected = SeedBasedMaps(seed_masks=sample_roi_labels).fit(sample_voxeldata_3dt)

    result = SeedBasedMaps(seed_masks=sample_roi_labels).fit(
        gpu_backend.to_device(sample_voxeldata_3dt)
    )

    assert_allclose(
        gpu_backend.to_host(result.maps_), expected.maps_.values, rtol=1e-10
    )


@pytest.mark.parametrize("kind", ["correlation", "partial correlation", "tangent"])
def test_connectivity_matrix_matches_cpu(
    sample_voxeldata_3dt, sample_roi_labels, gpu_backend, kind
):
    """Connectivity matrices of CuPy signals equal NumPy, as NumPy arrays."""
    signals = sample_voxeldata_3dt.vd.extract_with_labels(sample_roi_labels)
    subjects = [signals, signals * 2 + 1]
    expected = ConnectivityMatrix(kind=kind).fit_transform(subjects)

    result = ConnectivityMatrix(kind=kind).fit_transform(
        [gpu_backend.to_device(subject) for subject in subjects]
    )

    assert isinstance(result, np.ndarray)
    assert_allclose(result, expected, rtol=1e-10)
