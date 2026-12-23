"""CuPy-backed IQ processing matches the NumPy reference and stays on the GPU."""

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_allclose

from confusius.iq import (
    process_iq_to_axial_velocity,
    process_iq_to_bmode,
    process_iq_to_power_doppler,
)
from confusius.iq.clutter_filters import compute_svd_cumulative_energy_threshold

CLUTTER_FILTERS = [
    pytest.param({"filter_method": "svd_indices", "low_cutoff": 2}, id="svd_indices"),
    pytest.param(
        {"filter_method": "svd_energy", "low_cutoff": 1.0, "high_cutoff": 50.0},
        id="svd_energy",
    ),
    pytest.param(
        {"filter_method": "svd_cumulative_energy", "high_cutoff": 100.0},
        id="svd_cumulative_energy",
    ),
    pytest.param(
        # Order 2 keeps the filter's default padding shorter than the 10-volume window.
        {"filter_method": "butterworth", "low_cutoff": 1.0, "butterworth_order": 2},
        id="butterworth",
    ),
]


@pytest.mark.parametrize("filter_kwargs", CLUTTER_FILTERS)
@pytest.mark.parametrize("masked", [False, True], ids=["unmasked", "masked"])
@pytest.mark.parametrize("stride", [10, 5], ids=["disjoint", "overlapping"])
def test_power_doppler_matches_cpu(
    sample_voxeldata_iq_dataarray, gpu_backend, filter_kwargs, masked, stride
):
    """Power Doppler on CuPy data equals the NumPy result for every clutter filter."""
    clutter_mask = None
    if masked:
        clutter_mask = sample_voxeldata_iq_dataarray.isel(time=0, drop=True).real > 0.3
    kwargs: dict[str, Any] = {
        **filter_kwargs,
        "clutter_window_width": 10,
        "clutter_window_stride": stride,
        "doppler_window_width": 5,
        "clutter_mask": clutter_mask,
    }

    expected = process_iq_to_power_doppler(sample_voxeldata_iq_dataarray, **kwargs)
    result = process_iq_to_power_doppler(
        gpu_backend.to_device(sample_voxeldata_iq_dataarray), **kwargs
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)


@pytest.mark.parametrize("svd_solver", ["evd_double", "svd_single", "evd_mixed"])
@pytest.mark.parametrize("few_voxels", [False, True], ids=["gram", "svd_fallback"])
def test_svd_solvers_match_cpu(
    sample_voxeldata_iq_dataarray, gpu_backend, svd_solver, few_voxels
):
    """Every SVD solver gives the NumPy power Doppler on CuPy data.

    A 3-voxel mask, under half the 10-volume window, takes the SVD fallback of the
    Gram eigendecomposition solvers.
    """
    iq = sample_voxeldata_iq_dataarray.astype(np.complex64)
    clutter_mask = None
    if few_voxels:
        clutter_mask = iq.isel(time=0, drop=True).real > 2
        clutter_mask[0, 0, :3] = True
    kwargs: dict[str, Any] = {
        "low_cutoff": 2,
        "clutter_window_width": 10,
        "clutter_mask": clutter_mask,
        "svd_solver": svd_solver,
    }

    expected = process_iq_to_power_doppler(iq, **kwargs)
    result = process_iq_to_power_doppler(gpu_backend.to_device(iq), **kwargs)

    rtol = 1e-10 if svd_solver == "evd_double" else 1e-4
    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=rtol)


@pytest.mark.parametrize("spatial_kernel", [1, 3])
def test_axial_velocity_matches_cpu(
    sample_voxeldata_iq_dataarray, gpu_backend, spatial_kernel
):
    """Axial velocity on CuPy data, with and without median filtering, equals NumPy."""
    kwargs: dict[str, Any] = {
        "filter_method": "svd_indices",
        "low_cutoff": 2,
        "clutter_window_width": 10,
        "spatial_kernel": spatial_kernel,
    }

    expected = process_iq_to_axial_velocity(sample_voxeldata_iq_dataarray, **kwargs)
    result = process_iq_to_axial_velocity(
        gpu_backend.to_device(sample_voxeldata_iq_dataarray), **kwargs
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)


def test_bmode_matches_cpu(sample_voxeldata_iq_dataarray, gpu_backend):
    """B-mode on CuPy data equals the NumPy result."""
    expected = process_iq_to_bmode(sample_voxeldata_iq_dataarray, bmode_window_width=5)
    result = process_iq_to_bmode(
        gpu_backend.to_device(sample_voxeldata_iq_dataarray), bmode_window_width=5
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-12)


def test_cumulative_energy_threshold_matches_cpu(
    sample_voxeldata_iq_dataarray, gpu_backend
):
    """The cumulative-energy threshold on CuPy data equals the NumPy result."""
    expected = compute_svd_cumulative_energy_threshold(
        sample_voxeldata_iq_dataarray, 2, window_width=10
    ).compute()
    result = compute_svd_cumulative_energy_threshold(
        gpu_backend.to_device(sample_voxeldata_iq_dataarray), 2, window_width=10
    ).compute()

    assert type(result).__module__.startswith("cupy")
    assert_allclose(float(result), float(np.asarray(expected)), rtol=1e-10)


def test_eager_gpu_recording_is_not_copied(sample_voxeldata_iq_dataarray, gpu_backend):
    """Chunking an in-memory CuPy recording does not duplicate it on the GPU."""
    if gpu_backend.lazy:
        pytest.skip("Only in-memory recordings can skip the Dask copy.")
    import cupy as cp

    gpu_iq = gpu_backend.to_device(sample_voxeldata_iq_dataarray)
    pool = cp.get_default_memory_pool()
    used_before = pool.used_bytes()

    # Keeping the lazy result alive keeps any copy held by its graph allocated.
    result = process_iq_to_bmode(gpu_iq, bmode_window_width=5)

    assert result.chunks is not None
    assert pool.used_bytes() - used_before < gpu_iq.nbytes


@pytest.mark.parametrize("svd_solver", ["evd_double", "svd_single", "evd_mixed"])
def test_non_finite_gpu_iq_raises(
    sample_voxeldata_iq_dataarray, gpu_backend, svd_solver
):
    """A NaN sample on the GPU raises like on the CPU instead of yielding NaN output."""
    iq = sample_voxeldata_iq_dataarray.copy(deep=True)
    iq.data[3, 0, 0, 0] = np.nan
    gpu_iq = gpu_backend.to_device(iq)

    power_doppler = process_iq_to_power_doppler(
        gpu_iq,
        low_cutoff=2,
        clutter_window_width=10,
        doppler_window_width=5,
        svd_solver=svd_solver,
    )
    with pytest.raises(ValueError, match="infs or NaNs"):
        power_doppler.compute()

    threshold = compute_svd_cumulative_energy_threshold(gpu_iq, 2, window_width=10)
    with pytest.raises(ValueError, match="infs or NaNs"):
        threshold.compute()


def test_power_doppler_accepts_gpu_clutter_mask(
    sample_voxeldata_iq_dataarray, gpu_backend
):
    """A CuPy-backed clutter mask gives the same result as its NumPy counterpart."""
    kwargs: dict[str, Any] = {
        "low_cutoff": 2,
        "clutter_window_width": 10,
        "doppler_window_width": 5,
    }
    gpu_iq = gpu_backend.to_device(sample_voxeldata_iq_dataarray)
    mask = sample_voxeldata_iq_dataarray.isel(time=0, drop=True).real > 0.3
    gpu_mask = gpu_iq.isel(time=0, drop=True).real > 0.3

    expected = process_iq_to_power_doppler(
        sample_voxeldata_iq_dataarray, clutter_mask=mask, **kwargs
    )
    result = process_iq_to_power_doppler(gpu_iq, clutter_mask=gpu_mask, **kwargs)

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)
