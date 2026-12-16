"""Shared fixtures for IQ processing tests."""

import numpy as np
import pytest
import xarray as xr

from confusius.xarray import create_voxeldata


@pytest.fixture
def sample_voxeldata_iq_block_4d(sample_voxeldata_iq_3dt):
    """Raw `(time, k, j, i)` complex samples of the shared `sample_voxeldata_iq_3dt`.

    Shape: (10, 4, 6, 8), matching the shared `spatial_mask` fixture.
    """
    return sample_voxeldata_iq_3dt.values


@pytest.fixture
def sample_voxeldata_iq_block_4d_long(rng):
    """Create a `(time, k, j, i)` IQ block with a long time axis for Butterworth tests.

    Shape: (100, 4, 6, 8) - enough samples for Butterworth filter padding.
    The filter needs at least ntaps * 3 samples (typically ~27 for order 4).
    """
    shape = (100, 4, 6, 8)
    return rng.random(shape) + 1j * rng.random(shape)


@pytest.fixture
def sample_voxeldata_iq_dataarray(rng):
    """Create sample xarray DataArray with IQ data.

    Shape: (20, 4, 6, 8) with canonical `(time, k, j, i)` coordinates and linked
    world `z/y/x` coordinates.
    """
    shape = (20, 4, 6, 8)
    data = rng.random(shape) + 1j * rng.random(shape)

    return create_voxeldata(
        data,
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(
            np.arange(20) * 0.1,
            dims=("time",),
            attrs={
                "units": "s",
                "volume_acquisition_duration": 0.1,
                "volume_acquisition_reference": "start",
            },
        ),
        attrs={
            "compound_sampling_frequency": 10.0,
            "transmit_frequency": 15.625e6,
            "beamforming_sound_velocity": 1540.0,
        },
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def mismatched_spatial_mask_xarray(spatial_mask):
    """Boolean spatial mask with valid geometry but `k` shifted by one voxel."""
    # Cropping a larger mask keeps world coordinates consistent with the `k` labels.
    padded = np.concatenate([spatial_mask[:1], spatial_mask])
    return create_voxeldata(
        padded,
        dims=("k", "j", "i"),
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
    ).isel(k=slice(1, None))


@pytest.fixture
def sample_spatial_mask_xarray(rng, sample_voxeldata_iq_dataarray):
    """Create a boolean spatial mask matching sample_voxeldata_iq_dataarray.

    Shape: (k=4, j=6, i=8) with coordinates matching sample_voxeldata_iq_dataarray.
    """
    k = sample_voxeldata_iq_dataarray.sizes["k"]
    j = sample_voxeldata_iq_dataarray.sizes["j"]
    i = sample_voxeldata_iq_dataarray.sizes["i"]
    return sample_voxeldata_iq_dataarray.isel(time=0, drop=True).copy(
        data=rng.random((k, j, i)) > 0.5
    )
