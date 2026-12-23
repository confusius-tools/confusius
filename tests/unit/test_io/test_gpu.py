"""CuPy-backed arrays are saved without copying them to the host first."""

import pytest
import xarray as xr

import confusius as cf


@pytest.mark.parametrize("extension", [".nii.gz", ".zarr"])
def test_save_gpu_data_round_trips(
    sample_voxeldata_3dt, gpu_backend, tmp_path, extension
):
    """A file saved from CuPy data loads back as the file saved from NumPy data."""
    # The same filename in two directories, since NIfTI arrays are named after it.
    host_path = tmp_path / "host" / f"data{extension}"
    gpu_path = tmp_path / "gpu" / f"data{extension}"
    host_path.parent.mkdir()
    gpu_path.parent.mkdir()
    cf.save(sample_voxeldata_3dt, host_path)

    cf.save(gpu_backend.to_device(sample_voxeldata_3dt), gpu_path)

    xr.testing.assert_identical(
        cf.load(gpu_path).compute(), cf.load(host_path).compute()
    )
