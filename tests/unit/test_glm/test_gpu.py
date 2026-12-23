"""GLM fitting and contrasts on CuPy data match the NumPy reference."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from confusius.glm import FirstLevelModel, SecondLevelModel

OUTPUT_TYPES = ("zscore", "statistic", "pvalue", "effect", "variance")
"""Every first-level output type, checked for each fit."""


@pytest.fixture
def activated_data(fusi_data, events):
    """`fusi_data` with an A-locked response, so contrasts are far from zero.

    Parameters
    ----------
    fusi_data : xarray.DataArray
        Small `(time, k, j, i)` VoxelData array.
    events : pandas.DataFrame
        Two-condition event table.

    Returns
    -------
    xarray.DataArray
        Data with a boxcar response to condition A in half of the voxels.
    """
    response = np.zeros(fusi_data.sizes["time"])
    for onset in events.loc[events.trial_type == "A", "onset"]:
        response[(fusi_data.time.values >= onset) & (fusi_data.time < onset + 4)] = 1
    data = fusi_data.copy()
    data[:, 0] += 2 * response[:, None, None]
    return data


@pytest.mark.parametrize("noise_model", ["ols", "ar1", "ar2"])
@pytest.mark.parametrize("contrast", ["A - B", np.eye(3)[:2]], ids=["t", "F"])
def test_first_level_contrasts_match_cpu(
    activated_data, events, gpu_backend, noise_model, contrast
):
    """Every first-level output on CuPy data equals NumPy and stays on the GPU."""
    expected = FirstLevelModel(noise_model=noise_model).fit(
        activated_data, events=events
    )
    result = FirstLevelModel(noise_model=noise_model).fit(
        gpu_backend.to_device(activated_data), events=events
    )

    for output_type in OUTPUT_TYPES:
        assert_allclose(
            gpu_backend.to_host(
                result.compute_contrast(contrast, output_type=output_type),
                keeps_laziness=False,
            ),
            expected.compute_contrast(contrast, output_type=output_type).values,
            rtol=1e-8,
            atol=1e-12,
            err_msg=output_type,
        )


def test_first_level_with_gpu_confounds_matches_cpu(
    activated_data, events, gpu_backend
):
    """Confounds living on the GPU give the contrast of their host copy."""
    confounds = xr.DataArray(
        np.random.default_rng(0).standard_normal((activated_data.sizes["time"], 2)),
        dims=("time", "confound"),
        coords={"time": activated_data.time},
    )
    expected = FirstLevelModel().fit(activated_data, events=events, confounds=confounds)

    result = FirstLevelModel().fit(
        gpu_backend.to_device(activated_data),
        events=events,
        confounds=gpu_backend.to_device(confounds),
    )

    assert_allclose(
        gpu_backend.to_host(result.compute_contrast("A - B"), keeps_laziness=False),
        expected.compute_contrast("A - B").values,
        rtol=1e-8,
        atol=1e-12,
    )


def test_first_level_multiple_runs_match_cpu(activated_data, events, gpu_backend):
    """Fixed-effects combination of CuPy runs equals NumPy."""
    runs = [activated_data, activated_data * 0.5 + 1]
    expected = FirstLevelModel().fit(runs, events=[events, events])

    result = FirstLevelModel().fit(
        [gpu_backend.to_device(run) for run in runs], events=[events, events]
    )

    assert_allclose(
        gpu_backend.to_host(result.compute_contrast("A"), keeps_laziness=False),
        expected.compute_contrast("A").values,
        rtol=1e-8,
    )


def test_first_level_diagnostics_stay_on_gpu(activated_data, events, gpu_backend):
    """Residuals and predictions of a CuPy fit equal NumPy and stay on the GPU."""
    import cupy as cp

    expected = FirstLevelModel(minimize_memory=False).fit(activated_data, events=events)
    result = FirstLevelModel(minimize_memory=False).fit(
        gpu_backend.to_device(activated_data), events=events
    )

    for name in ["residuals", "predicted", "mse"]:
        values = getattr(result.results_[0], name)
        assert isinstance(values, cp.ndarray)
        assert_allclose(
            values.get(), getattr(expected.results_[0], name), rtol=1e-8, atol=1e-12
        )


def test_second_level_matches_cpu(spatial_maps, gpu_backend):
    """A group-level contrast of CuPy maps equals NumPy and stays on the GPU."""
    expected = SecondLevelModel().fit(spatial_maps).compute_contrast()

    result = (
        SecondLevelModel()
        .fit([gpu_backend.to_device(spatial_map) for spatial_map in spatial_maps])
        .compute_contrast()
    )

    assert_allclose(
        gpu_backend.to_host(result, keeps_laziness=False), expected.values, rtol=1e-8
    )
