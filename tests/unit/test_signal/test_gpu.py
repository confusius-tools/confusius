"""Signal processing on CuPy data matches the NumPy reference and stays on the GPU."""

import numpy as np
import pytest
import xarray as xr
from numpy.testing import assert_allclose

import confusius.signal as sig
from confusius.xarray import create_voxeldata


@pytest.fixture
def signals(rng):
    """Drifting positive recording, long enough for zero-phase filtering.

    Parameters
    ----------
    rng : numpy.random.Generator
        Seeded random number generator.

    Returns
    -------
    xarray.DataArray
        `(time, k, j, i)` VoxelData array sampled at 2 Hz.
    """
    drift = np.linspace(0, 1, 120)[:, None, None, None]
    return create_voxeldata(
        rng.random((120, 2, 4, 5)) + 5 + drift,
        dims=("time", "k", "j", "i"),
        dt=0.5,
        spacing=(0.2, 0.1, 0.1),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def confounds(rng):
    """Three confound regressors for `signals`.

    Parameters
    ----------
    rng : numpy.random.Generator
        Seeded random number generator.

    Returns
    -------
    (time, confound) xarray.DataArray
        Confound regressors on the time axis of `signals`.
    """
    return xr.DataArray(
        rng.standard_normal((120, 3)),
        dims=("time", "confound"),
        coords={"time": 0.5 * np.arange(120)},
    )


@pytest.mark.parametrize(
    "process",
    [
        pytest.param(lambda s: sig.detrend(s, order=0), id="detrend-constant"),
        pytest.param(lambda s: sig.detrend(s, order=1), id="detrend-linear"),
        pytest.param(lambda s: sig.detrend(s, order=2), id="detrend-quadratic"),
        pytest.param(lambda s: sig.standardize(s), id="standardize-zscore"),
        pytest.param(lambda s: sig.standardize(s, method="psc"), id="standardize-psc"),
        pytest.param(
            lambda s: sig.filter_butterworth(s, low_cutoff=0.05, high_cutoff=0.5),
            id="butterworth",
        ),
        pytest.param(lambda s: sig.filter_cosine(s, low_cutoff=0.05), id="cosine"),
        pytest.param(
            lambda s: sig.clean(
                s, detrend_order=1, standardize_method="zscore", high_cutoff=0.5
            ),
            id="clean",
        ),
        pytest.param(
            lambda s: sig.censor_samples(
                s, xr.DataArray(np.arange(120) % 10 != 0, coords={"time": s.time})
            ),
            id="censor",
        ),
        *(
            pytest.param(
                lambda s, method=method: sig.interpolate_samples(
                    s,
                    xr.DataArray(np.arange(120) % 10 != 0, coords={"time": s.time}),
                    method=method,
                ),
                id=f"interpolate-{method}",
            )
            for method in ("linear", "nearest", "cubic", "pchip", "akima")
        ),
    ],
)
def test_signal_processing_matches_cpu(signals, gpu_backend, process):
    """Each signal function on CuPy data equals its NumPy result."""
    expected = process(signals)
    result = process(gpu_backend.to_device(signals))

    assert_allclose(
        gpu_backend.to_host(result), expected.values, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("confounds_on_gpu", [False, True], ids=["host", "gpu"])
def test_regress_confounds_matches_cpu(
    signals, confounds, gpu_backend, confounds_on_gpu
):
    """Confound regression on CuPy data equals NumPy, wherever the confounds live."""
    expected = sig.regress_confounds(signals, confounds)
    if confounds_on_gpu:
        import cupy as cp

        confounds = confounds.copy(data=cp.asarray(confounds.data))

    result = sig.regress_confounds(gpu_backend.to_device(signals), confounds)

    assert_allclose(
        gpu_backend.to_host(result), expected.values, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("mask_on_gpu", [False, True], ids=["host", "gpu"])
def test_compcor_matches_cpu(signals, gpu_backend, mask_on_gpu):
    """CompCor on CuPy data gives the NumPy components, signs included."""
    noise_mask = signals.isel(time=0, drop=True) > 5.5
    expected = sig.compute_compcor_confounds(
        signals, noise_mask=noise_mask, n_components=3, variance_threshold=0.5
    )

    result = sig.compute_compcor_confounds(
        gpu_backend.to_device(signals),
        noise_mask=gpu_backend.to_device(noise_mask) if mask_on_gpu else noise_mask,
        n_components=3,
        variance_threshold=0.5,
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-8)
    assert_allclose(
        result.explained_variance_ratio, expected.explained_variance_ratio, rtol=1e-8
    )


@pytest.mark.parametrize(
    "process",
    [
        pytest.param(sig.censor_samples, id="censor"),
        pytest.param(sig.interpolate_samples, id="interpolate"),
        pytest.param(
            lambda s, mask: sig.clean(
                s, sample_mask=mask, low_cutoff=0.05, high_cutoff=0.5
            ),
            id="clean",
        ),
    ],
)
@pytest.mark.parametrize("mask_on_gpu", [False, True], ids=["host", "gpu"])
def test_sample_mask_matches_cpu(signals, gpu_backend, process, mask_on_gpu):
    """Censoring CuPy data equals NumPy, wherever the sample mask lives."""
    # The first sample is censored, so that `clean` fills a boundary.
    mask = xr.DataArray(np.arange(120) % 10 != 0, coords={"time": signals.time})
    expected = process(signals, mask)
    if mask_on_gpu:
        mask = gpu_backend.to_device(mask)

    result = process(gpu_backend.to_device(signals), mask)

    assert_allclose(
        gpu_backend.to_host(result), expected.values, rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("n_confounds", [1, 3])
def test_clean_with_gpu_confounds_matches_cpu(
    signals, confounds, gpu_backend, n_confounds
):
    """Cleaning with confounds living on the GPU gives the result of their host copy."""
    confounds = confounds if n_confounds > 1 else confounds.isel(confound=0)
    expected = sig.clean(
        signals, confounds=confounds, low_cutoff=0.05, filter_method="cosine"
    )

    result = sig.clean(
        gpu_backend.to_device(signals),
        confounds=gpu_backend.to_device(confounds),
        low_cutoff=0.05,
        filter_method="cosine",
    )

    assert_allclose(
        gpu_backend.to_host(result), expected.values, rtol=1e-10, atol=1e-12
    )


def test_clean_ensure_finite_matches_cpu(signals, gpu_backend):
    """Non-finite samples of GPU signals are repaired as on the host."""
    signals = signals.copy(deep=True)
    # Leading, interior and trailing gaps exercise interpolation and both fills.
    signals.data[0, 0, 0, 0] = np.nan
    signals.data[40:43, 1, 2, 3] = np.inf
    signals.data[-1, 0, 1, 1] = np.nan
    expected = sig.clean(signals, ensure_finite=True, standardize_method=None)

    result = sig.clean(
        gpu_backend.to_device(signals), ensure_finite=True, standardize_method=None
    )

    assert_allclose(gpu_backend.to_host(result), expected.values, rtol=1e-10)


def test_interpolate_makima_rejects_gpu_data(signals, gpu_backend):
    """CuPy has no modified Akima interpolator, so `"makima"` fails clearly."""
    mask = xr.DataArray(np.arange(120) % 10 != 0, coords={"time": signals.time})

    with pytest.raises(ValueError, match="'makima' is not available for CuPy"):
        sig.interpolate_samples(
            gpu_backend.to_device(signals), mask, method="makima"
        ).compute()
