"""Tests for CompCor functions."""

import dask.array as da
import numpy as np
import numpy.typing as npt
import pytest
import scipy.signal
import xarray as xr
from numpy.testing import assert_allclose

from confusius.multipose.timing import build_consolidated_time_coordinate
from confusius.signal import compute_compcor_confounds


def _create_mask_like(data: xr.DataArray, mask_values: npt.ArrayLike) -> xr.DataArray:
    """Create a mask with the dimensions and coordinates of `data`.

    Parameters
    ----------
    data : xarray.DataArray
        Array whose dimensions and coordinates the mask takes.
    mask_values : array-like
        Mask values, shaped like `data`.

    Returns
    -------
    xarray.DataArray
        The mask.
    """
    return xr.DataArray(mask_values, dims=data.dims, coords=data.coords)


def _reference_compcor(
    signals: npt.NDArray[np.floating],
    selected_voxels: npt.NDArray[np.bool_],
    n_components: int,
    detrend: bool = False,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Compute CompCor components with a full NumPy SVD of the z-scored noise signals.

    Parameters
    ----------
    signals : (time, voxel) numpy.ndarray
        Signals to select noise voxels from.
    selected_voxels : (voxel,) numpy.ndarray
        Boolean selection of the noise voxels.
    n_components : int
        Number of components to keep.
    detrend : bool, default: False
        Whether to linearly detrend the noise signals first.

    Returns
    -------
    components : (time, n_components) numpy.ndarray
        Top left singular vectors.
    explained_variance_ratio : (n_components,) numpy.ndarray
        Share of the total variance explained by each component.
    """
    noise_signals = signals[:, selected_voxels]
    if detrend:
        noise_signals = scipy.signal.detrend(noise_signals, axis=0)
    noise_signals = noise_signals - noise_signals.mean(axis=0)
    noise_signals = noise_signals / noise_signals.std(axis=0)
    U, s, _ = np.linalg.svd(noise_signals, full_matrices=False)
    return U[:, :n_components], s[:n_components] ** 2 / np.sum(s**2)


def _assert_components_match(
    components: xr.DataArray,
    expected: npt.NDArray[np.floating],
    expected_ratio: npt.NDArray[np.floating] | None = None,
    atol: float = 1e-8,
) -> None:
    """Assert that components equal the expected ones up to the sign of each column.

    Parameters
    ----------
    components : (time, component) xarray.DataArray
        CompCor components under test.
    expected : (time, component) numpy.ndarray
        Reference components.
    expected_ratio : (component,) numpy.ndarray, optional
        Reference explained variance ratios. If not provided, they are not compared.
    atol : float, default: 1e-8
        Absolute tolerance on the components.
    """
    values = np.asarray(components.values)
    # Singular vectors are defined up to sign.
    signs = np.sign(np.sum(values * expected, axis=0))
    assert_allclose(values * signs, expected, atol=atol)
    if expected_ratio is not None:
        assert_allclose(
            components.coords["explained_variance_ratio"].values,
            expected_ratio,
            rtol=1e-8,
        )


@pytest.mark.parametrize(
    ("n_time", "use_noise_mask", "variance_threshold", "detrend"),
    [
        (100, True, None, False),
        (100, False, 0.5, False),
        (100, True, 0.5, False),
        (100, True, None, True),
        (20, True, None, False),
    ],
    ids=["acompcor", "tcompcor", "hybrid", "detrended", "fewer_timepoints_than_voxels"],
)
def test_compute_compcor_matches_reference_svd(
    make_sample_timeseries, n_time, use_noise_mask, variance_threshold, detrend
):
    """Components are the top left singular vectors of the z-scored noise voxels.

    aCompCor selects voxels with a mask, tCompCor the highest-variance ones, and the
    hybrid the highest-variance voxels inside the mask.
    """
    n_voxels = 50
    signals = make_sample_timeseries(n_time=n_time, n_voxels=n_voxels)
    # Varying voxel variances give tCompCor a meaningful selection; a drift gives
    # detrending something to remove.
    signals = signals * (np.arange(1, n_voxels + 1) * 0.1)
    signals = signals + np.linspace(-2.0, 2.0, n_time)[:, None]
    mask_values = np.zeros(n_voxels, dtype=bool)
    mask_values[:30] = True

    components = compute_compcor_confounds(
        signals,
        noise_mask=_create_mask_like(signals.isel(time=0), mask_values)
        if use_noise_mask
        else None,
        variance_threshold=variance_threshold,
        n_components=5,
        detrend=detrend,
    )

    selected_voxels = mask_values if use_noise_mask else np.ones(n_voxels, dtype=bool)
    if variance_threshold is not None:
        variances = signals.values[:, selected_voxels].var(axis=0)
        selected_voxels = selected_voxels.copy()
        selected_voxels[selected_voxels] = variances >= np.quantile(
            variances, 1 - variance_threshold
        )
    expected, expected_ratio = _reference_compcor(
        signals.values, selected_voxels, 5, detrend=detrend
    )
    _assert_components_match(components, expected, expected_ratio)
    assert_allclose(components.coords["time"], signals.coords["time"])


def test_compute_compcor_voxeldata_acompcor(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """aCompCor on a `(time, k, j, i)` array selects the voxels of a VoxelData mask."""
    noise_mask = make_sample_voxeldata_mask()
    noise_mask.values[1:3, 2:4, 3:5] = True

    components = compute_compcor_confounds(
        sample_voxeldata_3dt, noise_mask=noise_mask, n_components=3
    )

    flattened = sample_voxeldata_3dt.values.reshape(
        sample_voxeldata_3dt.sizes["time"], -1
    )
    _assert_components_match(
        components, *_reference_compcor(flattened, noise_mask.values.ravel(), 3)
    )


def test_compute_compcor_voxeldata_tcompcor(sample_voxeldata_3dt):
    """tCompCor on a `(time, k, j, i)` array selects the highest-variance voxels."""
    components = compute_compcor_confounds(
        sample_voxeldata_3dt, variance_threshold=0.2, n_components=3
    )

    flattened = sample_voxeldata_3dt.values.reshape(
        sample_voxeldata_3dt.sizes["time"], -1
    )
    variances = flattened.var(axis=0)
    _assert_components_match(
        components,
        *_reference_compcor(flattened, variances >= np.quantile(variances, 0.8), 3),
    )


@pytest.mark.parametrize("region_id", [1009, 1008])
def test_compute_compcor_integer_label_mask(make_sample_timeseries, region_id):
    """Integer single-label masks ({0, region_id}) must select only in-region voxels.

    `Atlas.get_masks` returns integer masks whose foreground voxels carry the region
    id rather than `True`. The selection must be identical to the equivalent boolean
    mask and must not fall back to selecting every voxel. Both odd and even region ids
    are checked because a bitwise (rather than logical) AND is parity-dependent.
    """
    signals = make_sample_timeseries(n_time=100, n_voxels=50)

    int_values = np.zeros(50, dtype=np.int32)
    int_values[10:20] = region_id
    int_mask = _create_mask_like(signals.isel(time=0), int_values)
    bool_mask = _create_mask_like(signals.isel(time=0), int_values.astype(bool))

    from_int = compute_compcor_confounds(signals, noise_mask=int_mask, n_components=3)
    from_bool = compute_compcor_confounds(signals, noise_mask=bool_mask, n_components=3)
    explicit = compute_compcor_confounds(
        signals.isel(space=slice(10, 20)),
        noise_mask=_create_mask_like(
            signals.isel(time=0, space=slice(10, 20)), np.ones(10, dtype=bool)
        ),
        n_components=3,
    )

    assert from_int.shape == (100, 3)
    # Absolute value guards against arbitrary SVD sign flips.
    assert_allclose(np.abs(from_int.values), np.abs(from_bool.values))
    assert_allclose(np.abs(from_int.values), np.abs(explicit.values))


@pytest.mark.parametrize(
    ("make_kwargs", "message"),
    [
        (lambda mask: {}, "Must specify at least one"),
        (lambda mask: {"variance_threshold": 0.0}, "must be in range"),
        (lambda mask: {"variance_threshold": 1.0}, "must be in range"),
        (lambda mask: {"variance_threshold": -0.1}, "must be in range"),
        (lambda mask: {"noise_mask": mask, "n_components": 0}, "must be positive"),
        (lambda mask: {"noise_mask": mask, "n_components": -1}, "must be positive"),
        (
            lambda mask: {"noise_mask": mask.isel(space=slice(0, 30))},
            "has size 30, expected 50",
        ),
        (lambda mask: {"noise_mask": mask & False}, "No voxels selected"),
        (
            lambda mask: {"noise_mask": mask & (mask.space < 3)},
            "less than n_components",
        ),
    ],
    ids=[
        "no_selection",
        "zero_variance_threshold",
        "unit_variance_threshold",
        "negative_variance_threshold",
        "zero_components",
        "negative_components",
        "mask_size_mismatch",
        "empty_mask",
        "fewer_voxels_than_components",
    ],
)
def test_compute_compcor_rejects_invalid_arguments(
    make_sample_timeseries, make_kwargs, message
):
    """Invalid voxel selections and component counts are rejected."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    mask = _create_mask_like(signals.isel(time=0), np.ones(50, dtype=bool))

    with pytest.raises(ValueError, match=message):
        compute_compcor_confounds(signals, **{"n_components": 5} | make_kwargs(mask))


@pytest.mark.parametrize(
    ("make_invalid", "message"),
    [
        (lambda signals: signals.rename(time="sample"), "must have a 'time' dimension"),
        (lambda signals: signals.isel(time=[0]), "more than 1 timepoint"),
        (
            lambda signals: signals.chunk({"time": 50}),
            "chunked along the 'time' dimension",
        ),
        (
            lambda signals: signals.where(signals.space >= 50, 2.0),
            "All voxels have variance below tolerance",
        ),
    ],
    ids=["no_time_dimension", "single_timepoint", "chunked_time", "constant_voxels"],
)
def test_compute_compcor_rejects_invalid_signals(
    make_sample_timeseries, make_invalid, message
):
    """Signals without a usable time series or with only constant voxels are rejected."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    noise_mask = _create_mask_like(signals.isel(time=0), np.ones(50, dtype=bool))

    with pytest.raises(ValueError, match=message):
        compute_compcor_confounds(
            make_invalid(signals), noise_mask=noise_mask, n_components=2
        )


def test_compute_compcor_mask_rejects_subset_dims(sample_voxeldata_3dt):
    """A mask missing one of data's native voxel dims is rejected upfront."""
    noise_mask = xr.DataArray(
        np.ones(
            (sample_voxeldata_3dt.sizes["k"], sample_voxeldata_3dt.sizes["j"]),
            dtype=bool,
        ),
        dims=["k", "j"],
        coords={
            "k": sample_voxeldata_3dt.coords["k"],
            "j": sample_voxeldata_3dt.coords["j"],
        },
    )

    with pytest.raises(
        ValueError, match="native voxel dimensions|missing voxel dimension"
    ):
        compute_compcor_confounds(
            sample_voxeldata_3dt,
            noise_mask=noise_mask,
            n_components=3,
        )


def test_compute_compcor_ignores_zero_variance_voxels(make_sample_timeseries):
    """Constant voxels are dropped before CompCor SVD."""
    signals = make_sample_timeseries(n_time=100, n_voxels=10)
    signals.values[:, :3] = 5.0

    all_voxels_mask = _create_mask_like(
        signals.isel(time=0), np.ones(signals.sizes["space"], dtype=bool)
    )
    varying_voxels = signals.isel(space=slice(3, None))
    varying_mask = _create_mask_like(
        varying_voxels.isel(time=0), np.ones(varying_voxels.sizes["space"], dtype=bool)
    )

    result = compute_compcor_confounds(
        signals,
        noise_mask=all_voxels_mask,
        n_components=3,
        detrend=False,
    )
    expected = compute_compcor_confounds(
        varying_voxels,
        noise_mask=varying_mask,
        n_components=3,
        detrend=False,
    )

    assert_allclose(np.abs(result.values), np.abs(expected.values))


def test_compute_compcor_dask_matches_reference_svd(make_sample_timeseries):
    """Dask-backed signals give lazy components equal to the reference SVD."""
    signals = make_sample_timeseries(n_time=100, n_voxels=50)
    noise_mask = _create_mask_like(signals.isel(time=0), np.ones(50, dtype=bool))

    components = compute_compcor_confounds(
        signals.chunk({"time": -1, "space": 10}), noise_mask=noise_mask, n_components=5
    )

    assert isinstance(components.data, da.Array)
    _assert_components_match(
        components.compute(),
        *_reference_compcor(signals.values, np.ones(50, dtype=bool), 5),
    )


@pytest.mark.parametrize("chunks", [None, {"time": -1, "space": 500}])
def test_compute_compcor_randomized_svd_matches_reference_and_is_reproducible(
    rng, chunks
):
    """Above the size gate, randomized SVD still finds the top components, repeatably.

    Large inputs keeping few components switch to a seeded randomized SVD (NumPy or
    Dask). Built from a known, well-separated ground-truth spectrum plus a small noise
    floor: with no real spectral gap, individual singular vectors are numerically
    ill-defined, so a meaningful comparison needs one.
    """
    # 100 * 3000 exceeds the 500 * 500 size gate, and 5 components stay below 80% of
    # the 100 timepoints.
    n_time, n_voxels, n_components = 100, 3000, 5
    u_true, _ = np.linalg.qr(rng.standard_normal((n_time, n_components)))
    v_true, _ = np.linalg.qr(rng.standard_normal((n_voxels, n_components)))
    values = u_true @ np.diag([50.0, 40.0, 30.0, 20.0, 10.0]) @ v_true.T
    values += 0.01 * rng.standard_normal((n_time, n_voxels))
    signals = xr.DataArray(
        values,
        dims=["time", "space"],
        coords={"time": np.arange(n_time) * 0.1, "space": np.arange(n_voxels)},
    )
    if chunks is not None:
        signals = signals.chunk(chunks)
    noise_mask = _create_mask_like(signals.isel(time=0), np.ones(n_voxels, dtype=bool))

    first = compute_compcor_confounds(
        signals, noise_mask=noise_mask, n_components=n_components
    ).compute()
    second = compute_compcor_confounds(
        signals, noise_mask=noise_mask, n_components=n_components
    ).compute()

    expected, expected_ratio = _reference_compcor(
        values, np.ones(n_voxels, dtype=bool), n_components
    )
    _assert_components_match(first, expected, atol=1e-4)
    assert_allclose(
        first.coords["explained_variance_ratio"].values, expected_ratio, rtol=1e-3
    )
    xr.testing.assert_identical(first, second)


@pytest.mark.parametrize("chunks", [None, {"space": 2}], ids=["eager", "dask"])
def test_compute_compcor_component_with_tied_peaks(chunks):
    """A component whose largest entries tie with opposite signs is not zeroed."""
    n_time = 8
    wave = np.tile([-1.0, 1.0], n_time // 2)
    signals = xr.DataArray(
        wave[:, None] * np.array([1.0, -2.0, 3.0, 0.5]),
        dims=["time", "space"],
        coords={"time": np.arange(n_time) * 0.1, "space": np.arange(4)},
    )
    mask = xr.DataArray(np.ones(4, dtype=bool), coords={"space": signals.space})
    if chunks is not None:
        signals = signals.chunk(chunks)

    components = compute_compcor_confounds(
        signals, noise_mask=mask, n_components=1, detrend=False
    )

    # The first of the tied entries is made positive.
    assert_allclose(components.values[:, 0], -wave / np.sqrt(n_time), atol=1e-12)


def test_compute_compcor_explained_variance_ratio():
    """Test explained variance ratio against known ground truth.

    Creates synthetic data from orthogonal components with known singular values,
    then verifies that the computed variance ratios match the expected values.
    """
    n_time = 100
    n_voxels = 20
    n_components = 3

    rng = np.random.default_rng(42)

    # Create orthonormal temporal components (columns of U in SVD)
    U_basis = rng.normal(size=(n_time, n_components))
    U_basis, _ = np.linalg.qr(U_basis)

    # Create orthonormal voxel loadings (columns of V in SVD)
    V_basis = rng.normal(size=(n_voxels, n_components))
    V_basis, _ = np.linalg.qr(V_basis)

    # Set specific singular values to control variance contributions
    singular_values = np.array([10.0, 5.0, 2.0])

    # Construct signals: X = U @ diag(s) @ V^T
    signals_data = U_basis @ np.diag(singular_values) @ V_basis.T

    signals = xr.DataArray(
        signals_data,
        dims=["time", "space"],
        coords={"time": np.arange(n_time) * 0.1, "space": np.arange(n_voxels)},
    )

    # Our function standardizes (z-score) before PCA, so we need to compute
    # expected variance ratio after standardization
    signals_centered = signals - signals.mean(dim="time")
    signals_std = signals_centered / signals_centered.std(dim="time")

    # Compute expected variance ratio via SVD
    _, s, _ = np.linalg.svd(signals_std.values, full_matrices=False)
    expected_ratio = (s[:n_components] ** 2) / (s**2).sum()

    # Test with all voxels
    mask = xr.DataArray(
        np.ones(n_voxels, dtype=bool),
        dims=["space"],
        coords={"space": np.arange(n_voxels)},
    )

    components = compute_compcor_confounds(
        signals, noise_mask=mask, n_components=n_components, detrend=False
    )

    variance_ratio = components.coords["explained_variance_ratio"].values

    # Should match expected values exactly (within numerical precision)
    assert_allclose(variance_ratio, expected_ratio, rtol=1e-10)

    # Verify descending order
    assert np.all(np.diff(variance_ratio) <= 0)

    # Test extracting all components - should sum to 1.0
    components_all = compute_compcor_confounds(
        signals, noise_mask=mask, n_components=min(n_time, n_voxels), detrend=False
    )

    variance_ratio_all = components_all.coords["explained_variance_ratio"].values
    assert_allclose(variance_ratio_all.sum(), 1.0, rtol=1e-10)


def test_compute_compcor_confounds_multipose_pools_poses_and_time_coordinate(
    sample_voxeldata_3dt_pose,
):
    """Test CompCor pools voxels across poses and derives a consolidated `time`.

    `pose` is stacked into `space` like every other spatial dim, so noise/high-variance
    voxels are selected jointly across poses. The original per-pose `(time, pose)`
    `time` coordinate would otherwise get silently broadcast to `(time, space)` by
    that stacking (one timestamp per voxel instead of one per timepoint), so the
    result must instead carry a `time`-only coordinate rebuilt with the same
    reference/duration accounting `consolidate_poses` uses.
    """
    n_time = sample_voxeldata_3dt_pose.sizes["time"]
    n_components = 2

    result = compute_compcor_confounds(
        sample_voxeldata_3dt_pose, variance_threshold=0.5, n_components=n_components
    )

    assert result.dims == ("time", "component")
    assert result.coords["time"].dims == ("time",)

    flat_signals = sample_voxeldata_3dt_pose.values.reshape(n_time, -1)
    variances = flat_signals.var(axis=0)
    selected_voxels = variances >= np.quantile(variances, 0.5)
    _assert_components_match(
        result, *_reference_compcor(flat_signals, selected_voxels, n_components)
    )

    time_coord = sample_voxeldata_3dt_pose.coords["time"]
    base_time_coord = xr.DataArray(
        time_coord.isel(pose=0).values, dims=["time"], attrs=dict(time_coord.attrs)
    )
    expected_time = build_consolidated_time_coordinate(
        base_time_coord, time_coord.values, dict(time_coord.attrs)
    )
    assert_allclose(result.coords["time"].values, expected_time.values)
