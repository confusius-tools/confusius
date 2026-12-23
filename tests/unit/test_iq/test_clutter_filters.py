"""Unit tests for clutter filtering functions."""

from functools import partial

import numpy as np
import pytest
import scipy.signal as sp_signal
from dask.callbacks import Callback
from numpy.testing import assert_allclose, assert_array_equal

from confusius.iq.clutter_filters import (
    clutter_filter_butterworth,
    clutter_filter_sosfiltfilt,
    clutter_filter_svd_from_cumulative_energy,
    clutter_filter_svd_from_energy,
    clutter_filter_svd_from_indices,
    compute_svd_cumulative_energy_threshold,
)


@pytest.mark.parametrize(
    ("clutter_filter", "kwargs"),
    [
        (clutter_filter_svd_from_indices, {}),
        (clutter_filter_svd_from_indices, {"low_cutoff": 1, "high_cutoff": 5}),
        (clutter_filter_svd_from_energy, {}),
        (clutter_filter_svd_from_energy, {"low_cutoff": 1e5, "high_cutoff": 1e10}),
        (clutter_filter_svd_from_cumulative_energy, {}),
        (clutter_filter_svd_from_cumulative_energy, {"low_cutoff": 1e5}),
    ],
)
def test_svd_filters_reject_empty_mask(
    sample_voxeldata_iq_block_4d, clutter_filter, kwargs
):
    """An all-False mask raises even when no cutoffs are supplied."""
    empty_mask = np.zeros(sample_voxeldata_iq_block_4d.shape[1:], dtype=bool)

    with pytest.raises(ValueError, match="select at least one voxel"):
        clutter_filter(sample_voxeldata_iq_block_4d, mask=empty_mask, **kwargs)


@pytest.mark.parametrize(
    "clutter_filter",
    [
        partial(clutter_filter_svd_from_indices, low_cutoff=1),
        partial(clutter_filter_svd_from_energy, low_cutoff=1.0),
        partial(clutter_filter_svd_from_cumulative_energy, low_cutoff=1.0),
    ],
)
def test_svd_filters_reject_non_finite_block(
    sample_voxeldata_iq_block_4d, clutter_filter
):
    """A NaN sample raises instead of yielding a NaN-filled block."""
    block = sample_voxeldata_iq_block_4d.copy()
    block[3, 0, 0, 0] = np.nan

    with pytest.raises(ValueError, match="infs or NaNs"):
        clutter_filter(block)


@pytest.mark.parametrize(
    ("clutter_filter", "args"),
    [
        (clutter_filter_svd_from_indices, ()),
        (clutter_filter_svd_from_energy, ()),
        (clutter_filter_svd_from_cumulative_energy, ()),
        (
            clutter_filter_sosfiltfilt,
            (sp_signal.butter(4, 0.1, btype="high", fs=1.0, output="sos"),),
        ),
        (partial(clutter_filter_butterworth, fs=100.0, low_cutoff=5.0), ()),
    ],
)
def test_clutter_filters_reject_non_4d_block(
    sample_voxeldata_iq_block_4d, clutter_filter, args
):
    """Blocks must be `(time, k, j, i)`."""
    with pytest.raises(ValueError, match="must be 4D"):
        clutter_filter(sample_voxeldata_iq_block_4d[..., 0], *args)


class TestClutterFilterSvdFromIndices:
    """Tests for clutter_filter_svd_from_indices function."""

    def test_no_cutoffs_returns_unchanged(self, sample_voxeldata_iq_block_4d):
        """Passing no cutoffs returns block unchanged."""
        result = clutter_filter_svd_from_indices(sample_voxeldata_iq_block_4d)
        assert_array_equal(result, sample_voxeldata_iq_block_4d)

    def test_full_range_cutoffs_returns_unchanged(self, sample_voxeldata_iq_block_4d):
        """Cutoffs spanning all components returns block unchanged."""
        time, z, y, x = sample_voxeldata_iq_block_4d.shape
        max_components = min(time, z * y * x)
        result = clutter_filter_svd_from_indices(
            sample_voxeldata_iq_block_4d, low_cutoff=0, high_cutoff=max_components
        )
        assert_array_equal(result, sample_voxeldata_iq_block_4d)

    @pytest.mark.parametrize(
        ("test_case", "kwargs", "expected_error", "match"),
        [
            (
                "non_integer_cutoffs",
                {"low_cutoff": 0.5, "high_cutoff": 5},
                ValueError,
                "must be integers",
            ),
            (
                "low_cutoff_greater_than_high",
                {"low_cutoff": 5, "high_cutoff": 3},
                ValueError,
                "Cutoffs must satisfy",
            ),
            (
                "negative_cutoff",
                {"low_cutoff": -1, "high_cutoff": 5},
                ValueError,
                "Cutoffs must satisfy",
            ),
        ],
    )
    def test_cutoff_validation_errors(
        self, sample_voxeldata_iq_block_4d, test_case, kwargs, expected_error, match
    ):
        """Invalid cutoff values raise appropriate errors."""
        with pytest.raises(expected_error, match=match):
            clutter_filter_svd_from_indices(sample_voxeldata_iq_block_4d, **kwargs)

    def test_high_cutoff_exceeds_max_components_raises(
        self, sample_voxeldata_iq_block_4d
    ):
        """high_cutoff > max_components raises ValueError."""
        time, z, y, x = sample_voxeldata_iq_block_4d.shape
        max_components = min(time, z * y * x)
        with pytest.raises(ValueError, match="Cutoffs must satisfy"):
            clutter_filter_svd_from_indices(
                sample_voxeldata_iq_block_4d, high_cutoff=max_components + 1
            )

    def test_mask_shape_mismatch_raises(self, sample_voxeldata_iq_block_4d):
        """Mask with wrong shape raises ValueError."""
        wrong_mask = np.ones((2, 2, 2), dtype=bool)
        with pytest.raises(ValueError, match="doesn't match spatial dimensions"):
            clutter_filter_svd_from_indices(
                sample_voxeldata_iq_block_4d,
                mask=wrong_mask,
                low_cutoff=1,
                high_cutoff=5,
            )

    def test_matches_reference_svd_implementation(
        self, sample_voxeldata_iq_block_4d, spatial_mask
    ):
        """Result matches reference implementation using full SVD."""
        low_cutoff, high_cutoff = 2, 6
        time = sample_voxeldata_iq_block_4d.shape[0]

        signals = sample_voxeldata_iq_block_4d.reshape(time, -1)
        masked_signals = signals[:, spatial_mask.ravel()].astype(np.cdouble)

        u, _, _ = np.linalg.svd(masked_signals, full_matrices=False)

        # Clutter vectors are outside [low_cutoff, high_cutoff).
        clutter_vectors = np.concatenate(
            [u[:, :low_cutoff], u[:, high_cutoff:]], axis=1
        )

        filtered_signals = (
            signals - clutter_vectors @ clutter_vectors.conj().T @ signals
        )
        expected = filtered_signals.reshape(sample_voxeldata_iq_block_4d.shape)

        result = clutter_filter_svd_from_indices(
            sample_voxeldata_iq_block_4d,
            mask=spatial_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
        )

        assert_allclose(result, expected, rtol=1e-5, atol=1e-10)

    def test_removes_known_low_rank_clutter(self, rng):
        """Dropping the first component removes a strong rank-1 clutter exactly.

        Clutter and blood have orthogonal temporal waveforms and orthogonal spatial
        patterns, so the clutter is the block's dominant singular component and the
        filtered block is the blood signal alone.
        """
        n_volumes, spatial_shape = 10, (2, 3, 4)
        n_voxels = int(np.prod(spatial_shape))
        temporal, _ = np.linalg.qr(
            rng.standard_normal((n_volumes, 4))
            + 1j * rng.standard_normal((n_volumes, 4))
        )
        spatial, _ = np.linalg.qr(rng.standard_normal((n_voxels, 4)))
        clutter = 100.0 * np.outer(temporal[:, 0], spatial[:, 0])
        blood = temporal[:, 1:] @ np.diag([3.0, 2.0, 1.0]) @ spatial[:, 1:].T
        block = (clutter + blood).reshape(n_volumes, *spatial_shape)

        result = clutter_filter_svd_from_indices(block, low_cutoff=1, high_cutoff=10)

        assert_allclose(
            result, blood.reshape(n_volumes, *spatial_shape), rtol=0, atol=1e-10
        )


class TestClutterFilterSvdFromEnergy:
    """Tests for clutter_filter_svd_from_energy function."""

    def test_no_cutoffs_returns_unchanged(self, sample_voxeldata_iq_block_4d):
        """No cutoffs (0, inf) returns block unchanged."""
        result = clutter_filter_svd_from_energy(sample_voxeldata_iq_block_4d)
        assert_array_equal(result, sample_voxeldata_iq_block_4d)

    @pytest.mark.parametrize("kwargs", [{"low_cutoff": -1}, {"high_cutoff": -1}])
    def test_negative_cutoff_raises(self, sample_voxeldata_iq_block_4d, kwargs):
        """Negative low or high cutoffs raise ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            clutter_filter_svd_from_energy(sample_voxeldata_iq_block_4d, **kwargs)

    def test_low_cutoff_greater_than_high_raises(self, sample_voxeldata_iq_block_4d):
        """low_cutoff >= high_cutoff raises ValueError."""
        with pytest.raises(ValueError, match="must be lower than"):
            clutter_filter_svd_from_energy(
                sample_voxeldata_iq_block_4d, low_cutoff=100, high_cutoff=50
            )

    def test_matches_reference_svd_implementation(
        self, sample_voxeldata_iq_block_4d, spatial_mask
    ):
        """Result matches reference implementation using full SVD."""
        time = sample_voxeldata_iq_block_4d.shape[0]

        signals = sample_voxeldata_iq_block_4d.reshape(time, -1)
        masked_signals = signals[:, spatial_mask.ravel()].astype(np.cdouble)

        u, s, _ = np.linalg.svd(masked_signals, full_matrices=False)

        # Set cutoffs based on actual singular values (energies are s**2 since we're
        # using the SVD and not the eigendecomposition).
        low_cutoff = s[-1] ** 2 + 0.001  # Filter lowest energy.
        high_cutoff = s[0] ** 2 - 0.001  # Filter highest energy.

        energies = s**2
        clutter_mask = np.logical_or(energies < low_cutoff, energies > high_cutoff)
        clutter_vectors = u[:, clutter_mask]
        filtered_signals = (
            signals - clutter_vectors @ clutter_vectors.conj().T @ signals
        )
        expected = filtered_signals.reshape(sample_voxeldata_iq_block_4d.shape)

        result = clutter_filter_svd_from_energy(
            sample_voxeldata_iq_block_4d,
            mask=spatial_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
        )

        assert_allclose(result, expected, rtol=1e-5, atol=1e-10)


class TestClutterFilterSvdFromCumulativeEnergy:
    """Tests for clutter_filter_svd_from_cumulative_energy function."""

    def test_no_cutoffs_returns_unchanged(self, sample_voxeldata_iq_block_4d):
        """No cutoffs returns block unchanged."""
        result = clutter_filter_svd_from_cumulative_energy(sample_voxeldata_iq_block_4d)
        assert_array_equal(result, sample_voxeldata_iq_block_4d)

    def test_negative_cutoff_raises(self, sample_voxeldata_iq_block_4d):
        """Negative cutoff raises ValueError."""
        with pytest.raises(ValueError, match="non-negative"):
            clutter_filter_svd_from_cumulative_energy(
                sample_voxeldata_iq_block_4d, low_cutoff=-1
            )

    def test_matches_reference_svd_implementation(
        self, sample_voxeldata_iq_block_4d, spatial_mask
    ):
        """Result matches reference implementation using full SVD."""
        time = sample_voxeldata_iq_block_4d.shape[0]

        signals = sample_voxeldata_iq_block_4d.reshape(time, -1)
        masked_signals = signals[:, spatial_mask.ravel()].astype(np.cdouble)

        u, s, _ = np.linalg.svd(masked_signals, full_matrices=False)

        # SVD returns singular values in descending order; reverse to ascending so that
        # cumsum accumulates from noise to tissue, matching the filter's convention.
        s_asc = s[::-1]
        u_asc = u[:, ::-1]
        cumsum_energy = np.cumsum(s_asc**2)

        low_cutoff = cumsum_energy[-1] * 0.3

        clutter_mask = cumsum_energy < low_cutoff
        clutter_vectors = u_asc[:, clutter_mask]
        filtered_signals = (
            signals - clutter_vectors @ clutter_vectors.conj().T @ signals
        )
        expected = filtered_signals.reshape(sample_voxeldata_iq_block_4d.shape)

        result = clutter_filter_svd_from_cumulative_energy(
            sample_voxeldata_iq_block_4d, mask=spatial_mask, low_cutoff=low_cutoff
        )

        assert_allclose(result, expected, rtol=1e-5, atol=1e-10)


class TestClutterFilterSosfiltfilt:
    """Tests for clutter_filter_sosfiltfilt function."""

    def test_matches_scipy_sosfiltfilt(self, sample_voxeldata_iq_block_4d_long):
        """Result matches direct scipy.signal.sosfiltfilt call."""
        sos = sp_signal.butter(4, 0.1, btype="high", fs=1.0, output="sos")

        result = clutter_filter_sosfiltfilt(sample_voxeldata_iq_block_4d_long, sos)
        expected = sp_signal.sosfiltfilt(sos, sample_voxeldata_iq_block_4d_long, axis=0)

        assert_allclose(result, expected)


class TestClutterFilterButterworth:
    """Tests for clutter_filter_butterworth function."""

    def test_no_cutoffs_returns_unchanged(self, sample_voxeldata_iq_block_4d_long):
        """No cutoffs returns block unchanged."""
        result = clutter_filter_butterworth(sample_voxeldata_iq_block_4d_long, fs=100.0)
        assert_array_equal(result, sample_voxeldata_iq_block_4d_long)

    def test_high_cutoff_less_than_low_raises(self, sample_voxeldata_iq_block_4d_long):
        """high_cutoff <= low_cutoff raises ValueError."""
        with pytest.raises(ValueError, match="must be greater than"):
            clutter_filter_butterworth(
                sample_voxeldata_iq_block_4d_long,
                fs=100.0,
                low_cutoff=20.0,
                high_cutoff=5.0,
            )

    @pytest.mark.parametrize(
        "low_cutoff", [50.0, 0.0, -5.0], ids=["nyquist", "zero", "negative"]
    )
    def test_frequency_outside_open_band_raises(
        self, sample_voxeldata_iq_block_4d_long, low_cutoff
    ):
        """Cutoffs at zero, at Nyquist or negative raise ValueError."""
        with pytest.raises(ValueError, match="must be in range"):
            clutter_filter_butterworth(
                sample_voxeldata_iq_block_4d_long, fs=100.0, low_cutoff=low_cutoff
            )

    @pytest.mark.parametrize(
        ("low_cutoff", "high_cutoff", "btype", "critical_frequencies"),
        [
            (5.0, None, "high", 5.0),
            (None, 20.0, "low", 20.0),
            (5.0, 20.0, "band", [5.0, 20.0]),
        ],
        ids=["high-pass", "low-pass", "band-pass"],
    )
    def test_matches_scipy_reference(
        self,
        sample_voxeldata_iq_block_4d_long,
        low_cutoff,
        high_cutoff,
        btype,
        critical_frequencies,
    ):
        """High-, low- and band-pass filters match a direct SciPy design and filter."""
        sos = sp_signal.butter(
            4, critical_frequencies, btype=btype, fs=100.0, output="sos"
        )
        expected = sp_signal.sosfiltfilt(sos, sample_voxeldata_iq_block_4d_long, axis=0)

        result = clutter_filter_butterworth(
            sample_voxeldata_iq_block_4d_long,
            fs=100.0,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            order=4,
        )

        assert_allclose(result, expected)


class TestComputeSvdCumulativeEnergyThreshold:
    """Tests for compute_svd_cumulative_energy_threshold."""

    def test_non_finite_iq_raises(self, sample_voxeldata_iq_dataarray):
        """A NaN sample raises on compute instead of yielding a NaN threshold."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq[3, 0, 0, 0] = np.nan

        threshold = compute_svd_cumulative_energy_threshold(iq, 2, window_width=10)
        with pytest.raises(ValueError, match="infs or NaNs"):
            threshold.compute()

    def test_singular_value_index_zero_raises(self, sample_voxeldata_iq_dataarray):
        """singular_value_index=0 raises ValueError."""
        with pytest.raises(ValueError, match="singular_value_index"):
            compute_svd_cumulative_energy_threshold(
                sample_voxeldata_iq_dataarray, singular_value_index=0
            )

    def test_singular_value_index_exceeds_window_minus_one_raises(
        self, sample_voxeldata_iq_dataarray
    ):
        """singular_value_index > window_width - 1 raises ValueError."""
        with pytest.raises(ValueError, match="singular_value_index"):
            compute_svd_cumulative_energy_threshold(
                sample_voxeldata_iq_dataarray, singular_value_index=10, window_width=10
            )

    def test_single_window_matches_reference(
        self, sample_voxeldata_iq_dataarray, sample_spatial_mask_xarray
    ):
        """Single-window result matches direct eigendecomposition of the full data."""
        singular_value_index = 3
        n_volumes = sample_voxeldata_iq_dataarray.sizes["time"]

        signals = sample_voxeldata_iq_dataarray.values.reshape(n_volumes, -1).astype(
            np.cdouble
        )
        mask_flat = sample_spatial_mask_xarray.values.ravel()
        signals = signals[:, mask_flat]

        gram = signals @ signals.conj().T
        eigenvalues = np.linalg.eigvalsh(gram)
        expected = float(np.cumsum(eigenvalues)[-(singular_value_index + 1)].real)

        result = compute_svd_cumulative_energy_threshold(
            sample_voxeldata_iq_dataarray,
            singular_value_index=singular_value_index,
            clutter_mask=sample_spatial_mask_xarray,
            window_width=n_volumes,
        ).compute()

        assert_allclose(result, expected, rtol=1e-10)

    def test_empty_mask_raises(self, sample_voxeldata_iq_dataarray):
        """An all-False mask cannot calibrate a cumulative-energy threshold."""
        iq = sample_voxeldata_iq_dataarray.chunk({"time": 5})
        mask = iq.isel(time=0, drop=True).copy(data=np.zeros(iq.shape[1:], dtype=bool))
        with (
            Callback(pretask=lambda *args: pytest.fail("Read IQ for an empty mask")),
            pytest.raises(ValueError, match="select at least one voxel"),
        ):
            compute_svd_cumulative_energy_threshold(
                iq, singular_value_index=2, clutter_mask=mask, window_width=10
            )

    def test_multiple_windows_returns_minimum(
        self, sample_voxeldata_iq_dataarray, sample_spatial_mask_xarray
    ):
        """Result equals the minimum cumulative energy across all windows."""
        singular_value_index = 2
        window_width = 10
        window_stride = 5
        n_volumes = sample_voxeldata_iq_dataarray.sizes["time"]
        mask_flat = sample_spatial_mask_xarray.values.ravel()

        # Compute per-window cumulative energies with the same logic as the function.
        window_thresholds = []
        for start in range(0, n_volumes - window_width + 1, window_stride):
            signals = (
                sample_voxeldata_iq_dataarray.isel(
                    time=slice(start, start + window_width)
                )
                .values.reshape(window_width, -1)
                .astype(np.cdouble)
            )
            signals = signals[:, mask_flat]
            gram = signals @ signals.conj().T
            eigenvalues = np.linalg.eigvalsh(gram)
            window_thresholds.append(
                float(np.cumsum(eigenvalues)[-(singular_value_index + 1)].real)
            )

        expected = min(window_thresholds)
        result = compute_svd_cumulative_energy_threshold(
            sample_voxeldata_iq_dataarray,
            singular_value_index=singular_value_index,
            clutter_mask=sample_spatial_mask_xarray,
            window_width=window_width,
            window_stride=window_stride,
        ).compute()

        assert_allclose(result, expected, rtol=1e-10)

    def test_threshold_as_high_cutoff_removes_correct_components(
        self, sample_voxeldata_iq_dataarray, sample_spatial_mask_xarray
    ):
        """Threshold used as high_cutoff removes exactly singular_value_index components."""
        singular_value_index = 3
        n_volumes = sample_voxeldata_iq_dataarray.sizes["time"]
        mask = sample_spatial_mask_xarray.values

        threshold = compute_svd_cumulative_energy_threshold(
            sample_voxeldata_iq_dataarray,
            singular_value_index=singular_value_index,
            clutter_mask=sample_spatial_mask_xarray,
            window_width=n_volumes,
        ).compute()

        block = sample_voxeldata_iq_dataarray.values
        filtered = clutter_filter_svd_from_cumulative_energy(
            block, mask=mask, high_cutoff=float(threshold)
        )

        # Compute the top singular_value_index eigenvectors from the same data.
        signals = block.reshape(n_volumes, -1).astype(np.cdouble)
        masked_signals = signals[:, mask.ravel()]
        gram = masked_signals @ masked_signals.conj().T
        _, eigenvectors = np.linalg.eigh(gram)

        # The top singular_value_index eigenvectors (last N in ascending order).
        clutter_vecs = eigenvectors[:, -singular_value_index:]

        # Their projection onto the filtered signal should be zero.
        filtered_signals = filtered.reshape(n_volumes, -1)
        assert_allclose(np.abs(clutter_vecs.conj().T @ filtered_signals), 0, atol=1e-8)


SVD_SOLVERS = ["evd_double", "svd_single", "evd_mixed"]
"""Every SVD clutter-filter solver."""

SVD_SOLVER_TOLERANCES = {"evd_double": 1e-10, "svd_single": 1e-4, "evd_mixed": 1e-4}
"""Relative error to a complex128 SVD that each solver must stay under on
well-conditioned data."""


def _relative_error(result, expected):
    """Relative Frobenius error of `result` to `expected`."""
    return np.linalg.norm(result - expected) / np.linalg.norm(expected)


def _reference_svd_filter(block, keep, mask=None):
    """Project `block` onto the kept left singular vectors of a complex128 SVD.

    `keep` covers all `time` components in decreasing energy order. A full SVD spans
    every temporal direction, so components past the rank of the masked signals are
    the zero-energy directions they do not reach.
    """
    signals = block.reshape(len(block), -1).astype(np.complex128)
    masked_signals = signals if mask is None else signals[:, mask.ravel()]
    vectors = np.linalg.svd(masked_signals, full_matrices=True)[0][:, keep]
    return (vectors @ (vectors.conj().T @ signals)).reshape(block.shape)


class TestSvdSolver:
    """Tests for the `svd_solver` option of the SVD clutter filters."""

    @pytest.fixture
    def block(self, rng):
        """Complex64 `(time, k, j, i)` block with more voxels than time points."""
        shape = (40, 2, 5, 6)
        return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(
            np.complex64
        )

    @pytest.fixture
    def few_voxels_mask(self, block):
        """Mask selecting 10 voxels, at most half as many as the block's 40 volumes."""
        mask = np.zeros(block.shape[1:], dtype=bool)
        mask.flat[::6] = True
        return mask

    @pytest.mark.parametrize("svd_solver", SVD_SOLVERS)
    @pytest.mark.parametrize(
        ("low_cutoff", "high_cutoff"),
        [(5, 40), (5, 10)],
        ids=["remove_fewer", "keep_fewer"],
    )
    def test_index_filter_matches_reference_svd(
        self, block, svd_solver, low_cutoff, high_cutoff
    ):
        """Every solver keeps the indexed components of a complex128 SVD."""
        keep = np.zeros(len(block), dtype=bool)
        keep[low_cutoff:high_cutoff] = True

        result = clutter_filter_svd_from_indices(
            block,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            svd_solver=svd_solver,
        )

        error = _relative_error(result, _reference_svd_filter(block, keep))
        assert error < SVD_SOLVER_TOLERANCES[svd_solver]

    @pytest.mark.parametrize("svd_solver", SVD_SOLVERS)
    def test_index_filter_with_few_masked_voxels_matches_reference_svd(
        self, block, few_voxels_mask, svd_solver
    ):
        """With few masked voxels, every voxel is projected onto the kept components.

        The 10 masked voxels span 10 of the 40 temporal directions: the others are
        components past every cutoff, so they are removed from unmasked voxels too.
        """
        keep = np.zeros(len(block), dtype=bool)
        keep[2:6] = True

        result = clutter_filter_svd_from_indices(
            block,
            mask=few_voxels_mask,
            low_cutoff=2,
            high_cutoff=6,
            svd_solver=svd_solver,
        )

        expected = _reference_svd_filter(block, keep, few_voxels_mask)
        assert _relative_error(result, expected) < SVD_SOLVER_TOLERANCES[svd_solver]

    @pytest.mark.parametrize("svd_solver", SVD_SOLVERS)
    def test_energy_filter_with_few_masked_voxels_keeps_unreached_directions(
        self, block, few_voxels_mask, svd_solver
    ):
        """Without a low cutoff, zero-energy directions stay in unmasked voxels."""
        signals = block.reshape(len(block), -1).astype(np.complex128)
        singular_values = np.linalg.svd(
            signals[:, few_voxels_mask.ravel()], compute_uv=False
        )
        # Remove the 3 strongest components only.
        high_cutoff = float(singular_values[2] ** 2 + singular_values[3] ** 2) / 2
        keep = np.ones(len(block), dtype=bool)
        keep[:3] = False

        result = clutter_filter_svd_from_energy(
            block,
            mask=few_voxels_mask,
            high_cutoff=high_cutoff,
            svd_solver=svd_solver,
        )

        expected = _reference_svd_filter(block, keep, few_voxels_mask)
        assert _relative_error(result, expected) < SVD_SOLVER_TOLERANCES[svd_solver]

    @pytest.mark.parametrize("svd_solver", SVD_SOLVERS)
    def test_cumulative_energy_filter_matches_reference_svd(self, block, svd_solver):
        """Every solver removes the components below a cumulative energy."""
        signals = block.reshape(len(block), -1).astype(np.complex128)
        energies = np.linalg.svd(signals, compute_uv=False) ** 2
        cumulative_energy = np.cumsum(energies[::-1])[::-1]
        # Midway between two cumulative energies, robust to single-precision energies.
        low_cutoff = float(cumulative_energy[30] + cumulative_energy[31]) / 2

        result = clutter_filter_svd_from_cumulative_energy(
            block, low_cutoff=low_cutoff, svd_solver=svd_solver
        )

        expected = _reference_svd_filter(block, cumulative_energy >= low_cutoff)
        assert _relative_error(result, expected) < SVD_SOLVER_TOLERANCES[svd_solver]

    def test_svd_single_is_accurate_at_high_dynamic_range(self, rng):
        """`"svd_single"` resolves components 1e7 times weaker in energy.

        Singular values decay geometrically, like tissue clutter, so the components
        around the cutoff hold about 1e-7 of the strongest one's energy, with small
        gaps between them. This fails if the solver squares the data in single
        precision, as a single-precision Gram matrix does.
        """
        n_volumes, n_voxels = 40, 60
        temporal, _ = np.linalg.qr(
            rng.standard_normal((n_volumes, n_volumes))
            + 1j * rng.standard_normal((n_volumes, n_volumes))
        )
        spatial, _ = np.linalg.qr(rng.standard_normal((n_voxels, n_volumes)))
        singular_values = 1e4 * 10 ** (-4 * np.arange(n_volumes) / (n_volumes - 1))
        signals = (temporal * singular_values) @ spatial.T
        block = signals.astype(np.complex64).reshape(n_volumes, 6, 10, 1)
        keep = np.arange(n_volumes) >= 34

        result = clutter_filter_svd_from_indices(
            block, low_cutoff=34, svd_solver="svd_single"
        )

        assert _relative_error(result, _reference_svd_filter(block, keep)) < 1e-2

    def test_evd_mixed_energy_filter_keeps_components_under_gram_roundoff(self, rng):
        """`"evd_mixed"` keeps components whose energy is under its Gram roundoff.

        The noise floor holds about 1e-10 of the strong component's energy, under the
        roundoff of a single-precision Gram matrix, so its eigenvalues come out with
        either sign. Negative ones must not fall below the default `low_cutoff` of 0.
        """
        shape = (20, 4, 5, 5)
        n_voxels = int(np.prod(shape[1:]))
        strong = np.outer(
            rng.standard_normal(shape[0]) + 1j * rng.standard_normal(shape[0]),
            rng.standard_normal(n_voxels),
        )
        noise = 1e-5 * (
            rng.standard_normal((shape[0], n_voxels))
            + 1j * rng.standard_normal((shape[0], n_voxels))
        )
        block = (strong + noise).astype(np.complex64).reshape(shape)
        energies = np.linalg.svd(block.reshape(shape[0], -1), compute_uv=False) ** 2
        # Remove the strong component only.
        high_cutoff = float(np.sqrt(energies[0] * energies[1]))
        keep = np.arange(shape[0]) >= 1

        result = clutter_filter_svd_from_energy(
            block, high_cutoff=high_cutoff, svd_solver="evd_mixed"
        )

        # The strong component's single-precision residual is about 1% of the noise.
        assert _relative_error(result, _reference_svd_filter(block, keep)) < 0.1

    @pytest.mark.parametrize(
        ("svd_solver", "input_dtype", "expected_dtype"),
        [
            ("evd_double", np.complex64, np.complex128),
            ("svd_single", np.complex64, np.complex64),
            ("evd_mixed", np.complex64, np.complex64),
            ("svd_single", np.complex128, np.complex128),
        ],
    )
    def test_output_precision(self, block, svd_solver, input_dtype, expected_dtype):
        """Single-precision solvers keep single-precision input in single precision."""
        result = clutter_filter_svd_from_indices(
            block.astype(input_dtype), low_cutoff=1, svd_solver=svd_solver
        )

        assert result.dtype == expected_dtype

    @pytest.mark.parametrize(
        "clutter_filter",
        [
            clutter_filter_svd_from_indices,
            clutter_filter_svd_from_energy,
            clutter_filter_svd_from_cumulative_energy,
        ],
    )
    def test_unknown_solver_raises(self, block, clutter_filter):
        """An unknown solver raises, even when the cutoffs make the filter a no-op."""
        with pytest.raises(ValueError, match="svd_solver must be one of"):
            clutter_filter(block, svd_solver="svd_double")

    @pytest.mark.parametrize("svd_solver", SVD_SOLVERS)
    def test_cumulative_energy_threshold_matches_reference_svd(
        self, sample_voxeldata_iq_dataarray, svd_solver
    ):
        """Every solver gives the cumulative energy below the top components."""
        singular_value_index = 3
        n_volumes = sample_voxeldata_iq_dataarray.sizes["time"]
        signals = sample_voxeldata_iq_dataarray.values.reshape(n_volumes, -1)
        energies = np.linalg.svd(signals.astype(np.complex128), compute_uv=False) ** 2
        expected = energies[singular_value_index:].sum()

        result = compute_svd_cumulative_energy_threshold(
            sample_voxeldata_iq_dataarray,
            singular_value_index=singular_value_index,
            window_width=n_volumes,
            svd_solver=svd_solver,
        ).compute()

        assert_allclose(result, expected, rtol=SVD_SOLVER_TOLERANCES[svd_solver])

    def test_cumulative_energy_threshold_unknown_solver_raises(
        self, sample_voxeldata_iq_dataarray
    ):
        """An unknown solver raises before any IQ is read."""
        with pytest.raises(ValueError, match="svd_solver must be one of"):
            compute_svd_cumulative_energy_threshold(
                sample_voxeldata_iq_dataarray,
                singular_value_index=1,
                svd_solver="svd",  # ty: ignore[invalid-argument-type]
            )
