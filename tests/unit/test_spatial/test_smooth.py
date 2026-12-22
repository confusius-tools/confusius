"""Tests for spatial smoothing functions."""

import numpy as np
import pytest
import scipy.ndimage
import xarray as xr
from voxeldata import assign_index

from confusius.spatial import smooth_volume

_FWHM_TO_SIGMA = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
"""Ratio of a Gaussian's standard deviation to its full width at half maximum."""


def _add_identity_affine(da):
    """Attach identity voxel-to-world geometry.

    Parameters
    ----------
    da : xarray.DataArray
        Array with native `(k, j, i)` voxel dimensions and coordinates.

    Returns
    -------
    xarray.DataArray
        `da` with a unit-spacing voxel-to-world index.
    """
    return assign_index(da, np.eye(len(da.dims) + 1))


def _scipy_smooth(vol, fwhm):
    """Smooth `vol` with SciPy, converting each FWHM to a sigma in voxels.

    Parameters
    ----------
    vol : xarray.DataArray
        VoxelData array.
    fwhm : dict[str, float]
        FWHM in world units per smoothed voxel dimension; other dimensions are not
        smoothed.

    Returns
    -------
    numpy.ndarray
        Reference result of `scipy.ndimage.gaussian_filter`.
    """
    sigmas = [
        fwhm[dim] * _FWHM_TO_SIGMA / float(vol.vd.spacing[dim]) if dim in fwhm else 0.0
        for dim in vol.dims
    ]
    return scipy.ndimage.gaussian_filter(vol.values.astype(float), sigmas)


class TestSmoothVolume:
    """Tests for smooth_volume."""

    def test_scalar_fwhm_leaves_nonspatial_dims_unsmoothed(self, sample_voxeldata_3d):
        """A scalar FWHM smooths voxel dims only, never a feature axis."""
        data = sample_voxeldata_3d.expand_dims(channel=[2, 4, 6]).copy(deep=True)
        data.data = np.stack(
            [sample_voxeldata_3d.values + offset for offset in (0, 10, 30)]
        )

        result = smooth_volume(data, fwhm=0.3)

        for channel in range(3):
            np.testing.assert_allclose(
                result.isel(channel=channel).values,
                smooth_volume(data.isel(channel=channel), fwhm=0.3).values,
            )

    @pytest.mark.parametrize("dim", ["time", "channel", "nonexistent"])
    def test_raises_for_non_voxel_fwhm_key(self, sample_voxeldata_3dt, dim):
        """Only voxel dimensions can be smoothed, whether or not the key is a dim."""
        data = sample_voxeldata_3dt.expand_dims(channel=[2, 4])
        with pytest.raises(ValueError, match="only smooths the voxel dimensions"):
            smooth_volume(data, fwhm={"k": 0.3, dim: 1.0})

    @pytest.mark.parametrize(
        ("fwhm", "fwhm_by_dim"),
        [
            pytest.param(0.4, {"k": 0.4, "j": 0.4, "i": 0.4}, id="scalar"),
            pytest.param(
                {"k": 0.6, "j": 0.2, "i": 0.4},
                {"k": 0.6, "j": 0.2, "i": 0.4},
                id="anisotropic_dict",
            ),
            pytest.param(
                {"k": 0.6, "i": 0.4}, {"k": 0.6, "i": 0.4}, id="dict_selects_dims"
            ),
        ],
    )
    def test_matches_scipy_3d(self, sample_voxeldata_3d, fwhm, fwhm_by_dim):
        """smooth_volume matches scipy's Gaussian filter, sigma = FWHM / spacing.

        A dict FWHM smooths only the dimensions it lists.
        """
        smoothed = smooth_volume(sample_voxeldata_3d, fwhm=fwhm)

        np.testing.assert_allclose(
            smoothed.values,
            _scipy_smooth(sample_voxeldata_3d, fwhm_by_dim),
            rtol=1e-10,
        )

    def test_matches_scipy_4d_skips_time(self, sample_voxeldata_3dt):
        """Time dimension should not be smoothed (sigma=0)."""
        smoothed = smooth_volume(sample_voxeldata_3dt, fwhm=0.4)

        np.testing.assert_allclose(
            smoothed.values,
            _scipy_smooth(sample_voxeldata_3dt, {"k": 0.4, "j": 0.4, "i": 0.4}),
            rtol=1e-10,
        )

    def test_preserves_coords_and_attrs(self, sample_voxeldata_3d):
        """Output should have identical coordinates and attributes."""
        vol = sample_voxeldata_3d
        smoothed = smooth_volume(vol, fwhm=0.3)

        assert smoothed.dims == vol.dims
        assert smoothed.shape == vol.shape
        assert smoothed.attrs == vol.attrs
        for dim in vol.dims:
            np.testing.assert_array_equal(smoothed.coords[dim], vol.coords[dim])

    def test_zero_fwhm_is_identity(self, sample_voxeldata_3d):
        """FWHM=0 should return a result numerically identical to the input."""
        vol = sample_voxeldata_3d
        smoothed = smooth_volume(vol, fwhm=0.0)
        np.testing.assert_allclose(smoothed.values, vol.values, rtol=1e-10)

    def test_singleton_dim_is_not_smoothed(self):
        """Length-1 dimensions should be ignored instead of requiring spacing."""
        data = np.zeros((5, 1, 7))
        data[2, 0, 3] = 1.0
        vol = _add_identity_affine(
            xr.DataArray(
                data,
                dims=["k", "j", "i"],
                coords={
                    "k": np.arange(5),
                    "j": [0],
                    "i": np.arange(7),
                },
            )
        )

        smoothed = smooth_volume(vol, fwhm=0.4)

        np.testing.assert_allclose(
            smoothed.values, _scipy_smooth(vol, {"k": 0.4, "i": 0.4}), rtol=1e-10
        )

    def test_fwhm_correct_on_impulse(self):
        """Smoothing a Dirac delta should produce a blob with the requested FWHM.

        Uses a point source at the center of a large volume and verifies that
        the number of voxels above half-maximum along each axis equals
        fwhm / spacing (requires fwhm / spacing to be an odd integer so the
        measurement is exact).
        """
        # Spacing 1.0, FWHM 9.0 → 9 voxels wide at half-max (odd integer).
        spacing = 1.0
        fwhm_val = 9.0
        shape = (40, 41, 42)
        center = tuple(s // 2 for s in shape)

        data = np.zeros(shape)
        data[center] = 1.0
        vol = _add_identity_affine(
            xr.DataArray(
                data,
                dims=["k", "j", "i"],
                coords={d: np.arange(s) for d, s in zip(["k", "j", "i"], shape)},
            )
        )

        smoothed = smooth_volume(vol, fwhm=fwhm_val)
        arr = smoothed.values

        above_half_max = arr > 0.5 * arr.max()
        expected_voxels = int(fwhm_val / spacing)
        for axis in range(3):
            # Project onto this axis by collapsing the other two.
            proj = above_half_max.any(axis=tuple(i for i in range(3) if i != axis))
            assert proj.sum() == expected_voxels

    def test_nans_propagate_by_default(self, sample_voxeldata_3d):
        """NaNs spread over the kernel's support when ensure_finite=False (default)."""
        vol = sample_voxeldata_3d.copy()
        vol.values[2, 3, 4] = np.nan
        # Only a single `i` column is smoothed, so the NaN spreads along that axis.
        fwhm = {"i": 0.1}

        smoothed = smooth_volume(vol, fwhm=fwhm)

        expected = _scipy_smooth(vol, fwhm)
        assert np.isnan(expected[2, 3]).any()
        assert not np.isnan(np.delete(expected, 3, axis=1)).any()
        np.testing.assert_allclose(smoothed.values, expected, rtol=1e-10)

    def test_ensure_finite_suppresses_nan_propagation(self, sample_voxeldata_3d):
        """ensure_finite=True smooths non-finite values as zeros, so none spread."""
        vol = sample_voxeldata_3d.copy()
        vol.values[2, 3, 4] = np.nan

        smoothed = smooth_volume(vol, fwhm=0.3, ensure_finite=True)

        np.testing.assert_allclose(
            smoothed.values,
            _scipy_smooth(vol.fillna(0.0), {"k": 0.3, "j": 0.3, "i": 0.3}),
            rtol=1e-10,
        )

    def test_dask_chunked_along_time_stays_lazy_and_matches_eager(
        self, sample_voxeldata_3dt
    ):
        """Dask arrays chunked along time only are smoothed lazily, like eager ones."""
        pytest.importorskip("dask.array")
        vol = sample_voxeldata_3dt
        vol_dask = vol.chunk({"time": 5})  # Only time is chunked.

        smoothed = smooth_volume(vol_dask, fwhm=0.3)
        smoothed_eager = smooth_volume(vol, fwhm=0.3)

        assert smoothed.chunks is not None
        np.testing.assert_allclose(
            smoothed.compute().values, smoothed_eager.values, rtol=1e-10
        )

    def test_raises_nonuniform_spacing(self, sample_voxeldata_3d_irregular_voxels):
        """Should raise ValueError if a smoothed dim has non-uniform spacing."""
        with pytest.raises(ValueError, match="non-uniform or undefined voxel spacing"):
            smooth_volume(sample_voxeldata_3d_irregular_voxels, fwhm={"j": 0.3})

    def test_raises_without_voxel_to_world_index(self):
        """Should raise ValueError for a plain array without VoxelData geometry."""
        vol = xr.DataArray(np.ones((8, 10, 12)), dims=["k", "j", "i"])
        with pytest.raises(ValueError, match="native voxel dimensions `k/j/i`"):
            smooth_volume(vol, fwhm=0.3)

    def test_raises_chunked_spatial_dim(self, sample_voxeldata_3d):
        """Should raise ValueError if a smoothed spatial dim is Dask-chunked."""
        pytest.importorskip("dask.array")
        vol_dask = sample_voxeldata_3d.chunk({"k": 2})  # Spatial dim chunked.
        with pytest.raises(ValueError, match="is chunked"):
            smooth_volume(vol_dask, fwhm=0.3)


class TestSmoothVolumeMask:
    """Tests for smooth_volume with a mask (normalized convolution)."""

    @pytest.fixture
    def mask(self, sample_voxeldata_3dt):
        """Spherical-ish `(k, j, i)` mask on `sample_voxeldata_3dt`'s grid."""
        mask = sample_voxeldata_3dt.isel(time=0, drop=True).astype(bool)
        k, j, i = np.indices(mask.shape)
        mask.data = (k - 1.5) ** 2 + (j - 2.5) ** 2 + (i - 3.5) ** 2 < 9
        return mask

    @pytest.mark.parametrize("fwhm", [0.3, {"j": 0.4, "i": 0.2}])
    def test_matches_normalized_convolution_reference(
        self, sample_voxeldata_3dt, mask, fwhm
    ):
        """Masked smoothing matches a scipy normalized-convolution reference."""
        data = sample_voxeldata_3dt

        result = smooth_volume(data, fwhm=fwhm, mask=mask)

        fwhm_to_sigma = 1.0 / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        fwhms = fwhm if isinstance(fwhm, dict) else dict.fromkeys("kji", fwhm)
        sigmas = [fwhms.get(d, 0.0) * fwhm_to_sigma / _spacing(data, d) for d in "kji"]
        m = mask.values
        weights = scipy.ndimage.gaussian_filter(m.astype(float), sigmas)
        expected = np.stack(
            [
                np.where(
                    m,
                    scipy.ndimage.gaussian_filter(np.where(m, vol, 0.0), sigmas)
                    / weights,
                    np.nan,
                )
                for vol in data.values
            ]
        )

        assert result.dims == data.dims
        np.testing.assert_allclose(result.values, expected, rtol=1e-10)

    def test_no_leakage_from_outside_mask(self, sample_voxeldata_3dt, mask):
        """Values outside the mask do not affect the smoothed values inside it."""
        data = sample_voxeldata_3dt
        spiked = data.where(mask, 1e12)

        result = smooth_volume(data, fwhm=0.4, mask=mask)
        result_spiked = smooth_volume(spiked, fwhm=0.4, mask=mask)

        np.testing.assert_allclose(result_spiked.values, result.values, rtol=1e-10)
        assert np.isnan(result.values[:, ~mask.values]).all()
        assert np.isfinite(result.values[:, mask.values]).all()

    def test_constant_inside_mask_is_preserved(self, sample_voxeldata_3dt, mask):
        """A constant signal inside the mask stays constant up to its edges."""
        data = xr.full_like(sample_voxeldata_3dt, 7.0).where(mask, 0.0)

        result = smooth_volume(data, fwhm=0.5, mask=mask)

        np.testing.assert_allclose(result.values[:, mask.values], 7.0)

    def test_dask_matches_eager(self, sample_voxeldata_3dt, mask):
        """Masked smoothing works on Dask arrays chunked along time."""
        pytest.importorskip("dask.array")
        data = sample_voxeldata_3dt

        result = smooth_volume(data.chunk({"time": 5}), fwhm=0.3, mask=mask)

        np.testing.assert_allclose(
            result.compute().values,
            smooth_volume(data, fwhm=0.3, mask=mask).values,
            rtol=1e-10,
        )

    def test_raises_for_mismatched_mask_grid(self, sample_voxeldata_3dt, mask):
        """A mask on a different voxel grid is rejected."""
        shifted = mask.vd.translate((1.0, 0.0, 0.0))
        with pytest.raises(ValueError, match="voxel grid"):
            smooth_volume(sample_voxeldata_3dt, fwhm=0.3, mask=shifted)

    def test_raises_for_mismatched_mask_shape(self, sample_voxeldata_3dt, mask):
        """A mask with a different shape is rejected."""
        with pytest.raises(ValueError, match="voxel grid"):
            smooth_volume(sample_voxeldata_3dt, fwhm=0.3, mask=mask.isel(i=slice(4)))
