"""Unit tests for xarray accessor."""

import nibabel as nib
import numpy as np
import pytest
import xarray as xr

import confusius  # noqa: F401  # Import to register accessor.
from confusius.io import convert_to_nifti


class TestFUSIAccessor:
    """Tests for the fusi accessor."""

    @pytest.fixture
    def sample_data(self):
        """Create sample DataArray for testing."""
        return xr.DataArray(
            [1, 10, 100, 1000],
            dims=["x"],
            coords={"x": [0, 1, 2, 3]},
            attrs={"description": "test data"},
        )

    def test_to_nifti_matches_io_to_nifti(self, sample_voxeldata_3d):
        """The accessor forwards all options and returns the image and metadata."""
        shifted = np.eye(4)
        shifted[:3, 3] = [1.0, 2.0, 3.0]
        data = sample_voxeldata_3d.drop_vars("time")
        data = data.vd.set_affine("world_to_a", np.eye(4))
        data = data.vd.set_affine("world_to_b", shifted)

        img, metadata = data.fusi.to_nifti(
            2,
            qform="world_to_a",
            sform="world_to_b",
            qform_code=3,
            sform_code=4,
            copy=True,
        )

        expected, expected_metadata = convert_to_nifti(
            data, 2, qform="world_to_a", sform="world_to_b", qform_code=3, sform_code=4
        )
        assert isinstance(img, nib.Nifti2Image)
        assert img.header == expected.header
        assert metadata == expected_metadata
        assert (int(img.header["qform_code"]), int(img.header["sform_code"])) == (3, 4)
        # The two keys hold different affines, so swapping them changes the header.
        assert not np.allclose(img.get_qform(), img.get_sform())
        np.testing.assert_array_equal(
            np.asarray(img.dataobj), np.asarray(expected.dataobj)
        )
        assert not np.shares_memory(np.asarray(img.dataobj), data.values)

    def test_db_scale_factor_20(self, sample_data):
        """db_scale with factor=20 (amplitude)."""
        result = sample_data.fusi.scale.db(factor=20)

        expected = np.array([-60.0, -40.0, -20.0, 0.0])
        np.testing.assert_allclose(result.values, expected)

        assert result.dims == sample_data.dims
        np.testing.assert_array_equal(result.coords["x"], sample_data.coords["x"])

        assert result.attrs["units"] == "dB"
        assert "scaling" in result.attrs

    @pytest.mark.parametrize("factor", [None, 10])
    def test_db_scale_defaults_to_factor_10_for_real_data(self, sample_data, factor):
        """db_scale treats real data as a power quantity unless told otherwise."""
        result = sample_data.fusi.scale.db(factor=factor)

        np.testing.assert_allclose(result.values, [-30.0, -20.0, -10.0, 0.0])

    @pytest.mark.parametrize("factor", [None, 20])
    def test_db_scale_defaults_to_factor_20_for_complex_data(self, factor):
        """db_scale scales complex magnitudes as amplitudes unless told otherwise."""
        data = xr.DataArray([1 + 0j, 3 + 4j, 0 + 5j])

        result = data.fusi.scale.db(factor=factor)

        # Magnitudes are [1, 5, 5], and 20 * log10(1 / 5) = -13.9794.
        np.testing.assert_allclose(result.values, [-13.979400086720377, 0.0, 0.0])

    def test_db_scale_with_zero(self):
        """db_scale handles zeros (produces -inf)."""
        data = xr.DataArray([0, 1, 10])
        result = data.fusi.scale.db(factor=20)

        assert result.values[0] == -np.inf
        assert result.values[-1] == 0.0

    def test_log_scale(self, sample_data):
        """log_scale applies natural logarithm."""
        result = sample_data.fusi.scale.log()

        expected = np.log([1, 10, 100, 1000])
        np.testing.assert_allclose(result.values, expected)

        assert result.dims == sample_data.dims
        assert "scaling" in result.attrs

    def test_log_scale_with_zero(self):
        """log_scale handles zeros (produces -inf)."""
        data = xr.DataArray([0, 1, np.e])
        result = data.fusi.scale.log()

        assert result.values[0] == -np.inf
        assert np.isclose(result.values[1], 0.0)
        assert np.isclose(result.values[2], 1.0)

    def test_power_scale_sqrt(self, sample_data):
        """power_scale with default exponent=0.5 (square root)."""
        result = sample_data.fusi.scale.power()

        expected = np.sqrt([1, 10, 100, 1000])
        np.testing.assert_allclose(result.values, expected)
        assert result.attrs["scaling"] == "|x|^0.5"

    def test_power_scale_square(self, sample_data):
        """power_scale with exponent=2 (square)."""
        result = sample_data.fusi.scale.power(exponent=2.0)

        expected = np.array([1, 100, 10000, 1000000])
        np.testing.assert_allclose(result.values, expected)

    def test_power_scale_with_complex_data(self):
        """power_scale uses absolute value for complex data."""
        data = xr.DataArray([1 + 0j, 3 + 4j, 0 + 5j])
        result = data.fusi.scale.power(exponent=2.0)

        # Magnitudes: [1, 5, 5], squared: [1, 25, 25].
        expected = np.array([1.0, 25.0, 25.0])
        np.testing.assert_allclose(result.values, expected)
