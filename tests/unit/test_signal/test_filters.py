"""Tests for signal filtering functions."""

import dask.array as da
import numpy as np
import pytest
import scipy.signal
import xarray as xr
from nilearn.glm.first_level.design_matrix import create_cosine_drift

from confusius.signal import filter_butterworth, filter_cosine


class TestFilterButterworth:
    """Tests for Butterworth filtering."""

    @pytest.mark.parametrize(
        ("low_cutoff", "high_cutoff", "btype", "kwargs"),
        [
            (None, 0.1, "lowpass", {}),
            (0.01, None, "highpass", {}),
            (0.01, 0.1, "bandpass", {}),
            (None, 5.0, "lowpass", {"order": 3, "padtype": "even", "padlen": 20}),
            (None, 5.0, "lowpass", {"order": 2, "padtype": None}),
        ],
        ids=["lowpass", "highpass", "bandpass", "even_padding", "no_padding"],
    )
    def test_matches_scipy_sosfiltfilt(
        self, make_sample_timeseries, low_cutoff, high_cutoff, btype, kwargs
    ):
        """Filtering matches `scipy.signal.butter` followed by `sosfiltfilt`."""
        signals = make_sample_timeseries(n_time=500, n_voxels=10, sampling_rate=100)

        filtered = filter_butterworth(
            signals, low_cutoff=low_cutoff, high_cutoff=high_cutoff, **kwargs
        )

        # The sampling rate is derived from the time coordinate, whose spacing is not
        # exactly 1/100 in floating point.
        sampling_rate = 1.0 / float(np.median(np.diff(signals.coords["time"].values)))
        # `scipy.signal.butter` takes a scalar cutoff for low- and high-pass filters
        # and a pair only for band-pass filters.
        cutoffs = [cutoff for cutoff in (low_cutoff, high_cutoff) if cutoff is not None]
        sos = scipy.signal.butter(
            kwargs.get("order", 5),
            cutoffs if btype == "bandpass" else cutoffs[0],
            btype=btype,
            fs=sampling_rate,
            output="sos",
        )
        expected = scipy.signal.sosfiltfilt(
            sos,
            signals.values,
            axis=0,
            padtype=kwargs.get("padtype", "odd"),
            padlen=kwargs.get("padlen"),
        )

        np.testing.assert_allclose(filtered.values, expected)

    @pytest.mark.parametrize(
        ("cutoff", "kept_frequency"),
        [({"high_cutoff": 10}, 5), ({"low_cutoff": 50}, 100)],
        ids=["lowpass", "highpass"],
    )
    def test_keeps_only_passband_component(self, cutoff, kept_frequency):
        """A 5 Hz plus 100 Hz mixture is reduced to its component in the pass band."""
        time = np.arange(1000) / 1000
        components = {
            5: np.sin(2 * np.pi * 5 * time),
            100: 0.5 * np.sin(2 * np.pi * 100 * time),
        }
        signals = xr.DataArray(
            (components[5] + components[100])[:, np.newaxis],
            dims=["time", "space"],
            coords={"time": time},
        )

        filtered = filter_butterworth(signals, order=5, **cutoff)

        # Compare away from the edges, where forward-backward filtering is transient.
        middle = slice(100, 900)
        np.testing.assert_allclose(
            filtered.values[middle, 0], components[kept_frequency][middle], atol=0.1
        )

    def test_single_vs_multiple_voxels_consistency(self, make_sample_timeseries):
        """Filtering single voxel should match first column of multi-voxel result."""
        multi_voxel = make_sample_timeseries(n_time=500, n_voxels=5, sampling_rate=100)

        filtered_single = filter_butterworth(
            multi_voxel.isel(space=0), high_cutoff=0.1, order=5
        )
        filtered_multi = filter_butterworth(multi_voxel, high_cutoff=0.1, order=5)

        np.testing.assert_allclose(filtered_multi.values[:, 0], filtered_single.values)

    def test_voxeldata_matches_scipy_along_time_and_keeps_coords(
        self, sample_voxeldata_3dt
    ):
        """A `(time, k, j, i)` array is filtered along `time` with coords untouched."""
        # order=1 to stay within the fixture's 10 timepoints (sosfiltfilt requires
        # more samples than its padlen, which grows with order).
        filtered = filter_butterworth(sample_voxeldata_3dt, high_cutoff=0.3, order=1)

        sos = scipy.signal.butter(1, 0.3, btype="lowpass", fs=2.0, output="sos")
        expected = scipy.signal.sosfiltfilt(sos, sample_voxeldata_3dt.values, axis=0)
        np.testing.assert_allclose(filtered.values, expected)
        xr.testing.assert_identical(
            filtered.coords.to_dataset(), sample_voxeldata_3dt.coords.to_dataset()
        )

    def test_time_not_first_dimension(self, make_sample_timeseries):
        """Filter runs along `time` when it is not the first dimension."""
        signals = make_sample_timeseries(n_time=500, n_voxels=5, sampling_rate=100)

        filtered = filter_butterworth(
            signals.transpose("space", "time"), high_cutoff=0.1, order=5
        )

        assert filtered.dims == ("space", "time")
        np.testing.assert_allclose(
            filtered.values.T, filter_butterworth(signals, high_cutoff=0.1).values
        )

    def test_dask_array_support(self, rng):
        """Filter should work with Dask-backed arrays."""
        data = da.from_array(
            rng.standard_normal((500, 6)).astype(np.float32),
            chunks=(500, 3),  # Chunk spatial, not time.
        )
        signals = xr.DataArray(
            data, dims=["time", "space"], coords={"time": np.arange(500) / 100}
        )

        filtered = filter_butterworth(signals, high_cutoff=0.1, order=5)

        assert isinstance(filtered.data, da.Array)

        filtered_eager = filter_butterworth(signals.compute(), high_cutoff=0.1, order=5)

        assert filtered.dtype == filtered_eager.dtype == np.float64
        np.testing.assert_allclose(filtered.compute().values, filtered_eager.values)

    def test_raises_when_no_time_dimension(self, make_sample_timeseries):
        """Should raise ValueError if no time dimension."""
        signals = make_sample_timeseries().rename(time="sample")
        with pytest.raises(ValueError, match="must have a 'time' dimension"):
            filter_butterworth(signals, high_cutoff=0.1)

    @pytest.mark.parametrize(
        ("kwargs", "message"),
        [
            ({}, "At least one Butterworth cutoff must be provided"),
            ({"high_cutoff": 0.1, "order": 0}, "'order' must be positive"),
            ({"high_cutoff": -0.1}, "Frequency .* must be in range"),
            ({"low_cutoff": -0.1}, "Frequency .* must be in range"),
            # The fixture's sampling rate is 100 Hz, so Nyquist is 50 Hz.
            ({"high_cutoff": 51}, "Frequency .* must be in range"),
            ({"low_cutoff": 51}, "Frequency .* must be in range"),
            (
                {"low_cutoff": 0.1, "high_cutoff": 0.01},
                "High cutoff frequency .* must be greater than",
            ),
        ],
        ids=[
            "no_cutoff",
            "zero_order",
            "negative_high_cutoff",
            "negative_low_cutoff",
            "high_cutoff_above_nyquist",
            "low_cutoff_above_nyquist",
            "high_cutoff_below_low_cutoff",
        ],
    )
    def test_raises_for_invalid_cutoffs_or_order(
        self, make_sample_timeseries, kwargs, message
    ):
        """Should raise ValueError for missing or out-of-range cutoffs and order."""
        with pytest.raises(ValueError, match=message):
            filter_butterworth(make_sample_timeseries(), **kwargs)

    def test_raises_with_too_few_timepoints(self, make_sample_timeseries):
        """Should raise ValueError if too few timepoints for the filter order."""
        # Odd-order compensation gives padlen=18 for a fifth-order low-pass filter.
        signals = make_sample_timeseries(n_time=18)
        with pytest.raises(ValueError, match="greater than padlen"):
            filter_butterworth(signals, high_cutoff=0.1, order=5)

    def test_raises_when_nonuniform_time(self, make_sample_timeseries):
        """Should raise ValueError if time coordinates are not uniformly sampled."""
        # Introduce a gap at the midpoint (simulating a dropped volume).
        time = np.concatenate([np.arange(50), np.arange(51, 101)]) / 100.0
        signals = make_sample_timeseries(n_time=100).assign_coords(time=time)
        with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
            filter_butterworth(signals, high_cutoff=0.1)

    def test_raises_when_time_is_chunked(self, make_sample_timeseries):
        """Should raise ValueError if time dimension is chunked."""
        signals = make_sample_timeseries().chunk({"time": 50})

        with pytest.raises(ValueError, match="chunked along the 'time' dimension"):
            filter_butterworth(signals, high_cutoff=0.1)

    def test_multipose_pose_dependent_time_matches_per_pose(
        self, sample_voxeldata_3dt_pose
    ):
        """Test `pose` is just another dimension: joint filtering matches per-pose runs.

        `sample_voxeldata_3dt_pose` has a pose-dependent `(time, pose)` `time`
        coordinate holding each pose's own real acquisition timestamps, but every
        pose shares the same sampling rate, so filtering every pose jointly must
        equal filtering each pose separately.
        """
        # order=1 to stay within the fixture's 10 timepoints (sosfiltfilt requires
        # more samples than its padlen, which grows with order).
        result = filter_butterworth(sample_voxeldata_3dt_pose, high_cutoff=0.3, order=1)

        for grid in sample_voxeldata_3dt_pose.coords["pose"].values:
            expected = filter_butterworth(
                sample_voxeldata_3dt_pose.sel(pose=grid), high_cutoff=0.3, order=1
            )
            xr.testing.assert_allclose(result.sel(pose=grid), expected)


class TestFilterCosine:
    """Tests for cosine filtering."""

    def test_matches_nilearn_cosine_drift_projection(self, make_sample_timeseries):
        """Cosine filter matches residualizing against nilearn's cosine drift basis."""
        signals = make_sample_timeseries(n_time=200, n_voxels=3, sampling_rate=10.0)
        low_cutoff = 0.1

        # The basis ends with a constant column, so the mean is removed too.
        drift = create_cosine_drift(low_cutoff, signals.coords["time"].values)
        expected = (
            signals.values
            - drift @ np.linalg.lstsq(drift, signals.values, rcond=None)[0]
        )

        result = filter_cosine(signals, low_cutoff=low_cutoff)

        np.testing.assert_allclose(result.values, expected, atol=1e-12)

    def test_preserves_dim_order_and_dask_support(self):
        """Cosine filter should preserve dim order and support Dask arrays."""
        rng = np.random.default_rng(42)
        sampling_rate = 10.0
        data = da.from_array(rng.normal(size=(4, 200)), chunks=(2, 200))
        signals = xr.DataArray(
            data,
            dims=["space", "time"],
            coords={"time": np.arange(200) / sampling_rate},
        )

        filtered = filter_cosine(signals, low_cutoff=0.1)

        assert filtered.dims == signals.dims
        assert isinstance(filtered.data, da.Array)

        eager_expected = filter_cosine(signals.compute(), low_cutoff=0.1)
        np.testing.assert_allclose(filtered.compute().values, eager_expected.values)

    def test_raises_when_low_cutoff_not_positive(self, make_sample_timeseries):
        """Cosine filter should require a positive low cutoff."""
        with pytest.raises(ValueError, match="'low_cutoff' must be positive"):
            filter_cosine(make_sample_timeseries(), low_cutoff=0.0)

    def test_raises_when_time_is_nonuniform(self, make_sample_timeseries):
        """Cosine filter should require uniformly sampled time coordinates."""
        time = np.array([0.0, 0.1, 0.2, 0.35, 0.4, 0.5])
        signals = make_sample_timeseries(n_time=6, n_voxels=2).assign_coords(time=time)

        with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
            filter_cosine(signals, low_cutoff=0.1)
