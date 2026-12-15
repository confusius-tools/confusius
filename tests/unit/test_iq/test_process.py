"""Unit tests for IQ processing functions."""

from typing import Any, Literal, NotRequired, TypedDict, cast

import dask.array as da
import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal

from confusius.iq.process import (
    compute_axial_velocity_volume,
    compute_bmode_volume,
    compute_power_doppler_volume,
    compute_processed_volume_timings,
    process_iq_blocks,
    process_iq_to_axial_velocity,
    process_iq_to_bmode,
    process_iq_to_power_doppler,
)
from confusius.validation import canonicalize_voxeldata
from confusius.xarray import create_voxeldata


@pytest.mark.parametrize("velocity", [False, True])
@pytest.mark.parametrize("stride", [20, 5, 1])
def test_butterworth_window_sampling(
    sample_voxeldata_iq_dataarray, sample_voxeldata_iq_block_4d_long, velocity, stride
):
    """Window-local filtering matches independent calls, including batched overlap."""
    data = sample_voxeldata_iq_block_4d_long[:, :1, :1, :1]
    times = np.arange(100) * 0.1
    if stride == 20:
        times += np.repeat(np.arange(5), 20)
    iq = create_voxeldata(
        data,
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(
            times,
            dims="time",
            attrs={
                "units": "s",
                "volume_acquisition_reference": "start",
                "volume_acquisition_duration": 0.04,
            },
        ),
        attrs=sample_voxeldata_iq_dataarray.attrs,
        spacing=(1.0, 1.0, 1.0),
    ).chunk({"time": 13})
    process = process_iq_to_axial_velocity if velocity else process_iq_to_power_doppler
    compute = (
        compute_axial_velocity_volume if velocity else compute_power_doppler_volume
    )
    kwargs: dict[str, Any] = {
        "filter_method": "butterworth",
        "low_cutoff": 1.0,
        "butterworth_order": 2,
    }
    velocity_kwargs = (
        {
            "transmit_frequency": iq.attrs["transmit_frequency"],
            "beamforming_sound_velocity": iq.attrs["beamforming_sound_velocity"],
        }
        if velocity
        else {}
    )

    result = process(
        iq, clutter_window_width=20, clutter_window_stride=stride, **kwargs
    ).compute()
    expected = np.concatenate(
        [
            compute(
                data[start : start + 20],
                fs=10.0,
                **kwargs,
                **velocity_kwargs,
            )
            for start in range(0, 81, stride)
        ]
    )
    assert_allclose(result.values, expected)


@pytest.mark.parametrize("velocity", [False, True])
@pytest.mark.parametrize("timing_error", ["gap", "rate_change"])
def test_butterworth_rejects_invalid_window_timing(
    sample_voxeldata_iq_dataarray,
    sample_voxeldata_iq_block_4d_long,
    velocity,
    timing_error,
):
    """Reject gaps inside a window and sampling-rate changes between windows."""
    times = np.arange(100) * 0.1
    if timing_error == "gap":
        times[30:] += 1.0
    else:
        times[20:] = times[20] + np.arange(80) * 0.05
    iq = create_voxeldata(
        sample_voxeldata_iq_block_4d_long[:, :1, :1, :1],
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(
            times,
            dims="time",
            attrs={
                "units": "s",
                "volume_acquisition_reference": "start",
                "volume_acquisition_duration": 0.1,
            },
        ),
        attrs=sample_voxeldata_iq_dataarray.attrs,
        spacing=(1.0, 1.0, 1.0),
    )
    process = process_iq_to_axial_velocity if velocity else process_iq_to_power_doppler
    with pytest.raises(ValueError, match="invalid window starts at volume 20"):
        process(
            iq, clutter_window_width=20, filter_method="butterworth", low_cutoff=1.0
        )


def test_butterworth_ignores_irregular_dropped_tail(
    sample_voxeldata_iq_dataarray, sample_voxeldata_iq_block_4d_long
):
    """Irregular timestamps outside complete clutter windows do not prevent filtering."""
    times = np.arange(100) * 0.1
    times[95:] += 1.0
    iq = create_voxeldata(
        sample_voxeldata_iq_block_4d_long[:, :1, :1, :1],
        dims=("time", "k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
        time=xr.DataArray(
            times,
            dims="time",
            attrs={
                "units": "s",
                "volume_acquisition_reference": "start",
                "volume_acquisition_duration": 0.1,
            },
        ),
    )
    with pytest.warns(UserWarning, match="10 input volumes will be dropped"):
        result = process_iq_to_power_doppler(
            iq, clutter_window_width=30, filter_method="butterworth", low_cutoff=1.0
        ).compute()
    expected = np.concatenate(
        [
            compute_power_doppler_volume(
                iq.values[start : start + 30],
                fs=10.0,
                filter_method="butterworth",
                low_cutoff=1.0,
            )
            for start in (0, 30, 60)
        ]
    )
    assert_allclose(result.values, expected)


class _ProcessedTimingKwargs(TypedDict):
    clutter_window_width: int
    clutter_window_stride: int
    inner_window_width: int
    inner_window_stride: int
    processed_time_reference: NotRequired[Literal["start", "center", "end"]]


class TestComputeProcessedVolumeTimes:
    """Tests for compute_processed_volume_timings function."""

    @staticmethod
    def _make_iq(
        time_values: npt.ArrayLike,
        *,
        volume_acquisition_duration: float,
        volume_acquisition_reference: str = "start",
    ) -> xr.DataArray:
        time_values = np.asarray(time_values, dtype=np.float64)
        return create_voxeldata(
            np.ones((time_values.size, 1, 1, 1), dtype=np.complex128),
            dims=("time", "k", "j", "i"),
            time=xr.DataArray(
                time_values,
                dims=("time",),
                attrs={
                    "units": "s",
                    "volume_acquisition_duration": volume_acquisition_duration,
                    "volume_acquisition_reference": volume_acquisition_reference,
                },
            ),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )

    @pytest.mark.parametrize(
        ("output_ref", "expected"),
        [
            ("start", [0.0]),  # onset of first frame
            ("center", [0.5]),  # 0.0 + 0.5 * 10 * 0.1 = 0.5
            ("end", [1.0]),  # 0.0 + 1.0 * 10 * 0.1 = 1.0
        ],
    )
    def test_single_window_output_reference(self, output_ref, expected):
        """Single window with different output timing references."""
        iq = self._make_iq(np.arange(10) * 0.1, volume_acquisition_duration=0.1)
        result, durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=10,
            clutter_window_stride=10,
            inner_window_width=10,
            inner_window_stride=10,
            processed_time_reference=output_ref,
        )
        assert_allclose(result, expected)
        assert_allclose(durations, [1.0])

    def test_defaults_to_input_time_reference(self):
        """Processed timings reuse the input reference when none is provided."""
        iq = self._make_iq(
            np.arange(10) * 0.1,
            volume_acquisition_duration=0.1,
            volume_acquisition_reference="center",
        )

        result, durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=10,
            clutter_window_stride=10,
            inner_window_width=10,
            inner_window_stride=10,
        )

        assert_allclose(result, [0.45])
        assert_allclose(durations, [1.0])

    def test_single_timepoint_raises(self):
        """A single-timepoint `time` dimension raises ValueError.

        Regression test: `ensure_voxeldata` dropped the `require_time=True`
        guard the old `ensure_iq` used to pass, so a single-timepoint IQ array
        used to silently pass validation instead of raising here.
        """
        iq = self._make_iq([0.0], volume_acquisition_duration=0.002)

        with pytest.raises(ValueError, match="more than 1 timepoint"):
            compute_processed_volume_timings(
                iq,
                clutter_window_width=1,
                clutter_window_stride=1,
                inner_window_width=1,
                inner_window_stride=1,
            )

    def test_single_frame_center(self):
        """Single-frame window: center is onset + volume_duration / 2."""
        # Verifies the bin model: a single frame at t=0 with duration 2 ms has
        # its center at 1 ms, not 0 ms (which the old discrete midpoint gave). A
        # second, far-away timepoint keeps `iq` a valid (>1 timepoint) VoxelData
        # array without affecting the first window's own timing.
        iq = self._make_iq([0.0, 100.0], volume_acquisition_duration=0.002)
        result, durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=1,
            clutter_window_stride=1,
            inner_window_width=1,
            inner_window_stride=1,
            processed_time_reference="center",
        )
        assert_allclose(result[0], 0.001)
        assert_allclose(durations[0], 0.002)

    def test_multiple_windows_values(self):
        """Multiple windows produce correct timestamps."""
        iq = self._make_iq(np.arange(100) * 0.1, volume_acquisition_duration=0.1)
        result, durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=50,
            clutter_window_stride=50,
            inner_window_width=25,
            inner_window_stride=25,
            processed_time_reference="center",
        )
        # 2 outer windows (start at 0, 50), 2 inner windows each (offset 0, 25).
        # Centers: 0.0 + 0.5*25*0.1=1.25, 2.5+1.25=3.75, 5.0+1.25=6.25, 7.5+1.25=8.75.
        assert_allclose(result, [1.25, 3.75, 6.25, 8.75])
        assert_allclose(durations, [2.5, 2.5, 2.5, 2.5])

    @pytest.mark.parametrize(
        ("volume_ref", "output_ref", "expected"),
        [
            # Input timestamps are centers; recover onset: 0.0 - 0.5*0.1 = -0.05.
            ("center", "start", [-0.05]),
            # Input timestamps are ends; recover onset: 0.0 - 1.0*0.1 = -0.1.
            ("end", "start", [-0.1]),
            # Input timestamps are centers; output center: 0.0 + (0.5*10 - 0.5)*0.1 = 0.45.
            ("center", "center", [0.45]),
        ],
    )
    def test_volume_time_reference_conversion(self, volume_ref, output_ref, expected):
        """volume_time_reference correctly shifts onset recovery."""
        iq = self._make_iq(
            np.arange(10) * 0.1,
            volume_acquisition_duration=0.1,
            volume_acquisition_reference=volume_ref,
        )
        result, _ = compute_processed_volume_timings(
            iq,
            clutter_window_width=10,
            clutter_window_stride=10,
            inner_window_width=10,
            inner_window_stride=10,
            processed_time_reference=output_ref,
        )
        assert_allclose(result, expected)

    def test_invalid_processed_reference_raises(self):
        """Invalid processed timing reference raises ValueError."""
        iq = self._make_iq(np.arange(10) * 0.1, volume_acquisition_duration=0.1)

        with pytest.raises(ValueError, match="processed_time_reference"):
            compute_processed_volume_timings(
                iq,
                clutter_window_width=10,
                clutter_window_stride=10,
                inner_window_width=10,
                inner_window_stride=10,
                processed_time_reference="invalid",  # ty: ignore[invalid-argument-type]
            )

    def test_matches_docstring_example(self):
        """Result matches the examples from the docstring."""
        iq = self._make_iq(np.arange(100) * 0.1, volume_acquisition_duration=0.1)
        kwargs: _ProcessedTimingKwargs = {
            "clutter_window_width": 50,
            "clutter_window_stride": 50,
            "inner_window_width": 50,
            "inner_window_stride": 50,
            "processed_time_reference": "start",
        }
        output_times, output_durations = compute_processed_volume_timings(iq, **kwargs)
        assert_allclose(
            output_times,
            [0.0, 5.0],
        )
        assert_allclose(output_durations, [5.0, 5.0])
        output_times, output_durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=kwargs["clutter_window_width"],
            clutter_window_stride=kwargs["clutter_window_stride"],
            inner_window_width=kwargs["inner_window_width"],
            inner_window_stride=kwargs["inner_window_stride"],
            processed_time_reference="center",
        )
        assert_allclose(
            output_times,
            [2.5, 7.5],
        )
        assert_allclose(output_durations, [5.0, 5.0])

    def test_uses_actual_window_span_when_there_is_dead_time(self):
        """Window timestamps use the observed first/last spacing, not n * duration."""
        iq = self._make_iq([0.0, 2.0, 4.0], volume_acquisition_duration=1.0)

        assert_allclose(
            compute_processed_volume_timings(
                iq,
                clutter_window_width=3,
                clutter_window_stride=3,
                inner_window_width=3,
                inner_window_stride=3,
                processed_time_reference="center",
            )[0],
            [2.5],
        )
        assert_allclose(
            compute_processed_volume_timings(
                iq,
                clutter_window_width=3,
                clutter_window_stride=3,
                inner_window_width=3,
                inner_window_stride=3,
                processed_time_reference="end",
            )[0],
            [5.0],
        )

    def test_returns_varying_window_durations(self):
        """Returned window durations reflect gaps between acquisitions."""
        iq = self._make_iq([0.0, 1.0, 3.0, 4.0, 7.0], volume_acquisition_duration=0.5)

        _, durations = compute_processed_volume_timings(
            iq,
            clutter_window_width=5,
            clutter_window_stride=5,
            inner_window_width=2,
            inner_window_stride=1,
            processed_time_reference="start",
        )

        assert_allclose(durations, [1.5, 2.5, 1.5, 3.5])


class TestComputePowerDopplerVolume:
    """Tests for compute_power_doppler_volume function."""

    def test_butterworth_no_cutoffs_requires_4d(self, sample_voxeldata_iq_block_4d):
        """Bypassing filtering still requires a temporal axis and three spatial axes."""
        with pytest.raises(ValueError, match="must be 4D"):
            compute_power_doppler_volume(
                sample_voxeldata_iq_block_4d[..., 0], filter_method="butterworth"
            )

    def test_matches_reference_implementation(self, sample_voxeldata_iq_block_4d):
        """Result matches reference: mean(|filtered_block|^2)."""
        # No filtering (no cutoffs) so filtered_block = block.
        result = compute_power_doppler_volume(sample_voxeldata_iq_block_4d)

        expected = np.mean(np.abs(sample_voxeldata_iq_block_4d) ** 2, axis=0)
        # Result has shape (1, z, y, x) due to single window.
        assert_allclose(result[0], expected)

    def test_matches_reference_with_svd_filter(
        self, sample_voxeldata_iq_block_4d, spatial_mask
    ):
        """Result with SVD filter matches reference implementation."""
        low_cutoff, high_cutoff = 2, 8
        time, _z, _y, _x = sample_voxeldata_iq_block_4d.shape

        # Reference: apply SVD filter manually then compute power Doppler.
        signals = sample_voxeldata_iq_block_4d.reshape(time, -1)
        masked_signals = signals[:, spatial_mask.ravel()].astype(np.cdouble)
        u, _, _ = np.linalg.svd(masked_signals, full_matrices=False)
        clutter_vectors = np.concatenate(
            [u[:, :low_cutoff], u[:, high_cutoff:]], axis=1
        )
        filtered_signals = (
            signals - clutter_vectors @ clutter_vectors.conj().T @ signals
        )
        filtered_block = filtered_signals.reshape(sample_voxeldata_iq_block_4d.shape)
        expected = np.mean(np.abs(filtered_block) ** 2, axis=0)

        result = compute_power_doppler_volume(
            sample_voxeldata_iq_block_4d,
            filter_method="svd_indices",
            clutter_mask=spatial_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
        )

        assert_allclose(result[0], expected, rtol=1e-5, atol=1e-10)

    def test_butterworth_without_fs_raises(self, sample_voxeldata_iq_block_4d_long):
        """Butterworth filter without fs raises ValueError."""
        with pytest.raises(ValueError, match="sampling frequency must be provided"):
            compute_power_doppler_volume(
                sample_voxeldata_iq_block_4d_long,
                filter_method="butterworth",
                low_cutoff=5.0,
            )

    def test_invalid_filter_method_raises(self, sample_voxeldata_iq_block_4d):
        """Invalid filter_method raises ValueError."""
        with pytest.raises(ValueError, match="Unknown clutter filter method"):
            compute_power_doppler_volume(
                sample_voxeldata_iq_block_4d,
                filter_method="invalid",  # type: ignore
            )

    def test_svd_indices_with_float_cutoffs_raises(self, sample_voxeldata_iq_block_4d):
        """SVD indices filter with float cutoffs raises ValueError."""
        with pytest.raises(ValueError, match="must both be integers"):
            compute_power_doppler_volume(
                sample_voxeldata_iq_block_4d,
                filter_method="svd_indices",
                low_cutoff=1.5,
            )


class TestComputeAxialVelocityVolume:
    """Tests for compute_axial_velocity_volume function."""

    @pytest.mark.parametrize("lag", [1, 2])
    def test_matches_reference_kasai_estimator(self, sample_voxeldata_iq_block_4d, lag):
        """Result matches the standard Kasai estimator."""
        fs = 100.0
        transmit_frequency = 15.625e6
        beamforming_sound_velocity = 1540.0

        autocorrelation = sample_voxeldata_iq_block_4d[lag:] * np.conj(
            sample_voxeldata_iq_block_4d[:-lag]
        )
        average_phase = np.angle(autocorrelation.mean(axis=0))
        expected = (
            average_phase
            * fs
            * beamforming_sound_velocity
            / (4 * np.pi * transmit_frequency * lag)
        )

        result = compute_axial_velocity_volume(
            sample_voxeldata_iq_block_4d,
            fs=fs,
            transmit_frequency=transmit_frequency,
            beamforming_sound_velocity=beamforming_sound_velocity,
            lag=lag,
        )

        assert_allclose(result[0], expected, rtol=1e-5)

    def test_spatial_kernel_accepts_per_axis_sizes(
        self, monkeypatch, sample_voxeldata_iq_block_4d
    ):
        """Per-axis spatial kernels are passed to the median filter."""
        import scipy.signal as sp_signal

        kernel_sizes: list[tuple[int, ...]] = []
        real_medfilt = sp_signal.medfilt

        def wrapped_medfilt(volume, kernel_size):
            kernel_sizes.append(tuple(kernel_size))
            return real_medfilt(volume, kernel_size)

        monkeypatch.setattr(sp_signal, "medfilt", wrapped_medfilt)

        compute_axial_velocity_volume(
            sample_voxeldata_iq_block_4d,
            fs=100.0,
            spatial_kernel=(1, 3, 5),
        )

        assert kernel_sizes == [(1, 3, 5)]

    def test_spatial_kernel_larger_than_volume_fits_each_axis(
        self, sample_voxeldata_iq_block_4d
    ):
        """A kernel larger than the volume shrinks to the largest odd size that fits.

        Regression test: a kernel clipped to an even axis size was rounded up past the
        axis, so SciPy warned that the kernel exceeded the volume extent.
        """
        import scipy.signal as sp_signal

        unfiltered = compute_axial_velocity_volume(
            sample_voxeldata_iq_block_4d, fs=100.0
        )
        # The (4, 6, 8) spatial shape fits odd kernel sizes of at most (3, 5, 7).
        expected = sp_signal.medfilt(unfiltered[0], (3, 5, 7))

        result = compute_axial_velocity_volume(
            sample_voxeldata_iq_block_4d, fs=100.0, spatial_kernel=9
        )

        assert_allclose(result[0], expected, rtol=1e-12)

    def test_spatial_kernel_rejects_invalid_sequences(
        self, sample_voxeldata_iq_block_4d
    ):
        """Spatial kernels must be positive length-3 integer sizes."""
        with pytest.raises(ValueError, match="length-3 sequence"):
            compute_axial_velocity_volume(
                sample_voxeldata_iq_block_4d,
                fs=100.0,
                spatial_kernel=cast("Any", (3, 3)),
            )

        with pytest.raises(ValueError, match="must be positive"):
            compute_axial_velocity_volume(
                sample_voxeldata_iq_block_4d,
                fs=100.0,
                spatial_kernel=(1, 0, 3),
            )


class TestProcessIqBlocks:
    """Tests for process_iq_blocks function."""

    def test_defaults_window_width_and_stride_to_chunk_size(
        self, sample_voxeldata_iq_dataarray
    ):
        """Missing window params default to the time chunk size."""
        iq = da.from_array(sample_voxeldata_iq_dataarray.values, chunks=(5, 4, 6, 8))

        def process_func(block: np.ndarray, **kwargs) -> np.ndarray:
            return block.mean(axis=0, keepdims=True)

        result = process_iq_blocks(
            iq,
            process_func=process_func,
            output_shape=(1, 4, 6, 8),
            output_dtype=np.complex128,
        )

        expected = np.stack(
            [
                sample_voxeldata_iq_dataarray.values[i : i + 5].mean(axis=0)
                for i in range(0, 20, 5)
            ],
            axis=0,
        )
        assert result.shape == expected.shape
        assert_allclose(result.compute(), expected)

    def test_non_overlapping_windows_use_map_blocks(self, monkeypatch):
        """Non-overlapping windows dispatch to `dask.array.map_blocks`."""
        iq = da.from_array(np.arange(20 * 2 * 3).reshape(20, 2, 3), chunks=(5, 2, 3))
        map_blocks_called = False
        real_map_blocks = da.map_blocks

        def process_func(block: np.ndarray, **kwargs) -> np.ndarray:
            return block.mean(axis=0, keepdims=True)

        def wrapped_map_blocks(*args, **kwargs):
            nonlocal map_blocks_called
            map_blocks_called = True
            return real_map_blocks(*args, **kwargs)

        monkeypatch.setattr(da, "map_blocks", wrapped_map_blocks)

        result = process_iq_blocks(
            iq,
            process_func=process_func,
            window_width=5,
            window_stride=5,
            output_shape=(1, 2, 3),
            output_dtype=np.float64,
        )

        expected = np.stack(
            [iq.compute()[i : i + 5].mean(axis=0) for i in range(0, 20, 5)], axis=0
        )

        assert map_blocks_called
        assert_allclose(result.compute(), expected)

    def test_non_overlapping_reduced_outputs_use_map_blocks(self, monkeypatch):
        """Non-overlapping windows infer reduced output axes with `map_blocks`."""
        iq = da.from_array(
            np.arange(20 * 2 * 3 * 4).reshape(20, 2, 3, 4),
            chunks=(5, 2, 3, 4),
        )
        map_blocks_called = False
        real_map_blocks = da.map_blocks

        def process_func(block: np.ndarray, **kwargs) -> np.ndarray:
            return block.sum(axis=(1, 2, 3))

        def wrapped_map_blocks(*args, **kwargs):
            nonlocal map_blocks_called
            map_blocks_called = True
            return real_map_blocks(*args, **kwargs)

        monkeypatch.setattr(da, "map_blocks", wrapped_map_blocks)

        result = process_iq_blocks(
            iq,
            process_func=process_func,
            window_width=5,
            window_stride=5,
            output_shape=(5,),
            output_dtype=np.int64,
        )

        expected = iq.compute().sum(axis=(1, 2, 3))

        assert map_blocks_called
        assert_array_equal(result.compute(), expected)

    def test_overlapping_windows_match_reference_implementation(self):
        """Overlapping windows match a naive sliding-window reference."""
        iq = da.from_array(np.arange(21 * 2 * 3).reshape(21, 2, 3), chunks=(5, 2, 3))

        def process_func(block: np.ndarray, **kwargs) -> np.ndarray:
            return block.mean(axis=0, keepdims=True)

        result = process_iq_blocks(
            iq,
            process_func=process_func,
            window_width=5,
            window_stride=2,
            output_shape=(1, 2, 3),
            output_dtype=np.float64,
        )

        iq_values = iq.compute()
        expected = np.stack(
            [
                iq_values[start : start + 5].mean(axis=0)
                for start in range(0, 21 - 5 + 1, 2)
            ],
            axis=0,
        )

        assert_allclose(result.compute(), expected)

    def test_overlapping_windows_match_reference_with_spatial_chunks(self):
        """Overlapping windows remain correct for spatially chunked inputs."""
        iq = da.from_array(
            np.arange(21 * 4 * 6 * 8).reshape(21, 4, 6, 8),
            chunks=(5, 2, 3, 4),
        )

        def process_func(block: np.ndarray, **kwargs) -> np.ndarray:
            return block.mean(axis=0, keepdims=True)

        result = process_iq_blocks(
            iq,
            process_func=process_func,
            window_width=5,
            window_stride=2,
            output_shape=(1, 4, 6, 8),
            output_dtype=np.float64,
        )

        iq_values = iq.compute()
        expected = np.stack(
            [
                iq_values[start : start + 5].mean(axis=0)
                for start in range(0, 21 - 5 + 1, 2)
            ],
            axis=0,
        )

        assert_allclose(result.compute(), expected)

    def test_stride_greater_than_width_raises(self, sample_voxeldata_iq_dataarray):
        """window_stride > window_width raises ValueError."""
        iq = sample_voxeldata_iq_dataarray
        dask_iq = da.from_array(iq.data)

        with pytest.raises(ValueError, match="must be less than or equal"):
            process_iq_blocks(
                dask_iq,
                process_func=compute_power_doppler_volume,
                window_width=5,
                window_stride=10,
                output_shape=(1, 4, 6, 8),
                output_dtype=np.float64,
            )

    def test_warns_when_frames_dropped(self, sample_voxeldata_iq_dataarray):
        """Warns when input volumes don't fit into complete windows."""
        iq = sample_voxeldata_iq_dataarray
        dask_iq = da.from_array(iq.data)

        with pytest.warns(UserWarning, match="input volumes will be dropped"):
            # 20 volumes, width=7, stride=7 -> 2 windows (14 used), 6 dropped.
            process_iq_blocks(
                dask_iq,
                process_func=compute_power_doppler_volume,
                window_width=7,
                window_stride=7,
                output_shape=(1, 4, 6, 8),
                output_dtype=np.float64,
            )


class TestProcessIqToPowerDoppler:
    """Tests for process_iq_to_power_doppler function."""

    def test_wrong_dimensions_raises(self, rng):
        """DataArray with wrong dimensions raises ValueError."""
        base = xr.DataArray(
            rng.random((10, 4, 6)) + 1j * rng.random((10, 4, 6)),
            dims=("time", "j", "i"),
            coords={
                "time": xr.DataArray(
                    np.arange(10),
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 1.0,
                    },
                ),
                "j": np.arange(4),
                "i": np.arange(6),
            },
        )
        with pytest.raises(
            ValueError,
            match=(
                "must have all native voxel dims"
                "|must include all native voxel dimensions"
                "|missing voxel dimension"
            ),
        ):
            process_iq_to_power_doppler(base)

    def test_non_complex_data_raises(self, sample_voxeldata_iq_dataarray):
        """Non-complex data raises TypeError."""
        iq = sample_voxeldata_iq_dataarray.copy(
            data=np.real(sample_voxeldata_iq_dataarray.values)
        )

        with pytest.raises(TypeError, match="Expected data dtype compatible"):
            process_iq_to_power_doppler(iq)

    def test_single_timepoint_raises(self, sample_voxeldata_iq_dataarray):
        """A single-timepoint `time` dimension raises ValueError.

        Regression test: `ensure_voxeldata` dropped the `require_time=True`
        guard the old `ensure_iq` used to pass, so a single-timepoint IQ array
        used to silently pass validation instead of raising here.
        """
        with pytest.raises(ValueError, match="more than 1 timepoint"):
            process_iq_to_power_doppler(sample_voxeldata_iq_dataarray.isel(time=[0]))

    def test_output_has_correct_attributes(self, sample_voxeldata_iq_dataarray):
        """Output DataArray has expected attributes."""
        result = process_iq_to_power_doppler(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=10,
            clutter_window_stride=5,
            doppler_window_width=2,
            doppler_window_stride=1,
            low_cutoff=1,
            high_cutoff=8,
        )

        assert result.name == "power_doppler"
        assert result.attrs["units"] == "a.u."
        assert result.attrs["clutter_filters"] == "Index-based SVD [1, 8["
        assert result.attrs["clutter_filter_window_duration"] == pytest.approx(1.0)
        assert result.attrs["clutter_filter_window_stride"] == pytest.approx(0.5)
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.2)
        assert result.time.values[1] - result.time.values[0] == pytest.approx(0.1)
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "start"

    def test_chunked_overlapping_windows_match_reference_implementation(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Chunked overlapping power Doppler windows match a naive reference."""
        iq = sample_voxeldata_iq_dataarray.copy(
            data=da.from_array(
                sample_voxeldata_iq_dataarray.values, chunks=(5, 4, 6, 8)
            )
        )

        result = process_iq_to_power_doppler(
            iq,
            clutter_window_width=6,
            clutter_window_stride=1,
            doppler_window_width=2,
            doppler_window_stride=2,
        ).compute()

        expected = np.concatenate(
            [
                compute_power_doppler_volume(
                    sample_voxeldata_iq_dataarray.values[start : start + 6],
                    doppler_window_width=2,
                    doppler_window_stride=2,
                )
                for start in range(sample_voxeldata_iq_dataarray.sizes["time"] - 6 + 1)
            ],
            axis=0,
        )
        expected_times, _ = compute_processed_volume_timings(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=6,
            clutter_window_stride=1,
            inner_window_width=2,
            inner_window_stride=2,
        )

        assert result.sizes["time"] == expected.shape[0] == expected_times.shape[0]
        assert_allclose(result.values, expected)
        assert_allclose(result.coords["time"].values, expected_times)

    def test_butterworth_uses_time_coord_step_as_fs(
        self, sample_voxeldata_iq_dataarray
    ):
        """Butterworth filter design uses the time coordinate step, not scanner provenance."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq.attrs["compound_sampling_frequency"] = 100.0

        # Time coord step is 0.1 s → fs = 10 Hz, so Nyquist is 5 Hz. If the code used
        # compound_sampling_frequency instead, 30 Hz would incorrectly look valid.
        with pytest.raises(ValueError, match="must be in range"):
            process_iq_to_power_doppler(
                iq,
                clutter_window_width=20,
                filter_method="butterworth",
                low_cutoff=30.0,
            )

    def test_duration_metadata_from_actual_timestamps(
        self, sample_voxeldata_iq_dataarray
    ):
        """volume_acquisition_duration is computed from actual window timestamps."""
        result = process_iq_to_power_doppler(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=20,
            clutter_window_stride=5,
            doppler_window_width=4,
            doppler_window_stride=2,
        )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.4)

    def test_duration_metadata_set_without_time_coord_units(
        self, sample_voxeldata_iq_dataarray
    ):
        """volume_acquisition_duration is always set even when time coord has no units."""
        iq = sample_voxeldata_iq_dataarray.assign_coords(
            time=xr.DataArray(np.arange(20) * 0.1, dims=("time",))
        )

        with pytest.warns(UserWarning, match="missing"):
            result = process_iq_to_bmode(
                iq, bmode_window_width=10, bmode_window_stride=5
            )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1.0)
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "start"

    def test_duration_metadata_preserves_time_coordinate_units(
        self, sample_voxeldata_iq_dataarray
    ):
        """Window timing metadata stays in the native time-coordinate units."""
        iq = sample_voxeldata_iq_dataarray.assign_coords(
            time=xr.DataArray(
                np.arange(20) * 100.0,
                dims=("time",),
                attrs={"units": "ms"},
            )
        )

        with pytest.warns(UserWarning, match="volume_acquisition_duration"):
            result = process_iq_to_bmode(
                iq, bmode_window_width=10, bmode_window_stride=5
            )

        assert_allclose(result.coords["time"].values, [0.0, 500.0, 1000.0])
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1000.0)
        assert result.attrs["bmode_integration_duration"] == pytest.approx(1000.0)

    def test_varying_window_durations_warn_and_store_median(
        self, sample_voxeldata_iq_dataarray
    ):
        """Variable output-window durations warn and store the median metadata value."""
        iq = sample_voxeldata_iq_dataarray.isel(time=slice(0, 5)).assign_coords(
            time=xr.DataArray(
                [0.0, 1.0, 3.0, 4.0, 7.0],
                dims=("time",),
                attrs={"units": "s", "volume_acquisition_reference": "start"},
            )
        )

        with pytest.warns(
            UserWarning,
            match="volume_acquisition_duration|B-mode integration (duration|stride) varies",
        ):
            result = process_iq_to_bmode(
                iq, bmode_window_width=2, bmode_window_stride=1
            )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(3.0)
        assert result.attrs["bmode_integration_duration"] == pytest.approx(3.0)

    def test_single_frame_butterworth_without_cutoffs(
        self, sample_voxeldata_iq_dataarray
    ):
        """Each unfiltered frame yields its squared magnitude at its own timestamp."""
        iq = sample_voxeldata_iq_dataarray
        result = process_iq_to_power_doppler(
            iq, clutter_window_width=1, filter_method="butterworth"
        )
        assert_allclose(result.compute().values, np.abs(iq.values) ** 2)
        assert_array_equal(result.time.values, iq.time.values)

    def test_butterworth_non_uniform_time_raises(self, sample_voxeldata_iq_dataarray):
        """Butterworth filtering rejects non-uniform time coordinates."""
        iq = sample_voxeldata_iq_dataarray.assign_coords(
            time=xr.DataArray(
                [0.0, 0.1, 0.25, 0.35, 0.5] + list(np.arange(6, 21) * 0.1),
                dims=("time",),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        with pytest.raises(ValueError, match="regularly sampled `time` coordinate"):
            process_iq_to_power_doppler(
                iq,
                clutter_window_width=4,
                clutter_window_stride=2,
                filter_method="butterworth",
                low_cutoff=1.0,
                doppler_window_width=2,
                doppler_window_stride=1,
            )

    def test_duration_falls_back_to_compound_sampling_frequency_with_warning(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Missing explicit duration falls back to compound_sampling_frequency with warning."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq.coords["time"].attrs.pop("volume_acquisition_duration", None)

        with pytest.warns(UserWarning, match="volume_acquisition_duration"):
            result = process_iq_to_bmode(
                iq, bmode_window_width=1, bmode_window_stride=1
            )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1.0 / iq.attrs["compound_sampling_frequency"])

    def test_duration_falls_back_to_time_spacing_with_warning(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Missing explicit duration and scanner rate falls back to time spacing."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq.coords["time"].attrs.pop("volume_acquisition_duration", None)
        iq.attrs.pop("compound_sampling_frequency", None)

        with pytest.warns(UserWarning, match="volume_acquisition_duration"):
            result = process_iq_to_bmode(
                iq, bmode_window_width=1, bmode_window_stride=1
            )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.1)

    def test_duration_irregular_time_spacing_warns_about_median_approximation(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Irregular timing emits warnings about approximate timing metadata."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq.attrs.pop("compound_sampling_frequency", None)
        iq = iq.assign_coords(
            time=xr.DataArray(
                [0.0, 0.1, 0.25, 0.45] + list(np.arange(5, 21) * 0.1),
                dims=("time",),
                attrs={"units": "s", "volume_acquisition_reference": "start"},
            )
        )

        with pytest.warns(
            UserWarning,
            match=(
                "volume_acquisition_duration|median approximation|"
                "B-mode integration stride varies"
            ),
        ):
            result = process_iq_to_bmode(
                iq, bmode_window_width=1, bmode_window_stride=1
            )

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(np.median(np.diff(iq.coords["time"].values)))

    def test_accessor_delegates_to_process_iq_to_power_doppler(
        self, sample_voxeldata_iq_dataarray
    ):
        """Xarray accessor calls process_iq_to_power_doppler with the correct arguments."""
        from unittest.mock import patch

        import confusius  # noqa: F401 — registers the fusi accessor.

        iq = sample_voxeldata_iq_dataarray

        with patch("confusius.xarray.iq.process_iq_to_power_doppler") as mock_fn:
            iq.fusi.iq.process_to_power_doppler(
                clutter_window_width=20,
                clutter_window_stride=10,
                filter_method="svd_indices",
                clutter_mask=None,
                low_cutoff=2,
                high_cutoff=8,
                butterworth_order=4,
                doppler_window_width=10,
                doppler_window_stride=5,
                butterworth_padtype="even",
                butterworth_padlen=3,
            )

        mock_fn.assert_called_once_with(
            iq,
            clutter_window_width=20,
            clutter_window_stride=10,
            filter_method="svd_indices",
            clutter_mask=None,
            low_cutoff=2,
            high_cutoff=8,
            butterworth_order=4,
            doppler_window_width=10,
            doppler_window_stride=5,
            butterworth_padtype="even",
            butterworth_padlen=3,
        )

    def test_output_preserves_voxel_to_world_geometry(
        self, sample_voxeldata_iq_dataarray
    ):
        """Output carries over the input's voxel-to-world geometry, not just its shape.

        Regression test: constructing the output via a bare `xr.DataArray(coords=...)`
        with the input's derived `z`/`y`/`x` coordinates silently drops the
        `VoxelToWorldIndex` backing them, since spatial processing only ever resamples
        the `time` axis.
        """
        result = process_iq_to_power_doppler(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=20,
            clutter_window_stride=5,
            doppler_window_width=4,
            doppler_window_stride=2,
        )

        canonicalize_voxeldata(result)
        assert_allclose(
            result.vd.voxel_to_world,
            sample_voxeldata_iq_dataarray.vd.voxel_to_world,
        )


class TestProcessIqToAxialVelocity:
    """Tests for process_iq_to_axial_velocity function."""

    def test_missing_required_attributes_raises(self, sample_voxeldata_iq_dataarray):
        """Raises ValueError when required attributes are missing."""
        # Remove required attribute from the iq DataArray.
        sample_voxeldata_iq_dataarray.attrs.pop("transmit_frequency", None)

        with pytest.raises(ValueError, match="Missing required DataArray attributes"):
            process_iq_to_axial_velocity(sample_voxeldata_iq_dataarray)

    def test_single_timepoint_raises(self, sample_voxeldata_iq_dataarray):
        """A single-timepoint `time` dimension raises ValueError.

        Regression test: `ensure_voxeldata` dropped the `require_time=True`
        guard the old `ensure_iq` used to pass, so a single-timepoint IQ array
        used to silently pass validation instead of raising here.
        """
        with pytest.raises(ValueError, match="more than 1 timepoint"):
            process_iq_to_axial_velocity(sample_voxeldata_iq_dataarray.isel(time=[0]))

    def test_output_has_correct_attributes(self, sample_voxeldata_iq_dataarray):
        """Output DataArray has expected attributes."""
        result = process_iq_to_axial_velocity(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=10,
            clutter_window_stride=5,
            velocity_window_width=3,
            velocity_window_stride=1,
            lag=2,
        )

        assert result.name == "axial_velocity"
        assert result.attrs["units"] == "m/s"
        assert result.attrs["clutter_filters"] == "Index-based SVD"
        assert result.attrs["clutter_filter_window_duration"] == pytest.approx(1.0)
        assert result.attrs["clutter_filter_window_stride"] == pytest.approx(0.5)
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.3)
        assert result.attrs["axial_velocity_integration_duration"] == pytest.approx(0.3)
        assert result.time.values[1] - result.time.values[0] == pytest.approx(0.1)
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "start"
        assert result.attrs["axial_velocity_lag"] == 2

    def test_uses_attrs_for_parameters(self, sample_voxeldata_iq_dataarray):
        """Uses DataArray attributes for transmit frequency and sound velocity."""
        # Set specific attribute values on the iq DataArray to verify they're used.
        sample_voxeldata_iq_dataarray.attrs["transmit_frequency"] = 10e6
        sample_voxeldata_iq_dataarray.attrs["beamforming_sound_velocity"] = 1500.0

        result = process_iq_to_axial_velocity(sample_voxeldata_iq_dataarray)

        assert result.attrs["transmit_frequency"] == 10e6
        assert result.attrs["beamforming_sound_velocity"] == 1500.0

    def test_axial_velocity_uses_time_coord_without_compound_sampling_frequency(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Axial velocity works without compound_sampling_frequency when timing lives on the time coord."""
        iq = sample_voxeldata_iq_dataarray.copy()
        iq.attrs.pop("compound_sampling_frequency", None)
        iq = iq.assign_coords(
            time=xr.DataArray(
                iq.coords["time"].values,
                dims=("time",),
                attrs={
                    **iq.coords["time"].attrs,
                    "volume_acquisition_duration": 0.1,
                },
            )
        )

        result = process_iq_to_axial_velocity(iq)

        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(2.0)

    def test_svd_energy_filter_method(self, sample_voxeldata_iq_dataarray) -> None:
        """Energy-based SVD filtering produces an axial velocity output."""
        result = process_iq_to_axial_velocity(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=10,
            filter_method="svd_energy",
            low_cutoff=0.1,
            high_cutoff=0.9,
        )

        assert result.name == "axial_velocity"

    def test_svd_cumulative_energy_filter_method(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Cumulative-energy SVD filtering produces a power Doppler output."""
        result = process_iq_to_power_doppler(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=10,
            filter_method="svd_cumulative_energy",
            low_cutoff=0.1,
            high_cutoff=0.9,
        )

        assert result.name == "power_doppler"

    def test_default_clutter_window_width_uses_time_chunk_size(
        self, sample_voxeldata_iq_dataarray
    ) -> None:
        """Missing clutter window width defaults to the time chunk size."""
        iq = sample_voxeldata_iq_dataarray.copy(
            data=da.from_array(
                sample_voxeldata_iq_dataarray.values, chunks=(5, 4, 6, 8)
            )
        )

        result = process_iq_to_power_doppler(iq)

        assert result is not None

    def test_accessor_delegates_to_process_iq_to_axial_velocity(
        self, sample_voxeldata_iq_dataarray
    ):
        """Xarray accessor calls process_iq_to_axial_velocity with the correct arguments."""
        from unittest.mock import patch

        import confusius  # noqa: F401 — registers the fusi accessor.

        iq = sample_voxeldata_iq_dataarray

        with patch("confusius.xarray.iq.process_iq_to_axial_velocity") as mock_fn:
            iq.fusi.iq.process_to_axial_velocity(
                clutter_window_width=20,
                clutter_window_stride=10,
                filter_method="svd_indices",
                clutter_mask=None,
                low_cutoff=2,
                high_cutoff=8,
                butterworth_order=4,
                velocity_window_width=10,
                velocity_window_stride=5,
                lag=2,
                spatial_kernel=3,
                butterworth_padtype=None,
                butterworth_padlen=0,
            )

        mock_fn.assert_called_once_with(
            iq,
            clutter_window_width=20,
            clutter_window_stride=10,
            filter_method="svd_indices",
            clutter_mask=None,
            low_cutoff=2,
            high_cutoff=8,
            butterworth_order=4,
            velocity_window_width=10,
            velocity_window_stride=5,
            lag=2,
            spatial_kernel=3,
            butterworth_padtype=None,
            butterworth_padlen=0,
        )

    def test_axial_velocity_output_uses_prefixed_metadata_names(
        self, sample_voxeldata_iq_dataarray
    ):
        """Axial-velocity-specific attrs use explicit `axial_velocity_` prefixes."""
        result = process_iq_to_axial_velocity(sample_voxeldata_iq_dataarray, lag=2)

        assert result.attrs["axial_velocity_lag"] == 2
        assert result.attrs["axial_velocity_spatial_kernel"] == 1
        assert "axial_velocity_estimation_method" not in result.attrs
        assert "lag" not in result.attrs
        assert "absolute_velocity" not in result.attrs
        assert "spatial_kernel" not in result.attrs
        assert "estimation_method" not in result.attrs

    def test_axial_velocity_accepts_per_axis_spatial_kernel(
        self, sample_voxeldata_iq_dataarray
    ):
        """Axial velocity metadata preserves explicit per-axis kernel sizes."""
        result = process_iq_to_axial_velocity(
            sample_voxeldata_iq_dataarray,
            spatial_kernel=(1, 3, 5),
        )

        assert result.attrs["axial_velocity_spatial_kernel"] == (1, 3, 5)

    def test_output_preserves_voxel_to_world_geometry(
        self, sample_voxeldata_iq_dataarray
    ):
        """Output carries over the input's voxel-to-world geometry, not just its shape."""
        result = process_iq_to_axial_velocity(
            sample_voxeldata_iq_dataarray,
            clutter_window_width=20,
            clutter_window_stride=5,
            velocity_window_width=4,
            velocity_window_stride=2,
        )

        canonicalize_voxeldata(result)
        assert_allclose(
            result.vd.voxel_to_world,
            sample_voxeldata_iq_dataarray.vd.voxel_to_world,
        )


class TestDataArrayClutterMask:
    """Tests for DataArray clutter mask support in wrapper functions."""

    @pytest.mark.parametrize(
        "process", [process_iq_to_power_doppler, process_iq_to_axial_velocity]
    )
    @pytest.mark.parametrize(
        "filter_method", ["svd_indices", "svd_energy", "svd_cumulative_energy"]
    )
    def test_empty_mask_raises(
        self, sample_voxeldata_iq_dataarray, process, filter_method
    ):
        """Wrappers reject empty SVD masks rather than producing unfiltered output."""
        iq = sample_voxeldata_iq_dataarray
        mask = iq.isel(time=0, drop=True).copy(data=np.zeros(iq.shape[1:], dtype=bool))
        with pytest.raises(ValueError, match="select at least one voxel"):
            process(iq, clutter_mask=mask, filter_method=filter_method)

    def test_dataarray_mask_matches_reference_power_doppler(
        self, sample_voxeldata_iq_dataarray, spatial_mask
    ):
        """DataArray mask matches numpy reference for power Doppler."""
        iq = sample_voxeldata_iq_dataarray
        n_time = iq.sizes["time"]

        mask_dataarray = iq.isel(time=0, drop=True).copy(data=spatial_mask)

        result = process_iq_to_power_doppler(
            iq,
            clutter_window_width=n_time,
            clutter_window_stride=n_time,
            doppler_window_width=n_time,
            doppler_window_stride=n_time,
            clutter_mask=mask_dataarray,
            low_cutoff=2,
            high_cutoff=8,
        )

        expected = compute_power_doppler_volume(
            iq.values,
            filter_method="svd_indices",
            clutter_mask=mask_dataarray.values,
            low_cutoff=2,
            high_cutoff=8,
        )

        assert_allclose(result.values[0], expected[0])

    def test_dataarray_mask_matches_reference_axial_velocity(
        self, sample_voxeldata_iq_dataarray, spatial_mask
    ):
        """DataArray mask matches numpy reference for axial velocity."""
        iq = sample_voxeldata_iq_dataarray
        n_time = iq.sizes["time"]

        mask_dataarray = iq.isel(time=0, drop=True).copy(data=spatial_mask)

        result = process_iq_to_axial_velocity(
            iq,
            clutter_window_width=n_time,
            clutter_window_stride=n_time,
            velocity_window_width=n_time,
            velocity_window_stride=n_time,
            clutter_mask=mask_dataarray,
            low_cutoff=2,
            high_cutoff=8,
        )

        expected = compute_axial_velocity_volume(
            iq.values,
            fs=iq.attrs["compound_sampling_frequency"],
            filter_method="svd_indices",
            clutter_mask=mask_dataarray.values,
            low_cutoff=2,
            high_cutoff=8,
            transmit_frequency=iq.attrs["transmit_frequency"],
            beamforming_sound_velocity=iq.attrs["beamforming_sound_velocity"],
        )

        assert_allclose(result.values[0], expected[0])

    def test_dataarray_mask_coordinate_mismatch_raises(
        self, sample_voxeldata_iq_dataarray, mismatched_spatial_mask_xarray
    ):
        """DataArray mask with mismatched coordinates raises ValueError."""
        iq = sample_voxeldata_iq_dataarray
        mask_dataarray = mismatched_spatial_mask_xarray

        with pytest.raises(
            ValueError,
            match=r"does not share data's voxel grid",
        ):
            process_iq_to_power_doppler(
                iq,
                clutter_mask=mask_dataarray,
                low_cutoff=2,
                high_cutoff=8,
            )

    def test_dataarray_mask_missing_coordinate_raises(
        self, sample_voxeldata_iq_dataarray, spatial_mask
    ):
        """DataArray mask missing a coordinate raises ValueError."""
        iq = sample_voxeldata_iq_dataarray

        mask_dataarray = (
            iq.isel(time=0, drop=True).copy(data=spatial_mask).drop_vars("k")
        )

        with pytest.raises(ValueError, match=r"Missing required coordinate"):
            process_iq_to_power_doppler(
                iq,
                clutter_mask=mask_dataarray,
                low_cutoff=2,
                high_cutoff=8,
            )

    def test_dataarray_mask_shape_mismatch_raises(self, sample_voxeldata_iq_dataarray):
        """DataArray mask with wrong shape raises ValueError."""
        iq = sample_voxeldata_iq_dataarray

        wrong_mask = np.ones((2, 2, 2), dtype=bool)
        mask_dataarray = iq.isel(
            time=0, k=slice(0, 2), j=slice(0, 2), i=slice(0, 2), drop=True
        ).copy(data=wrong_mask)

        with pytest.raises(
            ValueError,
            match=r"does not share data's voxel grid",
        ):
            process_iq_to_power_doppler(
                iq,
                clutter_mask=mask_dataarray,
                low_cutoff=2,
                high_cutoff=8,
            )


class TestComputeBmodeVolume:
    """Tests for compute_bmode_volume function."""

    def test_matches_reference_implementation(self, sample_voxeldata_iq_block_4d):
        """Result matches reference: mean(|block|)."""
        result = compute_bmode_volume(sample_voxeldata_iq_block_4d)

        expected = np.mean(np.abs(sample_voxeldata_iq_block_4d), axis=0)
        assert result.shape == (1, *expected.shape)
        assert_allclose(result[0], expected)

    def test_output_is_real(self, sample_voxeldata_iq_block_4d):
        """Output is real-valued (magnitude, not complex)."""
        result = compute_bmode_volume(sample_voxeldata_iq_block_4d)

        assert np.isrealobj(result)


class TestProcessIqToBmode:
    """Tests for process_iq_to_bmode function."""

    def test_wrong_dimensions_raises(self, rng):
        """DataArray with wrong dimensions raises ValueError."""
        base = xr.DataArray(
            rng.random((10, 4, 6)) + 1j * rng.random((10, 4, 6)),
            dims=("time", "j", "i"),
            coords={
                "time": xr.DataArray(
                    np.arange(10),
                    dims=["time"],
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 1.0,
                    },
                ),
                "j": np.arange(4),
                "i": np.arange(6),
            },
        )
        with pytest.raises(
            ValueError,
            match=(
                "must have all native voxel dims"
                "|must include all native voxel dimensions"
                "|missing voxel dimension"
            ),
        ):
            process_iq_to_bmode(base)

    def test_non_complex_data_raises(self, sample_voxeldata_iq_dataarray):
        """Non-complex data raises TypeError."""
        iq = sample_voxeldata_iq_dataarray.copy(
            data=np.real(sample_voxeldata_iq_dataarray.values)
        )

        with pytest.raises(TypeError, match="Expected data dtype compatible"):
            process_iq_to_bmode(iq)

    def test_single_timepoint_raises(self, sample_voxeldata_iq_dataarray):
        """A single-timepoint `time` dimension raises ValueError.

        Regression test: `ensure_voxeldata` dropped the `require_time=True`
        guard the old `ensure_iq` used to pass, so a single-timepoint IQ array
        used to silently pass validation instead of raising here.
        """
        with pytest.raises(ValueError, match="more than 1 timepoint"):
            process_iq_to_bmode(sample_voxeldata_iq_dataarray.isel(time=[0]))

    def test_output_has_correct_attributes(self, sample_voxeldata_iq_dataarray):
        """Output DataArray has expected attributes."""
        result = process_iq_to_bmode(
            sample_voxeldata_iq_dataarray,
            bmode_window_width=10,
            bmode_window_stride=5,
        )

        assert result.name == "bmode"
        assert result.attrs["units"] == "a.u."
        assert result.attrs["bmode_integration_duration"] == pytest.approx(1.0)
        assert result.time.values[1] - result.time.values[0] == pytest.approx(0.5)
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1.0)
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "start"

    def test_matches_reference_implementation(self, sample_voxeldata_iq_dataarray):
        """Output matches reference mean magnitude computation."""
        iq = sample_voxeldata_iq_dataarray
        n_time = iq.sizes["time"]

        result = process_iq_to_bmode(
            iq,
            bmode_window_width=n_time,
            bmode_window_stride=n_time,
        )

        expected = np.mean(np.abs(iq.values), axis=0)
        assert_allclose(result.values[0], expected)

    def test_default_window_uses_chunk_size(self, sample_voxeldata_iq_dataarray):
        """Default window width falls back to the IQ chunk size."""
        iq = sample_voxeldata_iq_dataarray
        n_time = iq.sizes["time"]

        # Chunk along time so chunksize[0] is known.
        dask_iq = da.from_array(iq.values, chunks=(n_time, -1, -1, -1))
        iq_chunked = iq.copy(data=dask_iq)

        result = process_iq_to_bmode(iq_chunked)

        assert result.sizes["time"] == 1

    def test_accessor_delegates_to_process_iq_to_bmode(
        self, sample_voxeldata_iq_dataarray
    ):
        """Xarray accessor calls process_iq_to_bmode with the correct arguments."""
        from unittest.mock import patch

        import confusius  # noqa: F401 — registers the fusi accessor.

        iq = sample_voxeldata_iq_dataarray

        with patch("confusius.xarray.iq.process_iq_to_bmode") as mock_fn:
            iq.fusi.iq.process_to_bmode(bmode_window_width=10, bmode_window_stride=5)

        mock_fn.assert_called_once_with(
            iq, bmode_window_width=10, bmode_window_stride=5
        )

    def test_output_preserves_voxel_to_world_geometry(
        self, sample_voxeldata_iq_dataarray
    ):
        """Output carries over the input's voxel-to-world geometry, not just its shape."""
        probe = np.eye(4)
        probe[:3, 3] = (1, 2, 3)
        iq = sample_voxeldata_iq_dataarray.vd.assign_transforms(probe=probe)
        iq = iq.vd.assign_transforms(scanner=np.eye(4))
        result = process_iq_to_bmode(
            iq,
            bmode_window_width=10,
            bmode_window_stride=5,
        )

        canonicalize_voxeldata(result)
        assert_allclose(
            result.vd.voxel_to_world,
            sample_voxeldata_iq_dataarray.vd.voxel_to_world,
        )
        assert result.vd.transforms.keys() == iq.vd.transforms.keys()
        for name, affine in iq.vd.transforms.items():
            assert_allclose(result.vd.transforms[name], affine)
