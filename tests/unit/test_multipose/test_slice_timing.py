"""Unit tests for slice timing correction."""

import numpy as np
import pytest
import xarray as xr
from scipy.interpolate import interp1d

from confusius.multipose import correct_slice_timings
from confusius.multipose.timing import build_consolidated_time_coordinate
from confusius.xarray import create_voxeldata


def _make_consolidated_da(
    ntime: int = 20,
    nz: int = 5,
    ny: int = 2,
    nx: int = 3,
    tr: float = 0.2,
    slice_offsets: np.ndarray | None = None,
    volume_acquisition_reference: str = "start",
    seed: int = 42,
) -> xr.DataArray:
    """Create a synthetic consolidated DataArray for testing."""
    rng = np.random.default_rng(seed)
    data = rng.random((ntime, nz, ny, nx), dtype=np.float64)

    time_vals = np.arange(ntime) * tr
    time_coord = xr.DataArray(
        time_vals,
        dims=["time"],
        attrs={
            "units": "s",
            "volume_acquisition_reference": volume_acquisition_reference,
        },
    )

    if slice_offsets is None:
        slice_offsets = np.linspace(0, tr * 0.8, nz)

    slice_time_vals = np.zeros((ntime, nz))
    for t in range(ntime):
        slice_time_vals[t, :] = time_vals[t] + slice_offsets

    # Slice duration cannot exceed the spacing between consecutive slices, so infer
    # it from the offsets themselves rather than hardcoding `tr`.
    sorted_diffs = np.diff(np.sort(slice_offsets))
    slice_duration = float(sorted_diffs.min()) if sorted_diffs.size else 0.0

    result = create_voxeldata(
        data,
        dims=("time", "k", "j", "i"),
        time=time_coord,
        spacing=(0.2, 0.3, 0.4),
        origin=(0.0, 0.0, 0.0),
        transforms={"lab": np.eye(4)},
        attrs={},
        name="scan_data",
    )
    return result.assign_coords(
        slice_time=xr.DataArray(
            slice_time_vals,
            dims=["time", "k"],
            attrs={
                "units": "s",
                "volume_acquisition_reference": "start",
                "volume_acquisition_duration": slice_duration,
            },
        )
    )


def _naive_correct_slice_timings(
    da: xr.DataArray, timing_coord_name: str, target_times: np.ndarray | None = None
) -> np.ndarray:
    """Reference: naive per-voxel interp1d loop, equivalent to the pre-apply_ufunc impl."""
    if target_times is None:
        target_times = da.coords["time"].values
    timing_values = da.coords[timing_coord_name].values
    sweep_dim = da.coords[timing_coord_name].dims[1]
    sweep_dim_idx = da.dims.index(sweep_dim)
    other_dims = [d for d in da.dims if d not in ("time", sweep_dim)]
    result = np.empty_like(da.values)
    for s in range(timing_values.shape[1]):
        acq_times = timing_values[:, s]
        for idx in np.ndindex(tuple(da.sizes[d] for d in other_dims)):
            sel: list[int | slice] = [slice(None)] * len(da.dims)
            sel[sweep_dim_idx] = s
            for i, d in enumerate(other_dims):
                sel[da.dims.index(d)] = idx[i]
            sel_t = tuple(sel)
            result[sel_t] = interp1d(
                acq_times,
                da.values[sel_t],
                bounds_error=False,
                fill_value="extrapolate",
            )(target_times)
    return result


class TestCorrectSliceTiming:
    """Tests for correct_slice_timings."""

    # ------------------------------------------------------------------
    # Error paths
    # ------------------------------------------------------------------

    def test_raises_missing_time_dim(self) -> None:
        """Raises ValueError if DataArray has no time dimension."""
        da = xr.DataArray(
            np.zeros((5, 3, 2)),
            dims=("z", "y", "x"),
            coords={"z": np.arange(5), "y": np.arange(3), "x": np.arange(2)},
        )
        with pytest.raises(ValueError, match="'time' dimension"):
            correct_slice_timings(da)

    def test_raises_chunked_time(self, consolidated_scan_4d: xr.DataArray) -> None:
        """Raises ValueError if the time dimension is chunked."""
        pytest.importorskip("dask.array")
        da_chunked = consolidated_scan_4d.chunk({"time": 1})
        with pytest.raises(ValueError, match="chunked along the 'time' dimension"):
            correct_slice_timings(da_chunked)

    def test_raises_missing_timing_coord(self) -> None:
        """Raises ValueError if DataArray has neither slice_time nor pose-dependent time."""
        da = _make_consolidated_da(ntime=5, nz=3, ny=2, nx=2).drop_vars("slice_time")
        with pytest.raises(
            ValueError, match="neither a 'slice_time' coordinate nor a pose-dependent"
        ):
            correct_slice_timings(da)

    def test_raises_invalid_slice_time_dims(self) -> None:
        """Raises ValueError if slice_time has wrong dimensions."""
        da = _make_consolidated_da(ntime=5, nz=3, ny=2, nx=2).drop_vars("slice_time")
        da = da.assign_coords(
            slice_time=xr.DataArray(
                np.zeros((5, 3, 2)),
                dims=("time", "k", "j"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.2,
                },
            )
        )
        with pytest.raises(ValueError, match="dims \\('time', <sweep_dim>\\)"):
            correct_slice_timings(da)

    # ------------------------------------------------------------------
    # Correctness: analytical references
    # ------------------------------------------------------------------

    def test_zero_shift_returns_input(self) -> None:
        """When all slices are acquired at the volume reference time, output equals input."""
        ntime, nz, tr = 20, 4, 0.2
        da = _make_consolidated_da(
            ntime=ntime, nz=nz, tr=tr, slice_offsets=np.zeros(nz)
        )
        result = correct_slice_timings(da)
        np.testing.assert_allclose(result.values, da.values, atol=1e-12)

    def test_scalar_selected_voxel_dim_is_restored(self) -> None:
        """A scalar-selected voxel dim is restored rather than breaking transposition."""
        da = _make_consolidated_da(
            ntime=20, nz=4, slice_offsets=np.linspace(0.0, 0.15, 4)
        )
        expected = correct_slice_timings(da).isel(i=[1])

        result = correct_slice_timings(da.isel(i=1))

        assert result.dims == expected.dims
        np.testing.assert_allclose(result.values, expected.values)

    def test_sinusoid_correction_accuracy(self) -> None:
        """Correction resamples shifted sinusoids to the volume reference time.

        Each z-slice contains the same sinusoid sampled at a known offset from the
        volume onset. After correction all slices should match the signal evaluated at
        the volume onset (the `time` coordinate), within linear interpolation error.
        """
        ntime = 100
        nz = 5
        tr = 0.2  # s
        freq = 0.5  # Hz, well below Nyquist (2.5 Hz)

        slice_offsets = np.array([0.0, tr / 4, tr / 2, 3 * tr / 4, 0.0])
        time_vals = np.arange(ntime) * tr
        ref_signal = np.sin(2 * np.pi * freq * time_vals)

        data = np.zeros((ntime, nz, 1, 1))
        slice_time_vals = np.zeros((ntime, nz))
        for s in range(nz):
            acq_times = time_vals + slice_offsets[s]
            data[:, s, 0, 0] = np.sin(2 * np.pi * freq * acq_times)
            slice_time_vals[:, s] = acq_times

        da = create_voxeldata(
            data,
            dims=("time", "k", "j", "i"),
            time=xr.DataArray(
                time_vals,
                dims=["time"],
                attrs={"units": "s", "volume_acquisition_reference": "start"},
            ),
            spacing=(0.2, 0.1, 0.1),
            origin=(0.0, 0.0, 0.0),
            transforms={"lab": np.eye(4)},
            attrs={},
        ).assign_coords(
            slice_time=xr.DataArray(
                slice_time_vals,
                dims=["time", "k"],
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": float(
                        np.diff(np.sort(slice_offsets)).min()
                    ),
                },
            )
        )

        result = correct_slice_timings(da, method="linear")

        # Interior time points avoid boundary extrapolation artefacts.
        interior = slice(5, ntime - 5)
        for s in range(nz):
            np.testing.assert_allclose(
                result.values[interior, s, 0, 0],
                ref_signal[interior],
                atol=0.05,
                err_msg=f"Slice {s} not corrected within tolerance",
            )

    # ------------------------------------------------------------------
    # Correctness: reference implementation, both timing coord paths
    # ------------------------------------------------------------------

    def test_slice_time_path_matches_reference(
        self, consolidated_scan_4d: xr.DataArray
    ) -> None:
        """slice_time path matches naive per-voxel interp1d reference.

        Also verifies that slice_time is dropped and all other coords are preserved.
        """
        da = consolidated_scan_4d
        result = correct_slice_timings(da)

        np.testing.assert_allclose(
            result.values, _naive_correct_slice_timings(da, "slice_time"), atol=1e-12
        )
        assert "slice_time" not in result.coords
        assert result.dims == da.dims
        for coord in da.coords:
            if coord not in {"slice_time", "z", "y", "x"}:
                np.testing.assert_array_equal(
                    result.coords[coord].values, da.coords[coord].values
                )

    def test_pose_dependent_time_path_matches_reference(
        self, scan_4d: xr.DataArray
    ) -> None:
        """Pose-dependent time path matches naive per-voxel interp1d reference.

        Also verifies that `time` is replaced by a consolidated 1D coordinate and all
        other coords are preserved.
        """
        da = scan_4d
        result = correct_slice_timings(da)

        # Poses last 0.1 s and end at (t + 1) * 0.1 s: whole volumes span three poses
        # and end with the last pose.
        target_times = np.array([0.3, 0.6, 0.9, 1.2, 1.5])
        np.testing.assert_allclose(
            result.values,
            _naive_correct_slice_timings(da, "time", target_times),
            atol=1e-12,
        )
        assert result.coords["time"].dims == ("time",)
        np.testing.assert_allclose(result.coords["time"].values, target_times)
        assert result.dims == da.dims
        for coord in da.coords:
            if coord not in {"time", "z", "y", "x"}:
                np.testing.assert_array_equal(
                    result.coords[coord].values, da.coords[coord].values
                )

    @pytest.mark.parametrize("reference", ["start", "center", "end"])
    @pytest.mark.parametrize("order", [("time", "pose"), ("pose", "time")])
    def test_pose_dependent_time_and_slice_time_equivalent(
        self, reference: str, order: tuple[str, str]
    ) -> None:
        """Pose-dependent time and slice_time paths give identical corrections.

        Both paths use the same actual per-pose acquisition times (pose_time_vals);
        the consolidated path's `time` coordinate is derived from them with the same
        [build_consolidated_time_coordinate][confusius.multipose.timing.build_consolidated_time_coordinate]
        helper the pose-dependent path uses internally, so both should agree.
        """
        ntime, npose = 20, 4
        tr = 0.2
        rng = np.random.default_rng(7)
        data = rng.random((ntime, npose, 2, 3))

        onset_vals = np.arange(ntime) * tr
        # Acquisition time for pose p at volume t is the onset plus p * (TR / npose).
        pose_time_vals = onset_vals[:, None] + np.arange(npose) * (tr / npose)
        timing_attrs = {
            "units": "s",
            "volume_acquisition_reference": reference,
            "volume_acquisition_duration": tr / npose,
        }

        base_time_coord = xr.DataArray(
            pose_time_vals[:, 0], dims=["time"], attrs=timing_attrs
        )
        time_coord = build_consolidated_time_coordinate(
            base_time_coord, pose_time_vals, timing_attrs
        )

        affines = np.broadcast_to(np.diag([0.1, 0.3, 0.4, 1.0]), (npose, 4, 4)).copy()
        affines[:, 0, 3] = np.arange(npose)
        da_unconsolidated = create_voxeldata(
            data[:, :, None],
            dims=("time", "pose", "k", "j", "i"),
            time=xr.DataArray(
                pose_time_vals, dims=["time", "pose"], attrs=timing_attrs
            ),
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        da_consolidated = create_voxeldata(
            data,
            dims=("time", "k", "j", "i"),
            time=time_coord,
            spacing=(0.5, 0.3, 0.4),
            origin=(0.0, 0.0, 0.0),
        ).assign_coords(
            slice_time=xr.DataArray(
                pose_time_vals, dims=["time", "k"], attrs=timing_attrs
            )
        )

        result_unconsolidated = correct_slice_timings(
            da_unconsolidated.transpose(*order, ...)
        )
        assert result_unconsolidated.dims[:2] == order
        result_consolidated = correct_slice_timings(da_consolidated)

        np.testing.assert_allclose(
            result_unconsolidated.transpose("time", "pose", ...).squeeze("k").values,
            result_consolidated.values,
            atol=1e-12,
        )

    # ------------------------------------------------------------------
    # Laziness
    # ------------------------------------------------------------------

    def test_lazy_with_dask_input(self, consolidated_scan_4d: xr.DataArray) -> None:
        """Output is dask-backed and numerically identical to the eager result."""
        pytest.importorskip("dask.array")
        da = consolidated_scan_4d
        da_dask = da.chunk({"k": 1})
        eager_result = correct_slice_timings(da)
        lazy_result = correct_slice_timings(da_dask)
        assert hasattr(lazy_result.data, "dask"), "Output should be dask-backed."
        np.testing.assert_allclose(lazy_result.values, eager_result.values, atol=1e-12)

    def test_integer_input_is_interpolated_in_float(
        self, consolidated_scan_4d: xr.DataArray
    ) -> None:
        """Integer data give float64 values, declared as such before computing."""
        integers = (consolidated_scan_4d * 1000).astype(np.int16)
        expected = correct_slice_timings(integers.astype(np.float64))

        lazy_result = correct_slice_timings(integers.chunk({"k": 1}))

        assert lazy_result.dtype == np.float64
        assert lazy_result.compute().dtype == lazy_result.dtype
        np.testing.assert_allclose(lazy_result.values, expected.values, atol=1e-9)

    # ------------------------------------------------------------------
    # Method fallback
    # ------------------------------------------------------------------

    def test_cubic_method_fallback(self, consolidated_scan_4d: xr.DataArray) -> None:
        """Cubic falls back to linear when there are too few points."""
        # Load to eager so the warning fires immediately rather than at compute time.
        da = consolidated_scan_4d.isel(time=slice(0, 3)).load()
        with pytest.warns(UserWarning, match="falling back to 'linear'"):
            result = correct_slice_timings(da, method="cubic")
        expected = correct_slice_timings(da, method="linear")
        np.testing.assert_allclose(result.values, expected.values, atol=1e-12)

    def test_reraises_unrecognised_interp_error(
        self, consolidated_scan_4d: xr.DataArray
    ) -> None:
        """Non-boundary ValueError from interp1d is re-raised unchanged."""
        # Load to eager so the error fires immediately rather than at compute time.
        # fill_value=(1.0, 2.0, 3.0) makes interp1d raise a ValueError whose message
        # does not contain "derivatives at boundaries", so _interpolate_timeseries
        # should re-raise rather than fall back to linear.
        with pytest.raises(ValueError, match="broadcast"):
            correct_slice_timings(
                consolidated_scan_4d.load(),
                fill_value=(1.0, 2.0, 3.0),  # ty: ignore[invalid-argument-type]
            )
