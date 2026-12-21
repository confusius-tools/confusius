"""Unit tests for volumewise registration functions."""

import warnings
from threading import Event

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from numpy.testing import assert_allclose

from confusius.registration.diagnostics import RegistrationDiagnostics
from confusius.registration.volumewise import register_volumewise
from confusius.validation import canonicalize_voxeldata
from confusius.xarray import create_voxeldata

SHIFT_X, SHIFT_Y = 2, 3
"""Voxel shift applied to frame 1 of the synthetic shifted-frame recording."""


def _create_shifted_frames_data(volume: xr.DataArray) -> xr.DataArray:
    """Stack three copies of `volume` in time, rolling frame 1 by a known shift.

    Parameters
    ----------
    volume : xarray.DataArray
        Singleton-k VoxelData volume to replicate.

    Returns
    -------
    xarray.DataArray
        `(3, 1, J, I)` VoxelData recording with unit spacing whose frame 1 is
        translated by `(SHIFT_Y, SHIFT_X)` voxels relative to frames 0 and 2.
    """
    frames = [volume.values.copy() for _ in range(3)]
    frames[1] = np.roll(np.roll(frames[1], SHIFT_Y, axis=1), SHIFT_X, axis=2)
    return create_voxeldata(
        np.stack(frames, axis=0),
        dims=("time", "k", "j", "i"),
        time=np.arange(3) * 0.1,
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
        volume_acquisition_duration=0.1,
    )


class _FakeVolumewiseProgressReporter:
    """Progress reporter recording completed frames and whether it was closed."""

    def __init__(self) -> None:
        self.completed_frames: list[int] = []
        self.closed = False

    def frame_completed(
        self,
        frame_index: int,
        registered_frame: xr.DataArray,
        diagnostics: RegistrationDiagnostics,
    ) -> None:
        """Record that `frame_index` completed."""
        self.completed_frames.append(frame_index)

    def close(self) -> None:
        """Record that the reporter was closed."""
        self.closed = True


class TestRegisterVolumewise:
    """Tests for register_volumewise function."""

    def test_missing_time_dimension_raises(self):
        """Data without 'time' dimension raises ValueError."""
        data = xr.DataArray(np.zeros((10, 10)), dims=("y", "x"))
        with pytest.raises(ValueError, match="Time dimension 'time' not found"):
            register_volumewise(data)

    @pytest.mark.parametrize("intensity_scaling", ["gamma", 0.0, -1.0])
    def test_invalid_intensity_scaling_raises(
        self, sample_voxeldata_2dt_registration, intensity_scaling
    ):
        """An unknown mode or non-positive exponent raises ValueError."""
        with pytest.raises(ValueError, match="Invalid moving_intensity_scaling"):
            register_volumewise(
                sample_voxeldata_2dt_registration,
                moving_intensity_scaling=intensity_scaling,
            )

    def test_fixed_intensity_scaling_without_fixed_raises(
        self, sample_voxeldata_2dt_registration
    ):
        """`fixed_intensity_scaling` without a `fixed` volume raises ValueError."""
        with pytest.raises(ValueError, match="only applies to a 'fixed' volume"):
            register_volumewise(
                sample_voxeldata_2dt_registration, fixed_intensity_scaling="db"
            )

    @pytest.mark.parametrize(
        ("use_fixed", "kwargs", "expected"),
        [
            (False, {"moving_intensity_scaling": 2.0}, (2.0, 2.0)),
            (
                True,
                {"fixed_intensity_scaling": "db", "moving_intensity_scaling": 2.0},
                ("db", 2.0),
            ),
            (True, {"moving_intensity_scaling": "sqrt"}, ("sqrt", "sqrt")),
        ],
        ids=["reference_frame", "fixed_with_own_scaling", "fixed_default_scaling"],
    )
    def test_intensity_scaling_is_forwarded_to_register_volume(
        self,
        sample_voxeldata_2dt_registration,
        monkeypatch,
        use_fixed,
        kwargs,
        expected,
    ):
        """The reference gets `fixed_intensity_scaling`, else the moving scaling."""
        import confusius.registration.volumewise as volumewise_module

        calls: list[tuple[float | str, float | str]] = []
        original_register_volume = volumewise_module.register_volume

        def spy_register_volume(
            *args,
            fixed_intensity_scaling="none",
            moving_intensity_scaling="none",
            **kwargs,
        ):
            calls.append((fixed_intensity_scaling, moving_intensity_scaling))
            return original_register_volume(
                *args,
                fixed_intensity_scaling=fixed_intensity_scaling,
                moving_intensity_scaling=moving_intensity_scaling,
                **kwargs,
            )

        monkeypatch.setattr(volumewise_module, "register_volume", spy_register_volume)
        if use_fixed:
            kwargs = {**kwargs, "fixed": sample_voxeldata_2dt_registration.mean("time")}

        register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=1,
            transform="translation",
            number_of_iterations=1,
            show_progress=False,
            **kwargs,
        )

        assert calls == [expected] * sample_voxeldata_2dt_registration.sizes["time"]

    def test_h5py_backed_raises_with_parallel_jobs(self, scan_2d):
        """h5py-backed DataArray (from a .scan file) raises TypeError when n_jobs != 1."""
        with pytest.raises(TypeError, match="h5py dataset"):
            register_volumewise(scan_2d, n_jobs=2)

    def test_h5py_backed_works_with_n_jobs_1(self, scan_2d):
        """h5py-backed data registers serially like its in-memory copy."""
        result = register_volumewise(
            scan_2d, n_jobs=1, transform="translation", show_progress=False
        )

        expected = register_volumewise(
            scan_2d.compute(), n_jobs=1, transform="translation", show_progress=False
        )
        assert_allclose(result.values, expected.values)

    def test_non_h5py_dask_backed_registers_in_parallel(
        self, sample_voxeldata_2dt_registration
    ):
        """Dask-backed (non-h5py) data registers in parallel like in-memory data."""
        result = register_volumewise(
            sample_voxeldata_2dt_registration.chunk({"time": 2}),
            n_jobs=2,
            transform="translation",
            show_progress=False,
        )

        expected = register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=1,
            transform="translation",
            show_progress=False,
        )
        assert_allclose(result.values, expected.values)

    def test_show_progress_false_skips_joblib_progress_import(
        self, sample_voxeldata_2dt_registration, monkeypatch
    ):
        """show_progress=False does not import joblib_progress."""
        import builtins

        original_import = builtins.__import__

        def _guarded_import(name, *args, **kwargs):
            if name == "joblib_progress":
                raise AssertionError(
                    "joblib_progress should not be imported when show_progress=False"
                )
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _guarded_import)

        result = register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=1,
            transform="translation",
            show_progress=False,
        )

        assert result.shape == sample_voxeldata_2dt_registration.shape

    def test_abort_event_returns_partial_dataset(
        self, sample_voxeldata_2dt_registration
    ):
        """A pre-set abort event returns an aborted partial dataset."""
        abort_event = Event()
        abort_event.set()

        result = register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=2,
            transform="translation",
            abort_event=abort_event,
        )

        assert result.shape == sample_voxeldata_2dt_registration.shape
        assert set(result.attrs["motion_params"]["status"]) == {"aborted"}
        assert_allclose(
            result.values,
            np.full_like(
                sample_voxeldata_2dt_registration.values,
                sample_voxeldata_2dt_registration.values.min(),
            ),
        )

    def test_progress_reporter_receives_frame_updates(
        self, sample_voxeldata_2dt_registration, monkeypatch
    ):
        """The progress reporter hears about every frame and is closed at the end."""
        reporter = _FakeVolumewiseProgressReporter()

        def _fake_register_volume(_volume, _ref_da, **kwargs):
            diagnostics = RegistrationDiagnostics(
                metric="correlation",
                metric_values=np.asarray([-1.0, -0.5]),
                final_metric_value=-0.5,
                n_iterations=2,
                stop_condition="done",
                status="completed",
            )
            return _volume.copy(), np.eye(4), diagnostics

        monkeypatch.setattr(
            "confusius.registration.volumewise.register_volume",
            _fake_register_volume,
        )

        result = register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=1,
            transform="translation",
            show_progress=False,
            progress_reporter=reporter,
        )

        assert result.shape == sample_voxeldata_2dt_registration.shape
        assert sorted(reporter.completed_frames) == list(
            range(sample_voxeldata_2dt_registration.sizes["time"])
        )
        assert reporter.closed

    def test_abort_during_run_skips_not_yet_started_frames(
        self, sample_voxeldata_2dt_registration, monkeypatch
    ):
        """Already-scheduled frames hit the cheap aborted-frame fast path."""
        import joblib

        abort_event = Event()
        calls = {"count": 0}

        def _fake_register_volume(volume, _ref_da, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                abort_event.set()
            diagnostics = RegistrationDiagnostics(
                metric="correlation",
                metric_values=np.asarray([-1.0]),
                final_metric_value=-1.0,
                n_iterations=1,
                stop_condition="done",
                status="completed",
            )
            return volume.copy(), np.eye(4), diagnostics

        class _FakeParallel:
            def __init__(self, *args, **kwargs):
                del args, kwargs

            def __call__(self, tasks):
                scheduled = list(tasks)

                def _run():
                    for task in scheduled:
                        yield task()

                return _run()

        def _fake_delayed(func):
            def _wrap(*args, **kwargs):
                return lambda: func(*args, **kwargs)

            return _wrap

        monkeypatch.setattr(
            "confusius.registration.volumewise.register_volume",
            _fake_register_volume,
        )
        monkeypatch.setattr(joblib, "Parallel", _FakeParallel)
        monkeypatch.setattr(joblib, "delayed", _fake_delayed)

        result = register_volumewise(
            sample_voxeldata_2dt_registration,
            n_jobs=2,
            transform="translation",
            show_progress=False,
            abort_event=abort_event,
        )

        statuses = list(result.attrs["motion_params"]["status"])
        assert statuses[0] == "completed"
        assert all(status == "aborted" for status in statuses[1:])
        assert calls["count"] == 1

        background = sample_voxeldata_2dt_registration.values.min()
        assert np.all(result.values[1:] == background)

    def test_non_voxeldata_input_raises(self):
        """Data without VoxelData geometry raises ValueError."""
        data = xr.DataArray(np.zeros((5, 1, 4, 4)), dims=("time", "k", "j", "i"))
        with pytest.raises(ValueError, match="native voxel dimensions"):
            register_volumewise(data)

    @pytest.mark.parametrize(
        ("data_fixture", "kwargs"),
        [
            ("sample_voxeldata_2dt_registration", {}),
            ("sample_voxeldata_3dt_registration", {}),
            ("sample_voxeldata_3dt_registration", {"use_multi_resolution": True}),
        ],
        ids=["2d", "3d", "3d_multi_resolution"],
    )
    def test_identical_frames_unchanged(self, data_fixture, kwargs, request):
        """Identical frames remain unchanged after registration."""
        data = request.getfixturevalue(data_fixture)
        result = register_volumewise(
            data, n_jobs=1, transform="translation", show_progress=False, **kwargs
        )

        assert result.dims == data.dims
        assert_allclose(result.values, data.values, atol=1e-3)

    def test_2d_recovers_known_shift(self, sample_voxeldata_2d_registration):
        """Registration of a singleton-k volume recovers a known translation."""
        data = _create_shifted_frames_data(sample_voxeldata_2d_registration)

        result = register_volumewise(
            data,
            reference_time=0,
            n_jobs=1,
            transform="translation",
            learning_rate=1.0,
            show_progress=False,
        )

        motion_df = result.attrs["motion_params"]
        assert motion_df.iloc[1]["trans_x"] == pytest.approx(SHIFT_X, abs=0.1)
        assert motion_df.iloc[1]["trans_y"] == pytest.approx(SHIFT_Y, abs=0.1)

    def test_output_has_motion_metadata_attributes(
        self, sample_voxeldata_2dt_registration
    ):
        """Output records the reference frame and one motion row per frame."""
        result = register_volumewise(
            sample_voxeldata_2dt_registration, reference_time=2, n_jobs=1
        )

        assert "registration" not in result.attrs
        assert result.attrs["reference_time"] == 2
        motion_params = result.attrs["motion_params"]
        assert_allclose(
            motion_params.index, sample_voxeldata_2dt_registration["time"].values
        )
        assert list(motion_params["status"]) == ["completed"] * len(motion_params)

    def test_preserves_input_attributes(self, sample_voxeldata_2dt_registration):
        """Input attributes are preserved in output."""
        sample_voxeldata_2dt_registration.attrs["custom_attr"] = "test_value"

        result = register_volumewise(sample_voxeldata_2dt_registration, n_jobs=1)

        assert result.attrs["custom_attr"] == "test_value"

    def test_preserves_coordinates(self, sample_voxeldata_2dt_registration):
        """Coordinates and VoxelData geometry are preserved in output."""
        result = register_volumewise(sample_voxeldata_2dt_registration, n_jobs=1)

        canonicalize_voxeldata(result)
        assert result.dims == sample_voxeldata_2dt_registration.dims
        for coord in ("time", "k", "j", "i", "z", "y", "x"):
            assert_allclose(
                result.coords[coord].values,
                sample_voxeldata_2dt_registration.coords[coord].values,
            )
        assert_allclose(
            result.vd.voxel_to_world,
            sample_voxeldata_2dt_registration.vd.voxel_to_world,
        )

    def test_scalar_selected_slice_matches_singleton_volume(
        self, sample_voxeldata_2d_registration
    ):
        """A slice selected with `isel(k=0)` registers like its singleton-k volume."""
        data = _create_shifted_frames_data(sample_voxeldata_2d_registration)
        expected = register_volumewise(data, reference_time=0, n_jobs=1)

        result = register_volumewise(data.isel(k=0), reference_time=0, n_jobs=1)

        assert result.dims == ("time", "k", "j", "i")
        assert_allclose(result.values, expected.values)

    def test_fixed_frame_matches_reference_time(self, sample_voxeldata_2d_registration):
        """Passing a frame of `data` as `fixed` matches `reference_time` on that frame."""
        data = _create_shifted_frames_data(sample_voxeldata_2d_registration)

        by_index = register_volumewise(
            data,
            reference_time=2,
            n_jobs=1,
            transform="translation",
            learning_rate=1.0,
            show_progress=False,
        )
        by_volume = register_volumewise(
            data,
            fixed=data.isel(time=2),
            n_jobs=1,
            transform="translation",
            learning_rate=1.0,
            show_progress=False,
        )

        assert_allclose(by_volume.values, by_index.values)
        pd.testing.assert_frame_equal(
            by_volume.attrs["motion_params"], by_index.attrs["motion_params"]
        )
        assert by_index.attrs["reference_time"] == 2
        assert by_volume.attrs["reference_time"] is None

    def test_custom_fixed_volume_recovers_known_shift(
        self, sample_voxeldata_2d_registration
    ):
        """A custom `fixed` volume (not a frame index) is the registration target."""
        data = _create_shifted_frames_data(sample_voxeldata_2d_registration)
        fixed = data.mean("time")

        result = register_volumewise(
            data,
            fixed=fixed,
            n_jobs=1,
            transform="translation",
            learning_rate=1.0,
            show_progress=False,
        )

        canonicalize_voxeldata(result)
        assert result.dims == data.dims
        assert_allclose(result.coords["time"].values, data.coords["time"].values)
        assert result.attrs["reference_time"] is None

        # The target blends the shifted and unshifted squares, so frame 1 is
        # pulled most of the way back rather than exactly by the shift.
        motion_df = result.attrs["motion_params"]
        assert motion_df.iloc[1]["trans_x"] > SHIFT_X / 2
        assert motion_df.iloc[1]["trans_y"] > SHIFT_Y / 2

        # The shifted frame must end up closer to `fixed` than it started.
        def _corr_with_fixed(frame):
            return np.corrcoef(frame.ravel(), fixed.values.ravel())[0, 1]

        assert _corr_with_fixed(result.values[1]) > _corr_with_fixed(data.values[1])

    def test_h5py_backed_fixed_works_with_parallel_jobs(self, scan_2d):
        """A lazily loaded h5py-backed `fixed` works with joblib workers."""
        result = register_volumewise(
            scan_2d.compute(),
            fixed=scan_2d.isel(time=0),
            n_jobs=2,
            transform="translation",
            show_progress=False,
        )

        assert result.attrs["reference_time"] is None
        assert set(result.attrs["motion_params"]["status"]) == {"completed"}

    def test_fixed_and_reference_time_raises(self, sample_voxeldata_2dt_registration):
        """Passing both `reference_time` and `fixed` raises ValueError."""
        data = sample_voxeldata_2dt_registration
        with pytest.raises(ValueError, match="not both"):
            register_volumewise(data, reference_time=0, fixed=data.isel(time=0))

    def test_fixed_with_time_dimension_raises(self, sample_voxeldata_2dt_registration):
        """A `fixed` volume that still has a `time` dimension raises ValueError."""
        data = sample_voxeldata_2dt_registration
        with pytest.raises(ValueError, match="time dimension"):
            register_volumewise(data, fixed=data.isel(time=slice(0, 2)))

    @pytest.mark.parametrize("mismatch", ["spacing", "shape"])
    def test_fixed_on_different_grid_raises(
        self,
        sample_voxeldata_2d_registration,
        sample_voxeldata_2dt_registration,
        mismatch,
    ):
        """A `fixed` volume on another voxel grid raises ValueError."""
        if mismatch == "spacing":
            fixed = create_voxeldata(
                sample_voxeldata_2d_registration.values,
                dims=("k", "j", "i"),
                spacing=(1.0, 0.2, 0.1),
                origin=(0.0, 0.0, 0.0),
            )
        else:
            fixed = sample_voxeldata_2d_registration.isel(j=slice(0, 16))

        with pytest.raises(ValueError, match="voxel grid"):
            register_volumewise(sample_voxeldata_2dt_registration, fixed=fixed)

    def test_fixed_non_voxeldata_raises(
        self, sample_voxeldata_2d_registration, sample_voxeldata_2dt_registration
    ):
        """A plain DataArray without VoxelData geometry as `fixed` raises ValueError."""
        fixed = xr.DataArray(
            sample_voxeldata_2d_registration.values, dims=("k", "j", "i")
        )
        with pytest.raises(ValueError, match="native voxel dimensions"):
            register_volumewise(sample_voxeldata_2dt_registration, fixed=fixed)

    @pytest.mark.parametrize(
        ("transform", "expected_rot_z"),
        [("translation", 0.0), ("rigid", np.deg2rad(5.0))],
    )
    def test_transform_selects_the_estimated_motion_model(
        self, make_feature_volume, transform, expected_rot_z
    ):
        """Only a rigid model recovers an in-plane rotation of a frame."""
        grid = {"shape": (1, 32, 32), "spacing": (1.0, 0.1, 0.1)}
        reference = make_feature_volume(**grid)
        angle = np.deg2rad(5.0)
        rotation = np.eye(4)
        rotation[1:3, 1:3] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        centre = np.array([reference.vd.geometry_center[dim] for dim in "zyx"])
        to_centre = np.eye(4)
        to_centre[:3, 3] = centre
        rotated = make_feature_volume(
            **grid, displacement=to_centre @ rotation @ np.linalg.inv(to_centre)
        )
        data = create_voxeldata(
            np.stack([reference.values, rotated.values]),
            dims=("time", "k", "j", "i"),
            time=[0.0, 0.1],
            spacing=grid["spacing"],
            origin=(1.0, 2.0, 3.0),
            volume_acquisition_duration=0.1,
        )

        result = register_volumewise(
            data, n_jobs=1, transform=transform, learning_rate=0.5, show_progress=False
        )

        motion_params = result.attrs["motion_params"]
        assert_allclose(motion_params[["rot_x", "rot_y"]].iloc[1], 0.0, atol=1e-12)
        assert_allclose(motion_params["rot_z"].iloc[1], expected_rot_z, atol=0.005)

    def test_output_dimension_order_matches_input(
        self, sample_voxeldata_2dt_registration
    ):
        """Output dimension order matches input regardless of internal transposition."""
        data = sample_voxeldata_2dt_registration.transpose("k", "j", "i", "time")

        result = register_volumewise(
            data, n_jobs=1, transform="translation", show_progress=False
        )

        assert result.dims == ("k", "j", "i", "time")
        assert_allclose(result.values, data.values, atol=1e-3)

    def test_keep_diagnostics_toggles_full_trace(
        self, sample_voxeldata_2dt_registration
    ):
        """`keep_diagnostics` gates only the full diagnostics list.

        The cheap per-frame summaries (`final_metric_value`, `n_iterations`)
        are always attached to `motion_params`; only the
        memory-hungry trace list is opt-in.
        """
        result_off = register_volumewise(sample_voxeldata_2dt_registration, n_jobs=1)
        result_on = register_volumewise(
            sample_voxeldata_2dt_registration, n_jobs=1, keep_diagnostics=True
        )

        assert "registration_diagnostics" not in result_off.attrs
        diagnostics = result_on.attrs["registration_diagnostics"]
        assert len(diagnostics) == sample_voxeldata_2dt_registration.sizes["time"]
        for result in (result_off, result_on):
            motion_df = result.attrs["motion_params"]
            assert_allclose(
                motion_df["final_metric_value"],
                [d.final_metric_value for d in diagnostics],
            )
            assert list(motion_df["n_iterations"]) == [
                d.n_iterations for d in diagnostics
            ]


def test_loky_worker_stopped_warning_is_ignored():
    """loky's idle-worker `UserWarning` is ignored under `filterwarnings = error`.

    The project's pytest configuration turns warnings into errors. An idle loky
    worker that times out during a parallel call emits this warning, and an error
    there would hang the executor. The warning must therefore be ignored by the
    pytest configuration, so raising it here must not fail the test.
    """
    warnings.warn(
        "A worker stopped while some jobs were given to the executor. "
        "This can be caused by a too short worker timeout or by a memory leak.",
        UserWarning,
        stacklevel=1,
    )
