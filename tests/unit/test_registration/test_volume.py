"""Unit tests for single-volume registration, resampling, and B-spline transforms."""

from threading import Event

import numpy as np
import numpy.typing as npt
import pytest
import SimpleITK as sitk
import xarray as xr
from numpy.testing import assert_allclose, assert_array_equal
from scipy import ndimage

from confusius.io import load, save
from confusius.registration import initialize_single_slice_rigid_transform
from confusius.registration.bspline import (
    invert_displacement_field,
    sample_displacement_field,
    sample_displacement_field_like,
    sitk_bspline_to_dataarray,
)
from confusius.registration.resampling import resample_like, resample_volume
from confusius.registration.volume import register_volume
from confusius.xarray import create_voxeldata


def _translation(z: float, y: float, x: float) -> npt.NDArray[np.float64]:
    """Return a homogeneous world translation.

    Parameters
    ----------
    z : float
        Translation along world `z`.
    y : float
        Translation along world `y`.
    x : float
        Translation along world `x`.

    Returns
    -------
    (4, 4) numpy.ndarray
        Translation matrix.
    """
    translation = np.eye(4)
    translation[:3, 3] = [z, y, x]
    return translation


def _make_oblique_slice() -> xr.DataArray:
    """Return a singleton-k Gaussian image whose j/i plane is oblique in world space.

    Returns
    -------
    xarray.DataArray
        `(1, 32, 40)` VoxelData array with a sheared, rotated in-plane geometry.
    """
    yy, xx = np.mgrid[-1.0:1.0:32j, -1.0:1.0:40j]
    values = np.exp(-((xx - 0.2) ** 2 + (yy + 0.1) ** 2) / 0.15).astype(np.float32)
    return create_voxeldata(
        values[np.newaxis],
        dims=("k", "j", "i"),
        voxel_to_world=np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.2, 0.05, 10.0],
                [0.0, 0.08, 0.18, 20.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )


def _make_single_slice(normal_sign: float = 1.0) -> xr.DataArray:
    """Return an empty single-slice volume with anisotropic spacing.

    Parameters
    ----------
    normal_sign : float, default: 1.0
        Sign of the `k` axis, which is the slice normal, along world `z`.

    Returns
    -------
    xarray.DataArray
        `(1, 5, 6)` VoxelData array.
    """
    return create_voxeldata(
        np.zeros((1, 5, 6), dtype=np.float32),
        dims=("k", "j", "i"),
        voxel_to_world=np.array(
            [
                [0.4 * normal_sign, 0.0, 0.0, 10.0],
                [0.0, 2.0, 0.0, 20.0],
                [0.0, 0.0, 3.0, 30.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )


def _resample_volume_grid_kwargs(data: xr.DataArray) -> dict:
    """Build `resample_volume`'s position-anchored output-grid kwargs.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array whose grid to reproduce.

    Returns
    -------
    dict
        `output_sizes`, `output_spacing`, `output_origin` and `output_direction`.
    """
    return {
        "output_sizes": data.sizes,
        "output_spacing": data.vd.spacing,
        "output_origin": data.vd.origin,
        "output_direction": data.vd.direction,
    }


def _make_constant_bspline(
    reference: xr.DataArray, displacement: npt.ArrayLike
) -> xr.DataArray:
    """Return a B-spline transform that displaces every point by `displacement`.

    B-spline basis functions sum to one, so equal control-point coefficients give
    the same displacement everywhere in the control-grid domain: an exact oracle for
    sampling, inverting and resampling.

    Parameters
    ----------
    reference : xarray.DataArray
        VoxelData array whose grid the control-point domain covers.
    displacement : (3,) array-like
        World displacement along `(z, y, x)`.

    Returns
    -------
    xarray.DataArray
        B-spline control-point DataArray.
    """
    image = sitk.Image([reference.sizes[dim] for dim in "kji"], sitk.sitkFloat32)
    image.SetSpacing([float(reference.vd.spacing[dim]) for dim in "kji"])
    image.SetOrigin([float(reference.vd.origin[dim]) for dim in "zyx"])
    image.SetDirection(np.asarray(reference.vd.direction).ravel().tolist())
    spline = sitk.BSplineTransformInitializer(image, [1, 1, 1])
    n_nodes = spline.GetNumberOfParameters() // 3
    spline.SetParameters(np.repeat(np.asarray(displacement, float), n_nodes).tolist())
    return sitk_bspline_to_dataarray(spline)


def _drop_attr(data: xr.DataArray, name: str) -> xr.DataArray:
    """Return a copy of `data` without the attribute `name`.

    Parameters
    ----------
    data : xarray.DataArray
        DataArray to copy.
    name : str
        Attribute to remove.

    Returns
    -------
    xarray.DataArray
        Copy of `data` without `name` in its attributes.
    """
    result = data.copy()
    del result.attrs[name]
    return result


def _make_plain_array() -> xr.DataArray:
    """Return a `(k, j, i)` DataArray with coordinates but no VoxelData geometry.

    Returns
    -------
    xarray.DataArray
        Plain DataArray that every VoxelData entry point must reject.
    """
    return xr.DataArray(
        np.zeros((1, 8, 8), dtype=np.float32),
        dims=("k", "j", "i"),
        coords={"k": [0.0], "j": np.arange(8) * 0.1, "i": np.arange(8) * 0.1},
    )


@pytest.mark.parametrize(
    "call",
    [
        lambda plain: register_volume(plain, plain),
        lambda plain: resample_volume(
            plain,
            np.eye(4),
            output_sizes={"k": 1, "j": 8, "i": 8},
            output_spacing={"k": 1.0, "j": 0.1, "i": 0.1},
            output_origin={"z": 0.0, "y": 0.0, "x": 0.0},
            output_direction=np.eye(3),
        ),
        lambda plain: resample_like(plain, plain, np.eye(4)),
        lambda plain: sample_displacement_field_like(
            _make_constant_bspline(_make_oblique_slice(), [0.0, 0.0, 0.0]), plain
        ),
        lambda plain: invert_displacement_field(
            xr.DataArray(
                np.zeros((3, *plain.shape)),
                dims=("component", *plain.dims),
                coords={"component": ["k", "j", "i"], **plain.coords},
                attrs={"type": "displacement_field_transform"},
            )
        ),
        lambda plain: initialize_single_slice_rigid_transform(plain, plain),
    ],
    ids=[
        "register_volume",
        "resample_volume",
        "resample_like",
        "sample_displacement_field_like",
        "invert_displacement_field",
        "initialize_single_slice_rigid_transform",
    ],
)
def test_non_voxeldata_input_raises(call):
    """Spatial entry points reject DataArrays without VoxelData geometry."""
    with pytest.raises(ValueError, match="native voxel dimensions"):
        call(_make_plain_array())


class TestRegisterVolumeValidation:
    """Input validation for register_volume."""

    def test_time_dimension_raises(self, sample_voxeldata_2dt_registration):
        """DataArray with a time dimension raises ValueError."""
        with pytest.raises(ValueError, match="spatial-only"):
            register_volume(
                sample_voxeldata_2dt_registration, sample_voxeldata_2dt_registration
            )

    @pytest.mark.parametrize("name", ["moving", "fixed"])
    def test_nan_input_raises(self, sample_voxeldata_2d_registration, name):
        """NaN values in `moving` or `fixed` raise ValueError."""
        volumes = {
            "moving": sample_voxeldata_2d_registration.copy(),
            "fixed": sample_voxeldata_2d_registration.copy(),
        }
        volumes[name].values[0, 0, 0] = np.nan
        with pytest.raises(ValueError, match=f"'{name}' contains NaN"):
            register_volume(
                volumes["moving"], volumes["fixed"], transform_type="translation"
            )

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"transform_type": "spline"}, "Invalid transform"),
            ({"metric": "mse"}, "Invalid metric"),
            ({"initialization": "moments"}, "Invalid initialization"),
            ({"initialization": np.eye(4).tolist()}, "Invalid initialization"),
            ({"resample_interpolation": "cubic"}, "Invalid resample_interpolation"),
            ({"learning_rate": -1.0}, "learning_rate must be a positive"),
            ({"number_of_iterations": 0}, "number_of_iterations must be"),
            ({"convergence_window_size": 0}, "convergence_window_size must be"),
            ({"number_of_histogram_bins": 0}, "number_of_histogram_bins must be"),
            ({"metric_sampling_percentage": 1.5}, "metric_sampling_percentage must"),
            (
                {"metric_sampling_percentage": 0.5, "metric_sampling_seed": -1},
                "metric_sampling_seed must be",
            ),
            ({"metric_sampling_seed": 123}, "metric_sampling_percentage below 1"),
            (
                {"shrink_factors": (2, 1), "smoothing_sigmas": (1,)},
                "must have the same length",
            ),
            (
                {"transform_type": "bspline", "initialization": np.eye(3)},
                "initialization shape",
            ),
        ],
        ids=[
            "transform_type",
            "metric",
            "initialization_mode",
            "initialization_list",
            "resample_interpolation",
            "learning_rate",
            "number_of_iterations",
            "convergence_window_size",
            "number_of_histogram_bins",
            "metric_sampling_percentage",
            "negative_metric_sampling_seed",
            "seed_without_random_sampling",
            "pyramid_length_mismatch",
            "initialization_shape",
        ],
    )
    def test_invalid_argument_raises(
        self, sample_voxeldata_2d_registration, kwargs, match
    ):
        """Invalid optimizer, metric, and initialization arguments raise ValueError."""
        with pytest.raises(ValueError, match=match):
            register_volume(
                sample_voxeldata_2d_registration,
                sample_voxeldata_2d_registration,
                **kwargs,
            )

    @pytest.mark.parametrize(
        "name", ["fixed_intensity_scaling", "moving_intensity_scaling"]
    )
    @pytest.mark.parametrize("intensity_scaling", ["gamma", 0.0, -1.0, float("nan")])
    def test_invalid_intensity_scaling_raises(
        self, sample_voxeldata_2d_registration, name, intensity_scaling
    ):
        """An unknown mode or non-positive exponent raises ValueError."""
        with pytest.raises(ValueError, match=f"Invalid {name}"):
            register_volume(
                sample_voxeldata_2d_registration,
                sample_voxeldata_2d_registration,
                **{name: intensity_scaling},
            )

    def test_mismatched_spatial_units_raise(self, sample_voxeldata_2d_registration):
        """moving and fixed must agree on spatial coordinate units when declared."""
        moving = sample_voxeldata_2d_registration.vd.set_world_units("mm")
        fixed = sample_voxeldata_2d_registration.vd.set_world_units("um")

        with pytest.raises(ValueError, match="units"):
            register_volume(moving, fixed, transform_type="translation")

    @pytest.mark.parametrize("fill_value", [np.nan, np.inf, 0.5, 2**40])
    def test_int_moving_with_unrepresentable_fill_value_raises(self, fill_value):
        """A fill_value that an integer moving dtype cannot store raises ValueError."""
        fixed = create_voxeldata(
            np.ones((1, 16, 16), dtype=np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        )
        moving = fixed.astype(np.int32)
        with pytest.raises(ValueError, match="fill_value"):
            register_volume(
                moving, fixed, transform_type="translation", fill_value=fill_value
            )


class TestRegisterVolumeExecution:
    """Optimizer setup, abort handling, and SimpleITK error translation."""

    @pytest.mark.parametrize(
        ("metric_sampling_seed", "expected_args"),
        [(None, (0.25,)), (123, (0.25, 123))],
    )
    def test_random_metric_sampling_uses_sitk_random_strategy(
        self,
        sample_voxeldata_2d_registration,
        monkeypatch,
        metric_sampling_seed,
        expected_args,
    ):
        """metric_sampling_percentage enables SimpleITK random metric sampling."""
        calls: dict[str, object] = {}
        original_strategy = sitk.ImageRegistrationMethod.SetMetricSamplingStrategy
        original_percentage = sitk.ImageRegistrationMethod.SetMetricSamplingPercentage

        def spy_strategy(self, strategy):
            calls["strategy"] = strategy
            return original_strategy(self, strategy)

        def spy_percentage(self, *args):
            calls["percentage"] = args
            return original_percentage(self, *args)

        monkeypatch.setattr(
            sitk.ImageRegistrationMethod, "SetMetricSamplingStrategy", spy_strategy
        )
        monkeypatch.setattr(
            sitk.ImageRegistrationMethod, "SetMetricSamplingPercentage", spy_percentage
        )

        register_volume(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            transform_type="translation",
            metric_sampling_percentage=0.25,
            metric_sampling_seed=metric_sampling_seed,
            number_of_iterations=1,
            resample=False,
        )

        assert calls["strategy"] == sitk.ImageRegistrationMethod().RANDOM
        assert calls["percentage"] == expected_args

    @pytest.mark.parametrize(
        ("transform_type", "initialization", "expected_transform"),
        [
            ("translation", "center_geometry", np.eye(4)),
            ("rigid", _translation(0.1, -0.2, 0.3), _translation(0.1, -0.2, 0.3)),
        ],
        ids=["identity", "matrix_initialization"],
    )
    def test_preset_abort_event_returns_initial_transform(
        self,
        sample_voxeldata_2d_registration,
        transform_type,
        initialization,
        expected_transform,
    ):
        """A pre-set abort event skips optimisation and returns the initial transform."""
        abort_event = Event()
        abort_event.set()

        result, transform, diagnostics = register_volume(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            transform_type=transform_type,
            initialization=initialization,
            abort_event=abort_event,
            resample=False,
        )

        assert_array_equal(transform, expected_transform)
        assert_array_equal(result.values, sample_voxeldata_2d_registration.values)
        assert diagnostics.status == "aborted"
        assert diagnostics.n_iterations == 0
        assert np.isnan(diagnostics.final_metric_value)

    def test_preset_abort_event_returns_zero_bspline(
        self, sample_voxeldata_2d_registration
    ):
        """An aborted B-spline registration returns all-zero control points."""
        abort_event = Event()
        abort_event.set()

        _, transform, diagnostics = register_volume(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            transform_type="bspline",
            mesh_size=(1, 2, 2),
            abort_event=abort_event,
            resample=False,
        )

        assert_array_equal(transform.values, 0.0)
        assert diagnostics.status == "aborted"

    def test_unknown_runtime_error_is_passed_through(
        self, sample_voxeldata_2d_registration, monkeypatch
    ):
        """Unknown SimpleITK runtime errors are re-raised unchanged."""
        error = RuntimeError("boom")

        def fake_execute(self, fixed, moving):
            del self, fixed, moving
            raise error

        monkeypatch.setattr(sitk.ImageRegistrationMethod, "Execute", fake_execute)

        with pytest.raises(RuntimeError) as excinfo:
            register_volume(
                sample_voxeldata_2d_registration,
                sample_voxeldata_2d_registration,
                transform_type="translation",
            )

        assert excinfo.value is error

    @pytest.mark.parametrize(
        ("transform_type", "learning_rate", "hint"),
        [
            ("bspline", 1.0, "Changing `learning_rate` alone may not help"),
            ("bspline", "auto", "Retry with a fixed `learning_rate`"),
            ("affine", "auto", "Retry with a fixed `learning_rate`"),
        ],
    )
    def test_scale_error_is_rewritten_with_actionable_hints(
        self,
        sample_voxeldata_2d_registration,
        monkeypatch,
        transform_type,
        learning_rate,
        hint,
    ):
        """SimpleITK optimizer-scale failures are rewritten with model-specific hints."""

        def fake_execute(self, fixed, moving):
            del self, fixed, moving
            raise RuntimeError(
                "Exception thrown in SimpleITK ImageRegistrationMethod_Execute: "
                "ITK ERROR: GradientDescentOptimizerv4Template: "
                "m_Scales values must be > epsilon.[1e-20, 1e-12]"
            )

        monkeypatch.setattr(sitk.ImageRegistrationMethod, "Execute", fake_execute)

        with pytest.raises(
            RuntimeError, match="could not compute valid optimizer scales"
        ) as excinfo:
            register_volume(
                sample_voxeldata_2d_registration,
                sample_voxeldata_2d_registration,
                transform_type=transform_type,
                learning_rate=learning_rate,
                mesh_size=(1, 2, 2),
            )

        message = str(excinfo.value)
        assert hint in message
        assert ("coarser `mesh_size`" in message) == (transform_type == "bspline")

    def test_optimizer_weights_freeze_rotation(self, make_feature_volume):
        """Zero rotation weights keep a rigid transform's rotation at the identity.

        Without the weights, the same registration recovers the applied rotation, so
        the frozen result is due to the weights and not to an unrecoverable motion.
        """
        fixed = make_feature_volume()
        angle = np.deg2rad(4.0)
        rotation = np.eye(4)
        rotation[1:3, 1:3] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        centre = np.array([fixed.vd.geometry_center[dim] for dim in "zyx"])
        displacement = (
            _translation(0.1, -0.1, 0.1)
            @ _translation(*centre)
            @ rotation
            @ _translation(*-centre)
        )
        moving = fixed.vd.apply_affine(displacement)

        transforms = {}
        for name, weights in [
            ("frozen", [0.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
            ("free", None),
        ]:
            _, transforms[name], _ = register_volume(
                moving,
                fixed,
                transform_type="rigid",
                optimizer_weights=weights,
                learning_rate=0.5,
                number_of_iterations=100,
                resample=False,
            )

        assert_array_equal(transforms["frozen"][:3, :3], np.eye(3))
        assert_allclose(transforms["free"], displacement, atol=0.03)


class TestRegisterVolumeTranslation:
    """Recovery of a known translation and the outputs derived from it."""

    def test_recovers_known_displacement(self, translation_registration):
        """The estimated transform and resampled volume undo the applied translation."""
        case = translation_registration

        assert_allclose(case.transform, case.displacement, atol=1e-4)
        # The two outer voxels on each side fall outside the displaced field of view.
        interior = (slice(2, -2),) * 3
        assert_allclose(
            case.registered.values[interior], case.fixed.values[interior], atol=1e-3
        )

    def test_diagnostics_trace_the_optimisation(self, translation_registration):
        """Diagnostics record one decreasing metric value per optimizer iteration."""
        diagnostics = translation_registration.diagnostics

        assert diagnostics.metric == "correlation"
        assert diagnostics.status == "completed"
        assert 1 <= diagnostics.n_iterations <= 50
        assert diagnostics.metric_values.shape == (diagnostics.n_iterations,)
        assert diagnostics.final_metric_value == diagnostics.metric_values[-1]
        assert diagnostics.metric_values[-1] < diagnostics.metric_values[0]
        # SimpleITK minimizes the negated correlation: a perfect match reaches -1.
        assert diagnostics.final_metric_value == pytest.approx(-1.0, abs=1e-4)
        assert diagnostics.stop_condition

    def test_registered_output_lives_on_fixed_grid(self, translation_registration):
        """With resampling, the output takes the fixed grid, not the moving one."""
        case = translation_registration

        assert not np.allclose(
            case.moving.vd.voxel_to_world, case.fixed.vd.voxel_to_world
        )
        assert_allclose(case.registered.vd.voxel_to_world, case.fixed.vd.voxel_to_world)
        for dim in ("k", "j", "i"):
            assert_array_equal(case.registered[dim].values, case.fixed[dim].values)

    @pytest.mark.parametrize("resampler", ["resample_like", "resample_volume"])
    def test_resampling_with_returned_transform_matches_registered_output(
        self, translation_registration, resampler
    ):
        """Resampling `moving` with the returned affine reproduces the registered output."""
        case = translation_registration
        if resampler == "resample_like":
            result = resample_like(case.moving, case.fixed, case.transform)
        else:
            result = resample_volume(
                case.moving, case.transform, **_resample_volume_grid_kwargs(case.fixed)
            )

        assert_allclose(result.values, case.registered.values, atol=1e-5)

    def test_affine_refinement_of_initial_transform_matches_resample_like(
        self, translation_registration
    ):
        """The returned affine composes the initial transform as applied in resampling.

        Composing the initial transform in the wrong order made the returned matrix
        differ from the transform used for the registered output.
        """
        case = translation_registration
        seed = case.transform.copy()
        seed[:3, 3] += [0.05, -0.04, 0.03]

        registered, transform, _ = register_volume(
            case.moving,
            case.fixed,
            transform_type="affine",
            initialization=seed,
            number_of_iterations=5,
        )

        result = resample_like(case.moving, case.fixed, transform)
        assert_allclose(result.values, registered.values, atol=1e-5)

    def test_mattes_mi_metric_recovers_known_displacement(self, make_feature_volume):
        """Mattes mutual information also recovers a known translation."""
        fixed = make_feature_volume()
        displacement = _translation(0.25, -0.13, 0.18)

        _, transform, diagnostics = register_volume(
            fixed.vd.apply_affine(displacement),
            fixed,
            transform_type="translation",
            metric="mattes_mi",
            number_of_histogram_bins=10,
            learning_rate=0.5,
            resample=False,
        )

        assert diagnostics.metric == "mattes_mi"
        assert_allclose(transform, displacement, atol=0.02)

    def test_no_resample_returns_moving_unchanged(self, make_feature_volume):
        """resample=False still estimates the transform but returns `moving` as is."""
        fixed = make_feature_volume()
        displacement = _translation(0.25, -0.13, 0.18)
        moving = fixed.vd.apply_affine(displacement)

        result, transform, _ = register_volume(
            moving,
            fixed,
            transform_type="translation",
            learning_rate=0.5,
            number_of_iterations=50,
            resample=False,
        )

        assert_allclose(transform, displacement, atol=1e-4)
        assert_array_equal(result.values, moving.values)
        assert_allclose(result.vd.voxel_to_world, moving.vd.voxel_to_world)

    @pytest.mark.parametrize(
        ("depth", "moving_dtype"),
        [(1, np.float32), (2, np.float32), (1, np.float64)],
        ids=["single_slice", "two_slices", "mixed_dtypes"],
    )
    def test_thin_volume_recovers_in_plane_translation(
        self, make_feature_volume, depth, moving_dtype
    ):
        """Volumes thinner than SimpleITK's 4-voxel minimum, of any dtype, register.

        Mixing a float64 `moving` with a float32 `fixed` used to fail in SimpleITK's
        centering initializer, which requires matching pixel types.
        """
        fixed = make_feature_volume(shape=(depth, 32, 32), spacing=(0.5, 0.1, 0.1))
        displacement = _translation(0.0, 0.2, -0.15)
        moving = fixed.vd.apply_affine(displacement).astype(moving_dtype)

        registered, transform, _ = register_volume(
            moving,
            fixed,
            transform_type="translation",
            learning_rate=0.5,
            number_of_iterations=50,
        )

        assert registered.shape == fixed.shape
        assert registered.dtype == moving_dtype
        assert_allclose(transform, displacement, atol=1e-3)

    @pytest.mark.parametrize(
        "fixture_name",
        ["sample_voxeldata_2d_registration", "sample_voxeldata_3d_registration"],
    )
    def test_identical_volumes_are_unchanged(self, fixture_name, request):
        """Registering a volume to itself returns the identity and the input values."""
        volume = request.getfixturevalue(fixture_name)

        result, transform, _ = register_volume(
            volume, volume, transform_type="translation"
        )

        assert_allclose(transform, np.eye(4), atol=1e-6)
        assert_allclose(result.values, volume.values, atol=1e-3)


class TestRegisterVolumeOutputMetadata:
    """Named frames and fill values of register_volume output."""

    def test_resample_true_inherits_fixed_affines(
        self, sample_voxeldata_2d_registration
    ):
        """resample=True output inherits world-space affines from `fixed`."""
        moving = sample_voxeldata_2d_registration.isel(j=slice(16), i=slice(16)).copy()
        fixed = sample_voxeldata_2d_registration.copy()
        moving.vd.set_voxel_to_world(
            moving.vd.voxel_to_world,
            transforms={"lab": np.diag([2.0, 2.0, 1.0, 1.0])},
            inplace=True,
        )
        fixed.vd.set_voxel_to_world(
            fixed.vd.voxel_to_world,
            transforms={"lab": np.diag([3.0, 3.0, 1.0, 1.0])},
            inplace=True,
        )

        result, _, _ = register_volume(
            moving,
            fixed,
            transform_type="translation",
            number_of_iterations=1,
            resample=True,
        )

        assert "registration" not in result.attrs
        assert_allclose(
            result.vd.transforms["lab"],
            fixed.vd.transforms["lab"],
        )

    @pytest.mark.parametrize(("fill_value", "expected"), [(-99.0, -99.0), (None, 2.0)])
    def test_out_of_fov_voxels_take_fill_value(self, fill_value, expected):
        """Out-of-FOV voxels take `fill_value`, defaulting to the minimum of `moving`."""
        fixed = create_voxeldata(
            np.ones((1, 16, 16), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(1.0, 0.1, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        # `moving` covers the central 8x8 region of `fixed`. Its minimum sits inside,
        # so the default fill cannot be mistaken for an edge value.
        values = np.full((1, 8, 8), 10.0, dtype=np.float32)
        values[0, 4, 4] = 2.0
        moving = create_voxeldata(
            values,
            dims=("k", "j", "i"),
            spacing=(1.0, 0.1, 0.1),
            origin=(0.0, 0.4, 0.4),
        )

        result, _, _ = register_volume(
            moving,
            fixed,
            transform_type="translation",
            optimizer_weights=[0.0, 0.0, 0.0],
            fill_value=fill_value,
        )

        assert result.values[0, 0, 0] == pytest.approx(expected)
        assert result.values[0, 4, 4] == pytest.approx(10.0)


class TestRegisterVolumeIntensityScaling:
    """Intensity scaling applies to the optimizer inputs only."""

    @pytest.mark.parametrize(
        ("fixed_scaling", "moving_scaling", "expected_calls"),
        [
            ("sqrt", "sqrt", [("power", 0.5), ("power", 0.5)]),
            (2.0, 0.3, [("power", 2.0), ("power", 0.3)]),
            ("db", "sqrt", [("db", None), ("power", 0.5)]),
            ("db", "db", [("db", None), ("db", None)]),
            ("none", "none", []),
        ],
    )
    def test_scales_fixed_then_moving_optimizer_inputs(
        self,
        sample_voxeldata_2d_registration,
        monkeypatch,
        fixed_scaling,
        moving_scaling,
        expected_calls,
    ):
        """Each side is scaled with its own mode, and "sqrt" is power 0.5."""
        import confusius.xarray.scale as scale_module

        calls: list[tuple[str, float | None]] = []
        original_db_scale = scale_module.db_scale
        original_power_scale = scale_module.power_scale

        def spy_db_scale(data, *args, **kwargs):
            calls.append(("db", None))
            return original_db_scale(data, *args, **kwargs)

        def spy_power_scale(data, exponent=0.5):
            calls.append(("power", exponent))
            return original_power_scale(data, exponent=exponent)

        monkeypatch.setattr(scale_module, "db_scale", spy_db_scale)
        monkeypatch.setattr(scale_module, "power_scale", spy_power_scale)

        register_volume(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            transform_type="translation",
            fixed_intensity_scaling=fixed_scaling,
            moving_intensity_scaling=moving_scaling,
            number_of_iterations=1,
            resample=False,
        )

        assert calls == expected_calls

    def test_output_intensities_are_unscaled(self, sample_voxeldata_2d_registration):
        """Registered output keeps the original intensities regardless of scaling."""
        result, _, _ = register_volume(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            transform_type="translation",
            fixed_intensity_scaling=2.0,
            moving_intensity_scaling=2.0,
            number_of_iterations=1,
        )

        assert_allclose(
            result.values, sample_voxeldata_2d_registration.values, atol=1e-3
        )


class TestRegisterVolumeMask:
    """Metric masks for register_volume."""

    @pytest.mark.parametrize("mask_name", ["fixed_mask", "moving_mask"])
    def test_integer_label_mask_registers_like_boolean_mask(
        self, make_feature_volume, mask_name
    ):
        """A single-label integer mask registers identically to its boolean form.

        Guards against single-label integer masks (e.g. `{0, 512}` from
        `Atlas.get_masks`) reaching SimpleITK's metric mask uncoerced: 512 wraps to 0
        under the `numpy.uint8` cast, which silently empties the mask.
        """
        fixed = make_feature_volume(shape=(1, 32, 32), spacing=(1.0, 0.1, 0.1))
        displacement = _translation(0.0, 0.2, -0.15)
        moving = fixed.vd.apply_affine(displacement)
        masked = fixed if mask_name == "fixed_mask" else moving
        region = np.zeros(masked.shape, dtype=bool)
        region[:, 4:28, 4:28] = True

        transforms = []
        for mask_values in (region, region.astype(np.int32) * 512):
            _, transform, _ = register_volume(
                moving,
                fixed,
                transform_type="translation",
                learning_rate=0.5,
                number_of_iterations=50,
                resample=False,
                **{mask_name: masked.copy(data=mask_values)},
            )
            transforms.append(transform)

        assert_allclose(transforms[0], displacement, atol=1e-3)
        assert_allclose(transforms[1], transforms[0])


class TestRegisterVolumeBSpline:
    """B-spline registration and its control-point transform."""

    def test_returns_control_point_dataarray(self, bspline_registration):
        """The transform is a k/j/i control-point DataArray without initialization."""
        transform = bspline_registration.transform

        assert isinstance(transform, xr.DataArray)
        assert transform.attrs["type"] == "bspline_transform"
        assert transform.attrs["order"] == 3
        assert_array_equal(transform.coords["component"].values, ["k", "j", "i"])
        assert "bspline_initialization" not in transform.vd.transforms

    def test_control_grid_matches_simpleitk_initializer(self, bspline_registration):
        """Each axis's control-point grid matches SimpleITK's for the fixed geometry.

        The fixture's anisotropic spacing gives each axis its own extent, so a swap
        of two axes, as once happened between y and x, changes the grid.
        """
        fixed = bspline_registration.fixed
        image = sitk.Image([fixed.sizes[dim] for dim in "kji"], sitk.sitkFloat32)
        image.SetSpacing([float(fixed.vd.spacing[dim]) for dim in "kji"])
        image.SetOrigin([float(fixed.vd.origin[dim]) for dim in "zyx"])
        reference = np.asarray(
            sitk.BSplineTransformInitializer(image, [1, 1, 1]).GetFixedParameters()
        )

        transform = bspline_registration.transform
        assert [transform.sizes[dim] for dim in "kji"] == reference[:3].tolist()
        assert_allclose([transform.vd.origin[dim] for dim in "zyx"], reference[3:6])
        assert_allclose([transform.vd.spacing[dim] for dim in "kji"], reference[6:9])

    def test_recovers_known_translation(self, bspline_registration):
        """The sampled displacement field approximates the applied translation."""
        case = bspline_registration
        field = sample_displacement_field_like(case.transform, case.fixed)

        interior = (slice(3, -3),) * 3
        for component in range(3):
            assert_allclose(
                field.values[component][interior],
                case.displacement[component, 3],
                atol=0.05,
            )

    def test_resample_like_matches_registered_output(self, bspline_registration):
        """Resampling with the returned B-spline reproduces the registered output."""
        case = bspline_registration

        result = resample_like(case.moving, case.fixed, case.transform)

        assert_allclose(result.values, case.registered.values, atol=1e-5)

    def test_affine_initialization_is_stored_and_applied(self, make_feature_volume):
        """An affine initialization is stored on the grid and composed on resampling."""
        fixed = make_feature_volume()
        moving = fixed.vd.apply_affine(_translation(0.3, -0.2, 0.25))
        seed = _translation(0.25, -0.15, 0.2)

        registered, transform, diagnostics = register_volume(
            moving,
            fixed,
            transform_type="bspline",
            initialization=seed,
            mesh_size=(1, 1, 1),
            number_of_iterations=5,
        )

        assert diagnostics.status == "completed"
        assert_array_equal(transform.vd.transforms["bspline_initialization"], seed)
        result = resample_like(moving, fixed, transform)
        assert_allclose(result.values, registered.values, atol=1e-5)


class TestInitialization:
    """Transform initialization of register_volume."""

    @pytest.mark.parametrize(
        ("initialization", "content_shift", "intensity_scaling"),
        [
            ("center_geometry", False, "none"),
            ("center_moments", True, "none"),
            # Moments use the unscaled images: dB values are non-positive and would
            # weight dim voxels the most (#535).
            ("center_moments", True, "db"),
            (None, False, "none"),
        ],
    )
    def test_centering_aligns_the_requested_centres(
        self, make_feature_volume, initialization, content_shift, intensity_scaling
    ):
        """Centering aligns geometric centres or centres of mass; `None` does neither.

        With frozen optimizer weights, the returned transform is the initialization
        itself. The displacement moves either the grid (centres of the grids differ)
        or the content on a shared grid (centres of mass differ).
        """
        fixed = make_feature_volume()
        displacement = _translation(0.25, -0.13, 0.18)
        if content_shift:
            moving = make_feature_volume(displacement=displacement)
        else:
            moving = fixed.vd.apply_affine(displacement)

        _, transform, _ = register_volume(
            moving,
            fixed,
            transform_type="affine",
            initialization=initialization,
            fixed_intensity_scaling=intensity_scaling,
            moving_intensity_scaling=intensity_scaling,
            optimizer_weights=[0.0] * 12,
            learning_rate=1.0,
            number_of_iterations=1,
            resample=False,
        )

        expected = np.eye(4) if initialization is None else displacement
        assert_allclose(transform, expected, atol=0.01)

    def test_center_moments_warns_on_negative_inputs(
        self, sample_voxeldata_2d_registration
    ):
        """Centres of mass of negative intensities (e.g. dB data) are meaningless."""
        negative = sample_voxeldata_2d_registration - 1.0
        with pytest.warns(UserWarning, match="center_moments.*negative"):
            register_volume(
                negative,
                negative,
                transform_type="affine",
                initialization="center_moments",
                number_of_iterations=1,
            )

    def test_linear_initial_transform_is_not_shifted_by_geometry_centering(self):
        """A supplied initial affine is used directly, without extra centering shift."""
        fixed = create_voxeldata(
            np.arange(16, dtype=np.float32).reshape(1, 4, 4),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        moving = create_voxeldata(
            fixed.values.copy(),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 10.0, 20.0),
        )
        initial_transform = _translation(0.0, 20.0, 10.0)

        _, transform, _ = register_volume(
            moving,
            fixed,
            transform_type="affine",
            initialization=initial_transform,
            optimizer_weights=[0.0] * 12,
            learning_rate=1.0,
            number_of_iterations=1,
            resample=False,
        )

        assert_allclose(transform, initial_transform)

    @pytest.mark.parametrize(
        ("transform_type", "transform_name", "n_parameters"),
        [
            ("translation", "TranslationTransform", 3),
            ("rigid", "Euler3DTransform", 6),
            ("affine", "AffineTransform", 12),
        ],
    )
    def test_affine_seed_preserves_mapping_and_fixed_center(
        self, transform_type, transform_name, n_parameters, monkeypatch
    ):
        """A nonidentity initial transform keeps its mapping and the fixed physical pivot."""
        geometry = np.array(
            [
                [0.0, -0.5, 0.0, 12.0],
                [0.8, 0.0, 0.0, -7.0],
                [0.0, 0.0, 1.2, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        fixed = create_voxeldata(
            np.random.default_rng(0).random((5, 6, 7)).astype(np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=geometry,
        )
        angle = np.deg2rad(5.0)
        seed = np.array(
            [
                [np.cos(angle), -np.sin(angle), 0.0, 0.3],
                [np.sin(angle), np.cos(angle), 0.0, -0.2],
                [0.0, 0.0, 1.0, 0.1],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        seed[0, 1] += 0.03
        seed[2, 2] = 1.02
        initial_transforms = []
        original_set_initial_transform = (
            sitk.ImageRegistrationMethod.SetInitialTransform
        )

        def capture_initial_transform(registration, transform, inPlace):
            initial_transforms.append(sitk.CompositeTransform(transform))
            return original_set_initial_transform(registration, transform, inPlace)

        monkeypatch.setattr(
            sitk.ImageRegistrationMethod,
            "SetInitialTransform",
            capture_initial_transform,
        )
        _, result, _ = register_volume(
            fixed,
            fixed,
            transform_type=transform_type,
            initialization=seed,
            optimizer_weights=[0.0] * n_parameters,
            learning_rate=1.0,
            number_of_iterations=1,
            use_multi_resolution=False,
            resample=False,
        )

        (initial_transform,) = initial_transforms
        assert initial_transform.GetNumberOfTransforms() == 2
        refinement = initial_transform.GetBackTransform()
        assert refinement.GetName() == transform_name
        assert refinement.GetNumberOfParameters() == n_parameters
        expected_center = (geometry @ [2.0, 2.5, 3.0, 1.0])[:3]
        if transform_type != "translation":
            assert_allclose(refinement.GetCenter(), expected_center)
        for point in [np.zeros(3), expected_center, np.array([2.0, -3.0, 4.0])]:
            assert_allclose(
                initial_transform.TransformPoint(point),
                seed[:3, :3] @ point + seed[:3, 3],
                atol=1e-12,
            )
        assert_allclose(result, seed, atol=1e-12)

    @pytest.mark.parametrize("transform_type", ["translation", "rigid"])
    @pytest.mark.parametrize("nonrigid_seed", [False, True])
    def test_matrix_seeded_optimization_respects_refinement_constraints(
        self, sample_voxeldata_3d_feature_registration, transform_type, nonrigid_seed
    ):
        """Actual optimization only changes the requested incremental degrees of freedom."""
        seed = np.eye(4)
        if nonrigid_seed:
            seed[:3, :3] = [[1.01, 0.02, 0.0], [0.0, 0.99, 0.0], [0.0, 0.0, 1.02]]
        seed[:3, 3] = [0.3, -0.2, 0.1]
        n_parameters = 3 if transform_type == "translation" else 6

        _, result, diagnostics = register_volume(
            sample_voxeldata_3d_feature_registration,
            sample_voxeldata_3d_feature_registration,
            transform_type=transform_type,
            initialization=seed,
            optimizer_weights=[1.0] * n_parameters,
            number_of_iterations=1,
            learning_rate=0.05,
            resample=False,
        )

        refinement = np.linalg.solve(seed, result)
        linear = refinement[:3, :3]
        assert diagnostics.n_iterations == 1
        assert np.linalg.norm(refinement[:3, 3]) > 1e-8
        if transform_type == "translation":
            assert_allclose(linear, np.eye(3), atol=1e-12)
        else:
            assert_allclose(linear.T @ linear, np.eye(3), atol=1e-12)
            assert_allclose(np.linalg.det(linear), 1.0, atol=1e-12)
        assert_allclose(refinement[3], [0.0, 0.0, 0.0, 1.0], atol=1e-12)


class TestSingleSliceInitializer:
    """initialize_single_slice_rigid_transform."""

    def test_aligns_rotated_and_translated_planes(self):
        """The initializer rotates and translates single-slice planes into coincidence."""
        fixed = _make_single_slice()
        angle = np.deg2rad(2.5)
        rotation = np.eye(4)
        rotation[:2, :2] = [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
        expected_transform = _translation(-25.0, 4.0, 7.5) @ rotation
        moving = fixed.vd.apply_affine(expected_transform)

        initial_transform = initialize_single_slice_rigid_transform(fixed, moving)
        seeded = moving.vd.apply_affine(np.linalg.inv(initial_transform))

        assert_allclose(initial_transform, expected_transform, atol=1e-10)
        assert_allclose(seeded.vd.direction, fixed.vd.direction, atol=1e-10)
        for dim in ("k", "j", "i"):
            assert_allclose(seeded[dim].values, fixed[dim].values, atol=1e-10)

    def test_identity_for_coincident_planes(self):
        """Coincident planes with parallel normals give the identity transform."""
        initial_transform = initialize_single_slice_rigid_transform(
            _make_single_slice(), _make_single_slice()
        )

        assert_allclose(initial_transform, np.eye(4), atol=1e-10)

    def test_flips_antiparallel_normals(self):
        """Antiparallel slice normals give a proper rotation mapping one onto the other."""
        fixed = _make_single_slice()
        moving = _make_single_slice(normal_sign=-1.0)

        initial_transform = initialize_single_slice_rigid_transform(fixed, moving)
        rotation = initial_transform[:3, :3]

        assert_allclose(rotation @ rotation.T, np.eye(3), atol=1e-10)
        assert_allclose(np.linalg.det(rotation), 1.0, atol=1e-10)
        seeded = moving.vd.apply_affine(np.linalg.inv(initial_transform))
        assert_allclose(seeded.vd.direction[:, 0], fixed.vd.direction[:, 0], atol=1e-10)

    def test_requires_single_singleton_dim(self):
        """Volumes without exactly one singleton spatial axis are rejected."""
        volume = create_voxeldata(
            np.zeros((2, 5, 6), dtype=np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        )
        with pytest.raises(ValueError, match="exactly one singleton"):
            initialize_single_slice_rigid_transform(volume, volume)

    def test_rejects_extra_dims(self):
        """Plane initialization only accepts spatial-only canonical DataArrays."""
        da = create_voxeldata(
            np.zeros((2, 1, 5, 6), dtype=np.float32),
            dims=("component", "k", "j", "i"),
            extra_coords={"component": ["a", "b"]},
            voxel_to_world=np.eye(4),
        )
        with pytest.raises(ValueError, match="Unexpected dimensions"):
            initialize_single_slice_rigid_transform(da, da)

    def test_rejects_irregular_coordinates(self):
        """A plane center needs a regular voxel extent."""
        da = create_voxeldata(
            np.zeros((1, 5, 6), dtype=np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        ).isel(i=[0, 1, 4])
        with pytest.raises(ValueError, match="irregular"):
            initialize_single_slice_rigid_transform(da, da)


class TestResampleVolume:
    """Unit tests for the low-level resample_volume."""

    @pytest.mark.parametrize(
        ("fixture_name", "resampler"),
        [
            ("sample_voxeldata_2dt_registration", "resample_volume"),
            ("sample_voxeldata_3dt_registration", "resample_volume"),
            ("sample_voxeldata_2d_extra_dim_registration", "resample_volume"),
            ("sample_voxeldata_2d_extra_dim_registration", "resample_like"),
        ],
    )
    def test_nonspatial_dims_match_per_volume_resample(
        self, fixture_name, resampler, request
    ):
        """Each volume along the non-spatial dims gets the same transform."""
        moving = request.getfixturevalue(fixture_name)
        volume_dims = [dim for dim in moving.dims if dim not in ("k", "j", "i")]
        grid = _resample_volume_grid_kwargs(moving)
        transform = _translation(0.0, 0.25, -0.15)

        if resampler == "resample_like":
            reference = moving.isel(dict.fromkeys(volume_dims, 0), drop=True)
            result = resample_like(moving, reference, transform)
        else:
            result = resample_volume(moving, transform, **grid)

        assert result.dims == moving.dims
        for dim in volume_dims:
            assert_array_equal(result[dim].values, moving[dim].values)
        for index in np.ndindex(*(moving.sizes[dim] for dim in volume_dims)):
            selection = dict(zip(volume_dims, index, strict=True))
            expected = resample_volume(moving.isel(selection), transform, **grid)
            assert_allclose(result.isel(selection).values, expected.values)

    @pytest.mark.parametrize("fill_value", [np.nan, np.inf, 0.5, 2**40])
    def test_int_dtype_with_unrepresentable_fill_value_raises(self, fill_value):
        """A fill_value that cannot be stored in an integer moving dtype raises."""
        labels = create_voxeldata(
            np.zeros((1, 6, 6), dtype=np.int32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        )
        with pytest.raises(ValueError, match="fill_value"):
            resample_volume(
                labels,
                np.eye(4),
                fill_value=fill_value,
                **_resample_volume_grid_kwargs(labels),
            )

    def test_int_dtype_with_integer_fill_value_fills_out_of_fov(self):
        """An integer fill_value on integer labels lands exactly in out-of-FOV voxels."""
        labels = create_voxeldata(
            np.full((1, 6, 6), 7, dtype=np.int32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        )
        # Shift the output grid so its first row falls outside the moving FOV.
        result = resample_volume(
            labels,
            _translation(0.0, -2.0, 0.0),
            fill_value=-1,
            **_resample_volume_grid_kwargs(labels),
        )
        assert result.dtype == np.int32
        assert_array_equal(result.values[0, 0], -1)
        assert_array_equal(result.values[0, -1], 7)

    @pytest.mark.parametrize(
        ("transform", "grid", "kwargs", "match"),
        [
            (np.eye(3), {}, {}, "affine shape"),
            (np.eye(4), {"output_sizes": {"k": 1, "j": 32}}, {}, "output_sizes is"),
            (
                np.eye(4),
                {"output_direction": np.eye(2)},
                {},
                "output_direction must have shape",
            ),
            (np.eye(4), {}, {"interpolation": "bogus"}, "Invalid interpolation"),
        ],
        ids=["affine_shape", "missing_size", "direction_shape", "interpolation"],
    )
    def test_invalid_argument_raises(
        self, sample_voxeldata_2d_registration, transform, grid, kwargs, match
    ):
        """Malformed transforms, output grids, and interpolators raise ValueError."""
        grid_kwargs = _resample_volume_grid_kwargs(sample_voxeldata_2d_registration)
        grid_kwargs.update(grid)
        with pytest.raises(ValueError, match=match):
            resample_volume(
                sample_voxeldata_2d_registration, transform, **grid_kwargs, **kwargs
            )

    def test_output_takes_requested_grid(self, sample_voxeldata_2d_registration):
        """The output has the requested grid, with `moving` where it overlaps it."""
        moving = sample_voxeldata_2d_registration.isel(j=slice(16), i=slice(16))
        grid = _resample_volume_grid_kwargs(sample_voxeldata_2d_registration)

        result = resample_volume(moving, np.eye(4), **grid)

        assert dict(result.sizes) == dict(grid["output_sizes"])
        assert result.vd.spacing == pytest.approx(grid["output_spacing"])
        assert result.vd.origin == pytest.approx(grid["output_origin"])
        assert_allclose(result.values[:, :16, :16], moving.values)

    @pytest.mark.parametrize(
        ("interpolation", "dtype", "order"),
        [
            (None, np.float64, 1),
            (None, np.int32, 0),
            ("linear", np.float64, 1),
            ("nearest", np.float64, 0),
            ("bspline", np.float64, 3),
        ],
        ids=["auto_float", "auto_int", "linear", "nearest", "bspline"],
    )
    def test_interpolation_matches_scipy_spline_order(
        self, interpolation, dtype, order
    ):
        """Each interpolator matches the SciPy spline of the same order.

        SimpleITK's B-spline interpolator uses mirror boundaries, as does SciPy's
        `map_coordinates` with `mode="mirror"`. The default `"auto"` picks nearest
        neighbour for integer labels and linear interpolation otherwise.
        """
        rng = np.random.default_rng(0)
        values = rng.integers(0, 10, (1, 16, 12)).astype(dtype)
        moving = create_voxeldata(
            values, dims=("k", "j", "i"), spacing=(1.0, 0.1, 0.1), origin=(0, 0, 0)
        )
        # Shifts of 0.35 and -0.2 voxels, away from nearest-neighbour ties.
        transform = _translation(0.0, 0.035, -0.02)
        kwargs = {} if interpolation is None else {"interpolation": interpolation}

        result = resample_like(moving, moving, transform, **kwargs)

        expected = ndimage.map_coordinates(
            values[0],
            np.mgrid[0:16, 0:12] + np.array([0.35, -0.2])[:, None, None],
            order=order,
            mode="mirror",
        )
        # The last row and the first column map outside the field of view.
        assert result.dtype == dtype
        assert_allclose(result.values[0, :-1, 1:], expected[:-1, 1:], atol=1e-10)


class TestResampleLike:
    """Unit tests for resample_like."""

    def test_time_dimension_reference_is_ignored(
        self, sample_voxeldata_2dt_registration, sample_voxeldata_2d_registration
    ):
        """A `reference` with a time dimension only contributes its spatial grid."""
        result = resample_like(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2dt_registration,
            np.eye(4),
        )
        expected = resample_like(
            sample_voxeldata_2d_registration,
            sample_voxeldata_2d_registration,
            np.eye(4),
        )
        assert "time" not in result.dims
        assert_allclose(result.values, expected.values)

    def test_reference_selected_from_moving_time_series(
        self, sample_voxeldata_2dt_registration
    ):
        """A frame selected from `moving` as `reference` keeps `moving`'s time.

        Regression test: a `reference` with a scalar `time` coordinate raised
        "dimension 'time' already exists as a scalar variable" for a `moving` with a
        `time` dimension, and leaked its scalar `time` into the output for a
        `moving` without one.
        """
        moving = sample_voxeldata_2dt_registration
        reference = moving.isel(time=0)

        result = resample_like(moving, reference, np.eye(4))
        assert_array_equal(result.coords["time"].values, moving.coords["time"].values)
        assert_allclose(result.values, moving.values)

        moving_frame = moving.isel(time=0, drop=True)
        result_frame = resample_like(moving_frame, reference, np.eye(4))
        assert "time" not in result_frame.coords
        assert_allclose(result_frame.values, moving_frame.values)

    def test_mismatched_units_between_moving_and_reference_raise(
        self, sample_voxeldata_2d_registration
    ):
        """moving and reference must agree on spatial coordinate units when declared."""
        moving = sample_voxeldata_2d_registration.vd.set_world_units("mm")
        reference = sample_voxeldata_2d_registration.vd.set_world_units("um")

        with pytest.raises(ValueError, match="units"):
            resample_like(moving, reference, np.eye(4))

    def test_mismatched_units_between_transform_and_reference_raise(
        self, sample_voxeldata_2d_registration
    ):
        """DataArray transforms must agree with the reference units when declared."""
        reference = sample_voxeldata_2d_registration.vd.set_world_units("mm")
        transform = _make_constant_bspline(reference, [0.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="units"):
            resample_like(reference, reference, transform.vd.convert_world_units("um"))

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({}, 5.0),
            ({"default_value": 0.0}, 0.0),
            ({"fill_value": -1.0, "default_value": 0.0}, -1.0),
        ],
        ids=["moving_min", "default_value", "fill_value_precedence"],
    )
    def test_out_of_fov_fill(self, sample_voxeldata_2d_registration, kwargs, expected):
        """Out-of-FOV voxels default to moving.min(); `fill_value` wins over its alias."""
        moving = sample_voxeldata_2d_registration.isel(j=slice(8), i=slice(8)).copy()
        moving.values[:] = 5.0

        result = resample_like(
            moving, sample_voxeldata_2d_registration, np.eye(4), **kwargs
        )

        assert result.values[-1, -1, -1] == pytest.approx(expected)

    def test_inherits_reference_affines(self, sample_voxeldata_2d_registration):
        """resample_like output inherits world-space affines from `reference`."""
        moving = sample_voxeldata_2d_registration.isel(j=slice(16), i=slice(16)).copy()
        reference = sample_voxeldata_2d_registration.copy()
        moving.vd.set_voxel_to_world(
            moving.vd.voxel_to_world,
            transforms={"lab": np.diag([2.0, 2.0, 1.0, 1.0])},
            inplace=True,
        )
        reference.vd.set_voxel_to_world(
            reference.vd.voxel_to_world,
            transforms={"lab": np.diag([3.0, 3.0, 1.0, 1.0])},
            inplace=True,
        )

        result = resample_like(moving, reference, np.eye(4))

        assert "registration" not in result.attrs
        assert_allclose(
            result.vd.transforms["lab"],
            reference.vd.transforms["lab"],
        )

    def test_inherits_reference_voxel_to_world_geometry(self):
        """resample_like output inherits reference's grid, not moving's."""
        moving = _make_single_slice()
        reference = moving.vd.apply_affine(_translation(100.0, 0.0, 0.0))

        result = resample_like(moving, reference, np.eye(4))

        assert_allclose(result.vd.voxel_to_world, reference.vd.voxel_to_world)
        assert not np.allclose(result.vd.voxel_to_world, moving.vd.voxel_to_world)
        assert result.coords["i"].dims == reference.coords["i"].dims

    def test_uses_actual_grid_of_cropped_and_strided_reference(self):
        """resample_like places output at reference's actual grid, not its stale affine.

        `reference.voxel_to_world` describes voxel-space *values* (crop/stride-invariant
        by design), not the world location of `reference`'s array *positions*. The
        output grid must come from `reference.vd.origin`/`.vd.spacing`, which account
        for the crop/stride.
        """
        base = create_voxeldata(
            np.arange(4 * 20 * 20, dtype=np.float32).reshape(4, 20, 20),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )
        reference = base.isel(k=slice(1, 3), j=slice(2, 10, 2), i=slice(1, 15, 3))

        result = resample_like(reference, reference, np.eye(4), interpolation="nearest")

        assert_allclose(
            [result.vd.origin[name] for name in ("z", "y", "x")], [1.0, 2.0, 1.0]
        )
        assert_allclose(
            [result.vd.spacing[dim] for dim in ("k", "j", "i")], [1.0, 2.0, 3.0]
        )
        assert_allclose(result.values, reference.values)

    def test_matches_resample_volume(self, sample_voxeldata_2d_registration):
        """resample_like and resample_volume produce identical results."""
        moving = sample_voxeldata_2d_registration.isel(j=slice(16), i=slice(16))
        affine = np.eye(4)
        result_like = resample_like(moving, sample_voxeldata_2d_registration, affine)
        result_vol = resample_volume(
            moving,
            affine,
            **_resample_volume_grid_kwargs(sample_voxeldata_2d_registration),
        )
        assert_allclose(result_like.values, result_vol.values, atol=1e-10)


class TestDisplacementField:
    """Displacement-field sampling, inversion, and resampling."""

    def test_sitk_bspline_to_dataarray_rejects_non_bspline_transform(self):
        """Non-B-spline SimpleITK transforms are rejected."""
        with pytest.raises(TypeError, match="BSplineTransform"):
            sitk_bspline_to_dataarray(sitk.AffineTransform(2))

    @pytest.mark.parametrize(
        ("corrupt", "kwargs", "match"),
        [
            (
                lambda tx: tx.copy().assign_attrs(
                    type="displacement_field_transform",
                    transform_type="displacement_field_transform",
                ),
                {},
                "bspline_transform",
            ),
            (lambda tx: _drop_attr(tx, "order"), {}, "order"),
            (
                lambda tx: tx.transpose("k", "j", "i", "component"),
                {},
                "'component' as its first dimension",
            ),
            (lambda tx: tx, {"direction": np.eye(2)}, "direction must have shape"),
        ],
        ids=["type", "order", "component_axis", "direction_shape"],
    )
    def test_sample_displacement_field_rejects_invalid_transform(
        self, sample_voxeldata_2d_registration, corrupt, kwargs, match
    ):
        """Malformed B-spline DataArrays or directions are rejected."""
        transform = _make_constant_bspline(
            sample_voxeldata_2d_registration, [0.0, 0.0, 0.0]
        )
        with pytest.raises(ValueError, match=match):
            sample_displacement_field(
                corrupt(transform),
                shape=[1, 32, 32],
                spacing=[1.0, 0.1, 0.1],
                origin=[0.0, 0.0, 0.0],
                dims=["k", "j", "i"],
                **kwargs,
            )

    @pytest.mark.parametrize(
        ("corrupt", "match"),
        [
            (
                lambda field: field.copy().assign_attrs(type="bspline_transform"),
                "displacement_field_transform",
            ),
            (
                lambda field: field.transpose("k", "j", "i", "component"),
                "'component' as its first dimension",
            ),
        ],
        ids=["type", "component_axis"],
    )
    def test_invert_displacement_field_rejects_invalid_field(
        self, sample_voxeldata_2d_registration, corrupt, match
    ):
        """Malformed displacement-field DataArrays are rejected."""
        field = sample_displacement_field_like(
            _make_constant_bspline(sample_voxeldata_2d_registration, [0.0, 0.0, 0.0]),
            sample_voxeldata_2d_registration,
        )
        with pytest.raises(ValueError, match=match):
            invert_displacement_field(corrupt(field))

    def test_sample_displacement_field_like_time_reference_raises(
        self, sample_voxeldata_2d_registration, sample_voxeldata_2dt_registration
    ):
        """The `_like` wrapper rejects references with a time dimension."""
        transform = _make_constant_bspline(
            sample_voxeldata_2d_registration, [0.0, 0.0, 0.0]
        )
        with pytest.raises(ValueError, match="time dimension"):
            sample_displacement_field_like(transform, sample_voxeldata_2dt_registration)

    def test_sample_displacement_field_like_irregular_reference_raises(self):
        """References with irregularly spaced voxels are rejected with a repair hint."""
        reference = _make_single_slice().isel(i=[0, 1, 4])
        transform = _make_constant_bspline(_make_single_slice(), [0.0, 0.0, 0.0])

        with pytest.raises(ValueError, match="irregularly spaced"):
            sample_displacement_field_like(transform, reference)

    def test_sample_displacement_field_reproduces_constant_bspline(
        self, sample_voxeldata_2d_registration
    ):
        """A constant B-spline samples to the same constant on an explicit sub-grid."""
        displacement = np.array([0.0, 0.2, -0.3])
        transform = _make_constant_bspline(
            sample_voxeldata_2d_registration, displacement
        )

        field = sample_displacement_field(
            transform,
            shape=[1, 8, 6],
            spacing=[1.0, 0.25, 0.3],
            origin=[0.0, 0.5, 0.6],
            dims=["k", "j", "i"],
        )

        assert field.attrs["type"] == "displacement_field_transform"
        assert_array_equal(field.coords["component"].values, ["k", "j", "i"])
        assert field.shape == (3, 1, 8, 6)
        assert_allclose(field.vd.direction, np.eye(3))
        assert_allclose([field.vd.spacing[dim] for dim in "kji"], [1.0, 0.25, 0.3])
        assert_allclose([field.vd.origin[dim] for dim in "zyx"], [0.0, 0.5, 0.6])
        for component in range(3):
            assert_allclose(
                field.values[component], displacement[component], atol=1e-12
            )

    def test_sample_displacement_field_like_matches_explicit_grid(
        self, sample_voxeldata_2d_registration
    ):
        """The `_like` wrapper samples on the reference grid, like explicit sampling."""
        reference = sample_voxeldata_2d_registration
        transform = _make_constant_bspline(reference, [0.0, 0.2, -0.3])

        by_grid = sample_displacement_field(
            transform,
            shape=[1, 32, 32],
            spacing=[1.0, 0.1, 0.1],
            origin=[0.0, 0.0, 0.0],
            dims=["k", "j", "i"],
        )
        by_reference = sample_displacement_field_like(transform, reference)

        assert_allclose(by_reference.values, by_grid.values, atol=1e-12)
        assert_allclose(by_reference.vd.voxel_to_world, reference.vd.voxel_to_world)
        for dim in ("k", "j", "i"):
            assert_array_equal(by_reference[dim].values, reference[dim].values)

    def test_sample_and_invert_on_oblique_single_slice(self):
        """Sampling and inversion keep an oblique single-slice grid and negate the field.

        `InvertDisplacementFieldImageFilter` silently returns zeros when an axis has
        a single voxel; the singleton `k` axis must not make inversion a no-op.
        """
        reference = _make_oblique_slice()
        displacement = np.array([0.0, 0.2, -0.3])

        field = sample_displacement_field_like(
            _make_constant_bspline(reference, displacement), reference
        )
        inverted = invert_displacement_field(field)

        assert_allclose(field.vd.direction, reference.vd.direction)
        assert_allclose(inverted.vd.direction, reference.vd.direction)
        for component in range(3):
            assert_allclose(
                field.values[component], displacement[component], atol=1e-12
            )
            # Boundary voxels map outside the field, where it cannot be inverted.
            assert_allclose(
                inverted.values[component][:, 6:-6, 6:-6],
                -displacement[component],
                atol=1e-5,
            )

    def test_invert_displacement_field_undoes_3d_translation(self):
        """Inverting a constant 3D translation field negates it in the interior."""
        translation = np.array([1.0, 2.0, -1.5])
        field = create_voxeldata(
            np.broadcast_to(translation[:, None, None, None], (3, 12, 12, 12)).copy(),
            dims=("component", "k", "j", "i"),
            extra_coords={"component": ["k", "j", "i"]},
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            attrs={"type": "displacement_field_transform"},
        )

        inverted = invert_displacement_field(field)

        assert inverted.attrs["type"] == "displacement_field_transform"
        interior = np.s_[:, 4:8, 4:8, 4:8]
        assert_allclose(
            inverted.values[interior],
            -field.values[interior],
            atol=1e-2,
        )

    def test_resample_with_field_matches_bspline_and_affine(
        self, sample_voxeldata_2d_registration
    ):
        """A sampled field, its B-spline, and the equivalent affine resample alike.

        The fixture has a singleton `k` axis, whose spacing used to come out as NaN
        when derived from coordinate differences.
        """
        reference = sample_voxeldata_2d_registration
        displacement = [0.0, 0.25, -0.15]
        transform = _make_constant_bspline(reference, displacement)
        field = sample_displacement_field_like(transform, reference)

        by_affine = resample_like(reference, reference, _translation(*displacement))
        by_bspline = resample_like(reference, reference, transform)
        by_field = resample_like(reference, reference, field)

        assert not np.isnan(field.values).any()
        assert_allclose(by_bspline.values, by_affine.values, atol=1e-6)
        assert_allclose(by_field.values, by_affine.values, atol=1e-6)

    @pytest.mark.filterwarnings(
        "ignore:The data type .*FixedLengthUTF32.*:zarr.errors.UnstableSpecificationWarning"
    )
    @pytest.mark.parametrize("suffix", [".nii.gz", ".zarr"])
    def test_initialized_bspline_roundtrip_preserves_displacement(
        self, tmp_path, suffix
    ):
        """Sampling the saved grid reproduces the original fixed-to-moving transform."""
        spline = sitk.BSplineTransformInitializer(
            sitk.Image([8, 8, 8], sitk.sitkFloat32), [1, 1, 1]
        )
        coefficients = np.zeros((3, spline.GetNumberOfParameters() // 3))
        coefficients[0] = 0.5
        spline.SetParameters(coefficients.ravel())
        affine = np.eye(4)
        affine[0, 0] = 2.0
        affine[1, 3] = 3.0
        path = tmp_path / f"transform{suffix}"
        save(sitk_bspline_to_dataarray(spline, pre_affine=affine), path)

        with load(path) as restored:
            field = sample_displacement_field(
                restored,
                shape=(2, 2, 2),
                spacing=(1, 1, 1),
                origin=(0, 0, 0),
                dims=("k", "j", "i"),
            )
        for point in np.ndindex(2, 2, 2):
            refined = spline.TransformPoint(point)
            expected = affine[:3, :3] @ refined + affine[:3, 3] - point
            assert_allclose(field.values[(slice(None), *point)], expected, atol=1e-6)
