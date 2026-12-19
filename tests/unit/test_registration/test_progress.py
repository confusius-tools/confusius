"""Unit tests for MatplotlibRegistrationProgressPlotter."""

import builtins
import sys
import types

import matplotlib.pyplot as plt
import numpy as np
import pytest
import SimpleITK as sitk
from numpy.testing import assert_allclose, assert_array_equal

from confusius.registration.progress import MatplotlibRegistrationProgressPlotter
from confusius.registration.volume import register_volume


@pytest.fixture(autouse=True)
def _close_figures():
    """Close the figures each test opens, so they do not accumulate."""
    yield
    plt.close("all")


def _make_image(arr: np.ndarray) -> sitk.Image:
    """Wrap `arr` as a SimpleITK image whose first index axis is `arr`'s first axis.

    Parameters
    ----------
    arr : numpy.ndarray
        3D array; its first axis is the composite's slice axis.

    Returns
    -------
    SimpleITK.Image
        Image with unit spacing.
    """
    return sitk.GetImageFromArray(arr.astype(np.float32).T)


@pytest.fixture
def fixed_arr_3d():
    """Small 3D array with a bright 2-voxel cube in slices 3 and 4."""
    arr = np.zeros((8, 8, 8), dtype=np.float32)
    arr[3:5, 3:5, 3:5] = 1.0
    return arr


@pytest.fixture
def fixed_img_3d(fixed_arr_3d):
    """SimpleITK image of `fixed_arr_3d`."""
    return _make_image(fixed_arr_3d)


@pytest.fixture
def moving_img_3d(fixed_arr_3d):
    """`fixed_img_3d` shifted by one slice."""
    return _make_image(np.roll(fixed_arr_3d, 1, axis=0))


def _make_registration_method(offset=(0.0, 0.0, 0.0)):
    """Return a minimally configured ImageRegistrationMethod.

    Parameters
    ----------
    offset : tuple of float, default: (0.0, 0.0, 0.0)
        Offset of the initial translation, in SimpleITK index-axis order.

    Returns
    -------
    SimpleITK.ImageRegistrationMethod
        Translation registration with correlation metric.
    """
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(
        learningRate=0.5,
        numberOfIterations=5,
        convergenceMinimumValue=1e-7,
        convergenceWindowSize=3,
    )
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    transform = sitk.TranslationTransform(3)
    transform.SetOffset(offset)
    reg.SetInitialTransform(transform, inPlace=True)
    return reg


def _get_composite(plotter: MatplotlibRegistrationProgressPlotter) -> np.ndarray:
    """Return the RGB composite currently drawn by `plotter`.

    Parameters
    ----------
    plotter : confusius.registration.MatplotlibRegistrationProgressPlotter
        Plotter that has been updated at least once with a composite panel.

    Returns
    -------
    (H, W, 3) numpy.ndarray
        Composite image data.
    """
    (image,) = [image for ax in plotter.figure.axes for image in ax.images]
    return np.asarray(image.get_array())


class TestMatplotlibRegistrationProgressPlotterDisplay:
    """Figure layout and display backends."""

    @pytest.mark.parametrize(
        ("plot_metric", "plot_composite"), [(True, False), (False, True), (True, True)]
    )
    def test_panels_follow_plot_flags(
        self, fixed_img_3d, moving_img_3d, plot_metric, plot_composite
    ):
        """Only the requested panels are drawn and updated."""
        plotter = MatplotlibRegistrationProgressPlotter(
            _make_registration_method(),
            fixed_img_3d,
            moving_img_3d,
            plot_metric=plot_metric,
            plot_composite=plot_composite,
        )

        plotter.update()

        assert len(plotter.figure.axes) == plot_metric + plot_composite
        assert len(plotter.metric_values) == int(plot_metric)
        n_images = sum(len(ax.images) for ax in plotter.figure.axes)
        assert n_images == int(plot_composite)

    def test_without_ipython_renders_in_a_window_kept_open(
        self, fixed_img_3d, moving_img_3d, monkeypatch
    ):
        """Without IPython, the figure is drawn in a window that stays open on close."""
        original_import = builtins.__import__

        def _guarded_import(name, *args, **kwargs):
            if name == "IPython.core.getipython":
                raise ImportError("no ipython")
            return original_import(name, *args, **kwargs)

        monkeypatch.setattr(builtins, "__import__", _guarded_import)

        with pytest.warns(UserWarning, match="non-interactive"):
            plotter = MatplotlibRegistrationProgressPlotter(
                _make_registration_method(),
                fixed_img_3d,
                moving_img_3d,
                plot_metric=True,
                plot_composite=False,
            )
        plotter.close()

        assert plt.fignum_exists(plotter.figure.number)

    def test_notebook_mode_uses_display_and_closes_figure(
        self, fixed_img_3d, moving_img_3d, monkeypatch
    ):
        """Notebook mode renders via IPython display and closes on finish."""
        display_calls: list[tuple[object, bool]] = []
        closed_figures: list[object] = []

        fake_getipython = types.ModuleType("IPython.core.getipython")

        class ZMQInteractiveShell:
            pass

        fake_getipython.get_ipython = lambda: ZMQInteractiveShell()  # ty: ignore[missing-attribute]
        fake_display = types.ModuleType("IPython.display")
        fake_display.display = lambda fig, clear=False: display_calls.append(  # ty: ignore[missing-attribute]
            (fig, clear)
        )
        monkeypatch.setitem(sys.modules, "IPython.core.getipython", fake_getipython)
        monkeypatch.setitem(sys.modules, "IPython.display", fake_display)
        monkeypatch.setattr(plt, "close", lambda fig: closed_figures.append(fig))

        plotter = MatplotlibRegistrationProgressPlotter(
            _make_registration_method(),
            fixed_img_3d,
            moving_img_3d,
            plot_metric=False,
            plot_composite=True,
        )

        plotter.update()
        plotter.close()

        assert display_calls
        assert display_calls[-1][0] is plotter.figure
        assert display_calls[-1][1] is True
        assert closed_figures == [plotter.figure]


class TestMatplotlibRegistrationProgressPlotterUpdate:
    """Metric trace and composite rendering during registration."""

    def test_metric_values_match_optimizer_trace(self, fixed_img_3d, moving_img_3d):
        """metric_values and the metric curve hold the metric of every iteration."""
        reg = _make_registration_method()
        plotter = MatplotlibRegistrationProgressPlotter(
            reg, fixed_img_3d, moving_img_3d, plot_metric=True, plot_composite=False
        )
        trace: list[float] = []
        reg.AddCommand(
            sitk.sitkIterationEvent, lambda: trace.append(reg.GetMetricValue())
        )
        reg.AddCommand(sitk.sitkIterationEvent, plotter.update)
        reg.AddCommand(sitk.sitkEndEvent, plotter.close)

        reg.Execute(fixed_img_3d, moving_img_3d)

        assert len(trace) > 1
        assert plotter.metric_values == trace
        (line,) = plotter.figure.axes[0].lines
        assert_array_equal(line.get_ydata(), trace)

    def test_composite_tracks_the_current_transform(self, fixed_img_3d, moving_img_3d):
        """After registration, the composite shows the final transform.

        The composite drawn over the iterations must equal one rendered from scratch
        with the final transform.
        """
        reg = _make_registration_method()
        plotter = MatplotlibRegistrationProgressPlotter(
            reg, fixed_img_3d, moving_img_3d, plot_metric=False, plot_composite=True
        )
        reg.AddCommand(sitk.sitkIterationEvent, plotter.update)
        reg.AddCommand(sitk.sitkEndEvent, plotter.close)

        reg.Execute(fixed_img_3d, moving_img_3d)

        final_offset = reg.GetInitialTransform().GetParameters()
        assert np.linalg.norm(final_offset) > 0.1
        fresh = MatplotlibRegistrationProgressPlotter(
            _make_registration_method(final_offset),
            fixed_img_3d,
            moving_img_3d,
            plot_metric=False,
            plot_composite=True,
        )
        fresh.update()
        assert_allclose(_get_composite(plotter), _get_composite(fresh))


class TestMatplotlibRegistrationProgressPlotterResampleKwargs:
    """Intermediate-resample settings."""

    def test_interpolation_defaults_to_linear(self, fixed_img_3d, moving_img_3d):
        """A missing or `None` interpolation resamples linearly, not as nearest."""
        composites = {}
        for interpolation in (None, "linear", "nearest"):
            plotter = MatplotlibRegistrationProgressPlotter(
                # A half-voxel offset makes the interpolators disagree.
                _make_registration_method((0.5, 0.0, 0.0)),
                fixed_img_3d,
                moving_img_3d,
                plot_metric=False,
                plot_composite=True,
                resample_kwargs={"interpolation": interpolation},
            )
            plotter.update()
            composites[interpolation] = _get_composite(plotter)

        assert_array_equal(composites[None], composites["linear"])
        assert not np.array_equal(composites["linear"], composites["nearest"])

    def test_invalid_interpolation_raises_on_update(self, fixed_img_3d, moving_img_3d):
        """Unknown interpolation names raise a clear ValueError during rendering."""
        plotter = MatplotlibRegistrationProgressPlotter(
            _make_registration_method(),
            fixed_img_3d,
            moving_img_3d,
            plot_metric=False,
            plot_composite=True,
            resample_kwargs={"interpolation": "bogus"},
        )

        with pytest.raises(ValueError, match="Invalid `interpolation`"):
            plotter.update()

    @pytest.mark.parametrize(
        ("resample_kwargs", "expected_first_tile"),
        [
            ({}, np.zeros((8, 8))),
            (
                {"fill_value": -60.0},
                np.repeat([[1.0] * 5 + [0.0] * 3], 8, axis=0),
            ),
        ],
        ids=["moving_min", "explicit"],
    )
    def test_fill_value_sets_out_of_fov_intensity(
        self, fixed_arr_3d, resample_kwargs, expected_first_tile
    ):
        """Out-of-FOV voxels take `fill_value`, defaulting to the moving minimum.

        `moving` is `fixed` plus 5. Shifting it by 3 voxels along the last axis
        leaves the last 3 columns of each tile outside its field of view. The first
        slice is otherwise uniform: a fill equal to its value leaves the min-max
        scaled tile flat, while -60 makes the in-FOV voxels the brightest.
        """
        plotter = MatplotlibRegistrationProgressPlotter(
            _make_registration_method((0.0, 0.0, 3.0)),
            _make_image(fixed_arr_3d),
            _make_image(fixed_arr_3d + 5.0),
            plot_metric=False,
            plot_composite=True,
            resample_kwargs=resample_kwargs,
        )

        plotter.update()

        cyan = _get_composite(plotter)[:8, :8, 1]
        assert_allclose(cyan, expected_first_tile)


class TestMatplotlibRegistrationProgressPlotterMaxCompositeSlices:
    """The composite mosaic's slice-count cap."""

    @pytest.mark.parametrize(
        ("n_slices", "max_composite_slices", "expected_slices"),
        [
            (20, 9, [0, 2, 5, 7, 10, 12, 14, 17, 19]),
            (20, 5, [0, 5, 10, 14, 19]),
            (20, None, list(range(20))),
            (8, 9, list(range(8))),
        ],
        ids=["default_cap", "custom_cap", "no_cap", "fewer_slices_than_cap"],
    )
    def test_mosaic_shows_evenly_spaced_slices(
        self, n_slices, max_composite_slices, expected_slices
    ):
        """The mosaic tiles evenly spaced slices, fixed in red and moving in cyan."""
        # Each slice has a single bright voxel at a slice-specific position.
        fixed = np.zeros((n_slices, 4, 5), dtype=np.float32)
        for index in range(n_slices):
            fixed[index, index % 4, index % 5] = 1.0
        moving = fixed[:, ::-1, ::-1]
        plotter = MatplotlibRegistrationProgressPlotter(
            _make_registration_method(),
            _make_image(fixed),
            _make_image(moving),
            plot_metric=False,
            plot_composite=True,
            max_composite_slices=max_composite_slices,
        )

        plotter.update()

        composite = _get_composite(plotter)
        n_cols = int(np.ceil(np.sqrt(len(expected_slices))))
        n_rows = int(np.ceil(len(expected_slices) / n_cols))
        assert composite.shape == (n_rows * 4, n_cols * 5, 3)
        for position, index in enumerate(expected_slices):
            row, col = divmod(position, n_cols)
            tile = composite[row * 4 : (row + 1) * 4, col * 5 : (col + 1) * 5]
            assert_array_equal(tile[..., 0], fixed[index])
            assert_array_equal(tile[..., 1], moving[index])
            assert_array_equal(tile[..., 2], moving[index])


class TestRegisterVolumeShowProgress:
    """show_progress=True wires the progress plotter into register_volume."""

    def test_progress_plotter_receives_optimizer_trace(
        self, singleton_registration_volume
    ):
        """A custom plotter gets the resample settings and every iteration's metric."""
        plotters = []
        factory_kwargs = []

        def factory(*args, **kwargs):
            factory_kwargs.append(kwargs)
            plotters.append(MatplotlibRegistrationProgressPlotter(*args, **kwargs))
            return plotters[-1]

        shift = np.eye(4)
        shift[1, 3] = 0.1
        _, _, diagnostics = register_volume(
            singleton_registration_volume,
            singleton_registration_volume.vd.apply_affine(shift),
            transform_type="translation",
            fill_value=-1.0,
            sitk_threads=1,
            show_progress=True,
            max_composite_slices=4,
            progress_plotter=factory,
        )

        (plotter,) = plotters
        assert factory_kwargs == [
            {
                "plot_metric": True,
                "plot_composite": True,
                "resample_kwargs": {
                    "interpolation": "linear",
                    "fill_value": -1.0,
                    "sitk_threads": 1,
                },
                "max_composite_slices": 4,
            }
        ]
        assert diagnostics.n_iterations > 0
        assert_allclose(plotter.metric_values, diagnostics.metric_values)

    def test_show_progress_does_not_change_the_result(
        self, singleton_registration_volume
    ):
        """The default plotter opens a figure and leaves the registration unchanged."""
        n_figures = len(plt.get_fignums())

        with_progress = register_volume(
            singleton_registration_volume,
            singleton_registration_volume,
            transform_type="translation",
            show_progress=True,
            plot_composite=False,
        )
        without_progress = register_volume(
            singleton_registration_volume,
            singleton_registration_volume,
            transform_type="translation",
            show_progress=False,
        )

        assert len(plt.get_fignums()) == n_figures + 1
        assert_array_equal(with_progress[0].values, without_progress[0].values)
        assert_array_equal(with_progress[1], without_progress[1])
