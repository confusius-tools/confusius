"""Unit tests for the napari-backed registration progress reporter."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
import SimpleITK as sitk
import xarray as xr

from confusius._napari._registration._progress import (
    NapariRegistrationProgressPlotterBridge,
    NapariRegistrationProgressReporter,
    NapariRegistrationProgressReporterBridge,
    make_napari_progress_factory,
)
from confusius.registration import RegistrationDiagnostics
from confusius.registration.volume import register_volume


@pytest.fixture
def fixed_array():
    """(16, 16) image holding a bright square, in NumPy axis order."""
    arr = np.zeros((16, 16), dtype=np.float32)
    arr[6:10, 6:10] = 1.0
    return arr


def _to_sitk(arr):
    """Convert a NumPy-ordered array to a unit-spacing SimpleITK image.

    Parameters
    ----------
    arr : numpy.ndarray
        Image in NumPy axis order.

    Returns
    -------
    SimpleITK.Image
        Image whose first physical axis is the array's first axis, the
        convention `register_volume` uses.
    """
    return sitk.GetImageFromArray(arr.T)


def _make_registration_method(initial_offset):
    """Return a minimally configured 2D translation registration.

    Parameters
    ----------
    initial_offset : tuple[float, float]
        Offset of the initial translation, in physical units.

    Returns
    -------
    SimpleITK.ImageRegistrationMethod
        Registration whose current transform is the initial translation.
    """
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsCorrelation()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsGradientDescent(learningRate=0.5, numberOfIterations=5)
    reg.SetInitialTransform(sitk.TranslationTransform(2, initial_offset), inPlace=True)
    return reg


@pytest.mark.parametrize("plot_metric", [True, False])
def test_update_emits_moving_image_resampled_with_current_transform(
    fixed_array, plot_metric
):
    """Each iteration emits the moving image seen through the current transform.

    The moving image is the fixed one shifted by one voxel along the first axis,
    and the current transform undoes that shift: the emitted image is the fixed
    one, except the last row, which maps outside the moving image and gets the
    fill value.
    """
    bridge = NapariRegistrationProgressPlotterBridge()
    iterated, metrics, finished = [], [], []
    bridge.iterated.connect(iterated.append)
    bridge.metric_updated.connect(metrics.append)
    bridge.finished.connect(lambda: finished.append(True))
    progress = make_napari_progress_factory(bridge)(
        _make_registration_method(initial_offset=(1.0, 0.0)),
        _to_sitk(fixed_array),
        _to_sitk(np.roll(fixed_array, 1, axis=0)),
        plot_metric=plot_metric,
        plot_composite=True,
        resample_kwargs={"interpolation": "linear", "fill_value": -1.0},
    )

    progress.update()
    progress.close()

    expected = fixed_array.copy()
    expected[-1] = -1.0
    (emitted,) = iterated
    npt.assert_array_equal(emitted, expected)
    assert len(metrics) == (1 if plot_metric else 0)
    assert finished == [True]


def test_register_volume_streams_every_iteration_to_the_bridge(
    singleton_registration_volume,
):
    """A real registration emits one preview and metric per optimizer iteration."""
    fixed = singleton_registration_volume
    moving = fixed.copy(data=np.roll(fixed.values, 1, axis=-1))
    bridge = NapariRegistrationProgressPlotterBridge()
    iterated, metrics, finished = [], [], []
    bridge.iterated.connect(iterated.append)
    bridge.metric_updated.connect(metrics.append)
    bridge.finished.connect(lambda: finished.append(True))

    result, _transform, diagnostics = register_volume(
        moving,
        fixed,
        transform_type="translation",
        show_progress=True,
        progress_plotter=make_napari_progress_factory(bridge),
        plot_metric=True,
        plot_composite=False,
    )

    assert diagnostics.n_iterations > 0
    assert len(iterated) == diagnostics.n_iterations
    npt.assert_array_equal(metrics, diagnostics.metric_values)
    assert all(preview.shape == fixed.shape for preview in iterated)
    assert result.shape == fixed.shape
    assert finished == [True]


def test_volumewise_reporter_counts_each_frame_once():
    """Progress counts distinct completed frames; every frame is forwarded."""
    bridge = NapariRegistrationProgressReporterBridge()
    reporter = NapariRegistrationProgressReporter(bridge, n_frames=3)
    progress, frames, finished = [], [], []
    bridge.frame_progress.connect(lambda done, total: progress.append((done, total)))
    bridge.frame_completed.connect(lambda index, array: frames.append((index, array)))
    bridge.finished.connect(lambda: finished.append(True))
    diagnostics = RegistrationDiagnostics(
        metric="correlation",
        metric_values=np.array([-1.0]),
        final_metric_value=-1.0,
        n_iterations=1,
        stop_condition="done",
        status="completed",
    )

    for index in (1, 2, 1):
        frame = xr.DataArray(np.full((2, 2), index, np.float32), dims=("j", "i"))
        reporter.frame_completed(index, frame, diagnostics)
    reporter.close()

    assert progress == [(1, 3), (2, 3), (2, 3)]
    assert [index for index, _ in frames] == [1, 2, 1]
    for index, array in frames:
        npt.assert_array_equal(array, np.full((2, 2), index))
    assert finished == [True]
