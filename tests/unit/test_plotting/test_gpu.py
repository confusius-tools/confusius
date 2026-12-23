"""Plotting accepts CuPy data and draws exactly what it draws from NumPy data."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from numpy.testing import assert_array_equal

from confusius.plotting import (
    plot_carpet,
    plot_composite,
    plot_contours,
    plot_stat_map,
    plot_volume,
)


def _render(figure) -> np.ndarray:
    """Draw a figure and return its pixels.

    Parameters
    ----------
    figure : matplotlib.figure.Figure
        Figure to draw.

    Returns
    -------
    (height, width, 4) numpy.ndarray
        RGBA pixels of the figure.
    """
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba()).copy()
    plt.close(figure)
    return pixels


@pytest.mark.parametrize(
    "plot",
    [
        pytest.param(lambda volume, labels: plot_volume(volume).figure, id="volume"),
        pytest.param(
            lambda volume, labels: plot_volume(volume, alpha=volume).figure,
            id="volume-alpha",
        ),
        pytest.param(
            lambda volume, labels: plot_stat_map(volume - volume.mean()).figure,
            id="stat_map",
        ),
        pytest.param(
            lambda volume, labels: plot_contours(labels).figure, id="contours"
        ),
        pytest.param(
            lambda volume, labels: plot_composite(volume, volume**2).figure,
            id="composite",
        ),
    ],
)
def test_volume_plots_match_cpu(
    sample_voxeldata_3d, sample_roi_labels, gpu_backend, plot
):
    """Volume plots of CuPy data draw the same pixels as of NumPy data."""
    expected = _render(plot(sample_voxeldata_3d, sample_roi_labels))

    result = _render(
        plot(
            gpu_backend.to_device(sample_voxeldata_3d),
            gpu_backend.to_device(sample_roi_labels),
        )
    )

    assert_array_equal(result, expected)


def test_carpet_matches_cpu(sample_voxeldata_3dt, gpu_backend):
    """Carpet plots of CuPy data draw the same pixels as of NumPy data."""
    expected = _render(plot_carpet(sample_voxeldata_3dt)[0])

    result = _render(plot_carpet(gpu_backend.to_device(sample_voxeldata_3dt))[0])

    assert_array_equal(result, expected)
