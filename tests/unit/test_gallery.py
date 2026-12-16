"""Tests for the gallery integration class in `tools/gallery.py`.

The gallery builder is the `zallery` package, tested in its own repository. What is left
to test here is the contract between the two: `ThresholdedColormap` has the shape that
zallery's colormap swap relies on.
"""

import matplotlib.colors as mcolors
import numpy as np
from matplotlib import colormaps

from confusius.plotting import ThresholdedColormap
from tools.gallery import Figures


def test_dark_page_rebuilds_thresholded_colormaps_on_their_source(matplotlib_pyplot):
    """A `ThresholdedColormap` keeps its threshold around the dark-page colormap."""
    fig, axes = matplotlib_pyplot.subplots(1, 3)
    banded = {
        name: ThresholdedColormap(
            colormaps[name], mcolors.Normalize(-1.0, 1.0), threshold=0.2
        )
        for name in ("coolwarm", "inferno_r", "viridis")
    }
    data = np.linspace(-1.0, 1.0, 12).reshape(3, 4)
    images = {
        name: ax.imshow(data, cmap=cmap, norm=cmap.norm)
        for ax, (name, cmap) in zip(axes, banded.items(), strict=True)
    }

    look = Figures().retheme(fig, "dark")
    assert look is not None
    with look:
        dark = {name: image.get_cmap() for name, image in images.items()}
        assert all(isinstance(cmap, ThresholdedColormap) for cmap in dark.values())
        # `coolwarm` is zallery's own pair, which the class must keep.
        assert {name: cmap.source.name for name, cmap in dark.items()} == {
            "coolwarm": "berlin",
            "inferno_r": "inferno",
            "viridis": "viridis",
        }
        assert dark["coolwarm"].threshold == 0.2

    assert all(images[name].get_cmap() is cmap for name, cmap in banded.items())
