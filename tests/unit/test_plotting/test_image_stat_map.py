"""Tests for the top-level plot_stat_map helper."""

from typing import Any

import matplotlib.colors as mcolors
import numpy as np
import pytest
import xarray as xr
from matplotlib import colormaps

from confusius.plotting import (
    ThresholdedColormap,
    plot_stat_map,
    plot_volume,
)
from confusius.xarray import create_voxeldata


def _axes(plotter):
    assert plotter.axes is not None
    return plotter.axes


def _signed_stat_map(template: xr.DataArray) -> xr.DataArray:
    """Return a stat map on `template`'s grid with known signed values.

    Values range linearly from -10 to 10 (exact endpoints), so the default `vmin`/
    `vmax` (the data's actual min/max) are deterministic.
    """
    values = np.linspace(-10.0, 10.0, template.size).reshape(template.shape)
    return template.copy(data=values).rename("t_stat")


def _nonneg_stat_map(template: xr.DataArray) -> xr.DataArray:
    """Return a stat map on `template`'s grid with non-negative values (e.g. R²)."""
    values = np.linspace(0.0, 10.0, template.size).reshape(template.shape)
    return template.copy(data=values).rename("r2")


def _create_deterministic_bg_and_stat_map() -> tuple[xr.DataArray, xr.DataArray]:
    """Deterministic (bg_volume, stat_map) pair for visual regression baselines."""
    rng = np.random.default_rng(42)
    shape = (4, 6, 8)
    bg_volume = create_voxeldata(
        rng.random(shape),
        dims=("k", "j", "i"),
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
        name="power_doppler",
    )
    stat_map = bg_volume.copy(
        data=np.linspace(-10.0, 10.0, np.prod(shape)).reshape(shape)
    ).rename("t_stat")
    return bg_volume, stat_map


class TestPlotStatMapVisualRegression:
    """Visual regression tests using pytest-mpl.

    These tests generate baseline images that can be used to detect visual
    regressions in the plotting code.

    To generate/update baselines:
        pytest --mpl-generate-path=tests/unit/test_plotting/baseline
    """

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_stat_map_default(self, matplotlib_pyplot):
        """Baseline test for default plot_stat_map appearance (gray bg + berlin overlay)."""
        bg_volume, stat_map = _create_deterministic_bg_and_stat_map()
        plotter = plot_stat_map(stat_map, bg_volume=bg_volume, slice_mode="z")
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_stat_map_threshold(self, matplotlib_pyplot):
        """Baseline test for thresholding subthreshold voxels transparent."""
        bg_volume, stat_map = _create_deterministic_bg_and_stat_map()
        plotter = plot_stat_map(
            stat_map,
            bg_volume=bg_volume,
            slice_mode="z",
            threshold=5.0,
            threshold_mode="lower",
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_stat_map_alpha_blend(self, matplotlib_pyplot):
        """Baseline test for blending the overlay with the background via alpha."""
        bg_volume, stat_map = _create_deterministic_bg_and_stat_map()
        plotter = plot_stat_map(
            stat_map, bg_volume=bg_volume, slice_mode="z", alpha=0.5
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_stat_map_non_diverging(self, matplotlib_pyplot):
        """Baseline test for a non-diverging statistic (auto-detected: sequential + viridis)."""
        bg_volume, stat_map = _create_deterministic_bg_and_stat_map()
        plotter = plot_stat_map(abs(stat_map), bg_volume=bg_volume, slice_mode="z")
        return plotter.figure


class TestPlotStatMap:
    """Tests for the layers, colormap, and color range plot_stat_map draws."""

    @pytest.mark.parametrize(("slice_mode", "voxel_dim"), [("z", "k"), ("y", "j")])
    def test_draws_stat_map_over_background_on_every_slice(
        self, sample_voxeldata_3d, matplotlib_pyplot, slice_mode, voxel_dim
    ):
        """Each slice along slice_mode shows the background under the stat map."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode=slice_mode
        )

        assert plotter.slice_mode == slice_mode
        rendered = [ax for ax in _axes(plotter).ravel() if ax.collections]
        assert len(rendered) == sample_voxeldata_3d.sizes[voxel_dim]
        for index, ax in enumerate(rendered):
            background, overlay = ax.collections
            np.testing.assert_array_equal(
                background.get_array().data,
                sample_voxeldata_3d.isel({voxel_dim: index}).values,
            )
            np.testing.assert_array_equal(
                overlay.get_array().data, stat_map.isel({voxel_dim: index}).values
            )

    def test_overlay_sets_no_explicit_alpha_by_default(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """The default sets no explicit alpha, letting the colormap's own alpha
        through (the default colormaps are opaque)."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z")
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.get_alpha() is None

    def test_explicit_alpha_blends_overlay_with_background(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """An explicit scalar alpha is set on the overlay layer."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z", alpha=0.5
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.get_alpha() == 0.5

    @pytest.mark.parametrize(
        ("bg_color", "expected"), [("black", "berlin"), ("white", "coolwarm")]
    )
    def test_default_diverging_cmap_follows_bg_color(
        self, sample_voxeldata_3d, matplotlib_pyplot, bg_color, expected
    ):
        """coolwarm's white midpoint vanishes on dark backgrounds; berlin's is black."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z", bg_color=bg_color
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.cmap.name.startswith(expected)

    def test_default_bounds_are_symmetric_min_max_for_signed_data(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Signed data defaults to a color range symmetric around zero."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z")
        norm = _axes(plotter).ravel()[0].collections[-1].norm
        assert norm.vmax == 10.0
        assert norm.vmin == -10.0

    def test_explicit_vmin_and_vmax_cap_the_symmetric_range(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Explicit symmetric bounds replace the data's own range."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z", vmin=-5.0, vmax=5.0
        )
        norm = _axes(plotter).ravel()[0].collections[-1].norm
        assert norm.vmax == 5.0
        assert norm.vmin == -5.0

    @pytest.mark.parametrize("bound", [{"vmax": 5.0}, {"vmin": -5.0}])
    def test_a_lone_bound_caps_the_symmetric_range(
        self, bound, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """A bound given on its own sets the symmetric range by itself, rather than
        losing to the data's own min/max on the side left out."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)  # min=-10, max=10
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z", **bound
        )
        norm = _axes(plotter).ravel()[0].collections[-1].norm
        assert norm.vmax == 5.0
        assert norm.vmin == -5.0

    def test_auto_range_uses_sequential_range_and_viridis_for_nonneg_data(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Non-negative data gets a zero-anchored range and a sequential colormap."""
        stat_map = _nonneg_stat_map(sample_voxeldata_3d)  # min=0, max=10
        plotter = plot_stat_map(stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z")
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.cmap.name.startswith("viridis")
        assert overlay.norm.vmin == 0.0
        assert overlay.norm.vmax == 10.0

    def test_auto_range_uses_sequential_range_and_viridis_r_for_nonpos_data(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Non-positive data gets a zero-anchored range and a reversed colormap."""
        stat_map = -_nonneg_stat_map(sample_voxeldata_3d)  # min=-10, max=0
        plotter = plot_stat_map(stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z")
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.cmap.name.startswith("viridis_r")
        assert overlay.norm.vmin == -10.0
        assert overlay.norm.vmax == 0.0

    def test_auto_range_false_disables_zero_anchoring(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """auto_range=False uses asymmetric bounds as given, on a diverging colormap."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map,
            bg_volume=sample_voxeldata_3d,
            slice_mode="z",
            vmin=-2.0,
            vmax=5.0,
            auto_range=False,
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.cmap.name.startswith("berlin")
        assert overlay.norm.vmin == -2.0
        assert overlay.norm.vmax == 5.0

    def test_explicit_cmap_is_used_as_is_regardless_of_sign(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """An explicit colormap overrides the sign-based default."""
        stat_map = _nonneg_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z", cmap="hot"
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.cmap.name.startswith("hot")

    def test_threshold_masks_overlay(self, sample_voxeldata_3d, matplotlib_pyplot):
        """A lower threshold masks the overlay voxels whose magnitude is below it."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map,
            bg_volume=sample_voxeldata_3d,
            slice_mode="z",
            threshold=9.0,
            threshold_mode="lower",
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        np.testing.assert_array_equal(
            overlay.get_array().mask, np.abs(stat_map.values[0]) < 9.0
        )

    def test_bg_kwargs_forwarded_to_background_layer(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """bg_kwargs set the background layer's colormap and color limits."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map,
            bg_volume=sample_voxeldata_3d,
            slice_mode="z",
            bg_kwargs={"cmap": "hot", "vmin": 0.0, "vmax": 1.0},
        )
        background = _axes(plotter).ravel()[0].collections[0]
        assert background.cmap.name.startswith("hot")
        assert background.norm.vmin == 0.0
        assert background.norm.vmax == 1.0

    def test_dataarray_alpha_validated_against_stat_map_not_bg_volume(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """alpha (a DataArray) only needs to match stat_map; bg_volume may differ."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        alpha = xr.ones_like(stat_map) * 0.5
        # bg_volume deliberately has a coarser, non-matching x grid.
        bg_volume = sample_voxeldata_3d.isel(i=slice(0, 4))

        plotter = plot_stat_map(
            stat_map, bg_volume=bg_volume, slice_mode="z", alpha=alpha
        )
        overlay = _axes(plotter).ravel()[0].collections[-1]
        assert overlay.get_alpha() == pytest.approx(0.5)

    def test_without_background_plots_stat_map_alone(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Without bg_volume, each panel holds only the stat map layer."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(stat_map, slice_mode="z")
        rendered = [ax for ax in _axes(plotter).ravel() if ax.collections]
        assert len(rendered) == stat_map.sizes["k"]
        assert all(len(ax.collections) == 1 for ax in rendered)
        norm = rendered[0].collections[0].norm
        assert norm.vmax == 10.0
        assert norm.vmin == -10.0


class TestVolumePlotterAddStatMap:
    """Tests for `VolumePlotter.add_stat_map`, the overlay-only counterpart of
    `plot_stat_map` used to add a stat map onto an already-built plotter."""

    def test_matches_plot_stat_map_style_and_data(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_stat_map(bg-plotter, stat_map) and plot_stat_map(stat_map,
        bg_volume=bg) resolve the same cmap/range/drawn data for equivalent
        inputs, and add_stat_map returns its plotter for chaining."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)

        via_plot_stat_map = plot_stat_map(
            stat_map, bg_volume=sample_voxeldata_3d, slice_mode="z"
        )
        bg_plotter = plot_volume(
            sample_voxeldata_3d, slice_mode="z", show_colorbar=False
        )
        via_add_stat_map = bg_plotter.add_stat_map(stat_map)

        assert via_add_stat_map is bg_plotter
        expected = _axes(via_plot_stat_map).ravel()[0].collections[-1]
        actual = _axes(via_add_stat_map).ravel()[0].collections[-1]
        assert actual.cmap.name == expected.cmap.name
        assert actual.norm.vmin == expected.norm.vmin
        assert actual.norm.vmax == expected.norm.vmax
        np.testing.assert_array_equal(
            actual.get_array().data, expected.get_array().data
        )


class TestStatMapAccessor:
    """Tests for the `data.fusi.plot.stat_map()` accessor wrapper."""

    @pytest.mark.parametrize("with_background", [True, False])
    def test_accessor_forwards_arguments_to_plot_stat_map(
        self, sample_voxeldata_3d, matplotlib_pyplot, with_background
    ):
        """The accessor draws the same layers as plot_stat_map with its arguments."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        kwargs: dict[str, Any] = {
            "bg_volume": sample_voxeldata_3d if with_background else None,
            "slice_mode": "y",
            "vmax": 4.0,
        }

        via_accessor = stat_map.fusi.plot.stat_map(**kwargs)
        via_function = plot_stat_map(stat_map, **kwargs)

        assert via_accessor.slice_mode == "y"
        for actual, expected in zip(
            _axes(via_accessor).ravel(), _axes(via_function).ravel(), strict=True
        ):
            assert len(actual.collections) == len(expected.collections)
            for drawn, reference in zip(
                actual.collections, expected.collections, strict=True
            ):
                np.testing.assert_array_equal(
                    drawn.get_array().data, reference.get_array().data
                )
                assert drawn.norm.vmax == reference.norm.vmax
        n_layers = 2 if with_background else 1
        assert len(_axes(via_accessor).ravel()[0].collections) == n_layers


class TestThresholdedColormap:
    """The gray-banded colormap add_stat_map draws with remembers how it was built."""

    def test_with_source_keeps_gray_band_and_swaps_colors(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """with_source keeps the threshold's gray band and takes the new colors."""
        stat_map = _signed_stat_map(sample_voxeldata_3d)
        plotter = plot_stat_map(
            stat_map,
            bg_volume=sample_voxeldata_3d,
            slice_mode="z",
            threshold=5.0,
            bg_color="white",
        )
        cmap = _axes(plotter).ravel()[0].collections[-1].cmap
        assert isinstance(cmap, ThresholdedColormap)
        assert cmap.source.name == "coolwarm"
        assert cmap.threshold == 5.0
        assert cmap.threshold_mode == "lower"

        rebuilt = cmap.with_source("berlin")

        assert rebuilt.name == "berlin_thresholded"
        assert rebuilt.threshold == 5.0
        gray = mcolors.to_rgba("gray")
        # The band covers |value| < 5 in both: the norm is inherited.
        assert cmap(cmap.norm(0.0)) == pytest.approx(gray)
        assert rebuilt(rebuilt.norm(0.0)) == pytest.approx(gray)
        # Outside the band the new source shows through.
        berlin = colormaps["berlin"]
        assert rebuilt(0.0) == pytest.approx(berlin(0.0))
        assert rebuilt(1.0) == pytest.approx(berlin(1.0))

    def test_without_threshold_matches_source(self, matplotlib_pyplot):
        """Without a threshold, the colormap reproduces its source colormap."""
        norm = mcolors.Normalize(-1.0, 1.0)
        cmap = ThresholdedColormap(colormaps["coolwarm"], norm)
        coolwarm = colormaps["coolwarm"]
        for value in (0.0, 0.25, 0.5, 0.75, 1.0):
            assert cmap(value) == pytest.approx(coolwarm(value))
        assert cmap.with_source("berlin")(0.5) == pytest.approx(
            colormaps["berlin"](0.5)
        )

    def test_upper_mode_without_threshold_matches_source(self, matplotlib_pyplot):
        """Upper mode without a threshold also reproduces its source colormap."""
        norm = mcolors.Normalize(-1.0, 1.0)
        cmap = ThresholdedColormap(colormaps["coolwarm"], norm, threshold_mode="upper")
        coolwarm = colormaps["coolwarm"]
        for value in (0.0, 0.5, 1.0):
            assert cmap(value) == pytest.approx(coolwarm(value))

    def test_rejects_norm_without_finite_bounds(self, matplotlib_pyplot):
        """A norm whose limits are unset cannot place the gray band."""
        with pytest.raises(ValueError, match="must be finite"):
            ThresholdedColormap(colormaps["coolwarm"], mcolors.Normalize())
