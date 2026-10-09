"""Tests for image plotting functions.

These tests use real matplotlib with the Agg backend (non-interactive).
See conftest.py for the matplotlib_pyplot fixture setup.
"""

import warnings

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from voxeldata import assign_index

from confusius.plotting import (
    VolumePlotter,
    plot_carpet,
    plot_contours,
    plot_volume,
)
from confusius.xarray import create_voxeldata

_VOXEL_DIM_BY_WORLD_NAME = {"z": "k", "y": "j", "x": "i"}


def _world_coord_1d(da: xr.DataArray, name: str) -> np.ndarray:
    """Return a world coordinate's 1D values, reducing other axis-aligned dims."""
    coord = da.coords[name]
    dim = name if name in coord.dims else _VOXEL_DIM_BY_WORLD_NAME[name]
    if coord.dims == (dim,):
        return coord.values
    others = {d: 0 for d in coord.dims if d != dim}
    return coord.isel(others).values


def _rotated_affine(theta_deg: float) -> np.ndarray:
    """Unit-spacing voxel-to-world affine rotated about world z by `theta_deg`."""
    theta = np.deg2rad(theta_deg)
    affine = np.eye(4)
    affine[1:3, 1:3] = [
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta), np.cos(theta)],
    ]
    return affine


def _axes(plotter):
    assert plotter.axes is not None
    return plotter.axes


def _figure(plotter):
    assert plotter.figure is not None
    return plotter.figure


@pytest.fixture
def make_region_voxeldata(sample_voxeldata_3d):
    """Build region-stacked VoxelData on the shared plotting fixture grid."""

    def _make(regions=("a", "b"), values=None, *, name="r"):
        template = sample_voxeldata_3d.isel(k=[0]).expand_dims(region=list(regions))
        if values is None:
            values = np.zeros(tuple(template.sizes[dim] for dim in template.dims))
        return template.copy(data=np.asarray(values), deep=True).rename(name)

    return _make


class TestPlotVolume:
    """Tests for plot_volume function."""

    def test_invalid_slice_mode_raises(self, sample_voxeldata_3d):
        """plot_volume raises ValueError for a slice_mode not in data.dims."""
        with pytest.raises(ValueError, match="slice_mode"):
            plot_volume(sample_voxeldata_3d, slice_mode="t", slice_coords=[0.0])

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("bad_arg", ["vmin", "vmax"])
    def test_nonfinite_vmin_vmax_raises(
        self, sample_voxeldata_3d, matplotlib_pyplot, bad_arg, bad_value
    ):
        """plot_volume raises a clear ValueError for non-finite vmin/vmax.

        Regression test for #258: non-finite bounds used to produce an empty
        colormap color list and crash deep inside
        `matplotlib.colors.LinearSegmentedColormap.from_list` with an opaque
        `IndexError`.
        """
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        with pytest.raises(ValueError, match="finite"):
            plot_volume(
                sample_voxeldata_3d,
                slice_mode="z",
                slice_coords=[z_coord],
                **{bad_arg: bad_value},
            )

    def test_slice_mode_pose_draws_each_pose_at_its_own_world_position(
        self, matplotlib_pyplot
    ):
        """plot_volume draws one panel per pose, placed with that pose's own affine.

        Materializing the whole pose stack at once would place every panel at pose
        0's world position, and world-coordinate axis labels would be lost.
        """
        affine = np.stack([np.diag([0.2, 0.1, 0.05, 1.0])] * 3)
        affine[1, :3, 3] = [1.0, 10.0, 100.0]
        affine[2, :3, 3] = [2.0, 20.0, 200.0]
        data = create_voxeldata(
            np.arange(3 * 1 * 3 * 4, dtype=float).reshape(3, 1, 3, 4),
            dims=("pose", "k", "j", "i"),
            pose=[0, 1, 2],
            voxel_to_world=affine,
        )

        plotter = plot_volume(data.isel(k=0), slice_mode="pose", show_colorbar=False)

        axes = _axes(plotter).ravel()
        for pose, ax in enumerate(axes[:3]):
            npt.assert_array_equal(
                ax.collections[0].get_array().data, data.values[pose, 0]
            )
            assert ax.get_title() == f"pose = {pose}"
            assert ax.get_xlabel() == "x (mm)"
            assert ax.get_ylabel() == "y (mm)"
            # Cell edges lie half a voxel (0.025 in x, 0.05 in y) around the 4 x 3
            # grid starting at the pose's own origin; the y-axis is inverted.
            assert ax.get_xlim() == pytest.approx(
                (100.0 * pose - 0.025, 100.0 * pose + 0.175)
            )
            assert ax.get_ylim() == pytest.approx(
                (10.0 * pose + 0.25, 10.0 * pose - 0.05)
            )
        assert not axes[3].collections

    @pytest.mark.parametrize(
        ("selected", "xlabel", "ylabel"),
        [
            ("k", "x (mm)", "y (mm)"),
            ("j", "x (mm)", "z (mm)"),
            ("i", "y (mm)", "z (mm)"),
        ],
    )
    def test_slice_mode_pose_accepts_any_scalar_selected_voxel_dim(
        self, matplotlib_pyplot, selected, xlabel, ylabel
    ):
        """Pose panels plot whichever voxel dimension was selected with a scalar.

        The remaining voxel dimensions must each map to their own world axis.
        """
        affines = np.stack([np.diag([0.2, 0.1, 0.05, 1.0])] * 3)
        affines[:, 0, 3] = [0.0, 1.0, 2.0]
        data = create_voxeldata(
            np.random.default_rng(0).random((3, 2, 4, 5)),
            dims=("pose", "k", "j", "i"),
            voxel_to_world=affines,
        )

        plotter = plot_volume(
            data.isel({selected: 0}), slice_mode="pose", show_colorbar=False
        )

        ax = _axes(plotter).ravel()[0]
        assert ax.get_xlabel() == xlabel
        assert ax.get_ylabel() == ylabel

    def test_spatial_slice_mode_squeezes_singleton_pose_dependent_affine(
        self, matplotlib_pyplot
    ):
        """A single-pose `pose` dim with a stacked affine is squeezed, not rejected.

        Stacking poses always produces a per-pose `(npose, 4, 4)` affine, even for a
        single pose, where there is no ambiguity to resolve for spatial slicing.
        """
        affine = np.diag([0.2, 0.1, 0.05, 1.0])[np.newaxis]
        data = create_voxeldata(
            np.arange(2 * 3 * 4, dtype=float).reshape(1, 2, 3, 4),
            dims=("pose", "k", "j", "i"),
            pose=[0],
            voxel_to_world=affine,
        )

        plotter = plot_volume(data, slice_mode="z", show_colorbar=False)

        axes = _axes(plotter).ravel()
        assert len(axes) == 2
        for k, ax in enumerate(axes):
            npt.assert_array_equal(
                ax.collections[0].get_array().data, data.values[0, k]
            )

    def test_non_spatial_display_axis_is_labelled_without_units(
        self, matplotlib_pyplot
    ):
        """A non-world display axis is labelled plainly and keeps its own spacing.

        The `channel` axis has no world units, so it must not be labelled "(mm)"
        just because the array carries voxel-to-world geometry. Its cell edges are
        the midpoints between its (non-uniform) coordinates, extended by half a
        step at both ends.
        """
        data = (
            create_voxeldata(
                np.arange(3 * 1 * 6 * 8, dtype=float).reshape(3, 1, 6, 8),
                dims=("channel", "k", "j", "i"),
                extra_coords={"channel": [0.0, 1.0, 3.0]},
                spacing=(0.2, 0.1, 0.05),
                origin=(0.0, 0.0, 0.0),
            )
            .isel(k=0, i=0)
            .expand_dims(region=["r0"])
        )

        plotter = plot_volume(
            data, slice_mode="region", slice_coords=["r0"], show_colorbar=False
        )

        ax = _axes(plotter)[0, 0]
        assert ax.get_xlabel() == "y (mm)"
        assert ax.get_ylabel() == "channel"
        edges = ax.collections[0].get_coordinates()
        npt.assert_allclose(edges[:, 0, 1], [-0.5, 0.5, 2.0, 4.0])
        npt.assert_allclose(edges[0, :, 0], -0.05 + 0.1 * np.arange(7))

    def test_non_3d_data_raises(self, sample_voxeldata_3dt):
        """plot_volume raises ValueError for 4D data with no unitary dimensions."""
        data = sample_voxeldata_3dt
        with pytest.raises(ValueError, match="3D"):
            plot_volume(data, slice_mode="z")

    def test_complex_data_converted_to_magnitude(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """plot_volume converts complex-valued data to magnitude before plotting."""
        complex_data = sample_voxeldata_3d * (3 + 4j)
        z_coord = _world_coord_1d(complex_data, "z")[0]
        with pytest.warns(UserWarning, match="Complex-valued data"):
            plotter = plot_volume(complex_data, slice_mode="z", slice_coords=[z_coord])

        plotted_values = _axes(plotter)[0, 0].collections[0].get_array().data
        npt.assert_allclose(plotted_values, 5.0 * sample_voxeldata_3d.values[0])

    @pytest.mark.parametrize("threshold_mode", ["lower", "upper"])
    def test_threshold_masks_correctly(
        self, sample_voxeldata_3d, matplotlib_pyplot, threshold_mode
    ):
        """plot_volume masks data correctly based on threshold_mode.

        For 'lower': masks |data| < threshold.
        For 'upper': masks |data| > threshold.
        """
        threshold = 0.5
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            threshold=threshold,
            threshold_mode=threshold_mode,
        )

        ax = _axes(plotter)[0, 0]
        plotted_data = ax.collections[0].get_array()
        original_slice = sample_voxeldata_3d.sel(z=z_coord, method="nearest").values

        abs_data = np.abs(original_slice)
        if threshold_mode == "lower":
            expected_mask = abs_data < threshold
        else:
            expected_mask = abs_data > threshold

        np.testing.assert_array_equal(plotted_data.mask, expected_mask)

    def test_threshold_gray_band_applied_with_attrs_norm(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Gray band is present in the cmap even when norm comes from data.attrs."""
        from matplotlib.colors import Normalize

        data = sample_voxeldata_3d.copy()
        data.attrs["norm"] = Normalize(vmin=-2.0, vmax=2.0)
        z_coord = _world_coord_1d(data, "z")[0]
        plotter = plot_volume(
            data, slice_mode="z", slice_coords=[z_coord], threshold=0.5
        )
        # norm(0) = 0.5, which is inside [-0.5, 0.5] — must map to gray.
        r, g, b, _ = _axes(plotter)[0, 0].collections[0].cmap(0.5)
        assert r == pytest.approx(g, abs=1e-2)
        assert g == pytest.approx(b, abs=1e-2)

    def test_threshold_gray_band_uses_norm_not_linear_arithmetic(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Gray-band boundaries are placed at norm(±threshold), not linearly."""
        from matplotlib.colors import TwoSlopeNorm

        # norm(1.0) ≈ 0.667; linear formula gives 0.5 — check position 0.55 is gray.
        norm = TwoSlopeNorm(vcenter=0.0, vmin=-1.0, vmax=3.0)
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            norm=norm,
            threshold=1.0,
            threshold_mode="lower",
            show_colorbar=False,
        )
        # Position 0.55 is between the wrong linear boundary (0.5) and the correct
        # norm boundary (≈0.667), so it must map to gray.
        r, g, b, _ = _axes(plotter)[0, 0].collections[0].cmap(0.55)
        assert r == pytest.approx(g, abs=1e-2)
        assert g == pytest.approx(b, abs=1e-2)

    def test_explicit_vmin_vmax_set_color_limits(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """plot_volume passes explicit vmin and vmax to pcolormesh."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            vmin=-3.0,
            vmax=3.0,
        )

        collection = _axes(plotter)[0, 0].collections[0]
        assert collection.norm.vmin == pytest.approx(-3.0)
        assert collection.norm.vmax == pytest.approx(3.0)

    def test_default_alpha_preserves_cmap_alpha(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Default alpha (None) lets a colormap's own alpha channel through."""
        from matplotlib.colors import ListedColormap

        # Semi-transparent colormap; the old alpha=1.0 default would erase it.
        cmap = ListedColormap([(1.0, 0.0, 0.0, 0.3), (0.0, 0.0, 1.0, 0.7)])
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            cmap=cmap,
            show_colorbar=False,
        )

        quadmesh = _axes(plotter)[0, 0].collections[0]
        quadmesh.update_scalarmappable()
        alphas = np.unique(quadmesh.get_facecolor()[:, 3])
        assert alphas.size > 0
        assert np.all(np.isclose(alphas[:, None], [0.3, 0.7]).any(axis=1))

    @pytest.mark.parametrize(
        ("kwargs", "n_colorbars"), [({}, 1), ({"show_colorbar": False}, 0)]
    )
    def test_show_colorbar_controls_colorbar_axes(
        self, sample_voxeldata_3d, matplotlib_pyplot, kwargs, n_colorbars
    ):
        """plot_volume adds one colorbar axes by default, none when disabled."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d, slice_mode="z", slice_coords=[z_coord], **kwargs
        )

        plot_axes = set(_axes(plotter).ravel())
        extra_axes = [ax for ax in _figure(plotter).axes if ax not in plot_axes]
        assert len(extra_axes) == n_colorbars

    def test_cbar_label_is_set(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume sets the colorbar label when cbar_label is provided."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            cbar_label="Power (dB)",
        )

        plot_axes = set(_axes(plotter).ravel())
        extra_axes = [ax for ax in _figure(plotter).axes if ax not in plot_axes]
        assert len(extra_axes) == 1
        assert extra_axes[0].get_ylabel() == "Power (dB)"

    def test_fontsize_scales_volume_text_elements(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """plot_volume scales title, label, tick, and colorbar text from fontsize."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            fontsize=20,
            cbar_label="Power (dB)",
        )

        ax = _axes(plotter)[0, 0]
        assert ax.title.get_fontsize() == pytest.approx(20)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(18)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(18)
        assert ax.get_xticklabels()[0].get_fontsize() == pytest.approx(17)

        plot_axes = set(_axes(plotter).ravel())
        cbar_axes = [ax for ax in _figure(plotter).axes if ax not in plot_axes]
        assert len(cbar_axes) == 1
        assert cbar_axes[0].yaxis.label.get_fontsize() == pytest.approx(18)
        assert cbar_axes[0].get_yticklabels()[0].get_fontsize() == pytest.approx(17)

    def test_existing_axes_used(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume uses provided axes without creating new ones."""
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 1, squeeze=False)
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]

        plotter = plot_volume(
            sample_voxeldata_3d, slice_mode="z", slice_coords=[z_coord], axes=axes
        )

        assert plotter.axes is axes
        assert plotter.figure is fig
        assert len(axes[0, 0].collections) == 1

    def test_single_axes_object_accepted(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume accepts a bare Axes object, not only an ndarray of Axes.

        Regression test for issue #66: previously raised
        AttributeError: 'Axes' object has no attribute 'flat'.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]

        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            axes=ax,
            show_colorbar=False,
        )

        assert plotter.figure is fig
        assert len(ax.collections) == 1

    def test_invalid_axes_array_raises(self, matplotlib_pyplot):
        """VolumePlotter raises TypeError when an axes array contains non-Axes."""
        with pytest.raises(TypeError, match="matplotlib.axes.Axes"):
            VolumePlotter(slice_mode="z", axes=np.array([[object()]]))

    def test_axes_count_mismatch_raises(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume raises ValueError when axes count doesn't match slices."""
        import matplotlib.pyplot as plt

        _fig, axes = plt.subplots(1, 1, squeeze=False)
        z_coords = _world_coord_1d(sample_voxeldata_3d, "z")[:3].tolist()

        with pytest.raises(ValueError, match="must match number of axes"):
            plot_volume(
                sample_voxeldata_3d, slice_mode="z", slice_coords=z_coords, axes=axes
            )

    def test_unused_axes_hidden(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume hides axes beyond the number of slices."""
        z_coords = _world_coord_1d(sample_voxeldata_3d, "z")[:2].tolist()
        plotter = plot_volume(
            sample_voxeldata_3d, slice_mode="z", slice_coords=z_coords, nrows=2, ncols=2
        )

        visible = [ax.get_visible() for ax in _axes(plotter).ravel()]
        assert visible == [True, True, False, False]

    def test_axis_limits_match_data_edges(self, sample_voxeldata_3d, matplotlib_pyplot):
        """Axes limits exactly equal data edges — no matplotlib auto-margin."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d, slice_mode="z", slice_coords=[z_coord]
        )
        ax = _axes(plotter)[0, 0]

        x_centers = _world_coord_1d(sample_voxeldata_3d, "x").astype(float)
        y_centers = _world_coord_1d(sample_voxeldata_3d, "y").astype(float)
        dx = x_centers[1] - x_centers[0]
        dy = y_centers[1] - y_centers[0]

        assert ax.get_xlabel() == "x (mm)"
        assert ax.get_ylabel() == "y (mm)"
        assert ax.get_xlim() == pytest.approx(
            (x_centers[0] - dx / 2, x_centers[-1] + dx / 2)
        )
        # Upper origin: ylim is (y_max_edge, y_min_edge).
        assert ax.get_ylim() == pytest.approx(
            (y_centers[-1] + dy / 2, y_centers[0] - dy / 2)
        )

    def test_yincrease_true_places_origin_at_bottom(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """plot_volume with yincrease=True places y-origin at bottom."""
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            yincrease=True,
            show_colorbar=False,
        )
        ax = _axes(plotter)[0, 0]
        y_centers = _world_coord_1d(sample_voxeldata_3d, "y").astype(float)
        dy = y_centers[1] - y_centers[0]
        assert ax.get_ylim() == pytest.approx(
            (y_centers[0] - dy / 2, y_centers[-1] + dy / 2)
        )

    def test_existing_figure_used(self, sample_voxeldata_3d, matplotlib_pyplot):
        """plot_volume uses the provided figure to create new axes inside it."""
        import matplotlib.pyplot as plt

        fig = plt.figure()
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[z_coord],
            figure=fig,
            show_colorbar=False,
        )
        assert plotter.figure is fig
        assert fig.axes == list(_axes(plotter).ravel())
        assert len(fig.axes[0].collections) == 1

    def test_4d_with_unitary_dim_squeezed(
        self, sample_voxeldata_3dt, matplotlib_pyplot
    ):
        """plot_volume squeezes unitary dimensions except slice_mode."""
        data_4d = sample_voxeldata_3dt.isel(time=[0])
        z_coord = _world_coord_1d(data_4d, "z")[0]
        plotter = plot_volume(
            data_4d, slice_mode="z", slice_coords=[z_coord], show_colorbar=False
        )
        npt.assert_array_equal(
            _axes(plotter)[0, 0].collections[0].get_array().data,
            sample_voxeldata_3dt.values[0, 0],
        )

    def test_bool_dtype_is_plotted_on_unit_color_range(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """plot_volume draws boolean data with color limits spanning 0 to 1.

        The default color limits come from percentiles, which NumPy cannot compute
        on boolean arrays.
        """
        bool_data = sample_voxeldata_3d > sample_voxeldata_3d.mean()
        z_coord = _world_coord_1d(sample_voxeldata_3d, "z")[0]
        plotter = plot_volume(
            bool_data, slice_mode="z", slice_coords=[z_coord], show_colorbar=False
        )

        mesh = _axes(plotter)[0, 0].collections[0]
        npt.assert_array_equal(mesh.get_array().data, bool_data.values[0])
        assert (mesh.norm.vmin, mesh.norm.vmax) == (0.0, 1.0)

    @pytest.mark.parametrize("k_selection", [[1], 1], ids=["size_one_dim", "scalar"])
    def test_single_slice_along_slice_mode_is_plotted(
        self, sample_voxeldata_3d, matplotlib_pyplot, k_selection
    ):
        """plot_volume plots one panel for a size-1 or scalar-selected slice axis.

        Selecting a single index (`isel(k=1)`) reduces `k` to a scalar coordinate;
        it must plot like the size-1 dimension from `isel(k=[1])` (issue #295).
        """
        plotter = plot_volume(
            sample_voxeldata_3d.isel(k=k_selection),
            slice_mode="z",
            show_colorbar=False,
        )

        assert _axes(plotter).shape == (1, 1)
        ax = _axes(plotter)[0, 0]
        assert ax.get_title() == "z = 1.2 mm"
        npt.assert_array_equal(
            ax.collections[0].get_array().data, sample_voxeldata_3d.values[1]
        )

    def test_default_slice_mode_uses_singleton_world_dim_for_planar_data(
        self, planar_voxeldata, matplotlib_pyplot
    ):
        """plot_volume defaults to the plane-normal world axis for 2D scans."""
        plotter = plot_volume(planar_voxeldata, show_colorbar=False)

        assert plotter.slice_mode == "x"
        assert _axes(plotter).shape == (1, 1)
        ax = _axes(plotter)[0, 0]
        assert ax.get_title() == "x = -2.7 mm"
        assert (ax.get_xlabel(), ax.get_ylabel()) == ("y (mm)", "z (mm)")
        # World z decreases along `i` and the display rows are sorted by z.
        npt.assert_allclose(
            ax.collections[0].get_array().data,
            planar_voxeldata.values[0, :, ::-1].T,
            atol=1e-12,
        )

    def test_spatial_slice_mode_can_plot_singleton_display_axis(
        self, planar_voxeldata, matplotlib_pyplot
    ):
        """Explicit in-plane slicing of 2D scans plots line-strip panels."""
        plotter = plot_volume(
            planar_voxeldata,
            slice_mode="z",
            slice_coords=[float(planar_voxeldata.coords["z"].min())],
            show_colorbar=False,
        )

        assert _axes(plotter).shape == (1, 1)
        ax = _axes(plotter)[0, 0]
        # The lowest z is the last `i` column; the singleton x-axis gets a unit-wide
        # cell centred on its only coordinate.
        npt.assert_allclose(
            ax.collections[0].get_array().data, planar_voxeldata.values[0, :, 4:]
        )
        assert ax.get_xlim() == pytest.approx((-3.2, -2.2))
        assert ax.get_ylim() == pytest.approx((65.35, 64.95))

    def test_non_monotonic_voxel_coords_are_rejected(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """VolumePlotter rejects inputs outside the VoxelData model."""
        data = sample_voxeldata_3d.copy().isel(j=[2, 0, 1], i=[3, 1, 2, 0])

        with pytest.raises(ValueError, match="must be strictly monotonic"):
            plot_volume(data, slice_mode="z", show_colorbar=False)

    def test_sheared_volume_is_resampled_onto_axis_aligned_world_grid(
        self, matplotlib_pyplot
    ):
        """World z-slicing resamples sheared data onto a rectilinear world grid.

        The affine shears world z along `j`: `z = 10 + 0.4 k + 0.1 j`, `y = 20 +
        0.3 j` and `x = 30 + 0.25 i`. Each display axis keeps its own spacing, the
        slice axis covers the whole z extent in 0.4 steps, and the values are
        interpolated linearly along `k`.
        """
        data = create_voxeldata(
            np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4),
            dims=("k", "j", "i"),
            voxel_to_world=np.array(
                [
                    [0.4, 0.1, 0.0, 10.0],
                    [0.0, 0.3, 0.0, 20.0],
                    [0.0, 0.0, 0.25, 30.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        )

        plotter = plot_volume(data, slice_mode="z", show_colorbar=False)

        panels = [ax for ax in _axes(plotter).ravel() if ax.collections]
        assert [ax.get_title() for ax in panels] == [
            "z = 10 mm",
            "z = 10.4 mm",
            "z = 10.8 mm",
        ]
        ax = panels[1]
        assert ax.get_xlabel() == "x (mm)"
        assert ax.get_ylabel() == "y (mm)"
        edges = ax.collections[0].get_coordinates()
        npt.assert_allclose(
            edges[..., 0], np.tile(29.875 + 0.25 * np.arange(5), (4, 1))
        )
        npt.assert_allclose(
            edges[..., 1], np.tile(19.85 + 0.3 * np.arange(4), (5, 1)).T
        )
        # At z = 10.4, row `j` samples k = 1 - j / 4: k = 1, 0.75 and 0.5.
        npt.assert_allclose(
            ax.collections[0].get_array().data,
            [[12, 13, 14, 15], [13, 14, 15, 16], [14, 15, 16, 17]],
        )


class TestVolumePlotterAddVolume:
    """Tests for VolumePlotter.add_volume method."""

    def test_overlay_lands_on_correct_axes(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_volume overlays only on axes whose coordinates match."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)

        subset = sample_voxeldata_3d.sel(
            z=_world_coord_1d(sample_voxeldata_3d, "z")[:2]
        )
        plotter.add_volume(subset, cmap="hot", alpha=0.5, show_colorbar=False)

        axes_flat = _axes(plotter).ravel()
        assert [len(ax.collections) for ax in axes_flat] == [2, 2, 1, 1]
        for index, ax in enumerate(axes_flat[:2]):
            npt.assert_array_equal(
                ax.collections[1].get_array().data, sample_voxeldata_3d.values[index]
            )

    def test_add_volume_warns_on_missing_coords(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_volume warns when some coordinates don't match."""
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[_world_coord_1d(sample_voxeldata_3d, "z")[2]],
        )

        z_vals = _world_coord_1d(sample_voxeldata_3d, "z")
        with pytest.warns(UserWarning, match="Could not find matching axes"):
            plotter.add_volume(
                sample_voxeldata_3d.sel(z=z_vals[[0, 1, 3]], method="nearest"),
                cmap="viridis",
            )

    def test_far_off_slice_coord_warns_and_skips_instead_of_mislabeling(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """A `slice_coords` value far from any real data warns and is skipped.

        Regression: `_extract_slices`'s nearest-neighbour `.sel` had no distance
        limit, so requesting a coordinate nowhere near any real slice (e.g. `z=0`
        against a single-slice volume whose real z is `1.0`) silently returned
        that one slice, mislabeled with whatever coordinate was requested.
        """
        single_slice = sample_voxeldata_3d.isel(k=[0])
        real_z = _world_coord_1d(single_slice, "z")[0]
        far_off_z = real_z - 10.0

        with pytest.warns(UserWarning, match="No slice found"):
            plotter = plot_volume(
                single_slice,
                slice_mode="z",
                slice_coords=[far_off_z],
                show_colorbar=False,
            )
        assert plotter.axes is None

    def test_non_spatial_slice_mode_never_nearest_matches(self, matplotlib_pyplot):
        """A non-spatial `slice_mode` (e.g. `pose`) never nearest-matches.

        Regression: numeric non-spatial coordinates (e.g. an integer `pose` id)
        were matched by nearest-neighbour like spatial ones, so requesting pose 2
        when only poses 0/1 exist silently returned pose 1's data mislabeled as
        pose 2 -- nearness has no physical meaning for a discrete facet.
        """
        data = create_voxeldata(
            np.random.default_rng(0).random((2, 1, 6, 8)),
            dims=("pose", "k", "j", "i"),
            pose=[0, 1],
            voxel_to_world=np.broadcast_to(
                np.diag([0.2, 0.1, 0.05, 1.0]), (2, 4, 4)
            ).copy(),
        )

        with pytest.warns(UserWarning, match="No slice found"):
            plotter = plot_volume(
                data.isel(k=0),
                slice_mode="pose",
                slice_coords=[2],
                show_colorbar=False,
            )
        assert plotter.axes is None

    def test_axis_aligned_volumes_with_different_spacing_overlay_without_warning(
        self, matplotlib_pyplot
    ):
        """Two axis-aligned volumes at different native z spacing still overlay.

        Regression: cross-volume matching used a fixed `1e-6` tolerance meant only
        for floating-point noise, so two axis-aligned volumes with genuinely
        different (but comparable, physically overlapping) native z resolutions
        produced spurious "Could not find matching axes" warnings even though
        their slice positions were physically close.
        """
        # z positions: coarse = 0.0, 0.2, 0.4; fine = 0.0, 0.18, 0.36 -- each fine
        # position is within half of fine's own spacing (0.09) of the coarse
        # position it should overlay onto.
        coarse = create_voxeldata(
            np.random.default_rng(0).random((3, 6, 8)),
            dims=("k", "j", "i"),
            spacing=(0.2, 0.1, 0.05),
            origin=(0.0, 0.0, 0.0),
        )
        fine = create_voxeldata(
            np.random.default_rng(1).random((3, 6, 8)),
            dims=("k", "j", "i"),
            spacing=(0.18, 0.1, 0.05),
            origin=(0.0, 0.0, 0.0),
        )

        plotter = plot_volume(coarse, slice_mode="z", show_colorbar=False)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            plotter.add_volume(fine, cmap="viridis", show_colorbar=False)

        axes_flat = _axes(plotter).ravel()
        # 3 panels x 2 collections (coarse + fine overlay) each; the 2x2 grid
        # auto-sized for 3 panels leaves one unused axis with no collections.
        assert sum(len(ax.collections) for ax in axes_flat) == 6

    def test_world_slice_mode_projects_differently_rotated_volumes_consistently(
        self, matplotlib_pyplot
    ):
        """World display resamples onto the global frame, not a per-volume one.

        Two volumes sharing the same slice axis (z) but with different in-plane
        rotations must land at their own true, differing world positions when
        both are displayed with slice_mode="z" -- not at identical display
        coordinates, which is what a per-volume-derived basis would silently
        produce, hiding the rotation.
        """
        straight = create_voxeldata(
            np.arange(3 * 5 * 5.0).reshape(3, 5, 5),
            dims=("k", "j", "i"),
            voxel_to_world=np.diag([0.4, 1.0, 1.0, 1.0]),
        )
        theta = np.deg2rad(45)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        rotated_affine = np.eye(4)
        rotated_affine[0, 0] = 0.4
        rotated_affine[1:3, 1:3] = rotation
        rotated = create_voxeldata(
            np.arange(3 * 5 * 5.0).reshape(3, 5, 5),
            dims=("k", "j", "i"),
            voxel_to_world=rotated_affine,
        )

        plotter_straight = VolumePlotter(slice_mode="z").add_volume(
            straight,
            match_coordinates=False,
            show_colorbar=False,
            slice_coords=[0.4],
        )
        plotter_rotated = VolumePlotter(slice_mode="z").add_volume(
            rotated,
            match_coordinates=False,
            show_colorbar=False,
            slice_coords=[0.4],
        )

        ax_straight = _axes(plotter_straight)[0, 0]
        ax_rotated = _axes(plotter_rotated)[0, 0]
        # A per-volume-local basis would draw both on the same upright 5 x 5 grid.
        # In the global frame, the rotated grid spans x in [0, 4 sqrt(2)] and y in
        # [-2 sqrt(2), 2 sqrt(2)], covered by 7 unit cells per axis from its lower
        # corner; the cells stay rectangular.
        assert ax_straight.get_xlim() == pytest.approx((-0.5, 4.5))
        assert ax_straight.get_ylim() == pytest.approx((4.5, -0.5))
        y_min = -2 * np.sqrt(2)
        assert ax_rotated.get_xlim() == pytest.approx((-0.5, 6.5))
        assert ax_rotated.get_ylim() == pytest.approx((y_min + 6.5, y_min - 0.5))
        edges = ax_rotated.collections[0].get_coordinates()
        npt.assert_allclose(edges[..., 0], np.tile(np.arange(8) - 0.5, (8, 1)))
        npt.assert_allclose(
            edges[..., 1], np.tile(y_min + np.arange(8) - 0.5, (8, 1)).T
        )
        assert ax_rotated.get_xlabel() == "x (mm)"
        assert ax_rotated.get_ylabel() == "y (mm)"

    @pytest.mark.parametrize(
        ("k", "affine", "message"),
        [
            (
                [0, 1, 3],
                [
                    [0.4, 0, 0.1, 10],
                    [0.1, 0.3, 0, 20],
                    [0, 0.05, 0.25, 30],
                    [0, 0, 0, 1],
                ],
                "voxel dimension 'k' has no well-defined spacing",
            ),
            (
                [0, 1],
                [[0.4, 0.1, 0, 10], [0.2, 0.3, 0, 20], [0, 0, 0, 30], [0, 0, 0, 1]],
                "singular along this axis",
            ),
        ],
        ids=["irregular_k", "singular_x"],
    )
    def test_oblique_data_that_cannot_be_resampled_raises(
        self, matplotlib_pyplot, k, affine, message
    ):
        """Oblique data without a regular, non-singular grid gets a clear error."""
        data = assign_index(
            xr.DataArray(
                np.zeros((len(k), 3, 4)),
                dims=["k", "j", "i"],
                coords={"k": k, "j": [0, 1, 2], "i": [0, 1, 2, 3]},
            ),
            np.array(affine, dtype=float),
        )

        with pytest.raises(ValueError, match=message):
            plot_volume(data, slice_mode="z")

    def test_axis_aligned_data_with_irregular_slices_plots_without_resampling(
        self, matplotlib_pyplot
    ):
        """Irregular slice positions are fine when nothing needs resampling."""
        data = assign_index(
            xr.DataArray(
                np.arange(3 * 3 * 4.0).reshape(3, 3, 4),
                dims=["k", "j", "i"],
                coords={"k": [0, 1, 3], "j": [0, 1, 2], "i": [0, 1, 2, 3]},
            ),
            np.diag([0.4, 0.3, 0.25, 1.0]),
        )

        plotter = plot_volume(data, slice_mode="z", show_colorbar=False)

        titles = [ax.get_title() for ax in _axes(plotter).flat if ax.get_title()]
        assert titles == ["z = 0 mm", "z = 0.4 mm", "z = 1.2 mm"]

    def test_world_slice_mode_default_slice_coords_handles_single_native_slice(
        self, matplotlib_pyplot
    ):
        """Default slice_coords works for an oblique single-k-slice overlay volume.

        A spatial `slice_mode` overlay volume that starts as a single native slice
        (`k` size 1, e.g. a single-plane fUSI recording) gets resampled onto the
        first volume's shared slice-axis grid, landing on several `z` positions --
        the default `slice_coords is None` path must list that resampled `z`
        coordinate's actual values, not the pre-resample single native position.
        """
        fixed = create_voxeldata(
            np.arange(5 * 10 * 10.0).reshape(5, 10, 10),
            dims=("k", "j", "i"),
            voxel_to_world=np.diag([0.4, 0.1, 0.1, 1.0]),
        )
        theta = np.deg2rad(10)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        moving_affine = np.eye(4)
        moving_affine[0, 0] = 0.4
        moving_affine[1:3, 1:3] = rotation
        moving = create_voxeldata(
            np.arange(1 * 10 * 10.0).reshape(1, 10, 10),
            dims=("k", "j", "i"),
            voxel_to_world=moving_affine,
        )

        plotter = fixed.fusi.plot.volume(show_colorbar=False)
        plotter.add_volume(moving, cmap="viridis", alpha=0.5, show_colorbar=False)

        # `moving`'s single native slice gets resampled onto `fixed`'s entire
        # shared slice-axis grid, so every one of `fixed`'s panels gets an overlay
        # (filled with `resample_fill_value` outside `moving`'s own field of view)
        # -- the point here is that this doesn't crash, not the exact overlay
        # extent.
        n_with_overlay = sum(len(ax.collections) == 2 for ax in plotter.axes.ravel())
        assert n_with_overlay == fixed.sizes["k"]

    def test_world_slice_mode_single_native_slice_on_both_sides(
        self, matplotlib_pyplot
    ):
        """Two single-k-slice oblique volumes overlay correctly (both k=1).

        Regression: a genuinely size-1 `self.slice_mode` dim (a single-plane fUSI
        recording, or a volume resampled onto another single-plane volume's
        size-1 SliceAxisGrid) must survive `_prepare_slice_inputs`'s squeeze step
        rather than being dropped as if incidental, which would leave only 2 real
        dims and raise "Data must be 3D".
        """
        fixed = create_voxeldata(
            np.arange(1 * 10 * 10.0).reshape(1, 10, 10),
            dims=("k", "j", "i"),
            voxel_to_world=np.diag([0.4, 0.1, 0.1, 1.0]),
        )
        theta = np.deg2rad(10)
        rotation = np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        moving_affine = np.eye(4)
        moving_affine[0, 0] = 0.4
        moving_affine[1:3, 1:3] = rotation
        moving = create_voxeldata(
            np.arange(1 * 10 * 10.0).reshape(1, 10, 10),
            dims=("k", "j", "i"),
            voxel_to_world=moving_affine,
        )

        plotter = fixed.fusi.plot.volume(show_colorbar=False)
        plotter.add_volume(moving, cmap="viridis", alpha=0.5, show_colorbar=False)

        assert plotter.axes.size == 1
        assert len(plotter.axes[0, 0].collections) == 2

    def test_voxel_to_world_world_overlay_reuses_first_display_grid(
        self, matplotlib_pyplot
    ):
        """An oblique overlay is sliced at the first volume's world positions."""
        base = create_voxeldata(
            np.zeros((4, 10, 10)),
            dims=("k", "j", "i"),
            voxel_to_world=np.diag([0.4, 0.1, 0.1, 1.0]),
        )
        # Rotated in-plane and shifted half a slice along z, with one constant value
        # per native plane: on `base`'s z grid each panel falls midway between two
        # planes, so linear interpolation gives their mean.
        theta = np.deg2rad(10)
        overlay_affine = np.diag([0.4, 1.0, 1.0, 1.0])
        overlay_affine[1:3, 1:3] = 0.1 * np.array(
            [[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]]
        )
        overlay_affine[0, 3] = 0.2
        overlay = create_voxeldata(
            np.broadcast_to(10.0 * np.arange(1, 5)[:, None, None], (4, 10, 10)).copy(),
            dims=("k", "j", "i"),
            voxel_to_world=overlay_affine,
        )

        plotter = plot_volume(
            base, slice_mode="z", slice_coords=[0.4, 0.8], show_colorbar=False
        )
        plotter.add_volume(overlay, slice_coords=[0.4, 0.8], show_colorbar=False)

        overlay_maxima = [
            ax.collections[1].get_array().max() for ax in _axes(plotter).ravel()
        ]
        npt.assert_allclose(overlay_maxima, [15.0, 25.0])

    def test_dataarray_alpha_applies_independently_per_slice(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """A DataArray alpha gives each z-slice its own opacity, unlike a bare array."""
        alpha = xr.zeros_like(sample_voxeldata_3d)
        alpha[0] = 0.25
        alpha[1] = 0.75

        plotter = VolumePlotter(slice_mode="z").add_volume(
            sample_voxeldata_3d, match_coordinates=False, alpha=alpha
        )

        axes_flat = _axes(plotter).ravel()
        npt.assert_allclose(axes_flat[0].collections[0].get_alpha(), 0.25)
        npt.assert_allclose(axes_flat[1].collections[0].get_alpha(), 0.75)

    def test_dataarray_alpha_accepts_descending_coordinate_volume(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """A DataArray alpha sharing data's own grid must be accepted even when a
        display coordinate is monotonic-decreasing.

        `add_volume` sorts `data` ascending internally (via `sort_coords_for_plot`);
        `alpha` must be sorted the same way rather than rejected for carrying data's
        genuine (descending) coordinates.
        """
        descending = sample_voxeldata_3d.isel(j=slice(None, None, -1))
        alpha = xr.zeros_like(descending)
        alpha[0] = 0.25
        alpha[1] = 0.75

        plotter = plot_volume(descending, alpha=alpha)

        axes_flat = _axes(plotter).ravel()
        npt.assert_allclose(axes_flat[0].collections[0].get_alpha(), 0.25)
        npt.assert_allclose(axes_flat[1].collections[0].get_alpha(), 0.75)

    def test_numpy_array_alpha_rejected(self, sample_voxeldata_3d, matplotlib_pyplot):
        """A bare per-voxel array is rejected; opacity arrays must be DataArrays.

        A numpy array carries no coordinates, so it cannot be validated or aligned
        against `data`; only a scalar or a `xarray.DataArray` is accepted.
        """
        alpha = np.full(sample_voxeldata_3d.shape, 0.5)
        with pytest.raises(TypeError, match="DataArray"):
            VolumePlotter(slice_mode="z").add_volume(
                sample_voxeldata_3d,
                match_coordinates=False,
                alpha=alpha,  # ty: ignore[invalid-argument-type]
            )

    def test_dataarray_alpha_size_mismatch_raises(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Same dims as data, but a differently-sized one, is rejected explicitly."""
        alpha = sample_voxeldata_3d.isel(i=slice(0, 4))
        with pytest.raises(ValueError, match="size along 'x'"):
            VolumePlotter(slice_mode="z").add_volume(
                sample_voxeldata_3d, match_coordinates=False, alpha=alpha
            )

    def test_dataarray_alpha_coordinate_mismatch_raises(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """An alpha array on a world grid shifted from data's is rejected."""
        affine = sample_voxeldata_3d.vd.voxel_to_world.copy()
        affine[2, 3] += 1.0
        alpha = assign_index(sample_voxeldata_3d.copy(), affine)
        with pytest.raises(ValueError, match="does not match"):
            VolumePlotter(slice_mode="z").add_volume(
                sample_voxeldata_3d, match_coordinates=False, alpha=alpha
            )


class TestNonNumericSliceMode:
    """Tests for slicing along a non-numeric coordinate (e.g. region labels)."""

    def test_string_coord_slice_mode_selects_exact_match(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """plot_volume selects the slice matching a string coordinate exactly.

        Regression test for a `TypeError` previously raised by the nearest-neighbour
        lookup (`.sel(..., method="nearest")`) on non-numeric coordinates, and a
        `ValueError` previously raised by the `.3g`-formatted slice title.
        """
        data = make_region_voxeldata(
            values=np.arange(2 * 1 * 6 * 8).reshape(2, 1, 6, 8)
        )
        plotter = plot_volume(
            data, slice_mode="region", slice_coords=["b"], show_colorbar=False
        )

        ax = _axes(plotter)[0, 0]
        np.testing.assert_array_equal(
            ax.collections[0].get_array().data, data.sel(region="b").isel(k=0).values
        )
        assert ax.get_title() == "region = b"
        # A non-spatial `slice_mode` still displays its panels in world space.
        assert ax.get_xlabel() == "x (mm)"
        assert ax.get_ylabel() == "y (mm)"

    def test_string_coord_mismatch_warns_with_label(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """add_volume reports unmatched non-numeric coordinates by their label."""
        data = make_region_voxeldata()
        plotter = plot_volume(
            data, slice_mode="region", slice_coords=["a"], show_colorbar=False
        )
        other = data.assign_coords(region=["a", "c"]).sel(region=["c"])

        with pytest.warns(UserWarning, match="region=c"):
            plotter.add_volume(other, show_colorbar=False)

    def test_non_numeric_slice_coords_without_coordinate_array_raises(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """A non-numeric slice_coords entry is rejected when slice_mode is coordless."""
        data = make_region_voxeldata().drop_vars("region")
        with pytest.raises(ValueError, match="must be numeric positional indices"):
            plot_volume(data, slice_mode="region", slice_coords=["b"])

    def test_region_panel_order_matches_input_not_alphabetical(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """Regression test: panels follow the given region order, unsorted.

        `_prepare_slice_inputs` used to sort every dim (including `slice_mode`)
        for pcolormesh geometry, which silently reordered non-alphabetical
        `region` coordinates and desynced them from externally-tracked labels.
        Only the two display dims should be sorted.
        """
        regions = ["SSp-bfd", "RSP", "HIP", "VPM"]
        data = make_region_voxeldata(
            regions=regions, values=np.arange(4 * 1 * 6 * 8).reshape(4, 1, 6, 8)
        )
        plotter = plot_volume(data, slice_mode="region", show_colorbar=False)

        titles = [ax.get_title() for ax in _axes(plotter).ravel()]
        assert titles == [f"region = {region}" for region in regions]


class TestTranspose:
    """Tests for `transpose` and world-space display with a non-spatial `slice_mode`."""

    def test_oblique_non_flat_panel_raises(self, sample_voxeldata_3d_oblique):
        """A single-slice panel that is oblique to all 3 world axes has no
        well-defined 2D display once resampled onto an axis-aligned world grid
        (its extent spreads across more than one voxel along every world axis), so
        world display must raise instead of guessing a thickness -- and must do so
        before running the (wasted) actual interpolation."""
        data = sample_voxeldata_3d_oblique.isel(k=[0]).expand_dims(region=["a", "b"])
        with pytest.raises(ValueError, match="would not collapse to a 2D plane"):
            plot_volume(
                data, slice_mode="region", slice_coords=["a"], show_colorbar=False
            )

    def test_dask_backed_data_and_mask_each_computed_once(self, matplotlib_pyplot):
        """A dask-backed data/mask array must be computed exactly once through the
        plotting pipeline, not once per `.values` touch (whole-array materialize,
        per-panel isel, pcolormesh draw, ...).

        Regression: `_prepare_slice_inputs` never called `.compute()`, so a
        not-yet-materialized dask array was silently recomputed from scratch on
        every touch -- for an expensive upstream pipeline (e.g. SeedBasedMaps'
        confound regression + correlation), this multiplied real cost by however
        many times incidental code paths happened to touch `.values`.
        """
        import dask.array as dask_array
        from dask import delayed

        calls = {"data": 0, "mask": 0}
        shape = (2, 1, 6, 8)

        def _make(key):
            @delayed
            def _gen():
                calls[key] += 1
                return np.arange(np.prod(shape)).reshape(shape).astype(float)

            return dask_array.from_delayed(_gen(), shape=shape, dtype=float)

        affine = np.diag([0.2, 0.1, 0.1, 1.0])
        data = create_voxeldata(
            _make("data"), dims=("region", "k", "j", "i"), voxel_to_world=affine
        ).assign_coords(region=["a", "b"])
        mask = create_voxeldata(
            _make("mask"), dims=("region", "k", "j", "i"), voxel_to_world=affine
        ).assign_coords(region=["a", "b"])

        plotter = plot_volume(data, slice_mode="region", show_colorbar=False)
        plotter.add_contours(mask)

        assert calls["data"] == 1
        assert calls["mask"] == 1

    def test_transpose_swaps_row_and_column_display_dims(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """`transpose=True` swaps which display dim is row vs column, and the plotted
        pixel array is reoriented to match (not just the axis labels)."""
        values = np.arange(2 * 1 * 6 * 8).reshape(2, 1, 6, 8)
        data = make_region_voxeldata(values=values)
        plotter = plot_volume(
            data,
            slice_mode="region",
            transpose=True,
            slice_coords=["a"],
            show_colorbar=False,
        )

        ax = _axes(plotter)[0, 0]
        assert ax.get_xlabel() == "y (mm)"
        assert ax.get_ylabel() == "x (mm)"
        expected = data.sel(region="a").isel(k=0).transpose("i", "j").values
        npt.assert_array_equal(ax.collections[0].get_array().data, expected)


class TestVolumePlotterUtilities:
    """Tests for VolumePlotter utility methods."""

    def test_savefig_creates_file(
        self, sample_voxeldata_3d, matplotlib_pyplot, tmp_path
    ):
        """savefig writes the figure as an image of the figure's pixel size."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z")
        output_file = tmp_path / "test_output.png"
        plotter.savefig(str(output_file))

        width, height = _figure(plotter).canvas.get_width_height()
        assert matplotlib_pyplot.imread(output_file).shape[:2] == (height, width)

    def test_savefig_before_figure_raises(self, tmp_path):
        """savefig raises RuntimeError when called before any plot."""
        plotter = VolumePlotter()
        with pytest.raises(RuntimeError):
            plotter.savefig(str(tmp_path / "output.png"))

    def test_close_figure(self, sample_voxeldata_3d, matplotlib_pyplot):
        """close releases the figure and resets state."""
        import matplotlib.pyplot as plt

        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z")
        fig_num = _figure(plotter).number

        plotter.close()

        assert plotter.figure is None
        assert plotter.axes is None
        assert fig_num not in plt.get_fignums()

    def test_close_is_idempotent(self, sample_voxeldata_3d, matplotlib_pyplot):
        """close can be called multiple times without error."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z")
        plotter.close()
        plotter.close()

        assert plotter.figure is None


def _mask_voxeldata(data: np.ndarray) -> xr.DataArray:
    """Wrap a raw `(k, j, i)` int label array as a VoxelData mask."""
    return create_voxeldata(
        data,
        dims=("k", "j", "i"),
        spacing=(1.0, 0.5, 0.5),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def square_mask():
    """Single-slice mask with one 2 x 2 square of label 1 on a 0.5 mm grid.

    The square covers the voxel centers 0.5 and 1.0 along both `y` and `x`, so its
    half-level contour spans 0.25 to 1.25 on both axes.
    """
    return _mask_voxeldata(
        np.array([[[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]])
    )


class TestPlotContours:
    """Tests for the plot_contours function."""

    def test_invalid_slice_mode_raises(self):
        """plot_contours raises ValueError when slice_mode is not in mask dims."""
        mask = _mask_voxeldata(np.zeros((2, 4, 4), dtype=int))
        with pytest.raises(ValueError, match="slice_mode"):
            plot_contours(mask, slice_mode="t")

    def test_non_3d_mask_raises(self, sample_voxeldata_3dt):
        """plot_contours raises ValueError for a mask with an unreduced time dim."""
        mask = sample_voxeldata_3dt.copy(
            data=np.zeros(sample_voxeldata_3dt.shape, dtype=sample_voxeldata_3dt.dtype)
        )
        with pytest.raises(ValueError, match="3D"):
            plot_contours(mask, slice_mode="z")

    def test_single_axes_object_accepted(self, square_mask, matplotlib_pyplot):
        """plot_contours draws the contour on a bare Axes object.

        Regression test for issue #66: previously raised
        AttributeError: 'Axes' object has no attribute 'flat'.
        """
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots()

        plotter = plot_contours(square_mask, slice_mode="z", axes=ax)

        assert plotter.figure is fig
        [line] = ax.lines
        x, y = line.get_data()
        assert (np.min(x), np.max(x)) == pytest.approx((0.25, 1.25))
        assert (np.min(y), np.max(y)) == pytest.approx((0.25, 1.25))

    def test_axes_count_mismatch_raises(self, matplotlib_pyplot):
        """plot_contours raises ValueError when axes count doesn't match slices."""
        import matplotlib.pyplot as plt

        mask = _mask_voxeldata(np.ones((3, 4, 4), dtype=int))
        _fig, ax = plt.subplots()

        with pytest.raises(ValueError, match="must match number of axes"):
            plot_contours(mask, slice_mode="z", axes=ax)

    def test_all_zero_mask_returns_without_figure(self, matplotlib_pyplot):
        """plot_contours returns early without creating a figure for all-zero mask."""
        mask = _mask_voxeldata(np.zeros((2, 4, 4), dtype=int))
        plotter = plot_contours(mask, slice_mode="z")
        assert plotter.figure is None

    def test_fontsize_scales_contour_text_elements(
        self, square_mask, matplotlib_pyplot
    ):
        """plot_contours scales title, label, and tick text from fontsize."""
        plotter = plot_contours(square_mask, slice_mode="z", fontsize=16)
        ax = _axes(plotter)[0, 0]

        assert ax.title.get_fontsize() == pytest.approx(16)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(14.4)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(14.4)
        assert ax.get_xticklabels()[0].get_fontsize() == pytest.approx(13.6)

    def test_scalar_slice_mode_from_selection(self, square_mask, matplotlib_pyplot):
        """plot_contours accepts a scalar slice_mode coordinate (issue #295).

        Selecting a single slice (`sel(z=0.0)`) reduces `k` to a scalar coordinate;
        it must plot like the size-1 dimension it was selected from.
        """
        plotter = plot_contours(square_mask.sel(z=0.0), slice_mode="z")

        assert _axes(plotter).shape == (1, 1)
        ax = _axes(plotter)[0, 0]
        assert ax.get_title() == "z = 0 mm"
        assert len(ax.lines) == 1


class TestVolumePlotterAddContours:
    """Tests for VolumePlotter.add_contours method."""

    def _make_mask(self, sample_voxeldata_3d, z_indices):
        """Create a mask with label 1 in a small region for the given z indices."""
        mask_data = np.zeros(
            (
                len(z_indices),
                sample_voxeldata_3d.sizes["j"],
                sample_voxeldata_3d.sizes["i"],
            ),
            dtype=int,
        )
        mask_data[:, 1:3, 1:3] = 1
        return sample_voxeldata_3d.isel(k=z_indices).copy(data=mask_data)

    def test_contours_only_on_matching_axes(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_contours draws lines only on axes whose z coord matches the mask."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)
        mask = self._make_mask(sample_voxeldata_3d, [0, 1])
        plotter.add_contours(mask, colors="red")

        axes_flat = _axes(plotter).ravel()
        assert [len(ax.lines) for ax in axes_flat] == [1, 1, 0, 0]
        # The mask covers the voxel centers x in {3.05, 3.1} and y in {2.1, 2.2}; its
        # half-level contour lies half a voxel (0.025 in x, 0.05 in y) further out.
        line = axes_flat[0].lines[0]
        x, y = line.get_data()
        assert line.get_color() == "red"
        assert (x.min(), x.max()) == pytest.approx((3.025, 3.125))
        assert (y.min(), y.max()) == pytest.approx((2.05, 2.25))

    def test_add_contours_restores_mask_with_scalar_fixed_k(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_contours restores a mask whose k dim was fixed away by scalar isel.

        `canonicalize_voxeldata` canonicalizes `mask` the same way it does the plotter's
        own `data`, so a mask coming from e.g. `full_mask.isel(k=0)` still draws on
        the single z-slice it came from instead of raising.
        """
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)
        single_slice = sample_voxeldata_3d.isel(k=0)
        mask_data = np.zeros(single_slice.shape, dtype=int)
        mask_data[1:3, 1:3] = 1
        mask = single_slice.copy(data=mask_data)

        plotter.add_contours(mask, colors="red")

        assert [len(ax.lines) for ax in _axes(plotter).ravel()] == [1, 0, 0, 0]

    def test_add_contours_matches_extra_facet_dim_to_slice_mode(
        self, make_region_voxeldata, matplotlib_pyplot
    ):
        """A mask can carry an extra facet dim (e.g. "region") matching slice_mode.

        Regression test: seed-based connectivity maps facet volume panels by an
        extra "region" dim (`plot_volume(data, slice_mode="region")`) and overlay
        each seed's own contour via `add_contours(seed_masks.rename(mask="region"))`
        -- one contour per matching region panel.
        """
        data = make_region_voxeldata(regions=("a", "b", "c"))
        plotter = plot_volume(data, slice_mode="region", show_colorbar=False)

        mask_data = np.zeros(data.shape, dtype=int)
        mask_data[0, 0, 1:3, 1:3] = 1
        mask_data[1, 0, 1:3, 1:3] = 2
        mask_data[2, 0, 1:3, 1:3] = 3
        seed_masks = data.copy(data=mask_data)

        plotter.add_contours(seed_masks)

        axes_flat = _axes(plotter).ravel()
        assert [len(ax.lines) for ax in axes_flat[:3]] == [1, 1, 1]

    def test_pose_overlay_keeps_its_own_resolution(self, matplotlib_pyplot):
        """A finer overlay on pose panels is not resampled onto the coarser grid.

        Pose panels are matched by pose label, so nothing requires a shared display
        grid: forcing the overlay onto the first volume's grid would silently
        downsample it (e.g. atlas contours over a coarser background).
        """

        def _pose_stack(shape, spacing):
            affines = np.stack([np.diag([0.2, spacing, spacing, 1.0])] * 2)
            affines[1, 0, 3] = 1.0
            return create_voxeldata(
                np.arange(2 * np.prod(shape), dtype=float).reshape(2, *shape),
                dims=("pose", "k", "j", "i"),
                pose=[0, 1],
                voxel_to_world=affines,
            )

        coarse = _pose_stack((1, 3, 4), 0.3)
        fine = _pose_stack((1, 9, 12), 0.1)

        plotter = plot_volume(coarse.isel(k=0), slice_mode="pose", show_colorbar=False)
        plotter.add_volume(fine.isel(k=0), show_colorbar=False)

        for pose, ax in enumerate(_axes(plotter).ravel()):
            background, overlay = ax.collections
            npt.assert_array_equal(background.get_array().data, coarse.values[pose, 0])
            npt.assert_array_equal(overlay.get_array().data, fine.values[pose, 0])

    def test_add_contours_string_rgb_lookup_keys(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_contours colors labels from an rgb_lookup with string keys.

        Masks whose rgb_lookup has string keys (e.g. from a user-drawn seed map)
        used to raise a TypeError about concatenating str and int.
        """
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)

        mask_data = np.zeros(sample_voxeldata_3d.shape, dtype=int)
        mask_data[:, 1:3, 1:3] = 1
        mask = sample_voxeldata_3d.copy(data=mask_data)
        mask.attrs["rgb_lookup"] = {"1": [255, 0, 0]}
        plotter.add_contours(mask)

        colors = [[line.get_color() for line in ax.lines] for ax in _axes(plotter).flat]
        assert colors == [["#ff0000"]] * 4

    def test_add_contours_warns_on_missing_coords(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """add_contours warns when mask slice coordinates don't match any axes."""
        plotter = plot_volume(
            sample_voxeldata_3d,
            slice_mode="z",
            slice_coords=[_world_coord_1d(sample_voxeldata_3d, "z")[2]],
            show_colorbar=False,
        )
        # Mask with z coords that don't match the single plotted slice
        mask = self._make_mask(sample_voxeldata_3d, [0, 1])
        with pytest.warns(UserWarning, match="Could not find matching axes"):
            plotter.add_contours(mask, colors="red")

    def test_add_contours_rejects_other_world_units(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """A mask in other world units is rejected instead of being misplaced."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)
        mask = (sample_voxeldata_3d > sample_voxeldata_3d.mean()).astype(int)

        with pytest.raises(ValueError, match="convert_world_units"):
            plotter.add_contours(mask.vd.convert_world_units("um"))

    def test_add_volume_rejects_other_world_units(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """An overlay in other world units is rejected instead of being misplaced."""
        plotter = plot_volume(sample_voxeldata_3d, slice_mode="z", show_colorbar=False)

        with pytest.raises(ValueError, match="convert_world_units"):
            plotter.add_volume(sample_voxeldata_3d.vd.convert_world_units("um"))

    @staticmethod
    def _polygon_area(line) -> float:
        x, y = line.get_xdata(), line.get_ydata()
        return 0.5 * abs(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))

    def test_add_contours_int_mask_on_nan_filled_volume(self, matplotlib_pyplot):
        """An int label map contoured over a NaN-filled float volume draws the label.

        Regression for the fig2 case: the volume is resampled with
        ``resample_fill_value=np.nan`` for a transparent out-of-FOV band; the int
        mask must still contour (NaN is not representable in its dtype, so it
        raised since #481, and before that produced an INT_MIN phantom label
        outlining the FOV).
        """
        affine = _rotated_affine(20)
        volume = create_voxeldata(
            np.ones((1, 12, 12)), dims=("k", "j", "i"), voxel_to_world=affine
        )
        labels = np.zeros((1, 12, 12), dtype=np.int32)
        labels[0, 4:8, 4:8] = 7
        mask = create_voxeldata(labels, dims=("k", "j", "i"), voxel_to_world=affine)

        plotter = plot_volume(
            volume, slice_mode="z", resample_fill_value=np.nan, show_colorbar=False
        )
        plotter.add_contours(mask, colors="red")

        ax = _axes(plotter).ravel()[0]
        assert len(ax.lines) == 1
        # The 4x4 square (unit spacing) encloses ~16.5 world units^2 on the
        # resampled grid; a loop tracing the FOV band encloses ~70.
        assert self._polygon_area(ax.lines[0]) < 30



class TestPerCallResampleSettings:
    """`resample_*` are per-call arguments, not plotter state."""

    def test_mixed_dtype_volumes_each_use_their_own_fill(self, matplotlib_pyplot):
        """An int label volume renders on top of a NaN-filled float volume.

        A single plotter-wide fill made this impossible: the NaN chosen for the
        float background reached the int overlay, which cannot hold NaN (raises
        since #481; rendered an INT_MIN band before that).
        """
        affine = _rotated_affine(20)
        background = create_voxeldata(
            np.ones((1, 12, 12)), dims=("k", "j", "i"), voxel_to_world=affine
        )
        labels = create_voxeldata(
            np.full((1, 12, 12), 3, dtype=np.int32),
            dims=("k", "j", "i"),
            voxel_to_world=affine,
        )
        plotter = plot_volume(
            background, slice_mode="z", resample_fill_value=np.nan, show_colorbar=False
        )
        plotter.add_volume(labels, show_colorbar=False)

        ax = _axes(plotter).ravel()[0]
        assert len(ax.collections) == 2
        background_values = np.ma.filled(
            ax.collections[0].get_array().astype(float), np.nan
        )
        label_values = ax.collections[1].get_array()
        assert np.isnan(background_values).sum() > 0  # Float band is transparent.
        npt.assert_array_equal(np.unique(label_values), [3])  # Int band got min=3.


class TestRoiHover:
    """Tests for the ROI hover feature wired into add_volume / add_contours."""

    @staticmethod
    def _fire_motion(ax, xdata, ydata):
        """Synthesise a `motion_notify_event` at axes-data `(xdata, ydata)`."""
        from matplotlib.backend_bases import MouseEvent

        fig = ax.figure
        fig.canvas.draw()
        x_disp, y_disp = ax.transData.transform((xdata, ydata))
        ev = MouseEvent("motion_notify_event", fig.canvas, x_disp, y_disp)
        fig.canvas.callbacks.process("motion_notify_event", ev)
        return ev

    def test_hover_shows_value_and_roi(
        self, sample_roi_labels, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Cover the three hover paths: label-only, value-only, and overlay.

        Each registered slice contributes its own `<DataArray.name>=<value>`
        segment, so the overlay path produces both segments without either
        shadowing the other.
        """
        labels = sample_roi_labels
        rng = np.random.default_rng(0)
        volume = sample_voxeldata_3d.copy(
            data=rng.normal(size=sample_voxeldata_3d.shape).astype(np.float32)
        ).rename("pd")
        volume.attrs["units"] = "dB"
        roi_labels = {3: "motor", 7: "somatosensory", 42: "visual"}
        x = float(_world_coord_1d(labels, "x")[1])
        y = float(_world_coord_1d(labels, "y")[1])
        z = float(_world_coord_1d(labels, "z")[0])
        sampled_value = float(volume.sel(z=z, y=y, x=x).values)

        # Atlas-only: one segment from the labels slice, no value-line.
        atlas_plotter = plot_volume(
            labels,
            slice_mode="z",
            slice_coords=[z],
            show_colorbar=False,
            roi_labels=roi_labels,
        )
        ax = _axes(atlas_plotter).flat[0]
        self._fire_motion(ax, x, y)
        assert ax.format_coord(x, y) == f"x={x:.3g}, y={y:.3g}; roi_labels=3 (motor)"

        # Background voxel (label=0) drops the labels segment entirely.
        bg_x = float(_world_coord_1d(labels, "x")[-1])
        bg_y = float(_world_coord_1d(labels, "y")[-1])
        self._fire_motion(ax, bg_x, bg_y)
        assert ax.format_coord(bg_x, bg_y) == f"x={bg_x:.3g}, y={bg_y:.3g}"

        # Volume-only: one segment using `data.name` and `units`.
        volume_plotter = plot_volume(
            volume, slice_mode="z", slice_coords=[z], show_colorbar=False
        )
        ax = _axes(volume_plotter).flat[0]
        self._fire_motion(ax, x, y)
        assert (
            ax.format_coord(x, y) == f"x={x:.3g}, y={y:.3g}; pd={sampled_value:.4g} dB"
        )

        # Overlay: both segments in registration order, neither shadowing the other.
        overlay = VolumePlotter(slice_mode="z")
        overlay.add_volume(
            volume, slice_coords=[z], match_coordinates=False, show_colorbar=False
        )
        overlay.add_contours(labels, slice_coords=[z], roi_labels=roi_labels)
        ax = _axes(overlay).flat[0]
        self._fire_motion(ax, x, y)
        assert (
            ax.format_coord(x, y) == f"x={x:.3g}, y={y:.3g}; pd={sampled_value:.4g} dB"
            "; roi_labels=3 (motor)"
        )

    @pytest.mark.parametrize("fill", [np.nan, np.inf])
    def test_hover_skips_nonfinite_labels(
        self, sample_roi_labels, matplotlib_pyplot, fill
    ):
        """Non-finite label samples drop the labels segment instead of raising.

        Regression test for #485: hovering a background voxel of a mask filled with
        NaN/inf made `int(sample)` raise.
        """
        labels = sample_roi_labels.where(sample_roi_labels != 0, fill)
        roi_labels = {3: "motor", 7: "somatosensory", 42: "visual"}
        z = float(_world_coord_1d(labels, "z")[0])
        plotter = plot_contours(
            labels, slice_mode="z", slice_coords=[z], roi_labels=roi_labels
        )
        ax = _axes(plotter).flat[0]

        bg_x = float(_world_coord_1d(labels, "x")[-1])
        bg_y = float(_world_coord_1d(labels, "y")[-1])
        self._fire_motion(ax, bg_x, bg_y)
        assert ax.format_coord(bg_x, bg_y) == f"x={bg_x:.3g}, y={bg_y:.3g}"

        # Labelled voxels still report their ROI.
        x = float(_world_coord_1d(labels, "x")[1])
        y = float(_world_coord_1d(labels, "y")[1])
        self._fire_motion(ax, x, y)
        assert ax.format_coord(x, y) == f"x={x:.3g}, y={y:.3g}; roi_labels=3 (motor)"

    def test_hover_survives_plotter_gc(self, sample_roi_labels, matplotlib_pyplot):
        """Hover stays wired up after the returned plotter is dropped and GC'd.

        Regression test for the fix that anchors active `_HoverManager`
        instances in a module-level set: matplotlib's `CallbackRegistry`
        stores bound methods as `WeakMethod`, so without the strong-ref
        registry the manager would be collected as soon as the
        `VolumePlotter` returned by `plot_volume(...)` went out of scope
        (e.g. `plot_volume(...).show()`), silently disabling hover.
        """
        import gc
        import weakref

        from confusius.plotting._hover import _CONFUSIUS_HOVER_MANAGERS

        labels = sample_roi_labels
        roi_labels = {3: "motor", 7: "somatosensory", 42: "visual"}
        x = float(_world_coord_1d(labels, "x")[1])
        y = float(_world_coord_1d(labels, "y")[1])
        z = float(_world_coord_1d(labels, "z")[0])

        plotter = plot_volume(
            labels,
            slice_mode="z",
            slice_coords=[z],
            show_colorbar=False,
            roi_labels=roi_labels,
        )
        fig = _figure(plotter)
        ax = _axes(plotter).flat[0]
        plotter_ref = weakref.ref(plotter)
        manager_ref = weakref.ref(plotter._hover_manager)
        assert manager_ref() in _CONFUSIUS_HOVER_MANAGERS

        del plotter
        gc.collect()

        # The plotter is gone, but the hover manager must still be alive
        # (anchored by the module-level registry) and still wired to the
        # canvas's motion_notify_event.
        assert plotter_ref() is None
        assert manager_ref() is not None
        assert manager_ref() in _CONFUSIUS_HOVER_MANAGERS

        self._fire_motion(ax, x, y)
        assert ax.format_coord(x, y) == f"x={x:.3g}, y={y:.3g}; roi_labels=3 (motor)"

        # Closing the figure must release the manager from the registry,
        # after which it is free to be garbage collected. The Agg backend
        # used in tests does not dispatch `close_event` from `plt.close`,
        # so emit it explicitly to mirror what interactive backends do.
        from matplotlib.backend_bases import CloseEvent

        fig.canvas.callbacks.process(
            "close_event", CloseEvent("close_event", fig.canvas)
        )
        assert manager_ref() not in _CONFUSIUS_HOVER_MANAGERS

        matplotlib_pyplot.close(fig)
        del ax, fig
        gc.collect()
        assert manager_ref() is None


@pytest.fixture
def reproducible_baseline_voxeldata():
    """Reproducible VoxelData array for plotting baseline tests."""
    rng = np.random.default_rng(42)
    shape = (4, 6, 8)
    data = rng.random(shape)
    return create_voxeldata(
        data,
        dims=("k", "j", "i"),
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
        attrs={"long_name": "Intensity", "units": "a.u."},
    )


@pytest.fixture
def contour_baseline_voxeldata():
    """Small VoxelData grid matching the existing contour baselines."""
    return create_voxeldata(
        np.zeros((2, 4, 4), dtype=float),
        dims=("k", "j", "i"),
        spacing=(1.0, 0.5, 0.5),
        origin=(0.0, 0.0, 0.0),
    )


class TestPlotVolumeVisualRegression:
    """Visual regression tests using pytest-mpl.

    These tests generate baseline images that can be used to detect
    visual regressions in the plotting code.

    To generate/update baselines:
        pytest --mpl-generate-path=tests/unit/test_plotting/baseline
    """

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_default(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for default plot_volume appearance (black background)."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(volume, slice_mode="z")
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_single_slice(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for single slice."""
        volume = reproducible_baseline_voxeldata
        z_coord = _world_coord_1d(volume, "z")[0]
        plotter = plot_volume(volume, slice_mode="z", slice_coords=[z_coord])
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_custom_grid(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for custom grid layout (1 row, 4 columns)."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(volume, slice_mode="z", nrows=1, ncols=4)
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_overlay(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for overlaying two volumes with transparency."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(volume, slice_mode="z")

        subset_coords = _world_coord_1d(volume, "z")[[0, 3]].tolist()
        subset_data = volume.sel(z=subset_coords)
        plotter.add_volume(subset_data, cmap="hot", alpha=0.5)

        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_threshold(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for thresholding visualization."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(
            volume,
            slice_mode="z",
            threshold=0.5,
            threshold_mode="lower",
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_no_colorbar(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test without colorbar."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(volume, slice_mode="z", show_colorbar=False)
        return plotter.figure

    @pytest.mark.parametrize(
        "bg_color",
        [
            pytest.param("#1a1a2e", id="dark"),  # WCAG luminance < 0.179 → white fg
            pytest.param("white", id="light"),  # WCAG luminance = 1.0 → black fg
        ],
    )
    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_custom_bg_color(
        self, matplotlib_pyplot, bg_color, reproducible_baseline_voxeldata
    ):
        """Baseline test for custom bg_color — WCAG auto-derives white or black fg."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(volume, slice_mode="z", bg_color=bg_color)
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_volume_explicit_fg_color(
        self, matplotlib_pyplot, reproducible_baseline_voxeldata
    ):
        """Baseline test for explicit fg_color override."""
        volume = reproducible_baseline_voxeldata
        plotter = plot_volume(
            volume, slice_mode="z", bg_color="black", fg_color="#aaaaaa"
        )
        return plotter.figure


class TestPlotContoursVisualRegression:
    """Visual regression tests for plot_contours using pytest-mpl."""

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_contours_basic(self, matplotlib_pyplot, contour_baseline_voxeldata):
        """Baseline test for basic plot_contours."""
        mask_data = np.array(
            [
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 2, 2, 0], [0, 2, 2, 0], [0, 0, 0, 0]],
            ]
        )
        mask = contour_baseline_voxeldata.copy(data=mask_data)
        plotter = plot_contours(mask, slice_mode="z", colors={1: "red", 2: "blue"})
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_contours_white_bg(
        self, matplotlib_pyplot, contour_baseline_voxeldata
    ):
        """Baseline test for plot_contours on a white background."""
        mask_data = np.array(
            [
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 2, 2, 0], [0, 2, 2, 0], [0, 0, 0, 0]],
            ]
        )
        mask = contour_baseline_voxeldata.copy(data=mask_data)
        plotter = plot_contours(
            mask, slice_mode="z", colors={1: "red", 2: "blue"}, bg_color="white"
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_contours_overlay_on_volume(
        self, matplotlib_pyplot, contour_baseline_voxeldata
    ):
        """Baseline test for add_contours overlay on volume."""
        rng = np.random.default_rng(42)
        volume = contour_baseline_voxeldata.copy(
            data=rng.random(contour_baseline_voxeldata.shape)
        )
        mask_data = np.array(
            [
                [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]],
                [[0, 0, 0, 0], [0, 2, 2, 0], [0, 2, 2, 0], [0, 0, 0, 0]],
            ]
        )
        mask = contour_baseline_voxeldata.copy(data=mask_data)
        plotter = plot_volume(volume, slice_mode="z", show_colorbar=False)
        plotter.add_contours(mask, colors={1: "red", 2: "blue"})
        return plotter.figure


def _create_deterministic_time_series() -> xr.DataArray:
    """Create deterministic reduced `(time, region)` signals for visual tests."""
    rng = np.random.default_rng(42)
    data = rng.standard_normal((20, 12))
    return xr.DataArray(
        data,
        dims=("time", "region"),
        coords={
            "time": xr.DataArray(
                np.arange(20) * 0.1,
                dims=("time",),
                attrs={"units": "s"},
            ),
            "region": np.arange(12),
        },
    )


class TestPlotCarpet:
    """Tests for non-visual plot_carpet behaviour."""

    def test_plot_carpet_draws_one_row_per_voxel_of_voxeldata(
        self, sample_voxeldata_3dt, matplotlib_pyplot
    ):
        """plot_carpet draws every voxel's time series as a row, against time.

        The time axis of a VoxelData carpet must be labelled in time units, not as a
        spatial axis.
        """
        _, ax = plot_carpet(sample_voxeldata_3dt, standardize=False)

        npt.assert_array_equal(
            np.asarray(ax.collections[0].get_array()),
            sample_voxeldata_3dt.values.reshape(10, -1).T,
        )
        assert ax.get_xlabel() == "Time (s)"
        assert ax.get_ylabel() == "Voxels"

    def test_plot_carpet_keeps_every_nonzero_label_of_integer_mask(
        self, sample_voxeldata_3dt, matplotlib_pyplot
    ):
        """An integer label map selects all of its non-zero voxels, even labels too."""
        labels = sample_voxeldata_3dt.isel(time=0, drop=True).astype(int)
        labels[:] = 2
        labels[{"k": 0}] = 1
        labels[{"i": 0}] = 0

        _, ax = plot_carpet(sample_voxeldata_3dt, mask=labels, standardize=False)

        npt.assert_array_equal(
            np.asarray(ax.collections[0].get_array()),
            sample_voxeldata_3dt.values[:, labels.values != 0].T,
        )

    def test_plot_carpet_accepts_reduced_space_dim(self, matplotlib_pyplot):
        """plot_carpet draws already-reduced `(time, space)` signals as they are."""
        data = _create_deterministic_time_series().rename(region="space")

        _, ax = plot_carpet(data, standardize=False)

        npt.assert_array_equal(np.asarray(ax.collections[0].get_array()), data.values.T)
        assert ax.get_ylabel() == "Voxels"

    def test_plot_carpet_decimation_keeps_one_frame_spikes(self, matplotlib_pyplot):
        """Decimation keeps each block's signed peak, so one-frame spikes stay visible.

        With 10 frames and a threshold of 4, frames are reduced in blocks of 4
        (`[0, 4)`, `[4, 8)`, and the partial block `[8, 10)`). Striding would keep only
        frames 0, 4, and 8 and drop both spikes.
        """
        rng = np.random.default_rng(0)
        values = rng.uniform(0.1, 1.0, size=(10, 3))
        values[5, 0] = -10.0
        values[9, 1] = 7.0
        data = xr.DataArray(
            values,
            dims=("time", "space"),
            coords={"time": np.arange(10.0), "space": np.arange(3)},
        )

        from matplotlib.collections import QuadMesh

        _, ax = plot_carpet(data, standardize=False, decimation_threshold=4)

        quadmesh = ax.collections[0]
        assert isinstance(quadmesh, QuadMesh)
        expected = np.stack(
            [
                values[start : start + 4][
                    np.abs(values[start : start + 4]).argmax(axis=0), np.arange(3)
                ]
                for start in (0, 4, 8)
            ]
        ).T
        np.testing.assert_array_equal(np.asarray(quadmesh.get_array()), expected)
        assert expected[0, 1] == -10.0
        assert expected[1, 2] == 7.0
        # Blocks are centered on their mean time, so cell edges match frame edges.
        x_edges = np.asarray(quadmesh.get_coordinates())[0, :, 0]
        np.testing.assert_allclose(x_edges[:3], [-0.5, 3.5, 7.0])

    def test_fontsize_scales_carpet_text_elements(self, matplotlib_pyplot):
        """plot_carpet scales title, label, tick, and colorbar text from fontsize."""
        data = _create_deterministic_time_series()
        fig, ax = plot_carpet(
            data,
            standardize=False,
            title="Carpet",
            fontsize=18,
        )

        assert ax.title.get_fontsize() == pytest.approx(18)
        assert ax.xaxis.label.get_fontsize() == pytest.approx(16.2)
        assert ax.yaxis.label.get_fontsize() == pytest.approx(16.2)
        assert ax.get_xticklabels()[0].get_fontsize() == pytest.approx(15.3)

        cbar_axes = [axis for axis in fig.axes if axis is not ax]
        assert len(cbar_axes) == 1
        assert cbar_axes[0].get_yticklabels()[0].get_fontsize() == pytest.approx(15.3)


class TestPlotCarpetVisualRegression:
    """Visual regression tests for plot_carpet using pytest-mpl."""

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_carpet_default(self, matplotlib_pyplot):
        """Baseline test for default plot_carpet appearance (white background)."""
        data = _create_deterministic_time_series()
        fig, _ = plot_carpet(data, standardize=False)
        return fig

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_carpet_dark_bg(self, matplotlib_pyplot):
        """Baseline test for plot_carpet with dark background."""
        data = _create_deterministic_time_series()
        fig, _ = plot_carpet(data, standardize=False, bg_color="black")
        return fig

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_plot_carpet_explicit_fg_color(self, matplotlib_pyplot):
        """Baseline test for plot_carpet with explicit fg_color."""
        data = _create_deterministic_time_series()
        fig, _ = plot_carpet(
            data, standardize=False, bg_color="black", fg_color="#aaaaaa"
        )
        return fig
