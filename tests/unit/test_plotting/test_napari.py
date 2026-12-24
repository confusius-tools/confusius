"""Tests for napari-based plotting functions."""

import dask.array as da
import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from napari.layers import Image, Labels
from napari.utils.colormaps import DirectLabelColormap
from voxeldata import assign_index

from confusius._utils.geometry import has_voxel_to_world_index
from confusius.plotting import (
    draw_napari_labels,
    extract_labels_from_layer,
    plot_napari,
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


class TestPlotNapari:
    """Tests for plot_napari scale and translate parameters."""

    @pytest.mark.parametrize("api", ["function", "accessor", "callable_accessor"])
    @pytest.mark.parametrize("nposes", [1, 2])
    @pytest.mark.parametrize("layer_type", ["image", "labels"])
    def test_multipose_layers(
        self, sample_voxeldata_3dt_pose, make_napari_viewer, api, nposes, layer_type
    ):
        """Each pose keeps its values, world geometry, timing, and layer name."""
        data = sample_voxeldata_3dt_pose.isel(pose=slice(0, nposes)).rename("doppler")
        if layer_type == "labels":
            data = (data > 0.5).astype(np.int32).rename("regions")
        viewer = make_napari_viewer()
        if api == "function":
            returned_viewer, layers = plot_napari(
                data, viewer=viewer, layer_type=layer_type
            )
        elif api == "accessor":
            returned_viewer, layers = data.fusi.plot.napari(
                viewer=viewer, layer_type=layer_type
            )
        else:
            returned_viewer, layers = data.fusi.plot(
                viewer=viewer, layer_type=layer_type
            )
        assert returned_viewer is viewer
        assert isinstance(layers, list)
        assert len(layers) == nposes
        for p, layer in enumerate(layers):
            expected = data.isel(pose=p)
            assert isinstance(layer, Image if layer_type == "image" else Labels)
            assert layer.name == f"{data.name} [pose {data.pose.values[p]}]"
            npt.assert_array_equal(np.asarray(layer.data), expected.values)
            xr.testing.assert_identical(layer.metadata["source_xarray"], expected)
            npt.assert_allclose(
                layer.metadata["xarray"].vd.voxel_to_world,
                expected.vd.voxel_to_world,
            )
            npt.assert_allclose(
                layer.translate, [10.0 + 0.25 * p, 1.0 + 0.4 * p, 2.0, 3.0]
            )
            npt.assert_allclose(layer.scale, [0.5, 0.2, 0.1, 0.05])

    def test_multipose_aggregates_automatic_contrast_limits(
        self, sample_voxeldata_3dt_pose, make_napari_viewer
    ):
        """Automatic contrast limits across all poses apply to every pose."""
        data = sample_voxeldata_3dt_pose + xr.DataArray(
            [0.0, 100.0], dims="pose", coords={"pose": sample_voxeldata_3dt_pose.pose}
        )
        _, layers = plot_napari(data, viewer=make_napari_viewer())

        for layer in layers:
            assert isinstance(layer, Image)
            npt.assert_allclose(
                layer.contrast_limits, (data.min().item(), data.max().item())
            )

    @pytest.mark.parametrize("lazy", [False, True])
    def test_automatic_contrast_limits_span_data_range(
        self, sample_voxeldata_3dt, make_napari_viewer, lazy
    ):
        """Automatic contrast limits match the data range, also for Dask data."""
        data = sample_voxeldata_3dt.chunk({"time": 2}) if lazy else sample_voxeldata_3dt
        _, [layer] = plot_napari(data, viewer=make_napari_viewer())
        assert isinstance(layer, Image)
        npt.assert_allclose(
            layer.contrast_limits,
            (sample_voxeldata_3dt.min().item(), sample_voxeldata_3dt.max().item()),
        )

    def test_multipose_name_override_and_oblique_geometry(
        self, sample_voxeldata_3d_oblique, make_napari_viewer
    ):
        """Named oblique poses are independently resampled and positioned."""
        base = sample_voxeldata_3d_oblique
        affine = base.vd.voxel_to_world
        translated = affine.copy()
        translated[:3, 3] += [5.0, 0.0, 0.0]
        data = create_voxeldata(
            np.stack([base.values, base.values]),
            dims=("pose", "k", "j", "i"),
            pose=[10, 20],
            voxel_to_world=np.stack([affine, translated]),
            name="original",
        )
        _, layers = plot_napari(data, viewer=make_napari_viewer(), name="custom")
        assert [layer.name for layer in layers] == [
            "custom [pose 10]",
            "custom [pose 20]",
        ]
        for p, layer in enumerate(layers):
            _, [reference] = plot_napari(data.isel(pose=p), viewer=make_napari_viewer())
            npt.assert_allclose(np.asarray(layer.data), np.asarray(reference.data))
            npt.assert_allclose(layer.translate, reference.translate)
            assert layer.metadata["xarray"].vd.is_axis_aligned
        npt.assert_allclose(layers[1].translate - layers[0].translate, [5, 0, 0])

    def test_multipose_preserves_lazy_data(
        self, sample_voxeldata_3dt_pose, make_napari_viewer
    ):
        """Splitting poses does not materialize Dask-backed layer data."""
        data = sample_voxeldata_3dt_pose.chunk({"time": 2, "pose": 1})
        _, layers = plot_napari(data, viewer=make_napari_viewer())
        for p, layer in enumerate(layers):
            assert isinstance(layer.data, da.Array)
            npt.assert_array_equal(layer.data.compute(), data.isel(pose=p).values)

    def test_empty_pose_raises(self, sample_voxeldata_3dt_pose, make_napari_viewer):
        """Empty pose stacks fail before creating any layers."""
        viewer = make_napari_viewer()
        with pytest.raises(ValueError, match="zero-length dimensions"):
            plot_napari(sample_voxeldata_3dt_pose.isel(pose=slice(0, 0)), viewer=viewer)
        assert len(viewer.layers) == 0

    def test_drawing_labels_requires_selected_pose(
        self, sample_voxeldata_3dt_pose, make_napari_viewer
    ):
        """Painting remains single-pose and does not add partial background layers."""
        viewer = make_napari_viewer()
        with pytest.raises(ValueError, match="Select a single pose"):
            draw_napari_labels(sample_voxeldata_3dt_pose, viewer=viewer)
        assert len(viewer.layers) == 0

    def test_3d_scale_and_translate(self, sample_voxeldata_3d, make_napari_viewer):
        """3D layer scale matches fusi.spacing; translate matches fusi.origin."""
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(sample_voxeldata_3d, viewer=viewer)

        # z: origin=1.0 spacing=0.2; y: origin=2.0 spacing=0.1; x: origin=3.0 spacing=0.05
        npt.assert_allclose(layer.scale, [0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(layer.translate, [1.0, 2.0, 3.0], rtol=1e-5)
        viewer.close()

    def test_half_turn_draws_voxels_at_their_world_position(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """Axes running against their world axis are drawn in that direction.

        Regression test for #658: a half turn about `z` reverses `y` and `x` only, and
        the volume was drawn unrotated, starting from its first voxel.
        """
        data = sample_voxeldata_3d.vd.rotate(180, "z")
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(data, viewer=viewer)

        voxels = np.indices(data.shape).reshape(3, -1)
        affine = data.vd.voxel_to_world
        npt.assert_array_equal(np.asarray(layer.data), data.values)
        npt.assert_allclose(
            np.diag(layer.scale) @ voxels + layer.translate[:, None],
            affine[:3, :3] @ voxels + affine[:3, 3:],
            atol=1e-10,
        )
        viewer.close()

    def test_length_three_spatial_axis_not_treated_as_rgb(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """A spatial axis of length 3 is not auto-interpreted as RGB channels."""
        data = sample_voxeldata_3d.isel(i=slice(0, 3))
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data, viewer=viewer, show_colorbar=False, show_scale_bar=False
        )

        assert isinstance(layer, Image)
        assert not layer.rgb
        npt.assert_allclose(layer.scale, [0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(layer.translate, [1.0, 2.0, 3.0], rtol=1e-5)
        viewer.close()

    def test_4d_scale_uses_time_spacing(self, sample_voxeldata_3dt, make_napari_viewer):
        """4D layer scale uses fusi.spacing for all dims, including time."""
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            sample_voxeldata_3dt,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )

        # time: origin=10.0 spacing=0.5; z: origin=1.0 spacing=0.2;
        # y: origin=2.0 spacing=0.1; x: origin=3.0 spacing=0.05
        npt.assert_allclose(layer.scale, [0.5, 0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(layer.translate, [10.0, 1.0, 2.0, 3.0], rtol=1e-5)
        viewer.close()

    def test_voxel_to_world_resamples_to_world_grid(
        self, make_napari_viewer, sample_voxeldata_3d_oblique
    ):
        """Oblique volumes are displayed on an axis-aligned world grid in napari.

        The resampled grid stays on native voxel dims with its voxel-to-world index
        intact (like the axis-aligned case); layers are always positioned in world
        space, so axis_labels shows world names regardless.
        """
        data = sample_voxeldata_3d_oblique
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data, viewer=viewer, show_colorbar=False, show_scale_bar=False
        )

        assert layer.metadata["xarray"].dims == ("k", "j", "i")
        assert has_voxel_to_world_index(layer.metadata["xarray"])
        # `source_xarray` is the canonicalized copy of `data` (plot_napari always
        # canonicalizes its input), not the original object -- compare by value.
        xr.testing.assert_identical(layer.metadata["source_xarray"], data)
        assert tuple(layer.axis_labels) == ("z", "y", "x")
        npt.assert_allclose(layer.translate, [10.0, 20.0, 30.0], rtol=1e-5)
        # The displayed layer is actually resampled onto an axis-aligned grid,
        # unlike the sheared source data.
        assert not data.vd.is_axis_aligned
        assert layer.metadata["xarray"].vd.is_axis_aligned
        viewer.close()

    def test_sheared_volume_layer_spacing_comes_from_affine(self, make_napari_viewer):
        """An oblique layer's world spacing is each world axis's affine scale.

        The affine shears world z along `j`: `z = 10 + 0.4 k + 0.1 j`, `y = 20 +
        0.3 j` and `x = 30 + 0.25 i`. World `z` and `y` are constant along the
        trailing `i` axis, so differencing the dense world coordinates along it
        would see zero spacing.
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

        _, [layer] = plot_napari(
            data,
            viewer=make_napari_viewer(),
            show_colorbar=False,
            show_scale_bar=False,
        )

        npt.assert_allclose(layer.scale, [0.4, 0.3, 0.25])
        npt.assert_allclose(layer.translate, [10.0, 20.0, 30.0])
        # At z = 10.4, row `j` samples k = 1 - j / 4: k = 1, 0.75 and 0.5.
        npt.assert_allclose(
            np.asarray(layer.data)[1],
            [[12, 13, 14, 15], [13, 14, 15, 16], [14, 15, 16, 17]],
        )

    @pytest.mark.parametrize(
        ("k_labels", "voxel_to_world", "match"),
        [
            pytest.param(
                [0, 1, 3],
                [
                    [0.4, 0.0, 0.1, 10.0],
                    [0.1, 0.3, 0.0, 20.0],
                    [0.0, 0.05, 0.25, 30.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "'k' has no well-defined spacing",
                id="irregular_dominant_voxel_dim",
            ),
            pytest.param(
                [0, 1, 2],
                [
                    [0.4, 0.1, 0.0, 10.0],
                    [0.2, 0.3, 0.0, 20.0],
                    [0.0, 0.0, 0.0, 30.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                "'x' .* affine is singular along this axis",
                id="singular_affine",
            ),
        ],
    )
    def test_oblique_volume_without_world_axis_spacing_raises(
        self, make_napari_viewer, k_labels, voxel_to_world, match
    ):
        """An oblique volume whose world axis has no single spacing is rejected.

        Irregular `k` labels dominating world `z` admit no single spacing, and an
        affine that maps nothing onto world `x` has zero spacing along it.
        """
        data = assign_index(
            xr.DataArray(
                np.arange(3 * 3 * 4, dtype=float).reshape(3, 3, 4),
                dims=["k", "j", "i"],
                coords={"k": k_labels, "j": [0, 1, 2], "i": [0, 1, 2, 3]},
            ),
            np.array(voxel_to_world),
        )

        with pytest.raises(ValueError, match=match):
            plot_napari(data, viewer=make_napari_viewer())

    def test_axis_aligned_voxel_to_world_uses_world_display_by_default(
        self, make_napari_viewer
    ):
        """Axis-aligned data keeps native voxel dims but shows world display labels."""
        data = xr.DataArray(
            np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4),
            dims=["k", "j", "i"],
            coords={"k": [0, 1], "j": [0, 1, 2], "i": [0, 1, 2, 3]},
        )
        data = assign_index(
            data,
            np.diag([0.4, 0.3, 0.25, 1.0]),
        )
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data, viewer=viewer, show_colorbar=False, show_scale_bar=False
        )

        # Both are canonicalized copies of `data`, not the original object.
        xr.testing.assert_identical(layer.metadata["xarray"], data)
        xr.testing.assert_identical(layer.metadata["source_xarray"], data)
        assert tuple(layer.axis_labels) == ("z", "y", "x")
        npt.assert_allclose(layer.scale, [0.4, 0.3, 0.25], rtol=1e-5)
        npt.assert_allclose(layer.translate, [0.0, 0.0, 0.0], rtol=1e-5)
        viewer.close()

    def test_scale_falls_back_to_1_when_no_coords(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """A dim without a coordinate uses scale=1.0 and translate=0.0."""
        da = sample_voxeldata_3d.expand_dims({"channel": 2})
        viewer = make_napari_viewer()
        with pytest.warns(UserWarning, match="'channel' has no coordinate"):
            _, [layer] = plot_napari(
                da, viewer=viewer, show_colorbar=False, show_scale_bar=False
            )

        assert layer.scale[0] == pytest.approx(1.0)
        assert layer.translate[0] == pytest.approx(0.0)
        viewer.close()

    def test_string_coordinate_dim_falls_back_to_scale_1(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """A dim with non-numeric (e.g. string) coordinates uses scale=1.0."""
        da = sample_voxeldata_3d.expand_dims(session=["cp230328a"])
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            da, viewer=viewer, show_colorbar=False, show_scale_bar=False
        )

        assert layer.scale[0] == pytest.approx(1.0)
        assert layer.translate[0] == pytest.approx(0.0)
        viewer.close()

    def test_dim_order_reorders_4d_display_axes(
        self, sample_voxeldata_3dt, make_napari_viewer
    ):
        """`dim_order` reorders the spatial display axes; time is kept first."""
        viewer = make_napari_viewer()
        plot_napari(
            sample_voxeldata_3dt,
            viewer=viewer,
            dim_order=("y", "z", "x"),
            show_colorbar=False,
            show_scale_bar=False,
        )
        # all_dims = (time, k, j, i); requested = (y, z, x), i.e. (j, k, i) on the
        # world-aligned display grid → indices (2, 1, 3),
        # prepended with the time-dim index (0).
        assert tuple(viewer.dims.order) == (0, 2, 1, 3)
        viewer.close()

    @pytest.mark.parametrize(
        "dim_order", [("z", "y", "foo"), ("k", "j", "i"), ("z", "y"), ("z", "z", "x")]
    )
    def test_dim_order_mismatch_raises(
        self, sample_voxeldata_3dt, make_napari_viewer, dim_order
    ):
        """`dim_order` must list every world axis once, by its world name."""
        viewer = make_napari_viewer()
        with pytest.raises(ValueError, match="does not match the displayed axes"):
            plot_napari(
                sample_voxeldata_3dt,
                viewer=viewer,
                dim_order=dim_order,
                show_colorbar=False,
                show_scale_bar=False,
            )
        viewer.close()

    def test_dim_order_names_world_axes_of_oblique_data(self, make_napari_viewer):
        """World names in `dim_order` select world axes, not the input's voxel axes.

        Native `k` runs along world `x` here, so the input is resampled onto a
        world-aligned grid whose native `k` runs along world `z`. Asking for `x`
        as the slider must pick the display axis labeled `x`.
        """
        voxel_to_world = np.array(
            [[0, 0, 0.1, 0], [0, 0.2, 0, 0], [0.3, 0, 0, 0], [0, 0, 0, 1.0]]
        )
        data = create_voxeldata(
            np.random.default_rng(0).random((4, 5, 6)),
            dims=("k", "j", "i"),
            voxel_to_world=voxel_to_world,
        )
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data,
            viewer=viewer,
            dim_order=("x", "z", "y"),
            show_colorbar=False,
            show_scale_bar=False,
        )
        slider_axis = viewer.dims.order[0]
        assert layer.axis_labels[slider_axis] == "x"
        viewer.close()

    def test_default_dim_order_puts_singleton_planar_axis_first(
        self, make_napari_viewer
    ):
        """A singleton spatial axis defaults to a slider, not the canvas.

        Reproduces the napari-side issue reported on #407: a permuted
        voxel-to-world affine can map a data array's singleton native dim (the
        planar acquisition's elevation axis) onto any world axis after resampling
        to an axis-aligned grid, not necessarily the one that ends up last in
        native dim order. Without inferring this, napari's default "last two axes
        are the canvas" convention could put the singleton axis in the canvas.
        """
        # Permutation affine: world z <- native i, world y <- native j,
        # world x <- native k. Native k is the singleton axis, so after resampling
        # to an axis-aligned grid it ends up mapped to world x, and (being native
        # k) it lands first rather than last in native dim order.
        voxel_to_world = np.array(
            [
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        data = create_voxeldata(
            np.arange(1 * 3 * 4, dtype=float).reshape(1, 3, 4),
            dims=("k", "j", "i"),
            voxel_to_world=voxel_to_world,
        )
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data, viewer=viewer, show_colorbar=False, show_scale_bar=False
        )

        singleton_dim = next(
            i
            for i, size in enumerate(layer.metadata["xarray"].sizes.values())
            if size == 1
        )
        assert singleton_dim not in viewer.dims.order[-2:]
        viewer.close()

    def test_dask_labels_stay_lazy_and_use_rgb_lookup_colors(
        self, make_napari_viewer
    ) -> None:
        import dask.array as da

        values = np.zeros((4, 6, 8), dtype=np.int32)
        values[:2] = 10
        values[2:] = 20
        rgb_lookup = {10: [255, 0, 0], 20: [0, 255, 0], 30: [0, 0, 255]}
        labels = create_voxeldata(
            da.from_array(values, chunks=(2, 3, 4)),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            attrs={"rgb_lookup": rgb_lookup},
        )
        viewer = make_napari_viewer()

        _, [layer] = plot_napari(labels, viewer=viewer, layer_type="labels")

        # napari slices the Dask array on demand rather than holding a full copy.
        assert isinstance(layer.data, da.Array)
        npt.assert_array_equal(np.asarray(layer.data), values)
        # Without reading the volume, every `rgb_lookup` id still gets its color.
        for label, rgb in rgb_lookup.items():
            npt.assert_allclose(
                np.atleast_2d(layer.colormap.map(label))[0, :3],
                np.array(rgb) / 255,
                atol=1e-6,
            )
        viewer.close()

    def test_labels_layer_preserves_xarray_metadata(
        self, sample_voxeldata_3dt, make_napari_viewer
    ):
        """Labels layers keep the source DataArray in napari metadata."""
        labels = xr.DataArray(
            (sample_voxeldata_3dt > 0.5).astype(np.int32),
            dims=sample_voxeldata_3dt.dims,
            coords=sample_voxeldata_3dt.coords,
            attrs=sample_voxeldata_3dt.attrs,
        )
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            labels,
            viewer=viewer,
            layer_type="labels",
            show_colorbar=False,
            show_scale_bar=False,
        )

        # `xarray` is the canonicalized copy of `labels`, not the original object.
        xr.testing.assert_identical(layer.metadata["xarray"], labels)
        viewer.close()

    def test_invalid_layer_type_raises(self, sample_voxeldata_3d) -> None:
        """An unknown layer_type is rejected."""
        with pytest.raises(ValueError, match="Unknown layer_type"):
            plot_napari(sample_voxeldata_3d, layer_type="bogus")  # ty: ignore[invalid-argument-type]

    @pytest.mark.parametrize(
        ("dtype", "expected"),
        [
            (np.bool_, Labels),
            (np.int8, Labels),
            (np.int32, Labels),
            (np.uint16, Labels),
            (np.float32, Image),
            (np.float64, Image),
            pytest.param(
                np.complex64,
                Image,
                marks=pytest.mark.filterwarnings("ignore:Complex-valued data"),
            ),
        ],
    )
    @pytest.mark.parametrize("api", ["function", "accessor", "callable_accessor"])
    def test_default_layer_type_follows_dtype(
        self, dtype, expected, api, make_napari_viewer
    ) -> None:
        """Boolean and integer data become Labels layers, other data Image layers."""
        data = create_voxeldata(
            (np.arange(64).reshape(4, 4, 4) % 3).astype(dtype),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )

        viewer = make_napari_viewer()
        if api == "function":
            _, [layer] = plot_napari(data, viewer=viewer)
        elif api == "accessor":
            _, [layer] = data.fusi.plot.napari(viewer=viewer)
        else:
            _, [layer] = data.fusi.plot(viewer=viewer)

        assert type(layer) is expected

    @pytest.mark.parametrize("dtype", [np.int16, np.bool_, np.float32])
    def test_labels_preserve_lazy_data(self, dtype, make_napari_viewer) -> None:
        """Labels retain Dask backing and preserve values when casting is needed."""
        values = (np.arange(64).reshape(4, 4, 4) % 3).astype(dtype)
        data = create_voxeldata(
            da.from_array(values, chunks=(2, 2, 2)),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        )

        _, [layer] = plot_napari(data, viewer=make_napari_viewer(), layer_type="labels")

        assert isinstance(layer.data, da.Array)
        assert layer.data.dtype == (
            values.dtype if np.issubdtype(dtype, np.integer) else np.dtype(np.int32)
        )
        npt.assert_array_equal(layer.data.compute(), values.astype(layer.data.dtype))

    def test_labels_colormap_from_cmap_norm_without_rgb_lookup(
        self, make_napari_viewer
    ) -> None:
        """Without rgb_lookup, each label value takes its color from cmap and norm."""
        cmap = ListedColormap([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        norm = BoundaryNorm([0.5, 1.5, 2.5], cmap.N)
        labels = create_voxeldata(
            np.array([[[0, 1], [2, 0]]], dtype=np.int32),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
            attrs={"cmap": cmap, "norm": norm},
        )

        _, [layer] = plot_napari(labels, viewer=make_napari_viewer())

        colormap = layer.colormap
        assert isinstance(colormap, DirectLabelColormap)
        npt.assert_allclose(colormap.color_dict[1], [1.0, 0.0, 0.0, 1.0])
        npt.assert_allclose(colormap.color_dict[2], [0.0, 0.0, 1.0, 1.0])

    def test_without_voxel_to_world_index_raises(self) -> None:
        """plot_napari raises clearly without a voxel-to-world index."""
        data = xr.DataArray(np.zeros((2, 3, 4)), dims=("k", "j", "i"))

        with pytest.raises(ValueError, match="VoxelToWorldIndex"):
            plot_napari(data)

    def test_non_uniform_spatial_coords_warn(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """Irregular voxel labels warn that napari uses their median spacing."""
        data = assign_index(
            sample_voxeldata_3d.assign_coords(j=[2, 3, 5, 6, 7, 9]),
            sample_voxeldata_3d.vd.voxel_to_world,
        )
        viewer = make_napari_viewer()
        with pytest.warns(UserWarning, match="non-uniform spacing"):
            _, _ = plot_napari(
                data,
                viewer=viewer,
                show_colorbar=False,
                show_scale_bar=False,
            )
        viewer.close()

    def test_image_attrs_cmap_is_forwarded(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """An Image layer uses the colormap named in data.attrs["cmap"]."""
        data = sample_voxeldata_3d.copy()
        data.attrs["cmap"] = "magma"
        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )

        assert layer.colormap.name == "magma"
        viewer.close()

    def test_labels_without_viewer_create_one_and_cast_to_int(
        self, make_napari_viewer, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a viewer, one is created and float labels are cast to integers."""
        # A single 2D slice: singleton `k` restored as a scalar coordinate, matching
        # what `.isel(k=0)` produces from a real 3D VoxelData array.
        labels = create_voxeldata(
            np.array([[[0.0, 1.0], [2.0, 0.0]]], dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            origin=(0.0, 0.0, 0.0),
        ).isel(k=0)
        viewer = make_napari_viewer()
        monkeypatch.setattr("confusius.plotting.napari.napari.Viewer", lambda: viewer)

        created_viewer, [layer] = plot_napari(
            labels,
            viewer=None,
            layer_type="labels",
            show_colorbar=False,
            show_scale_bar=False,
        )

        assert created_viewer is viewer
        layer_data = np.asarray(layer.data)
        assert np.issubdtype(layer_data.dtype, np.integer)
        npt.assert_array_equal(layer_data, [[[0, 1], [2, 0]]])
        viewer.close()

    def test_complex_data_warns_and_plots_magnitude(
        self, sample_voxeldata_iq_3dt, make_napari_viewer
    ):
        """Complex-valued image data is converted to magnitude with a warning."""
        viewer = make_napari_viewer()
        with pytest.warns(UserWarning, match="Complex-valued data"):
            _, [layer] = plot_napari(
                sample_voxeldata_iq_3dt,
                viewer=viewer,
                show_colorbar=False,
                show_scale_bar=False,
            )

        assert np.issubdtype(np.asarray(layer.data).dtype, np.floating)
        npt.assert_allclose(
            np.asarray(layer.data), np.abs(sample_voxeldata_iq_3dt.data)
        )
        viewer.close()

    def test_non_monotonic_coords_are_sorted_before_napari(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """plot_napari sorts non-monotonic spatial coordinates before display.

        Voxel dims may run in either direction and still be valid VoxelData (the
        affine, not coordinate direction, encodes orientation), so reversing `j`/`i`
        keeps `data` valid while still requiring the pre-display sort.
        """
        data = sample_voxeldata_3d.copy().isel(
            j=slice(None, None, -1), i=slice(None, None, -1)
        )

        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            data,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )

        y_sorted = np.sort(_world_coord_1d(data, "y").astype(float))
        x_sorted = np.sort(_world_coord_1d(data, "x").astype(float))
        npt.assert_allclose(
            layer.translate, [1.0, float(y_sorted[0]), float(x_sorted[0])], rtol=1e-5
        )
        result_da = layer.metadata["xarray"]
        assert np.all(np.diff(_world_coord_1d(result_da, "y")) > 0)
        assert np.all(np.diff(_world_coord_1d(result_da, "x")) > 0)
        viewer.close()

    def test_napari_labels_hover_shows_roi_name(self, make_napari_viewer):
        """`plot_napari(layer_type='labels')` makes napari's status bar show ROI names.

        Sets `attrs["roi_labels"]` on a tiny integer label map; calls
        `plot_napari(..., layer_type="labels")`; then directly invokes
        `Labels.get_status` (the function napari calls to populate the status
        bar) at one labelled and one background voxel.
        """
        roi_labels = {7: "somatosensory", 42: "visual"}
        # A single 2D slice: singleton `k` restored as a scalar coordinate, matching
        # what `.isel(k=0)` produces from a real 3D VoxelData array.
        labels = create_voxeldata(
            np.array([[[0, 0, 0, 0], [0, 7, 7, 0], [0, 7, 42, 0], [0, 0, 42, 0]]]),
            dims=("k", "j", "i"),
            spacing=(1.0, 0.5, 0.5),
            origin=(0.0, 0.0, 0.0),
            attrs={"roi_labels": roi_labels},
        ).isel(k=0)

        viewer = make_napari_viewer()
        _, [layer] = plot_napari(
            labels,
            viewer=viewer,
            layer_type="labels",
            show_scale_bar=False,
        )

        # `world=True` means positions are in world coordinates (the same
        # space the user hovers in the canvas).
        # Voxel (y=0.5, x=0.5) holds label 7.
        roi_status = layer.get_status(
            (0.5, 0.5),
            view_direction=np.array([1.0, 0.0]),
            dims_displayed=[0, 1],
            world=True,
        )
        assert "name: somatosensory" in roi_status["coordinates"]

        # Background voxel: NaN row hides the default `[No Properties]` placeholder.
        bg_status = layer.get_status(
            (0.0, 0.0),
            view_direction=np.array([1.0, 0.0]),
            dims_displayed=[0, 1],
            world=True,
        )
        assert "[No Properties]" not in bg_status["coordinates"]
        viewer.close()


class TestDrawNapariLabels:
    """Tests for draw_napari_labels."""

    def test_without_voxel_to_world_index_raises(self) -> None:
        """draw_napari_labels raises clearly without a voxel-to-world index."""
        data = xr.DataArray(np.zeros((2, 3, 4)), dims=("k", "j", "i"))

        with pytest.raises(ValueError, match="VoxelToWorldIndex"):
            draw_napari_labels(data)

    def test_integer_background_remains_image(
        self, sample_voxeldata_3d, make_napari_viewer
    ) -> None:
        """Integer backgrounds support image display settings when drawing ROIs."""
        data = (sample_voxeldata_3d * 100).astype(np.uint16)
        viewer = make_napari_viewer()

        _, labels_layer = draw_napari_labels(
            data, viewer=viewer, contrast_limits=(0, 100)
        )

        image_layer = viewer.layers[0]
        assert isinstance(image_layer, Image)
        npt.assert_array_equal(image_layer.data, data.values)
        npt.assert_allclose(image_layer.contrast_limits, (0, 100))
        assert isinstance(labels_layer, Labels)
        npt.assert_array_equal(labels_layer.data, np.zeros(data.shape, dtype=np.int32))

    def test_labels_scale_translate_match_image(
        self, sample_voxeldata_3d, make_napari_viewer
    ):
        """Labels overlay shares the image layer's world space."""
        viewer = make_napari_viewer()
        _, labels_layer = draw_napari_labels(
            sample_voxeldata_3d,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        # sample_voxeldata_3d: z spacing 0.2, y 0.1, x 0.05; origins 1.0, 2.0, 3.0.
        npt.assert_allclose(labels_layer.scale, [0.2, 0.1, 0.05], rtol=1e-5)
        npt.assert_allclose(labels_layer.translate, [1.0, 2.0, 3.0], rtol=1e-5)
        viewer.close()

    def test_oblique_labels_match_resampled_image_layer(
        self, sample_voxeldata_3d_oblique, make_napari_viewer
    ):
        """Labels overlay uses the same displayed grid as the image layer."""
        viewer = make_napari_viewer()
        _, labels_layer = draw_napari_labels(
            sample_voxeldata_3d_oblique,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        image_layer = viewer.layers[0]

        assert labels_layer.data.shape == image_layer.data.shape
        npt.assert_allclose(labels_layer.scale, image_layer.scale, rtol=1e-5)
        npt.assert_allclose(labels_layer.translate, image_layer.translate, rtol=1e-5)
        assert tuple(labels_layer.axis_labels) == tuple(image_layer.axis_labels)
        painted = np.asarray(labels_layer.data)
        painted[:] = np.where(np.indices(painted.shape)[2] % 2, 7, 3)
        label_map = extract_labels_from_layer(labels_layer, sample_voxeldata_3d_oblique)
        assert label_map.shape[1:] == sample_voxeldata_3d_oblique.shape
        assert has_voxel_to_world_index(label_map)
        display = labels_layer.metadata["xarray"]
        voxel_points = np.stack(
            np.meshgrid(
                *(
                    sample_voxeldata_3d_oblique.coords[d].values
                    for d in ("k", "j", "i")
                ),
                indexing="ij",
            )
        ).reshape(3, -1)
        homogeneous = np.vstack((voxel_points, np.ones(voxel_points.shape[1])))
        display_points = np.linalg.solve(
            display.vd.voxel_to_world,
            sample_voxeldata_3d_oblique.vd.voxel_to_world @ homogeneous,
        )[:3]
        nearest = np.floor(display_points + 0.5).astype(int)
        valid = np.all(
            (nearest >= 0) & (nearest < np.array(painted.shape)[:, None]), axis=0
        )
        expected = np.zeros(voxel_points.shape[1], dtype=np.int32)
        expected[valid] = painted[tuple(nearest[:, valid])]
        expected = expected.reshape(sample_voxeldata_3d_oblique.shape)
        for label in (3, 7):
            npt.assert_array_equal(
                label_map.sel(mask=label), np.where(expected == label, label, 0)
            )
        npt.assert_allclose(
            label_map.vd.voxel_to_world,
            sample_voxeldata_3d_oblique.vd.voxel_to_world,
        )
        viewer.close()

    def test_strips_time_dim_from_labels_shape(
        self, sample_voxeldata_3dt, make_napari_viewer
    ):
        """A reference with a `time` dim produces a spatial-only labels
        layer."""
        viewer = make_napari_viewer()
        _, labels_layer = draw_napari_labels(
            sample_voxeldata_3dt,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        assert labels_layer.data.shape == (4, 6, 8)
        viewer.close()


class TestExtractLabelsFromLayer:
    """Tests for extract_labels_from_layer."""

    @pytest.mark.parametrize("with_metadata", [True, False])
    def test_same_shape_shifted_grid(self, make_napari_viewer, with_metadata) -> None:
        """Equal shapes must not hide a one-voxel physical offset."""
        painted = np.zeros((2, 3, 4), dtype=np.int32)
        painted[:, :, 1] = 3
        painted[:, :, 2] = 7
        display = create_voxeldata(
            painted, dims=("k", "j", "i"), spacing=(1, 1, 1), origin=(0, 0, 0)
        )
        reference = create_voxeldata(
            np.zeros_like(painted),
            dims=("k", "j", "i"),
            spacing=(1, 1, 1),
            origin=(0, 0, 1),
        )
        viewer = make_napari_viewer()
        layer = viewer.add_labels(
            painted, metadata={"xarray": display} if with_metadata else {}
        )
        result = extract_labels_from_layer(layer, reference)
        expected = np.zeros_like(painted)
        if with_metadata:
            expected[:, :, :-1] = painted[:, :, 1:]
        else:
            expected[:] = painted
        for label in (3, 7):
            npt.assert_array_equal(
                result.sel(mask=label), np.where(expected == label, label, 0)
            )
        npt.assert_allclose(result.vd.voxel_to_world, reference.vd.voxel_to_world)
        npt.assert_array_equal(result.coords["i"], reference.coords["i"])

    def test_labels_outside_reference_raise(self, make_napari_viewer) -> None:
        """Out-of-field voxels are background, even when the layer has no zeros."""
        painted = np.full((2, 3, 4), 7, dtype=np.int32)
        display = create_voxeldata(
            painted, dims=("k", "j", "i"), spacing=(1, 1, 1), origin=(0, 0, 0)
        )
        reference = create_voxeldata(
            np.zeros_like(painted),
            dims=("k", "j", "i"),
            spacing=(1, 1, 1),
            origin=(0, 0, 10),
        )
        viewer = make_napari_viewer()
        layer = viewer.add_labels(painted, metadata={"xarray": display})
        with pytest.raises(ValueError, match="No non-zero labels remain"):
            extract_labels_from_layer(layer, reference)

    def test_mismatched_shape_raises(self, sample_voxeldata_3d, make_napari_viewer):
        """A layer without matching grid metadata cannot be positioned safely."""
        viewer = make_napari_viewer()
        layer = viewer.add_labels(np.ones((2, 2, 2), dtype=np.int32))
        with pytest.raises(ValueError, match="shape does not match"):
            extract_labels_from_layer(layer, sample_voxeldata_3d)

    def test_no_labels_raises(self, sample_voxeldata_3d, make_napari_viewer) -> None:
        """An unpainted labels layer has no label map to extract."""
        viewer = make_napari_viewer()
        _, labels_layer = draw_napari_labels(
            sample_voxeldata_3d,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        with pytest.raises(ValueError, match="non-zero labels"):
            extract_labels_from_layer(labels_layer, sample_voxeldata_3d)
        viewer.close()

    def test_multiple_labels_stack_as_sorted_disjoint_slices(
        self, sample_roi_labels, make_napari_viewer
    ) -> None:
        """Each unique non-zero label becomes its own mask slice, sorted ascending."""
        viewer = make_napari_viewer()
        _, [labels_layer] = plot_napari(
            sample_roi_labels,
            viewer=viewer,
            layer_type="labels",
            show_scale_bar=False,
        )

        assert isinstance(labels_layer, Labels)
        result = extract_labels_from_layer(labels_layer, sample_roi_labels)

        # np.unique sorts ascending: motor=3, somatosensory=7, visual=42.
        npt.assert_array_equal(result.coords["mask"].values, [3, 7, 42])
        for label in (3, 7, 42):
            npt.assert_array_equal(
                result.sel(mask=label).values,
                np.where(sample_roi_labels.values == label, label, 0).astype(np.int32),
            )
        viewer.close()

    def test_preserves_spatial_coordinates(
        self, sample_roi_labels, make_napari_viewer
    ) -> None:
        """The extracted label map has the reference's index-backed world coordinates."""
        viewer = make_napari_viewer()
        _, [labels_layer] = plot_napari(
            sample_roi_labels,
            viewer=viewer,
            layer_type="labels",
            show_scale_bar=False,
        )

        assert isinstance(labels_layer, Labels)
        result = extract_labels_from_layer(labels_layer, sample_roi_labels)

        # World coordinates must still be index-derived, not materialized plain
        # arrays (see AGENTS.md: world coordinates are never stored directly).
        assert has_voxel_to_world_index(result)
        for dim in ("z", "y", "x"):
            npt.assert_array_equal(
                result.coords[dim].values, sample_roi_labels.coords[dim].values
            )
        viewer.close()

    def test_drops_time_from_reference(
        self, sample_voxeldata_3dt, sample_roi_labels, make_napari_viewer
    ) -> None:
        """A 4D reference array produces a purely spatial output."""
        viewer = make_napari_viewer()
        _, [labels_layer] = plot_napari(
            sample_roi_labels,
            viewer=viewer,
            layer_type="labels",
            show_scale_bar=False,
        )

        assert isinstance(labels_layer, Labels)
        result = extract_labels_from_layer(labels_layer, sample_voxeldata_3dt)

        assert result.dims == ("mask", "k", "j", "i")
        viewer.close()

    def test_attrs_round_trip_label_metadata(
        self, sample_roi_labels, make_napari_viewer
    ) -> None:
        """Layer name and per-label colors round-trip through napari exactly."""
        viewer = make_napari_viewer()
        _, [labels_layer] = plot_napari(
            sample_roi_labels,
            viewer=viewer,
            layer_type="labels",
            name="hand_drawn",
            show_scale_bar=False,
        )

        assert isinstance(labels_layer, Labels)
        result = extract_labels_from_layer(labels_layer, sample_roi_labels)

        assert result.attrs["long_name"] == "Drawn label map"
        assert result.attrs["labels_layer_name"] == "hand_drawn"
        # Fixture's rgb_lookup must come back exactly via napari's
        # DirectLabelColormap built by build_atlas_cmap_and_norm.
        for label, expected_rgb in sample_roi_labels.attrs["rgb_lookup"].items():
            assert result.attrs["rgb_lookup"][label] == expected_rgb
        viewer.close()
