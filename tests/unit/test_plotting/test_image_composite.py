"""Tests for VolumePlotter.add_composite."""

from typing import Any

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from voxeldata import assign_index

from confusius.plotting import VolumePlotter, plot_composite
from confusius.registration import resample_like
from confusius.xarray import create_voxeldata


def _axes(plotter):
    assert plotter.axes is not None
    return plotter.axes


def _shifted_volume(template: xr.DataArray, shift: float = 0.07) -> xr.DataArray:
    """Return a second volume on the same grid as `template` with shifted values."""
    return template.copy(
        data=np.roll(template.values, shift=1, axis=-1) + shift
    ).rename("moving")


def _shift_voxeldata_origin(data: xr.DataArray, *, x_shift: float) -> xr.DataArray:
    """Return `data` on the same voxel grid but shifted in world `x`."""
    affine = data.vd.voxel_to_world.copy()
    affine[2, 3] += x_shift
    return assign_index(data.copy(), affine)


class TestAddCompositeChannels:
    """Verify the red/cyan channel mapping."""

    def test_red_channel_tracks_data1_cyan_tracks_data2(
        self, sample_voxeldata_3d: xr.DataArray, matplotlib_pyplot
    ):
        """Red is the normalized first volume; green and blue are the second."""
        data1 = sample_voxeldata_3d
        data2 = _shifted_volume(data1)

        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="per_slice"
        )

        slice1 = data1.isel(k=0).values.astype(float)
        slice2 = data2.isel(k=0).values.astype(float)

        def _norm(arr):
            lo, hi = arr.min(), arr.max()
            return (arr - lo) / (hi - lo) if hi > lo else np.zeros_like(arr)

        rgb = _axes(plotter)[0, 0].collections[0].get_array()
        assert rgb.shape == (data1.sizes["j"], data1.sizes["i"], 3)
        npt.assert_allclose(rgb[..., 0], _norm(slice1), atol=1e-6)
        npt.assert_allclose(rgb[..., 1], _norm(slice2), atol=1e-6)
        npt.assert_allclose(rgb[..., 2], _norm(slice2), atol=1e-6)


class TestAddCompositeResample:
    """Verify the resample=True grid-alignment behaviour."""

    def test_resamples_data2_onto_data1_grid(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """resample=True draws the second volume resampled onto the first's grid."""
        data1 = sample_voxeldata_3d
        data2 = create_voxeldata(
            np.linspace(0, 1, 3 * 4 * 5).reshape(3, 4, 5),
            dims=["k", "j", "i"],
            spacing=(0.3, 0.2, 0.1),
            origin=(1.05, 2.0, 3.0),
        )

        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=True
        )

        rgb0 = _axes(plotter)[0, 0].collections[0].get_array()
        assert rgb0.shape == (data1.sizes["j"], data1.sizes["i"], 3)

        expected_data2 = resample_like(data2, data1, np.eye(4))
        expected_cyan = expected_data2.values.astype(float)
        expected_cyan = (expected_cyan - expected_cyan.min()) / (
            expected_cyan.max() - expected_cyan.min()
        )
        npt.assert_allclose(rgb0[..., 1], expected_cyan[0], atol=1e-6)
        npt.assert_allclose(rgb0[..., 2], expected_cyan[0], atol=1e-6)

        rendered = [ax for ax in _axes(plotter).ravel() if ax.collections]
        assert len(rendered) == data1.sizes["k"]

    def test_resample_false_shape_mismatch_raises(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Without resampling, volumes of different shapes are rejected."""
        data2 = sample_voxeldata_3d.isel(i=slice(0, 4))
        with pytest.raises(ValueError, match="share shape"):
            VolumePlotter(slice_mode="z").add_composite(
                sample_voxeldata_3d, data2, resample=False
            )

    def test_resample_false_coord_mismatch_raises_by_default(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Without resampling, a second volume on a shifted grid is rejected."""
        data1 = sample_voxeldata_3d
        data2 = _shift_voxeldata_origin(data1, x_shift=0.5)
        with pytest.raises(ValueError, match="does not match"):
            VolumePlotter(slice_mode="z").add_composite(data1, data2, resample=False)

    @pytest.mark.parametrize(
        ("x_shift", "kwargs"),
        [(1e-11, {}), (0.5, {"atol": 1.0})],
        ids=["drift_below_default_atol", "shift_below_widened_atol"],
    )
    def test_resample_false_draws_tolerated_shift_on_data1_grid(
        self, sample_voxeldata_3d, matplotlib_pyplot, x_shift, kwargs
    ):
        """A grid shift within `atol` is accepted and drawn on the first volume's grid.

        The first volume's 8 voxels of 0.05 mm start at x = 3, so its cell edges
        span 2.975 to 3.375 whatever the second volume's shift.
        """
        data2 = _shift_voxeldata_origin(sample_voxeldata_3d, x_shift=x_shift)

        plotter = VolumePlotter(slice_mode="z").add_composite(
            sample_voxeldata_3d, data2, resample=False, **kwargs
        )

        assert _axes(plotter).ravel()[0].get_xlim() == pytest.approx((2.975, 3.375))


class TestAddCompositeResampleKwargs:
    """Verify resample_kwargs fill behaviour."""

    @pytest.fixture
    def narrow_data2(self, sample_voxeldata_3d):
        """data2 that covers only a sub-region of data1's grid."""
        # Cover only data1's four central `i` columns (x from 3.1 to 3.25), forcing
        # out-of-FOV voxels on resample.
        data2 = create_voxeldata(
            np.full((4, 6, 4), fill_value=5.0),
            dims=["k", "j", "i"],
            spacing=(0.2, 0.1, 0.05),
            origin=(1.0, 2.0, 3.1),
        )
        return sample_voxeldata_3d, data2

    def test_default_fill_is_data2_min(self, narrow_data2, matplotlib_pyplot):
        """Out-of-FOV cyan voxels default to data2.min(), not 0."""
        data1, data2 = narrow_data2
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=True, normalize_strategy="shared"
        )
        # data2 is constant 5.0, so data2.min() == 5.0. Out-of-FOV voxels should
        # be filled with 5.0, meaning the cyan channel is uniform (not bright).
        # Under shared normalisation the range spans [data1.min(), 5.0]; the
        # fill value 5.0 normalises to 1.0, so no cyan voxel should exceed the
        # cyan contribution from in-FOV data2 voxels.
        rgb0 = _axes(plotter)[0, 0].collections[0].get_array()
        # Cyan channel (G == B). All voxels in data2 have the same value (5.0),
        # so after normalisation the cyan channel should be uniform at 1.0.
        npt.assert_allclose(rgb0[..., 1], 1.0, atol=1e-5)

    def test_explicit_fill_value_overrides_default(
        self, narrow_data2, matplotlib_pyplot
    ):
        """Explicit fill_value in resample_kwargs is respected."""
        data1, data2 = narrow_data2
        # Passing fill_value=0.0 explicitly should fill out-of-FOV with 0.0.
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1,
            data2,
            resample=True,
            normalize_strategy="shared",
            resample_kwargs={"fill_value": 0.0},
        )
        rgb0 = _axes(plotter)[0, 0].collections[0].get_array()
        # The shared range is [0.0, 5.0]: the fill value normalises to 0 outside
        # data2's four central columns and data2's constant 5.0 to 1 inside them.
        npt.assert_allclose(
            rgb0[..., 1], np.tile([0, 0, 1, 1, 1, 1, 0, 0], (6, 1)), atol=1e-6
        )


class TestAddCompositeNormalize:
    """Verify the per_volume, per_slice, and shared normalisation modes."""

    @pytest.fixture
    def lopsided_pair(self, sample_voxeldata_3d):
        """Pair where the last z-slice is much brighter than the rest."""
        data1 = sample_voxeldata_3d.copy()
        boosted = data1.values.copy()
        boosted[:-1] *= 0.05
        boosted[-1] += 10.0
        data1 = data1.copy(data=boosted)
        return data1, data1.copy()

    def test_per_volume_preserves_dim_slices(self, lopsided_pair, matplotlib_pyplot):
        """Per-volume normalisation keeps dim slices dim relative to the brightest."""
        data1, data2 = lopsided_pair
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="per_volume"
        )

        # The dim slices share the same volume-wide normalisation, so their max
        # in the red channel should stay well below 1.0.
        dim_max = max(
            float(_axes(plotter).ravel()[i].collections[0].get_array()[..., 0].max())
            for i in range(data1.sizes["k"] - 1)
        )
        bright_max = float(
            _axes(plotter)
            .ravel()[data1.sizes["k"] - 1]
            .collections[0]
            .get_array()[..., 0]
            .max()
        )
        assert dim_max < 0.2
        assert bright_max == pytest.approx(1.0, abs=1e-6)

    def test_per_slice_saturates_every_slice(self, lopsided_pair, matplotlib_pyplot):
        """Per-slice normalisation stretches every slice to its own maximum."""
        data1, data2 = lopsided_pair
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="per_slice"
        )
        for i in range(data1.sizes["k"]):
            rgb = _axes(plotter).ravel()[i].collections[0].get_array()
            assert float(rgb[..., 0].max()) == pytest.approx(1.0, abs=1e-6)

    def test_shared_uses_one_range(self, sample_voxeldata_3d, matplotlib_pyplot):
        """Shared normalisation scales both volumes by their joint range."""
        # data1 covers [0, 1]; data2 covers [0, 4]. With shared normalisation
        # both volumes share the same [0, 4] denominator, so data1 should max
        # out near 0.25 in the red channel and data2 near 1.0 in green/blue.
        data1 = xr.DataArray(
            np.linspace(0, 1, 4 * 6 * 8).reshape(4, 6, 8),
            dims=sample_voxeldata_3d.dims,
            coords=sample_voxeldata_3d.coords,
            attrs=sample_voxeldata_3d.attrs,
        )
        data2 = xr.DataArray(
            np.linspace(0, 4, 4 * 6 * 8).reshape(4, 6, 8),
            dims=sample_voxeldata_3d.dims,
            coords=sample_voxeldata_3d.coords,
            attrs=sample_voxeldata_3d.attrs,
        )
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="shared"
        )
        red_max = max(
            float(_axes(plotter).ravel()[i].collections[0].get_array()[..., 0].max())
            for i in range(data1.sizes["k"])
        )
        cyan_max = max(
            float(_axes(plotter).ravel()[i].collections[0].get_array()[..., 1].max())
            for i in range(data1.sizes["k"])
        )
        assert red_max == pytest.approx(0.25, abs=1e-6)
        assert cyan_max == pytest.approx(1.0, abs=1e-6)

    def test_shared_raises_when_no_finite_values(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """Shared normalisation needs at least one finite value to define a range."""
        data1 = sample_voxeldata_3d.copy(
            data=np.full(sample_voxeldata_3d.shape, -np.inf)
        )
        data2 = sample_voxeldata_3d.copy(
            data=np.full(sample_voxeldata_3d.shape, np.nan)
        )
        with pytest.raises(ValueError, match="no finite"):
            VolumePlotter(slice_mode="z").add_composite(
                data1, data2, resample=False, normalize_strategy="shared"
            )

    @pytest.mark.parametrize(
        "normalize_strategy", ["per_volume", "per_slice", "shared"]
    )
    def test_neg_inf_background_does_not_propagate_nan(
        self, sample_voxeldata_3d, matplotlib_pyplot, normalize_strategy
    ):
        """A -inf background voxel leaves every drawn channel finite and in [0, 1]."""
        # db_scale maps zero/negative voxels to -inf (background in power-Doppler
        # data). All three normalisation strategies must exclude -inf from the
        # min/max bounds instead of letting it turn every pixel into nan.
        base1 = sample_voxeldata_3d.copy()
        base1.values[0, 0, 0] = 0.0
        base2 = _shifted_volume(sample_voxeldata_3d)
        base2.values[0, 0, 0] = 0.0
        data1 = base1.fusi.scale.db()
        data2 = base2.fusi.scale.db()

        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy=normalize_strategy
        )
        for ax in _axes(plotter).ravel():
            rgb = ax.collections[0].get_array()
            assert np.isfinite(rgb).all()
            assert rgb.min() >= 0.0
            assert rgb.max() <= 1.0

    @pytest.mark.parametrize("slice_mode", ["z", "pose"])
    @pytest.mark.parametrize("resample_interpolation", ["linear", "bspline"])
    def test_neg_inf_voxel_does_not_spread_when_resampled(
        self, matplotlib_pyplot, slice_mode, resample_interpolation
    ):
        """One -inf voxel of an oblique volume leaves every drawn channel finite.

        Interpolating a -inf voxel (zero power in dB) turns its neighbours into NaN,
        or the whole panel with B-splines.
        """
        values = np.linspace(1, 100, 144).reshape(1, 1, 12, 12)
        values[0, 0, 6, 6] = 0
        data = (
            create_voxeldata(
                values,
                dims=("pose", "k", "j", "i"),
                pose=[0],
                voxel_to_world=np.eye(4)[None],
            )
            .vd.rotate(20, "z")
            .fusi.scale.db()
        )
        if slice_mode == "z":
            data = data.isel(pose=0)

        plotter = plot_composite(
            data,
            data,
            resample=False,
            slice_mode=slice_mode,
            resample_interpolation=resample_interpolation,
        )

        rgb = np.asarray(_axes(plotter)[0, 0].collections[0].get_array())
        assert np.isfinite(rgb).all()
        assert rgb.min() == 0
        assert 0.9 < rgb.max() <= 1


class TestAddCompositeAutoInterpolation:
    """`resample_interpolation="auto"` follows the input dtypes of both volumes."""

    @pytest.mark.parametrize("normalize_strategy", ["per_volume", "shared"])
    def test_draws_integer_poses_with_nearest(
        self, matplotlib_pyplot, normalize_strategy
    ):
        """Normalizing to float does not switch integer panels to linear.

        Nearest-neighbour resampling of a 0/1 volume can only draw 0 and 1.
        """
        values = np.zeros((1, 12, 12), dtype=np.int16)
        values[0, 4:8, 4:8] = 1
        pose = create_voxeldata(values, dims=("k", "j", "i"), voxel_to_world=np.eye(4))
        data = create_voxeldata(
            np.stack([values, values]),
            dims=("pose", "k", "j", "i"),
            pose=[0, 1],
            voxel_to_world=np.stack(
                [pose.vd.rotate(angle, "z").vd.voxel_to_world for angle in (20, 30)]
            ),
        )

        plotter = plot_composite(
            data,
            data,
            resample=False,
            slice_mode="pose",
            normalize_strategy=normalize_strategy,
        )

        for ax in _axes(plotter).ravel()[:2]:
            rgb = np.asarray(ax.collections[0].get_array())
            npt.assert_array_equal(np.unique(rgb), [0, 1])

    def test_resamples_mixed_dtypes_alike(self, matplotlib_pyplot):
        """An integer and a float copy of the same volume composite to pure gray.

        Resampling each volume with its own method would add red/cyan fringes that
        look like misalignment.
        """
        values = np.zeros((1, 12, 12), dtype=np.int32)
        values[0, 4:8, 4:8] = 1  # Blended values must not be cut back to integers.
        data = create_voxeldata(
            values, dims=("k", "j", "i"), voxel_to_world=np.eye(4)
        ).vd.rotate(20, "z")

        plotter = plot_composite(data, data.astype(np.float64), slice_mode="z")

        rgb = np.asarray(_axes(plotter)[0, 0].collections[0].get_array())
        assert rgb[..., 0].max() == 1
        assert ((rgb > 0.1) & (rgb < 0.9)).any()  # Edges are blended, not nearest.
        npt.assert_allclose(rgb[..., 0], rgb[..., 1], atol=1e-12)

    @pytest.mark.parametrize("normalize_strategy", ["per_volume", "shared"])
    def test_pose_fill_value_is_normalized(self, matplotlib_pyplot, normalize_strategy):
        """`resample_fill_value` is in data units, so filling with the minimum is black."""
        values = np.linspace(10, 11, 144).reshape(1, 1, 12, 12)
        data = create_voxeldata(
            values,
            dims=("pose", "k", "j", "i"),
            pose=[0],
            voxel_to_world=np.eye(4)[None],
        ).vd.rotate(20, "z")

        plotter = plot_composite(
            data,
            data,
            resample=False,
            slice_mode="pose",
            normalize_strategy=normalize_strategy,
            resample_fill_value=10,
        )

        rgb = np.asarray(_axes(plotter)[0, 0].collections[0].get_array())
        npt.assert_array_equal(rgb[0, 0], 0)  # Corner outside the field of view.
        assert 0.9 < rgb.max() <= 1


class TestAddCompositeValidation:
    """Validation guards on add_composite inputs."""

    def test_rejects_time_dim(self, sample_voxeldata_3dt, matplotlib_pyplot):
        """add_composite rejects a volume with an unreduced time dimension."""
        spatial = sample_voxeldata_3dt.isel(time=0).drop_vars("time")
        with pytest.raises(ValueError, match="time"):
            VolumePlotter(slice_mode="z").add_composite(sample_voxeldata_3dt, spatial)

    def test_requires_slice_mode_dim(self, sample_voxeldata_3d, matplotlib_pyplot):
        """add_composite rejects a slice_mode that is not a dimension of the data."""
        with pytest.raises(ValueError, match="slice_mode"):
            VolumePlotter(slice_mode="t").add_composite(
                sample_voxeldata_3d, sample_voxeldata_3d
            )

    def test_invalid_normalize_raises(self, sample_voxeldata_3d, matplotlib_pyplot):
        """add_composite rejects an unknown normalisation strategy."""
        with pytest.raises(ValueError, match="normalization strategy"):
            VolumePlotter(slice_mode="z").add_composite(
                sample_voxeldata_3d,
                sample_voxeldata_3d,
                resample=False,
                normalize_strategy="foo",  # ty: ignore[invalid-argument-type]
            )


def _create_deterministic_composite_pair():
    """Deterministic 3D volume pair designed to differentiate normalisation modes.

    `data1` carries a per-slice intensity ramp so dim slices stay dim under
    `per_volume` but saturate under `per_slice`. `data2` covers an absolute
    range several times wider than `data1`'s, so `shared` compresses `data1`
    while `per_volume` does not.
    """
    rng = np.random.default_rng(42)
    shape = (4, 6, 8)
    # Per-slice intensity scaling: max(data1) = 1.0 only on slice 2; the other
    # slices peak at 0.1, 0.3, and 0.05 respectively.
    base1 = rng.random(shape)
    per_slice_scale = np.array([0.1, 0.3, 1.0, 0.05])
    data1 = create_voxeldata(
        base1 * per_slice_scale[:, None, None],
        dims=["k", "j", "i"],
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
        name="fixed",
    )

    # data2 spans roughly [0, 4] — about 4x data1's full-volume range — so the
    # shared scale compresses data1 noticeably while data2 stays bright.
    base2 = rng.random(shape)
    data2 = create_voxeldata(
        base2 * 4.0,
        dims=["k", "j", "i"],
        spacing=(0.1, 0.05, 0.05),
        origin=(0.0, 0.0, 0.0),
        name="moving",
    )
    return data1, data2


class TestPlotComposite:
    """Tests for the top-level plot_composite helper."""

    @pytest.mark.parametrize(("slice_mode", "voxel_dim"), [("z", "k"), ("y", "j")])
    def test_draws_one_normalized_panel_per_slice(
        self, sample_voxeldata_3d, matplotlib_pyplot, slice_mode, voxel_dim
    ):
        """plot_composite draws each slice along slice_mode, normalized per volume."""
        plotter = plot_composite(
            sample_voxeldata_3d,
            _shifted_volume(sample_voxeldata_3d),
            resample=False,
            slice_mode=slice_mode,
        )

        assert plotter.slice_mode == slice_mode
        values = sample_voxeldata_3d.values
        normalized = sample_voxeldata_3d.copy(
            data=(values - values.min()) / (values.max() - values.min())
        )
        rendered = [ax for ax in _axes(plotter).ravel() if ax.collections]
        assert len(rendered) == sample_voxeldata_3d.sizes[voxel_dim]
        for index, ax in enumerate(rendered):
            npt.assert_allclose(
                ax.collections[0].get_array()[..., 0],
                normalized.isel({voxel_dim: index}).values,
                atol=1e-6,
            )

    def test_rejects_time_dim(self, sample_voxeldata_3dt, matplotlib_pyplot):
        """plot_composite rejects volumes with an unreduced time dimension."""
        with pytest.raises(ValueError, match="time"):
            plot_composite(sample_voxeldata_3dt, sample_voxeldata_3dt)

    def test_default_slice_mode_uses_singleton_world_dim_for_planar_data(
        self, planar_voxeldata, matplotlib_pyplot
    ):
        """plot_composite defaults to the plane-normal world axis for 2D scans."""
        plotter = plot_composite(planar_voxeldata, planar_voxeldata, resample=False)

        assert plotter.slice_mode == "x"


class TestAddCompositeVisualRegression:
    """Visual regression tests for VolumePlotter.add_composite."""

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_add_composite_per_volume_normalize(self, matplotlib_pyplot):
        """Baseline test for per-volume normalisation (the default)."""
        data1, data2 = _create_deterministic_composite_pair()
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="per_volume"
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_add_composite_per_slice_normalize(self, matplotlib_pyplot):
        """Baseline test for per-slice normalisation."""
        data1, data2 = _create_deterministic_composite_pair()
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="per_slice"
        )
        return plotter.figure

    @pytest.mark.mpl_image_compare(
        baseline_dir="baseline",
        tolerance=0,
        savefig_kwargs={"facecolor": "auto"},
    )
    def test_add_composite_shared_normalize(self, matplotlib_pyplot):
        """Baseline test for shared (joint) normalisation."""
        data1, data2 = _create_deterministic_composite_pair()
        plotter = VolumePlotter(slice_mode="z").add_composite(
            data1, data2, resample=False, normalize_strategy="shared"
        )
        return plotter.figure


class TestCompositeAccessor:
    """Tests for the `data.fusi.plot.composite()` accessor wrapper."""

    def test_accessor_forwards_arguments_to_plot_composite(
        self, sample_voxeldata_3d, matplotlib_pyplot
    ):
        """The accessor draws the same panels as plot_composite with its arguments."""
        data2 = _shifted_volume(sample_voxeldata_3d, shift=3.0)
        kwargs: dict[str, Any] = {
            "resample": False,
            "normalize_strategy": "shared",
            "slice_mode": "y",
        }

        via_accessor = sample_voxeldata_3d.fusi.plot.composite(data2, **kwargs)
        via_function = plot_composite(sample_voxeldata_3d, data2, **kwargs)

        assert via_accessor.slice_mode == "y"
        for actual, expected in zip(
            _axes(via_accessor).ravel(), _axes(via_function).ravel(), strict=True
        ):
            assert len(actual.collections) == len(expected.collections)
            for drawn, reference in zip(
                actual.collections, expected.collections, strict=True
            ):
                npt.assert_array_equal(drawn.get_array(), reference.get_array())
