"""Tests for fUSI seed-based connectivity maps."""

import numpy as np
import pytest
import xarray as xr
from scipy.stats import pearsonr

from confusius.connectivity import SeedBasedMaps
from confusius.signal import clean


def test_seed_maps_match_pearson_reference(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """A seed map agrees with `scipy.stats.pearsonr` at a voxel."""
    mapper = SeedBasedMaps(seed_masks=sample_roi_labels).fit(sample_voxeldata_3dt)

    seed = mapper.seed_signals_.sel(region=3).values
    voxel = sample_voxeldata_3dt.isel(k=0, j=0, i=0).values
    expected, _ = pearsonr(seed, voxel)

    assert mapper.maps_.dims == ("region", "k", "j", "i")
    np.testing.assert_allclose(mapper.maps_.sel(region=3).isel(k=0, j=0, i=0), expected)


def test_seed_maps_support_stacked_labels(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Stacked seed masks preserve their region names."""
    labels = xr.concat(
        [
            (sample_roi_labels == 3).astype(np.int32),
            (sample_roi_labels == 7).astype(np.int32),
        ],
        dim=xr.IndexVariable("mask", ["motor", "somatosensory"]),
    )

    mapper = SeedBasedMaps(seed_masks=labels).fit(sample_voxeldata_3dt)

    np.testing.assert_array_equal(mapper.maps_.region, ["motor", "somatosensory"])


def test_seed_maps_preserve_world_coord_units(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """`maps_` keeps the same world-space `units` as the input data.

    Regression test: `xr.where(cond, x, y)` only restores coordinate attrs from `x`,
    not `y`. `_compute_correlation_maps` used to pass the scalar fill value as `x` and
    the real VoxelData array as `y`, which silently dropped `units` from every world
    coordinate's `.attrs` (though the `VoxelToWorldIndex`'s own `units` survived
    untouched). Checks both the authoritative `.vd.world_units` and the cosmetic
    `.attrs` copy that external tools may read.
    """
    mapper = SeedBasedMaps(seed_masks=sample_roi_labels).fit(sample_voxeldata_3dt)

    assert mapper.maps_.vd.world_units == sample_voxeldata_3dt.vd.world_units
    for name in ("z", "y", "x"):
        assert (
            mapper.maps_.coords[name].attrs == sample_voxeldata_3dt.coords[name].attrs
        )


def test_precomputed_seed_signal_matches_mask_seed(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Precomputed seed signals yield the corresponding connectivity map."""
    mask_mapper = SeedBasedMaps(seed_masks=sample_roi_labels).fit(sample_voxeldata_3dt)
    signal_mapper = SeedBasedMaps(seed_signals=mask_mapper.seed_signals_).fit(
        sample_voxeldata_3dt
    )

    xr.testing.assert_allclose(signal_mapper.maps_, mask_mapper.maps_)


def test_seed_maps_apply_mask(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Voxels outside a fUSI mask are zero after map reconstruction."""
    mask = sample_roi_labels > 0

    mapper = SeedBasedMaps(seed_masks=sample_roi_labels, mask=mask).fit(
        sample_voxeldata_3dt
    )

    assert np.all(mapper.maps_.values[:, ~mask.values] == 0.0)


def test_masked_stacked_seed_masks_match_masked_labels(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Stacked seed masks and integer labels give the same maps under a fUSI mask."""
    mask = sample_roi_labels > 0
    stacked = xr.concat(
        [
            (sample_roi_labels == 3).astype(np.int32),
            (sample_roi_labels == 7).astype(np.int32),
        ],
        dim=xr.IndexVariable("mask", ["motor", "somatosensory"]),
    )

    stacked_maps = (
        SeedBasedMaps(seed_masks=stacked, mask=mask).fit(sample_voxeldata_3dt).maps_
    )
    label_maps = (
        SeedBasedMaps(seed_masks=sample_roi_labels, mask=mask)
        .fit(sample_voxeldata_3dt)
        .maps_.sel(region=[3, 7])
    )

    np.testing.assert_array_equal(stacked_maps.region, ["motor", "somatosensory"])
    np.testing.assert_allclose(stacked_maps.values, label_maps.values)


def test_seed_maps_keep_dask_results_lazy(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Dask-backed fUSI inputs produce lazy maps."""
    mapper = SeedBasedMaps(seed_masks=sample_roi_labels).fit(
        sample_voxeldata_3dt.chunk({"time": 2})
    )

    assert hasattr(mapper.maps_.data, "chunks")


def test_seed_maps_apply_cleaning(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Cleaning produces the same maps as explicitly cleaned fUSI data."""
    expected = SeedBasedMaps(seed_masks=sample_roi_labels).fit(
        clean(sample_voxeldata_3dt, detrend_order=1)
    )
    actual = SeedBasedMaps(
        seed_masks=sample_roi_labels,
        clean_kwargs={"detrend_order": 1},
    ).fit(sample_voxeldata_3dt)

    xr.testing.assert_allclose(actual.maps_, expected.maps_)


def test_seed_maps_require_a_seed(sample_voxeldata_3dt: xr.DataArray) -> None:
    """Exactly one seed source is required."""
    with pytest.raises(ValueError, match="neither"):
        SeedBasedMaps().fit(sample_voxeldata_3dt)


def test_seed_maps_reject_multiple_seed_sources(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Masks and precomputed signals cannot be supplied together."""
    signals = xr.DataArray(
        np.ones(sample_voxeldata_3dt.sizes["time"]),
        dims="time",
        coords={"time": sample_voxeldata_3dt.time},
    )

    with pytest.raises(ValueError, match="both"):
        SeedBasedMaps(seed_masks=sample_roi_labels, seed_signals=signals).fit(
            sample_voxeldata_3dt
        )


def test_seed_maps_reject_non_integer_labels(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Seed labels must have integer dtype."""
    with pytest.raises(TypeError, match="integer dtype"):
        SeedBasedMaps(seed_masks=sample_roi_labels.astype(float)).fit(
            sample_voxeldata_3dt
        )


def test_seed_maps_reject_missing_spatial_coordinate(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """Input data must retain all fUSI spatial coordinates."""
    invalid = sample_voxeldata_3dt.drop_vars("k")

    with pytest.raises(
        ValueError, match="Missing required coordinate for dimension 'k'"
    ):
        SeedBasedMaps(seed_masks=sample_roi_labels).fit(invalid)


def test_seed_maps_validate_precomputed_signal_time_coordinate(
    sample_voxeldata_3dt: xr.DataArray,
) -> None:
    """Precomputed signals must share the fUSI time coordinate."""
    signals = xr.DataArray(
        np.ones(sample_voxeldata_3dt.sizes["time"]),
        dims="time",
        coords={"time": sample_voxeldata_3dt.time + 1.0},
    )

    with pytest.raises(ValueError, match="time coordinates"):
        SeedBasedMaps(seed_signals=signals).fit(sample_voxeldata_3dt)


@pytest.mark.parametrize(
    ("signals", "message"),
    [
        (lambda data: xr.DataArray(np.ones(2), dims="region"), "must have a 'time'"),
        (
            lambda data: xr.DataArray(
                np.ones((data.sizes["time"], 2, 2)),
                dims=("time", "region", "extra"),
                coords={"time": data.time},
            ),
            "unexpected dimensions",
        ),
        (
            lambda data: xr.DataArray(np.ones(data.sizes["time"] + 1), dims="time"),
            "timepoints",
        ),
        (
            lambda data: xr.DataArray(
                np.ones(data.sizes["time"]),
                dims="time",
                coords={"time": data.time},
            ).chunk({"time": 2}),
            "chunked",
        ),
    ],
)
def test_seed_maps_validate_precomputed_signal_shape(
    sample_voxeldata_3dt: xr.DataArray,
    signals,
    message: str,
) -> None:
    """Precomputed seed signals must have compatible time and feature dimensions."""
    with pytest.raises(ValueError, match=message):
        SeedBasedMaps(seed_signals=signals(sample_voxeldata_3dt)).fit(
            sample_voxeldata_3dt
        )


@pytest.mark.parametrize("seeds_have_data_transforms", [False, True])
def test_seed_maps_merge_mask_and_data_transforms(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
    seeds_have_data_transforms: bool,
) -> None:
    """Masks and data with different space transforms fit and keep both."""
    brain = np.eye(4)
    brain[:3, 3] = [1.0, 2.0, 3.0]
    atlas = np.diag([2.0, 2.0, 2.0, 1.0])
    data = sample_voxeldata_3dt.vd.assign_transforms(brain=brain)
    seeds = (
        sample_roi_labels.vd.assign_transforms(brain=brain)
        if seeds_have_data_transforms
        else sample_roi_labels
    )
    mask = (sample_roi_labels > 0).vd.assign_transforms(atlas=atlas)

    mapper = SeedBasedMaps(seed_masks=seeds, mask=mask).fit(data)
    reference = SeedBasedMaps(
        seed_masks=sample_roi_labels, mask=sample_roi_labels > 0
    ).fit(sample_voxeldata_3dt)

    np.testing.assert_allclose(mapper.maps_.values, reference.maps_.values)
    assert sorted(mapper.maps_.vd.transforms) == ["atlas", "brain"]
    np.testing.assert_allclose(mapper.maps_.vd.transforms["brain"], brain)
    np.testing.assert_allclose(mapper.maps_.vd.transforms["atlas"], atlas)


def test_seed_maps_reject_clashing_mask_and_data_transforms(
    sample_voxeldata_3dt: xr.DataArray,
    sample_roi_labels: xr.DataArray,
) -> None:
    """A mask and data with different transforms to one space raise."""
    shifted = np.eye(4)
    shifted[:3, 3] = [1.0, 2.0, 3.0]
    data = sample_voxeldata_3dt.vd.assign_transforms(brain=np.eye(4))
    mask = (sample_roi_labels > 0).vd.assign_transforms(brain=shifted)

    with pytest.raises(ValueError, match=r"different space transforms to \['brain'\]"):
        SeedBasedMaps(seed_masks=sample_roi_labels, mask=mask).fit(data)
