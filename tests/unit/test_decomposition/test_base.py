"""Tests for the behavior shared by every `confusius.decomposition` estimator.

Masking, reconstruction, and input validation are implemented once in the shared base
class. Tests that depend on each estimator's own `fit` are parametrized over PCA,
FastICA, and NMF through the `decomposer_class` fixture; pure input validation runs
once, through PCA.
"""

import numpy as np
import pytest
import xarray as xr
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.exceptions import NotFittedError

from confusius.decomposition import PCA
from confusius.xarray import create_voxeldata

FIT_KWARGS = {"n_components": 3, "random_state": 0}
"""Constructor arguments under which every estimator converges on the test volume."""


def test_masked_fit_matches_sklearn_on_masked_voxels(
    decomposer_class, reference_class, decomposition_volume
):
    """A masked fit equals scikit-learn on the masked voxels, with zeros elsewhere."""
    mask = xr.zeros_like(decomposition_volume.isel(time=0, drop=True), dtype=bool)
    # Irregular on purpose: a slab alone could not reveal a wrong flattening order.
    mask.values[:2] = True
    mask.values[3, 1, ::2] = True
    inside = mask.values
    X_masked = decomposition_volume.values[:, inside]

    model = decomposer_class(**FIT_KWARGS, mode="temporal", mask=mask)
    signals = model.fit_transform(decomposition_volume)
    reconstructed = model.inverse_transform(signals)
    # Built from the wrapper's own hyperparameters, since FastICA's defaults differ
    # from scikit-learn's.
    wrapper_only = ("mask", "mode")
    reference = reference_class(
        **{k: v for k, v in model.get_params().items() if k not in wrapper_only}
    ).fit(X_masked)
    reference_signals = reference.transform(X_masked)

    assert model.n_features_in_ == X_masked.shape[1]
    np.testing.assert_allclose(signals.values, reference_signals)
    np.testing.assert_allclose(model.maps_.values[:, inside], reference.components_)
    np.testing.assert_array_equal(model.maps_.values[:, ~inside], 0.0)
    # Temporal NMF does not center the data, so it has no mean to compare.
    if hasattr(reference, "mean_"):
        np.testing.assert_allclose(model.mean_.values[inside], reference.mean_)
        np.testing.assert_array_equal(model.mean_.values[~inside], 0.0)
    np.testing.assert_allclose(
        reconstructed.values[:, inside],
        reference.inverse_transform(reference_signals),
    )
    np.testing.assert_array_equal(reconstructed.values[:, ~inside], 0.0)


@pytest.mark.parametrize("mode", ["temporal", "spatial"])
def test_inverse_transform_restores_fitted_geometry_and_metadata(
    decomposer_class, decomposition_volume, mode
):
    """Reconstructions carry the fitted data's dims, coordinates, name, and attrs."""
    model = decomposer_class(**FIT_KWARGS, mode=mode)

    reconstructed = model.inverse_transform(model.fit_transform(decomposition_volume))

    assert reconstructed.dims == decomposition_volume.dims
    assert reconstructed.name == decomposition_volume.name
    assert reconstructed.attrs == decomposition_volume.attrs
    for name in ("time", "k", "j", "i", "z", "y", "x"):
        np.testing.assert_array_equal(
            reconstructed.coords[name], decomposition_volume.coords[name]
        )
    np.testing.assert_array_equal(
        reconstructed.vd.voxel_to_world, decomposition_volume.vd.voxel_to_world
    )


def test_fit_rejects_invalid_mode(decomposer_class, decomposition_volume):
    """`fit` raises for a mode other than temporal or spatial."""
    with pytest.raises(ValueError, match="mode must be"):
        decomposer_class(mode="invalid").fit(decomposition_volume)


def test_failed_fit_leaves_estimator_unfitted(decomposer_class, decomposition_volume):
    """An estimator is unfitted before `fit` and stays so after a `fit` that raised."""
    model = decomposer_class(n_components=-1)

    with pytest.raises(NotFittedError):
        model.transform(decomposition_volume)
    with pytest.raises(ValueError, match="'n_components' parameter"):
        model.fit(decomposition_volume)
    with pytest.raises(NotFittedError):
        model.transform(decomposition_volume)


@pytest.mark.parametrize(
    ("make_invalid", "message"),
    [
        (
            lambda data: (
                data.isel(k=0, j=0, drop=True)
                .drop_vars(["z", "y", "x"])
                .rename({"i": "region"})
            ),
            "missing voxel dimension",
        ),
        (lambda data: data.isel(time=0, drop=True), "must have a 'time' dimension"),
        (lambda data: data.isel(time=[0]), "requires more than 1 timepoint"),
    ],
    ids=["time_region_table", "no_time_dimension", "single_timepoint"],
)
def test_fit_rejects_invalid_data(sample_voxeldata_3dt, make_invalid, message):
    """`fit` raises for anything but a VoxelData time series of several volumes.

    Decomposers are VoxelData-only: an already-reduced `(time, region)` signals table
    has no spatial structure to track, so it is rejected rather than silently used.
    """
    with pytest.raises(ValueError, match=message):
        PCA().fit(make_invalid(sample_voxeldata_3dt))


def test_fit_rejects_mask_missing_voxel_dimension(sample_voxeldata_3dt):
    """`fit` raises when the mask lacks one of the data's voxel dimensions."""
    bad_mask = xr.DataArray(np.ones((3, 3), dtype=bool), dims=["j", "i"])

    with pytest.raises(
        ValueError, match="native voxel dimensions|missing voxel dimension"
    ):
        PCA(mask=bad_mask).fit(sample_voxeldata_3dt)


def test_fit_transform_rejects_fit_params(sample_voxeldata_3dt):
    """`fit_transform` raises for scikit-learn-style fit parameters."""
    with pytest.raises(TypeError, match="Unexpected fit parameters"):
        PCA().fit_transform(
            sample_voxeldata_3dt,
            sample_weight=np.ones(sample_voxeldata_3dt.sizes["time"]),
        )


@pytest.mark.parametrize(
    ("make_invalid", "message"),
    [
        (lambda data: data.isel(i=slice(0, 4)), "Spatial dimension 'i' has size"),
        (
            lambda data: data.drop_vars(["z", "y", "x"]).rename({"i": "region"}),
            "missing voxel dimension",
        ),
        (lambda data: data.drop_vars("time"), "Missing required coordinate"),
        (
            lambda data: data.chunk({"time": 5}),
            "PCA.transform requires the full time series",
        ),
        (
            lambda data: data.expand_dims(run=[0]),
            "spatial dimensions do not match fitted dimensions",
        ),
    ],
    ids=[
        "voxel_size_mismatch",
        "missing_voxel_dimension",
        "missing_time_coordinate",
        "chunked_time",
        "extra_dimension",
    ],
)
def test_transform_rejects_data_unlike_fitted_data(
    sample_voxeldata_3dt, make_invalid, message
):
    """`transform` raises for data whose layout differs from the fitted layout."""
    model = PCA(n_components=4).fit(sample_voxeldata_3dt)

    with pytest.raises(ValueError, match=message):
        model.transform(make_invalid(sample_voxeldata_3dt))


@pytest.mark.parametrize(
    ("make_invalid", "error", "message"),
    [
        (
            lambda signals: signals.rename(component="region"),
            ValueError,
            "exactly the dimensions",
        ),
        (
            lambda signals: signals.isel(component=slice(0, 3)),
            ValueError,
            "X has 3 components, but PCA was fitted with 4",
        ),
        (lambda signals: signals.values[..., np.newaxis], ValueError, "must be 2D"),
        (lambda signals: signals.values.tolist(), TypeError, "DataArray or ndarray"),
    ],
    ids=["wrong_dimensions", "component_count", "not_2d", "not_an_array"],
)
def test_inverse_transform_rejects_invalid_signals(
    sample_voxeldata_3dt, make_invalid, error, message
):
    """`inverse_transform` raises for signals that are not `(time, component)`."""
    model = PCA(n_components=4)
    signals = model.fit_transform(sample_voxeldata_3dt)

    with pytest.raises(error, match=message):
        model.inverse_transform(make_invalid(signals))


def test_inverse_transform_accepts_numpy_signals(sample_voxeldata_3dt):
    """NumPy signals reconstruct like a DataArray, on an integer `time` coordinate."""
    model = PCA(n_components=5)
    signals = model.fit_transform(sample_voxeldata_3dt)

    reconstructed = model.inverse_transform(signals.values)

    np.testing.assert_array_equal(
        reconstructed.values, model.inverse_transform(signals).values
    )
    assert reconstructed.dims == sample_voxeldata_3dt.dims
    np.testing.assert_array_equal(
        reconstructed.coords["time"], np.arange(sample_voxeldata_3dt.sizes["time"])
    )


def test_mask_dimension_order_does_not_change_fit(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """A mask with transposed voxel dimensions fits like its canonical-order twin."""
    mask = make_sample_voxeldata_mask()
    mask.values[:2, 1:, ::2] = True

    expected = PCA(n_components=2, mask=mask).fit(sample_voxeldata_3dt)
    result = PCA(n_components=2, mask=mask.transpose("j", "k", "i")).fit(
        sample_voxeldata_3dt
    )

    assert result.spatial_dims_ == ("k", "j", "i")
    xr.testing.assert_identical(result.maps_, expected.maps_)


def test_fit_stacks_extra_dimensions_into_features(sample_voxeldata_3dt):
    """An extra nonspatial dimension is decomposed jointly with the voxel dimensions."""
    data = xr.concat(
        [sample_voxeldata_3dt, 2.0 * sample_voxeldata_3dt**2],
        dim=xr.IndexVariable("sign", ["pos", "neg"]),
    ).transpose("time", "sign", "k", "j", "i")
    X = data.values.reshape(data.sizes["time"], -1)

    model = PCA(n_components=3).fit(data)
    reference = SklearnPCA(n_components=3).fit(X)

    assert model.maps_.dims == ("component", "sign", "k", "j", "i")
    np.testing.assert_allclose(model.maps_.values.reshape(3, -1), reference.components_)
    np.testing.assert_allclose(model.transform(data).values, reference.transform(X))


def test_frameless_mask_keeps_data_named_affines(
    sample_voxeldata_3dt, make_sample_voxeldata_mask
):
    """Reconstructed outputs keep the data's named frames when the mask has none."""
    frame = np.eye(4)
    frame[:3, 3] = [1.0, 2.0, 3.0]
    data = sample_voxeldata_3dt.vd.set_affine("world_to_brain", frame)
    mask = make_sample_voxeldata_mask()
    mask.values[:2, :, :] = True
    assert mask.vd.affines == {}

    model = PCA(n_components=3, random_state=0, mask=mask).fit(data)
    reconstructed = model.inverse_transform(model.transform(data))

    for output in (model.maps_, reconstructed):
        assert list(output.vd.affines) == ["world_to_brain"]
        np.testing.assert_allclose(output.vd.affines["world_to_brain"], frame)


def test_mask_sharing_one_grid_fits_data_with_per_run_named_affines(rng):
    """A mask on one shared grid cannot carry per-run frames, so maps drop them."""
    n_runs = 2
    frames = np.stack([np.eye(4)] * n_runs)
    frames[1, :3, 3] = [1.0, 2.0, 3.0]
    data = create_voxeldata(
        rng.normal(size=(12, n_runs, 2, 3, 4)),
        dims=("time", "run", "k", "j", "i"),
        dt=0.5,
        extra_coords={"run": np.arange(n_runs)},
        voxel_to_world=np.stack([np.eye(4)] * n_runs),
        geometry_dims=("run",),
        affines={"world_to_brain": frames},
    )
    mask = create_voxeldata(
        np.ones((n_runs, 2, 3, 4), dtype=bool),
        dims=("run", "k", "j", "i"),
        extra_coords={"run": np.arange(n_runs)},
        voxel_to_world=np.eye(4),
    )

    masked = PCA(n_components=3, random_state=0, mask=mask).fit(data)
    unmasked = PCA(n_components=3, random_state=0).fit(data)

    assert masked.maps_.vd.affines == {}
    np.testing.assert_allclose(masked.maps_.values, unmasked.maps_.values)
