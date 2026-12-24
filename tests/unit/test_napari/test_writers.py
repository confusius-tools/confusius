"""Unit tests for confusius._napari._writers module.

Writer functions are plain Python, no napari viewer required. Tests verify that:
- a layer created from a ConfUSIus DataArray (layers loaded via the ConfUSIus
  reader) saves that DataArray,
- a layer without one (user-drawn labels layers) is reconstructed from its napari
  layer properties,
- edits painted on a labels layer reach the saved file.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr

from confusius._napari._io._writers import (
    get_layer_voxeldata,
    write_nifti,
    write_nifti_labels,
    write_zarr,
    write_zarr_labels,
)
from confusius._utils.napari import convert_dataarray_to_layer_data
from confusius.io import load
from confusius.xarray import create_voxeldata

each_format = pytest.mark.parametrize(
    ("writer", "filename"), [(write_nifti, "out.nii.gz"), (write_zarr, "out.zarr")]
)
"""Runs a test once per image writer, with a matching output file name."""


@pytest.fixture
def rotated_labels() -> xr.DataArray:
    """Random label map on a grid rotated by 20 degrees in the z-y plane.

    Resampling it onto the axis-aligned display grid and back changes some of its
    voxels, which the shared `sample_voxeldata_3d_oblique` grid is too coarse for.

    Returns
    -------
    (4, 6, 8) xarray.DataArray
        Integer labels in `[0, 4)` with an oblique voxel-to-world affine.
    """
    angle = np.deg2rad(20)
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    )
    affine = np.eye(4)
    affine[:3, :3] = rotation @ np.diag([0.4, 0.1, 0.1])
    return create_voxeldata(
        np.random.default_rng(0).integers(0, 4, size=(4, 6, 8), dtype=np.int32),
        dims=("k", "j", "i"),
        voxel_to_world=affine,
    )


# ---------------------------------------------------------------------------
# Layers created from a DataArray (loaded via the reader)
# ---------------------------------------------------------------------------


class TestWriteLayerWithDataArray:
    """The DataArray a layer was created from is what gets saved."""

    @each_format
    def test_saved_file_holds_values_geometry_and_timing(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray, writer, filename: str
    ) -> None:
        """Values, affine, time coordinate and attributes survive write then load."""
        [(data, meta, _)] = convert_dataarray_to_layer_data(sample_voxeldata_3dt, "pwd")
        path = str(tmp_path / filename)

        assert writer(path, data, dict(meta)) == [path]

        loaded = load(path)
        assert loaded.dims == ("time", "k", "j", "i")
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-6)
        # NIfTI headers store the geometry in single precision.
        npt.assert_allclose(
            loaded.vd.voxel_to_world, sample_voxeldata_3dt.vd.voxel_to_world, rtol=1e-6
        )
        npt.assert_allclose(loaded["time"].values, sample_voxeldata_3dt["time"].values)
        # Attributes are not part of the napari layer state: they can only come from
        # the DataArray kept in the layer metadata.
        assert loaded.attrs["long_name"] == "Intensity"

    def test_oblique_data_is_saved_on_its_own_grid(
        self, tmp_path: Path, sample_voxeldata_3d_oblique: xr.DataArray
    ) -> None:
        """Oblique data is saved as loaded, not as resampled for display."""
        [(data, meta, _)] = convert_dataarray_to_layer_data(
            sample_voxeldata_3d_oblique, "oblique"
        )
        assert data.shape != sample_voxeldata_3d_oblique.shape
        path = tmp_path / "oblique.zarr"

        write_zarr(str(path), data, dict(meta))

        xr.testing.assert_identical(load(path).compute(), sample_voxeldata_3d_oblique)

    def test_layer_without_source_saves_its_displayed_dataarray(
        self, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """A layer whose metadata holds only the displayed array saves it."""
        # Layers given metadata by user code may carry only the displayed array; it
        # wins over the layer data and state.
        da = get_layer_voxeldata(
            np.zeros(sample_voxeldata_3d.shape),
            {
                "scale": [9.0, 9.0, 9.0],
                "metadata": {"displayed_xarray": sample_voxeldata_3d},
            },
        )

        xr.testing.assert_identical(da, sample_voxeldata_3d)


# ---------------------------------------------------------------------------
# Layers without a DataArray (user-drawn labels layers)
# ---------------------------------------------------------------------------


class TestWriteLayerFromLayerState:
    """A layer without a DataArray is rebuilt from its napari layer state."""

    @each_format
    def test_saved_file_holds_values_geometry_and_timing(
        self, tmp_path: Path, sample_voxeldata_3dt: xr.DataArray, writer, filename: str
    ) -> None:
        """Scale, translate, axis labels and units give the saved geometry."""
        # The layer state napari reports for a layer showing sample_voxeldata_3dt.
        state = {
            "axis_labels": ["time", "z", "y", "x"],
            "scale": [0.5, 0.2, 0.1, 0.05],
            "translate": [10.0, 1.0, 2.0, 3.0],
            "units": ["s", "mm", "mm", "mm"],
            "metadata": {},
        }
        path = str(tmp_path / filename)

        assert writer(path, sample_voxeldata_3dt.values, state) == [path]

        loaded = load(path)
        assert loaded.dims == ("time", "k", "j", "i")
        npt.assert_allclose(loaded.values, sample_voxeldata_3dt.values, rtol=1e-6)
        npt.assert_allclose(
            loaded.vd.voxel_to_world, sample_voxeldata_3dt.vd.voxel_to_world, rtol=1e-6
        )
        npt.assert_allclose(loaded["time"].values, sample_voxeldata_3dt["time"].values)
        assert loaded["time"].attrs["units"] == "s"
        assert loaded.vd.world_units == "mm"

    @each_format
    def test_integer_labels_are_saved_as_integers(
        self, tmp_path: Path, sample_roi_labels: xr.DataArray, writer, filename: str
    ) -> None:
        """Integer label values survive a write → load round-trip."""
        state = {
            "axis_labels": ["z", "y", "x"],
            "scale": [0.2, 0.1, 0.05],
            "translate": [1.0, 2.0, 3.0],
            "units": ["mm", "mm", "mm"],
            "metadata": {},
        }
        path = tmp_path / filename

        writer(str(path), sample_roi_labels.values, state)

        loaded = load(path)
        assert loaded.dtype == np.int32
        npt.assert_array_equal(loaded.values, sample_roi_labels.values)

    @pytest.mark.parametrize(
        ("shape", "axis_labels", "expected_dims"),
        [
            ((4, 6, 8), None, ("k", "j", "i")),
            # Napari's generic labels of a layer created without axis labels.
            ((4, 6, 8), ["-3", "-2", "-1"], ("k", "j", "i")),
            ((10, 4, 6, 8), None, ("time", "k", "j", "i")),
        ],
    )
    def test_unnamed_axes_get_default_dims_on_a_unit_grid(
        self, shape, axis_labels, expected_dims
    ) -> None:
        """Without axis names, scale or translate, data sits on a unit voxel grid."""
        data = np.arange(np.prod(shape)).reshape(shape)

        da = get_layer_voxeldata(data, {"axis_labels": axis_labels})

        assert da.dims == expected_dims
        npt.assert_array_equal(da.values, data)
        npt.assert_array_equal(da.vd.voxel_to_world, np.eye(4))

    def test_scale_translate_and_units_define_world_geometry(self) -> None:
        """Scale gives the spacing, translate the origin, and units the world units."""
        da = get_layer_voxeldata(
            np.zeros((4, 6)),
            {
                "axis_labels": ["z", "x"],
                "scale": [0.2, 0.05],
                "translate": [1.0, 3.0],
                "units": ["um", "um"],
            },
        )

        # The axis missing from the layer (y) gets unit spacing at the origin.
        assert da.shape == (4, 1, 6)
        npt.assert_allclose(
            da.vd.voxel_to_world,
            [
                [0.2, 0.0, 0.0, 1.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 0.05, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )
        assert da.vd.world_units == "um"

    def test_napari_pixel_units_treated_as_absent(self) -> None:
        """Pint pixel units of a layer without physical units default to mm."""
        import pint

        da = get_layer_voxeldata(
            np.zeros((4, 6, 8)),
            {"axis_labels": ["z", "y", "x"], "units": [pint.Unit("pixel")] * 3},
        )

        assert da.vd.world_units == "mm"

    def test_pint_micrometers_are_written_um(self) -> None:
        """Micrometers are spelled `um`, as everywhere else in ConfUSIus."""
        import pint

        da = get_layer_voxeldata(
            np.zeros((4, 6, 8)),
            {"axis_labels": ["z", "y", "x"], "units": [pint.Unit("micrometer")] * 3},
        )

        assert da["x"].attrs["units"] == "um"
        assert da.vd.world_units == "um"

    def test_mismatched_voxel_axis_units_raise(self) -> None:
        """Voxel axes cannot declare different physical units."""
        with pytest.raises(ValueError, match="Voxel axis units must match"):
            get_layer_voxeldata(
                np.zeros((4, 6)),
                {
                    "axis_labels": ["z", "x"],
                    "scale": [0.2, 0.05],
                    "translate": [0.0, 0.0],
                    "units": ["mm", "um"],
                },
            )


# ---------------------------------------------------------------------------
# Labels layers created from a DataArray — painted edits
# ---------------------------------------------------------------------------


class TestWriteEditedLabels:
    """Edits painted on a labels layer reach the saved file."""

    @pytest.mark.parametrize(
        ("writer", "filename"),
        [(write_nifti_labels, "labels.nii.gz"), (write_zarr_labels, "labels.zarr")],
    )
    def test_edit_to_label_map_is_saved(
        self, tmp_path: Path, sample_roi_labels: xr.DataArray, writer, filename: str
    ) -> None:
        """A label painted on the layer is saved with the labels already there."""
        data, meta, _ = convert_dataarray_to_layer_data(sample_roi_labels, "labels")[0]
        painted = np.array(data)
        painted[3, 0, 0] = 5
        expected = sample_roi_labels.values.copy()
        expected[3, 0, 0] = 5

        path = tmp_path / filename
        writer(str(path), painted, dict(meta))

        loaded = load(path)
        npt.assert_array_equal(loaded.values, expected)
        npt.assert_allclose(
            loaded.vd.voxel_to_world, sample_roi_labels.vd.voxel_to_world, rtol=1e-6
        )

    def test_edit_to_boolean_mask_is_saved(
        self, tmp_path: Path, make_sample_voxeldata_mask
    ) -> None:
        """A boolean mask is displayed as an integer copy; its edits are saved."""
        mask = make_sample_voxeldata_mask()
        data, meta, _ = convert_dataarray_to_layer_data(mask, "mask")[0]
        painted = np.array(data)
        painted[1, 2, 3] = 1
        expected = np.zeros(mask.shape, dtype=bool)
        expected[1, 2, 3] = True

        path = tmp_path / "mask.zarr"
        write_zarr_labels(str(path), painted, dict(meta))

        loaded = load(path)
        assert loaded.dtype == bool
        npt.assert_array_equal(loaded.values, expected)

    def test_edit_to_oblique_labels_is_saved_on_source_grid(
        self, tmp_path: Path, rotated_labels: xr.DataArray
    ) -> None:
        """Labels painted on the display grid map back to their nearest source voxels."""
        data, meta, _ = convert_dataarray_to_layer_data(rotated_labels, "labels")[0]
        display_grid = meta["metadata"]["displayed_xarray"].vd.voxel_to_world
        painted = (
            np.random.default_rng(1)
            .integers(4, 9, size=np.shape(data))
            .astype(np.asarray(data).dtype)
        )

        path = tmp_path / "labels.zarr"
        write_zarr_labels(str(path), painted, dict(meta))

        # Naive nearest-neighbour oracle: each source voxel takes the label painted
        # on the display voxel closest to its world position. No source voxel lies
        # within 0.005 voxel of a tie between two display voxels.
        source_grid = rotated_labels.vd.voxel_to_world
        voxels = np.indices(rotated_labels.shape).reshape(3, -1)
        world = source_grid[:3, :3] @ voxels + source_grid[:3, 3:]
        display_voxels = np.linalg.solve(
            display_grid[:3, :3], world - display_grid[:3, 3:]
        )
        nearest = tuple(np.rint(display_voxels).astype(int))
        expected = painted[nearest].reshape(rotated_labels.shape)

        loaded = load(path)
        npt.assert_allclose(loaded.vd.voxel_to_world, source_grid)
        assert loaded.dtype == np.int32
        npt.assert_array_equal(loaded.values, expected)

    def test_unedited_oblique_labels_keep_source_values(
        self, tmp_path: Path, rotated_labels: xr.DataArray
    ) -> None:
        """An untouched oblique label map is saved without a resampling round trip."""
        data, meta, _ = convert_dataarray_to_layer_data(rotated_labels, "labels")[0]

        path = tmp_path / "labels.zarr"
        write_zarr_labels(str(path), np.asarray(data), dict(meta))

        npt.assert_array_equal(load(path).values, rotated_labels.values)


class TestWriteDrawnLabels:
    """Labels painted on a `draw_napari_labels` layer are saved as a label map."""

    @pytest.mark.parametrize("writer", [write_nifti_labels, write_zarr_labels])
    @pytest.mark.parametrize(
        "background_name", ["sample_voxeldata_3d", "sample_voxeldata_3dt"]
    )
    def test_painted_labels_are_saved_on_background_grid(
        self,
        tmp_path: Path,
        request: pytest.FixtureRequest,
        background_name: str,
        writer: Callable[[str, Any, dict], list[str]],
    ) -> None:
        """The saved file is an integer label map usable for signal extraction."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.plotting import draw_napari_labels, extract_labels_from_layer

        background = request.getfixturevalue(background_name)
        if "time" not in background.dims:
            # A single frame can still carry absolute acquisition times per slice.
            background = background.assign_coords(
                slice_time=xr.DataArray(
                    np.arange(background.sizes["k"]) * 0.1,
                    dims="k",
                    attrs={
                        "units": "s",
                        "volume_acquisition_reference": "start",
                        "volume_acquisition_duration": 0.05,
                    },
                )
            )
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)
        # napari's paint tool writes into the layer data in place.
        painted = np.asarray(labels_layer.data)
        painted[0, :3] = 2
        painted[2:, 4:] = 5

        suffix = ".nii.gz" if writer is write_nifti_labels else ".zarr"
        path = tmp_path / f"labels{suffix}"
        writer(str(path), labels_layer.data, {"metadata": labels_layer.metadata})

        loaded = load(path).compute()
        assert loaded.dims == ("k", "j", "i")
        assert "time" not in loaded.coords
        assert "slice_time" not in loaded.coords
        assert np.issubdtype(loaded.dtype, np.integer)
        npt.assert_array_equal(loaded.values, painted)
        npt.assert_allclose(loaded.vd.voxel_to_world, background.vd.voxel_to_world)

        extracted = extract_labels_from_layer(labels_layer, background)
        assert "slice_time" not in extracted.coords
        assert "time" not in extracted.coords
        # NIfTI stores the affine at single precision. Label IDs must match exactly.
        npt.assert_array_equal(extracted.values, loaded.values)
        npt.assert_allclose(extracted.vd.voxel_to_world, loaded.vd.voxel_to_world)

        recording = (
            background
            if "time" in background.dims
            else background.expand_dims(time=[0.0])
        )
        signals = recording.vd.extract_with_labels(loaded)
        for label in (2, 5):
            npt.assert_allclose(
                signals.sel(region=label).values,
                recording.where(loaded == label).mean(("k", "j", "i")).values,
            )

    def test_labels_painted_over_oblique_background_are_saved_on_its_grid(
        self, tmp_path: Path, rotated_labels: xr.DataArray
    ) -> None:
        """Labels painted on the display grid map back to the background's voxels."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.plotting import draw_napari_labels, extract_labels_from_layer

        background = rotated_labels.astype(np.float32)
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)
        painted = np.asarray(labels_layer.data)
        painted[...] = np.random.default_rng(1).integers(4, 9, size=painted.shape)

        path = tmp_path / "labels.zarr"
        write_zarr_labels(
            str(path), labels_layer.data, {"metadata": labels_layer.metadata}
        )

        # Naive nearest-neighbour oracle: each background voxel takes the label
        # painted on the display voxel closest to its world position.
        display_grid = np.eye(4)
        display_grid[:3, :3] = np.diag(labels_layer.scale)
        display_grid[:3, 3] = labels_layer.translate
        source_grid = background.vd.voxel_to_world
        voxels = np.indices(background.shape).reshape(3, -1)
        world = source_grid[:3, :3] @ voxels + source_grid[:3, 3:]
        display_voxels = np.linalg.solve(
            display_grid[:3, :3], world - display_grid[:3, 3:]
        )
        nearest = tuple(np.rint(display_voxels).astype(int))
        expected = painted[nearest].reshape(background.shape)

        loaded = load(path)
        npt.assert_allclose(loaded.vd.voxel_to_world, source_grid)
        assert loaded.dtype == np.int32
        npt.assert_array_equal(loaded.values, expected)
        xr.testing.assert_equal(
            extract_labels_from_layer(labels_layer, background), loaded
        )

    def test_replaced_data_with_another_shape_raises(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """A cropped layer is rejected rather than saved as an empty label map."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.plotting import draw_napari_labels

        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(sample_voxeldata_3d, viewer=viewer)
        cropped = np.ones_like(labels_layer.data)[..., :-1]

        path = tmp_path / "labels.nii.gz"
        with pytest.raises(ValueError, match="shape does not match"):
            write_nifti_labels(str(path), cropped, {"metadata": labels_layer.metadata})
        assert not path.exists()

    def test_labels_do_not_inherit_storage_encoding_of_zarr_background(
        self, tmp_path: Path, sample_voxeldata_3d: xr.DataArray
    ) -> None:
        """Labels stay integers when their background was loaded from Zarr."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.io import save
        from confusius.plotting import draw_napari_labels, extract_labels_from_layer

        save(sample_voxeldata_3d.astype(np.float32), tmp_path / "background.zarr")
        background = load(tmp_path / "background.zarr")
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)

        # An unpainted layer is saved from its template.
        unpainted_path = tmp_path / "unpainted.zarr"
        write_zarr_labels(
            str(unpainted_path),
            labels_layer.data,
            {"metadata": labels_layer.metadata},
        )
        assert load(unpainted_path).dtype == np.int32

        np.asarray(labels_layer.data)[0, :2, :2] = 300
        extracted = extract_labels_from_layer(labels_layer, background)
        save(extracted, tmp_path / "extracted.zarr")
        loaded = load(tmp_path / "extracted.zarr")
        assert loaded.dtype == np.int32
        npt.assert_array_equal(loaded.values, labels_layer.data)

    @pytest.mark.filterwarnings("ignore:.*non-uniform spacing")
    def test_labels_over_unsorted_background_keep_their_voxels(
        self, tmp_path: Path
    ) -> None:
        """Labels return to the voxels they were painted on, in the original order.

        Napari displays coordinates sorted. The slices are also unevenly spaced, so
        they cannot be restored by resampling.
        """
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.plotting import draw_napari_labels, extract_labels_from_layer

        values = np.arange(1, 3 * 4 * 2 * 2 + 1).reshape(3, 4, 2, 2)
        background = create_voxeldata(
            values.astype(float),
            dims=("component", "k", "j", "i"),
            extra_coords={"component": [0, 1, 2]},
            voxel_to_world=np.diag([0.4, 0.1, 0.1, 1.0]),
        ).isel(component=[2, 0, 1], k=[3, 1, 0])
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)
        # Label every voxel with the value displayed under it.
        painted = np.asarray(viewer.layers[0].data).astype(np.int32)
        labels_layer.data = painted  # ty: ignore[invalid-assignment]

        path = tmp_path / "labels.zarr"
        write_zarr_labels(
            str(path), labels_layer.data, {"metadata": labels_layer.metadata}
        )

        for saved in (load(path), extract_labels_from_layer(labels_layer, background)):
            npt.assert_array_equal(saved.values, background.values)
            npt.assert_array_equal(saved.coords["component"], [2, 0, 1])
            npt.assert_array_equal(saved.coords["k"], [3, 1, 0])

    def test_labels_over_oblique_background_keep_extra_dimensions(
        self, tmp_path: Path, sample_voxeldata_3d_oblique: xr.DataArray
    ) -> None:
        """Each component of an oblique background keeps the labels painted on it."""
        from napari import Viewer
        from napari.components import ViewerModel

        from confusius.plotting import draw_napari_labels, extract_labels_from_layer

        volume = sample_voxeldata_3d_oblique
        background = create_voxeldata(
            np.stack([volume.values] * 3),
            dims=("component", "k", "j", "i"),
            extra_coords={"component": [2, 0, 1]},
            voxel_to_world=volume.vd.voxel_to_world,
        )
        # A headless ViewerModel stands in for a Viewer, which needs OpenGL.
        viewer = cast("Viewer", ViewerModel())
        _, labels_layer = draw_napari_labels(background, viewer=viewer)
        # Label each whole component with its own number plus one.
        displayed = viewer.layers[0].metadata["displayed_xarray"]
        painted = np.ones(labels_layer.data.shape, dtype=np.int32)
        painted += displayed.coords["component"].values[:, None, None, None]
        labels_layer.data = painted  # ty: ignore[invalid-assignment]

        path = tmp_path / "labels.zarr"
        write_zarr_labels(
            str(path), labels_layer.data, {"metadata": labels_layer.metadata}
        )

        expected = np.ones(background.shape) * np.array([3, 1, 2])[:, None, None, None]
        for saved in (load(path), extract_labels_from_layer(labels_layer, background)):
            npt.assert_array_equal(saved.values, expected)
            npt.assert_array_equal(saved.coords["component"], [2, 0, 1])
            npt.assert_allclose(saved.vd.voxel_to_world, volume.vd.voxel_to_world)
