"""Unit tests for the _TimeOverlay class."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import xarray as xr
from napari.layers import Layer

from confusius._napari._time_overlay import _TimeOverlay
from confusius.plotting import plot_napari
from confusius.xarray import create_voxeldata


@pytest.fixture
def nifti_4d_ms(tmp_path: Path) -> Path:
    """4D NIfTI file with time units set to milliseconds."""
    shape = (4, 6, 8, 10)  # x, y, z, time (NIfTI convention)
    data = np.random.default_rng(0).random(shape).astype(np.float32)
    affine = np.diag([0.1, 0.1, 0.2, 1.0])
    img = nib.Nifti1Image(data, affine)
    # NIfTI xyzt_units encodes spatial + time units in a single byte.
    # spatial=mm (0x02), time=msec (0x10) → 0x12 = 18.
    img.header.set_xyzt_units(xyz="mm", t="msec")
    img.header["pixdim"][4] = 50.0  # 50 ms per frame
    path = tmp_path / "vol_ms.nii.gz"
    img.to_filename(path)
    return path


def _make_4d_da(
    rng,
    time_coords,
    *,
    time_units="s",
    spatial_translate=(0.0, 0.0, 0.0),
):
    """Create a minimal 4D DataArray with the given time coordinates."""
    shape = (len(time_coords), 4, 6, 8)
    data = rng.random(shape).astype(np.float32)
    return create_voxeldata(
        data,
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(time_coords, dims=["time"], attrs={"units": time_units}),
        spacing=(0.2, 0.1, 0.05),
        origin=spatial_translate,
    )


class TestTimeOverlay:
    """_TimeOverlay shows the time coordinate of a reference layer."""

    def test_shows_time_in_nifti_layer_units(
        self, nifti_4d_ms: Path, make_napari_viewer
    ):
        """A NIfTI recording in milliseconds is labelled in milliseconds."""
        from confusius._napari._io._readers import read_nifti

        viewer = make_napari_viewer()
        overlay = _TimeOverlay(viewer)

        reader = read_nifti(str(nifti_4d_ms))
        assert reader is not None
        for data, kwargs, layer_type in reader(str(nifti_4d_ms)):
            viewer.add_layer(Layer.create(data, kwargs, layer_type))
        overlay.check()
        viewer.dims.set_current_step(0, 2)

        # Frames are 50 ms apart.
        assert viewer.canvas.overlays.text.text == "100.00 ms"
        assert viewer.canvas.overlays.text.visible

    def test_updates_text_when_time_step_changes(
        self, sample_voxeldata_3dt, make_napari_viewer
    ) -> None:
        """Changing the time slider updates the overlay text."""
        viewer = make_napari_viewer()
        _, _ = plot_napari(
            sample_voxeldata_3dt,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        overlay = _TimeOverlay(viewer)
        overlay.check()

        viewer.dims.set_current_step(0, 3)

        expected_time = float(sample_voxeldata_3dt.coords["time"].values[3])
        expected = f"{expected_time:.2f} s"
        assert viewer.canvas.overlays.text.text == expected
        assert viewer.canvas.overlays.text.visible

    def test_nonuniform_time_matches_xarray_coords(
        self, rng, make_napari_viewer
    ) -> None:
        """Overlay must show the actual xarray coordinate, not the linear approximation.

        When time spacing is non-uniform, napari's `dims.point` uses a linear
        scale/translate approximation (median spacing) that diverges from the
        true coordinate values. The overlay should display the real coordinate
        so it stays consistent with the signal plotter's x-axis cursor.
        """
        # Non-uniform time: large gaps followed by small ones.
        time_coords = np.array([0.0, 0.5, 2.0, 2.1, 5.0])
        da = _make_4d_da(rng, time_coords)

        viewer = make_napari_viewer()
        with pytest.warns(UserWarning, match="non-uniform spacing"):
            _, _ = plot_napari(
                da, viewer=viewer, show_colorbar=False, show_scale_bar=False
            )
        overlay = _TimeOverlay(viewer)
        overlay.check()

        # Step through every frame and verify the overlay shows the true
        # xarray coordinate, not the linear scale*step + translate value.
        for step, expected_time in enumerate(time_coords):
            viewer.dims.set_current_step(0, step)
            assert viewer.canvas.overlays.text.text == f"{expected_time:.2f} s"

    def test_reference_follows_single_selected_time_layer(
        self, rng, make_napari_viewer
    ) -> None:
        """Only selecting exactly one time layer, or removing it, changes the reference.

        The two recordings use different time units, so the unit in the overlay text
        tells which layer is the reference.
        """
        viewer = make_napari_viewer()
        _, [seconds] = plot_napari(
            _make_4d_da(rng, np.arange(5) * 0.5, time_units="s"),
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        _, [milliseconds] = plot_napari(
            _make_4d_da(rng, 10.0 + np.arange(5) * 0.5, time_units="ms"),
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )
        overlay = _TimeOverlay(viewer)
        overlay.check()
        viewer.dims.set_point(0, 1.0)
        text = viewer.canvas.overlays.text

        # The first time layer is the default reference.
        assert text.text == "1.00 s"
        viewer.layers.selection = {seconds, milliseconds}
        assert text.text == "1.00 s"
        viewer.layers.selection = {milliseconds}
        # Outside its recording, the reference shows the slider position.
        assert text.text == "1.00 ms"
        viewer.dims.set_point(0, 11.0)
        assert text.text == "11.00 ms"
        points = viewer.add_points(np.empty((0, 3)), ndim=3)
        viewer.layers.selection = {points}
        assert text.text == "11.00 ms"

        # Removing the reference falls back to the remaining time layer.
        viewer.layers.remove(milliseconds)
        viewer.dims.set_point(0, 1.0)
        assert text.text == "1.00 s"
        # Without any time layer left, the overlay is cleared and hidden.
        viewer.layers.remove(seconds)
        assert text.text == ""
        assert not text.visible
