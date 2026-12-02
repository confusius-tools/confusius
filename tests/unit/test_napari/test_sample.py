"""Unit tests for the napari sample data commands.

The dataset fetchers are replaced by fakes that write small NIfTI files where the
real fetchers would put the sample recordings, so the commands run end to end
without network access.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import numpy.testing as npt
import pytest
from napari.layers import Layer
from npe2 import PluginManifest
from qtpy.QtWidgets import QApplication, QProgressDialog

import confusius._napari
import confusius._napari._sample as sample_module
from confusius._napari._sample import (
    SampleDownloadCancelledError,
    open_awake_mouse_recording_sample,
    open_rat_registration_pair_sample,
)


def _write_nifti(path: Path, data: np.ndarray, qform_origin=(0.0, 0.0, 0.0)) -> None:
    """Write `data` with an sform at the origin and a possibly shifted qform.

    Parameters
    ----------
    path : pathlib.Path
        Output file; missing parent directories are created.
    data : (X, Y, Z) numpy.ndarray
        Voxel values in NIfTI axis order.
    qform_origin : tuple of float, default: (0.0, 0.0, 0.0)
        `(x, y, z)` world position of the first voxel according to the qform.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    image = nib.Nifti1Image(data.astype(np.float32), None)
    zooms = np.diag([0.1, 0.2, 0.3, 1.0])
    image.set_sform(zooms, code=1)
    qform = zooms.copy()
    qform[:3, 3] = qform_origin
    image.set_qform(qform, code=1)
    image.to_filename(path)


def _add_layers(viewer, layer_data) -> None:
    """Add sample layer data to `viewer`, as napari does after a sample command.

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer to add the layers to.
    layer_data : list[napari.types.FullLayerData]
        Layers returned by a sample command.
    """
    for data, kwargs, layer_type in layer_data:
        viewer.add_layer(Layer.create(data, kwargs, layer_type))


def test_manifest_registers_samples():
    """The napari manifest exposes the built-in samples via `sample_data`."""
    manifest = PluginManifest.from_file(
        Path(confusius._napari.__file__).with_name("napari.yaml")
    )

    samples = {
        sample.key: (sample.display_name, sample.command)
        for sample in manifest.contributions.sample_data
    }
    assert samples == {
        "awake-mouse-recording": (
            "Awake mouse recording (2D+t)",
            "confusius.open_sample_awake_mouse_recording",
        ),
        "rat-registration-pair": (
            "Rat registration pair (2D slices)",
            "confusius.open_sample_rat_registration_pair",
        ),
    }


def test_awake_mouse_sample_opens_recording_with_scale_bar_and_world_axes(
    make_napari_viewer, monkeypatch, qtbot, tmp_path
):
    """The awake mouse sample opens its recording with a softer gamma."""
    viewer = make_napari_viewer()
    values = np.arange(24.0).reshape(4, 3, 2)
    fetched: list[dict] = []

    def fake_fetch_nunez_elizalde_2022(**kwargs):
        fetched.append(kwargs)
        _write_nifti(
            tmp_path / "sub-CR022/ses-20201011/fusi"
            "/sub-CR022_ses-20201011_task-spontaneous_acq-slice04_pwd.nii.gz",
            values,
        )
        return tmp_path

    monkeypatch.setattr(
        sample_module, "fetch_nunez_elizalde_2022", fake_fetch_nunez_elizalde_2022
    )

    layers = open_awake_mouse_recording_sample()

    assert fetched == [
        {
            "datasets": "rawdata",
            "subjects": "CR022",
            "sessions": "20201011",
            "tasks": "spontaneous",
            "acqs": "slice04",
            "datatypes": "fusi",
            "progress_callback": fetched[0]["progress_callback"],
        }
    ]
    [(data, kwargs, layer_type)] = layers
    assert layer_type == "image"
    assert kwargs["name"] == "sub-CR022_ses-20201011_task-spontaneous_acq-slice04_pwd"
    # NIfTI (x, y, z) voxels are displayed in (z, y, x) order.
    npt.assert_array_equal(data, values.transpose(2, 1, 0))
    npt.assert_allclose(kwargs["scale"], [0.3, 0.2, 0.1], rtol=1e-6)
    assert kwargs["gamma"] == 0.4
    assert viewer.canvas.overlays.scale_bar.visible

    # napari does not copy layer axis labels onto the sliders for samples.
    _add_layers(viewer, layers)
    qtbot.waitUntil(lambda: viewer.dims.axis_labels == ("z", "y", "x"), timeout=5000)


def test_rat_registration_sample_opens_both_sessions_in_qform_space(
    monkeypatch, tmp_path
):
    """The rat sample opens both sessions, positioned by their qform."""
    monkeypatch.setattr(sample_module.napari, "current_viewer", lambda: None)
    values = np.arange(24.0).reshape(4, 3, 2)
    fetched: list[dict] = []

    def fake_fetch_cybis_pereira_2026(**kwargs):
        fetched.append(kwargs)
        for offset, session in enumerate(("20220523", "20220524")):
            _write_nifti(
                tmp_path / f"sub-rat75/ses-{session}/susi"
                f"/sub-rat75_ses-{session}_acq-slice32_rec-minframe2d_pwd.nii.gz",
                values + offset,
                qform_origin=(5.0, 6.0, 7.0),
            )
        return tmp_path

    monkeypatch.setattr(
        sample_module, "fetch_cybis_pereira_2026", fake_fetch_cybis_pereira_2026
    )

    layers = open_rat_registration_pair_sample()

    assert fetched == [
        {
            "datasets": "rawdata",
            "subjects": "rat75",
            "sessions": ["20220523", "20220524"],
            "datatypes": "susi",
            "acqs": "slice32",
            "progress_callback": fetched[0]["progress_callback"],
        }
    ]
    assert [(kwargs["name"], kwargs["colormap"]) for _, kwargs, _ in layers] == [
        ("sub-rat75_ses-20220523_acq-slice32_rec-minframe2d_pwd", "red"),
        ("sub-rat75_ses-20220524_acq-slice32_rec-minframe2d_pwd", "cyan"),
    ]
    for offset, (data, kwargs, layer_type) in enumerate(layers):
        assert layer_type == "image"
        npt.assert_array_equal(data, values.transpose(2, 1, 0) + offset)
        # The sform puts the first voxel at the origin; the qform at (x, y, z) =
        # (5, 6, 7), shown in (z, y, x) order.
        npt.assert_allclose(kwargs["translate"], [7.0, 6.0, 5.0])
        assert kwargs["blending"] == "additive"
        assert kwargs["gamma"] == 0.4


def test_cancelling_sample_download_aborts_and_closes_progress_dialog(
    monkeypatch, qtbot
):
    """Download progress is shown, and Abort stops the sample with a notice."""
    monkeypatch.setattr(sample_module.napari, "current_viewer", lambda: None)
    notices: list[str] = []
    monkeypatch.setattr(sample_module, "show_info", notices.append)
    dialogs: list[QProgressDialog] = []

    def fake_fetch_nunez_elizalde_2022(*, progress_callback, **kwargs):
        [dialog] = [
            widget
            for widget in QApplication.topLevelWidgets()
            if isinstance(widget, QProgressDialog) and widget.isVisible()
        ]
        dialogs.append(dialog)
        progress_callback(3 * 1_048_576, 4 * 1_048_576, "Downloading")
        assert dialog.value() == 750
        assert dialog.labelText() == "Downloading\n3.0 / 4.0 MiB"
        dialog.cancel()
        progress_callback(4 * 1_048_576, 4 * 1_048_576, "Downloading")
        pytest.fail("A cancelled download must not continue.")

    monkeypatch.setattr(
        sample_module, "fetch_nunez_elizalde_2022", fake_fetch_nunez_elizalde_2022
    )

    with pytest.raises(SampleDownloadCancelledError, match="cancelled"):
        open_awake_mouse_recording_sample()

    assert notices == ["Sample download cancelled."]
    assert not dialogs[0].isVisible()
