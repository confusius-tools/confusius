"""Unit tests for the napari registration panel."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import xarray as xr
from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication, QFormLayout

from confusius._dims import VOXEL_DIMS, WORLD_DIMS
from confusius._napari._registration._panel import RegistrationPanel
from confusius._napari._registration._panel_progress import (
    create_volume_progress_plotter,
    setup_volumewise_progress,
    teardown_volume_progress,
    update_progress_layer,
    update_volumewise_progress_frame,
)
from confusius._napari._registration._panel_results import (
    on_registration_finished,
    with_layer_data,
)
from confusius._napari._registration._transform_payloads import (
    get_affine_transform_from_payload,
    get_bspline_transform_from_payload,
    get_input_grid_from_payload,
    get_output_grid_from_payload,
    load_transform_payload,
    make_affine_transform_payload,
    make_bspline_transform_payload,
    save_transform_payload,
)
from confusius._napari._signals._panel import SignalPanel
from confusius.plotting import draw_napari_labels, plot_napari
from confusius.registration import (
    RegistrationDiagnostics,
    register_volume,
    resample_like,
    resample_volume,
)
from confusius.validation import canonicalize_mask
from confusius.xarray import create_voxeldata

PANEL = "confusius._napari._registration._panel"
"""Module whose worker factory starts registrations."""


@pytest.fixture
def viewer():
    """Viewer model, for tests that do not dock the registration metric plot."""
    return ViewerModel()


@pytest.fixture
def real_viewer(make_napari_viewer):
    """Viewer with a window, needed to dock the registration metric plot."""
    return make_napari_viewer()


@pytest.fixture
def registration_panel(qtbot, viewer):
    """Registration panel attached to `viewer`."""
    panel = RegistrationPanel(viewer)
    qtbot.addWidget(panel)
    return panel


@pytest.fixture
def real_registration_panel(real_viewer):
    """Registration panel attached to `real_viewer`."""
    return RegistrationPanel(real_viewer)


class _Signal:
    """Minimal stand-in for a worker signal, calling its slots synchronously."""

    def __init__(self) -> None:
        self._slots: list[Any] = []

    def connect(self, slot: Any) -> None:
        """Register `slot`.

        Parameters
        ----------
        slot : callable
            Function called on every emission.
        """
        self._slots.append(slot)

    def emit(self, *args: Any) -> None:
        """Call every registered slot with `args`.

        Parameters
        ----------
        *args : Any
            Emitted values.
        """
        for slot in list(self._slots):
            slot(*args)


class _Worker:
    """Stand-in for a napari thread worker.

    Parameters
    ----------
    func : callable
        Function the worker runs.
    args : tuple
        Positional arguments for `func`.
    kwargs : dict
        Keyword arguments for `func`.
    run : bool
        Whether `start` runs `func` synchronously or does nothing.
    """

    def __init__(
        self, func: Any, args: tuple[Any, ...], kwargs: dict[str, Any], run: bool
    ) -> None:
        self._func = func
        self._args = args
        self._kwargs = kwargs
        self._run = run
        self.returned = _Signal()
        self.errored = _Signal()
        self.finished = _Signal()

    def start(self) -> None:
        """Run the function in the calling thread, if enabled."""
        if not self._run:
            return
        try:
            self.returned.emit(self._func(*self._args, **self._kwargs))
        except Exception as exc:  # noqa: BLE001
            self.errored.emit(exc)
        finally:
            self.finished.emit()


@pytest.fixture
def captured_run(monkeypatch):
    """Stub registration workers and return the arguments they were built with.

    Clicking Run validates the panel and builds the worker as usual, but the
    registration never starts; the returned dict receives the worker's `func`,
    `args` and `kwargs`.
    """
    captured: dict[str, Any] = {}

    def _thread_worker(func: Any) -> Any:
        def _runner(*args: Any, **kwargs: Any) -> _Worker:
            captured.update(func=func, args=args, kwargs=kwargs)
            return _Worker(func, args, kwargs, run=False)

        return _runner

    monkeypatch.setattr(f"{PANEL}.thread_worker", _thread_worker)
    monkeypatch.setattr(
        f"{PANEL}.create_volume_progress_plotter", lambda *args, **kwargs: None
    )
    monkeypatch.setattr(
        f"{PANEL}.setup_volumewise_progress", lambda *args, **kwargs: None
    )
    return captured


@pytest.fixture
def synchronous_workers(monkeypatch):
    """Run registration and resampling workers synchronously in the test thread."""

    def _thread_worker(func: Any) -> Any:
        def _runner(*args: Any, **kwargs: Any) -> _Worker:
            return _Worker(func, args, kwargs, run=True)

        return _runner

    for module in (PANEL, "confusius._napari._registration._panel_transforms"):
        monkeypatch.setattr(f"{module}.thread_worker", _thread_worker)


def _select_data(combo, data):
    """Select the combo entry holding `data`.

    Parameters
    ----------
    combo : QComboBox
        Combo box to set.
    data : object
        Item data of the entry to select.
    """
    # `findData` cannot compare Python tuples, hence the explicit search.
    (index,) = [i for i in range(combo.count()) if combo.itemData(i) == data]
    combo.setCurrentIndex(index)


def _make_diagnostics(n_iterations: int = 1) -> RegistrationDiagnostics:
    """Return diagnostics of a completed correlation registration.

    Parameters
    ----------
    n_iterations : int, default: 1
        Number of optimizer iterations to report.

    Returns
    -------
    confusius.registration.RegistrationDiagnostics
        Diagnostics with a constant metric of -1.
    """
    return RegistrationDiagnostics(
        metric="correlation",
        metric_values=np.full(n_iterations, -1.0),
        final_metric_value=-1.0,
        n_iterations=n_iterations,
        stop_condition="done",
        status="completed",
    )


def _make_bspline_transform() -> xr.DataArray:
    """Return a B-spline control-point grid over a 2D (singleton `k`) image.

    Returns
    -------
    (3, 1, 3, 4) xarray.DataArray
        Control-point displacements along `component`, carrying an identity
        `bspline_initialization` frame. fUSI arrays always carry all three spatial
        dimensions, as `sitk_bspline_to_dataarray` produces them.
    """
    return create_voxeldata(
        np.arange(3 * 1 * 3 * 4, dtype=float).reshape(3, 1, 3, 4),
        dims=("component", "k", "j", "i"),
        extra_coords={"component": np.array(["k", "j", "i"], dtype=np.str_)},
        spacing=(1.0, 0.2, 0.1),
        origin=(0.0, 0.0, 0.0),
        transforms={"bspline_initialization": np.eye(4).tolist()},
        attrs={"transform_type": "bspline_transform", "order": 3},
    )


class TestRefreshLayers:
    def test_layer_combos_follow_viewer_layers(self, viewer, registration_panel):
        """Eager images feed the layer combos; only labels feed the mask combos."""
        import dask.array as da

        def _get_items(combo):
            return [combo.itemText(i) for i in range(combo.count())]

        assert registration_panel._moving_combo.count() == 0

        viewer.add_image(np.zeros((4, 6, 8)), name="vol")
        # Lazy layers (such as decoded videos) are never offered as sources.
        viewer.add_image(da.zeros((5, 4, 6), chunks=(1, 4, 6)), name="video")

        assert _get_items(registration_panel._moving_combo) == ["vol"]
        assert _get_items(registration_panel._fixed_combo) == ["vol"]

        viewer.add_labels(np.zeros((4, 6, 8), dtype=np.int32), name="mask")

        assert _get_items(registration_panel._fixed_mask_combo) == ["", "mask"]
        assert _get_items(registration_panel._moving_mask_combo) == ["", "mask"]

    def test_source_combos_only_list_image_layers(self, viewer, registration_panel):
        """Labels layers are mask candidates, never moving or fixed images.

        Regression test: a label map opened from a file, which carries its
        DataArray in metadata like an image does, was listed as a moving and fixed
        image.
        """
        volume = create_voxeldata(
            np.zeros((4, 6, 8)), dims=("k", "j", "i"), spacing=(1.0, 1.0, 1.0)
        )
        viewer.add_image(
            volume.values, name="vol", metadata={"displayed_xarray": volume}
        )
        labels = volume.astype(np.int32)
        viewer.add_labels(
            labels.values, name="atlas", metadata={"displayed_xarray": labels}
        )

        registration_panel._refresh_layers()

        for combo in (
            registration_panel._moving_combo,
            registration_panel._fixed_combo,
        ):
            assert [combo.itemText(i) for i in range(combo.count())] == ["vol"]
        for combo in (
            registration_panel._moving_mask_combo,
            registration_panel._fixed_mask_combo,
        ):
            assert [combo.itemText(i) for i in range(combo.count())] == ["", "atlas"]


class TestOperationMode:
    def test_panel_switch_shows_one_subpanel(self, registration_panel):
        assert not registration_panel._register_panel.isHidden()
        assert registration_panel._transforms_panel.isHidden()

        registration_panel._transforms_panel_radio.click()

        assert registration_panel._register_panel.isHidden()
        assert not registration_panel._transforms_panel.isHidden()

    def test_volumewise_target_radios_swap_active_input(self, registration_panel):
        """Motion-correction mode targets a reference time by default, or a fixed layer."""
        assert registration_panel._fixed_layer_radio.isHidden()
        assert not registration_panel._fixed_scale_combo.isHidden()
        assert registration_panel._n_jobs_row.isHidden()

        registration_panel._time_series_radio.setChecked(True)

        assert not registration_panel._fixed_layer_radio.isHidden()
        assert registration_panel._reference_time_radio.isChecked()
        assert not registration_panel._fixed_combo.isHidden()
        assert not registration_panel._fixed_combo.isEnabled()
        assert registration_panel._fixed_scale_combo.isHidden()
        assert not registration_panel._reference_time_spin.isHidden()
        assert registration_panel._reference_time_spin.isEnabled()
        assert not registration_panel._n_jobs_row.isHidden()

        registration_panel._fixed_layer_radio.setChecked(True)

        # Selecting one target clears the other, and only its input stays active.
        assert not registration_panel._reference_time_radio.isChecked()
        assert registration_panel._fixed_combo.isEnabled()
        assert not registration_panel._fixed_scale_combo.isHidden()
        assert not registration_panel._reference_time_spin.isEnabled()
        # Both radios stay on screen and usable, so either target can be picked.
        assert registration_panel._reference_time_radio.isEnabled()
        assert not registration_panel._fixed_combo.isHidden()
        assert not registration_panel._reference_time_spin.isHidden()

        registration_panel._reference_time_radio.setChecked(True)

        assert not registration_panel._fixed_layer_radio.isChecked()
        assert not registration_panel._fixed_combo.isEnabled()
        assert registration_panel._fixed_scale_combo.isHidden()
        assert registration_panel._reference_time_spin.isEnabled()

    def test_volumewise_target_rows_are_ordered_under_moving_layer(
        self, registration_panel
    ):
        """Motion-correction rows read moving layer, reference time, then fixed layer."""
        registration_panel._time_series_radio.setChecked(True)
        operation_group = registration_panel._reference_time_radio.parentWidget()
        operation_layout = operation_group.layout()
        assert isinstance(operation_layout, QFormLayout)

        def _row(widget):
            row, _role = operation_layout.getWidgetPosition(widget)
            return row

        assert (
            _row(registration_panel._moving_label)
            < _row(registration_panel._reference_time_radio)
            < _row(registration_panel._fixed_label_row)
        )
        # Each target radio labels its own input instead of taking a row.
        assert _row(registration_panel._reference_time_radio) == _row(
            registration_panel._reference_time_spin
        )
        assert _row(registration_panel._fixed_label_row) == _row(
            registration_panel._fixed_combo
        )
        assert (
            registration_panel._fixed_layer_radio.parentWidget()
            is registration_panel._fixed_label_row
        )

    def test_mode_radios_stay_beside_their_label_in_both_modes(
        self, registration_panel
    ):
        """The Mode row never wraps, whatever the active mode's labels are.

        Regression test: the mode radios used to sit in the form's shared label
        column, so a wider motion-correction label pushed them onto their own line.
        """

        def _shares_a_line(first, second):
            # Top edges differ across platforms because a label and a radio have
            # different heights, so compare the spans instead of the y offsets.
            return max(first.y(), second.y()) <= min(
                first.geometry().bottom(), second.geometry().bottom()
            )

        registration_panel.show()
        registration_panel.resize(registration_panel.minimumSizeHint().width(), 900)
        QApplication.processEvents()
        mode_label = (
            registration_panel._single_volume_radio.parentWidget().layout().itemAt(0)
        ).widget()
        assert mode_label.text() == "Mode"

        assert _shares_a_line(mode_label, registration_panel._single_volume_radio)

        registration_panel._time_series_radio.setChecked(True)
        QApplication.processEvents()

        assert _shares_a_line(mode_label, registration_panel._single_volume_radio)

    def test_volumewise_fixed_choice_survives_mode_switch(self, registration_panel):
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._fixed_layer_radio.setChecked(True)

        registration_panel._single_volume_radio.setChecked(True)

        assert registration_panel._fixed_layer_radio.isHidden()
        assert registration_panel._reference_time_spin.isHidden()
        assert registration_panel._n_jobs_row.isHidden()
        assert not registration_panel._fixed_combo.isHidden()
        assert registration_panel._fixed_combo.isEnabled()

        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._fixed_layer_radio.isChecked()
        assert registration_panel._fixed_combo.isEnabled()
        assert not registration_panel._reference_time_spin.isEnabled()

    def test_align_layers_shows_masks_and_sitk_threads(self, registration_panel):
        registration_panel._advanced_toggle.setChecked(True)

        assert not registration_panel._fixed_mask_row.isHidden()
        assert not registration_panel._moving_mask_row.isHidden()
        assert not registration_panel._sitk_threads_row.isHidden()

        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._fixed_mask_row.isHidden()
        assert registration_panel._moving_mask_row.isHidden()
        assert registration_panel._sitk_threads_row.isHidden()

    def test_learning_rate_auto_disables_edit(self, registration_panel):
        assert registration_panel._learning_rate_auto_check.isChecked()
        assert not registration_panel._learning_rate_edit.isEnabled()
        registration_panel._learning_rate_auto_check.setChecked(False)
        assert registration_panel._learning_rate_edit.isEnabled()

    def test_volumewise_learning_rate_defaults_to_fixed_value(self, registration_panel):
        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._learning_rate_auto_check.isHidden()
        assert not registration_panel._learning_rate_auto_check.isChecked()
        assert registration_panel._learning_rate_edit.isEnabled()
        assert registration_panel._learning_rate_edit.value() == pytest.approx(0.01)

    def test_mode_switch_preserves_session_parameters(self, registration_panel):
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._learning_rate_edit.setValue(0.23)
        registration_panel._n_jobs_spin.setValue(3)
        registration_panel._scale_combo.setCurrentText("square root")

        registration_panel._single_volume_radio.setChecked(True)
        registration_panel._learning_rate_auto_check.setChecked(True)
        registration_panel._learning_rate_edit.setValue(0.42)
        registration_panel._scale_combo.setCurrentText("none")
        registration_panel._fixed_scale_combo.setCurrentText("square root")
        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._learning_rate_auto_check.isHidden()
        assert not registration_panel._learning_rate_auto_check.isChecked()
        assert registration_panel._learning_rate_edit.value() == pytest.approx(0.23)
        assert registration_panel._n_jobs_spin.value() == 3
        assert registration_panel._scale_combo.currentText() == "square root"

        registration_panel._single_volume_radio.setChecked(True)

        assert registration_panel._scale_combo.currentText() == "none"
        assert registration_panel._fixed_scale_combo.currentText() == "square root"

    def test_advanced_group_is_collapsed_by_default(self, registration_panel):
        assert not registration_panel._advanced_toggle.isChecked()
        assert registration_panel._advanced_content.isHidden()

        registration_panel._advanced_toggle.click()

        assert not registration_panel._advanced_content.isHidden()

    def test_opening_advanced_group_does_not_widen_panel_minimum(
        self, registration_panel
    ):
        # Regression test for the issue #183 overflow pattern: advanced rows
        # must wrap on narrow docks instead of raising the panel's minimum
        # width, which forced horizontal overflow in the sidebar scroll area.
        registration_panel.show()
        QApplication.processEvents()
        closed_min_width = registration_panel.minimumSizeHint().width()
        registration_panel._advanced_toggle.setChecked(True)
        QApplication.processEvents()
        assert registration_panel.minimumSizeHint().width() <= closed_min_width

    def test_scientific_notation_spinboxes_parse_values(self, registration_panel):
        registration_panel._learning_rate_auto_check.setChecked(False)
        registration_panel._learning_rate_edit.lineEdit().setText("1e-5")
        registration_panel._learning_rate_edit.interpretText()
        assert registration_panel._learning_rate_edit.value() == pytest.approx(1e-5)

        registration_panel._convergence_min_edit.lineEdit().setText("2.5e-7")
        registration_panel._convergence_min_edit.interpretText()
        assert registration_panel._convergence_min_edit.value() == pytest.approx(2.5e-7)

    def test_default_parameter_values(self, registration_panel):
        """A fresh panel starts from the registration API's defaults."""
        assert (
            registration_panel._initialization_combo.currentData() == "center_geometry"
        )
        assert registration_panel._transform_combo.currentText() == "rigid"
        assert registration_panel._scale_combo.currentText() == "decibel"
        assert registration_panel._fixed_scale_combo.currentText() == "decibel"
        assert registration_panel._learning_rate_edit.minimum() == pytest.approx(1e-10)
        assert registration_panel._learning_rate_edit.value() == pytest.approx(0.01)
        assert registration_panel._convergence_min_edit.minimum() == pytest.approx(
            1e-10
        )
        assert registration_panel._convergence_min_edit.value() == pytest.approx(1e-6)
        assert registration_panel._iterations_spin.singleStep() == 100

        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._transform_combo.currentText() == "rigid"

    def test_metric_specific_rows_follow_metric(self, registration_panel):
        registration_panel._advanced_toggle.setChecked(True)
        assert registration_panel._metric_combo.currentText() == "correlation"
        assert registration_panel._histogram_bins_row.isHidden()

        registration_panel._metric_combo.setCurrentText("mattes_mi")
        assert not registration_panel._histogram_bins_row.isHidden()

    def test_multi_resolution_toggle_hides_dependent_inputs(self, registration_panel):
        registration_panel._advanced_toggle.setChecked(True)
        assert not registration_panel._multi_resolution_check.isChecked()
        assert registration_panel._shrink_factors_row.isHidden()
        assert registration_panel._smoothing_sigmas_row.isHidden()

        registration_panel._multi_resolution_check.setChecked(True)

        assert not registration_panel._shrink_factors_row.isHidden()
        assert not registration_panel._smoothing_sigmas_row.isHidden()

    def test_mesh_size_is_basic_and_only_visible_for_bspline(self, registration_panel):
        assert registration_panel._mesh_size_row.isHidden()
        assert registration_panel._optimizer_weights_check.isEnabled()

        registration_panel._transform_combo.setCurrentText("bspline")

        assert not registration_panel._mesh_size_row.isHidden()
        assert not registration_panel._optimizer_weights_check.isEnabled()

        registration_panel._transform_combo.setCurrentText("rigid")

        assert registration_panel._mesh_size_row.isHidden()
        assert registration_panel._optimizer_weights_check.isEnabled()

        registration_panel._time_series_radio.setChecked(True)

        assert registration_panel._mesh_size_row.isHidden()


class TestRunRegistration:
    def test_mask_buttons_create_layers_matching_reference_grid(
        self, viewer, registration_panel
    ):
        moving = create_voxeldata(
            np.zeros((2, 4, 6, 8), dtype=np.float32),
            dims=("time", "k", "j", "i"),
            time=np.arange(2),
            spacing=(0.3, 0.2, 0.1),
            origin=(1.0, 2.0, 3.0),
        )
        fixed = create_voxeldata(
            np.zeros((3, 5, 7), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.5, 0.4, 0.25),
            origin=(10.0, 20.0, 30.0),
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            fixed.values, name="fixed", metadata={"displayed_xarray": fixed}
        )
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")

        registration_panel._new_moving_mask_btn.click()
        registration_panel._new_fixed_mask_btn.click()

        moving_mask = viewer.layers["Moving mask"]
        fixed_mask = viewer.layers["Fixed mask"]
        assert np.asarray(moving_mask.data).shape == (4, 6, 8)
        assert tuple(moving_mask.axis_labels) == ("z", "y", "x")
        np.testing.assert_allclose(moving_mask.scale, (0.3, 0.2, 0.1))
        np.testing.assert_allclose(moving_mask.translate, (1.0, 2.0, 3.0))
        assert tuple(str(u) for u in moving_mask.units) == ("millimeter",) * 3
        assert np.asarray(fixed_mask.data).shape == (3, 5, 7)
        assert tuple(fixed_mask.axis_labels) == ("z", "y", "x")
        np.testing.assert_allclose(fixed_mask.scale, (0.5, 0.4, 0.25))
        np.testing.assert_allclose(fixed_mask.translate, (10.0, 20.0, 30.0))
        # create_voxeldata always sets "mm" world-coordinate units by default.
        assert tuple(str(u) for u in fixed_mask.units) == ("millimeter",) * 3

    @pytest.mark.parametrize(
        "indexers",
        [{}, {"k": slice(2, None)}, {"i": slice(None, None, 2)}],
        ids=["full", "cropped", "strided"],
    )
    def test_run_uses_painted_masks_on_image_grids(
        self,
        viewer,
        registration_panel,
        captured_run,
        sample_voxeldata_3d,
        sample_voxeldata_3dt,
        indexers,
    ):
        """Both masks created with + match their respective images after painting.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and masks.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        sample_voxeldata_3d : xarray.DataArray
            Fixed image.
        sample_voxeldata_3dt : xarray.DataArray
            Moving time series.
        indexers : dict
            Voxel slices applied to both images.
        """
        fixed = sample_voxeldata_3d.isel(indexers)
        moving = sample_voxeldata_3dt.isel(indexers).isel(j=slice(1, None))
        plot_napari(moving, viewer=viewer, name="moving")
        plot_napari(fixed, viewer=viewer, name="fixed")
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._new_fixed_mask_btn.click()
        registration_panel._new_moving_mask_btn.click()
        fixed_layer = viewer.layers["Fixed mask"]
        moving_layer = viewer.layers["Moving mask"]
        fixed_layer.data[0, :2, :2] = 2
        moving_layer.data[-1, -2:, -2:] = 3
        registration_panel._fixed_mask_combo.setCurrentText(fixed_layer.name)
        registration_panel._moving_mask_combo.setCurrentText(moving_layer.name)

        registration_panel._run_btn.click()

        moving_image, fixed_image = captured_run["args"]
        for name, image, layer in (
            ("fixed_mask", fixed_image, fixed_layer),
            ("moving_mask", moving_image, moving_layer),
        ):
            mask = captured_run["kwargs"][name]
            canonicalize_mask(mask, image, name)
            np.testing.assert_array_equal(mask.values, layer.data > 0)

        # Replacing the array between runs must also replace the mask.
        registration_panel._worker.finished.emit()
        fixed_layer.data = np.flip(fixed_layer.data, axis=0).copy()
        registration_panel._run_btn.click()
        np.testing.assert_array_equal(
            captured_run["kwargs"]["fixed_mask"].values, fixed_layer.data > 0
        )

    def test_run_uses_painted_edits_to_loaded_mask(
        self, viewer, registration_panel, captured_run, sample_voxeldata_3d
    ):
        """A mask opened with its own VoxelData array reflects subsequent painting.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and mask.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        sample_voxeldata_3d : xarray.DataArray
            Image defining the mask grid.
        """
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="moving")
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="fixed")
        mask = xr.zeros_like(sample_voxeldata_3d, dtype=bool)
        _, [layer] = plot_napari(mask, viewer=viewer, name="mask")
        painted = np.asarray(layer.data)
        painted[1:3] = 2
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._moving_mask_combo.setCurrentText(layer.name)

        registration_panel._run_btn.click()

        np.testing.assert_array_equal(
            captured_run["kwargs"]["moving_mask"].values, painted > 0
        )

    def test_run_uses_mask_painted_on_signals_panel_labels(
        self, viewer, registration_panel, captured_run, sample_voxeldata_3d
    ):
        """Labels added from the Signals panel and painted give a non-empty mask.

        Such a layer carries all-zero label templates in its metadata, which must
        not be read in place of the painted labels.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and mask.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        sample_voxeldata_3d : xarray.DataArray
            Image defining the mask grid.
        """
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="moving")
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="fixed")
        SignalPanel(viewer)._new_labels_btn.click()
        layer = viewer.layers["Labels (3D)"]
        painted = np.asarray(layer.data)
        painted[1:3] = 2
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._moving_mask_combo.setCurrentText(layer.name)

        registration_panel._run_btn.click()

        mask = captured_run["kwargs"]["moving_mask"]
        assert mask.values.any()
        np.testing.assert_array_equal(mask.values, painted > 0)

    def test_run_rejects_mismatched_mask(
        self, viewer, registration_panel, captured_run, sample_voxeldata_3d
    ):
        """A mask with the wrong shape is flagged before building the worker.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and mask.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        sample_voxeldata_3d : xarray.DataArray
            Image whose full grid is required for the mask.
        """
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="moving")
        plot_napari(sample_voxeldata_3d, viewer=viewer, name="fixed")
        mask = sample_voxeldata_3d.isel(k=slice(None, 2)) > 0
        plot_napari(mask, viewer=viewer, name="short mask")
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._fixed_mask_combo.setCurrentText("short mask")

        registration_panel._run_btn.click()

        assert "Mask layer 'short mask' does not match the grid" in (
            registration_panel._status.text()
        )
        assert not registration_panel._status.isHidden()
        assert not captured_run

    @pytest.mark.parametrize(
        "direction",
        [
            # k and j swapped: still a valid affine, but off-diagonal, so it is not
            # axis-aligned.
            np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
            # 270° about z: rounding leaves cosines of about -2e-16 on the diagonal,
            # which must not be read as reversed axes.
            np.array(
                [
                    [1.0, 0.0, 0.0],
                    [0.0, np.cos(1.5 * np.pi), 1.0],
                    [0.0, -1.0, np.cos(1.5 * np.pi)],
                ]
            ),
        ],
        ids=["swapped_axes", "270_degrees"],
    )
    def test_mask_buttons_use_affine_spacing_and_origin_for_oblique_reference(
        self, viewer, registration_panel, direction
    ):
        """Mask scale/translate come from the affine, not raw coordinate diffs.

        Regression test: with an oblique (non-axis-aligned) voxel-to-world index,
        per-dimension coordinate differences give the wrong spacing/origin -- only
        the affine itself (via `.vd.spacing`/`.vd.origin`) is correct.
        """
        moving = create_voxeldata(
            np.zeros((4, 6, 8), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.3, 0.2, 0.1),
            origin=(1.0, 2.0, 3.0),
            direction=direction,
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        registration_panel._moving_combo.setCurrentText("moving")

        registration_panel._new_moving_mask_btn.click()

        moving_mask = viewer.layers["Moving mask"]
        expected_spacing = moving.vd.spacing
        expected_origin = moving.vd.origin
        world_dim = {"k": "z", "j": "y", "i": "x"}
        np.testing.assert_allclose(
            moving_mask.scale, [expected_spacing[d] for d in ("k", "j", "i")]
        )
        np.testing.assert_allclose(
            moving_mask.translate,
            [expected_origin[world_dim[d]] for d in ("k", "j", "i")],
        )

    def test_mask_button_follows_reversed_reference_axes(
        self, viewer, registration_panel
    ):
        """The mask covers a reference whose axes run against the world axes (#658)."""
        moving = create_voxeldata(
            np.zeros((4, 6, 8), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.3, 0.2, 0.1),
            origin=(1.0, 2.0, 3.0),
        ).vd.rotate(180, "z")
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        registration_panel._moving_combo.setCurrentText("moving")

        registration_panel._new_moving_mask_btn.click()

        mask = viewer.layers["Moving mask"]
        affine = moving.vd.voxel_to_world
        np.testing.assert_allclose(mask.scale, np.diag(affine)[:3])
        np.testing.assert_allclose(mask.translate, affine[:3, 3])

    def test_mask_buttons_require_selected_reference_layer(
        self, viewer, registration_panel
    ):
        assert not registration_panel._new_moving_mask_btn.isEnabled()
        assert not registration_panel._new_fixed_mask_btn.isEnabled()

        registration_panel._new_moving_mask_btn.click()
        registration_panel._new_fixed_mask_btn.click()

        assert len(viewer.layers) == 0

    def test_align_layers_run_uses_selected_initial_transform(
        self, viewer, registration_panel, captured_run
    ):
        """A stored transform chosen as initialization is passed to the run."""
        moving = create_voxeldata(
            np.zeros((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        fixed = create_voxeldata(
            np.ones((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        affine = np.eye(4, dtype=float)
        affine[1, 3] = 0.5
        affine[2, 3] = -0.25
        transform_payload = make_affine_transform_payload(
            affine,
            reference=fixed,
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="rigid",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )

        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            fixed.values, name="fixed", metadata={"displayed_xarray": fixed}
        )
        viewer.add_image(
            fixed.values,
            name="Previous registered",
            metadata={"confusius_transform": transform_payload},
        )
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._scale_combo.setCurrentText("square root")
        registration_panel._fixed_scale_combo.setCurrentText("none")
        _select_data(
            registration_panel._initialization_combo,
            ("layer", viewer.layers["Previous registered"]),
        )

        registration_panel._run_btn.click()

        kwargs = captured_run["kwargs"]
        args = captured_run["args"]
        np.testing.assert_array_equal(kwargs["initialization"], affine)
        assert kwargs["moving_intensity_scaling"] == "sqrt"
        assert kwargs["fixed_intensity_scaling"] == "none"
        # Scaling happens inside register_volume; the panel passes raw data.
        np.testing.assert_array_equal(args[0].values, moving.values)
        np.testing.assert_array_equal(args[1].values, fixed.values)

    def test_align_layers_run_uses_selected_manual_napari_transform(
        self, viewer, registration_panel, captured_run
    ):
        """A layer moved by hand in napari initializes with the inverse of its move.

        The layer's 5D affine (time included) is reduced to its spatial part.
        """
        moving = create_voxeldata(
            np.zeros((2, 4, 6, 8), dtype=np.float32),
            dims=("time", "k", "j", "i"),
            time=np.arange(2),
            spacing=(0.3, 0.2, 0.1),
        )
        fixed = create_voxeldata(
            np.ones((2, 4, 6, 8), dtype=np.float32),
            dims=("time", "k", "j", "i"),
            time=np.arange(2),
            spacing=(0.3, 0.2, 0.1),
        )
        moving_layer = viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            fixed.values, name="fixed", metadata={"displayed_xarray": fixed}
        )
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")

        manual_affine = np.eye(5)
        manual_affine[0, 4] = 9.0
        manual_affine[1, 4] = 0.5
        manual_affine[2, 4] = -0.25
        manual_affine[3, 3] = 1.1
        manual_affine[3, 4] = 0.75
        moving_layer.affine = manual_affine
        QApplication.processEvents()
        _select_data(registration_panel._initialization_combo, ("manual", moving_layer))

        registration_panel._run_btn.click()

        expected = np.array(
            [
                [1.0, 0.0, 0.0, -0.5],
                [0.0, 1.0, 0.0, 0.25],
                [0.0, 0.0, 1.0 / 1.1, -0.75 / 1.1],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        np.testing.assert_allclose(captured_run["kwargs"]["initialization"], expected)
        # Layer alignment averages time series into a single volume.
        assert captured_run["args"][0].dims == ("k", "j", "i")

    @pytest.mark.parametrize(
        ("correct_motion", "transform", "weights"),
        [
            (False, "rigid", [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
            (True, "translation", [0.7, 0.8, 0.9]),
        ],
    )
    def test_run_passes_mode_specific_worker_kwargs(
        self,
        viewer,
        registration_panel,
        captured_run,
        correct_motion,
        transform,
        weights,
    ):
        """Optimizer weights, masks, threads and reference time reach the worker."""
        if correct_motion:
            moving = create_voxeldata(
                np.zeros((2, 4, 6, 8), dtype=np.float32),
                dims=("time", "k", "j", "i"),
                time=np.arange(2),
                spacing=(0.3, 0.2, 0.1),
            )
            viewer.add_image(
                moving.values, name="moving", metadata={"displayed_xarray": moving}
            )
            registration_panel._time_series_radio.setChecked(True)
            registration_panel._moving_combo.setCurrentText("moving")
        else:
            moving = create_voxeldata(
                np.zeros((4, 6, 8), dtype=np.float32),
                dims=("k", "j", "i"),
                spacing=(0.3, 0.2, 0.1),
            )
            fixed = moving.copy(data=np.ones((4, 6, 8), dtype=np.float32))
            _, [moving_layer] = plot_napari(moving, viewer=viewer, name="moving")
            _, [fixed_layer] = plot_napari(fixed, viewer=viewer, name="fixed")
            fixed_mask = np.zeros((4, 6, 8), dtype=np.int32)
            fixed_mask[1:3] = 2
            viewer.add_labels(
                fixed_mask,
                name="fixed mask",
                scale=fixed_layer.scale,
                translate=fixed_layer.translate,
            )
            viewer.add_labels(
                np.ones_like(fixed_mask),
                name="moving mask",
                scale=moving_layer.scale,
                translate=moving_layer.translate,
            )
            registration_panel._moving_combo.setCurrentText("moving")
            registration_panel._fixed_combo.setCurrentText("fixed")
            registration_panel._fixed_mask_combo.setCurrentText("fixed mask")
            registration_panel._moving_mask_combo.setCurrentText("moving mask")
            registration_panel._sitk_threads_spin.setValue(3)

        registration_panel._transform_combo.setCurrentText(transform)
        registration_panel._optimizer_weights_check.setChecked(True)
        for spin, value in zip(
            registration_panel._optimizer_weight_spins, weights, strict=False
        ):
            spin.setValue(value)

        registration_panel._run_btn.click()

        kwargs = captured_run["kwargs"]
        assert kwargs["optimizer_weights"] == weights
        if correct_motion:
            assert kwargs["reference_time"] == 0
            assert kwargs["fixed"] is None
            assert kwargs["fixed_intensity_scaling"] is None
        else:
            assert kwargs["sitk_threads"] == 3
            # Masks select the labelled voxels, whatever their label value.
            np.testing.assert_array_equal(kwargs["fixed_mask"].values, fixed_mask > 0)
            assert kwargs["moving_mask"].values.all()

    def test_correct_motion_run_passes_fixed_layer(
        self, viewer, registration_panel, captured_run
    ):
        """Targeting a fixed layer passes it instead of a reference time."""
        moving = create_voxeldata(
            np.zeros((2, 4, 6, 8), dtype=np.float32),
            dims=("time", "k", "j", "i"),
            time=np.arange(2),
            spacing=(0.3, 0.2, 0.1),
        )
        fixed = create_voxeldata(
            np.ones((4, 6, 8), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.3, 0.2, 0.1),
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            fixed.values, name="target", metadata={"displayed_xarray": fixed}
        )
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_layer_radio.setChecked(True)
        registration_panel._fixed_combo.setCurrentText("target")
        registration_panel._scale_combo.setCurrentText("square root")
        registration_panel._fixed_scale_combo.setCurrentText("none")

        registration_panel._run_btn.click()

        kwargs = captured_run["kwargs"]
        assert kwargs["reference_time"] is None
        np.testing.assert_array_equal(kwargs["fixed"].values, fixed.values)
        assert kwargs["fixed_intensity_scaling"] == "none"
        assert kwargs["moving_intensity_scaling"] == "sqrt"

    def test_run_registers_moving_onto_fixed(
        self, real_viewer, real_registration_panel, synchronous_workers
    ):
        """Clicking Run registers for real and shows the aligned scan.

        The moving scan is the fixed one shifted by one voxel along `i`; the
        estimated translation undoes the shift. The red/cyan previews keep the
        source layers' gamma, and the live preview becomes the result layer.
        """
        j, i = np.mgrid[:24, :24]
        blob = np.exp(-((j - 11.5) ** 2 + (i - 11.0) ** 2) / 18.0)[None]
        fixed = create_voxeldata(
            blob.astype(np.float32), dims=("k", "j", "i"), spacing=(0.1, 0.1, 0.1)
        )
        moving = fixed.copy(data=np.roll(fixed.values, 1, axis=-1))
        moving_layer = real_viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        fixed_layer = real_viewer.add_image(
            fixed.values, name="fixed", metadata={"displayed_xarray": fixed}
        )
        moving_layer.gamma = 0.4
        fixed_layer.gamma = 0.6
        panel = real_registration_panel
        panel._moving_combo.setCurrentText("moving")
        panel._fixed_combo.setCurrentText("fixed")
        panel._transform_combo.setCurrentText("translation")
        panel._scale_combo.setCurrentText("none")
        panel._fixed_scale_combo.setCurrentText("none")

        panel._run_btn.click()

        (result_layer,) = [
            layer for layer in real_viewer.layers if layer.name.startswith("Registered")
        ]
        assert result_layer.name == "Registered (translation)"
        assert result_layer.metadata["registration_status"] == "completed"
        assert (
            result_layer.metadata["displayed_xarray"].attrs["registration_operation"]
            == "register_volume"
        )
        affine = get_affine_transform_from_payload(
            result_layer.metadata["confusius_transform"]
        )
        np.testing.assert_array_equal(
            affine, result_layer.metadata["registration_transform"]
        )
        np.testing.assert_allclose(affine[:3, 3], [0.0, 0.0, 0.1], atol=1e-3)
        # Away from the wrapped-around border, the result matches the fixed scan.
        np.testing.assert_allclose(
            np.asarray(result_layer.data)[..., 2:-2],
            fixed.values[..., 2:-2],
            atol=0.02,
        )
        assert real_viewer.layers["Fixed"].gamma == pytest.approx(0.6)
        assert real_viewer.layers["Moving"].gamma == pytest.approx(0.4)
        assert result_layer.gamma == pytest.approx(0.4)
        assert not panel._run_btn.isHidden()
        assert panel._abort_btn.isHidden()

    def test_correct_motion_run_registers_each_frame(
        self, viewer, registration_panel, synchronous_workers
    ):
        """Clicking Run aligns every frame on the reference one, for real.

        Frame 1 is frame 0 shifted by one voxel along `i`; after correction all
        frames match frame 0.
        """
        j, i = np.mgrid[:24, :24]
        blob = np.exp(-((j - 11.5) ** 2 + (i - 11.0) ** 2) / 18.0)[None]
        frames = np.stack([blob, np.roll(blob, 1, axis=-1), blob]).astype(np.float32)
        moving = create_voxeldata(
            frames,
            dims=("time", "k", "j", "i"),
            time=np.arange(3.0),
            spacing=(0.1, 0.1, 0.1),
        )
        viewer.add_image(
            moving.values, name="series", metadata={"displayed_xarray": moving}
        )
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("series")
        registration_panel._transform_combo.setCurrentText("translation")
        registration_panel._scale_combo.setCurrentText("none")
        registration_panel._learning_rate_edit.setValue(0.1)
        registration_panel._n_jobs_spin.setValue(1)

        registration_panel._run_btn.click()

        corrected = np.asarray(viewer.layers["Motion corrected"].data)
        # Away from the wrapped-around border, every frame matches frame 0.
        for frame in corrected:
            np.testing.assert_allclose(frame[..., 2:-2], blob[..., 2:-2], atol=5e-3)
        layer = viewer.layers["Motion corrected"]
        assert layer.metadata["registration_operation"] == "register_volumewise"
        assert layer.metadata["reference_time"] == 0
        assert not registration_panel._run_btn.isHidden()

    def test_abort_signals_the_running_registration(
        self, viewer, registration_panel, captured_run, sample_voxeldata_3d
    ):
        """While a run is busy, Abort sets the run's cancellation event."""
        viewer.add_image(
            sample_voxeldata_3d.values,
            name="moving",
            metadata={"displayed_xarray": sample_voxeldata_3d},
        )
        viewer.add_image(
            sample_voxeldata_3d.values,
            name="fixed",
            metadata={"displayed_xarray": sample_voxeldata_3d},
        )
        registration_panel._fixed_combo.setCurrentText("fixed")

        registration_panel._run_btn.click()

        assert registration_panel._run_btn.isHidden()
        assert not registration_panel._abort_btn.isHidden()
        abort_event = captured_run["kwargs"]["abort_event"]
        assert not abort_event.is_set()

        registration_panel._abort_btn.click()

        assert abort_event.is_set()
        assert not registration_panel._abort_btn.isEnabled()
        assert registration_panel._abort_btn.text() == "Aborting…"


class TestValidation:
    def test_same_moving_and_fixed_is_flagged(self, viewer, registration_panel):
        viewer.add_image(np.zeros((4, 6), dtype=np.float32), name="same")
        registration_panel._moving_combo.setCurrentText("same")
        registration_panel._fixed_combo.setCurrentText("same")

        assert not registration_panel._run_btn.isEnabled()
        assert not registration_panel._layer_validation.isHidden()
        assert "must be different" in registration_panel._layer_validation.text()

    def test_correct_motion_requires_time_dimension(self, viewer, registration_panel):
        viewer.add_image(np.zeros((4, 6), dtype=np.float32), name="vol")
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("vol")

        assert not registration_panel._run_btn.isEnabled()
        assert (
            "Motion correction requires" in registration_panel._layer_validation.text()
        )

    def test_correct_motion_fixed_target_requires_fixed_layer(
        self, viewer, registration_panel, sample_voxeldata_3dt, sample_voxeldata_3d
    ):
        viewer.add_image(
            sample_voxeldata_3dt.values,
            name="moving",
            metadata={"displayed_xarray": sample_voxeldata_3dt},
        )
        viewer.add_image(
            sample_voxeldata_3d.values,
            name="target",
            metadata={"displayed_xarray": sample_voxeldata_3d},
        )
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_layer_radio.setChecked(True)
        registration_panel._fixed_combo.setCurrentIndex(-1)

        assert not registration_panel._run_btn.isEnabled()
        assert "Select a fixed layer" in registration_panel._layer_validation.text()

        registration_panel._fixed_combo.setCurrentText("target")

        assert registration_panel._run_btn.isEnabled()

    def test_correct_motion_rejects_fixed_layer_with_time_dimension(
        self, viewer, registration_panel, sample_voxeldata_3dt
    ):
        viewer.add_image(
            sample_voxeldata_3dt.values,
            name="moving",
            metadata={"displayed_xarray": sample_voxeldata_3dt},
        )
        viewer.add_image(
            sample_voxeldata_3dt.values,
            name="other series",
            metadata={"displayed_xarray": sample_voxeldata_3dt},
        )
        registration_panel._time_series_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_layer_radio.setChecked(True)
        registration_panel._fixed_combo.setCurrentText("other series")

        assert not registration_panel._run_btn.isEnabled()
        assert (
            registration_panel._layer_validation.text()
            == "Fixed layer must not have a time dimension."
        )
        assert "border" in registration_panel._fixed_combo.styleSheet()

        # The reference-time target has no such restriction.
        registration_panel._reference_time_radio.setChecked(True)

        assert registration_panel._run_btn.isEnabled()
        assert registration_panel._fixed_combo.styleSheet() == ""

    def test_align_layers_accepts_time_series_by_averaging(
        self, viewer, registration_panel, sample_voxeldata_3dt
    ):
        moving = sample_voxeldata_3dt.copy(
            data=np.zeros(sample_voxeldata_3dt.shape, dtype=np.float32)
        )
        fixed = sample_voxeldata_3dt.copy(
            data=np.ones(sample_voxeldata_3dt.shape, dtype=np.float32)
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            fixed.values, name="fixed", metadata={"displayed_xarray": fixed}
        )
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")

        assert registration_panel._run_btn.isEnabled()


class TestTransforms:
    def test_bspline_payload_round_trip_preserves_geometry(self, tmp_path):
        transform = _make_bspline_transform()
        init = np.eye(4)
        init[:3, 3] = [1.0, -2.0, 3.0]
        transform = transform.vd.assign_transforms(bspline_initialization=init)
        payload = make_bspline_transform_payload(
            transform,
            reference=transform.isel(component=0, drop=True),
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="bspline",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        path = tmp_path / "transform.nii.gz"
        save_transform_payload(path, payload)
        roundtripped = get_bspline_transform_from_payload(load_transform_payload(path))

        np.testing.assert_array_equal(
            roundtripped.coords["component"].values, ["k", "j", "i"]
        )
        np.testing.assert_allclose(
            roundtripped.coords["y"].isel(k=0, i=0).values, [0.0, 0.2, 0.4]
        )
        np.testing.assert_allclose(
            roundtripped.coords["x"].isel(k=0, j=0).values, [0.0, 0.1, 0.2, 0.3]
        )
        np.testing.assert_allclose(roundtripped.values, transform.values)
        np.testing.assert_array_equal(
            roundtripped.vd.transforms["bspline_initialization"],
            transform.vd.transforms["bspline_initialization"],
        )

    def test_affine_payload_roundtrip(self, tmp_path):
        reference = create_voxeldata(
            np.ones((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        payload = make_affine_transform_payload(
            np.eye(3),
            reference=reference,
            source=reference,
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="rigid",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )

        path = tmp_path / "transform.json"
        save_transform_payload(path, payload)
        loaded = load_transform_payload(path)

        assert loaded["source_layer_name"] == "moving"
        assert loaded["name"] == "moving → fixed (rigid)"
        assert get_output_grid_from_payload(loaded)["shape"] == [1, 4, 6]
        input_grid = get_input_grid_from_payload(loaded)
        assert input_grid is not None
        assert input_grid["shape"] == [1, 4, 6]
        np.testing.assert_array_equal(
            get_affine_transform_from_payload(loaded), np.eye(3)
        )

    def test_bspline_payload_missing_voxel_to_world_index_is_rejected(self):
        reference = create_voxeldata(
            np.ones((3, 4), dtype=np.float32), dims=("j", "i"), spacing=(1.0, 0.2, 0.1)
        )
        # A B-spline control-point grid must be a canonical, voxel-to-world-index-backed
        # DataArray; a plain DataArray with world-named dims and no index is rejected.
        transform = xr.DataArray(
            np.arange(2 * 3 * 4, dtype=float).reshape(2, 3, 4),
            dims=["component", "y", "x"],
            coords={"component": xr.DataArray(["y", "x"], dims=["component"])},
            attrs={"transform_type": "bspline_transform", "order": 3},
        )

        with pytest.raises(ValueError, match="native voxel dimensions"):
            make_bspline_transform_payload(
                transform,
                reference=reference,
                source=reference,
                source_layer_name="moving",
                target_layer_name="fixed",
                operation="register_volume",
                transform_model="bspline",
                metric="correlation",
                diagnostics=_make_diagnostics(),
            )

    def test_bspline_transform_is_not_offered_for_initialization(
        self, viewer, registration_panel
    ):
        moving = create_voxeldata(
            np.zeros((3, 4), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        payload = make_bspline_transform_payload(
            _make_bspline_transform(),
            reference=moving,
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="bspline",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        viewer.add_image(
            moving.values,
            name="Registered (bspline)",
            metadata={"displayed_xarray": moving, "confusius_transform": payload},
        )

        transform_items = [
            registration_panel._transform_source_combo.itemText(i)
            for i in range(registration_panel._transform_source_combo.count())
        ]
        initialization_items = [
            registration_panel._initialization_combo.itemText(i)
            for i in range(registration_panel._initialization_combo.count())
        ]

        assert "moving → fixed (bspline)" in transform_items
        assert "moving → fixed (bspline)" not in initialization_items

    def test_apply_transform_uses_bspline_payload(
        self, viewer, registration_panel, synchronous_workers, monkeypatch
    ):
        moving = create_voxeldata(
            np.arange(12, dtype=np.float32).reshape(3, 4),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        transform = _make_bspline_transform().astype(float)
        payload = make_bspline_transform_payload(
            transform,
            reference=moving,
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="bspline",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            moving.values,
            name="Registered (bspline)",
            metadata={"displayed_xarray": moving, "confusius_transform": payload},
        )
        registration_panel._transform_source_combo.setCurrentText(
            "moving → fixed (bspline)"
        )
        registration_panel._transform_target_combo.setCurrentText("moving")

        output_grid = get_output_grid_from_payload(payload)
        expected = create_voxeldata(
            np.full(output_grid["shape"], 7.0, dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=output_grid["spacing"],
            origin=output_grid["origin"],
        )
        resample_calls = []

        def _fake_resample_volume(*args: Any, **kwargs: Any) -> xr.DataArray:
            resample_calls.append(args)
            return expected

        monkeypatch.setattr(
            "confusius._napari._registration._panel_transforms.resample_volume",
            _fake_resample_volume,
        )

        registration_panel._apply_transform_btn.click()

        ((_, used_transform),) = resample_calls
        xr.testing.assert_identical(used_transform, transform)
        layer = viewer.layers["moving → fixed"]
        result = layer.metadata["displayed_xarray"]
        np.testing.assert_array_equal(result.values, expected.values)
        np.testing.assert_allclose(result.coords["y"], expected.coords["y"])
        np.testing.assert_allclose(result.coords["x"], expected.coords["x"])
        assert layer.metadata["transform_source"] == "moving → fixed (bspline)"
        assert layer.metadata["registration_operation"] == "apply_transform"

    def test_apply_transform_layers_keep_grid_units_and_singleton_spacing(
        self, viewer, registration_panel, synchronous_workers
    ):
        target = create_voxeldata(
            np.zeros((1, 5, 7), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.4, 0.3, 0.3),
        )
        moving = target.copy()
        payload = make_affine_transform_payload(
            np.eye(4),
            reference=target,
            source=moving,
            source_layer_name="moving",
            target_layer_name="target",
            operation="register_volume",
            transform_model="affine",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        viewer.add_image(
            moving.values, name="moving", metadata={"displayed_xarray": moving}
        )
        viewer.add_image(
            target.values,
            name="Registered",
            metadata={"displayed_xarray": target, "confusius_transform": payload},
        )
        registration_panel._transform_source_combo.setCurrentText(
            "moving → target (affine)"
        )
        registration_panel._transform_target_combo.setCurrentText("moving")

        registration_panel._apply_transform_btn.click()
        registration_panel._apply_inverse_transform_btn.click()

        for layer_name in ("moving → target", "moving → moving"):
            layer = viewer.layers[layer_name]
            assert layer.blending == "additive"
            np.testing.assert_allclose(layer.scale, (0.4, 0.3, 0.3))
            assert tuple(str(u) for u in layer.units) == ("millimeter",) * 3
            result = layer.metadata["displayed_xarray"]
            assert result.coords["y"].attrs["units"] == "mm"

    def test_apply_inverse_transform_uses_inverse_affine_and_input_grid(
        self, viewer, registration_panel, synchronous_workers
    ):
        source = create_voxeldata(
            np.zeros((2, 20, 20), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(0.3, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        source.values[:, 5:10, 6:11] = 1.0
        affine = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -0.4],
                [0.0, 0.0, 1.0, 0.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        target = resample_volume(
            source,
            affine,
            output_sizes=source.sizes,
            output_spacing={"k": 0.3, "j": 0.2, "i": 0.1},
            output_origin={"z": 0.0, "y": 0.0, "x": 0.0},
            output_direction=np.eye(3),
            interpolation="nearest",
        )
        payload = make_affine_transform_payload(
            affine,
            reference=target,
            source=source,
            source_layer_name="source",
            target_layer_name="target",
            operation="register_volume",
            transform_model="affine",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        viewer.add_image(
            source.values, name="source", metadata={"displayed_xarray": source}
        )
        viewer.add_image(
            target.values, name="target", metadata={"displayed_xarray": target}
        )
        viewer.add_image(
            target.values,
            name="Registered",
            metadata={"displayed_xarray": target, "confusius_transform": payload},
        )
        registration_panel._transform_source_combo.setCurrentText(
            "source → target (affine)"
        )
        registration_panel._transform_target_combo.setCurrentText("target")

        registration_panel._apply_inverse_transform_btn.click()

        layer = viewer.layers["target → source"]
        result = layer.metadata["displayed_xarray"]
        np.testing.assert_allclose(result.values, source.values, atol=1e-6)
        assert tuple(result.dims) == tuple(source.dims)
        np.testing.assert_allclose(result.coords["y"], source.coords["y"])
        np.testing.assert_allclose(result.coords["x"], source.coords["x"])
        assert layer.metadata["transform_source"] == "source → target (affine)"
        assert layer.metadata["registration_operation"] == "apply_inverse_transform"

    def test_apply_inverse_transform_uses_approximate_inverse_bspline_and_input_grid(
        self, viewer, registration_panel, synchronous_workers, monkeypatch
    ):
        source = create_voxeldata(
            np.arange(12, dtype=np.float32).reshape(3, 4),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        target = create_voxeldata(
            np.arange(30, dtype=np.float32).reshape(5, 6),
            dims=("j", "i"),
            spacing=(1.0, 0.3, 0.15),
        )
        bspline = _make_bspline_transform().astype(float)
        payload = make_bspline_transform_payload(
            bspline,
            reference=target,
            source=source,
            source_layer_name="source",
            target_layer_name="target",
            operation="register_volume",
            transform_model="bspline",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        viewer.add_image(
            source.values, name="source", metadata={"displayed_xarray": source}
        )
        viewer.add_image(
            target.values, name="target", metadata={"displayed_xarray": target}
        )
        viewer.add_image(
            target.values,
            name="Registered",
            metadata={"displayed_xarray": target, "confusius_transform": payload},
        )
        registration_panel._transform_source_combo.setCurrentText(
            "source → target (bspline)"
        )
        registration_panel._transform_target_combo.setCurrentText("target")

        calls: dict[str, Any] = {}
        input_grid = get_input_grid_from_payload(payload)
        assert input_grid is not None
        inverse_field = xr.DataArray(
            np.zeros((2, *input_grid["shape"]), dtype=np.float32),
            dims=["component", *input_grid["dims"]],
            coords={
                "component": xr.DataArray([0, 1], dims=["component"]),
                **{
                    dim: xr.DataArray(
                        input_grid["origin"][i]
                        + np.arange(input_grid["shape"][i]) * input_grid["spacing"][i],
                        dims=[dim],
                    )
                    for i, dim in enumerate(input_grid["dims"])
                },
            },
            attrs={"type": "displacement_field_transform"},
        )
        expected = create_voxeldata(
            np.full(input_grid["shape"], 9.0, dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=input_grid["spacing"],
            origin=input_grid["origin"],
        )

        def _fake_sample_displacement_field(
            transform: Any, **grid: Any
        ) -> xr.DataArray:
            calls["sample_transform"] = transform
            calls["sample_grid"] = grid
            return inverse_field

        def _fake_invert_displacement_field(field: xr.DataArray) -> xr.DataArray:
            calls["invert_field"] = field
            return inverse_field

        def _fake_resample_volume(*args: Any, **kwargs: Any) -> xr.DataArray:
            calls["resample_args"] = args
            calls["resample_kwargs"] = kwargs
            return expected

        monkeypatch.setattr(
            "confusius._napari._registration._panel_transforms.sample_displacement_field",
            _fake_sample_displacement_field,
        )
        monkeypatch.setattr(
            "confusius._napari._registration._panel_transforms.invert_displacement_field",
            _fake_invert_displacement_field,
        )
        monkeypatch.setattr(
            "confusius._napari._registration._panel_transforms.resample_volume",
            _fake_resample_volume,
        )

        registration_panel._apply_inverse_transform_btn.click()

        assert calls["sample_transform"].identical(bspline)
        assert calls["sample_grid"] == {
            "shape": input_grid["shape"],
            "spacing": input_grid["spacing"],
            "origin": input_grid["origin"],
            "dims": input_grid["dims"],
        }
        assert calls["invert_field"] is inverse_field
        assert calls["resample_args"][0] is target
        assert calls["resample_args"][1] is inverse_field
        resample_kwargs = calls["resample_kwargs"]
        np.testing.assert_allclose(
            resample_kwargs.pop("output_direction"), input_grid["direction"]
        )
        assert resample_kwargs == {
            "output_sizes": dict(zip(VOXEL_DIMS, input_grid["shape"], strict=True)),
            "output_spacing": dict(zip(VOXEL_DIMS, input_grid["spacing"], strict=True)),
            "output_origin": dict(zip(WORLD_DIMS, input_grid["origin"], strict=True)),
            "interpolation": "linear",
        }

        layer = viewer.layers["target → source"]
        result = layer.metadata["displayed_xarray"]
        np.testing.assert_array_equal(result.values, expected.values)
        assert layer.metadata["transform_source"] == "source → target (bspline)"
        assert layer.metadata["registration_operation"] == "apply_inverse_transform"
        assert (
            "approximate" in registration_panel._apply_inverse_transform_btn.toolTip()
        )


class TestVolumewiseProgress:
    def test_setup_updates_progress_bar_and_output_layer(
        self, viewer, registration_panel
    ):
        moving = create_voxeldata(
            np.linspace(-2.0, 3.0, 3 * 4 * 6, dtype=np.float32).reshape(3, 4, 6),
            dims=("time", "j", "i"),
            time=np.arange(3, dtype=float),
            spacing=(1.0, 0.2, 0.1),
        )
        moving_layer = viewer.add_image(
            moving.values,
            name="series",
            metadata={"displayed_xarray": moving},
        )
        progress = setup_volumewise_progress(
            registration_panel,
            moving_layer=moving_layer,
            moving=moving,
            layer_name="Motion corrected",
        )

        assert "Moving" in viewer.layers
        assert registration_panel._progress.maximum() == 3
        assert registration_panel._progress.value() == 0
        np.testing.assert_array_equal(
            np.asarray(viewer.layers["Motion corrected"].data),
            np.full(moving.shape, float(moving.min()), dtype=np.float32),
        )

        frame = create_voxeldata(
            np.ones((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
        )
        progress.frame_completed(1, frame, _make_diagnostics(n_iterations=2))

        assert registration_panel._progress.value() == 1
        np.testing.assert_array_equal(
            np.asarray(viewer.layers["Motion corrected"].data)[1],
            np.asarray(frame.values),
        )


class TestFinishedCallbacks:
    def test_volume_result_adds_bspline_transform_metadata(
        self, viewer, registration_panel
    ):
        fixed = create_voxeldata(
            np.ones((3, 4), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        registered = fixed.copy()
        transform = _make_bspline_transform()
        diagnostics = _make_diagnostics()

        payload = {
            "operation": "register_volume",
            "moving_layer_name": "moving",
            "fixed_layer_name": "fixed",
            "transform": "bspline",
            "metric": "correlation",
            "learning_rate": "auto",
            "number_of_iterations": 100,
            "use_multi_resolution": False,
            "resample_interpolation": "linear",
        }

        on_registration_finished(
            registration_panel,
            payload,
            (registered, transform, diagnostics),
        )

        layer = viewer.layers["Registered (bspline)"]
        assert layer.metadata["registration_status"] == "completed"
        assert layer.metadata["confusius_transform"]["kind"] == "bspline"
        xr.testing.assert_identical(
            get_bspline_transform_from_payload(layer.metadata["confusius_transform"]),
            transform.astype(float),
        )

    def test_create_volume_progress_plotter_applies_initial_transform_to_preview_layers(
        self, real_viewer, real_registration_panel
    ):
        """Previews start from the initial transform and leave the camera alone."""
        moving_data = create_voxeldata(
            np.arange(24, dtype=np.float32).reshape(1, 4, 6),
            dims=("k", "j", "i"),
            spacing=(0.2, 0.2, 0.1),
        )
        moving = real_viewer.add_image(moving_data.values, name="moving")
        fixed = moving_data.copy(data=np.zeros((1, 4, 6), dtype=np.float32))
        plot_napari(fixed, viewer=real_viewer, name="fixed")
        fixed_layer = real_viewer.layers["fixed"]
        initial_transform = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.2],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=float,
        )
        # The user navigated to a custom 3D view before launching the run.
        real_viewer.dims.ndisplay = 3
        real_viewer.scene.camera.center = (1.0, 2.0, 3.0)
        real_viewer.scene.camera.zoom = 7.0
        view_before = (
            tuple(real_viewer.scene.camera.center),
            real_viewer.scene.camera.zoom,
        )

        create_volume_progress_plotter(
            real_registration_panel,
            moving_layer=moving,
            fixed_layer=fixed_layer,
            moving=moving_data,
            fixed=fixed,
            layer_name="Registered (rigid)",
            initial_transform=initial_transform,
        )

        expected = resample_like(moving_data, fixed, initial_transform)
        assert not np.allclose(expected.values, moving_data.values)
        np.testing.assert_allclose(
            np.asarray(real_viewer.layers["Moving"].data),
            np.asarray(expected.data),
        )
        np.testing.assert_allclose(
            np.asarray(real_viewer.layers["Registered (rigid)"].data),
            np.asarray(expected.data),
        )
        assert real_viewer.dims.ndisplay == 3
        assert (
            tuple(real_viewer.scene.camera.center),
            real_viewer.scene.camera.zoom,
        ) == view_before

    def test_progress_layer_data_updates_on_iteration(
        self, real_viewer, real_registration_panel
    ):
        moving_data = create_voxeldata(
            np.zeros((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        moving = real_viewer.add_image(
            np.zeros((4, 6), dtype=np.float32), name="moving"
        )
        fixed = create_voxeldata(
            np.zeros((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        fixed_layer = real_viewer.add_image(
            np.zeros((4, 6), dtype=np.float32), name="fixed"
        )

        create_volume_progress_plotter(
            real_registration_panel,
            moving_layer=moving,
            fixed_layer=fixed_layer,
            moving=moving_data,
            fixed=fixed,
            layer_name="Registered (rigid)",
        )

        next_arr = np.full((1, 4, 6), 0.5, dtype=np.float32)
        update_progress_layer(real_registration_panel, next_arr)
        np.testing.assert_array_equal(
            np.asarray(real_viewer.layers["Registered (rigid)"].data), next_arr
        )

        update_progress_layer(
            real_registration_panel, np.zeros((3, 6), dtype=np.float32)
        )
        np.testing.assert_array_equal(
            np.asarray(real_viewer.layers["Registered (rigid)"].data), next_arr
        )

        teardown_volume_progress(real_registration_panel)
        assert real_registration_panel._progress_layer is None
        assert "Registered (rigid)" not in {layer.name for layer in real_viewer.layers}

    def test_volumewise_result_adds_registered_layer(self, viewer, registration_panel):
        moving = create_voxeldata(
            np.zeros((3, 4, 6), dtype=np.float32),
            dims=("time", "j", "i"),
            time=np.arange(3, dtype=float),
            spacing=(1.0, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        moving_layer = viewer.add_image(
            moving.values,
            name="series",
            metadata={"displayed_xarray": moving},
        )
        setup_volumewise_progress(
            registration_panel,
            moving_layer=moving_layer,
            moving=moving,
            layer_name="Motion corrected",
        )

        registered = moving.copy(data=np.ones((3, 1, 4, 6), dtype=np.float32))
        registered.attrs["motion_params"] = object()
        payload = {
            "operation": "register_volumewise",
            "moving_layer_name": "series",
            "transform": "rigid",
            "metric": "correlation",
            "learning_rate": "auto",
            "number_of_iterations": 100,
            "use_multi_resolution": False,
            "resample_interpolation": "linear",
            "reference_time": None,
            "fixed_layer_name": "target",
        }

        on_registration_finished(registration_panel, payload, registered)

        layer = viewer.layers["Motion corrected"]
        np.testing.assert_array_equal(np.asarray(layer.data), registered.values)
        assert layer.metadata["reference_time"] is None
        assert layer.metadata["fixed_layer_name"] == "target"
        assert layer.metadata["registration_operation"] == "register_volumewise"
        assert {"Moving", "Motion corrected"}.issubset(
            {existing.name for existing in viewer.layers}
        )
        assert "registration_status" not in layer.metadata
        assert (
            layer.metadata["displayed_xarray"].attrs["registration_operation"]
            == "register_volumewise"
        )
        # Saving the layer writes `source_xarray`, so it must not be the preview.
        np.testing.assert_array_equal(
            layer.metadata["source_xarray"].values, registered.values
        )

    def test_unique_transform_and_result_names(self, viewer, registration_panel):
        fixed = create_voxeldata(
            np.ones((4, 6), dtype=np.float32),
            dims=("j", "i"),
            spacing=(1.0, 0.2, 0.1),
            origin=(0.0, 0.0, 0.0),
        )
        payload = {
            "operation": "register_volume",
            "moving_layer_name": "moving",
            "fixed_layer_name": "fixed",
            "transform": "rigid",
            "metric": "correlation",
            "learning_rate": "auto",
            "number_of_iterations": 100,
            "use_multi_resolution": False,
            "resample_interpolation": "linear",
        }
        transform = np.eye(3)
        diagnostics = _make_diagnostics()

        on_registration_finished(
            registration_panel,
            payload,
            (fixed.copy(), transform, diagnostics),
        )
        on_registration_finished(
            registration_panel,
            payload,
            (fixed.copy(), transform, diagnostics),
        )

        assert "Registered (rigid)" in {layer.name for layer in viewer.layers}
        assert "Registered (rigid) [1]" in {layer.name for layer in viewer.layers}
        names = [
            viewer.layers[name].metadata["confusius_transform"]["name"]
            for name in ("Registered (rigid)", "Registered (rigid) [1]")
        ]
        assert names == [
            "moving → fixed (rigid)",
            "moving → fixed (rigid) [1]",
        ]


def _make_rotated(values: np.ndarray, **kwargs: Any) -> xr.DataArray:
    """Return a VoxelData array on a grid rotated by 20 degrees in the z-y plane.

    Parameters
    ----------
    values : numpy.ndarray
        Array values, with `k`, `j` and `i` as last dimensions.
    **kwargs
        Extra arguments for `create_voxeldata`, such as `time`.

    Returns
    -------
    xarray.DataArray
        Oblique VoxelData array, displayed by napari on a resampled grid.
    """
    angle = np.deg2rad(20)
    affine = np.eye(4)
    affine[:3, :3] = np.array(
        [
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1],
        ]
    ) @ np.diag([0.4, 0.1, 0.1])
    dims = ("time", "k", "j", "i") if values.ndim == 4 else ("k", "j", "i")
    return create_voxeldata(values, dims=dims, voxel_to_world=affine, **kwargs)


def _get_displayed_values(data: xr.DataArray) -> np.ndarray:
    """Return the layer data `plot_napari` displays for `data`.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData array to display.

    Returns
    -------
    numpy.ndarray
        Data of the layer, resampled onto an axis-aligned grid for oblique `data`.
    """
    # `plot_napari` is annotated for `napari.Viewer`, a `ViewerModel` with a window.
    viewer: Any = ViewerModel()
    _, [layer] = plot_napari(data, viewer=viewer, layer_type="image")
    return np.asarray(layer.data)


class TestObliqueLayers:
    """Registration runs on the source array of oblique layers (#646)."""

    @pytest.mark.parametrize("operation", ["register_volume", "register_volumewise"])
    def test_run_registers_source_arrays(
        self, viewer, registration_panel, captured_run, operation
    ):
        """The worker gets the arrays the layers were created from."""
        rng = np.random.default_rng(0)
        moving = _make_rotated(rng.random((3, 4, 6, 8)), time=np.arange(3.0))
        fixed = _make_rotated(rng.random((4, 6, 8)))
        _, [moving_layer] = plot_napari(moving, viewer=viewer, name="moving")
        plot_napari(fixed, viewer=viewer, name="fixed")
        assert moving_layer.data.shape != moving.shape
        registration_panel._time_series_radio.setChecked(
            operation == "register_volumewise"
        )
        registration_panel._fixed_layer_radio.setChecked(True)
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")

        registration_panel._run_btn.click()

        if operation == "register_volume":
            moving_image, fixed_image = captured_run["args"]
            xr.testing.assert_identical(moving_image, moving.mean("time"))
        else:
            (moving_image,) = captured_run["args"]
            fixed_image = captured_run["kwargs"]["fixed"]
            xr.testing.assert_identical(moving_image, moving)
        xr.testing.assert_identical(fixed_image, fixed)

    def test_run_uses_displayed_array_when_source_is_none(
        self, viewer, registration_panel, captured_run, sample_voxeldata_3d
    ):
        """A `source_xarray` key holding `None` falls back to the displayed array."""
        for name in ("moving", "fixed"):
            viewer.add_image(
                sample_voxeldata_3d.values,
                name=name,
                metadata={
                    "displayed_xarray": sample_voxeldata_3d,
                    "source_xarray": None,
                },
            )
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")

        registration_panel._run_btn.click()

        moving_image, fixed_image = captured_run["args"]
        xr.testing.assert_identical(moving_image, sample_voxeldata_3d)
        xr.testing.assert_identical(fixed_image, sample_voxeldata_3d)

    @pytest.mark.parametrize("creator", ["panel", "signals", "draw"])
    def test_run_maps_painted_mask_onto_source_grid(
        self, viewer, registration_panel, captured_run, creator
    ):
        """A mask painted on the displayed grid selects its nearest source voxels.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and mask.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        creator : {"panel", "signals", "draw"}
            Whether the mask layer comes from the registration panel, the Signals
            panel, or `draw_napari_labels`.
        """
        moving = _make_rotated(np.random.default_rng(0).random((4, 6, 8)))
        if creator == "draw":
            _, layer = draw_napari_labels(moving, viewer=viewer, name="moving")
        else:
            plot_napari(moving, viewer=viewer, name="moving")
        plot_napari(moving, viewer=viewer, name="fixed")
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        if creator == "panel":
            registration_panel._new_moving_mask_btn.click()
            layer = viewer.layers["Moving mask"]
            # Saving the mask writes it on the grid of the moving image's own array.
            np.testing.assert_allclose(
                layer.metadata["source_xarray"].vd.voxel_to_world,
                moving.vd.voxel_to_world,
            )
            assert layer.metadata["displayed_xarray"].shape == layer.data.shape
        elif creator == "signals":
            SignalPanel(viewer)._new_labels_btn.click()
            layer = viewer.layers["Labels (3D)"]
        painted = np.random.default_rng(1).integers(0, 2, size=layer.data.shape)
        np.asarray(layer.data)[:] = painted
        registration_panel._moving_mask_combo.setCurrentText(layer.name)

        registration_panel._run_btn.click()

        # Naive nearest-neighbour oracle: each source voxel takes the value painted
        # on the display voxel closest to its world position.
        display_grid = (
            viewer.layers["moving"].metadata["displayed_xarray"].vd.voxel_to_world
        )
        source_grid = moving.vd.voxel_to_world
        voxels = np.indices(moving.shape).reshape(3, -1)
        world = source_grid[:3, :3] @ voxels + source_grid[:3, 3:]
        display_voxels = np.linalg.solve(
            display_grid[:3, :3], world - display_grid[:3, 3:]
        )
        nearest = tuple(np.rint(display_voxels).astype(int))
        expected = painted[nearest].reshape(moving.shape) > 0

        mask = captured_run["kwargs"]["moving_mask"]
        canonicalize_mask(mask, captured_run["args"][0], "moving_mask")
        assert 0 < expected.sum() < expected.size
        np.testing.assert_array_equal(mask.values, expected)

    def test_run_shows_result_on_fixed_source_grid(
        self, real_viewer, real_registration_panel, synchronous_workers
    ):
        """The result is registered on the fixed scan's own grid and overlays it.

        The moving scan is the fixed one shifted by one voxel along `i`, which the
        rotation in the z-y plane leaves along world `x`.
        """
        k, j, i = np.mgrid[:6, :24, :24]
        blob = np.exp(
            -((k - 2.5) ** 2 / 4.0 + (j - 11.5) ** 2 / 18.0 + (i - 11.0) ** 2 / 18.0)
        )
        fixed = _make_rotated(blob.astype(np.float32))
        moving = fixed.copy(data=np.roll(fixed.values, 1, axis=-1))
        plot_napari(moving, viewer=real_viewer, name="moving")
        _, [fixed_layer] = plot_napari(fixed, viewer=real_viewer, name="fixed")
        panel = real_registration_panel
        panel._moving_combo.setCurrentText("moving")
        panel._fixed_combo.setCurrentText("fixed")
        panel._transform_combo.setCurrentText("translation")
        panel._scale_combo.setCurrentText("none")
        panel._fixed_scale_combo.setCurrentText("none")

        panel._run_btn.click()

        result_layer = real_viewer.layers["Registered (translation)"]
        registered = result_layer.metadata["source_xarray"]
        assert registered.attrs["registration_operation"] == "register_volume"
        np.testing.assert_allclose(
            registered.vd.voxel_to_world, fixed.vd.voxel_to_world
        )
        np.testing.assert_allclose(
            result_layer.metadata["registration_transform"][:3, 3],
            [0.0, 0.0, 0.1],
            atol=1e-3,
        )
        # Away from the wrapped-around border, the result matches the fixed scan.
        np.testing.assert_allclose(
            registered.values[..., 2:-2], fixed.values[..., 2:-2], atol=0.02
        )
        # The layers show the arrays resampled like the fixed layer, in its place.
        for layer in (result_layer, real_viewer.layers["Fixed"]):
            assert layer.data.shape == fixed_layer.data.shape != fixed.shape
            assert layer.metadata["displayed_xarray"].shape == layer.data.shape
            np.testing.assert_allclose(layer.scale, fixed_layer.scale)
            np.testing.assert_allclose(layer.translate, fixed_layer.translate)
        np.testing.assert_allclose(
            np.asarray(result_layer.data), _get_displayed_values(registered)
        )

    def test_progress_layer_shows_display_grid_iterations(
        self, real_viewer, real_registration_panel
    ):
        """Iterations are emitted on the display grid and assigned as they are.

        The optimizer barely moves from the initial transform, so every iteration
        is the moving scan resampled through that transform onto the display grid.
        """
        k, j, i = np.mgrid[:6, :24, :24]
        blob = np.exp(
            -((k - 2.5) ** 2 / 4.0 + (j - 11.5) ** 2 / 18.0 + (i - 11.0) ** 2 / 18.0)
        )
        fixed = _make_rotated(blob.astype(np.float32))
        moving = fixed.copy(data=np.roll(fixed.values, 1, axis=-1))
        plot_napari(fixed, viewer=real_viewer, name="fixed")
        layer = real_viewer.layers["fixed"]
        initial_transform = np.eye(4)
        initial_transform[2, 3] = 0.1
        progress_plotter = create_volume_progress_plotter(
            real_registration_panel,
            moving_layer=layer,
            fixed_layer=layer,
            moving=moving,
            fixed=fixed,
            layer_name="Registered (rigid)",
            initial_transform=initial_transform,
        )
        progress_layer = real_viewer.layers["Registered (rigid)"]
        display_grid = progress_layer.metadata["displayed_xarray"]
        scale, translate = progress_layer.scale.copy(), progress_layer.translate.copy()
        metadata = dict(progress_layer.metadata)
        iterations = []
        real_registration_panel._progress_bridge.iterated.connect(iterations.append)

        register_volume(
            moving,
            fixed,
            transform_type="translation",
            initialization=initial_transform,
            learning_rate=1e-9,
            number_of_iterations=2,
            use_multi_resolution=False,
            fill_value=-1.0,
            show_progress=True,
            progress_plotter=progress_plotter,
        )

        expected = resample_like(
            moving, display_grid, initial_transform, "linear", fill_value=-1.0
        ).values
        assert expected.shape == display_grid.shape != fixed.shape
        # The display grid extends past the moving scan, where it shows the fill.
        assert (expected == -1.0).any()
        assert len(iterations) > 0
        for iteration in iterations:
            np.testing.assert_allclose(iteration, expected, atol=1e-5)
        # The slot assigned the last iteration without converting it again.
        assert progress_layer.data is iterations[-1]
        np.testing.assert_array_equal(progress_layer.scale, scale)
        np.testing.assert_array_equal(progress_layer.translate, translate)
        assert progress_layer.metadata.keys() == metadata.keys()
        assert all(progress_layer.metadata[key] is metadata[key] for key in metadata)

    def test_volumewise_layers_show_display_grid_frames(
        self, viewer, registration_panel
    ):
        """Frames are emitted as displayed; the final series is resampled once."""
        rng = np.random.default_rng(0)
        moving = _make_rotated(rng.random((3, 4, 6, 8)), time=np.arange(3.0))
        plot_napari(moving, viewer=viewer, name="series")
        moving_layer = viewer.layers["series"]
        reporter = setup_volumewise_progress(
            registration_panel,
            moving_layer=moving_layer,
            moving=moving,
            layer_name="Motion corrected",
        )
        layer = viewer.layers["Motion corrected"]
        scale, translate = layer.scale.copy(), layer.translate.copy()
        metadata = dict(layer.metadata)
        frame = moving.isel(time=1, drop=True).copy(data=rng.random(moving.shape[1:]))
        emitted = []
        registration_panel._volumewise_progress_bridge.frame_completed.connect(
            lambda index, frame_data: emitted.append((index, frame_data))
        )

        reporter.frame_completed(1, frame, _make_diagnostics())

        [(index, frame_data)] = emitted
        assert index == 1
        np.testing.assert_allclose(frame_data, _get_displayed_values(frame))
        np.testing.assert_array_equal(np.asarray(layer.data)[1], frame_data)
        np.testing.assert_array_equal(layer.scale, scale)
        np.testing.assert_array_equal(layer.translate, translate)
        assert all(layer.metadata[key] is metadata[key] for key in metadata)

        # A frame that is not on the displayed grid is ignored.
        update_volumewise_progress_frame(registration_panel, 2, frame.values)
        assert not np.array_equal(np.asarray(layer.data)[2, :4, :6, :8], frame.values)

        registered = moving.copy(data=rng.random(moving.shape))
        on_registration_finished(
            registration_panel,
            {
                "operation": "register_volumewise",
                "moving_layer_name": "series",
                "transform": "rigid",
                "reference_time": 0,
            },
            registered,
        )

        np.testing.assert_array_equal(
            layer.metadata["source_xarray"].values, registered.values
        )
        np.testing.assert_allclose(
            layer.metadata["source_xarray"].vd.voxel_to_world,
            moving.vd.voxel_to_world,
        )
        assert layer.metadata["displayed_xarray"].shape == layer.data.shape
        np.testing.assert_allclose(
            np.asarray(layer.data), _get_displayed_values(registered)
        )
        np.testing.assert_allclose(layer.scale, moving_layer.scale)
        np.testing.assert_allclose(layer.translate, moving_layer.translate)

    @pytest.mark.parametrize("inverse", [False, True])
    def test_apply_transform_resamples_source_array(
        self, viewer, registration_panel, synchronous_workers, inverse
    ):
        """Applying a transform resamples the array the input layer was created from.

        The identity transform maps between two oblique grids, so the result is the
        input array resampled once onto the other grid, without going through the
        copy the layer displays.
        """
        rng = np.random.default_rng(0)
        moving = _make_rotated(rng.random((4, 6, 8)))
        fixed = moving.isel(j=slice(1, 5), i=slice(2, 7))
        payload = make_affine_transform_payload(
            np.eye(4),
            reference=fixed,
            source=moving,
            source_layer_name="moving",
            target_layer_name="fixed",
            operation="register_volume",
            transform_model="affine",
            metric="correlation",
            diagnostics=_make_diagnostics(),
        )
        _, [fixed_layer] = plot_napari(fixed, viewer=viewer, name="fixed")
        fixed_layer.metadata["confusius_transform"] = payload
        # Adding a layer makes the panel list the transform.
        plot_napari(moving, viewer=viewer, name="moving")
        registration_panel._transform_source_combo.setCurrentText(
            "moving → fixed (affine)"
        )
        input_data, grid = (fixed, moving) if inverse else (moving, fixed)
        registration_panel._transform_target_combo.setCurrentText(
            "fixed" if inverse else "moving"
        )
        button = (
            registration_panel._apply_inverse_transform_btn
            if inverse
            else registration_panel._apply_transform_btn
        )

        button.click()

        result = viewer.layers[-1].metadata["source_xarray"]
        expected = resample_like(input_data, grid, np.eye(4), "linear")
        for dim in WORLD_DIMS:
            np.testing.assert_allclose(
                result.coords[dim].values, grid.coords[dim].values, atol=1e-9
            )
        np.testing.assert_allclose(result.values, expected.values, atol=1e-6)

    def test_run_uses_unedited_source_grid_mask_as_is(
        self, viewer, registration_panel, captured_run
    ):
        """A mask loaded on the moving scan's own grid is not resampled twice."""
        rng = np.random.default_rng(0)
        moving = _make_rotated(rng.random((4, 6, 8)))
        mask = moving.copy(data=rng.integers(0, 2, size=moving.shape))
        plot_napari(moving, viewer=viewer, name="moving")
        plot_napari(moving, viewer=viewer, name="fixed")
        plot_napari(mask, viewer=viewer, name="mask", layer_type="labels")
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._moving_mask_combo.setCurrentText("mask")

        registration_panel._run_btn.click()

        np.testing.assert_array_equal(
            captured_run["kwargs"]["moving_mask"].values, mask.values > 0
        )

    @pytest.mark.parametrize("painted", [False, True])
    def test_run_rejects_mask_selecting_no_source_voxel(
        self, viewer, registration_panel, captured_run, painted
    ):
        """A mask that is empty on the source grid stops the run with an error.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer holding the images and mask.
        registration_panel : RegistrationPanel
            Panel attached to the viewer.
        captured_run : dict
            Arguments passed to the registration worker.
        painted : bool
            Whether the mask is painted, only where the display grid extends past
            the oblique scan.
        """
        moving = _make_rotated(np.random.default_rng(0).random((4, 6, 8)))
        plot_napari(moving, viewer=viewer, name="moving")
        plot_napari(moving, viewer=viewer, name="fixed")
        registration_panel._moving_combo.setCurrentText("moving")
        registration_panel._fixed_combo.setCurrentText("fixed")
        registration_panel._new_moving_mask_btn.click()
        if painted:
            np.asarray(viewer.layers["Moving mask"].data)[0, -1, :] = 1
        registration_panel._moving_mask_combo.setCurrentText("Moving mask")

        registration_panel._run_btn.click()

        assert not captured_run
        assert "selects no voxel" in registration_panel._status.text()

    def test_previews_reuse_displayed_copies(
        self, real_viewer, real_registration_panel
    ):
        """Previews are built from the copies the layers display, also on a rerun.

        Resampling the oblique arrays again on the GUI thread froze the viewer.
        """
        rng = np.random.default_rng(0)
        series = _make_rotated(rng.random((3, 4, 6, 8)), time=np.arange(3.0))
        fixed = _make_rotated(rng.random((4, 6, 8)))
        other = create_voxeldata(
            rng.random((3, 5, 7)),
            dims=("k", "j", "i"),
            spacing=(0.3, 0.2, 0.2),
            origin=(1.0, 2.0, 3.0),
        )
        for name, data in (("series", series), ("fixed", fixed), ("other", other)):
            plot_napari(data, viewer=real_viewer, name=name)
        series_layer, fixed_layer, other_layer = real_viewer.layers[:3]
        panel = real_registration_panel

        setup_volumewise_progress(
            panel, moving_layer=series_layer, moving=series, layer_name="Corrected"
        )
        preview = real_viewer.layers[panel._volumewise_moving_preview_layer_name()]
        assert np.shares_memory(preview.data, series_layer.data)
        assert preview.metadata["source_xarray"] is series
        assert real_viewer.layers["Corrected"].data.shape == series_layer.data.shape

        for layer, data in (
            (fixed_layer, fixed),
            (other_layer, other),
            (fixed_layer, fixed),
        ):
            create_volume_progress_plotter(
                panel,
                moving_layer=fixed_layer,
                fixed_layer=layer,
                moving=fixed,
                fixed=data,
                layer_name="Registered",
            )
            preview = real_viewer.layers[panel._volume_fixed_preview_layer_name()]
            assert np.shares_memory(preview.data, layer.data)
            assert preview.metadata["source_xarray"] is data
            for name in (
                panel._volume_fixed_preview_layer_name(),
                panel._volume_moving_preview_layer_name(),
                "Registered",
            ):
                shown = real_viewer.layers[name]
                assert shown.data.shape == layer.data.shape
                np.testing.assert_allclose(shown.scale, layer.scale)
                np.testing.assert_allclose(shown.translate, layer.translate)
        assert len(real_viewer.layers) == 7

    def test_finished_run_shows_layer_data_built_by_worker(
        self, viewer, registration_panel
    ):
        """The result layer takes the layer data the worker built, as it is."""
        rng = np.random.default_rng(0)
        moving = _make_rotated(rng.random((3, 4, 6, 8)), time=np.arange(3.0))
        plot_napari(moving, viewer=viewer, name="series")
        moving_layer = viewer.layers["series"]
        setup_volumewise_progress(
            registration_panel,
            moving_layer=moving_layer,
            moving=moving,
            layer_name="Motion corrected",
        )
        layer = viewer.layers["Motion corrected"]
        registered = moving.copy(data=rng.random(moving.shape))

        result, layer_data = with_layer_data(lambda: registered)()
        on_registration_finished(
            registration_panel,
            {
                "operation": "register_volumewise",
                "moving_layer_name": "series",
                "transform": "rigid",
                "reference_time": 0,
            },
            result,
            layer_data,
        )

        assert result is registered
        assert layer.data is layer_data[0]
        np.testing.assert_allclose(
            np.asarray(layer.data), _get_displayed_values(registered)
        )
        np.testing.assert_allclose(layer.scale, moving_layer.scale)
        for key in ("source_xarray", "displayed_xarray"):
            attrs = layer.metadata[key].attrs
            assert attrs["registration_operation"] == "register_volumewise"
        np.testing.assert_array_equal(
            layer.metadata["source_xarray"].values, registered.values
        )
        assert layer.metadata["displayed_xarray"].shape == layer.data.shape
