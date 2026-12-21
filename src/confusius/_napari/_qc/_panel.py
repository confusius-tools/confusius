"""QC configuration panel for the ConfUSIus napari plugin."""

from __future__ import annotations

from typing import TYPE_CHECKING

import napari
import numpy as np
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_error
from qtpy.QtCore import QSize, Qt, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QGroupBox,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from confusius._dims import TIME_DIM
from confusius._napari._qc._plots import QCPlotsWidget
from confusius._napari._signals._store import SignalStore
from confusius._napari._utils import CATEGORICAL_COLORS
from confusius.plotting.image import _prepare_carpet_data
from confusius.plotting.napari import plot_napari
from confusius.qc import compute_cv, compute_dvars, compute_tsnr

if TYPE_CHECKING:
    from collections.abc import Callable

    import xarray as xr


@thread_worker
def _compute_qc_metrics(
    da: xr.DataArray,
    do_dvars: bool,
    do_tsnr: bool,
    do_cv: bool,
    do_carpet: bool,
) -> dict:
    """Compute QC metrics in a background thread.

    All expensive numpy/xarray operations run here so the napari event loop stays
    responsive and the progress bar can animate. Matplotlib drawing and napari layer
    additions happen in the main-thread callback.
    """
    results: dict = {}
    if do_dvars:
        results["dvars"] = compute_dvars(da).compute()
    if do_tsnr:
        results["tsnr"] = compute_tsnr(da)
    if do_cv:
        results["cv"] = compute_cv(da)
    if do_carpet:
        results["carpet"] = _prepare_carpet_data(da)
    return results


class QCPanel(QWidget):
    """Right-side panel for computing QC metrics and displaying plots.

    The carpet plot is rendered in a bottom dock widget. If the user closes the dock,
    clicking "Show plots" or "Compute" re-docks the widget (cached plots are
    preserved). DVARS is added to the shared signal store and shown in the Signals
    panel plot. Spatial map metrics (tSNR, CV) are added as new napari layers with
    correct scale and translate derived from the DataArray's coordinates.

    DVARS and spatial computations run in a background thread via
    `napari.qt.threading.thread_worker` so the UI remains responsive.

    Metrics are computed on the DataArray the layer was created from
    (`layer.metadata["source_xarray"]`, falling back to the displayed
    `layer.metadata["displayed_xarray"]`), populated by
    [`plot_napari`][confusius.plotting.plot_napari] and the npe2 file readers, so
    oblique data is not resampled before computing them. Spatial maps are added
    with [`plot_napari`][confusius.plotting.plot_napari], which resamples them for
    display like any other layer.

    Parameters
    ----------
    viewer : napari.Viewer
        The active napari viewer instance.
    signal_store : SignalStore, optional
        Shared store of stored/live signals. If provided, each computed DVARS trace
        is added there (as `"DVARS (<layer>)"`) so the Signals panel plots it
        alongside other stored signals.
    show_signal_plot : callable, optional
        Called after a DVARS trace is stored, to open (or raise) the Signals panel
        plot dock so the trace is visible right away.
    """

    def __init__(
        self,
        viewer: napari.Viewer,
        signal_store: SignalStore | None = None,
        show_signal_plot: Callable[[], None] | None = None,
    ) -> None:
        super().__init__()
        self.viewer = viewer
        self._signal_store = signal_store
        self._show_signal_plot = show_signal_plot
        # Cached reference to the inner plot widget (survives dock closure because
        # napari re-parents it to None rather than destroying it).
        self._qc_plots: QCPlotsWidget | None = None
        self._setup_ui()
        viewer.layers.events.inserted.connect(self._refresh_layers)
        viewer.layers.events.removed.connect(self._refresh_layers)
        viewer.layers.events.renamed.connect(self._refresh_layers)
        viewer.events.theme.connect(self._on_theme_changed)
        viewer.dims.events.point.connect(self._on_time_step_changed)

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        layer_group = QGroupBox("Layer")
        self._layer_group = layer_group
        layer_layout = QVBoxLayout(layer_group)
        layer_layout.setSpacing(4)

        layer_layout.addWidget(QLabel("Layer"))
        self._layer_combo = QComboBox()
        self._layer_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        layer_layout.addWidget(self._layer_combo)
        layout.addWidget(layer_group)

        # --- Temporal metrics --------------------------------------------
        ts_group = QGroupBox("Temporal metrics")
        self._temporal_group = ts_group
        ts_layout = QVBoxLayout(ts_group)
        ts_layout.setSpacing(4)
        self._dvars_check = QCheckBox("DVARS")
        self._dvars_check.setChecked(True)
        self._carpet_check = QCheckBox("Carpet plot")
        self._carpet_check.setChecked(True)
        ts_layout.addWidget(self._dvars_check)
        ts_layout.addWidget(self._carpet_check)
        layout.addWidget(ts_group)

        # --- Spatial map metrics (new viewer layers) ---------------------
        maps_group = QGroupBox("Spatial metrics")
        self._spatial_group = maps_group
        maps_layout = QVBoxLayout(maps_group)
        maps_layout.setSpacing(4)
        self._tsnr_check = QCheckBox("tSNR")
        self._tsnr_check.setChecked(False)
        self._cv_check = QCheckBox("CV")
        self._cv_check.setChecked(False)
        maps_layout.addWidget(self._tsnr_check)
        maps_layout.addWidget(self._cv_check)
        layout.addWidget(maps_group)

        # --- Actions -----------------------------------------------------
        self._compute_btn = QPushButton("Compute")
        self._compute_btn.setObjectName("primary_btn")
        self._compute_btn.clicked.connect(self._compute)
        layout.addWidget(self._compute_btn)

        # "Show plots" is hidden until at least one compute has finished.
        self._show_btn = QPushButton("Show QC plots")
        self._show_btn.setToolTip("Show the QC plots dock.")
        self._show_btn.clicked.connect(self._show_plots)
        self._show_btn.hide()
        layout.addWidget(self._show_btn)

        # Thin indeterminate progress bar; animates while the thread runs.
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setMaximumHeight(4)
        self._progress.hide()
        layout.addWidget(self._progress)

        layout.addStretch()
        self._refresh_layers()

    # ------------------------------------------------------------------
    # Layer list helpers
    # ------------------------------------------------------------------

    def _refresh_layers(self) -> None:
        """Repopulate the layer combo box from the current viewer layers."""
        current = self._layer_combo.currentData()
        self._layer_combo.blockSignals(True)
        self._layer_combo.clear()
        for layer in self.viewer.layers:
            self._layer_combo.addItem(layer.name, layer)
        index = self._layer_combo.findData(current)
        if index >= 0:
            self._layer_combo.setCurrentIndex(index)
        self._layer_combo.blockSignals(False)

    # ------------------------------------------------------------------
    # Status / busy helpers
    # ------------------------------------------------------------------

    def _begin_work(self) -> None:
        self._compute_btn.setEnabled(False)
        self._compute_btn.setText("Computing…")
        self._progress.show()
        # Force a UI repaint so the button state and progress bar are visible before the
        # main thread may be briefly occupied by the carpet draw.
        QApplication.processEvents()

    def _end_work(self) -> None:
        self._compute_btn.setEnabled(True)
        self._compute_btn.setText("Compute")
        self._progress.hide()

    # ------------------------------------------------------------------
    # Bottom dock management
    # ------------------------------------------------------------------

    def _ensure_qc_plots(self) -> QCPlotsWidget:
        """Return the bottom-dock QCPlotsWidget.

        napari's `remove_dock_widget` re-parents the inner widget to None
        rather than destroying it, so the widget survives dock closure and
        can be re-docked by calling `add_dock_widget` again with the same
        object (cached plots are preserved).
        """

        if self._qc_plots is not None:
            try:
                self._qc_plots.isVisible()  # Raises RuntimeError if deleted.
            except RuntimeError:
                self._qc_plots = None

        if self._qc_plots is None:
            self._qc_plots = QCPlotsWidget(self.viewer)
            self._qc_plots.time_clicked.connect(self._on_time_clicked)

        if self._qc_plots.parent() is None:
            # Widget is not currently docked (brand-new or orphaned after dock closure).
            # Re-dock it; existing plot data is preserved.
            dock = self.viewer.window.add_dock_widget(
                self._qc_plots, name="QC Plots", area="bottom"
            )

            # Deferred so the layout is fully settled before we touch it.
            def _resize_dock() -> None:
                # Find the QMainWindow by walking up the dock's parent chain.
                main_win: QMainWindow | None = None
                p = dock.parent()
                while p is not None:
                    if isinstance(p, QMainWindow):
                        main_win = p
                        break
                    p = p.parent()
                if main_win is None:
                    return

                # The bottom dock, the central widget, and the side docks all share the
                # same vertical band. Qt's dock area layout uses the maximum of the
                # central widget's minimumSize and the tallest side-dock's minimumSize
                # as the floor for the middle band, which caps how tall the bottom dock
                # can grow.
                #
                # Fix: zero the minimum heights of the central widget, all its QWidget
                # descendants, AND all side dock widgets so the user can freely drag the
                # bottom dock splitter upward.
                central = main_win.centralWidget()
                if central is None:
                    return
                central.setMinimumSize(QSize(0, 0))
                for w in central.findChildren(QWidget):
                    w.setMinimumSize(QSize(0, 0))
                for side_dock in main_win.findChildren(QDockWidget):
                    if side_dock is not dock:
                        side_dock.setMinimumHeight(0)
                        if side_dock.widget() is not None:
                            side_dock.widget().setMinimumSize(QSize(0, 0))

                # Ensure the window is tall enough that the initial dock height leaves
                # room for the user to resize upward.
                current = main_win.size()
                if current.height() < 800:
                    main_win.resize(current.width(), 800)

                main_win.resizeDocks([dock], [300], Qt.Orientation.Vertical)

            # The dock owns the timer, so deleting the dock (closing it, or the
            # viewer) within the delay also deletes the timer and cancels the resize.
            # A bare `QTimer.singleShot` still ran it and raised "wrapped C/C++ object
            # ... has been deleted".
            resize_timer = QTimer(dock)
            resize_timer.setSingleShot(True)
            resize_timer.timeout.connect(_resize_dock)
            resize_timer.start(200)
        else:
            # Already in a live dock; make sure it's visible.
            parent = self._qc_plots.parent()
            if isinstance(parent, QWidget):
                parent.show()
                parent.raise_()

        return self._qc_plots

    def _show_plots(self) -> None:
        """Re-show the computed QC plots without recomputing.

        Re-docks the carpet plot if one was drawn, and opens the Signals panel plot
        if a DVARS trace is still in the shared signal store.
        """
        if self._qc_plots is not None:
            self._ensure_qc_plots()
        if self._has_stored_dvars() and self._show_signal_plot is not None:
            self._show_signal_plot()

    def _has_stored_dvars(self) -> bool:
        """Return whether the shared signal store holds a DVARS trace.

        Returns
        -------
        bool
            Whether any stored signal was pinned by this panel.
        """
        if self._signal_store is None:
            return False
        return any(
            (signal.pin_origin or "").startswith("dvars-")
            for signal in self._signal_store.stored_signals()
        )

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _on_theme_changed(self) -> None:
        """Replot cached data when the napari theme changes."""
        if self._qc_plots is None:
            return
        try:
            self._qc_plots.replot()
        except RuntimeError:
            self._qc_plots = None

    def _time_dim_index(self) -> int:
        """Return the viewer dimension index for the time dimension.

        Searches all layers for xarray metadata containing a `time`
        dimension and returns its index.  Falls back to `0` when no
        suitable layer is found (same convention as the signals panel).
        """
        for layer in self.viewer.layers:
            da = layer.metadata.get("displayed_xarray")
            if da is not None and TIME_DIM in da.dims:
                return list(da.dims).index(TIME_DIM)
        return 0

    def _current_time_world(self) -> float:
        """Return the current world coordinate along the time dimension."""
        time_index = self._time_dim_index()
        dims_point = self.viewer.dims.point
        return float(dims_point[time_index]) if time_index < len(dims_point) else 0.0

    def _on_time_step_changed(self) -> None:
        """Forward the current napari time world coordinate to the cursor.

        Reads the world coordinate directly from `self.viewer.dims.point`
        for the time dimension, which is correct regardless of which layer
        is selected (mirrors the approach used in the signals panel).
        """
        if self._qc_plots is None:
            return
        try:
            self._qc_plots.isVisible()
        except RuntimeError:
            self._qc_plots = None
            return

        time_val = self._current_time_world()
        self._qc_plots.set_time_cursor(time_val)

    def _on_time_clicked(self, time_val: float) -> None:
        """Navigate the viewer to the clicked time coordinate.

        Uses `dims.set_point` with the world coordinate directly,
        avoiding the step-index conversion bug that occurs when a video
        layer with a different time scale is loaded.
        """
        time_dim_index = self._time_dim_index()
        if time_dim_index < len(self.viewer.dims.point):
            self.viewer.dims.set_point(time_dim_index, time_val)

    # ------------------------------------------------------------------
    # Compute callbacks
    # ------------------------------------------------------------------

    def _on_compute_returned(
        self,
        results: dict,
        da: xr.DataArray,
        layer_name: str,
    ) -> None:
        """Main-thread callback: draw plots and add spatial layers."""
        try:
            if "dvars" in results:
                self._store_dvars_signal(results["dvars"], layer_name)

            if "carpet" in results:
                qc_widget = self._ensure_qc_plots()
                qc_widget.update_carpet(results["carpet"], layer_name=layer_name)

                # Sync cursor to the current slider position so it does not
                # start at t=0 when plots are first drawn.
                qc_widget.set_time_cursor(self._current_time_world())

            if "dvars" in results or "carpet" in results:
                self._show_btn.show()

            if "tsnr" in results or "cv" in results:
                # plot_napari sets axis_labels from the map's dims (z, y, x), which
                # would clobber the viewer's "time" label on dim 0. Save and restore to
                # keep the existing label intact.
                saved_labels = tuple(self.viewer.dims.axis_labels)

                if "tsnr" in results:
                    plot_napari(
                        results["tsnr"],
                        viewer=self.viewer,
                        name=f"{layer_name} — tSNR",
                    )

                if "cv" in results:
                    plot_napari(
                        results["cv"],
                        viewer=self.viewer,
                        name=f"{layer_name} — CV",
                    )

                self.viewer.dims.axis_labels = saved_labels
        except Exception as exc:  # noqa: BLE001
            show_error(str(exc))
        finally:
            self._end_work()

    def _store_dvars_signal(self, dvars_da: xr.DataArray, layer_name: str) -> None:
        """Add a computed DVARS trace to the shared signal store and show the plot.

        Re-pinned under a `layer_name`-derived origin, so recomputing DVARS for the
        same layer updates the stored signal in place instead of duplicating it.

        Parameters
        ----------
        dvars_da : xarray.DataArray
            1D DVARS trace, optionally with a `time` coordinate. Without one, the
            x-axis is the frame index.
        layer_name : str
            Name of the source layer, used in the stored signal's name and origin.
        """
        if self._signal_store is None:
            return
        time_coord = dvars_da.coords.get(TIME_DIM)
        x = (
            time_coord.values
            if time_coord is not None
            else np.arange(len(dvars_da), dtype=float)
        )
        self._signal_store.pin_signal(
            origin=f"dvars-{layer_name}",
            name=f"DVARS ({layer_name})",
            x=x,
            y=dvars_da.values,
            color=CATEGORICAL_COLORS[0],
            source_label=f"QC: {layer_name}",
        )
        if self._show_signal_plot is not None:
            self._show_signal_plot()

    def _on_compute_error(self, exc: Exception) -> None:
        self._end_work()
        show_error(str(exc))

    def _compute(self) -> None:
        layer = self._layer_combo.currentData()
        if layer is None:
            show_error("No layer selected.")
            return

        layer_name = layer.name
        # Compute on the array the layer was created from: the displayed copy of
        # oblique data is resampled, which blurs it and pads it with fill values.
        da = layer.metadata.get("source_xarray")
        if da is None:
            # A `source_xarray` key holding `None` hid the displayed copy.
            da = layer.metadata.get("displayed_xarray")
        if da is None:
            show_error(
                "Selected layer has no DataArray metadata. "
                "Load the file using the Data panel or the File menu."
            )
            return

        self._begin_work()

        do_dvars = self._dvars_check.isChecked()
        do_carpet = self._carpet_check.isChecked()
        do_tsnr = self._tsnr_check.isChecked()
        do_cv = self._cv_check.isChecked()

        worker = _compute_qc_metrics(da, do_dvars, do_tsnr, do_cv, do_carpet)
        worker.returned.connect(
            lambda results: self._on_compute_returned(results, da, layer_name)
        )
        worker.errored.connect(self._on_compute_error)
        worker.start()
