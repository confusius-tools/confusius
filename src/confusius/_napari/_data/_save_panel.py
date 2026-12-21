"""Data saving panel for the ConfUSIus napari plugin."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import xarray as xr
from napari.layers import Labels
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_error, show_info
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from confusius._napari._io._writers import (
    _convert_layer_to_voxeldata,
    get_layer_voxeldata,
    resample_layer_values,
)

if TYPE_CHECKING:
    import napari

_SUPPORTED_EXTENSIONS = (".nii.gz", ".nii", ".zarr")


@thread_worker
def _save_data(da: xr.DataArray, path: Path) -> Path:
    """Save *da* to *path* in a background thread."""
    from confusius.io import save

    save(da, path)
    return path


class SavePanel(QWidget):
    """Panel for saving napari layers to ConfUSIus-supported formats.

    Supports two save modes:

    - **Direct**: the layer carries a ConfUSIus DataArray in its metadata
      (loaded via the reader), so it is saved verbatim.
    - **Reconstruct**: coordinates are inferred from the layer's `scale`,
      `translate`, `axis_labels`, and `units` (typical for user-drawn
      labels layers).
    - **Template**: coordinates are borrowed from a second layer that *does*
      carry a DataArray (e.g. the fUSI image on which the labels were drawn).
      This preserves the full world coordinate system, and the DataArray
      attributes for image layers. The layer is saved on the grid the template
      was created from, even when an oblique template is displayed resampled
      (nearest-neighbor for labels, linear for images). When the layer has fewer
      dimensions than the template (e.g. a 3D labels layer with a 4D image
      template), the trailing spatial dimensions of the template are used.

    The output format is inferred from the file extension (`.nii` /
    `.nii.gz` for NIfTI, `.zarr` for Zarr).

    Parameters
    ----------
    viewer : napari.Viewer
        The active napari viewer instance.
    """

    def __init__(self, viewer: napari.Viewer) -> None:
        super().__init__()
        self.viewer = viewer
        self._setup_ui()
        self._connect_viewer_events()
        self._refresh_layer_combos()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- Layer export ---------------------------------------------
        save_group = QGroupBox("Layer Export")
        self._save_group = save_group
        self._layer_group = save_group
        save_layout = QVBoxLayout(save_group)
        save_layout.setSpacing(8)

        layer_form = QFormLayout()
        layer_form.setSpacing(6)
        # Override the native macOS style's centered form and compact fields.
        layer_form.setFormAlignment(
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop
        )
        layer_form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        layer_form.setFieldGrowthPolicy(
            QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow
        )
        layer_form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)

        self._layer_combo = QComboBox()
        self._layer_combo.setToolTip("Layer to save.")
        self._layer_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )

        self._template_combo = QComboBox()
        self._template_combo.setPlaceholderText("None")
        self._template_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self._template_combo.setToolTip(
            "Optional: borrow coordinates and metadata from this layer.\n"
            "Useful when saving labels drawn on top of a ConfUSIus image layer\n"
            "to preserve world coordinates. The layer must have been loaded\n"
            "via the ConfUSIus reader."
        )

        layer_form.addRow("Save layer", self._layer_combo)
        layer_form.addRow("Coordinates from", self._template_combo)
        save_layout.addLayout(layer_form)

        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Output path (.nii.gz or .zarr) …")
        self._path_edit.returnPressed.connect(self._save)

        self._browse_btn = QPushButton("Browse")
        self._browse_btn.clicked.connect(self._browse)

        path_row = QHBoxLayout()
        path_row.addWidget(self._path_edit)
        path_row.addWidget(self._browse_btn)

        save_layout.addLayout(path_row)
        layout.addWidget(save_group)

        # --- Progress + save button -----------------------------------
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setMaximumHeight(4)
        self._progress.hide()
        layout.addWidget(self._progress)

        self._save_btn = QPushButton("Save")
        self._save_btn.setObjectName("primary_btn")
        self._save_btn.setEnabled(False)
        self._save_btn.clicked.connect(self._save)
        self._path_edit.textChanged.connect(self._update_save_button)
        self._layer_combo.currentIndexChanged.connect(self._update_save_button)
        layout.addWidget(self._save_btn)

        layout.addStretch()

    # ------------------------------------------------------------------
    # Viewer event wiring
    # ------------------------------------------------------------------

    def _connect_viewer_events(self) -> None:
        self.viewer.layers.events.inserted.connect(self._refresh_layer_combos)
        self.viewer.layers.events.removed.connect(self._refresh_layer_combos)
        self.viewer.layers.events.changed.connect(self._refresh_layer_combos)
        self.viewer.layers.events.renamed.connect(self._refresh_layer_combos)

    def _refresh_layer_combos(self, event: object = None) -> None:
        """Repopulate both dropdowns from the current viewer layer list."""
        current_layer = self._layer_combo.currentData()
        current_template = self._template_combo.currentData()

        self._layer_combo.blockSignals(True)
        self._template_combo.blockSignals(True)
        self._layer_combo.clear()
        self._template_combo.clear()

        # List layers in reverse so the most-recently added appears first.
        for layer in reversed(self.viewer.layers):
            self._layer_combo.addItem(layer.name, layer)
            if layer.metadata.get("displayed_xarray") is not None:
                self._template_combo.addItem(layer.name, layer)

        text_index = self._layer_combo.findData(current_layer)
        if text_index >= 0:
            self._layer_combo.setCurrentIndex(text_index)

        text_index = self._template_combo.findData(current_template)
        # -1 means "no selection" (placeholder shown), which is the correct default.
        self._template_combo.setCurrentIndex(text_index)

        self._layer_combo.blockSignals(False)
        self._template_combo.blockSignals(False)
        self._update_save_button()

    # ------------------------------------------------------------------
    # Browse
    # ------------------------------------------------------------------

    def _browse(self) -> None:
        start = self._path_edit.text().strip() or str(Path.home())
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Save Layer",
            start,
            "NIfTI (*.nii.gz *.nii);;Zarr store (*.zarr);;All files (*)",
        )
        if path_str:
            self._path_edit.setText(path_str)

    # ------------------------------------------------------------------
    # DataArray construction
    # ------------------------------------------------------------------

    def _build_da(self) -> xr.DataArray | None:
        """Assemble the DataArray to be saved from the selected layers."""
        layer = self._layer_combo.currentData()
        if layer is None:
            show_error("No layer selected.")
            return None

        layer_name = layer.name
        template_layer = self._template_combo.currentData()

        # Label maps used as their own template already know their grid, and the writer
        # also keeps their dtype and attributes, and leaves unedited ones untouched.
        # Images do not qualify: the writer saves their source array, not data replaced
        # since.
        is_own_labels = template_layer is layer and isinstance(layer, Labels)
        if template_layer is not None and not is_own_labels:
            # The layer data matches the template's displayed grid, which is
            # resampled when the template is oblique: map it back onto the grid
            # the template was created from.
            display: xr.DataArray = template_layer.metadata["displayed_xarray"]
            source: xr.DataArray | None = template_layer.metadata.get("source_xarray")
            if source is None:
                source = display
            layer_shape = layer.data.shape
            if layer_shape != display.shape[len(display.shape) - len(layer_shape) :]:
                show_error(
                    f"Shape mismatch: '{layer_name}' has shape {layer_shape} "
                    f"but template '{template_layer.name}' has shape "
                    f"{display.shape}."
                )
                return None
            # A layer with fewer dimensions (e.g. 3D labels vs 4D template) uses the
            # trailing spatial dimensions of the template. Reduce with `isel` rather
            # than picking coordinates by name so the VoxelToWorldIndex (and the
            # world coordinates it derives) survive.
            leading = dict.fromkeys(display.dims[: display.ndim - len(layer_shape)], 0)
            display = display.isel(leading, drop=True)
            source = source.isel(leading, drop=True)
            is_labels = isinstance(layer, Labels)
            values = resample_layer_values(
                layer.data,
                display,
                source,
                interpolation="nearest" if is_labels else "linear",
            )
            saved = source.copy(data=values).rename(layer_name)
            if is_labels:
                # Labels are not described by the template image's attributes.
                saved = saved.astype(layer.data.dtype)
                saved.attrs = {}
            return saved

        # No template: use the DataArray from layer metadata when available,
        # otherwise reconstruct from scale/translate/axis_labels/units.
        if layer.metadata.get("displayed_xarray") is not None:
            # Same rule as the native writers: save the array the layer was created
            # from, not its display copy, with the edits painted on labels layers.
            return get_layer_voxeldata(
                layer.data,
                {"metadata": layer.metadata},
                labels=isinstance(layer, Labels),
            )

        axis_labels = (
            list(layer.axis_labels) if getattr(layer, "axis_labels", None) else None
        )
        units = list(layer.units) if getattr(layer, "units", None) else None
        meta = {
            "metadata": {},
            "axis_labels": axis_labels,
            "scale": list(layer.scale),
            "translate": list(layer.translate),
            "units": units,
        }
        return _convert_layer_to_voxeldata(layer.data, meta)

    # ------------------------------------------------------------------
    # Work management
    # ------------------------------------------------------------------

    def _update_save_button(self) -> None:
        """Enable saving only with a layer and output path, while not busy."""
        self._save_btn.setEnabled(
            self._path_edit.isEnabled()
            and bool(self._path_edit.text().strip())
            and self._layer_combo.currentData() is not None
        )

    def _begin_work(self) -> None:
        self._save_btn.setEnabled(False)
        self._browse_btn.setEnabled(False)
        self._path_edit.setEnabled(False)
        self._progress.show()
        QApplication.processEvents()

    def _end_work(self) -> None:
        self._browse_btn.setEnabled(True)
        self._path_edit.setEnabled(True)
        self._update_save_button()
        self._progress.hide()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _save(self) -> None:
        path_str = self._path_edit.text().strip()
        if not path_str:
            show_error("Please specify an output path.")
            return

        if not any(path_str.endswith(ext) for ext in _SUPPORTED_EXTENSIONS):
            show_error(
                f"Unsupported file extension. Use one of: "
                f"{', '.join(_SUPPORTED_EXTENSIONS)}."
            )
            return

        try:
            da = self._build_da()
        except ValueError as exc:
            show_error(str(exc))
            return
        if da is None:
            return

        self._begin_work()
        worker = _save_data(da, Path(path_str))
        worker.returned.connect(self._on_save_returned)
        worker.errored.connect(self._on_save_error)
        worker.start()

    def _on_save_returned(self, path: Path) -> None:
        self._end_work()
        show_info(f"Saved to {path}")

    def _on_save_error(self, exc: Exception) -> None:
        self._end_work()
        show_error(str(exc))
