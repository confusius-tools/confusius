"""Data loading panel for the ConfUSIus napari plugin."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import TYPE_CHECKING

import xarray as xr
from napari.qt.threading import thread_worker
from napari.utils.notifications import show_error, show_warning
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QDialog,
    QFileDialog,
    QGroupBox,
    QHBoxLayout,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from confusius._napari._video._video_panel import VideoPanel
from confusius._utils.napari import infer_layer_type, load_voxeldata_arrays
from confusius.plotting.napari import plot_napari

if TYPE_CHECKING:
    import napari


_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi")
"""Video formats dispatched to the dedicated video viewer."""


@thread_worker
def _load_file(path: Path, lazy: bool) -> list[xr.DataArray]:
    """Load a fUSI data file in a background thread.

    Parameters
    ----------
    path : Path
        Path to a `.nii`, `.nii.gz`, `.scan`, `.raw`, or `.zarr` file/directory.
    lazy : bool
        Whether to return lazy (Dask-backed) arrays without computing.

    Returns
    -------
    list[xarray.DataArray]
        The file's array, or one array per variable for a Zarr store holding several,
        such as an atlas.
    """
    arrays = list(load_voxeldata_arrays(path).values())
    if not lazy:
        arrays = [da.compute() for da in arrays]
    return arrays


class _FileOrDirDialog(QFileDialog):
    """QFileDialog that accepts both files and directories.

    Qt's default `accept()` navigates into a directory when the user presses Open.
    Overriding it to call `done(Accepted)` directly when the selection is a directory
    lets users pick `.zarr` stores without the dialog diving inside them.
    """

    def accept(self) -> None:
        selected = self.selectedFiles()
        if selected and Path(selected[0]).is_dir():
            self.done(QDialog.DialogCode.Accepted)
        else:
            super().accept()


class DataPanel(QWidget):
    """Panel for loading fUSI data and behavioral videos.

    fUSI formats are whatever [`confusius.load`][confusius.load] accepts (`.nii`,
    `.nii.gz`, `.scan`, `.raw`, `.zarr`). Videos (`.mp4`, `.mov`, `.avi`) open in a dedicated
    viewer synchronized with the main viewer.

    fUSI loading runs in a background thread so the UI stays responsive. A file is loaded
    automatically as soon as the user selects one via the Browse dialog, or when they
    press Enter in the path field.

    Parameters
    ----------
    viewer : napari.Viewer
        The active napari viewer instance.
    """

    def __init__(self, viewer: napari.Viewer) -> None:
        super().__init__()
        self.viewer = viewer
        self.video_panel = VideoPanel(viewer)
        self._setup_ui()

    def _setup_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        # --- File group --------------------------------------------------
        file_group = QGroupBox("Load Data")
        self._file_group = file_group
        file_layout = QVBoxLayout(file_group)
        file_layout.setSpacing(6)

        self._path_edit = QLineEdit()
        self._path_edit.setPlaceholderText("Path to fUSI data or video")
        # Pressing Enter in the path field triggers loading.
        self._path_edit.returnPressed.connect(self._load)

        self._browse_btn = QPushButton("Browse")
        self._browse_btn.clicked.connect(self._browse)

        path_row = QHBoxLayout()
        path_row.addWidget(self._path_edit)
        path_row.addWidget(self._browse_btn)

        self._compute_check = QCheckBox("Load lazily")
        self._compute_check.setChecked(False)
        self._compute_check.setToolTip(
            "Return a lazy (Dask-backed) array without loading data into memory.\n"
            "Fast to open, but time scrubbing may be slow for large files.\n"
            "Uncheck to load the full array into memory first (recommended)."
        )

        file_layout.addLayout(path_row)
        file_layout.addWidget(self._compute_check)
        layout.addWidget(file_group)

        # --- Progress bar ------------------------------------------------
        self._progress = QProgressBar()
        self._progress.setRange(0, 0)
        self._progress.setMaximumHeight(4)
        self._progress.hide()
        layout.addWidget(self._progress)

        self._load_btn = QPushButton("Load")
        self._load_btn.setObjectName("primary_btn")
        self._load_btn.setEnabled(False)
        self._load_btn.clicked.connect(self._load)
        self._path_edit.textChanged.connect(self._update_load_button)
        layout.addWidget(self._load_btn)
        layout.addWidget(self.video_panel)

        layout.addStretch()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _update_load_button(self) -> None:
        """Enable loading only when a path is entered and no load is running."""
        self._load_btn.setEnabled(
            self._path_edit.isEnabled() and bool(self._path_edit.text().strip())
        )
        self._compute_check.setEnabled(
            self._path_edit.isEnabled()
            and Path(self._path_edit.text().strip()).suffix.lower()
            not in _VIDEO_EXTENSIONS
        )

    def _begin_work(self) -> None:
        self._browse_btn.setEnabled(False)
        self._path_edit.setEnabled(False)
        self._load_btn.setEnabled(False)
        self._compute_check.setEnabled(False)
        self._load_btn.setText("Loading…")
        self._progress.show()
        QApplication.processEvents()

    def _end_work(self) -> None:
        self._browse_btn.setEnabled(True)
        self._path_edit.setEnabled(True)
        self._update_load_button()
        self._load_btn.setText("Load")
        self._progress.hide()

    # ------------------------------------------------------------------
    # Slots
    # ------------------------------------------------------------------

    def _browse(self) -> None:
        start = self._path_edit.text().strip() or str(Path.home())

        dialog = _FileOrDirDialog(self, "Open Data or Video", start)
        dialog.setOption(QFileDialog.Option.DontUseNativeDialog, True)
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilter(
            "Supported files (*.nii *.nii.gz *.scan *.raw *.zarr *.mp4 *.mov *.avi);;"
            "NIfTI (*.nii *.nii.gz);;"
            "SCAN (*.scan);;"
            "Iconeus RAW (*.raw);;"
            "Zarr (*.zarr);;"
            "Video (*.mp4 *.mov *.avi);;"
            "All files (*)"
        )

        if dialog.exec() and dialog.selectedFiles():
            self._path_edit.setText(dialog.selectedFiles()[0])
            # Auto-load as soon as a file is selected.
            self._load()

    def _load(self) -> None:
        path_str = self._path_edit.text().strip()
        if not path_str:
            show_error("Please select a file or directory.")
            return

        path = Path(path_str)
        if path.suffix.lower() in _VIDEO_EXTENSIONS:
            self.video_panel.add_video(path)
            return

        if not path.exists():
            show_error(f"Path not found: {path}")
            return

        self._begin_work()
        worker = _load_file(path, lazy=self._compute_check.isChecked())
        worker.returned.connect(self._on_load_returned)
        worker.errored.connect(self._on_load_error)
        worker.start()

    def _on_load_returned(self, loaded: xr.DataArray | list[xr.DataArray]) -> None:
        arrays = [loaded] if isinstance(loaded, xr.DataArray) else loaded
        try:
            # Capture warnings from plot_napari (e.g. non-uniform spacing) and re-emit
            # them as napari notifications so they appear in the UI.
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                for da in arrays:
                    plot_napari(
                        da, viewer=self.viewer, layer_type=infer_layer_type(da.dtype)
                    )
            for w in caught:
                if issubclass(w.category, UserWarning):
                    show_warning(str(w.message))
        except Exception as exc:  # noqa: BLE001
            show_error(str(exc))
        self._end_work()

    def _on_load_error(self, exc: Exception) -> None:
        self._end_work()
        show_error(str(exc))
