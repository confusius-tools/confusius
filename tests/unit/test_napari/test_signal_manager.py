"""Unit tests for the signals manager dialog."""

from __future__ import annotations

import pytest
from qtpy.QtCore import Qt
from qtpy.QtGui import QColor
from qtpy.QtWidgets import QPushButton, QTableWidget

from confusius._napari._signals._manager import SignalsManagerDialog
from confusius._napari._signals._store import LiveSignal

MANAGER = "confusius._napari._signals._manager"
"""Module whose dialogs and notifications the tests replace."""

MOUSE_SIGNAL = LiveSignal(
    id="mouse-0",
    name="Mouse",
    color="#111111",
    visible=True,
    source_type="mouse",
    source_id=None,
)
"""Live signal of the mouse source, as the plotter registers it."""


@pytest.fixture
def dialog(qtbot, signals_store):
    """Manager dialog over the shared `signals_store`."""
    widget = SignalsManagerDialog(signals_store)
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def notifications(monkeypatch):
    """Record the error and info messages shown to the user."""
    shown: dict[str, list[str]] = {"error": [], "info": []}
    monkeypatch.setattr(f"{MANAGER}.show_error", shown["error"].append)
    monkeypatch.setattr(f"{MANAGER}.show_info", shown["info"].append)
    return shown


def _get_table(dialog):
    """Return the dialog's signal table.

    Parameters
    ----------
    dialog : SignalsManagerDialog
        Manager dialog.

    Returns
    -------
    QTableWidget
        Table with one row per signal.
    """
    return dialog.findChild(QTableWidget)


def _get_column(dialog, column):
    """Return the texts of one table column.

    Parameters
    ----------
    dialog : SignalsManagerDialog
        Manager dialog.
    column : int
        Column index (1: name, 3: source).

    Returns
    -------
    list[str]
        Cell texts, top to bottom.
    """
    table = _get_table(dialog)
    return [table.item(row, column).text() for row in range(table.rowCount())]


def _click(dialog, text):
    """Click the dialog's toolbar button labelled `text`.

    Parameters
    ----------
    dialog : SignalsManagerDialog
        Manager dialog.
    text : str
        Button label.
    """
    (button,) = [
        button for button in dialog.findChildren(QPushButton) if button.text() == text
    ]
    button.click()


def test_table_lists_live_then_stored_signals_and_follows_the_store(
    dialog, signals_store, signals_csv
):
    """Live signals come first; the table refreshes when the store changes."""
    assert _get_table(dialog).rowCount() == 0

    signals_store.import_file(signals_csv)
    signals_store.register_live_signals([MOUSE_SIGNAL])

    assert _get_column(dialog, 1) == ["Mouse", "a", "b"]
    assert _get_column(dialog, 3) == ["Mouse", "series.csv", "series.csv"]


@pytest.mark.parametrize("row", [0, 1], ids=["live signal", "stored signal"])
def test_table_edits_rename_hide_and_recolor_signals(
    dialog, signals_store, signals_csv, monkeypatch, row
):
    """Name, visibility and color edits in a row reach the store."""
    signals_store.register_live_signals([MOUSE_SIGNAL])
    signals_store.import_file(signals_csv)
    monkeypatch.setattr(
        f"{MANAGER}.QColorDialog.getColor", lambda *args, **kwargs: QColor("#123456")
    )

    def get_signal():
        """Return the edited signal as the store holds it."""
        return (signals_store.live_signals() + signals_store.stored_signals())[row]

    table = _get_table(dialog)
    table.item(row, 1).setText(" baseline ")
    table.item(row, 0).setCheckState(Qt.CheckState.Unchecked)
    table.cellWidget(row, 2).click()

    edited = get_signal()
    assert (edited.name, edited.visible, edited.color) == ("baseline", False, "#123456")
    untouched = signals_store.stored_signals()[-1]
    assert (untouched.name, untouched.visible) == ("b", True)


def test_blank_name_is_reported_and_reverted(
    dialog, signals_store, signals_csv, notifications
):
    """An invalid rename shows the error and restores the previous name."""
    signals_store.import_file(signals_csv)

    _get_table(dialog).item(0, 1).setText("   ")

    assert notifications["error"] == ["Stored signal name cannot be empty."]
    assert _get_column(dialog, 1) == ["a", "b"]
    assert signals_store.stored_signals()[0].name == "a"


def test_remove_deletes_selected_stored_signals_but_never_live_ones(
    dialog, signals_store, signals_csv
):
    """Remove acts on the selected stored rows; live rows cannot be removed."""
    signals_store.register_live_signals([MOUSE_SIGNAL])
    signals_store.import_file(signals_csv)
    table = _get_table(dialog)

    table.selectRow(1)
    _click(dialog, "Remove")

    assert _get_column(dialog, 1) == ["Mouse", "b"]

    table.selectAll()
    _click(dialog, "Remove")

    assert signals_store.stored_signals() == []
    assert _get_column(dialog, 1) == ["Mouse"]


def test_clear_all_removes_every_stored_signal(dialog, signals_store, signals_csv):
    """Clear All empties the store and the table."""
    signals_store.import_file(signals_csv)

    _click(dialog, "Clear All Stored")

    assert signals_store.stored_signals() == []
    assert _get_table(dialog).rowCount() == 0


def test_export_selected_writes_only_selected_signals(
    dialog, signals_store, signals_csv, monkeypatch, tmp_path, notifications
):
    """Export writes the selected signals to the chosen file; none selected errors."""
    signals_store.import_file(signals_csv)
    out_path = tmp_path / "selected.csv"
    monkeypatch.setattr(
        f"{MANAGER}.prompt_delimited_export_path",
        lambda *args, **kwargs: (out_path, ","),
    )

    _click(dialog, "Export Selected")

    assert notifications["error"] == ["Select one or more stored signals to export."]
    assert not out_path.exists()

    _get_table(dialog).selectRow(1)
    _click(dialog, "Export Selected")

    assert out_path.read_text().splitlines() == ["time,b", "0,4", "1,5", "2,6"]
    assert notifications["info"] == [f"Exported signals to {out_path}"]


def test_import_reads_every_chosen_delimited_file(
    dialog, signals_store, monkeypatch, tmp_path, notifications
):
    """The file dialog offers CSV/TSV(.gz) files; every chosen file is imported."""
    paths = [tmp_path / "a.csv", tmp_path / "b.csv"]
    paths[0].write_text("time,a\n0,1\n1,2\n")
    paths[1].write_text("time,b,c\n0,3,5\n1,4,6\n")
    filters = []

    def choose_files(parent, caption, directory, file_filter):
        filters.append(file_filter)
        return [str(path) for path in paths], ""

    monkeypatch.setattr(f"{MANAGER}.QFileDialog.getOpenFileNames", choose_files)

    _click(dialog, "Import")

    assert all(ext in filters[0] for ext in ("*.csv", "*.tsv", "*.tsv.gz"))
    assert [signal.name for signal in signals_store.stored_signals()] == [
        "a",
        "b",
        "c",
    ]
    assert notifications["info"] == ["Imported 3 signals from 2 files."]


def test_import_stops_at_first_invalid_file(
    dialog, signals_store, monkeypatch, tmp_path, notifications
):
    """An unreadable file is reported and the files after it are not imported."""
    paths = [tmp_path / "bad.csv", tmp_path / "good.csv"]
    paths[0].write_text("frame,a\n0,1\n")
    paths[1].write_text("time,a\n0,1\n")
    monkeypatch.setattr(
        f"{MANAGER}.QFileDialog.getOpenFileNames",
        lambda *args, **kwargs: ([str(path) for path in paths], ""),
    )

    _click(dialog, "Import")

    assert notifications["error"] == ["Imported file must contain a 'time' column."]
    assert signals_store.stored_signals() == []
