"""Unit tests for imported napari signals storage."""

from __future__ import annotations

import gzip
import json
from dataclasses import replace

import numpy as np
import numpy.testing as npt
import pytest

from confusius._napari._signals._store import LiveSignal

MOUSE_SIGNAL = LiveSignal(
    id="mouse-0",
    name="Mouse",
    color="#111111",
    visible=True,
    source_type="mouse",
    source_id=None,
)
"""Live signal of the mouse source, as the plotter registers it."""


def test_import_csv_creates_one_signal_per_value_column(signals_store, signals_csv):
    """Each value column becomes a signal sampled at the time column."""
    imported = signals_store.import_file(signals_csv)

    assert [signal.name for signal in imported] == ["a", "b"]
    npt.assert_array_equal(imported[0].x, np.array([0, 1, 2]))
    npt.assert_array_equal(imported[0].y, np.array([1, 2, 3]))
    npt.assert_array_equal(imported[1].y, np.array([4, 5, 6]))


def test_import_tsv_preserves_duplicate_time_values(signals_store, signals_tsv):
    """Repeated time values are kept as separate samples."""
    imported = signals_store.import_file(signals_tsv)

    npt.assert_array_equal(imported[0].x, np.array([0, 0, 1]))
    npt.assert_array_equal(imported[0].y, np.array([1.0, 2.0, 3.0]))


def test_import_bids_physio_tsv_gz_uses_sidecar_columns_and_time(
    signals_store, tmp_path
):
    """A BIDS physio file takes its columns and time axis from its sidecar."""
    path = tmp_path / "sub-01_task-rest_recording-cardiac_physio.tsv.gz"
    with gzip.open(path, "wt") as f:
        f.write("1\t10\n2\t11\n3\t12\n")

    sidecar = path.with_suffix("").with_suffix(".json")
    sidecar.write_text(
        json.dumps(
            {
                "Columns": ["pulse", "resp"],
                "SamplingFrequency": 2.0,
                "StartTime": -0.5,
            }
        )
    )

    imported = signals_store.import_file(path)

    assert [signal.name for signal in imported] == ["pulse", "resp"]
    npt.assert_allclose(imported[0].x, np.array([-0.5, 0.0, 0.5]))
    npt.assert_array_equal(imported[0].y, np.array([1.0, 2.0, 3.0]))
    npt.assert_array_equal(imported[1].y, np.array([10.0, 11.0, 12.0]))


def test_import_csv_ignores_unrelated_json_sidecar(signals_store, tmp_path):
    """A JSON file next to a plain CSV is not read as a physio sidecar."""
    path = tmp_path / "signals.csv"
    path.write_text("time,a\n0,1\n1,2\n")
    path.with_suffix(".json").write_text(
        json.dumps({"Columns": ["pulse"], "SamplingFrequency": 10.0})
    )

    imported = signals_store.import_file(path)

    assert [signal.name for signal in imported] == ["a"]
    npt.assert_array_equal(imported[0].x, np.array([0, 1]))
    npt.assert_array_equal(imported[0].y, np.array([1, 2]))


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("frame,a\n0,1\n1,2\n", "contain a 'time' column"),
        ("time\n0\n1\n", "at least one value column"),
        ("time,a,label\n0,1,foo\n1,2,bar\n", "must be numeric"),
    ],
    ids=["no time column", "no value column", "non-numeric value column"],
)
def test_import_rejects_malformed_tables(signals_store, tmp_path, text, match):
    """Tables without a time column or numeric value columns are rejected."""
    path = tmp_path / "broken.csv"
    path.write_text(text)

    with pytest.raises(ValueError, match=match):
        signals_store.import_file(path)

    assert signals_store.stored_signals() == []


def test_store_can_rename_toggle_recolor_and_remove_signals(signals_store, signals_csv):
    """Edits apply to the targeted signal only; removal keeps the others in order."""
    imported = signals_store.import_file(signals_csv)

    signals_store.rename_signal(imported[0].id, "baseline")
    signals_store.set_signal_visible(imported[1].id, False)
    signals_store.set_signal_color(imported[1].id, "#123456")

    updated = signals_store.stored_signals()
    assert updated[0].name == "baseline"
    assert updated[1].visible is False
    assert updated[1].color == "#123456"

    signals_store.remove_signals([imported[0].id])
    remaining = signals_store.stored_signals()
    assert len(remaining) == 1
    assert remaining[0].id == imported[1].id


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        (lambda store, sid: store.rename_signal(sid, "   "), "cannot be empty"),
        (lambda store, sid: store.set_signal_color(sid, ""), "cannot be empty"),
        (lambda store, sid: store.rename_signal("unknown", "a"), "Unknown stored"),
        (
            lambda store, sid: store.rename_live_signal("mouse-0", " "),
            "cannot be empty",
        ),
        (
            lambda store, sid: store.set_live_signal_color("mouse-0", ""),
            "cannot be empty",
        ),
        (
            lambda store, sid: store.set_live_signal_visible("point-9", False),
            "Unknown live",
        ),
    ],
    ids=[
        "blank stored name",
        "empty stored color",
        "unknown stored id",
        "blank live name",
        "empty live color",
        "unknown live id",
    ],
)
def test_store_rejects_invalid_edits(signals_store, signals_csv, edit, match):
    """Blank names, empty colors and unknown ids are rejected."""
    (imported, _) = signals_store.import_file(signals_csv)
    signals_store.register_live_signals([MOUSE_SIGNAL])

    with pytest.raises(ValueError, match=match):
        edit(signals_store, imported.id)


def test_store_generates_unique_ids_after_removal(signals_store, signals_csv, tmp_path):
    """IDs should be unique even after removing and importing new signals."""
    imported1 = signals_store.import_file(signals_csv)
    id1 = imported1[0].id

    signals_store.remove_signals([id1])

    path2 = tmp_path / "series2.csv"
    path2.write_text("time,c\n0,1\n1,2\n")
    imported2 = signals_store.import_file(path2)
    id2 = imported2[0].id

    assert id1 != id2


def test_store_clear_removes_all_signals(signals_store, signals_csv):
    """Clearing empties the store."""
    signals_store.import_file(signals_csv)
    assert len(signals_store.stored_signals()) == 2

    signals_store.clear()
    assert signals_store.stored_signals() == []


def test_pinning_an_origin_again_updates_its_snapshot_in_place(signals_store):
    """Re-pinning an origin replaces its data; another origin adds a new signal."""
    first = signals_store.pin_signal(
        origin="label-3",
        name="Label 3",
        x=np.array([0.0, 1.0]),
        y=np.array([1.0, 2.0]),
        color="#123456",
        source_label="Pinned from labels",
    )
    assert first.pin_origin == "label-3"
    assert signals_store.stored_signals() == [first]

    signals_store.pin_signal(
        origin="label-3",
        name="Label 3",
        x=np.array([0.0, 1.0]),
        y=np.array([9.0, 9.0]),
        color="#123456",
        source_label="Pinned from labels",
    )
    signals_store.pin_signal(
        origin="label-4",
        name="Label 4",
        x=np.array([0.0]),
        y=np.array([2.0]),
        color="#654321",
        source_label="Pinned from labels",
    )

    relabelled, other = signals_store.stored_signals()
    assert relabelled.id == first.id
    npt.assert_array_equal(relabelled.y, [9.0, 9.0])
    assert other.pin_origin == "label-4"
    npt.assert_array_equal(other.y, [2.0])


def test_register_live_signals_keeps_user_edits_and_drops_stale_ids(signals_store):
    """Re-registering keeps user names, colors and visibility, not source metadata."""
    point = LiveSignal(
        id="point-0",
        name="Point 0",
        color="#222222",
        visible=True,
        source_type="point",
        source_id=0,
    )
    signals_store.register_live_signals([MOUSE_SIGNAL, point])
    signals_store.rename_live_signal("point-0", " Soma ")
    signals_store.set_live_signal_color("point-0", "#abcdef")
    signals_store.set_live_signal_visible("point-0", False)

    signals_store.register_live_signals([replace(point, source_id=5)])

    assert signals_store.live_signals() == [
        LiveSignal(
            id="point-0",
            name="Soma",
            color="#abcdef",
            visible=False,
            source_type="point",
            source_id=5,
        )
    ]


@pytest.mark.parametrize(
    ("prefill", "action", "expected_counts"),
    [
        (False, lambda store, ids, path: store.import_file(path), (1, 1)),
        (True, lambda store, ids, path: store.clear(), (1, 1)),
        (False, lambda store, ids, path: store.clear(), (0, 0)),
        (True, lambda store, ids, path: store.remove_signals(ids[:1]), (1, 1)),
        (True, lambda store, ids, path: store.remove_signals(["unknown"]), (0, 0)),
        (True, lambda store, ids, path: store.remove_signals([]), (0, 0)),
        (True, lambda store, ids, path: store.rename_signal(ids[0], "new"), (1, 0)),
        (
            True,
            lambda store, ids, path: store.set_signal_visible(ids[0], False),
            (1, 1),
        ),
        (
            True,
            lambda store, ids, path: store.set_signal_color(ids[0], "#123456"),
            (1, 0),
        ),
        (
            False,
            lambda store, ids, path: store.register_live_signals([MOUSE_SIGNAL]),
            (1, 1),
        ),
    ],
    ids=[
        "import",
        "clear",
        "clear empty store",
        "remove",
        "remove unknown id",
        "remove nothing",
        "rename",
        "hide",
        "recolor",
        "register live signal",
    ],
)
def test_store_notifies_listeners_of_changes(
    signals_store, signals_csv, signal_spy, prefill, action, expected_counts
):
    """`changed` fires on every edit, `plot_data_changed` only when data change."""
    ids = (
        [signal.id for signal in signals_store.import_file(signals_csv)]
        if prefill
        else []
    )
    changed_spy = signal_spy()
    plot_spy = signal_spy()
    signals_store.changed.connect(changed_spy)
    signals_store.plot_data_changed.connect(plot_spy)

    action(signals_store, ids, signals_csv)

    assert (changed_spy.count, plot_spy.count) == expected_counts
