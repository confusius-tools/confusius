"""Integration tests for temporal events with the plotter and time overlay."""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import xarray as xr
from matplotlib.colors import to_rgb
from napari.utils.key_bindings import coerce_keybinding

import confusius._napari._events._panel as events_panel_module
from confusius._napari._events._panel import EventPanel
from confusius._napari._events._store import EventStore
from confusius._napari._signals._plotter import SignalPlotter
from confusius._napari._time_overlay import _TimeOverlay
from confusius.plotting import plot_napari
from confusius.xarray import create_voxeldata


def _make_4d_da(rng, time_attrs=None):
    """Create a minimal 4D DataArray with a time coordinate in seconds.

    Frames are 1 s apart from 0 s. The `time` coordinate carries acquisition-window
    attrs (`volume_acquisition_reference`/`volume_acquisition_duration`/`units`),
    with frames tiling time by default.

    Parameters
    ----------
    rng : numpy.random.Generator
        Generator for the data values.
    time_attrs : dict, optional
        Attributes of the `time` coordinate. If not provided, 1 s acquisition
        windows starting at each timestamp are used.

    Returns
    -------
    (5, 4, 6, 8) xarray.DataArray
        VoxelData array with dims `(time, k, j, i)`.
    """
    shape = (5, 4, 6, 8)
    data = rng.random(shape).astype(np.float32)
    default_attrs = {
        "units": "s",
        "volume_acquisition_reference": "start",
        "volume_acquisition_duration": 1.0,
    }
    return create_voxeldata(
        data,
        dims=("time", "k", "j", "i"),
        time=xr.DataArray(
            np.arange(5) * 1.0,
            dims=["time"],
            attrs=default_attrs if time_attrs is None else time_attrs,
        ),
        spacing=(0.2, 0.1, 0.05),
    )


def test_plotter_shades_events(rng, make_napari_viewer):
    """The plotter shades each event's interval in its trial-type colour."""
    viewer = make_napari_viewer()
    _, [layer] = plot_napari(
        _make_4d_da(rng), viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    store = EventStore()
    store.add_event(1.0, 2.0, "stim")

    plotter = SignalPlotter(viewer, event_store=store)
    # Drive a mouse-mode plot so the axes have data lines.
    plotter._current_layer = layer
    plotter._cursor_pos = np.array(viewer.dims.point)
    plotter._update_plot()

    [band] = plotter._event_spans
    # The band spans [onset, onset + duration) along the time axis.
    npt.assert_allclose([band.get_x(), band.get_x() + band.get_width()], [1.0, 3.0])
    npt.assert_allclose(to_rgb(band.get_facecolor()), to_rgb(store.color_for("stim")))

    # Disabling shading removes the band on the next store change.
    store.set_shade_signals(False)
    assert plotter._event_spans == []
    assert band.axes is None


def test_overlay_names_active_event(rng, make_napari_viewer):
    """The time overlay appends the active event's trial type."""
    viewer = make_napari_viewer()
    plot_napari(
        _make_4d_da(rng), viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    store = EventStore()
    store.add_event(1.0, 2.0, "stim")  # active over [1, 3) seconds
    store.add_event(1.0, 2.0, "whisker_stimulation_left")

    overlay = _TimeOverlay(viewer)
    overlay.set_event_store(store)
    overlay.check()

    # Move to time = 2.0 s (frame 2), which is inside the events.
    viewer.dims.set_current_step(overlay._time_idx, 2)
    assert "stim [1.00 s, 3.00 s)" in viewer.canvas.overlays.text.text
    # Names longer than 10 characters are truncated to 8 + ellipsis.
    assert "whisker_... [1.00 s, 3.00 s)" in viewer.canvas.overlays.text.text
    assert "whisker_stimulation_left" not in viewer.canvas.overlays.text.text

    # Move to time = 4.0 s (frame 4), outside the event.
    viewer.dims.set_current_step(overlay._time_idx, 4)
    assert "stim" not in viewer.canvas.overlays.text.text


def test_overlay_snaps_unsampled_event_to_next_frame(rng, make_napari_viewer):
    """An event no frame samples appears on the next frame's overlay."""
    viewer = make_napari_viewer()
    # A short acquisition duration relative to the 1 s frame spacing leaves a real gap
    # between frames' windows (a canonical time coordinate always has a
    # volume_acquisition_reference/duration, so a fully degenerate point-window, as a
    # missing duration would otherwise produce, is no longer a state real data is in).
    da = _make_4d_da(
        rng,
        time_attrs={
            "units": "s",
            "volume_acquisition_reference": "start",
            "volume_acquisition_duration": 0.15,
        },
    )
    plot_napari(da, viewer=viewer, show_colorbar=False, show_scale_bar=False)
    store = EventStore()
    store.add_event(1.2, 0.1, "stim")  # entirely between frames at 1.0 and 2.0
    store.add_event(-0.5, 0.0, "blip")  # before the recording
    store.add_event(1.0, 0.0, "tick")  # exactly at frame 1's timestamp

    overlay = _TimeOverlay(viewer)
    overlay.set_event_store(store)
    overlay.check()

    viewer.dims.set_current_step(overlay._time_idx, 0)
    assert "blip [-0.50 s, -0.50 s)" in viewer.canvas.overlays.text.text

    viewer.dims.set_current_step(overlay._time_idx, 1)
    assert "stim" not in viewer.canvas.overlays.text.text
    assert "tick" in viewer.canvas.overlays.text.text

    viewer.dims.set_current_step(overlay._time_idx, 2)
    assert "stim [1.20 s, 1.30 s)" in viewer.canvas.overlays.text.text
    # Regression: an event at exactly a frame's timestamp must not be repeated
    # on the following frame.
    assert "tick" not in viewer.canvas.overlays.text.text

    viewer.dims.set_current_step(overlay._time_idx, 3)
    assert "stim" not in viewer.canvas.overlays.text.text


def test_overlay_uses_acquisition_window(rng, make_napari_viewer):
    """Events overlapping the frame's acquisition window are reported on it."""
    viewer = make_napari_viewer()
    da = _make_4d_da(
        rng,
        time_attrs={
            "units": "s",
            "volume_acquisition_reference": "start",
            "volume_acquisition_duration": 0.8,
        },
    )
    plot_napari(da, viewer=viewer, show_colorbar=False, show_scale_bar=False)
    store = EventStore()
    store.add_event(2.5, 0.1, "stim")  # inside frame 2's window [2.0, 2.8)
    store.add_event(2.85, 0.05, "gap")  # in the dead time between frames 2 and 3
    store.add_event(1.5, 0.0, "dirac")  # inside frame 1's window [1.0, 1.8)

    overlay = _TimeOverlay(viewer)
    overlay.set_event_store(store)
    overlay.check()

    viewer.dims.set_current_step(overlay._time_idx, 1)
    # An instantaneous event is reported on the frame whose acquisition covers it,
    # not snapped to the next frame.
    assert "dirac [1.50 s, 1.50 s)" in viewer.canvas.overlays.text.text

    viewer.dims.set_current_step(overlay._time_idx, 2)
    assert "stim" in viewer.canvas.overlays.text.text
    assert "gap" not in viewer.canvas.overlays.text.text
    assert "dirac" not in viewer.canvas.overlays.text.text

    viewer.dims.set_current_step(overlay._time_idx, 3)
    assert "gap [2.85 s, 2.90 s)" in viewer.canvas.overlays.text.text
    assert "stim" not in viewer.canvas.overlays.text.text


def test_panel_keys_annotate_events_while_visible(rng, make_napari_viewer, monkeypatch):
    """While shown, S/E record an event and Escape cancels; hiding restores the keys."""
    errors: list[str] = []
    monkeypatch.setattr(events_panel_module, "show_error", errors.append)
    viewer = make_napari_viewer()
    start, end, cancel = (coerce_keybinding(key) for key in ("S", "E", "Escape"))

    def previous_handler(_viewer):
        """Stand for a handler bound to S before the panel was shown."""

    viewer.bind_key("S", previous_handler, overwrite=True)
    store = EventStore()
    # The panel is usually opened before any data is loaded.
    panel = EventPanel(viewer, store)
    panel.show()
    viewer.keymap[start](viewer)
    [error] = errors
    assert error.startswith("No time axis is active.")

    plot_napari(
        _make_4d_da(rng), viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    # Without a selected layer, the time is read from the first time-aware layer.
    viewer.layers.selection.clear()
    # Frames are 1 s apart from 0 s, so step n is at n seconds.
    viewer.dims.set_current_step(0, 1)
    viewer.keymap[start](viewer)
    viewer.dims.set_current_step(0, 3)
    viewer.keymap[end](viewer)
    # A cancelled annotation adds nothing.
    viewer.keymap[start](viewer)
    viewer.keymap[cancel](viewer)
    viewer.dims.set_current_step(0, 4)
    viewer.keymap[end](viewer)

    events = store.events_dataframe()
    assert events["onset"].tolist() == [1.0]
    assert events["duration"].tolist() == [2.0]
    assert len(errors) == 1

    panel.hide()
    assert viewer.keymap[start] is previous_handler
    assert end not in viewer.keymap
    assert cancel not in viewer.keymap
