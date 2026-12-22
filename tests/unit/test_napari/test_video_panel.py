"""Tests for the VideoPanel widget and its dedicated video viewer.

Panel tests use real napari viewers via `make_napari_viewer` with a stubbed
`VideoReader`.

See https://napari.org/dev/plugins/testing_and_publishing/test.html
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from daio.video import VideoWriter
from napari._qt.dialogs.qt_notification import NapariQtNotification
from napari.components import ViewerModel
from napari.qt import QtViewer
from qtpy.QtWidgets import QDockWidget, QSplitter, QStyle, QWidget

import confusius._napari._video._video_panel as panel_module
from confusius._napari._data._load_panel import DataPanel
from confusius._napari._timeaxis import find_time_dim_index, read_current_time
from confusius._napari._video._video_panel import VideoPanel
from confusius.plotting import plot_napari

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeVideo:
    """Minimal `daio.video.VideoReader` stub recording which frames are decoded.

    Parameters
    ----------
    n_frames : int, default: 20
        Number of frames.
    h : int, default: 48
        Frame height.
    w : int, default: 64
        Frame width.
    rgb : bool, default: False
        Whether frames have three color channels.
    fps : float, default: 30.0
        Frame rate.
    seed : int, default: 0
        Seed of the random frame contents.
    """

    def __init__(self, n_frames=20, h=48, w=64, rgb=False, fps=30.0, seed=0):
        c = (3,) if rgb else ()
        self.stream = SimpleNamespace(guessed_rate=fps)
        self.frame_times = np.arange(n_frames) / fps
        self.reads = []
        self._frames = np.random.default_rng(seed).integers(
            0, 255, size=(n_frames, h, w, *c), dtype=np.uint8
        )
        self.shape = self._frames.shape
        self.dtype = self._frames.dtype

    def __getitem__(self, idx):
        self.reads.append(idx)
        return self._frames[idx]


# ---------------------------------------------------------------------------
# Panel integration
# ---------------------------------------------------------------------------


@pytest.fixture
def viewer(make_napari_viewer, sample_voxeldata_3dt):
    """Main viewer with the sample fUSI volume loaded (time axis 10-14.5 s)."""
    v = make_napari_viewer()
    plot_napari(
        sample_voxeldata_3dt, viewer=v, show_colorbar=False, show_scale_bar=False
    )
    return v


@pytest.fixture
def panel(viewer):
    p = VideoPanel(viewer)
    yield p
    # napari's fixture fails on any QtViewer alive at teardown.
    if p._video_viewer is not None:
        p._video_viewer.close()


@pytest.fixture
def add_video(panel, monkeypatch, tmp_path):
    """Return a function that adds a stubbed video through the video panel."""

    def _add(fv: _FakeVideo, name: str = "clip"):
        path = tmp_path / f"{name}.mp4"
        path.touch()
        monkeypatch.setattr(panel_module, "VideoReader", lambda p, **kw: fv)
        panel.add_video(path)
        return panel._video_viewer.model.layers[-1]

    return _add


def _get_toast_messages(canvas: QWidget) -> list[str]:
    """Return the messages of the napari toasts shown on `canvas`.

    Parameters
    ----------
    canvas : qtpy.QtWidgets.QWidget
        Native canvas widget the toasts are parented to.

    Returns
    -------
    list[str]
        Toast messages, in creation order.
    """
    return [toast.message.text() for toast in canvas.findChildren(NapariQtNotification)]


def _delete_video(panel, name: str) -> None:
    """Select the video layer called `name` and press the viewer's bin button.

    Parameters
    ----------
    panel : VideoPanel
        Panel whose video viewer holds the layer.
    name : str
        Name of the video layer to delete.
    """
    video_viewer = panel._video_viewer
    layers = video_viewer.model.layers
    layers.selection = {layers[name]}
    video_viewer.layer_buttons.deleteButton.click()


def test_add_video_opens_video_viewer_and_leaves_main_viewer_alone(
    viewer, panel, add_video
):
    """Videos go to their own viewer, grid and theme-following; the main one is kept.

    The main viewer keeps its layers, grid and time, even though adding a video
    resets the video viewer's own time to the middle of the video.
    """
    t_idx = find_time_dim_index(viewer)
    main_time = viewer.dims.point[t_idx]

    layer = add_video(_FakeVideo(n_frames=300, rgb=True), "a")

    video_viewer = panel._video_viewer
    # The video canvas sits beside the main canvas, not in a dock.
    central = viewer.window._qt_window.centralWidget()
    assert central.isAncestorOf(video_viewer.qt_viewer)
    assert central.isAncestorOf(viewer.window._qt_viewer)
    assert "Video" not in viewer.window.dock_widgets
    assert viewer.window.dock_widgets["video layer list"] is video_viewer.controls
    assert panel.isAncestorOf(video_viewer.controls) is False
    controls_dock = video_viewer.controls_dock
    assert hasattr(controls_dock.titleBarWidget(), "float_button")
    assert controls_dock.features() & QDockWidget.DockWidgetFeature.DockWidgetFloatable
    assert layer.data.shape == (300, 48, 64, 3)
    assert layer.rgb
    np.testing.assert_allclose(layer.scale, (1 / 30, 1.0, 1.0))
    assert len(viewer.layers) == 1
    assert not viewer.canvas.grid.enabled
    assert viewer.dims.point[t_idx] == main_time

    add_video(_FakeVideo(h=10, w=200), "b")

    model = video_viewer.model
    assert [layer.name for layer in model.layers] == ["Video: a", "Video: b"]
    assert model.canvas.grid.enabled
    assert video_viewer.layer_list.model().rowCount() == 2
    assert not viewer.canvas.grid.enabled

    viewer.theme = "light"
    assert model.theme == "light"


def test_video_layer_data_supports_lazy_frame_slicing(panel, add_video):
    video = _FakeVideo(n_frames=10, h=8, w=10, rgb=True)
    layer = add_video(video)
    data = layer.data
    assert data.shape == (10, 8, 10, 3)
    assert data.dtype == np.uint8
    assert data.ndim == 4
    assert len(data) == 10
    np.testing.assert_array_equal(data[3], video._frames[3])
    np.testing.assert_array_equal(data[2:5], video._frames[2:5])
    np.testing.assert_array_equal(data[1, 2:4, 3:7], video._frames[1, 2:4, 3:7])
    assert data[3:3].shape == (0, 8, 10, 3)
    np.testing.assert_array_equal(data[:], video._frames[:1])
    with pytest.raises(IndexError):
        data[np.array([0, 1])]

    panel._video_viewer.set_frame_step(3)
    assert layer.data.shape[0] == 4
    np.testing.assert_array_equal(layer.data[2], video._frames[6])


def test_add_video_decodes_real_file(panel, tmp_path):
    """A real file is read through daio: RGB frames, frame count and frame rate."""
    frames = np.zeros((5, 16, 16, 3), np.uint8)
    frames[:, :, :8] = (255, 0, 0)
    path = tmp_path / "clip.mp4"
    with VideoWriter(str(path), fps=20) as writer:
        writer.write_frames(frames)

    panel.add_video(path)

    layer = panel._video_viewer.model.layers[-1]
    assert layer.rgb
    assert layer.data.shape == frames.shape
    np.testing.assert_allclose(layer.scale[0], 1 / 20)
    # Lossy codec: red on the left half, black on the right.
    np.testing.assert_allclose(layer.data[3], frames[3], atol=30)


def test_variable_frame_rate_video_spans_its_duration(panel, tmp_path):
    """The time scale uses the average frame rate, so the video keeps its duration."""
    ticks = [0, 1, 2, 3, 10, 11, 12, 13, 20, 30]
    path = tmp_path / "clip.mp4"
    with VideoWriter(str(path), fps=20) as writer:
        for tick in ticks:
            writer.write(np.zeros((16, 16, 3), np.uint8), pts=tick)

    panel.add_video(path)

    layer = panel._video_viewer.model.layers[-1]
    # Nine intervals over 1.5 s, where the nominal rate (20 fps) would give 0.05 s.
    np.testing.assert_allclose(layer.scale[0], 1.5 / 9)


class _UndecodableVideo(_FakeVideo):
    """Video that opens but whose frames cannot be decoded."""

    def __getitem__(self, idx):
        raise ValueError("cannot decode frame")


@pytest.mark.parametrize(
    ("exists", "message"),
    [(False, "File not found"), (True, "Cannot open video: cannot decode frame")],
    ids=["missing", "undecodable"],
)
def test_unreadable_video_shows_error_and_opens_nothing(
    qtbot, tmp_path, monkeypatch, exists, message
):
    """A missing or undecodable file is reported and opens no video viewer."""
    # The error paths never touch the main viewer, so a bare model suffices.
    panel = VideoPanel(ViewerModel())  # ty: ignore[invalid-argument-type]
    qtbot.addWidget(panel)
    errors = []
    monkeypatch.setattr(panel_module, "show_error", errors.append)
    monkeypatch.setattr(
        panel_module, "VideoReader", lambda p, **kw: _UndecodableVideo()
    )
    path = tmp_path / "clip.mp4"
    if exists:
        path.touch()

    panel.add_video(path)

    assert len(errors) == 1
    assert errors[0].startswith(message)
    assert panel._video_viewer is None
    assert not panel._show_viewer_btn.isEnabled()


def test_only_video_errors_show_notifications_on_video_canvas(
    viewer, panel, add_video, tmp_path
):
    add_video(_FakeVideo())
    canvas = panel._video_viewer.qt_viewer.canvas.native
    # Narrower than napari's 400 px toast.
    canvas.resize(300, 200)
    panel._video_viewer.frame_step_spin.setValue(2)
    assert not canvas.findChildren(NapariQtNotification)
    assert not viewer.window._qt_viewer.canvas.native.findChildren(NapariQtNotification)

    panel.add_video(tmp_path / "nope.mp4")
    toasts = canvas.findChildren(NapariQtNotification)
    assert len(toasts) == 1
    assert "File not found" in toasts[0].message.text()
    for toast in toasts:
        assert 0 <= toast.x()
        assert toast.geometry().right() < canvas.width()
    assert not viewer.window._qt_viewer.canvas.native.findChildren(NapariQtNotification)


@pytest.mark.parametrize(
    ("irregular", "video_first"),
    [(True, False), (True, True), (False, False)],
    ids=["irregular-scan-first", "irregular-video-first", "regular"],
)
def test_irregular_time_warning_shows_once_on_video_canvas(
    viewer, panel, add_video, irregular, video_first
):
    """An irregular recording time axis is flagged once, whichever comes first."""
    scan = viewer.layers[0].metadata["xarray"]
    times = scan.time.values.copy()
    if irregular:
        times[5:] += 1.0
    scan = scan.assign_coords(time=scan.time.copy(data=times))
    viewer.layers.clear()
    if video_first:
        add_video(_FakeVideo(n_frames=450))
    with pytest.warns(UserWarning, match="non-uniform") if irregular else nullcontext():
        plot_napari(scan, viewer=viewer, show_colorbar=False, show_scale_bar=False)
    if not video_first:
        add_video(_FakeVideo(n_frames=450))
    canvas = panel._video_viewer.qt_viewer.canvas.native

    messages = _get_toast_messages(canvas)
    assert len(messages) == int(irregular)
    for message in messages:
        assert "not regularly sampled" in message
        assert "linear approximation and may drift" in message

    viewer.dims.set_point(find_time_dim_index(viewer), 12.0)
    add_video(_FakeVideo(n_frames=450), "second")

    assert _get_toast_messages(canvas) == messages
    main_canvas = viewer.window._qt_viewer.canvas.native
    assert _get_toast_messages(main_canvas) == []


def test_remove_last_video_hides_video_viewer(viewer, panel, add_video):
    """Removing videos keeps the time overlay; removing the last hides the viewer."""
    assert not panel._show_viewer_btn.isEnabled()
    assert not panel._show_layer_list_btn.isEnabled()
    add_video(_FakeVideo(n_frames=450), "a")
    add_video(_FakeVideo(n_frames=450), "b")
    assert panel._show_viewer_btn.isEnabled()
    assert panel._show_viewer_btn.text() == "Hide video viewer"
    assert panel._show_layer_list_btn.isEnabled()
    assert panel._show_layer_list_btn.text() == "Hide video list"
    video_viewer = panel._video_viewer
    overlay = video_viewer.model.canvas.overlays.text
    video_viewer.model.dims.set_point(0, 11.0)
    assert overlay.visible
    assert overlay.text == "11.00 s"

    _delete_video(panel, "Video: a")
    assert [layer.name for layer in video_viewer.model.layers] == ["Video: b"]
    assert overlay.visible
    assert overlay.text == "11.00 s"

    _delete_video(panel, "Video: b")
    # The viewer is kept (opening another GL canvas later can crash) but hidden.
    assert panel._video_viewer is video_viewer
    assert video_viewer.qt_viewer.isHidden()
    assert video_viewer.controls_dock.isHidden()
    assert not panel._show_viewer_btn.isEnabled()
    assert not panel._show_layer_list_btn.isEnabled()
    assert not overlay.visible

    add_video(_FakeVideo(), "c")
    assert panel._video_viewer is video_viewer
    assert not video_viewer.qt_viewer.isHidden()
    assert not video_viewer.controls_dock.isHidden()
    assert [layer.name for layer in video_viewer.model.layers] == ["Video: c"]


def test_closed_video_windows_can_be_reopened_from_data_io(viewer, panel, add_video):
    from qtpy.QtWidgets import QApplication

    window = viewer.window._qt_window
    window.setUpdatesEnabled(False)
    window.show()
    add_video(_FakeVideo())
    QApplication.processEvents()
    video_viewer = panel._video_viewer
    assert panel._show_viewer_btn.isEnabled()
    assert panel._show_viewer_btn.text() == "Hide video viewer"
    assert panel._show_layer_list_btn.isEnabled()
    assert panel._show_layer_list_btn.text() == "Hide video list"

    controls_dock = video_viewer.controls_dock
    controls_dock.titleBarWidget().close_button.click()
    assert controls_dock.isHidden()
    assert panel._show_layer_list_btn.isEnabled()
    assert panel._show_layer_list_btn.text() == "Show video list"
    assert panel._show_viewer_btn.text() == "Hide video viewer"
    # Closing hides the dock instead of deleting it, so it can come back.
    assert viewer.window.dock_widgets["video layer list"] is video_viewer.controls
    panel._show_layer_list_btn.click()
    assert not controls_dock.isHidden()
    assert panel._show_layer_list_btn.text() == "Hide video list"

    video_canvas = video_viewer.qt_viewer
    panel._show_viewer_btn.click()
    assert video_canvas.isHidden()
    assert panel._show_viewer_btn.text() == "Show video viewer"
    assert panel._show_layer_list_btn.text() == "Hide video list"
    panel._show_viewer_btn.click()
    assert not video_canvas.isHidden()
    assert panel._show_viewer_btn.text() == "Hide video viewer"


def test_frame_step_updates_only_remaining_videos(viewer, panel, add_video):
    removed_video = _FakeVideo(n_frames=450, h=2, w=2)
    remaining_video = _FakeVideo(n_frames=450, h=2, w=2, seed=1)
    removed = add_video(removed_video, "a")
    remaining = add_video(remaining_video, "b")
    video_viewer = panel._video_viewer
    viewer.dims.set_point(find_time_dim_index(viewer), 12.0)
    # Any removal path (keyboard Delete, scripting) goes through the model.
    video_viewer.model.layers.remove(removed)
    removed_video.reads.clear()
    remaining_video.reads.clear()

    video_viewer.frame_step_spin.setValue(3)

    assert removed_video.reads == []
    # Only the frame at the kept time (12 s, i.e. source frame 360) is decoded.
    assert remaining_video.reads == [360]
    assert remaining.visible
    np.testing.assert_array_equal(
        remaining._slice.image.raw, remaining_video._frames[360]
    )


def test_removing_longer_video_does_not_move_main_time(viewer, panel, add_video):
    add_video(_FakeVideo(n_frames=30), "short")
    longer = add_video(_FakeVideo(n_frames=450), "long")
    t_idx = find_time_dim_index(viewer)
    viewer.dims.set_point(t_idx, 12.0)

    panel._video_viewer.model.layers.remove(longer)

    assert viewer.dims.point[t_idx] == pytest.approx(12.0)
    assert panel._video_viewer.model.dims.point[0] == pytest.approx(29 / 30)
    panel._video_viewer.model.layers.clear()
    assert viewer.dims.point[t_idx] == pytest.approx(12.0)


def test_frame_step_leaves_hidden_videos_hidden_and_undecoded(viewer, panel, add_video):
    video = _FakeVideo(n_frames=450)
    layer = add_video(video)
    viewer.dims.set_point(find_time_dim_index(viewer), 12.0)
    layer.visible = False
    video.reads.clear()

    panel._video_viewer.frame_step_spin.setValue(3)

    assert not layer.visible
    assert video.reads == []

    layer.visible = True
    assert video.reads == [360]


@pytest.mark.parametrize("steps", [(1, 5), (5, 1), tuple(range(1, 40))])
def test_frame_step_changes_preserve_time_and_resume_playback(
    viewer, panel, add_video, qtbot, steps
):
    video = _FakeVideo(n_frames=1800, h=2, w=2)
    layer = add_video(video)
    video_viewer = panel._video_viewer
    video_viewer.frame_step_spin.setValue(steps[0])
    dims = video_viewer.model.dims
    dims.set_point(0, 12.0)
    qt_dims = video_viewer.qt_viewer.dims
    qt_dims.play(0, fps=100)
    # Frames queue up in the old step's units while the event loop is busy.
    time.sleep(0.05)

    try:
        for step in steps[1:]:
            video_viewer.frame_step_spin.setValue(step)
        assert dims.point[0] == pytest.approx(12.0, abs=steps[0] / 30)
        before = dims.point[0]
        # Tests draw nothing, so acknowledge the previous frame as a canvas would.
        dims._play_ready = True
        qtbot.waitUntil(lambda: dims.point[0] > before)
        qt_dims.stop()
        assert qt_dims._animation_thread.max_point == dims.nsteps[0]
        source_frame = dims.current_step[0] * steps[-1]
        assert source_frame in video.reads
        np.testing.assert_array_equal(
            layer._slice.image.raw, video._frames[source_frame]
        )
    finally:
        qt_dims.stop()


@pytest.mark.parametrize("playing", [False, True])
@pytest.mark.parametrize(
    "old_step, new_step, frame_range, expected",
    [
        (1, 5, (300, 1500), (60, 300)),
        (5, 1, (60, 300), (300, 1500)),
        (1, 100, (1798, 1799), (16, 17)),
    ],
)
def test_frame_step_preserves_custom_playback_times(
    viewer, panel, add_video, qtbot, playing, old_step, new_step, frame_range, expected
):
    add_video(_FakeVideo(n_frames=1800, h=2, w=2))
    video_viewer = panel._video_viewer
    video_viewer.frame_step_spin.setValue(old_step)
    dims = video_viewer.model.dims
    qt_dims = video_viewer.qt_viewer.dims
    qt_dims.slider_widgets[0].frame_range = frame_range
    if playing:
        qt_dims.play(0, fps=100, frame_range=frame_range)
        time.sleep(0.05)
    try:
        video_viewer.frame_step_spin.setValue(new_step)
        assert qt_dims.slider_widgets[0].frame_range == expected
        # Observe an actual wrap at the remapped upper bound.
        dims.set_current_step(0, expected[1])
        if not playing:
            qt_dims.play(0, fps=100, frame_range=qt_dims.slider_widgets[0].frame_range)
        dims._play_ready = True
        qtbot.waitUntil(lambda: dims.current_step[0] < expected[1])
        assert expected[0] <= dims.current_step[0]
    finally:
        qt_dims.stop()


def test_frame_step_with_one_remaining_frame_clears_custom_playback_range(
    panel, add_video
):
    video = _FakeVideo(n_frames=3, h=2, w=2)
    layer = add_video(video)
    video_viewer = panel._video_viewer
    slider = video_viewer.qt_viewer.dims.slider_widgets[0]
    slider.frame_range = (1, 2)

    video_viewer.frame_step_spin.setValue(3)

    assert slider.frame_range == (0, 0)
    np.testing.assert_array_equal(layer._slice.image.raw, video._frames[0])


def test_hidden_video_canvas_stops_playback_and_decodes_nothing_until_shown(
    viewer, panel, add_video, qtbot
):
    video = _FakeVideo(n_frames=450)
    add_video(video)
    video_viewer = panel._video_viewer
    video_dims = video_viewer.qt_viewer.dims
    t_idx = find_time_dim_index(viewer)
    # Away from the time reopening must catch up with, which would decode nothing.
    viewer.dims.set_point(t_idx, 11.0)
    video_dims.play(0)
    qtbot.waitUntil(lambda: video_dims.is_playing)

    panel._show_viewer_btn.click()
    assert not video_dims.is_playing

    video.reads.clear()
    viewer.dims.set_point(t_idx, 12.0)
    assert video.reads == []

    panel._show_viewer_btn.click()
    assert video_viewer.model.dims.point[0] == pytest.approx(12.0, abs=1 / 30)
    assert 360 in video.reads


def test_play_buttons_of_both_viewers_share_time_playback(
    viewer, panel, add_video, qtbot
):
    """Time play buttons stop each other's playback; other main axes play freely."""
    add_video(_FakeVideo(n_frames=450))
    main_dims = viewer.window._qt_viewer.dims
    video_dims = panel._video_viewer.qt_viewer.dims
    time_axis = find_time_dim_index(viewer)
    assert time_axis is not None
    main_button = main_dims.slider_widgets[time_axis].play_button
    video_button = video_dims.slider_widgets[0].play_button

    for first_button, first_dims, second_button, second_dims in (
        (video_button, video_dims, main_button, main_dims),
        (main_button, main_dims, video_button, video_dims),
    ):
        # `_on_click` is what the buttons' mouse release runs.
        first_button._on_click()
        qtbot.waitUntil(lambda dims=first_dims: dims.is_playing)
        second_button._on_click()
        assert not first_dims.is_playing
        assert not second_dims.is_playing
        qtbot.waitUntil(
            lambda button=first_button: button.property("playing") == "False"
        )

    try:
        video_button._on_click()
        qtbot.waitUntil(lambda: video_dims.is_playing)
        main_dims.slider_widgets[time_axis + 1].play_button._on_click()
        qtbot.waitUntil(lambda: main_dims.is_playing)
        assert video_dims.is_playing
    finally:
        main_dims.stop()
        video_dims.stop()


def test_play_buttons_stay_shared_after_main_sliders_are_rebuilt(
    viewer, panel, add_video, qtbot
):
    add_video(_FakeVideo(n_frames=450))
    main_dims = viewer.window._qt_viewer.dims
    video_dims = panel._video_viewer.qt_viewer.dims
    scan = viewer.layers[0].metadata["xarray"]
    viewer.layers.clear()
    plot_napari(scan, viewer=viewer, show_colorbar=False, show_scale_bar=False)

    video_dims.slider_widgets[0].play_button._on_click()
    qtbot.waitUntil(lambda: video_dims.is_playing)
    main_dims.slider_widgets[find_time_dim_index(viewer)].play_button._on_click()
    assert not video_dims.is_playing
    assert not main_dims.is_playing


@pytest.mark.parametrize("update_while_empty", [False, True])
def test_frame_step_persists_across_viewer_reopen(panel, add_video, update_while_empty):
    add_video(_FakeVideo(n_frames=30), "a")
    panel._video_viewer.frame_step_spin.setValue(3)
    _delete_video(panel, "Video: a")
    assert not panel._video_viewer.model.layers
    if update_while_empty:
        panel._video_viewer.set_frame_step(5)

    layer = add_video(_FakeVideo(n_frames=30), "b")
    assert panel._video_viewer.frame_step_spin.value() == (
        5 if update_while_empty else 3
    )
    assert layer.data.shape[0] == (6 if update_while_empty else 10)


def test_frame_step_rebuilds_all_videos_and_keeps_time(viewer, panel, add_video):
    a_video = _FakeVideo(n_frames=450, h=2, w=2)
    b_video = _FakeVideo(n_frames=240, h=2, w=2, fps=15, seed=1)
    a = add_video(a_video, "a")
    b = add_video(b_video, "b")
    model = panel._video_viewer.model
    model.dims.set_point(0, 6.0)

    panel._video_viewer.frame_step_spin.setValue(3)

    for layer, video, count, frame in ((a, a_video, 150, 180), (b, b_video, 80, 90)):
        assert layer.data.shape[0] == count
        np.testing.assert_allclose(layer.scale[0], 3 / video.stream.guessed_rate)
        np.testing.assert_array_equal(layer._slice.image.raw, video._frames[frame])
    assert model.dims.point[0] == pytest.approx(6.0, abs=3 / 30)


# Seconds are the units of every other test's recording; the unit conversion and
# the order of loading are independent, so one case per order suffices.
@pytest.mark.parametrize(
    ("units", "factor", "video_first"),
    [("ms", 1e3, False), ("us", 1e6, True)],
    ids=["ms-scan-first", "us-video-first"],
)
def test_time_sync_converts_main_time_units(
    viewer, panel, add_video, units, factor, video_first
):
    scan = viewer.layers[0].metadata["xarray"]
    scan = scan.assign_coords(time=scan.time * factor)
    scan.time.attrs["units"] = units
    viewer.layers.clear()
    video = _FakeVideo(n_frames=450)
    if video_first:
        layer = add_video(video)
    plot_napari(scan, viewer=viewer, show_colorbar=False, show_scale_bar=False)
    if not video_first:
        layer = add_video(video)
    t_idx = find_time_dim_index(viewer)
    model = panel._video_viewer.model
    assert model.dims.point[0] == pytest.approx(viewer.dims.point[t_idx] / factor)

    viewer.dims.set_point(t_idx, 12.0 * factor)

    assert model.dims.point[0] == pytest.approx(12.0)
    assert model.dims.current_step[0] == 360
    np.testing.assert_array_equal(layer._slice.image.raw, video._frames[360])
    # 11.2 s falls between the 11.0 s and 11.5 s fUSI frames.
    model.dims.set_point(0, 11.2)
    assert viewer.dims.point[t_idx] == pytest.approx(11.2 * factor)
    assert read_current_time(viewer)[0] == pytest.approx(11.0 * factor)


def test_signal_cursor_follows_video_time(viewer, panel, add_video):
    from confusius._napari._signals._panel import SignalPanel

    add_video(_FakeVideo(n_frames=450))
    signals = SignalPanel(viewer)
    # A stub plotter: the real one docks a Matplotlib canvas this test does not need.
    signals._plotter = plotter = MagicMock()
    panel._video_viewer.model.dims.set_point(0, 11.2)
    assert plotter.set_xaxis_cursor.call_args.args[0] == pytest.approx(11.2)


def test_main_reset_view_and_play_buttons_are_hooked_until_video_viewer_closes(
    viewer, panel, add_video, qtbot
):
    """Home resets both views while the video viewer lives; closing undoes the hooks.

    After closing, the main viewer's reset only resets itself and its play button
    plays again on its own.
    """
    from napari.components._viewer_key_bindings import reset_view

    add_video(_FakeVideo(n_frames=450))
    video_viewer = panel._video_viewer
    camera = video_viewer.model.scene.camera
    main_camera = viewer.scene.camera
    camera.zoom = 123.0
    main_camera.zoom = 456.0
    # Same layer point as napari's Home button and Ctrl+R.
    reset_view(viewer)
    assert camera.zoom != 123.0
    assert main_camera.zoom != 456.0
    fitted = camera.zoom
    video_viewer.model.reset_view()
    assert camera.zoom == fitted

    # Closing restores the main viewer's own method.
    video_viewer.close()
    panel._video_viewer = None
    assert "reset_view" not in viewer.__dict__
    camera_zoom_before = main_camera.zoom
    main_camera.zoom = 456.0
    viewer.reset_view()
    assert main_camera.zoom == camera_zoom_before

    main_dims = viewer.window._qt_viewer.dims
    main_dims.slider_widgets[find_time_dim_index(viewer)].play_button._on_click()
    try:
        qtbot.waitUntil(lambda: main_dims.is_playing)
    finally:
        main_dims.stop()


def test_video_view_is_fitted_once_dock_is_laid_out(viewer, panel, add_video, qtbot):
    from qtpy.QtWidgets import QApplication

    window = viewer.window._qt_window
    window.setUpdatesEnabled(False)
    window.resize(1600, 900)
    window.show()
    QApplication.processEvents()
    add_video(_FakeVideo())
    model = panel._video_viewer.model
    # Discard napari's immediate fit, before the new dock has its final size.
    model.scene.camera.zoom = 123.0
    model.scene.camera.center = (0.0, -100.0, -100.0)
    QApplication.processEvents()

    expected_zoom = 0.95 * min(np.asarray(model.canvas.size) / (48, 64))
    qtbot.waitUntil(lambda: model.scene.camera.zoom == pytest.approx(expected_zoom))
    np.testing.assert_allclose(model.scene.camera.center[-2:], (23.5, 31.5))


def test_viewer_controls_act_on_video_viewer_only(viewer, panel, add_video):
    """The video list's buttons and context menu never touch the main viewer."""
    a = add_video(_FakeVideo(), "a")
    b = add_video(_FakeVideo(), "b")
    video_viewer = panel._video_viewer
    fusi = viewer.layers[0]
    viewer.layers.selection = {fusi}
    video_viewer.model.layers.selection = {a}

    def trigger(text: str) -> None:
        menu = video_viewer.build_layer_context_menu()
        actions = {action.text(): action for action in menu.actions()}
        actions[text].trigger()

    trigger("Toggle visibility")
    assert (a.visible, b.visible) == (False, True)
    trigger("Toggle visibility")
    trigger("Hide other videos")
    assert (a.visible, b.visible) == (True, False)
    trigger("Show all videos")
    assert (a.visible, b.visible) == (True, True)
    assert fusi.visible is True

    trigger("Remove selected videos")
    assert [layer.name for layer in video_viewer.model.layers] == ["Video: b"]
    assert len(viewer.layers) == 1

    # Nothing napari offers that a video cannot run (duplicate, split RGB, ...).
    menu = video_viewer.build_layer_context_menu()
    assert [action.text() for action in menu.actions() if not action.isSeparator()] == [
        "Toggle visibility",
        "Show all videos",
        "Hide other videos",
        "Remove selected videos",
    ]

    buttons = video_viewer.buttons
    controls = video_viewer.controls
    assert video_viewer.controls_dock.widget() is controls
    # Use napari's own layer panel as the width budget, not a pixel constant.
    for widget in [*controls.findChildren(QWidget), controls]:
        if widget.layout() is not None:
            widget.layout().activate()
    native_controls = viewer.window._qt_viewer.dockLayerList.widget()
    native_controls.layout().activate()
    assert (
        controls.minimumSizeHint().width() <= native_controls.minimumSizeHint().width()
    )
    assert controls.sizePolicy() == native_controls.sizePolicy()
    for hidden in (
        buttons.consoleButton,
        buttons.ndisplayButton,
        buttons.rollDimsButton,
        buttons.resetViewButton,
        video_viewer.layer_buttons.newPointsButton,
        video_viewer.layer_buttons.newShapesButton,
        video_viewer.layer_buttons.newLabelsButton,
    ):
        assert hidden.isHidden()

    main_order = viewer.dims.order
    main_grid = viewer.canvas.grid.enabled
    buttons.transposeDimsButton.click()
    assert video_viewer.model.dims.order == (0, 2, 1)
    assert viewer.dims.order == main_order

    assert video_viewer.model.canvas.grid.enabled
    assert buttons.gridViewButton.isChecked()
    buttons.gridViewButton.click()
    assert not video_viewer.model.canvas.grid.enabled
    assert not buttons.gridViewButton.isChecked()
    assert viewer.canvas.grid.enabled == main_grid


def test_video_canvas_sits_between_main_canvas_and_panel_dock(
    make_napari_viewer, sample_voxeldata_3dt, monkeypatch, tmp_path
):
    from qtpy.QtCore import QEvent, QPoint, QPointF, Qt, QTimer
    from qtpy.QtGui import QMouseEvent
    from qtpy.QtWidgets import QApplication

    from confusius._napari._widget import ConfUSIusWidget

    viewer = make_napari_viewer()
    plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    widget = ConfUSIusWidget(viewer)
    panel_dock = viewer.window.add_dock_widget(widget, name="ConfUSIus", area="right")
    panel = widget.findChild(VideoPanel)
    assert panel is not None

    window = panel_dock.parentWidget()
    central = window.centralWidget()
    main_canvas = viewer.window._qt_viewer

    def relayout(flush: bool = True) -> None:
        # The window stays hidden, so Qt holds back its resize events and the
        # layout does not follow a resize by itself; on macOS, pending window
        # events can even undo a first resize back to Qt's default 640 x 480.
        # Flush them, then lay the window out at 1600 x 900 explicitly, down to
        # the splitter that holds the two canvases. Do not flush right after
        # resizing a dock or the splitter: a late shrink of the window would undo
        # that resize, and growing the window back does not restore it.
        if flush:
            QApplication.processEvents()
        window.resize(1600, 900)
        for widget in (window, central):
            widget.layout().invalidate()
            widget.layout().activate()
        splitter = main_canvas.parentWidget()
        if isinstance(splitter, QSplitter):
            splitter.refresh()

    relayout()
    panel_width = panel_dock.width()
    layer_dock = main_canvas.dockLayerList
    layer_width = layer_dock.width()

    path = tmp_path / "clip.mp4"
    path.touch()
    monkeypatch.setattr(panel_module, "VideoReader", lambda p, **kw: _FakeVideo())
    load_panel = widget.findChild(DataPanel)
    assert load_panel is not None
    load_panel._path_edit.setText(str(path))
    load_panel._load_btn.click()
    video_viewer = panel._video_viewer
    assert video_viewer is not None
    video_canvas = video_viewer.qt_viewer
    controls_dock = video_viewer.controls_dock
    splitter = video_canvas.parentWidget()
    assert isinstance(splitter, QSplitter)

    def left_edge(widget: QWidget) -> int:
        return widget.mapTo(window, widget.rect().topLeft()).x()

    relayout()
    try:
        assert (
            window.dockWidgetArea(controls_dock) == Qt.DockWidgetArea.LeftDockWidgetArea
        )
        assert controls_dock.y() > layer_dock.y()
        assert controls_dock.height() < layer_dock.height()
        assert controls_dock.x() == layer_dock.x()
        # It shares the layer list's column instead of widening it.
        assert controls_dock.width() == layer_dock.width()
        assert layer_dock.width() == pytest.approx(layer_width, abs=4)
        assert not panel_dock.isHidden()
        assert left_edge(main_canvas) < left_edge(video_canvas) < left_edge(panel_dock)
        assert video_canvas.height() == main_canvas.height()
        # The handle between the canvases is as wide as napari's dock separators,
        # and the canvases do not overlap it.
        handle = splitter.handle(1)
        assert handle is not None
        assert handle.width() == window.style().pixelMetric(
            QStyle.PixelMetric.PM_DockWidgetSeparatorExtent, None, window
        )
        assert left_edge(video_canvas) - left_edge(main_canvas) == (
            main_canvas.width() + handle.width()
        )
        # The video takes its space from the canvas, not from the panel.
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        assert video_canvas.width() == pytest.approx(panel_width, abs=4)

        # Dragging the handle between the canvases resizes the video canvas
        # only: the main canvas takes the difference, the panel is untouched.
        main_width, video_width = splitter.sizes()
        splitter.setSizes([main_width + 60, video_width - 60])
        relayout(flush=False)
        assert video_canvas.width() == video_width - 60
        assert main_canvas.width() == main_width + 60
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        # Dragging the panel's separator resizes the panel only: again the main
        # canvas takes the difference, and the video canvas keeps its width.
        window.resizeDocks([panel_dock], [panel_width + 40], Qt.Orientation.Horizontal)
        relayout(flush=False)
        assert panel_dock.width() == pytest.approx(panel_width + 40, abs=4)
        assert video_canvas.width() == video_width - 60
        assert main_canvas.width() < main_width + 60
        window.resizeDocks([panel_dock], [panel_width], Qt.Orientation.Horizontal)
        relayout()
        splitter.setSizes([main_width, video_width])
        relayout(flush=False)

        # A fast drag delivers a burst of mouse moves between two event-loop
        # passes. Resizing both GL canvases on each one would lag behind the
        # pointer, so the handle resizes them once, at the last position.
        origin = handle.mapToGlobal(QPoint(2, 10))

        def send_mouse(kind: QEvent.Type, dx: int = 0) -> None:
            position = origin + QPoint(dx, 0)
            QApplication.sendEvent(
                handle,
                QMouseEvent(
                    kind,
                    QPointF(handle.mapFromGlobal(position)),
                    QPointF(position),
                    Qt.MouseButton.LeftButton,
                    Qt.MouseButton.LeftButton,
                    Qt.KeyboardModifier.NoModifier,
                ),
            )

        # Run the handle's deferred resize by hand: an event-loop pass could also
        # deliver a late resize of the window.
        deferred = []
        send_mouse(QEvent.Type.MouseButtonPress)
        with monkeypatch.context() as patch:
            patch.setattr(QTimer, "singleShot", lambda _, slot: deferred.append(slot))
            for dx in (20, 40, 60):
                send_mouse(QEvent.Type.MouseMove, dx)
        assert splitter.sizes() == [main_width, video_width]
        assert len(deferred) == 1
        deferred[0]()
        assert splitter.sizes() == [main_width + 60, video_width - 60]
        # Releasing the button applies the last move at once.
        send_mouse(QEvent.Type.MouseMove)
        send_mouse(QEvent.Type.MouseButtonRelease)
        assert splitter.sizes() == [main_width, video_width]

        # A user can widen the shared column and shrink it back again.
        window.resizeDocks([layer_dock], [layer_width + 150], Qt.Orientation.Horizontal)
        relayout(flush=False)
        assert layer_dock.width() > layer_width
        window.resizeDocks([layer_dock], [layer_width], Qt.Orientation.Horizontal)
        relayout(flush=False)
        assert layer_dock.width() == pytest.approx(layer_width, abs=4)
        assert controls_dock.width() == layer_dock.width()

        # Removing the last video hides the video canvas and gives its space
        # back to the main canvas, not to the panel; re-adding shows it sized
        # as before.
        canvas_width = main_canvas.width()
        _delete_video(panel, "Video: clip")
        relayout()
        assert video_canvas.isHidden()
        assert controls_dock.isHidden()
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        assert main_canvas.width() > canvas_width
        panel.add_video(path)
        relayout()
        assert not video_canvas.isHidden()
        assert not controls_dock.isHidden()
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        assert video_canvas.width() == pytest.approx(panel_width, abs=4)
        assert main_canvas.width() == canvas_width

        # The Data I/O toggle also gives the space back to the main canvas, and
        # reopening takes it from the main canvas again.
        panel._show_viewer_btn.click()
        relayout()
        assert video_canvas.isHidden()
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        assert main_canvas.width() > canvas_width
        panel._show_viewer_btn.click()
        relayout()
        assert not video_canvas.isHidden()
        assert panel_dock.width() == pytest.approx(panel_width, abs=4)
        assert video_canvas.width() == pytest.approx(panel_width, abs=4)
        assert main_canvas.width() == canvas_width
    finally:
        video_viewer.close()
    relayout()
    assert not panel_dock.isHidden()
    assert panel_dock.width() == pytest.approx(panel_width, abs=4)
    # The main canvas has the central area to itself again.
    assert main_canvas.parentWidget() is central
    assert main_canvas.width() > canvas_width


@pytest.mark.parametrize("show_before_load", [False, True])
def test_video_layer_list_starts_at_smallest_height(
    viewer, panel, add_video, show_before_load
):
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    window = viewer.window._qt_window
    # Exercise the shown window's layout without painting an offscreen GL canvas.
    window.setUpdatesEnabled(False)
    # A shown window is limited by the screen, and the macOS runners' usable height
    # is below the window's minimum. Hiding this dock leaves the column room to grow.
    viewer.window._qt_viewer.dockLayerControls.hide()
    window.resize(1600, 900)
    if show_before_load:
        window.show()
        QApplication.processEvents()
    add_video(_FakeVideo())
    window.show()
    QApplication.processEvents()
    controls_dock = panel._video_viewer.controls_dock
    layer_dock = viewer.window._qt_viewer.dockLayerList
    initial_height = controls_dock.height()
    window.resizeDocks(
        [layer_dock, controls_dock],
        [layer_dock.height() + initial_height, 1],
        Qt.Orientation.Vertical,
    )
    QApplication.processEvents()
    assert controls_dock.height() == initial_height
    window.resizeDocks(
        [layer_dock, controls_dock],
        [layer_dock.height() - 100, initial_height + 100],
        Qt.Orientation.Vertical,
    )
    QApplication.processEvents()
    assert controls_dock.height() > initial_height


def test_closing_panel_dock_closes_video_viewer(
    make_napari_viewer, sample_voxeldata_3dt, monkeypatch, tmp_path, qtbot
):
    from napari.utils._proxies import PublicOnlyProxy
    from qtpy.QtCore import QCoreApplication, QEvent

    viewer = make_napari_viewer()
    plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    # napari hands plugin widgets a proxy of the viewer.
    panel = VideoPanel(PublicOnlyProxy(viewer))  # ty: ignore[invalid-argument-type]
    panel_dock = viewer.window.add_dock_widget(panel, name="ConfUSIus")
    path = tmp_path / "clip.mp4"
    path.touch()
    monkeypatch.setattr(panel_module, "VideoReader", lambda p, **kw: _FakeVideo())
    panel.add_video(path)
    central = viewer.window._qt_window.centralWidget()
    assert len(central.findChildren(QtViewer)) == 2
    assert "video layer list" in viewer.window.dock_widgets
    assert "reset_view" in viewer.__dict__

    # What the panel dock's close button does.
    viewer.window.remove_dock_widget(panel_dock)
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
    qtbot.waitUntil(
        lambda: central.findChildren(QtViewer) == [viewer.window._qt_viewer]
    )
    assert "video layer list" not in viewer.window.dock_widgets
    assert "reset_view" not in viewer.__dict__


def test_time_overlay_reads_dims_point_for_time_layer_without_xarray(viewer):
    """A selected time layer without xarray metadata shows the slider position.

    Its units come from its `time_units` metadata, which tells it apart from the
    fUSI recording (in seconds) as the overlay's reference.
    """
    from confusius._napari._time_overlay import _TimeOverlay

    # napari holds its callbacks weakly: keep the overlay alive.
    overlay = _TimeOverlay(viewer)
    overlay.check()
    fps = 50.0
    layer = viewer.add_image(
        np.zeros((10, 4, 6, 8), dtype=np.uint8),
        name="time series",
        scale=(1.0 / fps, 1.0, 1.0, 1.0),
        axis_labels=("time", "z", "y", "x"),
        metadata={"fps": fps, "time_units": "ms"},
    )
    viewer.layers.selection = {layer}

    viewer.dims.set_current_step(find_time_dim_index(viewer), 3)

    assert viewer.canvas.overlays.text.text == "0.06 ms"
