"""Unit tests for the SignalPlotter widget.

The tests drive the plotter the way napari and the signal panel do (the viewer's
mouse-move callbacks and key bindings, the public setters, the toolbar buttons, the
shared signal store) and assert on what is drawn or written: plotted lines, labels,
axis limits, and exported files.
"""

from __future__ import annotations

import numpy as np
import numpy.testing as npt
import pytest
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from napari.components import ViewerModel
from napari.utils.key_bindings import coerce_keybinding
from qtpy.QtWidgets import QToolButton

from confusius._napari._signals._plotter import SignalPlotter
from confusius._napari._signals._store import LiveSignal
from confusius.plotting import plot_napari
from confusius.xarray import create_voxeldata

MOUSE_INSTRUCTIONS = (
    'Hold "Shift" while moving the cursor\nover an image layer to plot\nvoxel signals.'
)
"""Message shown in mouse mode while nothing is plotted."""


class _MouseMoveEvent:
    """Mouse-move event as napari hands it to `viewer.mouse_move_callbacks`.

    Parameters
    ----------
    shift : bool
        Whether the Shift key is held.
    """

    def __init__(self, shift: bool) -> None:
        self.modifiers = ("Shift",) if shift else ()


def _get_axes(plotter):
    """Return the Matplotlib axes the plotter draws into.

    Parameters
    ----------
    plotter : SignalPlotter
        Plotter widget.

    Returns
    -------
    matplotlib.axes.Axes
        The single axes of the plotter's canvas.
    """
    return plotter.findChild(FigureCanvasQTAgg).figure.axes[0]


def _get_data_lines(plotter):
    """Return the plotted signal lines, without the x-axis cursor.

    Parameters
    ----------
    plotter : SignalPlotter
        Plotter widget.

    Returns
    -------
    list[matplotlib.lines.Line2D]
        Signal lines in plotting order.
    """
    return [line for line in _get_axes(plotter).lines if not line.get_animated()]


def _get_cursor_x(plotter):
    """Return the x position of the x-axis cursor line.

    Parameters
    ----------
    plotter : SignalPlotter
        Plotter widget with the x-axis cursor enabled.

    Returns
    -------
    float or str
        Position of the cursor on the x-axis.
    """
    (cursor,) = [line for line in _get_axes(plotter).lines if line.get_animated()]
    return cursor.get_xdata()[0]


def _get_messages(plotter):
    """Return the messages shown in the plot area.

    Parameters
    ----------
    plotter : SignalPlotter
        Plotter widget.

    Returns
    -------
    list[str]
        Texts drawn in the axes.
    """
    return [text.get_text() for text in _get_axes(plotter).texts]


def _get_button(plotter, object_name):
    """Return one of the plotter's toolbar buttons.

    Parameters
    ----------
    plotter : SignalPlotter
        Plotter widget.
    object_name : {"signalExportButton", "signalPinButton"}
        Qt object name of the button.

    Returns
    -------
    QToolButton
        The toolbar button.
    """
    return plotter.findChild(QToolButton, object_name)


def _add_scan(viewer, data, name):
    """Add a VoxelData array to the viewer as an image layer on a unit grid.

    Parameters
    ----------
    viewer : napari.components.ViewerModel
        Viewer to add the layer to.
    data : xarray.DataArray
        VoxelData array with unit spacing and zero origin, so that world and data
        coordinates coincide.
    name : str
        Layer name.

    Returns
    -------
    napari.layers.Image
        The new layer, carrying `data` as its xarray metadata.
    """
    return viewer.add_image(data.values, name=name, metadata={"xarray": data})


@pytest.fixture
def viewer():
    """Viewer model; the plotter only talks to the model, so no window is needed."""
    return ViewerModel()


@pytest.fixture
def plotter(qtbot, viewer, signals_store):
    """Signal plotter sharing `signals_store`, in its default mouse mode."""
    widget = SignalPlotter(viewer, store=signals_store)
    qtbot.addWidget(widget)
    return widget


@pytest.fixture
def hover(qtbot, viewer):
    """Return a function moving the mouse over the canvas at a world position."""

    def _hover(position, *, shift: bool = True) -> None:
        viewer.cursor.position = tuple(position)
        for callback in list(viewer.mouse_move_callbacks):
            callback(viewer, _MouseMoveEvent(shift))
        # Mouse updates are throttled to 60 Hz: let a deferred one run.
        qtbot.wait(30)

    return _hover


@pytest.fixture
def export_rows(plotter, monkeypatch, tmp_path):
    """Return a function clicking Export and returning the written table rows."""

    def _export(delimiter: str = "\t") -> list[list[str]]:
        path = tmp_path / "exported.txt"
        monkeypatch.setattr(
            "confusius._napari._signals._plotter.prompt_delimited_export_path",
            lambda *args, **kwargs: (path, delimiter),
        )
        _get_button(plotter, "signalExportButton").click()
        return [line.split(delimiter) for line in path.read_text().splitlines()]

    return _export


@pytest.fixture
def fusi_layer(viewer, sample_voxeldata_3dt):
    """Layer showing `sample_voxeldata_3dt` with its physical scale and origin."""
    _, [layer] = plot_napari(
        sample_voxeldata_3dt, viewer=viewer, show_colorbar=False, show_scale_bar=False
    )
    return layer


@pytest.fixture
def ramp_scan():
    """(3, 2, 2, 2) scan holding 0..23 on a unit grid, sampled at times 0, 1, 2."""
    return create_voxeldata(
        np.arange(24.0).reshape(3, 2, 2, 2),
        dims=("time", "k", "j", "i"),
        time=np.arange(3.0),
        spacing=(1.0, 1.0, 1.0),
    )


@pytest.fixture
def component_maps():
    """(3, 2, 2, 2) maps holding 0..23 on a unit grid, for components "a"-"c"."""
    return create_voxeldata(
        np.arange(24.0).reshape(3, 2, 2, 2),
        dims=("component", "k", "j", "i"),
        extra_coords={"component": np.array(["a", "b", "c"])},
        spacing=(1.0, 1.0, 1.0),
    )


@pytest.fixture
def live_layer(viewer, ramp_scan):
    """Layer named "live" showing `ramp_scan`; voxel (1, 1, 1) holds 7, 15, 23."""
    return _add_scan(viewer, ramp_scan, "live")


@pytest.fixture
def import_csv(signals_store, tmp_path):
    """Return a function importing CSV text into the signal store."""

    def _import(text: str, name: str = "imported"):
        path = tmp_path / f"{name}.csv"
        path.write_text(text)
        return signals_store.import_file(path)

    return _import


class TestMouseSource:
    """Shift + hover plots the trace of the voxel under the cursor."""

    def test_shift_hover_plots_voxel_trace_against_time(
        self, plotter, hover, fusi_layer, sample_voxeldata_3dt
    ):
        """The trace is the hovered voxel's values, plotted against time."""
        hover(fusi_layer.data_to_world((0, 1, 2, 3)))

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(
            line.get_ydata(), sample_voxeldata_3dt.values[:, 1, 2, 3]
        )
        npt.assert_array_equal(line.get_xdata(), 10.0 + 0.5 * np.arange(10))
        axes = _get_axes(plotter)
        assert axes.get_xlabel() == "Time (s)"
        assert axes.get_ylabel() == "Intensity"
        assert axes.get_title() == "power_doppler — (k=1.0, j=2.0, i=3.0)"
        npt.assert_allclose(axes.get_xlim(), (10.0, 14.5))
        assert _get_button(plotter, "signalExportButton").isEnabled()

    def test_hover_without_shift_plots_nothing(self, plotter, hover, fusi_layer):
        """Moving the mouse without Shift leaves the instructions on screen."""
        hover(fusi_layer.data_to_world((0, 1, 2, 3)), shift=False)

        assert _get_data_lines(plotter) == []
        assert _get_messages(plotter) == [MOUSE_INSTRUCTIONS]

    @pytest.mark.parametrize(
        "add_layer",
        [
            lambda viewer: None,
            lambda viewer: viewer.add_image(np.zeros((4, 6))),
            lambda viewer: viewer.add_image(np.zeros((4, 6, 3), np.uint8), rgb=True),
            lambda viewer: viewer.add_image(np.zeros((10, 4, 6, 8))),
        ],
        ids=["no layer", "2D image", "RGB image", "image without xarray metadata"],
    )
    def test_hover_over_layer_without_signal_plots_nothing(
        self, viewer, plotter, hover, add_layer
    ):
        """Only 3D+ scalar images carrying xarray metadata are signal sources."""
        add_layer(viewer)

        hover((0.0,) * viewer.dims.ndim)

        assert _get_data_lines(plotter) == []
        assert _get_messages(plotter) == [MOUSE_INSTRUCTIONS]

    def test_hover_outside_image_reports_no_data_then_recovers(
        self, plotter, hover, fusi_layer
    ):
        """Leaving the image clears the plot; returning restores the full x range.

        Regression test: the x limits used to stay at Matplotlib's default [0, 1]
        after the cursor left the image and came back.
        """
        inside = fusi_layer.data_to_world((0, 1, 2, 3))
        hover(inside)

        hover(fusi_layer.data_to_world((0, 99, 99, 99)))

        assert _get_data_lines(plotter) == []
        assert _get_messages(plotter) == ["No valid data at cursor position"]
        assert _get_axes(plotter).get_title() == ""
        assert not _get_button(plotter, "signalExportButton").isEnabled()
        assert not _get_button(plotter, "signalPinButton").isEnabled()

        hover(inside)

        assert len(_get_data_lines(plotter)) == 1
        npt.assert_allclose(_get_axes(plotter).get_xlim(), (10.0, 14.5))

    def test_xaxis_dim_selects_the_plotted_dimension(
        self, plotter, hover, fusi_layer, sample_voxeldata_3dt
    ):
        """With `k` as x-axis, the trace runs along `k` at the hovered time."""
        plotter.set_xaxis_dim("k")

        hover(fusi_layer.data_to_world((2, 0, 2, 3)))

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(
            line.get_ydata(), sample_voxeldata_3dt.values[2, :, 2, 3]
        )
        npt.assert_array_equal(line.get_xdata(), np.arange(4))
        assert _get_axes(plotter).get_xlabel() == "K"
        assert _get_axes(plotter).get_title() == (
            "power_doppler — (time=11.0, j=2.0, i=3.0)"
        )

    def test_volume_without_time_is_plotted_along_its_first_dimension(
        self, viewer, plotter, hover, sample_voxeldata_3d
    ):
        """Without a time dimension the x-axis falls back to the first one."""
        _, [layer] = plot_napari(
            sample_voxeldata_3d,
            viewer=viewer,
            show_colorbar=False,
            show_scale_bar=False,
        )

        hover(layer.data_to_world((0, 2, 3)))

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(line.get_ydata(), sample_voxeldata_3d.values[:, 2, 3])
        npt.assert_array_equal(line.get_xdata(), np.arange(4))
        assert _get_axes(plotter).get_xlabel() == "K"

    @pytest.mark.parametrize(
        ("time_attrs", "expected"),
        [
            ({"long_name": "Elapsed time", "units": "s"}, "Elapsed time (s)"),
            ({"long_name": "Frame index"}, "Frame index"),
            ({}, "Time"),
        ],
    )
    def test_xaxis_label_uses_coordinate_long_name_and_units(
        self, viewer, plotter, hover, ramp_scan, time_attrs, expected
    ):
        """The x label is `long_name (units)`, each part falling back gracefully."""
        ramp_scan.coords["time"].attrs = time_attrs
        _add_scan(viewer, ramp_scan, "live")

        hover((0, 1, 1, 1))

        assert _get_axes(plotter).get_xlabel() == expected

    def test_time_dimension_behind_an_uncoordinated_dimension(
        self, viewer, plotter, hover
    ):
        """Time is the default x-axis wherever it sits; a dimension without
        coordinates is plotted against its index and labelled by its name."""
        # Concatenating maps along a new dimension leaves it without coordinates.
        scan = create_voxeldata(
            np.arange(48.0).reshape(2, 3, 2, 2, 2),
            dims=("component", "time", "k", "j", "i"),
            time=np.arange(3.0),
            spacing=(1.0, 1.0, 1.0),
        ).drop_vars("component")
        _add_scan(viewer, scan, "maps")

        hover((1, 0, 1, 1, 1))

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(line.get_ydata(), [31.0, 39.0, 47.0])
        npt.assert_array_equal(line.get_xdata(), [0.0, 1.0, 2.0])
        assert _get_axes(plotter).get_xlabel() == "Time (s)"

        plotter.set_xaxis_dim("component")
        hover((0, 2, 1, 1, 1))

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(line.get_ydata(), [23.0, 47.0])
        npt.assert_array_equal(line.get_xdata(), [0.0, 1.0])
        assert _get_axes(plotter).get_xlabel() == "Component"

    def test_layer_without_xarray_does_not_replace_the_trace_source(
        self, viewer, plotter, hover, fusi_layer, sample_voxeldata_3dt
    ):
        """Selecting a video-like layer keeps the previous scan as trace source.

        Shift-hovering the video is ignored, and a replot (here, switching on
        z-scoring) still draws the previously hovered voxel of the scan.
        """
        hover(fusi_layer.data_to_world((0, 1, 2, 3)))
        video = viewer.add_image(
            np.zeros((20, 4, 6, 8), dtype=np.uint8),
            name="Video: test",
            scale=(1 / 30.0, 1.0, 1.0, 1.0),
            metadata={"fps": 30.0, "time_units": "s"},
        )
        assert viewer.layers.selection.active is video

        hover(fusi_layer.data_to_world((0, 2, 2, 2)))
        plotter.set_zscore(True)

        trace = sample_voxeldata_3dt.values[:, 1, 2, 3]
        (line,) = _get_data_lines(plotter)
        npt.assert_allclose(line.get_ydata(), (trace - trace.mean()) / trace.std())
        assert _get_axes(plotter).get_title().startswith("power_doppler")

    def test_selecting_another_scan_replots_the_cursor_voxel_from_it(
        self, viewer, plotter, hover, qtbot, live_layer, ramp_scan
    ):
        """An active-layer change redraws the trace from the newly active scan."""
        other = _add_scan(viewer, ramp_scan + 100.0, "other")
        viewer.layers.selection.active = live_layer
        hover((0, 1, 1, 1))

        viewer.layers.selection.active = other
        qtbot.wait(30)

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(line.get_ydata(), [107.0, 115.0, 123.0])
        assert line.get_label() == "other"


class TestShiftKeyBinding:
    """Shift is bound to the plotter only while it is in mouse mode."""

    @staticmethod
    def _get_shift_handler(viewer):
        """Return the viewer's handler for a bare Shift press.

        Parameters
        ----------
        viewer : napari.components.ViewerModel
            Viewer whose keymap is read.

        Returns
        -------
        callable or None
            Bound handler, if any.
        """
        return viewer.keymap.get(coerce_keybinding("Shift"))

    def test_shift_press_plots_trace_at_resting_cursor(
        self, viewer, plotter, fusi_layer, sample_voxeldata_3dt
    ):
        """Pressing Shift plots the voxel under a cursor that is not moving."""
        viewer.cursor.position = tuple(fusi_layer.data_to_world((0, 1, 2, 3)))

        self._get_shift_handler(viewer)(viewer)

        (line,) = _get_data_lines(plotter)
        npt.assert_array_equal(
            line.get_ydata(), sample_voxeldata_3dt.values[:, 1, 2, 3]
        )

    def test_binding_is_released_outside_mouse_mode_and_on_close(self, viewer, plotter):
        """Leaving mouse mode gives Shift back to whoever held it before."""

        def other_handler(viewer):
            pass

        plotter.set_source_mode("labels")
        assert self._get_shift_handler(viewer) is None

        # Another plugin claims Shift while the plotter does not use it.
        viewer.bind_key("Shift", other_handler, overwrite=True)
        plotter.set_source_mode("mouse")
        assert self._get_shift_handler(viewer) not in (None, other_handler)

        plotter.set_source_mode("labels")
        assert self._get_shift_handler(viewer) is other_handler

        plotter.set_source_mode("mouse")
        plotter.close()
        assert self._get_shift_handler(viewer) is other_handler


class TestXaxisCursor:
    """The x-axis cursor marks the viewer's current position on the plot."""

    def test_cursor_tracks_world_coordinate_without_snapping(
        self, plotter, hover, qtbot, fusi_layer
    ):
        """On a numeric axis the cursor sits at the exact world coordinate.

        It is neither snapped to the nearest sample (11.0 or 11.5 s here) nor
        clamped to the sampled range, so it stays in sync with the time overlay.
        """
        hover(fusi_layer.data_to_world((0, 1, 2, 3)))
        plotter.set_show_cursor(True)

        for world in (11.2, 99.0):
            plotter.set_xaxis_cursor(world)
            qtbot.waitUntil(lambda world=world: _get_cursor_x(plotter) == world)

        plotter.set_show_cursor(False)
        assert len(_get_axes(plotter).lines) == 1

    def test_cursor_snaps_to_category_on_categorical_axis(
        self, viewer, plotter, hover, qtbot, component_maps
    ):
        """On a string-valued axis the cursor sits on the category it points at."""
        _add_scan(viewer, component_maps, "maps")
        plotter.set_xaxis_dim("component")
        hover((0, 1, 1, 1))
        plotter.set_show_cursor(True)

        plotter.set_xaxis_cursor(1.0)

        qtbot.waitUntil(lambda: _get_cursor_x(plotter) == "b")

    def test_cursor_is_drawn_on_a_stored_only_plot(self, plotter, import_csv):
        """The cursor also shows when only stored signals are plotted."""
        import_csv("time,baseline\n0,1.0\n1,2.0\n2,3.0\n")
        plotter.set_xaxis_cursor(1.5)

        plotter.set_show_cursor(True)

        assert _get_cursor_x(plotter) == pytest.approx(1.5)


class TestExport:
    """The Export button writes the plotted signals as a delimited table."""

    def test_export_writes_live_and_visible_stored_signals(
        self, plotter, hover, export_rows, live_layer, import_csv, signals_store
    ):
        """Live and stored signals share the time column; hidden ones are left out."""
        (imported,) = import_csv("time,external\n0,20\n1,21\n2,22\n")
        hover((0, 1, 1, 1))

        assert export_rows() == [
            ["time", "live", "external"],
            ["0", "7", "20"],
            ["1", "15", "21"],
            ["2", "23", "22"],
        ]

        signals_store.set_signal_visible(imported.id, False)

        assert export_rows() == [
            ["time", "live"],
            ["0", "7"],
            ["1", "15"],
            ["2", "23"],
        ]

    def test_export_writes_category_labels_of_a_string_axis(
        self, viewer, plotter, hover, export_rows, component_maps
    ):
        """On a string-valued x-axis, the first column is that dimension's labels."""
        _add_scan(viewer, component_maps, "maps")
        plotter.set_xaxis_dim("component")
        hover((0, 1, 1, 1))

        assert export_rows() == [
            ["component", "maps"],
            ["a", "7"],
            ["b", "15"],
            ["c", "23"],
        ]

    def test_export_keeps_duplicate_times_of_a_stored_signal(
        self, plotter, export_rows, signals_store, signals_tsv
    ):
        """Rows of a stored signal sampled twice at the same time are all written."""
        signals_store.import_file(signals_tsv)

        assert export_rows() == [
            ["time", "region"],
            ["0", "1"],
            ["0", "2"],
            ["1", "3"],
        ]

    def test_export_aligns_signals_on_time_and_deduplicates_headers(
        self, plotter, export_rows, import_csv
    ):
        """Signals on different time grids are outer-joined; names are made unique."""
        import_csv("time,series\n0,10\n1,11.5\n", name="first")
        import_csv("time,series\n1,20\n2,21\n", name="second")

        assert export_rows(delimiter=",") == [
            ["time", "series", "series_2"],
            ["0", "10", ""],
            ["1", "11.5", "20"],
            ["2", "", "21"],
        ]


class TestStoredSignals:
    """Stored (imported or pinned) signals are overlaid on the plot."""

    def test_stored_signal_is_drawn_with_its_color_and_a_legend(
        self, plotter, import_csv, signals_store
    ):
        """A lone stored signal is identified by its color and a legend entry."""
        (imported,) = import_csv("time,external\n0,20\n1,21\n2,22\n")

        signals_store.set_signal_color(imported.id, "#123456")

        (line,) = _get_data_lines(plotter)
        assert line.get_label() == "external"
        assert line.get_color() == "#123456"
        npt.assert_array_equal(line.get_ydata(), [20.0, 21.0, 22.0])
        legend = _get_axes(plotter).get_legend()
        assert [text.get_text() for text in legend.get_texts()] == ["external"]

    def test_pinned_signal_stays_visible_while_its_live_origin_is_active(
        self, plotter, signals_store
    ):
        """A pinned signal is drawn even though its live origin is registered.

        Regression test: pinned signals used to be hidden while their live origin
        was active, which made pinning look like it had no effect.
        """
        signals_store.pin_signal(
            origin="label-3",
            name="Label 3 (pinned)",
            x=np.array([0.0, 1.0]),
            y=np.array([1.0, 2.0]),
            color="#123456",
            source_label="Pinned from labels",
        )
        signals_store.register_live_signals(
            [
                LiveSignal(
                    id="label-3",
                    name="Label 3",
                    color="#123456",
                    visible=True,
                    source_type="label",
                    source_id=3,
                )
            ]
        )

        (line,) = _get_data_lines(plotter)
        assert line.get_label() == "Label 3 (pinned)"
        npt.assert_array_equal(line.get_ydata(), [1.0, 2.0])

    def test_x_limits_span_all_visible_signals(
        self, plotter, hover, live_layer, import_csv, signals_store
    ):
        """The automatic x range follows signals as they are added and hidden."""
        hover((0, 1, 1, 1))
        npt.assert_allclose(_get_axes(plotter).get_xlim(), (0.0, 2.0))

        (imported,) = import_csv("time,external\n-2,20\n0,21\n4,22\n")
        npt.assert_allclose(_get_axes(plotter).get_xlim(), (-2.0, 4.0))

        hover((0, 0, 1, 1))
        npt.assert_allclose(_get_axes(plotter).get_xlim(), (-2.0, 4.0))

        signals_store.set_signal_visible(imported.id, False)
        npt.assert_allclose(_get_axes(plotter).get_xlim(), (0.0, 2.0))

    def test_user_zoom_is_retained_across_mouse_moves(
        self, plotter, hover, live_layer, import_csv
    ):
        """Hovering another voxel keeps the x range the user zoomed to."""
        import_csv("time,external\n-2,20\n0,21\n4,22\n")
        hover((0, 1, 1, 1))

        _get_axes(plotter).set_xlim((-1.0, 1.0))
        hover((0, 0, 1, 1))

        npt.assert_allclose(_get_axes(plotter).get_xlim(), (-1.0, 1.0))
        npt.assert_array_equal(
            _get_data_lines(plotter)[0].get_ydata(), [3.0, 11.0, 19.0]
        )

    @pytest.mark.parametrize(
        ("values", "expected"),
        [
            # Zero variance: centered only, instead of a division by zero.
            (["5.0", "5.0", "5.0"], [0.0, 0.0, 0.0]),
            # Missing samples are ignored by the statistics and stay missing: the
            # remaining 1, 3, 5 have mean 3 and variance 8/3.
            (
                ["1.0", "", "3.0", "", "5.0"],
                [-np.sqrt(1.5), np.nan, 0.0, np.nan, np.sqrt(1.5)],
            ),
        ],
        ids=["constant", "partially missing"],
    )
    def test_zscore_handles_degenerate_stored_signals(
        self, plotter, import_csv, values, expected
    ):
        """Z-scoring neither divides by zero nor lets missing values spread."""
        rows = "".join(f"{time},{value}\n" for time, value in enumerate(values))
        import_csv("time,signal\n" + rows)

        plotter.set_zscore(True)

        (line,) = _get_data_lines(plotter)
        npt.assert_allclose(line.get_ydata(), expected)
        assert _get_axes(plotter).get_ylabel() == "Z-score"

    def test_closed_plotter_no_longer_follows_the_store(self, plotter, import_csv):
        """Closing the plotter disconnects it from store updates."""
        import_csv("time,a\n0,1\n1,2\n", name="first")
        plotter.close()

        import_csv("time,b\n0,10\n1,20\n", name="second")

        assert [line.get_label() for line in _get_data_lines(plotter)] == ["a"]


class TestPinning:
    """The Pin button snapshots the live signals into the store."""

    def test_pin_stores_raw_cursor_trace_even_when_zscored(
        self, plotter, hover, live_layer, signals_store
    ):
        """Pinning keeps the raw values, not the z-scored ones on display."""
        pin_button = _get_button(plotter, "signalPinButton")
        assert not pin_button.isEnabled()
        plotter.set_zscore(True)
        hover((0, 1, 1, 1))

        pin_button.click()

        (pinned,) = signals_store.stored_signals()
        npt.assert_array_equal(pinned.y, [7.0, 15.0, 23.0])
        npt.assert_array_equal(pinned.x, [0.0, 1.0, 2.0])
        assert pinned.name == "live (pinned)"
        assert pinned.pin_origin == "mouse-1-1-1"

    def test_labels_mode_plots_and_pins_the_mean_trace_of_each_label(
        self,
        viewer,
        plotter,
        hover,
        qtbot,
        fusi_layer,
        sample_voxeldata_3dt,
        signals_store,
    ):
        """Each label yields the mean trace over its voxels, which Pin stores.

        Selecting a layer while in labels mode does not bring the mouse trace back.
        """
        hover(fusi_layer.data_to_world((0, 1, 2, 3)))
        label_map = np.zeros((4, 6, 8), dtype=np.int32)
        label_map[0, :2, :3] = 1
        label_map[2:, 4, 5:] = 2
        labels = viewer.add_labels(label_map, name="regions")
        plotter.set_ref_layers([fusi_layer])
        plotter.set_labels_layer(labels)

        plotter.set_source_mode("labels")

        values = sample_voxeldata_3dt.values
        expected = {
            "Label 1": values[:, label_map == 1].mean(axis=1),
            "Label 2": values[:, label_map == 2].mean(axis=1),
        }
        lines = _get_data_lines(plotter)
        assert [line.get_label() for line in lines] == list(expected)
        for line in lines:
            npt.assert_allclose(line.get_ydata(), expected[line.get_label()])
            npt.assert_array_equal(line.get_xdata(), 10.0 + 0.5 * np.arange(10))
        assert _get_axes(plotter).get_title() == "power_doppler — regions"

        viewer.layers.selection.active = fusi_layer
        qtbot.wait(30)

        assert [line.get_label() for line in _get_data_lines(plotter)] == list(expected)

        _get_button(plotter, "signalPinButton").click()

        pinned = {
            signal.pin_origin: signal for signal in signals_store.stored_signals()
        }
        assert set(pinned) == {"label-1", "label-2"}
        npt.assert_allclose(pinned["label-1"].y, expected["Label 1"])
        npt.assert_allclose(pinned["label-2"].y, expected["Label 2"])


class TestPointsSource:
    """Points mode plots one trace per point and keeps colors in sync."""

    @pytest.fixture
    def points(self, viewer, plotter, sample_voxeldata_3dt):
        """Two points over a plain 4D image, selected as the plotter's source."""
        image = viewer.add_image(sample_voxeldata_3dt.values, name="scan")
        points = viewer.add_points(np.array([[1, 2, 3], [2, 3, 4]]), ndim=3)
        plotter.set_ref_layers([image])
        plotter.set_points_layer(points)
        plotter.set_source_mode("points")
        return points

    def test_points_mode_plots_the_trace_under_each_point(
        self, plotter, points, sample_voxeldata_3dt
    ):
        """Each point yields the trace of the voxel it sits on, against the index."""
        values = sample_voxeldata_3dt.values
        first, second = _get_data_lines(plotter)
        assert (first.get_label(), second.get_label()) == ("Point 0", "Point 1")
        npt.assert_array_equal(first.get_ydata(), values[:, 1, 2, 3])
        npt.assert_array_equal(second.get_ydata(), values[:, 2, 3, 4])
        npt.assert_array_equal(first.get_xdata(), np.arange(10))
        # The image carries no xarray metadata, hence no coordinate to label.
        assert _get_axes(plotter).get_xlabel() == "Index"

    def test_store_color_reaches_layer_and_selected_point_swatch(
        self, points, signals_store
    ):
        """Recoloring a point's signal recolors the point and its swatch."""
        points.selected_data = {0}

        signals_store.set_live_signal_color("point-0", "#123456")

        npt.assert_allclose(
            points.face_color[0], [0x12 / 255, 0x34 / 255, 0x56 / 255, 1]
        )
        npt.assert_allclose(points.face_color[1], [1, 1, 1, 1])
        assert points.current_face_color.startswith("#123456")

    def test_controls_swatch_color_reaches_store(self, points, signals_store):
        """Recoloring a point from the layer controls recolors its signal."""
        points.selected_data = {1}

        # The layer controls swatch sets `current_face_color`, not `face_color`.
        points.current_face_color = "#123456"

        assert signals_store.get_live_signal("point-1").color == "#123456"
        assert signals_store.get_live_signal("point-0").color == "#ffffff"
