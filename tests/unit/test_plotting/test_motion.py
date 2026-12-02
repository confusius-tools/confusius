"""Unit tests for motion diagnostics plotting."""

import numpy as np
import numpy.testing as npt
import pandas as pd
import pytest

from confusius.plotting import plot_motion_diagnostics


class TestPlotMotionDiagnostics:
    """Tests for `plot_motion_diagnostics`."""

    def test_rejects_dataframe_without_supported_columns(self):
        """A motion table needs at least one supported diagnostics column."""
        motion_df = pd.DataFrame(index=pd.Index([0, 1], name="frame"))

        with pytest.raises(ValueError, match="supported diagnostics columns"):
            plot_motion_diagnostics(motion_df)

    def test_optimizer_iterations_only_uses_single_axis(self, matplotlib_pyplot):
        """Optimizer-only tables still produce a single panel without twinned axes."""
        motion_df = pd.DataFrame(
            {"n_iterations": [10, 12]},
            index=pd.Index([0, 1], name="frame"),
        )

        fig, axes = plot_motion_diagnostics(motion_df)

        assert len(axes) == 1
        assert axes[0].get_ylabel() == "Iterations"
        assert fig.axes == [axes[0]]
        [line] = axes[0].lines
        npt.assert_array_equal(line.get_xdata(), [0, 1])
        npt.assert_array_equal(line.get_ydata(), [10, 12])

    def test_effective_2d_motion_dataframe_plots_every_column(self, matplotlib_pyplot):
        """A 2D motion table draws each column against time, rotations in degrees."""
        motion_df = pd.DataFrame(
            {
                "rotation": [0.0, np.pi / 2],
                "trans_x": [0.0, 1.0],
                "trans_y": [0.0, 2.0],
                "mean_fd": [0.5, 0.0],
                "max_fd": [1.0, 0.0],
                "final_metric_value": [-1.0, -0.9],
                "n_iterations": [10, 12],
            },
            index=pd.Index([0.0, 0.5], name="time"),
        )

        fig, axes = plot_motion_diagnostics(motion_df)

        # The iteration counts share the optimizer panel through a twinned axis.
        assert len(axes) == 4
        [iterations_ax] = [ax for ax in fig.axes if ax not in axes]
        expected_lines = [
            (axes[0], "Rotation (deg)", [[0.0, 90.0]]),
            (axes[1], "Translation (mm)", [[0.0, 1.0], [0.0, 2.0]]),
            (axes[2], "Displacement (mm)", [[0.5, 0.0], [1.0, 0.0]]),
            (axes[3], "Final metric", [[-1.0, -0.9]]),
            (iterations_ax, "Iterations", [[10, 12]]),
        ]
        for ax, ylabel, expected in expected_lines:
            assert ax.get_ylabel() == ylabel
            npt.assert_allclose([line.get_ydata() for line in ax.lines], expected)
            for line in ax.lines:
                npt.assert_array_equal(line.get_xdata(), [0.0, 0.5])
        assert [line.get_label() for line in axes[1].lines] == ["x", "y"]
        assert [line.get_label() for line in axes[2].lines] == ["Mean FD", "Max FD"]
        assert axes[-1].get_xlabel() == "Time (s)"

    def test_true_3d_motion_dataframe_labels_each_axis_component(
        self, matplotlib_pyplot
    ):
        """A 3D motion table draws one labelled line per rotation and translation axis."""
        motion_df = pd.DataFrame(
            {
                "rot_x": [0.0, np.pi / 6],
                "rot_y": [0.0, np.pi / 3],
                "rot_z": [0.0, np.pi / 2],
                "trans_x": [0.0, 1.0],
                "trans_y": [0.0, 2.0],
                "trans_z": [0.0, 3.0],
                "mean_fd": [0.5, 0.0],
                "max_fd": [1.0, 0.0],
                "rms_fd": [0.7, 0.0],
            },
            index=pd.Index([0, 1], name="frame"),
        )

        fig, axes = plot_motion_diagnostics(motion_df)

        assert len(axes) == 3
        assert fig.axes == list(axes)
        assert [line.get_label() for line in axes[0].lines] == ["x", "y", "z"]
        npt.assert_allclose(
            [line.get_ydata() for line in axes[0].lines],
            [[0.0, 30.0], [0.0, 60.0], [0.0, 90.0]],
        )
        assert [line.get_label() for line in axes[1].lines] == ["x", "y", "z"]
        npt.assert_allclose(
            [line.get_ydata() for line in axes[1].lines],
            [[0.0, 1.0], [0.0, 2.0], [0.0, 3.0]],
        )
        assert [line.get_label() for line in axes[2].lines] == [
            "Mean FD",
            "Max FD",
            "RMS FD",
        ]
        assert axes[-1].get_xlabel() == "Frame"
