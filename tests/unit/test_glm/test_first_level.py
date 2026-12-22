"""Tests for confusius.glm.first_level."""

from typing import Literal

import numpy as np
import numpy.typing as npt
import pandas as pd
import pytest
import xarray as xr
from nilearn.glm.contrasts import compute_contrast as nilearn_compute_contrast
from nilearn.glm.contrasts import compute_fixed_effect_contrast
from nilearn.glm.regression import ARModel as NilearnARModel
from nilearn.glm.regression import OLSModel as NilearnOLSModel
from nilearn.glm.regression import RegressionResults as NilearnRegressionResults
from numpy.testing import assert_allclose
from scipy.linalg import solve_toeplitz

from confusius.glm import FirstLevelModel, make_first_level_design_matrix
from confusius.spatial import smooth_volume

OutputType = Literal["zscore", "statistic", "pvalue", "effect", "variance"]
"""Statistical map names accepted by `compute_contrast`."""


def _fit_with_nilearn(
    signals: npt.NDArray[np.floating], design: npt.NDArray[np.floating], ar_order: int
) -> tuple[npt.NDArray[np.int_], dict[int, NilearnRegressionResults]]:
    """Fit every voxel separately with nilearn's regression models.

    `nilearn.glm.first_level.run_glm` is not used for AR models: it estimates the
    autocovariance with the unbiased `1 / (n - lag)` normalization and then bins the
    coefficients, while ConfUSIus uses the biased Yule-Walker estimate without
    binning. The AR coefficients are therefore estimated here with a naive per-voxel
    Yule-Walker solve, and only the whitened fit is delegated to nilearn.

    Parameters
    ----------
    signals : (n_volumes, n_voxels) numpy.ndarray
        Voxel time series.
    design : (n_volumes, n_regressors) numpy.ndarray
        Design matrix.
    ar_order : int
        AR order of the noise model; `0` fits plain OLS.

    Returns
    -------
    labels : (n_voxels,) numpy.ndarray
        Voxel indices, used as nilearn result labels.
    results : dict[int, nilearn.glm.regression.RegressionResults]
        One-voxel nilearn results, keyed by voxel index.
    """
    n_volumes, n_voxels = signals.shape
    residuals = signals - design @ np.linalg.lstsq(design, signals, rcond=None)[0]
    residuals -= residuals.mean(axis=0)
    results = {}
    for voxel in range(n_voxels):
        if ar_order == 0:
            model = NilearnOLSModel(design)
        else:
            series = residuals[:, voxel]
            autocovariance = np.array(
                [
                    series[: n_volumes - lag] @ series[lag:] / n_volumes
                    for lag in range(ar_order + 1)
                ]
            )
            rho = solve_toeplitz(autocovariance[:-1], autocovariance[1:])
            model = NilearnARModel(design, rho)
        results[voxel] = model.fit(signals[:, [voxel]])
    return np.arange(n_voxels), results


def _gather_nilearn_results(
    results: dict[int, NilearnRegressionResults], attribute: str
) -> npt.NDArray[np.floating]:
    """Concatenate an attribute of one-voxel nilearn results along the voxel axis.

    Parameters
    ----------
    results : dict[int, nilearn.glm.regression.RegressionResults]
        One-voxel results, keyed by voxel index in voxel order.
    attribute : str
        Name of the per-voxel result attribute, whose last axis is the voxel axis.

    Returns
    -------
    numpy.ndarray
        Attribute values of all voxels.
    """
    return np.concatenate(
        [np.asarray(getattr(result, attribute)) for result in results.values()],
        axis=-1,
    )


# -----------------------------------------------------------------------------
# FirstLevelModel: fitting
# -----------------------------------------------------------------------------


class TestFirstLevelModelFit:
    """Tests for FirstLevelModel.fit."""

    def test_fit_with_prebuilt_design_matrix_uses_it(
        self, fusi_data, frame_times, events
    ):
        """A pre-built design matrix is used as-is rather than rebuilt."""
        dm = make_first_level_design_matrix(frame_times, events=events)
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, design_matrices=dm)
        # Auto-built design must match the user-supplied one column-for-column.
        pd.testing.assert_frame_equal(model.design_matrices_[0], dm)

    @pytest.mark.parametrize("show_progress", [True, False])
    def test_show_progress_controls_progress_bar(
        self, fusi_data, events, capsys, show_progress
    ):
        """The progress bar is written only when `show_progress` is set."""
        model = FirstLevelModel(noise_model="ols", show_progress=show_progress)
        model.fit(fusi_data, events=events)

        assert ("Fitting runs" in capsys.readouterr().out) is show_progress

    def test_fit_2d_spatial_matches_nilearn(self, fusi_data_2d, events):
        """A `(time, j, i)` array gains a singleton `k` and keeps nilearn's z-scores."""
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data_2d, events=events)
        design = model.design_matrices_[0]
        z_map = model.compute_contrast("A - B")

        labels, results = _fit_with_nilearn(
            fusi_data_2d.values.reshape(fusi_data_2d.sizes["time"], -1),
            design.to_numpy(),
            ar_order=0,
        )
        contrast = (design.columns == "A").astype(float) - (design.columns == "B")
        expected = nilearn_compute_contrast(labels, results, contrast, "t").z_score()

        assert z_map.dims == ("k", "j", "i")
        assert_allclose(z_map.values, expected.reshape(1, 5, 6), rtol=1e-10)

    def test_minimize_memory_strips_diagnostic_fields(self, fusi_data, events):
        """minimize_memory=True drops Y/whitened_Y/whitened_residuals/model post-fit.

        Contrast-relevant fields are kept (see
        `test_perfectly_fitted_voxels_keep_finite_statistics` for the contrast maps);
        diagnostic accessors raise.
        """
        model = FirstLevelModel(noise_model="ols", minimize_memory=True)
        model.fit(fusi_data, events=events)
        results = model.results_[0]
        assert results.Y is None
        assert results.whitened_Y is None
        assert results.whitened_residuals is None
        assert results.model is None
        # Diagnostic accessors raise an informative error.
        with pytest.raises(RuntimeError, match="minimize_memory"):
            _ = results.residuals
        with pytest.raises(RuntimeError, match="minimize_memory"):
            _ = results.predicted
        with pytest.raises(RuntimeError, match="minimize_memory"):
            _ = results.sse

    @pytest.mark.parametrize(("noise_model", "ar_order"), [("ols", 0), ("ar1", 1)])
    def test_regression_results_match_nilearn(
        self, fusi_data, events, noise_model, ar_order
    ):
        """With minimize_memory=False, every fitted quantity matches nilearn's fit."""
        model = FirstLevelModel(noise_model=noise_model, minimize_memory=False)
        model.fit(fusi_data, events=events)
        results = model.results_[0]
        design = model.design_matrices_[0].to_numpy()
        signals = fusi_data.values.reshape(fusi_data.sizes["time"], -1)
        _, expected = _fit_with_nilearn(signals, design, ar_order)

        assert results.df_model == design.shape[1]
        assert results.df_residuals == fusi_data.sizes["time"] - design.shape[1]
        # nilearn predicts with the whitened design; ConfUSIus predicts in signal
        # space, so predictions and residuals are rebuilt from nilearn's parameters.
        predicted = design @ _gather_nilearn_results(expected, "theta")
        assert_allclose(results.predicted, predicted, rtol=1e-10, atol=1e-12)
        assert_allclose(results.residuals, signals - predicted, rtol=1e-10, atol=1e-12)
        for name, nilearn_name in [
            ("theta", "theta"),
            ("whitened_residuals", "whitened_residuals"),
            ("dispersion", "dispersion"),
            ("sse", "SSE"),
            ("mse", "MSE"),
        ]:
            assert_allclose(
                getattr(results, name),
                _gather_nilearn_results(expected, nilearn_name),
                rtol=1e-10,
                atol=1e-12,
                err_msg=name,
            )

    @pytest.mark.parametrize("noise_model", ["ols", "ar1"])
    def test_perfectly_fitted_voxels_keep_finite_statistics(
        self, fusi_data, frame_times, events, rng, noise_model
    ):
        """Voxels the design explains exactly must not poison the statistics.

        Resampling a recording onto an atlas grid leaves large constant-in-time
        regions outside the recorded field of view, which the design's constant
        regressor explains completely. Their residual sum of squares is zero to
        within rounding, so recovering it as a difference of two large quantities
        instead of by summing the residuals returns a small negative number whose
        sign is pure rounding, and the negative dispersion turns every downstream map
        into NaN. Half the voxels here are exact linear combinations of the design,
        scaled up so the cancellation is far larger than the true residual. One voxel
        is left at zero, as an atlas grid leaves it outside the recorded field of
        view, giving the exactly-zero residual variance that a reciprocal has to
        survive without warning.
        """
        design_matrix = make_first_level_design_matrix(frame_times, events=events)
        design = design_matrix.to_numpy()

        fusi_data = fusi_data.copy()
        flat = fusi_data.values.reshape(len(frame_times), -1)
        n_exact = flat.shape[1] // 2
        flat[:, :n_exact] = design @ (
            rng.standard_normal((design.shape[1], n_exact)) * 50.0
        )
        flat[:, 0] = 0.0

        maps = {}
        for minimize_memory in (True, False):
            model = FirstLevelModel(
                noise_model=noise_model,
                minimize_memory=minimize_memory,
                show_progress=False,
            )
            model.fit(fusi_data, design_matrices=design_matrix)
            maps[minimize_memory] = {
                output_type: model.compute_contrast(
                    "A - B", output_type=output_type
                ).values
                for output_type in ("effect", "variance", "zscore")
            }

        for output_type, expected in maps[False].items():
            assert np.all(np.isfinite(maps[True][output_type])), output_type
            assert_allclose(maps[True][output_type], expected, rtol=1e-9)

    def test_fit_with_confounds(self, fusi_data, events, rng):
        confounds = pd.DataFrame(
            {
                "time": fusi_data.coords["time"].values,
                "motion_x": rng.standard_normal(200),
                "motion_y": rng.standard_normal(200),
            }
        )
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, events=events, confounds=confounds)
        dm = model.design_matrices_[0]
        assert "motion_x" in dm.columns
        assert "motion_y" in dm.columns
        assert_allclose(dm["motion_x"].to_numpy(), confounds["motion_x"].to_numpy())
        assert_allclose(dm["motion_y"].to_numpy(), confounds["motion_y"].to_numpy())

    def test_fit_with_dataarray_confounds(self, fusi_data, events, rng):
        """DataArray confounds match the DataFrame path and are checked against time."""
        values = rng.standard_normal((200, 2))
        names = ["motion_x", "motion_y"]
        frame = pd.DataFrame(values, columns=names)
        frame.insert(0, "time", fusi_data.coords["time"].values)
        confounds = xr.DataArray(
            values,
            dims=["time", "confound"],
            coords={"time": fusi_data.coords["time"], "confound": names},
        )
        expected = FirstLevelModel(noise_model="ols").fit(
            fusi_data, events=events, confounds=frame
        )
        model = FirstLevelModel(noise_model="ols").fit(
            fusi_data, events=events, confounds=confounds
        )
        pd.testing.assert_frame_equal(
            model.design_matrices_[0], expected.design_matrices_[0]
        )

        misaligned = confounds.assign_coords(time=confounds.coords["time"] + 1.0)
        with pytest.raises(ValueError, match="time coordinates do not match"):
            FirstLevelModel(noise_model="ols").fit(
                fusi_data, events=events, confounds=misaligned
            )

    def test_fit_with_1d_dataarray_confounds(self, fusi_data, events, rng):
        """A `(time,)` DataArray becomes one confound column named like NumPy input."""
        values = rng.standard_normal(200)
        confounds = xr.DataArray(
            values, dims=["time"], coords={"time": fusi_data.coords["time"]}
        )
        model = FirstLevelModel(noise_model="ols").fit(
            fusi_data, events=events, confounds=confounds
        )
        assert_allclose(model.design_matrices_[0]["confound_0"].to_numpy(), values)

    def test_fit_rejects_3d_dataarray_confounds(self, fusi_data, events, rng):
        """DataArray confounds must be 1D or 2D."""
        confounds = xr.DataArray(
            rng.standard_normal((200, 2, 2)),
            dims=["time", "a", "b"],
            coords={"time": fusi_data.coords["time"]},
        )
        with pytest.raises(ValueError, match="confounds must be 1D or 2D"):
            FirstLevelModel(noise_model="ols").fit(
                fusi_data, events=events, confounds=confounds
            )

    def test_sklearn_is_fitted(self, fusi_data, events):
        model = FirstLevelModel(noise_model="ols")
        assert not model.__sklearn_is_fitted__()
        model.fit(fusi_data, events=events)
        assert model.__sklearn_is_fitted__()

    def test_fit_preserves_spatial_coords(self, fusi_data, events):
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, events=events)
        z_map = model.compute_contrast("A")
        assert_allclose(z_map.coords["z"].values, fusi_data.coords["z"].values)
        assert_allclose(z_map.coords["y"].values, fusi_data.coords["y"].values)
        assert_allclose(z_map.coords["x"].values, fusi_data.coords["x"].values)

    @pytest.mark.parametrize(
        ("contrast", "stat_type", "output_type"),
        [
            ("A", "t", "zscore"),
            (np.eye(2), "F", "effect"),
        ],
        ids=["t-zscore", "F-effect"],
    )
    def test_masked_fit_matches_unmasked_inside_and_is_zero_outside(
        self, fusi_data, events, contrast, stat_type, output_type
    ):
        """Masked maps keep the full geometry, including F effects' `contrast_dim`.

        OLS fits voxels independently, so masked voxels match the unmasked fit.
        """
        mask = xr.zeros_like(fusi_data.isel(time=0, drop=True), dtype=bool)
        mask.values[:, 0, :] = True
        mask.values[1, 1, 2] = True

        maps = []
        for model_mask in (mask, None):
            model = FirstLevelModel(noise_model="ols", mask=model_mask)
            model.fit(fusi_data, events=events)
            maps.append(
                model.compute_contrast(
                    contrast, stat_type=stat_type, output_type=output_type
                )
            )
        masked, unmasked = maps

        assert masked.dims == unmasked.dims
        assert_allclose(
            masked.where(mask).values, unmasked.where(mask).values, rtol=1e-12
        )
        np.testing.assert_array_equal(masked.where(~mask, 0.0).values, 0.0)

    def test_fit_with_mask_without_transforms_keeps_data_transforms(
        self, fusi_data, events
    ):
        """Contrast maps keep the data's space transforms when the mask carries none."""
        frame = np.eye(4)
        frame[:3, 3] = [1.0, 2.0, 3.0]
        data = fusi_data.vd.assign_transforms(brain=frame)
        mask = xr.ones_like(fusi_data.isel(time=0, drop=True), dtype=bool)
        assert mask.vd.transforms == {}

        model = FirstLevelModel(noise_model="ols", mask=mask)
        model.fit(data, events=events)
        z_map = model.compute_contrast("A")

        assert list(z_map.vd.transforms) == ["brain"]
        assert_allclose(z_map.vd.transforms["brain"], frame)

    def test_fit_runs_with_different_transforms_raises(self, fusi_data, events):
        """Runs registered separately can't share one set of contrast maps."""
        frame = np.eye(4)
        frame[:3, 3] = [1.0, 2.0, 3.0]
        runs = [
            fusi_data.vd.assign_transforms(brain=np.eye(4)),
            fusi_data.vd.assign_transforms(brain=frame),
        ]

        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match=r"runs have different space transforms"):
            model.fit(runs, events=[events, events])

    def test_intersect_attrs_propagated_across_runs(self, fusi_data, events):
        """Attributes equal across all runs propagate to the contrast map."""
        run_a = fusi_data.copy()
        run_a.attrs.update({"subject_id": "s01", "task": "stim", "session": 1})
        run_b = fusi_data.copy()
        run_b.attrs.update({"subject_id": "s01", "task": "stim", "session": 2})
        model = FirstLevelModel(noise_model="ols")
        model.fit([run_a, run_b], events=[events, events])
        z_map = model.compute_contrast("A")
        assert z_map.attrs["subject_id"] == "s01"
        assert z_map.attrs["task"] == "stim"
        # Conflicting key dropped.
        assert "session" not in z_map.attrs
        # Output-specific attrs still set.
        assert z_map.attrs["long_name"] == "zscore"
        assert z_map.attrs["cmap"] == "berlin"

    def test_smoothing_fwhm_matches_presmoothed_input(self, fusi_data, events):
        """smoothing_fwhm=f equals fitting on smooth_volume(data, f) and changes
        the result relative to no smoothing."""
        smoothed = FirstLevelModel(noise_model="ols", smoothing_fwhm=0.2)
        smoothed.fit(fusi_data, events=events)
        reference = FirstLevelModel(noise_model="ols")
        reference.fit(smooth_volume(fusi_data, 0.2), events=events)
        unsmoothed = FirstLevelModel(noise_model="ols")
        unsmoothed.fit(fusi_data, events=events)

        smoothed_map = smoothed.compute_contrast("A - B").values
        assert_allclose(smoothed_map, reference.compute_contrast("A - B").values)
        # Guard against a silent no-op: smoothing must change the contrast map.
        assert not np.allclose(
            smoothed_map, unsmoothed.compute_contrast("A - B").values
        )


# -----------------------------------------------------------------------------
# FirstLevelModel: contrasts
# -----------------------------------------------------------------------------


class TestFirstLevelModelContrast:
    """Tests for FirstLevelModel.compute_contrast."""

    @pytest.fixture(autouse=True)
    def _fitted_model(self, fusi_data, events):
        self.model = FirstLevelModel(noise_model="ols")
        self.model.fit(fusi_data, events=events)

    def test_invalid_contrast_expression_raises(self):
        """Expressions naming a column absent from the design are rejected."""
        with pytest.raises(ValueError, match="Could not evaluate"):
            self.model.compute_contrast("A - missing")

    def test_single_row_matrix_t_contrast_matches_vector(self):
        """A `(1, n_regressors)` t-contrast gives the same map as the 1D vector."""
        vector = np.array([1.0, -1.0])
        assert_allclose(
            self.model.compute_contrast(vector[np.newaxis, :]).values,
            self.model.compute_contrast(vector).values,
            rtol=1e-12,
        )

    def test_multi_row_t_contrast_raises(self):
        """A t-contrast must have a single row."""
        with pytest.raises(ValueError, match="single row"):
            self.model.compute_contrast(np.eye(2), stat_type="t")

    def test_short_contrast_vector_is_zero_padded(self):
        """A 1D contrast shorter than the design is zero-padded; the result
        must equal the manually-padded contrast, not just match in shape."""
        dm = self.model.design_matrices_[0]
        # The two condition columns happen to be A then B at indices 0, 1.
        short = np.array([1.0, -1.0])
        padded = np.zeros(len(dm.columns))
        padded[: short.size] = short

        z_short = self.model.compute_contrast(short).values
        z_padded = self.model.compute_contrast(padded).values

        assert_allclose(z_short, z_padded, rtol=1e-12, atol=1e-12)

    def test_invalid_output_type_raises(self):
        with pytest.raises(ValueError, match="output_type"):
            self.model.compute_contrast("A", output_type="invalid")  # ty: ignore[invalid-argument-type]


@pytest.mark.parametrize(
    ("expression", "columns", "expected"),
    [
        ("stim_A", ["stim_A", "stim_B", "constant"], [1.0, 0.0, 0.0]),
        ("stim_A - stim_B", ["stim_A", "stim_B", "constant"], [1.0, -1.0, 0.0]),
        ("stim_A + stim_B", ["stim_A", "stim_B", "constant"], [1.0, 1.0, 0.0]),
        # Mixed weighting and grouping (mirrors nilearn's parametrized case).
        (
            "face / 10 + (window - face) * 2 - house",
            ["a", "face", "xy_z", "house", "window"],
            [0.0, -1.9, 0.0, -1.0, 2.0],
        ),
        ("column_1", ["column_1"], [1.0]),
    ],
)
def test_contrast_expression_matches_numeric_vector(
    fusi_data, rng, expression, columns, expected
):
    """An expression over design columns gives the effect of its numeric vector.

    The effect is linear in the contrast, and the random design makes the fitted
    parameters full rank, so equal effect maps imply equal contrast vectors.
    """
    design = pd.DataFrame(
        rng.standard_normal((fusi_data.sizes["time"], len(columns))), columns=columns
    )
    model = FirstLevelModel(noise_model="ols").fit(fusi_data, design_matrices=design)

    assert_allclose(
        model.compute_contrast(expression, output_type="effect").values,
        model.compute_contrast(np.array(expected), output_type="effect").values,
        rtol=1e-12,
        atol=1e-15,
    )


class TestFirstLevelModelContrastMultiRun:
    """Test fixed-effects contrast combination across runs."""

    def test_multi_run_contrast_matches_nilearn_fixed_effects(
        self, rng, fusi_data, events
    ):
        """Multi-run maps match nilearn's fixed-effects contrast.

        The effect is the average of the runs, not their sum: subjects with more runs
        would otherwise contribute proportionally larger effect and variance maps to
        second-level inputs.
        """
        runs = [fusi_data, fusi_data.copy(data=rng.standard_normal(fusi_data.shape))]
        model = FirstLevelModel(noise_model="ols")
        model.fit(runs, events=[events, events])
        design = model.design_matrices_[0]
        contrast = (design.columns == "A").astype(float) - (design.columns == "B")

        fits = [
            _fit_with_nilearn(
                run.values.reshape(run.sizes["time"], -1),
                design.to_numpy(),
                ar_order=0,
            )
            for run in runs
        ]
        expected = compute_fixed_effect_contrast(
            [labels for labels, _ in fits],
            [results for _, results in fits],
            [contrast, contrast],
            "t",
        )

        expected_maps: list[tuple[OutputType, npt.ArrayLike]] = [
            ("effect", expected.effect_size()),
            ("variance", expected.effect_variance()),
            ("statistic", expected.stat()),
            ("zscore", expected.z_score()),
        ]
        for output_type, expected_map in expected_maps:
            assert_allclose(
                model.compute_contrast("A - B", output_type=output_type).values,
                np.reshape(expected_map, fusi_data.shape[1:]),
                rtol=1e-10,
                err_msg=output_type,
            )

    def test_multi_run_per_run_confounds_pass_through(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """Per-run confounds passed as a list show up with their values in each
        run's design matrix."""
        data1 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        data2 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        conf1 = pd.DataFrame({"time": frame_times, "motion": rng.standard_normal(200)})
        conf2 = pd.DataFrame({"time": frame_times, "motion": rng.standard_normal(200)})
        model = FirstLevelModel(noise_model="ols")
        model.fit([data1, data2], events=[events, events], confounds=[conf1, conf2])

        assert_allclose(
            model.design_matrices_[0]["motion"].to_numpy(),
            conf1["motion"].to_numpy(),
        )
        assert_allclose(
            model.design_matrices_[1]["motion"].to_numpy(),
            conf2["motion"].to_numpy(),
        )

    def test_multi_run_single_confounds_table_must_match_every_run(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """A single confounds table is applied to every run, so its times must
        match each run, and the error names the offending run."""
        data1 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        data2 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times + 1.0,
        )
        confounds = pd.DataFrame(
            {"time": frame_times, "motion": rng.standard_normal(200)}
        )
        with pytest.raises(
            ValueError, match="Run 1: confounds time coordinates do not match"
        ):
            FirstLevelModel(noise_model="ols").fit(
                [data1, data2], events=[events, events], confounds=confounds
            )


class TestFirstLevelModelFContrast:
    """Test F-contrast path through compute_contrast."""

    @pytest.fixture(autouse=True)
    def _fitted_model(self, fusi_data, events):
        self.model = FirstLevelModel(noise_model="ols")
        self.model.fit(fusi_data, events=events)

    def test_2d_contrast_is_zero_padded(self):
        """A 2D contrast narrower than the design is zero-padded; the result
        must equal the manually-padded contrast, not just match in shape."""
        dm = self.model.design_matrices_[0]
        short = np.array([[1.0, 0.0], [0.0, -1.0]])
        padded = np.zeros((2, len(dm.columns)))
        padded[:, : short.shape[1]] = short

        z_short = self.model.compute_contrast(short, stat_type="F").values
        z_padded = self.model.compute_contrast(padded, stat_type="F").values

        assert_allclose(z_short, z_padded, rtol=1e-12, atol=1e-12)


# -----------------------------------------------------------------------------
# FirstLevelModel: reference check against nilearn
# -----------------------------------------------------------------------------


class TestFirstLevelModelReference:
    """Verify FirstLevelModel against nilearn's GLM."""

    @pytest.mark.parametrize(
        ("noise_model", "ar_order"), [("ols", 0), ("ar1", 1), ("AR2", 2)]
    )
    @pytest.mark.parametrize("stat_type", ["t", "F"])
    def test_contrast_maps_match_nilearn(
        self, fusi_data, events, noise_model, ar_order, stat_type
    ):
        """Effect, variance, statistic, z-score and p-value maps match nilearn.

        The F contrast's rows are not orthogonal in design space: an earlier
        implementation reduced the contrast covariance to the mean of its diagonal,
        which is only correct for orthogonal designs. The noise model name is
        case-insensitive.
        """
        model = FirstLevelModel(noise_model=noise_model)
        model.fit(fusi_data, events=events)
        design = model.design_matrices_[0]
        a = (design.columns == "A").astype(float)
        b = (design.columns == "B").astype(float)
        contrast = a - b if stat_type == "t" else np.stack([a + b, a - b])

        labels, results = _fit_with_nilearn(
            fusi_data.values.reshape(fusi_data.sizes["time"], -1),
            design.to_numpy(),
            ar_order,
        )
        expected = nilearn_compute_contrast(labels, results, contrast, stat_type)
        spatial_shape = fusi_data.shape[1:]

        expected_maps: list[tuple[OutputType, npt.ArrayLike]] = [
            ("variance", expected.effect_variance()),
            ("statistic", expected.stat()),
            ("zscore", expected.z_score()),
            ("pvalue", expected.p_value()),
        ]
        for output_type, expected_map in expected_maps:
            actual = model.compute_contrast(
                contrast, stat_type=stat_type, output_type=output_type
            )
            assert actual.dims == ("k", "j", "i")
            assert_allclose(
                actual.values,
                np.reshape(expected_map, spatial_shape),
                rtol=1e-10,
                err_msg=output_type,
            )

        effect = model.compute_contrast(
            contrast, stat_type=stat_type, output_type="effect"
        )
        if stat_type == "t":
            assert effect.dims == ("k", "j", "i")
            assert_allclose(
                effect.values, expected.effect_size().reshape(spatial_shape), rtol=1e-10
            )
        else:
            # The F effect is whitened by a square root of the inverse contrast
            # covariance (Cholesky here, `sqrtm` in nilearn), so only its norm is
            # defined.
            assert effect.dims == ("contrast_dim", "k", "j", "i")
            assert_allclose(
                (effect**2).sum("contrast_dim").values,
                (expected.effect_size() ** 2).sum(axis=0).reshape(spatial_shape),
                rtol=1e-10,
            )

    @pytest.mark.parametrize(("noise_model", "ar_order"), [("ols", 0), ("ar1", 1)])
    def test_rank_deficient_design_uses_rank_degrees_of_freedom(
        self, fusi_data, frame_times, events, noise_model, ar_order
    ):
        """A collinear regressor reduces the model rank, and the residual variance of
        estimable contrasts is normalized by `n_volumes - rank`.

        nilearn's parameters and their covariance are the reference, but its
        dispersion divides by `n_volumes - n_regressors` even for rank-deficient
        designs, so the variance is rebuilt from its residual sum of squares.
        """
        design = make_first_level_design_matrix(frame_times, events=events)
        design.insert(2, "A_plus_B", design["A"] + design["B"])
        model = FirstLevelModel(noise_model=noise_model)
        model.fit(fusi_data, design_matrices=design)

        _, results = _fit_with_nilearn(
            fusi_data.values.reshape(fusi_data.sizes["time"], -1),
            design.to_numpy(),
            ar_order,
        )
        contrast = (design.columns == "A").astype(float) - (design.columns == "B")
        df_residuals = fusi_data.sizes["time"] - (design.shape[1] - 1)
        effect = np.array(
            [contrast @ result.theta[:, 0] for result in results.values()]
        )
        variance = np.array(
            [
                contrast @ result.cov @ contrast * result.SSE[0] / df_residuals
                for result in results.values()
            ]
        )

        assert model.results_[0].df_residuals == df_residuals
        spatial_shape = fusi_data.shape[1:]
        expected_maps: list[tuple[OutputType, npt.ArrayLike]] = [
            ("effect", effect),
            ("variance", variance),
            ("statistic", effect / np.sqrt(variance)),
        ]
        for output_type, expected in expected_maps:
            assert_allclose(
                model.compute_contrast("A - B", output_type=output_type).values,
                np.reshape(expected, spatial_shape),
                rtol=1e-9,
                err_msg=output_type,
            )

    @pytest.mark.parametrize("noise_model", ["ols", "ar1"])
    def test_saturated_design_has_undefined_variance(
        self, rng, make_glm_test_dataarray, noise_model
    ):
        """A design with one regressor per volume leaves no residual degrees of
        freedom: effects are the exact solution, variance-based maps are NaN."""
        n_volumes = 6
        data = make_glm_test_dataarray(
            rng.standard_normal((n_volumes, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=np.arange(n_volumes) * 0.5,
        )
        design = pd.DataFrame(
            rng.standard_normal((n_volumes, n_volumes)),
            columns=[f"regressor_{index}" for index in range(n_volumes)],
        )
        model = FirstLevelModel(noise_model=noise_model).fit(
            data, design_matrices=design
        )
        contrast = np.eye(n_volumes)[0]

        assert model.results_[0].df_residuals == 0
        exact = np.linalg.solve(design.to_numpy(), data.values.reshape(n_volumes, -1))
        assert_allclose(
            model.compute_contrast(contrast, output_type="effect").values,
            exact[0].reshape(2, 3, 4),
            rtol=1e-8,
        )
        for output_type in ("variance", "statistic", "zscore", "pvalue"):
            assert np.all(
                np.isnan(model.compute_contrast(contrast, output_type=output_type))
            )

    def test_multipose_matches_per_pose_fit(self, fusi_data_pose, events):
        """Fitting `(time, pose, k, j, i)` data matches fitting each pose slice
        independently and stacking the results.

        Guards the fallback all-True mask and the explicit-mask path both
        correctly carry `pose` through `extract_with_mask`/`unmask`, instead
        of silently collapsing to a single pose or erroring.
        """
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data_pose, events=events)
        z_pose = model.compute_contrast("A - B")
        assert z_pose.dims == ("pose", "k", "j", "i")

        for grid in range(fusi_data_pose.sizes["pose"]):
            single_pose_model = FirstLevelModel(noise_model="ols")
            single_pose_model.fit(fusi_data_pose.isel(pose=grid), events=events)
            z_single = single_pose_model.compute_contrast("A - B")
            assert_allclose(z_pose.isel(pose=grid).values, z_single.values)


class TestFirstLevelModelSampleMasks:
    """Tests for `sample_masks` in FirstLevelModel.fit."""

    @pytest.fixture
    def sample_mask(self, frame_times):
        """Mask censoring a block of volumes and a few scattered ones."""
        mask = np.ones(len(frame_times), dtype=bool)
        mask[[3, 50, 51, 52, 120, 199]] = False
        return xr.DataArray(mask, dims=("time",), coords={"time": frame_times})

    @pytest.mark.parametrize("noise_model", ["ols", "ar1"])
    def test_matches_fit_on_manually_sliced_data(
        self, fusi_data, frame_times, events, sample_mask, noise_model
    ):
        """Masking equals fitting the retained volumes and design rows directly, with
        the design built on every volume so HRF timing is preserved."""
        model = FirstLevelModel(noise_model=noise_model)
        model.fit(fusi_data, events=events, sample_masks=sample_mask)

        full_dm = make_first_level_design_matrix(frame_times, events=events)
        reference = FirstLevelModel(noise_model=noise_model)
        reference.fit(
            fusi_data.isel(time=sample_mask),
            design_matrices=full_dm[sample_mask.values],
        )

        pd.testing.assert_frame_equal(model.design_matrices_[0], full_dm)
        for output_type in ("effect", "zscore"):
            assert_allclose(
                model.compute_contrast("A - B", output_type=output_type).values,
                reference.compute_contrast("A - B", output_type=output_type).values,
                rtol=1e-10,
            )

    def test_censored_spikes_do_not_affect_betas(self, fusi_data, events, sample_mask):
        spiked = fusi_data.copy()
        spiked[~sample_mask.values] = 1e6

        clean = FirstLevelModel(noise_model="ols")
        clean.fit(fusi_data, events=events, sample_masks=sample_mask)
        masked = FirstLevelModel(noise_model="ols")
        masked.fit(spiked, events=events, sample_masks=sample_mask)
        unmasked = FirstLevelModel(noise_model="ols")
        unmasked.fit(spiked, events=events)

        effect_clean = clean.compute_contrast("A", output_type="effect").values
        assert_allclose(
            masked.compute_contrast("A", output_type="effect").values, effect_clean
        )
        assert (
            np.abs(unmasked.compute_contrast("A", output_type="effect").values).min()
            > 1e3
        )

    def test_multi_run_masks_apply_per_run(self, fusi_data, events, sample_mask):
        all_true = xr.ones_like(sample_mask)
        model = FirstLevelModel(noise_model="ols", minimize_memory=False)
        model.fit(
            [fusi_data, fusi_data], events=events, sample_masks=[sample_mask, all_true]
        )
        assert model.results_[0].residuals.shape[0] == int(sample_mask.sum())
        assert model.results_[1].residuals.shape[0] == len(sample_mask)

    def test_numpy_mask_warns_about_unverified_alignment(
        self, fusi_data, events, sample_mask
    ):
        model = FirstLevelModel(noise_model="ols")
        with pytest.warns(UserWarning, match="alignment"):
            model.fit(fusi_data, events=events, sample_masks=sample_mask.values)

    def test_dataarray_mask_with_mismatched_time_raises(
        self, fusi_data, events, sample_mask, frame_times
    ):
        mask = sample_mask.assign_coords(time=frame_times + 1.0)
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="time coordinates do not match"):
            model.fit(fusi_data, events=events, sample_masks=mask)

    def test_wrong_length_raises(self, fusi_data, events, sample_mask):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match=r"sample_masks\[0\] length"):
            model.fit(fusi_data, events=events, sample_masks=sample_mask.values[:-1])

    def test_wrong_number_of_runs_raises(self, fusi_data, events, sample_mask):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="1 sample masks for 2 runs"):
            model.fit([fusi_data, fusi_data], events=events, sample_masks=sample_mask)

    def test_non_boolean_raises(self, fusi_data, events, sample_mask):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="must be boolean"):
            model.fit(fusi_data, events=events, sample_masks=sample_mask.astype(int))

    def test_all_false_raises(self, fusi_data, events, sample_mask):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="censors every volume"):
            model.fit(fusi_data, events=events, sample_masks=xr.zeros_like(sample_mask))


# -----------------------------------------------------------------------------
# FirstLevelModel: error handling
# -----------------------------------------------------------------------------


class TestFirstLevelModelErrors:
    """Tests for error handling."""

    def test_no_events_no_design_raises(self, fusi_data):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="events.*design_matrices"):
            model.fit(fusi_data)

    def test_contrast_before_fit_raises(self):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="not fitted"):
            model.compute_contrast("A")

    def test_mismatched_run_count_raises(self, fusi_data, events):
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="events.*runs"):
            model.fit([fusi_data, fusi_data], events=[events])

    def test_contrast_vector_too_long_raises(self, fusi_data, events):
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, events=events)
        n_cols = len(model.design_matrices_[0].columns)
        with pytest.raises(ValueError, match="exceeds"):
            model.compute_contrast(np.ones(n_cols + 5))

    def test_design_matrix_count_mismatch_raises(self, fusi_data, frame_times, events):
        dm = make_first_level_design_matrix(frame_times, events=events)
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="design matrices"):
            model.fit([fusi_data, fusi_data], design_matrices=[dm])

    def test_design_matrix_row_mismatch_raises(self, fusi_data, frame_times, events):
        """Pre-built design matrix row count must match the run length."""
        dm = make_first_level_design_matrix(frame_times[:100], events=events)
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="rows but the run has"):
            model.fit(fusi_data, design_matrices=dm)

    def test_design_matrix_columns_mismatch_raises(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """Multi-run designs with different column orders are rejected."""
        events_swapped = pd.DataFrame(
            {
                "trial_type": ["B"] * 5 + ["A"] * 5,
                "onset": np.concatenate(
                    [np.arange(5) * 20.0 + 10.0, np.arange(5) * 20.0]
                ),
                "duration": [1.0] * 10,
            }
        )
        data1 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        data2 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="design-matrix columns"):
            model.fit([data1, data2], events=[events, events_swapped])

    def test_spatial_shape_mismatch_raises(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """Multi-run fit raises if runs have different spatial shapes."""
        data1 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3)),
            ("time", "k", "i"),
            time=frame_times,
        )
        data2 = make_glm_test_dataarray(
            rng.standard_normal((200, 4, 3)),
            ("time", "k", "i"),
            time=frame_times,
        )
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="spatial dimensions"):
            model.fit([data1, data2], events=[events, events])

    def test_transposed_run_aligns_by_label(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """A run with a different (but internally consistent) spatial axis
        order is accepted and produces the same result as an untransposed run.

        `extract_with_mask` stacks voxels by dimension/coordinate name
        (`xr.align` is label-based, not positional), so a per-run axis-order
        permutation doesn't mix up voxel locations during fixed-effects
        combination.
        """
        data1 = make_glm_test_dataarray(
            rng.standard_normal((200, 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        data2 = data1.transpose("time", "j", "k", "i")

        model_transposed = FirstLevelModel(noise_model="ols")
        model_transposed.fit([data1, data2], events=[events, events])
        z_transposed = model_transposed.compute_contrast("A - B")

        model_ref = FirstLevelModel(noise_model="ols")
        model_ref.fit([data1, data1], events=[events, events])
        z_ref = model_ref.compute_contrast("A - B")

        np.testing.assert_allclose(z_transposed.values, z_ref.values)

    def test_spatial_coord_mismatch_raises(
        self, rng, frame_times, events, make_glm_test_dataarray
    ):
        """Multi-run fit raises if runs have mismatched spatial coordinates."""
        # Cropping keeps world coordinates consistent with the new `k` labels.
        stack = make_glm_test_dataarray(
            rng.standard_normal((200, 4, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        data1 = stack.isel(k=slice(0, 2))
        data2 = stack.isel(k=slice(2, 4))
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(
            ValueError,
            match=r"Coordinate 'k' does not match between run 0 and run 1",
        ):
            model.fit([data1, data2], events=[events, events])

    def test_confounds_list_length_mismatch_raises(self, fusi_data, events, rng):
        """Confound list with wrong number of entries raises ValueError."""
        conf = pd.DataFrame({"motion": rng.standard_normal(200)})
        model = FirstLevelModel(noise_model="ols")
        with pytest.raises(ValueError, match="confound"):
            model.fit([fusi_data, fusi_data], events=[events, events], confounds=[conf])

    def test_mask_dim_order_is_canonicalized(
        self, frame_times, events, make_glm_test_dataarray
    ):
        """Wrong-order VoxelData masks are canonicalized before fitting."""
        data = make_glm_test_dataarray(
            np.zeros((len(frame_times), 2, 3, 4)),
            ("time", "k", "j", "i"),
            time=frame_times,
        )
        mask = (
            data.isel(time=0, drop=True)
            .transpose("i", "j", "k")
            .copy(
                data=np.ones(
                    (data.sizes["i"], data.sizes["j"], data.sizes["k"]), dtype=bool
                )
            )
        )
        model = FirstLevelModel(noise_model="ols", mask=mask)

        model.fit(data, events=events)

        assert model.mask is not None
        assert model.mask.dims == ("k", "j", "i")

    def test_2d_contrast_too_wide_raises(self, fusi_data, events):
        """2D contrast wider than design columns raises ValueError."""
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, events=events)
        n_cols = len(model.design_matrices_[0].columns)
        c = np.zeros((2, n_cols + 3))
        with pytest.raises(ValueError, match="exceeds"):
            model.compute_contrast(c, stat_type="F")

    def test_3d_contrast_raises(self, fusi_data, events):
        """3D contrast array raises ValueError."""
        model = FirstLevelModel(noise_model="ols")
        model.fit(fusi_data, events=events)
        with pytest.raises(ValueError, match="string, 1D, or 2D"):
            model.compute_contrast(np.zeros((2, 3, 4)))


# -----------------------------------------------------------------------------
# FirstLevelModel: noise model public validation
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("noise_model", ["invalid", "arfoo", "garch", "ar0"])
def test_invalid_noise_models_raise_from_fit(noise_model, fusi_data, events):
    """Unsupported noise models raise through public fit validation."""
    model = FirstLevelModel(noise_model=noise_model)

    with pytest.raises(ValueError, match="noise_model|AR order"):
        model.fit(fusi_data, events=events)
