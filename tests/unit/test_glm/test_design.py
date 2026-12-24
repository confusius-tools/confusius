"""Tests for confusius.glm._design."""

import numpy as np
import pandas as pd
import pytest
import scipy.special as spspecial
import xarray as xr
from nilearn.glm.first_level import glover_hrf as nilearn_glover_hrf
from nilearn.glm.first_level import (
    make_first_level_design_matrix as nilearn_make_first_level_design_matrix,
)
from nilearn.glm.first_level.hemodynamic_models import _gamma_difference_hrf
from numpy.testing import assert_allclose

from confusius.glm import (
    claron2021_hrf,
    gamma_difference_hrf,
    gamma_hrf,
    glover_hrf,
    inverse_gamma_hrf,
    make_first_level_design_matrix,
    spm_hrf,
    verhoef2025_hrf,
)


def _oversampled_time_grid(
    dt: float,
    oversampling: int = 50,
    time_length: float = 32.0,
    onset: float = 0.0,
) -> np.ndarray:
    """Return the oversampled HRF evaluation grid used by the implementation."""
    high_res_dt = dt / oversampling
    time_stamps = np.linspace(
        0,
        time_length,
        np.rint(time_length / high_res_dt).astype(int),
    )
    return time_stamps - onset


def _inverse_gamma_hrf_reference(
    dt: float,
    oversampling: int = 50,
    time_length: float = 32.0,
    alpha: float = 2.5,
    beta: float = 12.7,
    onset: float = 0.0,
) -> np.ndarray:
    """Reference inverse-gamma HRF sampled on the implementation grid."""
    time_stamps = _oversampled_time_grid(
        dt,
        oversampling=oversampling,
        time_length=time_length,
        onset=onset,
    )
    hrf = np.zeros_like(time_stamps)
    positive = time_stamps > 0
    t = time_stamps[positive]
    hrf[positive] = (
        beta**alpha / spspecial.gamma(alpha) * t ** (-(alpha + 1.0)) * np.exp(-beta / t)
    )
    hrf /= hrf.sum()
    return hrf


def _gamma_hrf_reference(
    dt: float,
    oversampling: int = 50,
    time_length: float = 32.0,
    peak_delay: float = 5.0,
    dispersion: float = 1.0,
    onset: float = 0.0,
) -> np.ndarray:
    """Reference positive-only gamma HRF sampled on the implementation grid."""
    time_stamps = _oversampled_time_grid(
        dt,
        oversampling=oversampling,
        time_length=time_length,
        onset=onset,
    )
    hrf = np.zeros_like(time_stamps)
    positive = time_stamps >= 0
    t = time_stamps[positive]
    shape = peak_delay / dispersion + 1.0
    hrf[positive] = (
        t ** (shape - 1.0)
        * np.exp(-t / dispersion)
        / (spspecial.gamma(shape) * dispersion**shape)
    )
    hrf /= hrf.sum()
    return hrf


# -----------------------------------------------------------------------------
# Fixtures
# -----------------------------------------------------------------------------


@pytest.fixture
def frame_times():
    """Volume times for 30 seconds at 10 Hz.

    Shadows the conftest fixture: design/HRF tests don't fit a model, so the
    short, dense series is faster and produces meaningful HRF coverage.
    """
    return np.arange(0, 30, 0.1)


@pytest.fixture
def basic_events():
    """Simple events DataFrame with two trial types."""
    return pd.DataFrame(
        {
            "trial_type": ["stim", "stim", "control"],
            "onset": [0.0, 10.0, 20.0],
            "duration": [2.0, 2.0, 2.0],
        }
    )


# -----------------------------------------------------------------------------
# HRF tests
# -----------------------------------------------------------------------------


class TestHRF:
    """Tests for HRF functions."""

    @pytest.mark.parametrize("dt", [0.1, 2.0])
    @pytest.mark.parametrize(
        ("hrf", "reference"),
        [
            (glover_hrf, nilearn_glover_hrf),
            # nilearn's `spm_hrf` rounds SPM's undershoot ratio of 1/6 to 0.167.
            (
                spm_hrf,
                lambda dt, **kwargs: _gamma_difference_hrf(dt, ratio=1 / 6, **kwargs),
            ),
            (
                lambda dt, **kwargs: gamma_difference_hrf(
                    dt,
                    delay=5.0,
                    undershoot=14.0,
                    dispersion=0.8,
                    undershoot_dispersion=1.2,
                    ratio=0.3,
                    **kwargs,
                ),
                lambda dt, **kwargs: _gamma_difference_hrf(
                    dt,
                    delay=5.0,
                    undershoot=14.0,
                    dispersion=0.8,
                    u_dispersion=1.2,
                    ratio=0.3,
                    **kwargs,
                ),
            ),
        ],
        ids=["glover", "spm", "gamma_difference"],
    )
    def test_gamma_difference_hrfs_match_nilearn(self, hrf, reference, dt):
        """Double-gamma HRFs match nilearn's, including a shifted, shortened kernel."""
        assert_allclose(hrf(dt), reference(dt))
        assert_allclose(
            hrf(dt, oversampling=10, time_length=20.0, onset=0.3),
            reference(dt, oversampling=10, time_length=20.0, onset=0.3),
        )

    def test_glover_hrf_invalid_oversampling(self):
        """Oversampling must be positive."""
        with pytest.raises(ValueError, match="oversampling"):
            glover_hrf(0.1, oversampling=0)

    def test_inverse_gamma_hrf_matches_reference(self):
        """Inverse-gamma HRF matches the explicit reference equation."""
        dt = 0.1

        reference = _inverse_gamma_hrf_reference(dt)
        observed = inverse_gamma_hrf(dt)

        assert_allclose(observed, reference)

    def test_inverse_gamma_hrf_matches_reference_with_custom_parameters(self):
        """Inverse-gamma HRF keeps the reference parameterization when overridden."""
        dt = 0.1
        alpha = 3.0
        beta = 9.5
        onset = 0.3

        reference = _inverse_gamma_hrf_reference(
            dt,
            alpha=alpha,
            beta=beta,
            onset=onset,
        )
        observed = inverse_gamma_hrf(dt, alpha=alpha, beta=beta, onset=onset)

        assert_allclose(observed, reference)

    def test_claron2021_hrf_is_inverse_gamma_preset(self):
        """Claron 2021 HRF is a thin preset around the generic inverse-gamma HRF."""
        dt = 0.1

        observed = claron2021_hrf(dt)
        reference = inverse_gamma_hrf(dt, alpha=2.5, beta=12.7)

        assert_allclose(observed, reference)

    def test_gamma_hrf_matches_reference(self):
        """Positive-only gamma HRF matches the explicit reference equation."""
        dt = 0.1

        reference = _gamma_hrf_reference(dt)
        observed = gamma_hrf(dt)

        assert_allclose(observed, reference)

    def test_gamma_hrf_matches_reference_with_custom_parameters(self):
        """Gamma HRF keeps the reference parameterization when overridden."""
        dt = 0.1
        peak_delay = 3.5
        dispersion = 0.8
        onset = 0.2

        reference = _gamma_hrf_reference(
            dt,
            peak_delay=peak_delay,
            dispersion=dispersion,
            onset=onset,
        )
        observed = gamma_hrf(
            dt,
            peak_delay=peak_delay,
            dispersion=dispersion,
            onset=onset,
        )

        assert_allclose(observed, reference)

    def test_verhoef2025_hrf_is_gamma_preset(self):
        """Verhoef 2025 HRF is a thin preset around the generic gamma HRF."""
        dt = 0.1

        observed = verhoef2025_hrf(dt)
        reference = gamma_hrf(dt, peak_delay=5.0, dispersion=1.0)

        assert_allclose(observed, reference)

    def test_gamma_hrf_invalid_oversampling(self):
        """gamma_hrf rejects non-positive oversampling."""
        with pytest.raises(ValueError, match="oversampling"):
            gamma_hrf(0.1, oversampling=0)

    def test_gamma_hrf_invalid_dispersion(self):
        """gamma_hrf rejects non-positive dispersion (would produce NaN HRF)."""
        with pytest.raises(ValueError, match="dispersion"):
            gamma_hrf(0.1, dispersion=0.0)

    def test_gamma_hrf_invalid_peak_delay(self):
        """gamma_hrf rejects negative peak_delay."""
        with pytest.raises(ValueError, match="peak_delay"):
            gamma_hrf(0.1, peak_delay=-1.0)

    def test_inverse_gamma_hrf_invalid_oversampling(self):
        """inverse_gamma_hrf rejects non-positive oversampling."""
        with pytest.raises(ValueError, match="oversampling"):
            inverse_gamma_hrf(0.1, oversampling=0)


# -----------------------------------------------------------------------------
# Design matrix tests
# -----------------------------------------------------------------------------


class TestDesignMatrix:
    """Tests for design matrix creation."""

    @pytest.mark.parametrize(
        ("kwargs", "nilearn_kwargs"),
        [
            (
                {"hrf_model": "glover", "drift_model": "cosine", "low_cutoff": 0.06},
                {"hrf_model": "glover", "drift_model": "cosine", "high_pass": 0.06},
            ),
            (
                {"hrf_model": "spm", "drift_model": "polynomial", "drift_order": 3},
                {"hrf_model": spm_hrf, "drift_model": "polynomial", "drift_order": 3},
            ),
            (
                {"hrf_model": "claron2021", "drift_model": None},
                {"hrf_model": claron2021_hrf, "drift_model": None},
            ),
            (
                {"hrf_model": "fir", "fir_delays": [0, 1, 2], "drift_model": None},
                {"hrf_model": "fir", "fir_delays": [0, 1, 2], "drift_model": None},
            ),
            (
                {"hrf_model": None, "drift_model": None},
                {"hrf_model": None, "drift_model": None},
            ),
        ],
        ids=["glover-cosine", "spm-polynomial", "claron2021", "fir", "boxcar"],
    )
    def test_design_matrix_matches_nilearn(
        self, frame_times, basic_events, kwargs, nilearn_kwargs
    ):
        """Regressors, drifts and the frame-time index match nilearn's design.

        HRFs nilearn does not name are passed to it as callables (it suffixes the
        condition names with the callable's name), and nilearn names every drift
        regressor `drift_<k>`.
        """
        events = basic_events.assign(modulation=[1.0, 0.5, 2.0])
        design = make_first_level_design_matrix(frame_times, events, **kwargs)
        hrf_model = nilearn_kwargs["hrf_model"]
        suffix = f"_{hrf_model.__name__}" if callable(hrf_model) else ""
        expected = nilearn_make_first_level_design_matrix(
            frame_times, events, **nilearn_kwargs
        ).rename(columns=lambda name: name.removesuffix(suffix))

        design = design.rename(
            columns=lambda name: name.replace("poly_", "drift_").replace(
                "cosine_", "drift_"
            )
        )
        assert sorted(design.columns) == sorted(expected.columns)
        assert_allclose(design.to_numpy(), expected[design.columns].to_numpy())
        assert_allclose(design.index.to_numpy(dtype=float), frame_times)

    def test_design_matrix_no_events(self, frame_times):
        """Without events and only a drift model, the design reduces to the
        drift regressors plus the constant."""
        design = make_first_level_design_matrix(
            frame_times, events=None, drift_model="cosine"
        )

        assert list(design.columns) == ["constant"]

    def test_design_matrix_array_confounds_pass_through(
        self, frame_times, basic_events
    ):
        """Array confounds keep the user's values column-by-column."""
        confounds = np.column_stack(
            [
                np.linspace(0.0, 1.0, len(frame_times)),
                np.linspace(1.0, 0.0, len(frame_times)),
            ]
        )

        design = make_first_level_design_matrix(
            frame_times,
            basic_events,
            confounds=confounds,
            confound_names=["motion_x", "motion_y"],
        )

        assert_allclose(design["motion_x"].to_numpy(), confounds[:, 0])
        assert_allclose(design["motion_y"].to_numpy(), confounds[:, 1])

    def test_design_matrix_dataframe_confounds_pass_through(
        self, frame_times, basic_events
    ):
        """DataFrame confounds keep both their names and values."""
        confounds = pd.DataFrame(
            {
                "time": frame_times,
                "motion_x": np.linspace(0, 1, len(frame_times)),
                "motion_y": np.linspace(1, 0, len(frame_times)),
            }
        )

        design = make_first_level_design_matrix(
            frame_times,
            basic_events,
            confounds=confounds,
        )

        assert "time" not in design.columns
        assert_allclose(design["motion_x"].to_numpy(), confounds["motion_x"].to_numpy())
        assert_allclose(design["motion_y"].to_numpy(), confounds["motion_y"].to_numpy())

    def test_design_matrix_dataframe_confounds_require_time_column(
        self, frame_times, basic_events
    ):
        """DataFrame confounds without a time column are rejected."""
        confounds = pd.DataFrame({"motion_x": np.linspace(0, 1, len(frame_times))})
        with pytest.raises(ValueError, match="must have a 'time' column"):
            make_first_level_design_matrix(
                frame_times, basic_events, confounds=confounds
            )

    def test_design_matrix_dataframe_confounds_time_mismatch_raises(
        self, frame_times, basic_events
    ):
        """DataFrame confounds whose time column differs from volume_times fail."""
        confounds = pd.DataFrame(
            {"time": frame_times + 1.0, "motion_x": np.linspace(0, 1, len(frame_times))}
        )
        with pytest.raises(ValueError, match="time coordinates do not match"):
            make_first_level_design_matrix(
                frame_times, basic_events, confounds=confounds
            )

    @pytest.mark.parametrize(
        "labels",
        [
            np.array([b"motion_x", b"motion_y"]),
            np.array(["motion_x", "motion_y"], dtype=np.dtypes.StringDType()),
        ],
        ids=["bytes", "StringDType"],
    )
    def test_design_matrix_dataarray_confounds_named_from_non_unicode_coords(
        self, frame_times, basic_events, labels
    ):
        """Bytes and StringDType coordinates name the columns like str coordinates."""
        values = np.column_stack(
            [
                np.linspace(0.0, 1.0, len(frame_times)),
                np.linspace(1.0, 0.0, len(frame_times)),
            ]
        )
        confounds = xr.DataArray(
            values,
            dims=["time", "confound"],
            coords={"time": frame_times, "confound": labels},
        )
        design = make_first_level_design_matrix(
            frame_times, basic_events, confounds=confounds
        )
        assert_allclose(design["motion_x"].to_numpy(), values[:, 0])
        assert_allclose(design["motion_y"].to_numpy(), values[:, 1])

    def test_design_matrix_confound_names_with_named_confounds_raises(
        self, frame_times, basic_events
    ):
        """confound_names cannot silently override names carried by confounds."""
        confounds = pd.DataFrame(
            {"time": frame_times, "motion_x": np.linspace(0.0, 1.0, len(frame_times))}
        )
        with pytest.raises(ValueError, match="confound_names cannot be given"):
            make_first_level_design_matrix(
                frame_times, basic_events, confounds=confounds, confound_names=["p"]
            )

    def test_design_matrix_dataarray_confounds_named_from_string_coords(
        self, frame_times, basic_events
    ):
        """String coordinates name the columns, other coordinates fall back."""
        values = np.column_stack(
            [
                np.linspace(0.0, 1.0, len(frame_times)),
                np.linspace(1.0, 0.0, len(frame_times)),
            ]
        )
        named = xr.DataArray(
            values,
            dims=["time", "confound"],
            coords={"time": frame_times, "confound": ["motion_x", "motion_y"]},
        )
        design = make_first_level_design_matrix(
            frame_times, basic_events, confounds=named
        )
        assert_allclose(design["motion_x"].to_numpy(), values[:, 0])
        assert_allclose(design["motion_y"].to_numpy(), values[:, 1])

        numbered = named.rename(confound="component").assign_coords(component=[0, 1])
        design = make_first_level_design_matrix(
            frame_times, basic_events, confounds=numbered
        )
        assert_allclose(design["confound_1"].to_numpy(), values[:, 1])

    def test_design_matrix_default_trial_type(self, frame_times):
        """Events without `trial_type` default to a 'event' label and warn."""
        events = pd.DataFrame(
            {
                "onset": [0.0, 10.0],
                "duration": [1.0, 1.0],
            }
        )

        with pytest.warns(UserWarning, match="trial_type"):
            design = make_first_level_design_matrix(
                frame_times, events, drift_model=None
            )

        assert "event" in design.columns

    def test_design_matrix_callable_hrf_matches_named(self, frame_times, basic_events):
        """A callable HRF produces the same regressors as the equivalent
        named-string HRF — confirming the callable plumbing is wired up."""
        design = make_first_level_design_matrix(
            frame_times,
            basic_events,
            hrf_model=claron2021_hrf,
            drift_model=None,
        )

        reference = make_first_level_design_matrix(
            frame_times,
            basic_events,
            hrf_model="claron2021",
            drift_model=None,
        )

        assert_allclose(design["stim"].to_numpy(), reference["stim"].to_numpy())


# -----------------------------------------------------------------------------
# Edge case tests
# -----------------------------------------------------------------------------


class TestEdgeCases:
    """Edge cases and error handling."""

    def test_empty_events(self, frame_times):
        """Empty events DataFrame yields a design with only the constant."""
        events = pd.DataFrame(columns=["trial_type", "onset", "duration"])

        design = make_first_level_design_matrix(frame_times, events, drift_model=None)

        assert list(design.columns) == ["constant"]

    def test_zero_duration_event_with_no_hrf_is_not_persistent(self, frame_times):
        """Zero-duration events stay impulse-like when no HRF is used."""
        events = pd.DataFrame(
            {
                "trial_type": ["stim"],
                "onset": [10.0],
                "duration": [0.0],
            }
        )

        with pytest.warns(UserWarning, match="null duration"):
            design = make_first_level_design_matrix(
                frame_times,
                events,
                hrf_model=None,
                drift_model=None,
            )

        stim = design["stim"].to_numpy()
        assert np.count_nonzero(stim) == 1
        assert stim.sum() == pytest.approx(1.0)

    def test_non_uniform_frame_times_raise(self, basic_events):
        """Non-uniform frame times raise instead of silently using the median."""
        irregular = np.array([0.0, 0.1, 0.25, 0.30, 0.40])
        with pytest.raises(ValueError, match="uniformly spaced"):
            make_first_level_design_matrix(irregular, basic_events)

    def test_invalid_drift_model_raises(self, frame_times, basic_events):
        """Unknown drift_model values raise."""
        with pytest.raises(ValueError, match="drift_model"):
            make_first_level_design_matrix(
                frame_times,
                basic_events,
                drift_model="unknown",  # ty: ignore[invalid-argument-type]
            )


# -----------------------------------------------------------------------------
# Public-API error tests
# -----------------------------------------------------------------------------


class TestDesignMatrixInputValidation:
    """Errors and warnings surfaced from `make_first_level_design_matrix` for
    malformed user input."""

    @pytest.fixture
    def stim_event(self):
        return pd.DataFrame({"trial_type": ["stim"], "onset": [1.0], "duration": [1.0]})

    def test_invalid_hrf_model_raises(self, frame_times, stim_event):
        with pytest.raises(ValueError, match="Unknown hrf_model"):
            make_first_level_design_matrix(frame_times, stim_event, hrf_model="invalid")  # ty: ignore[invalid-argument-type]

    def test_invalid_drift_order_raises(self, frame_times, stim_event):
        with pytest.raises(ValueError, match="drift_order must be >= 0"):
            make_first_level_design_matrix(
                frame_times, stim_event, drift_model="polynomial", drift_order=-1
            )

    def test_high_low_cutoff_warns(self, stim_event):
        """A `low_cutoff` close to the Nyquist frequency saturates the cosine
        basis with redundant high-frequency regressors and should warn."""
        # 10 frames at dt=0.1s, low_cutoff at 10 Hz → frequency far above Nyquist.
        frame_times = np.arange(0, 1, 0.1)
        with pytest.warns(UserWarning, match="saturate the design matrix"):
            make_first_level_design_matrix(
                frame_times,
                stim_event,
                drift_model="cosine",
                low_cutoff=10.0,
            )

    def test_events_must_be_dataframe(self, frame_times):
        with pytest.raises(TypeError, match="pandas DataFrame"):
            make_first_level_design_matrix(frame_times, events=[1, 2, 3])  # ty: ignore[invalid-argument-type]

    def test_events_missing_onset_column_raises(self, frame_times):
        events = pd.DataFrame({"trial_type": ["stim"], "duration": [1.0]})
        with pytest.raises(ValueError, match="no onset column"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_nan_onset_raises(self, frame_times):
        events = pd.DataFrame(
            {"trial_type": ["stim"], "onset": [np.nan], "duration": [1.0]}
        )
        with pytest.raises(ValueError, match="must not contain nan values"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_non_numeric_onset_raises(self, frame_times):
        events = pd.DataFrame(
            {"trial_type": ["stim"], "onset": ["oops"], "duration": [1.0]}
        )
        with pytest.raises(ValueError, match="Could not cast onset"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_negative_duration_raises(self, frame_times):
        events = pd.DataFrame(
            {"trial_type": ["stim"], "onset": [1.0], "duration": [-1.0]}
        )
        with pytest.raises(ValueError, match="non-negative"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_unexpected_column_warns(self, frame_times):
        events = pd.DataFrame(
            {
                "trial_type": ["stim"],
                "onset": [1.0],
                "duration": [1.0],
                "response_time": [0.5],
            }
        )
        with pytest.warns(UserWarning, match="unexpected columns"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_modulation_nan_raises(self, frame_times):
        events = pd.DataFrame(
            {
                "trial_type": ["stim"],
                "onset": [1.0],
                "duration": [1.0],
                "modulation": [np.nan],
            }
        )
        with pytest.raises(ValueError, match="modulation"):
            make_first_level_design_matrix(frame_times, events)

    def test_events_modulation_non_numeric_raises(self, frame_times):
        events = pd.DataFrame(
            {
                "trial_type": ["stim"],
                "onset": [1.0],
                "duration": [1.0],
                "modulation": ["oops"],
            }
        )
        with pytest.raises(ValueError, match="Could not cast modulation"):
            make_first_level_design_matrix(frame_times, events)

    def test_duplicate_events_warn(self, frame_times):
        events = pd.DataFrame(
            {
                "trial_type": ["stim", "stim"],
                "onset": [1.0, 1.0],
                "duration": [1.0, 1.0],
                "modulation": [1.0, 2.0],
            }
        )
        with pytest.warns(UserWarning, match="Duplicated events"):
            make_first_level_design_matrix(frame_times, events, hrf_model=None)

    def test_event_before_min_onset_warns(self, frame_times):
        events = pd.DataFrame(
            {"trial_type": ["stim"], "onset": [-25.0], "duration": [1.0]}
        )
        with pytest.warns(UserWarning, match="earlier than"):
            make_first_level_design_matrix(frame_times, events, min_onset=-24.0)

    def test_array_confounds_promoted_to_one_column(self, frame_times):
        """1D array confounds are promoted to a single regressor column."""
        confounds = np.linspace(0, 1, len(frame_times))
        design = make_first_level_design_matrix(frame_times, confounds=confounds)
        assert_allclose(design["confound_0"].to_numpy(), confounds)

    def test_confounds_bad_ndim_raises(self, frame_times):
        with pytest.raises(ValueError, match="1D or 2D"):
            make_first_level_design_matrix(frame_times, confounds=np.zeros((2, 3, 4)))

    def test_confounds_length_mismatch_raises(self, frame_times):
        with pytest.raises(ValueError, match="Incorrect specification of confounds"):
            make_first_level_design_matrix(
                frame_times, confounds=np.zeros((len(frame_times) - 1, 2))
            )

    def test_confounds_with_nan_raises(self, frame_times):
        confounds = np.zeros((len(frame_times), 1))
        confounds[0, 0] = np.nan
        with pytest.raises(ValueError, match="Confounds contain NaN values"):
            make_first_level_design_matrix(frame_times, confounds=confounds)

    def test_confound_names_count_mismatch_raises(self, frame_times):
        confounds = np.zeros((len(frame_times), 2))
        with pytest.raises(ValueError, match="Incorrect number of confound names"):
            make_first_level_design_matrix(
                frame_times,
                confounds=confounds,
                confound_names=["only_one"],
            )

    def test_duplicate_regressor_names_raises(self, frame_times):
        """Confound names colliding with auto-added regressors are rejected."""
        confounds = np.zeros((len(frame_times), 1))
        with pytest.raises(ValueError, match="unique names"):
            make_first_level_design_matrix(
                frame_times,
                confounds=confounds,
                confound_names=["constant"],
            )
