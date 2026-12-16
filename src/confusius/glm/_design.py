"""Design matrix creation for GLM analysis.

This module provides utilities for creating first-level GLM design matrices from event
timing and nuisance regressors. It is adapted from Nilearn's first-level design matrix
implementation.

Portions of this file are derived from Nilearn, which is licensed under the BSD-3-Clause
License. See `NOTICE` file for details.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
import scipy.linalg as spla
import xarray as xr
from scipy.interpolate import interp1d
from voxeldata.coordinates import get_representative_step

from confusius._utils.bids import DEFAULT_TRIAL_TYPE
from confusius._utils.filtering import make_cosine_drift_regressors
from confusius._utils.stack import find_stack_level
from confusius.glm._hrf_models import HRFModel, _hrf_kernel
from confusius.validation import ensure_time_aligned

if TYPE_CHECKING:
    import numpy.typing as npt


VALID_EVENT_COLUMNS = {"onset", "duration", "trial_type", "modulation"}


def _validate_volume_times(
    volume_times: npt.NDArray[np.floating],
    *,
    require_uniform: bool = False,
    uniformity_tolerance: float = 1e-2,
) -> None:
    """Validate volume acquisition times.

    Parameters
    ----------
    volume_times : (n_volumes,) numpy.ndarray
        Volume acquisition times in seconds.
    require_uniform : bool, default: False
        Whether to require uniformly spaced `volume_times`.
    uniformity_tolerance : float, default: 1e-2
        Maximum allowed per-interval relative deviation from the median consecutive
        interval (see `voxeldata.coordinates.get_representative_step`). Only used when
        `require_uniform` is `True`.

    Raises
    ------
    ValueError
        If `volume_times` is not 1D, has fewer than 2 elements, is not strictly
        increasing, or, when `require_uniform` is `True`, is not uniformly spaced
        within `uniformity_tolerance`.
    """
    if volume_times.ndim != 1:
        raise ValueError("volume_times must be a 1D array.")
    elif len(volume_times) < 2:
        raise ValueError("volume_times must contain at least 2 timepoints.")
    elif not np.all(np.diff(volume_times) > 0):
        raise ValueError("volume_times must be strictly increasing.")

    if not require_uniform:
        return
    step, approximate = get_representative_step(
        volume_times, uniformity_tolerance=uniformity_tolerance
    )
    if approximate:
        intervals = np.diff(volume_times)
        raise ValueError(
            "hrf_model='fir' counts delays in volumes and requires uniformly spaced "
            f"volume_times. Found varying intervals: min={intervals.min():.6f}, "
            f"max={intervals.max():.6f}, median={step:.6f}. Resample the data to a "
            "uniform grid first, use a parametric HRF model, or relax "
            "`uniformity_tolerance` if the jitter is acceptable."
        )


def _orthogonalize(X: npt.NDArray[np.floating]) -> npt.NDArray[np.floating]:
    """Orthogonalize each column of a matrix with respect to the preceding columns.

    Parameters
    ----------
    X : (n_timepoints, n_regressors) numpy.ndarray
        Matrix whose columns are orthogonalized via successive projections
        (Gram-Schmidt-like).

    Returns
    -------
    (n_timepoints, n_regressors) numpy.ndarray
        Matrix with orthogonalized columns. The first column is unchanged.
    """
    X = X.copy()
    if X.size == X.shape[0]:
        return X

    for i in range(1, X.shape[1]):
        X[:, i] -= (X[:, i] @ X[:, :i]) @ spla.pinv(X[:, :i])

    return X


def _make_drift_regressors(
    volume_times: npt.NDArray[np.floating],
    drift_model: Literal["cosine", "polynomial"] | None,
    low_cutoff: float,
    drift_order: int,
) -> tuple[npt.NDArray[np.floating], list[str]]:
    """Create drift regressors evaluated at the volume acquisition times.

    Parameters
    ----------
    volume_times : (n_volumes,) numpy.ndarray
        Volume acquisition times in seconds. May be non-uniformly spaced.
    drift_model : {"cosine", "polynomial"} or None
        Type of drift model. If not provided, only a constant regressor is returned.
    low_cutoff : float
        Low cutoff frequency in hertz (used with `drift_model="cosine"`).
    drift_order : int
        Polynomial order (used with `drift_model="polynomial"`).

    Returns
    -------
    regressors : (n_volumes, n_drift_regressors) numpy.ndarray
        Drift regressor matrix. Always includes a constant column as the last column.
    names : list of str
        Names for each regressor column.

    Raises
    ------
    ValueError
        If `drift_model` is not recognized.
    """
    n_volumes = volume_times.size
    if drift_model is None:
        return np.ones((n_volumes, 1)), ["constant"]
    elif drift_model == "cosine":
        mean_interval = float(volume_times[-1] - volume_times[0]) / (n_volumes - 1)
        return make_cosine_drift_regressors(
            n_volumes, low_cutoff, mean_interval, times=volume_times
        )
    elif drift_model == "polynomial":
        drift_order = int(drift_order)
        if drift_order < 0:
            raise ValueError("drift_order must be >= 0.")

        # Times are rescaled to [0, 1] from the first volume, so the basis does not
        # depend on the absolute time origin.
        scaled_times = (volume_times - volume_times[0]) / (
            volume_times[-1] - volume_times[0]
        )

        drift_regressors = np.zeros((n_volumes, drift_order + 1))
        for k in range(drift_order + 1):
            drift_regressors[:, k] = scaled_times**k

        drift_regressors = _orthogonalize(drift_regressors)
        drift_regressors = np.hstack((drift_regressors[:, 1:], drift_regressors[:, :1]))
        drift_names = [f"poly_{k}" for k in range(1, drift_order + 1)] + ["constant"]
        return drift_regressors, drift_names
    else:
        raise ValueError(
            f"drift_model must be 'cosine', 'polynomial', or None, got {drift_model}."
        )


def _validate_events(events: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an events DataFrame.

    Ensures required columns are present and properly typed, fills missing optional
    columns with defaults, warns about unexpected columns and duplicate events, and
    merges duplicates by summing their modulations.

    Parameters
    ----------
    events : pandas.DataFrame
        Events table. Must contain `onset` and `duration` columns.

    Returns
    -------
    pandas.DataFrame
        Validated events table with `trial_type`, `onset`, `duration`, and `modulation`
        columns.

    Raises
    ------
    TypeError
        If `events` is not a DataFrame.
    ValueError
        If required columns are missing, contain NaN, or have invalid values.
    """
    if not isinstance(events, pd.DataFrame):
        raise TypeError("events must be a pandas DataFrame")

    events = events.copy()

    for column in ["onset", "duration"]:
        if column not in events.columns:
            raise ValueError(f"The provided events data has no {column} column.")
        if events[column].isna().any():
            raise ValueError(
                f"The following column must not contain nan values: {column}"
            )
        try:
            events[column] = events[column].astype(float)
        except ValueError as exc:
            raise ValueError(
                f"Could not cast {column} to float in events data."
            ) from exc

    if (events["duration"] < 0).any():
        raise ValueError("Event durations must be non-negative.")

    if "trial_type" not in events.columns:
        warnings.warn(
            "'trial_type' column not found in the given events data.",
            stacklevel=find_stack_level(),
        )
        events["trial_type"] = DEFAULT_TRIAL_TYPE

    if (events["duration"] == 0).any():
        conditions = events.loc[events["duration"] == 0, "trial_type"].unique()
        ordered_list = [f"- '{condition}'\n" for condition in sorted(conditions)]
        warnings.warn(
            "The following conditions contain events with null duration:\n"
            f"{''.join(ordered_list)}",
            stacklevel=find_stack_level(),
        )

    unexpected_columns = sorted(set(events.columns).difference(VALID_EVENT_COLUMNS))
    if unexpected_columns:
        warnings.warn(
            "The following unexpected columns in events data will be ignored: "
            f"{', '.join(unexpected_columns)}",
            stacklevel=find_stack_level(),
        )

    if "modulation" not in events.columns:
        events["modulation"] = 1.0
    else:
        if events["modulation"].isna().any():
            raise ValueError(
                "The following column must not contain nan values: modulation"
            )
        try:
            events["modulation"] = events["modulation"].astype(float)
        except ValueError as exc:
            raise ValueError(
                "Could not cast modulation to float in events data."
            ) from exc

    cleaned_events = (
        events.groupby(["trial_type", "onset", "duration"], sort=False)
        .agg({"modulation": "sum"})
        .reset_index()
    )

    if len(cleaned_events) != len(events):
        warnings.warn(
            "Duplicated events were detected. Amplitudes of these events will be "
            "summed. You might want to verify your inputs.",
            stacklevel=find_stack_level(),
        )

    return cleaned_events


def _compute_n_volumes_high_res(
    volume_times: npt.NDArray[np.floating], min_onset: float, oversampling: int
) -> int:
    """Compute the length of the oversampled temporal grid.

    Parameters
    ----------
    volume_times : (n_volumes,) numpy.ndarray
        Volume acquisition times in seconds.
    min_onset : float
        Earliest stimulus onset time relative to the first volume (typically
        negative, to capture pre-stimulus HRF build-up).
    oversampling : int
        Temporal oversampling factor.

    Returns
    -------
    int
        Number of timepoints in the high-resolution grid.
    """
    n_volumes = volume_times.size
    volume_min = float(volume_times.min())
    volume_max = float(volume_times.max())
    n_volumes_high_res = (n_volumes - 1) / (volume_max - volume_min)
    n_volumes_high_res *= (
        volume_max * (1.0 + 1.0 / (n_volumes - 1)) - volume_min - min_onset
    ) * oversampling
    return int(np.rint(n_volumes_high_res).item()) + 1


def _sample_condition(
    onsets: npt.NDArray[np.floating],
    durations: npt.NDArray[np.floating],
    amplitudes: npt.NDArray[np.floating],
    volume_times: npt.NDArray[np.floating],
    oversampling: int = 50,
    min_onset: float = -24.0,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Sample one experimental condition on a high-resolution temporal grid.

    Creates a boxcar regressor by placing onset impulses at stimulus onset times and
    offset impulses at stimulus offset times, then integrating with cumsum.

    Parameters
    ----------
    onsets : (n_events,) numpy.ndarray
        Stimulus onset times in seconds.
    durations : (n_events,) numpy.ndarray
        Stimulus durations in seconds.
    amplitudes : (n_events,) numpy.ndarray
        Stimulus amplitudes (modulations).
    volume_times : (n_volumes,) numpy.ndarray
        Acquisition times in seconds.
    oversampling : int, default: 50
        Temporal oversampling factor.
    min_onset : float, default: -24.0
        Earliest onset relative to the first volume that will be modeled.

    Returns
    -------
    regressor : (n_high_res,) numpy.ndarray
        Boxcar regressor on the high-resolution temporal grid.
    volume_times_high_res : (n_high_res,) numpy.ndarray
        Time stamps of the high-resolution grid in seconds.
    """
    n_volumes = volume_times.size
    n_volumes_high_res = _compute_n_volumes_high_res(
        volume_times, min_onset, oversampling
    )
    volume_times_high_res = np.linspace(
        volume_times.min() + min_onset,
        volume_times.max() * (1.0 + 1.0 / (n_volumes - 1)),
        n_volumes_high_res,
    )

    if (onsets < volume_times[0] + min_onset).any():
        warnings.warn(
            "Some stimulus onsets are earlier than "
            f"{volume_times[0] + min_onset} in the experiment and are thus not "
            "considered in the model.",
            stacklevel=find_stack_level(),
        )

    regressor = np.zeros_like(volume_times_high_res)
    tmax = len(volume_times_high_res)

    t_onset = np.minimum(np.searchsorted(volume_times_high_res, onsets), tmax - 1)
    for t, value in zip(t_onset, amplitudes, strict=False):
        regressor[t] += value

    t_offset = np.minimum(
        np.searchsorted(volume_times_high_res, onsets + durations),
        tmax - 1,
    )
    for i, t in enumerate(t_offset):
        if t < (tmax - 1) and t == t_onset[i]:
            t_offset[i] += 1

    for t, value in zip(t_offset, amplitudes, strict=False):
        regressor[t] -= value

    regressor = np.cumsum(regressor)
    return regressor, volume_times_high_res


def _resample_regressor(
    high_res_regressor: npt.NDArray[np.floating],
    volume_times_high_res: npt.NDArray[np.floating],
    volume_times: npt.NDArray[np.floating],
) -> npt.NDArray[np.floating]:
    """Resample a high-resolution regressor to the acquisition grid.

    Parameters
    ----------
    high_res_regressor : (n_high_res,) or (n_kernels, n_high_res) numpy.ndarray
        Regressor sampled on the high-resolution temporal grid.
    volume_times_high_res : (n_high_res,) numpy.ndarray
        Time stamps of the high-resolution grid in seconds.
    volume_times : (n_volumes,) numpy.ndarray
        Acquisition times in seconds.

    Returns
    -------
    (n_volumes,) or (n_kernels, n_volumes) numpy.ndarray
        Regressor resampled at the acquisition times.
    """
    return interp1d(volume_times_high_res, high_res_regressor)(volume_times).T


type HrfModelSpec = (
    Literal["glover", "spm", "verhoef2025", "claron2021", "fir"] | HRFModel | None
)

type DriftModelSpec = Literal["cosine", "polynomial"] | None


def _regressor_names(
    condition_name: str, hrf_model: HrfModelSpec, fir_delays: list[int] | None = None
) -> list[str]:
    """Return column names for regressors derived from one condition.

    Parameters
    ----------
    condition_name : str
        Name of the experimental condition.
    hrf_model : {"glover", "spm", "verhoef2025", "claron2021", "fir"} or callable or None
        HRF model. FIR models generate one column name per delay; all other models
        produce a single column.
    fir_delays : list of int, optional
        FIR delays in volumes (required when `hrf_model="fir"`).

    Returns
    -------
    list of str
        Column names, one per kernel for FIR models or a single name otherwise.
    """
    if hrf_model == "fir":
        if fir_delays is None:
            fir_delays = [0]
        return [f"{condition_name}_delay_{int(delay)}" for delay in fir_delays]
    return [condition_name]


def _compute_condition_regressors(
    onsets: npt.NDArray[np.floating],
    durations: npt.NDArray[np.floating],
    amplitudes: npt.NDArray[np.floating],
    volume_times: npt.NDArray[np.floating],
    hrf_model: HrfModelSpec,
    fir_delays: list[int] | None = None,
    oversampling: int = 50,
    min_onset: float = -24.0,
) -> npt.NDArray[np.floating]:
    """Compute design matrix regressors for one experimental condition.

    Samples the condition on a high-resolution temporal grid, convolves with the HRF
    kernel(s), then resamples to the acquisition grid.

    Parameters
    ----------
    onsets : (n_events,) numpy.ndarray
        Stimulus onset times in seconds.
    durations : (n_events,) numpy.ndarray
        Stimulus durations in seconds.
    amplitudes : (n_events,) numpy.ndarray
        Stimulus amplitudes (modulations).
    volume_times : (n_volumes,) numpy.ndarray
        Acquisition times in seconds.
    hrf_model : {"glover", "spm", "verhoef2025", "claron2021", "fir"} or callable or None
        HRF model.
    fir_delays : list of int, optional
        FIR delays in volumes (required when `hrf_model="fir"`).
    oversampling : int, default: 50
        Temporal oversampling factor for HRF convolution.
    min_onset : float, default: -24.0
        Earliest onset relative to the first volume that will be modeled.

    Returns
    -------
    (n_volumes,) or (n_kernels, n_volumes) numpy.ndarray
        Regressor matrix at the acquisition times.
    """
    if fir_delays is not None:
        fir_delays = [int(delay) for delay in fir_delays]

    high_res_regressor, volume_times_high_res = _sample_condition(
        onsets,
        durations,
        amplitudes,
        volume_times,
        oversampling=oversampling,
        min_onset=min_onset,
    )

    # The kernels are sampled with the step of the high-resolution grid, not with the
    # volume interval, so the convolution is exact even when `volume_times` is not
    # uniformly spaced. The FIR kernel ignores it: its delays are counted in volumes.
    high_res_step = float(volume_times_high_res[1] - volume_times_high_res[0])
    kernels = _hrf_kernel(
        hrf_model, high_res_step * oversampling, oversampling, fir_delays
    )
    convolved = np.array(
        [
            np.convolve(high_res_regressor, kernel)[: high_res_regressor.size]
            for kernel in kernels
        ]
    )

    if hrf_model == "fir" and oversampling > 1:
        return _resample_regressor(
            convolved[:, oversampling - 1 :],
            volume_times_high_res[: 1 - oversampling],
            volume_times,
        )
    else:
        return _resample_regressor(
            convolved,
            volume_times_high_res,
            volume_times,
        )


def _align_confounds(
    volume_times: npt.NDArray[np.floating],
    confounds: pd.DataFrame | xr.DataArray,
) -> tuple[npt.NDArray[np.floating], list[str] | None]:
    """Validate labeled confounds against `volume_times` and extract their values.

    Parameters
    ----------
    volume_times : (n_volumes,) numpy.ndarray
        Acquisition time of each volume.
    confounds : (n_volumes, n_confounds) pandas.DataFrame or xarray.DataArray
        Confound regressors. A DataFrame must have a `time` column and a DataArray a
        `time` dimension; their times must match `volume_times`.

    Returns
    -------
    confound_matrix : (n_volumes, n_confounds) numpy.ndarray
        Confound values with time along the first axis.
    names : list of str or None
        Confound names taken from DataFrame columns or string DataArray coordinates,
        or `None` when the input carries no names.

    Raises
    ------
    ValueError
        If `confounds` is not 1D or 2D, or if its times do not match `volume_times`.
    """
    time_grid = xr.DataArray(volume_times, dims=["time"], coords={"time": volume_times})
    aligned = ensure_time_aligned(time_grid, confounds, "confounds", ndim=2)
    labels = aligned.coords.get(aligned.dims[1])
    names = None
    if labels is not None and not np.issubdtype(labels.dtype, np.number):
        names = [
            label.decode() if isinstance(label, bytes) else str(label)
            for label in labels.values
        ]
    return aligned.values, names


def _prepare_confounds(
    confounds: npt.NDArray[np.floating] | None,
    n_volumes: int,
    confound_names: list[str] | None,
) -> tuple[npt.NDArray[np.floating] | None, list[str]]:
    """Validate confound regressors and resolve column names.

    Parameters
    ----------
    confounds : (n_volumes, n_confounds) numpy.ndarray or None
        Confound regressors.
    n_volumes : int
        Expected number of volumes (timepoints).
    confound_names : list[str] or None
        Column names. If not provided, `confound_<i>` names are generated.

    Returns
    -------
    confound_matrix : (n_volumes, n_confounds) numpy.ndarray or None
        Confound matrix, or None if no confounds.
    names : list of str
        Column names for each confound regressor.

    Raises
    ------
    ValueError
        If `confounds` is not 1D or 2D, if the number of confound rows does not match
        `n_volumes`, if `confounds` contain NaN values, or if `confound_names` length
        does not match the number of columns.
    """
    if confounds is None:
        return None, []

    confound_matrix = confounds
    if confound_matrix.ndim == 1:
        confound_matrix = confound_matrix[:, np.newaxis]
    elif confound_matrix.ndim != 2:
        raise ValueError("confounds must be a 1D or 2D array")
    inferred_names = [f"confound_{i}" for i in range(confound_matrix.shape[1])]

    if confound_matrix.shape[0] != n_volumes:
        raise ValueError(
            "Incorrect specification of confounds: "
            f"length of regressors provided: {confound_matrix.shape[0]}, "
            f"number of volumes: {n_volumes}."
        )
    if np.isnan(confound_matrix).any():
        raise ValueError("Confounds contain NaN values.")

    if confound_names is None:
        confound_names = inferred_names
    elif len(confound_names) != confound_matrix.shape[1]:
        raise ValueError(
            "Incorrect number of confound names was provided "
            f"({len(confound_names)} provided, {confound_matrix.shape[1]} expected)."
        )

    return confound_matrix, confound_names


def make_first_level_design_matrix(
    volume_times: npt.NDArray[np.floating],
    events: pd.DataFrame | None = None,
    hrf_model: HrfModelSpec = None,
    drift_model: DriftModelSpec = "cosine",
    low_cutoff: float = 0.01,
    drift_order: int = 1,
    fir_delays: list[int] | None = None,
    confounds: npt.NDArray[np.floating] | pd.DataFrame | xr.DataArray | None = None,
    confound_names: list[str] | None = None,
    oversampling: int = 50,
    min_onset: float = -24.0,
    uniformity_tolerance: float = 1e-2,
) -> pd.DataFrame:
    """Create a first-level design matrix from events and confounds.

    `volume_times` need not be uniformly spaced, except with `hrf_model="fir"`.
    Condition regressors are built on a high-resolution uniform grid and interpolated
    at `volume_times`, and drift regressors are evaluated at `volume_times`.

    Parameters
    ----------
    volume_times : (n_volumes,) numpy.ndarray
        Acquisition time of each volume in seconds. Must be strictly increasing.
    events : pandas.DataFrame, optional
        Events table with `onset`, `duration`, and `trial_type` columns.
    hrf_model : {"glover", "spm", "verhoef2025", "claron2021", "fir"} or callable, optional
        Hemodynamic response function model. A callable matching the
        `HRFModel` protocol (i.e., a function taking
        `dt` and `oversampling` and returning a 1D array) is invoked to produce a custom
        HRF kernel. If not provided, no convolution is performed and the design matrix
        will contain boxcar regressors sampled at the acquisition times.
    drift_model : {"cosine", "polynomial"} or None, default: "cosine"
        Drift model for low-frequency confounds.
    low_cutoff : float, default: 0.01
        Low cutoff frequency in hertz (used with `drift_model="cosine"`).
    drift_order : int, default: 1
        Polynomial order when `drift_model="polynomial"`.
    fir_delays : list of int, optional
        FIR delays in volumes (required when `hrf_model="fir"`).
    confounds : (n_volumes, n_confounds) numpy.ndarray, pandas.DataFrame, or \
            xarray.DataArray, optional
        Confound regressors. A DataFrame must have a `time` column and a DataArray a
        `time` dimension; their times must match `volume_times`. A NumPy array is
        assumed ordered like `volume_times`; unlike the signal-processing functions,
        no warning is issued, since `volume_times` is itself a plain array with
        nothing to verify against.
    confound_names : list of str, optional
        Names for confound regressors. Cannot be combined with `confounds` that
        already carry names (DataFrame columns or non-numeric DataArray coordinates).
        If not provided, `confound_<i>` names are used.
    oversampling : int, default: 50
        Oversampling factor for HRF convolution.
    min_onset : float, default: -24.0
        Minimum onset time in seconds for event regressors.
    uniformity_tolerance : float, default: 1e-2
        Maximum allowed per-interval relative deviation from the median consecutive
        interval in `volume_times` when `hrf_model="fir"`, whose delays are counted in
        volumes. Ignored for other HRF models. Increase this value to tolerate slight
        timestamp jitter (e.g. from acquisition clocks).

    Returns
    -------
    (n_volumes, n_columns) pandas.DataFrame
        Design matrix indexed by `volume_times`. Columns are, in order: one
        regressor per condition in `events` (or per FIR delay when
        `hrf_model="fir"`), then any confounds, then the drift regressors and
        the constant column.

    Raises
    ------
    ValueError
        If `volume_times` is not 1D, has fewer than 2 elements, or is not strictly
        increasing, or if `hrf_model="fir"` and `volume_times` is not uniformly spaced
        within `uniformity_tolerance`.
    """
    _validate_volume_times(
        volume_times,
        require_uniform=hrf_model == "fir",
        uniformity_tolerance=uniformity_tolerance,
    )
    n_volumes = len(volume_times)

    regressors: list[npt.NDArray[np.floating]] = []
    regressor_names: list[str] = []

    if events is not None:
        events = _validate_events(events)
        if hrf_model == "fir" and fir_delays is None:
            fir_delays = [0]

        for trial_type in events["trial_type"].unique():
            condition_events = events.loc[events["trial_type"] == trial_type]
            condition_regressors = _compute_condition_regressors(
                condition_events["onset"].to_numpy(),
                condition_events["duration"].to_numpy(),
                condition_events["modulation"].to_numpy(),
                volume_times,
                hrf_model=hrf_model,
                fir_delays=fir_delays,
                oversampling=oversampling,
                min_onset=min_onset,
            )
            regressors.extend(
                condition_regressors[:, i] for i in range(condition_regressors.shape[1])
            )
            regressor_names.extend(
                _regressor_names(str(trial_type), hrf_model, fir_delays=fir_delays)
            )

    if isinstance(confounds, (pd.DataFrame, xr.DataArray)):
        confound_array, inferred_names = _align_confounds(volume_times, confounds)
        if inferred_names is not None:
            if confound_names is not None:
                raise ValueError(
                    "confound_names cannot be given when confounds already carries "
                    "names (DataFrame columns or non-numeric DataArray coordinates)."
                )
            confound_names = inferred_names
    else:
        confound_array = confounds
    confound_matrix, prepared_confound_names = _prepare_confounds(
        confound_array, n_volumes, confound_names
    )
    if confound_matrix is not None:
        regressors.extend(
            confound_matrix[:, i] for i in range(confound_matrix.shape[1])
        )
        regressor_names.extend(prepared_confound_names)

    drift_regressors, drift_names = _make_drift_regressors(
        volume_times,
        drift_model=drift_model,
        low_cutoff=low_cutoff,
        drift_order=drift_order,
    )
    regressors.extend(drift_regressors[:, i] for i in range(drift_regressors.shape[1]))
    regressor_names.extend(drift_names)

    if len(np.unique(regressor_names)) != len(regressor_names):
        raise ValueError("Design matrix columns do not have unique names.")

    matrix = np.column_stack(regressors)
    return pd.DataFrame(matrix, columns=regressor_names, index=volume_times)
