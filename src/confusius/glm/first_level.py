"""First-level GLM for single-subject fUSI analysis.

This module implements a sklearn-style estimator for fitting voxel-wise General Linear
Models to fUSI time-series data stored as VoxelData arrays.

Portions of this file are derived from Nilearn, which is licensed under the BSD-3-Clause
License. See `NOTICE` file for details.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd
import xarray as xr
from sklearn.base import BaseEstimator
from voxeldata.extract import extract_with_mask, unmask

from confusius._utils.progress import progress_bar
from confusius._utils.transforms import use_transforms_like
from confusius.glm._contrasts import Contrast
from confusius.glm._design import (
    DriftModelSpec,
    HrfModelSpec,
    make_first_level_design_matrix,
)
from confusius.glm._models import ARModel, OLSModel, RegressionResults
from confusius.glm._utils import (
    estimate_ar_coeffs,
    intersect_attrs,
    resolve_contrast_vector,
    select_contrast_map,
)
from confusius.spatial import smooth_volume
from confusius.validation import canonicalize_voxeldata
from confusius.validation.coordinates import validate_matching_coordinates
from confusius.validation.mask import validate_mask
from confusius.validation.time_series import validate_sample_mask

if TYPE_CHECKING:
    import numpy.typing as npt


def _fit_run(
    run: xr.DataArray,
    mask: xr.DataArray,
    design_array: npt.NDArray[np.floating],
    smoothing_fwhm: float | dict[str, float] | None,
    ar_order: int,
    minimize_memory: bool,
) -> RegressionResults:
    """Fit the GLM of a single run.

    Parameters
    ----------
    run : xarray.DataArray
        VoxelData array of the run, with a `time` dimension.
    mask : xarray.DataArray
        Boolean VoxelData mask spanning every non-`time` dimension of `run`.
    design_array : (n_volumes, n_regressors) numpy.ndarray
        Design matrix of the run.
    smoothing_fwhm : float or dict[str, float], optional
        Gaussian smoothing FWHM applied to `run` before fitting, as in
        [`smooth_volume`][confusius.spatial.smooth_volume]. If not provided, no
        smoothing is applied.
    ar_order : int
        AR order of the noise model; `0` fits plain OLS.
    minimize_memory : bool
        Whether to strip the heavy per-run arrays from the results once the
        contrast-relevant fields are computed.

    Returns
    -------
    RegressionResults
        Fitted regression results of the run.
    """
    if smoothing_fwhm is not None:
        run = smooth_volume(run, smoothing_fwhm)
    # `mask` spans every non-time dim of run (see `_effective_mask_` in
    # FirstLevelModel.fit), so extract_with_mask's data.stack(space=...) stacks away
    # everything but time. xarray.stack always appends the new stacked dim at the
    # end, so the result is already (time, space); no transpose needed.
    data_2d = extract_with_mask(run, mask).values

    if ar_order == 0:
        # Pure OLS.
        model = OLSModel(design_array)
        results = model.fit(data_2d)
    else:
        # Two-pass: OLS → estimate AR → refit with AR whitening.
        ols_model = OLSModel(design_array)
        ols_results = ols_model.fit(data_2d)
        # OLS whitening is the identity, so `whitened_residuals` already holds the raw
        # residuals. The `residuals` property recomputes `Y - design @ theta` and
        # allocates a second `(n_volumes, n_voxels)` array for the same values. The
        # cast is safe because these results are stripped only further down.
        ols_residuals = cast("npt.NDArray[np.floating]", ols_results.whitened_residuals)
        rho_per_voxel, _ = estimate_ar_coeffs(ols_residuals, order=ar_order)
        ar_model = ARModel(design_array, rho_per_voxel)
        results = ar_model.fit(data_2d)

    if minimize_memory:
        # Drop large per-run arrays (Y, whitened_Y, whitened_residuals and the
        # model reference) once the contrast-relevant fields are computed.
        # Diagnostic accessors (residuals/predicted/sse/mse) raise after this;
        # contrasts keep working.
        results._strip_heavy_fields()

    return results


class FirstLevelModel(BaseEstimator):
    """First-level GLM estimator for voxel-wise fUSI analysis.

    Fits a General Linear Model to VoxelData arrays and computes statistical contrasts.
    Supports multiple runs (fixed-effects combination) and autoregressive noise
    modelling.

    This implementation is adapted from
    [`nilearn.glm.first_level.FirstLevelModel`][nilearn.glm.first_level.FirstLevelModel].

    Parameters
    ----------
    hrf_model : {"glover", "spm", "verhoef2025", "claron2021", "fir"}, callable, or None, optional
        Hemodynamic response function model. A callable matching the
        `HRFModel` protocol (a function taking `dt`
        and `oversampling` and returning a 1D array) is invoked to produce a custom HRF
        kernel. If not provided, skips HRF convolution and uses the raw block
        regressors, matching
        [`make_first_level_design_matrix`][confusius.glm.make_first_level_design_matrix].
    drift_model : {"cosine", "polynomial"} or None, default: "cosine"
        Drift model for low-frequency confounds.
    low_cutoff : float, default: 0.01
        Low cutoff frequency in hertz (used with `drift_model="cosine"`).
    drift_order : int, default: 1
        Polynomial order when `drift_model="polynomial"`.
    fir_delays : list of int, optional
        FIR delays in volumes (required when `hrf_model="fir"`).
    noise_model : {"ols"} or "arN", default: "ar1"
        Noise model. `"arN"` estimates AR(N) coefficients from OLS residuals and refits
        with a whitened model.
    minimize_memory : bool, default: True
        Whether to keep only the statistics needed for contrast computation (per-run
        `RegressionResults` are discarded after extracting the contrast-relevant
        fields).
    oversampling : int, default: 50
        Oversampling factor for HRF convolution.
    min_onset : float, default: -24.0
        Minimum onset time in seconds for event regressors.
    uniformity_tolerance : float, default: 1e-2
        Maximum allowed per-interval relative deviation from the median consecutive
        interval in the run `time` coordinate.
        Increase this value to tolerate slight timestamp jitter.
    smoothing_fwhm : float or dict[str, float], optional
        Full width at half maximum of the Gaussian smoothing kernel, in the data's
        world units, applied to each run before model fitting. A scalar smooths the
        voxel dimensions `k`, `j`, and `i`; a dict maps voxel dimension names to
        per-dimension FWHM. Other dimensions, such as `time` or `pose`, are never
        smoothed. Smoothing is delegated to
        [`smooth_volume`][confusius.spatial.smooth_volume], which requires each
        smoothed dimension to have regularly spaced voxels. If not provided, no
        smoothing is applied.
    mask : xarray.DataArray, optional
        Boolean VoxelData mask selecting voxels to include in model fitting. Must be
        on the same voxel grid as each run.
    show_progress : bool, default: False
        Whether to display a progress bar counting the runs fitted so far.

    Attributes
    ----------
    design_matrices_ : list of pandas.DataFrame
        Design matrix for each run (set after
        [`fit`][confusius.glm.first_level.FirstLevelModel.fit]).
    results_ : list of RegressionResults
        Per-run regression results (set after
        [`fit`][confusius.glm.first_level.FirstLevelModel.fit]).

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> from confusius.xarray import create_voxeldata
    >>> data = create_voxeldata(
    ...     np.random.randn(200, 2, 3, 4),
    ...     dims=("time", "k", "j", "i"),
    ...     dt=0.5,
    ...     spacing=(0.4, 0.1, 0.1),
    ... )
    >>> events = pd.DataFrame(
    ...     {"trial_type": ["A", "B"] * 5,
    ...      "onset": np.arange(10) * 10.0,
    ...      "duration": [2.0] * 10}
    ... )
    >>> model = FirstLevelModel(noise_model="ols")
    >>> model.fit(data, events=events)
    >>> z_map = model.compute_contrast("A - B")
    """

    def __init__(
        self,
        *,
        hrf_model: HrfModelSpec = None,
        drift_model: DriftModelSpec = "cosine",
        low_cutoff: float = 0.01,
        drift_order: int = 1,
        fir_delays: list[int] | None = None,
        noise_model: str = "ar1",
        minimize_memory: bool = True,
        oversampling: int = 50,
        min_onset: float = -24.0,
        uniformity_tolerance: float = 1e-2,
        smoothing_fwhm: float | dict[str, float] | None = None,
        mask: xr.DataArray | None = None,
        show_progress: bool = False,
    ) -> None:
        self.hrf_model = hrf_model
        self.drift_model = drift_model
        self.low_cutoff = low_cutoff
        self.drift_order = drift_order
        self.fir_delays = fir_delays
        self.noise_model = noise_model
        self.minimize_memory = minimize_memory
        self.oversampling = oversampling
        self.min_onset = min_onset
        self.uniformity_tolerance = uniformity_tolerance
        self.smoothing_fwhm = smoothing_fwhm
        self.mask = mask
        self.show_progress = show_progress

    def fit(
        self,
        run_data: xr.DataArray | list[xr.DataArray],
        events: pd.DataFrame | list[pd.DataFrame] | None = None,
        confounds: (
            pd.DataFrame
            | npt.NDArray[np.floating]
            | xr.DataArray
            | list[pd.DataFrame | npt.NDArray[np.floating] | xr.DataArray | None]
            | None
        ) = None,
        design_matrices: pd.DataFrame | list[pd.DataFrame] | None = None,
        sample_masks: (
            xr.DataArray
            | npt.NDArray[np.bool_]
            | list[xr.DataArray | npt.NDArray[np.bool_]]
            | None
        ) = None,
    ) -> FirstLevelModel:
        """Fit the GLM to fUSI data.

        Either `events` or `design_matrices` must be provided. When `design_matrices` is
        given, `events`, `confounds`, and the design-related constructor parameters
        (`hrf_model`, etc.) are ignored.

        Parameters
        ----------
        run_data : xarray.DataArray or list of xarray.DataArray
            A single-run VoxelData array, or a list of per-run VoxelData arrays for
            multi-run data. Each array must have a `time` dimension; all other
            dimensions are treated as spatial (e.g. `(time, k, j, i)` or `(time,
            pose, k, j, i)`).
        events : pandas.DataFrame or list of pandas.DataFrame, optional
            Events table(s) with `onset`, `duration`, and `trial_type` columns. Onsets
            are in the same world time units as the `time` coordinate of `run_data`.
        confounds : pandas.DataFrame, numpy.ndarray, xarray.DataArray, or list, \
                optional
            Confound regressors per run, `(time, n_confounds)`. A DataFrame must have
            a `time` column and a DataArray a `time` dimension; their times are
            validated against `run_data`. A NumPy array is assumed ordered like
            `run_data` along `time`. A single table is applied to every run, so its
            times must match every run; pass a list to give each run its own table.
        design_matrices : pandas.DataFrame or list of pandas.DataFrame, optional
            Pre-built design matrices. Overrides `events` / `confounds`.
        sample_masks : (time,) xarray.DataArray, numpy.ndarray, or list, optional
            Boolean mask of the volumes to keep (`True` = keep, `False` = censor) per
            run, e.g. to scrub high-motion volumes. A DataArray must have a `time`
            dimension, validated against the run's `time` coordinates; a NumPy array is
            assumed ordered like the run along `time`. A single mask is only accepted
            for a single run. Design matrices, whether built from `events` or passed
            in `design_matrices`, span every volume of the run, so HRF convolution and
            drift regressors use the true acquisition timing; censored rows are then
            dropped from both the data and the design matrix before fitting. AR noise
            models are estimated on the retained volumes as if they were contiguous,
            ignoring the gaps left by censored volumes. Per-run results such as
            residuals and predicted values only cover the retained volumes, while
            `design_matrices_` keeps the full, unmasked design matrices. If not
            provided, every volume is used.

        Returns
        -------
        FirstLevelModel
            Fitted estimator (`self`).

        Raises
        ------
        ValueError
            If neither `events` nor `design_matrices` is provided, if list lengths
            are inconsistent across arguments, if runs are not on the same
            voxel grid, or if a sample mask is invalid or censors every volume of a
            run.
        TypeError
            If a sample mask is neither a DataArray nor a NumPy array.

        Warns
        -----
        UserWarning
            If a sample mask has no `time` coordinates, since its alignment with the
            run cannot be verified.
        """
        if isinstance(run_data, xr.DataArray):
            run_data = [run_data]
        run_data = [
            canonicalize_voxeldata(run, require_time=True, require_unchunked_time=True)
            for run in run_data
        ]
        if self.mask is not None:
            self.mask = canonicalize_voxeldata(self.mask, allow_extra_dims=False)
        n_runs = len(run_data)

        for run in run_data:
            if self.mask is not None:
                validate_mask(self.mask, run, "mask", require_exact_dims=True)

        if n_runs > 1:
            ref_run = run_data[0]
            # extract_with_mask stacks by mask dim name (xr.align is label-based, not
            # positional), so per-run axis order doesn't matter -- only the set of
            # spatial dims and their sizes needs to match across runs for
            # fixed-effects combination.
            ref_spatial = frozenset(
                (str(d), int(ref_run.sizes[d])) for d in ref_run.dims if d != "time"
            )
            for i, run in enumerate(run_data[1:], start=1):
                spatial = frozenset(
                    (str(d), int(run.sizes[d])) for d in run.dims if d != "time"
                )
                if spatial != ref_spatial:
                    raise ValueError(
                        f"All runs must have the same spatial dimensions. "
                        f"Run 0 has {ref_spatial}, run {i} has {spatial}."
                    )
                # Validate every spatial dim where at least one side carries a coord.
                # validate_matching_coordinates raises if the coord is missing from one
                # side, catching asymmetric coord drops.
                checkable = [
                    d for d, _ in ref_spatial if d in ref_run.coords or d in run.coords
                ]
                if checkable:
                    validate_matching_coordinates(
                        ref_run,
                        run,
                        checkable,
                        left_name="run 0",
                        right_name=f"run {i}",
                    )

        if sample_masks is not None:
            if not isinstance(sample_masks, list):
                sample_masks = [sample_masks]
            if len(sample_masks) != n_runs:
                raise ValueError(
                    f"Got {len(sample_masks)} sample masks for {n_runs} runs."
                )
            sample_masks = [
                validate_sample_mask(run, mask, name=f"sample_masks[{i}]")
                for i, (run, mask) in enumerate(zip(run_data, sample_masks))
            ]
            for i, mask in enumerate(sample_masks):
                if not mask.any():
                    raise ValueError(f"sample_masks[{i}] censors every volume.")

        design_matrices_list = self._resolve_design_matrices(
            run_data, events, confounds, design_matrices
        )

        # Numeric contrast vectors are applied positionally per run and
        # `make_first_level_design_matrix` orders condition columns by each run's
        # `trial_type` appearance order, so two runs with different event tables can
        # produce designs whose columns mean different things at the same index. Reject
        # that here.
        if n_runs > 1:
            ref_columns = list(design_matrices_list[0].columns)
            for i, dm in enumerate(design_matrices_list[1:], start=1):
                cols = list(dm.columns)
                if cols != ref_columns:
                    raise ValueError(
                        f"All runs must share the same design-matrix columns "
                        f"in the same order. Run 0 columns: {ref_columns}; "
                        f"run {i} columns: {cols}."
                    )

        ar_order = self._parse_noise_model()

        self.design_matrices_: list[pd.DataFrame] = design_matrices_list
        self._input_attrs: dict[str, object] = intersect_attrs(run_data)

        # Contrast maps carry the space transforms of all runs, which must agree.
        reference = run_data[0]
        for run in run_data[1:]:
            reference = use_transforms_like(reference, run, description="The runs")

        # compute_contrast always reconstructs its output via unmask, which needs a
        # mask to source spatial dims/coords/geometry from. When the user didn't
        # provide one, fall back to an all-True mask covering every voxel, so the
        # masked and unmasked paths share one code path.
        if self.mask is not None:
            # unmask takes space transforms from the mask; a mask built without them
            # must not strip the frames of the data from the contrast maps.
            self._effective_mask_: xr.DataArray = use_transforms_like(
                self.mask, reference
            )
        else:
            mask_template = reference.isel(time=0, drop=True)
            self._effective_mask_ = canonicalize_voxeldata(
                mask_template.copy(data=np.ones(mask_template.shape, dtype=bool)),
                allow_extra_dims=False,
            )

        self.results_: list[RegressionResults] = []
        with progress_bar(
            "Fitting runs...", total=n_runs, show=self.show_progress
        ) as advance:
            for i, (run, dm) in enumerate(
                zip(run_data, design_matrices_list, strict=True)
            ):
                design_array = dm.to_numpy()
                if sample_masks is not None:
                    run = run.isel(time=sample_masks[i])
                    design_array = design_array[sample_masks[i]]
                self.results_.append(
                    _fit_run(
                        run,
                        self._effective_mask_,
                        design_array,
                        self.smoothing_fwhm,
                        ar_order,
                        self.minimize_memory,
                    )
                )
                advance()

        return self

    def compute_contrast(
        self,
        contrast_def: str | npt.NDArray[np.floating],
        stat_type: Literal["t", "F"] | None = None,
        output_type: Literal[
            "zscore", "statistic", "pvalue", "effect", "variance"
        ] = "zscore",
        baseline: float = 0.0,
    ) -> xr.DataArray:
        """Compute a contrast and return a statistical map.

        Parameters
        ----------
        contrast_def : str or numpy.ndarray
            Contrast definition. A string is parsed as an expression over design-matrix
            column names (e.g. `"A - B"`). A 1D array specifies a *t*-contrast vector; a
            2D array specifies an *F*-contrast matrix.
        stat_type : {"t", "F"}, optional
            Force the contrast type. By default inferred from the shape of the contrast
            vector (1D → *t*, 2D → *F*).
        output_type : {"zscore", "statistic", "pvalue", "effect", "variance"}, default: "zscore"
            Which statistical map to return.
        baseline : float, default: 0.0
            Null-hypothesis value tested against. The statistic is `(effect - baseline)
            / sqrt(variance)` for *t*-contrasts and `sum((effect - baseline)**2) / dim /
            variance` for *F*-contrasts.

        Returns
        -------
        xarray.DataArray
            Statistical map with the spatial dimensions of the input data.

        Raises
        ------
        ValueError
            If the model has not been fitted or the contrast definition is
            invalid.
        """
        self._check_is_fitted()

        contrast_obj = self._compute_contrast_across_runs(
            contrast_def, stat_type, baseline=baseline
        )
        flat = select_contrast_map(contrast_obj, output_type)

        attrs = {**self._input_attrs, "long_name": output_type, "cmap": "berlin"}
        if flat.ndim == 1:
            result = unmask(flat, self._effective_mask_, attrs=attrs, fill_value=0.0)
        else:
            result = unmask(
                flat,
                self._effective_mask_,
                new_dims=["contrast_dim"],
                new_dims_coords={"contrast_dim": np.arange(flat.shape[0])},
                attrs=attrs,
                fill_value=0.0,
            )
        result.name = output_type
        return result

    def _resolve_design_matrices(
        self,
        run_data: list[xr.DataArray],
        events: pd.DataFrame | list[pd.DataFrame] | None,
        confounds: (
            pd.DataFrame
            | npt.NDArray[np.floating]
            | xr.DataArray
            | list[pd.DataFrame | npt.NDArray[np.floating] | xr.DataArray | None]
            | None
        ),
        design_matrices: pd.DataFrame | list[pd.DataFrame] | None,
    ) -> list[pd.DataFrame]:
        """Build or validate design matrices for all runs.

        If `design_matrices` is provided, validates list length and returns it.
        Otherwise builds design matrices from `events` and `confounds` using
        [`make_first_level_design_matrix`][confusius.glm.make_first_level_design_matrix].

        Parameters
        ----------
        run_data : list of xarray.DataArray
            Per-run fUSI data, used to extract volume times.
        events : pandas.DataFrame or list of pandas.DataFrame, optional
            Per-run event tables.
        confounds : pandas.DataFrame, numpy.ndarray, xarray.DataArray, or list, \
                optional
            Per-run confound regressors. DataFrame and DataArray confounds are
            validated against the `time` coordinates of each run.
        design_matrices : pandas.DataFrame or list of pandas.DataFrame, optional
            Pre-built design matrices. If provided, `events` and `confounds`
            are ignored.

        Returns
        -------
        list of pandas.DataFrame
            One design matrix per run.

        Raises
        ------
        ValueError
            If list lengths are inconsistent or neither `events` nor
            `design_matrices` is provided.
        """
        import pandas as pd

        n_runs = len(run_data)

        if design_matrices is not None:
            if isinstance(design_matrices, pd.DataFrame):
                design_matrices = [design_matrices]
            if len(design_matrices) != n_runs:
                raise ValueError(
                    f"Got {len(design_matrices)} design matrices for {n_runs} runs."
                )
            # Catch shape mismatches at the API boundary; otherwise they
            # surface as opaque matmul errors deep in the OLS/AR fit.
            for i, dm in enumerate(design_matrices):
                n_volumes = int(run_data[i].sizes["time"])
                if len(dm) != n_volumes:
                    raise ValueError(
                        f"Design matrix for run {i} has {len(dm)} rows but the "
                        f"run has {n_volumes} timepoints."
                    )
            return list(design_matrices)

        if events is None:
            raise ValueError("Either 'events' or 'design_matrices' must be provided.")

        if isinstance(events, pd.DataFrame):
            events_list: list[pd.DataFrame] = [events] * n_runs
        else:
            events_list = list(events)

        if len(events_list) != n_runs:
            raise ValueError(
                f"Got {len(events_list)} events DataFrames for {n_runs} runs."
            )

        if confounds is None:
            confounds_list = [None] * n_runs
        elif not isinstance(confounds, list):
            confounds_list = [confounds] * n_runs
        else:
            confounds_list = confounds

        if len(confounds_list) != n_runs:
            raise ValueError(
                f"Got {len(confounds_list)} confound entries for {n_runs} runs."
            )

        built: list[pd.DataFrame] = []
        for run_idx in range(n_runs):
            try:
                design_matrix = make_first_level_design_matrix(
                    run_data[run_idx].coords["time"].values,
                    events=events_list[run_idx],
                    hrf_model=self.hrf_model,
                    drift_model=self.drift_model,
                    low_cutoff=self.low_cutoff,
                    drift_order=self.drift_order,
                    fir_delays=self.fir_delays,
                    confounds=confounds_list[run_idx],
                    oversampling=self.oversampling,
                    min_onset=self.min_onset,
                    uniformity_tolerance=self.uniformity_tolerance,
                )
            except ValueError as exc:
                raise ValueError(f"Run {run_idx}: {exc}") from exc
            built.append(design_matrix)
        return built

    def _parse_noise_model(self) -> int:
        """Parse `self.noise_model` and return the AR order.

        Returns
        -------
        int
            0 for OLS, or the AR order for AR noise models.

        Raises
        ------
        ValueError
            If `noise_model` is not `"ols"` or a valid `"arN"` string (e.g. `"ar1"`,
            `"ar2"`).
        """
        nm = self.noise_model.lower()
        if nm == "ols":
            return 0
        if nm.startswith("ar"):
            try:
                order = int(nm[2:])
            except ValueError:
                raise ValueError(
                    f"Invalid noise_model '{self.noise_model}'. "
                    "Expected 'ols' or 'arN' (e.g. 'ar1', 'ar2')."
                ) from None
            if order < 1:
                raise ValueError("AR order must be >= 1.")
            return order
        raise ValueError(
            f"Invalid noise_model '{self.noise_model}'. "
            "Expected 'ols' or 'arN' (e.g. 'ar1', 'ar2')."
        )

    def _compute_contrast_across_runs(
        self,
        contrast_def: str | npt.NDArray[np.floating],
        stat_type: Literal["t", "F"] | None,
        *,
        baseline: float = 0.0,
    ) -> Contrast:
        """Compute and combine contrasts across all runs using fixed effects.

        Fits a per-run contrast and accumulates effects and variances by summation
        (fixed-effects combination). Degrees of freedom are also summed across runs.

        Parameters
        ----------
        contrast_def : str or numpy.ndarray
            Contrast definition (expression string or numeric vector/matrix).
        stat_type : {"t", "F"} or None
            Statistic type. Inferred from contrast shape if `None` (1D → `t`, 2D → `F`).
        baseline : float, default: 0.0
            Null-hypothesis value passed through to each per-run `Contrast`.

        Returns
        -------
        Contrast
            Combined contrast across all runs.
        """
        combined: Contrast | None = None

        for run_idx, (dm, results) in enumerate(
            zip(self.design_matrices_, self.results_, strict=True)
        ):
            contrast_vec = resolve_contrast_vector(
                contrast_def, list(dm.columns), context=f"for run {run_idx}"
            )
            run_contrast = Contrast.from_results(
                results, contrast_vec, stat_type=stat_type, baseline=baseline
            )
            combined = run_contrast if combined is None else combined + run_contrast

        assert combined is not None  # At least one run guaranteed.

        # Average across runs: sum-then-scale gives the pooled fixed-effects estimate
        # (effect / n, variance / n²). The test statistic is invariant to this scaling;
        # only the readable effect/variance change. This is the same pattern as
        # `nilearn.glm.contrasts.compute_fixed_effect_contrast`.
        n_runs = len(self.results_)
        return combined * (1.0 / n_runs) if n_runs > 1 else combined

    def _check_is_fitted(self) -> None:
        """Raise if the model has not been fitted."""
        if not hasattr(self, "results_"):
            raise ValueError(
                "This FirstLevelModel instance is not fitted yet. "
                "Call 'fit' before using 'compute_contrast'."
            )

    def __sklearn_is_fitted__(self) -> bool:
        """Check whether the estimator has been fitted."""
        return hasattr(self, "results_")
