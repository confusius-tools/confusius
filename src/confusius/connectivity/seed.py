"""Seed-based functional connectivity maps for fUSI data."""

from __future__ import annotations

from typing import Literal

import numpy as np
import xarray as xr
from matplotlib.colors import Normalize
from sklearn.base import BaseEstimator
from voxeldata.extract import extract_with_labels, extract_with_mask, unmask

from confusius._utils.backends import move_to_host, to_numpy
from confusius._utils.transforms import use_transforms_like
from confusius.signal import clean
from confusius.validation import (
    canonicalize_voxeldata,
    validate_labels,
    validate_mask,
    validate_time_series,
)
from confusius.validation.coordinates import validate_matching_coordinates


def _validate_seed_signals(seed_signals: xr.DataArray, data: xr.DataArray) -> None:
    """Validate pre-computed seed signals against a reference data array.

    Checks performed (in order):

    1. `seed_signals` has a `time` dimension and more than 1 timepoint (via
       [`validate_time_series`][confusius.validation.validate_time_series]).
    2. `seed_signals` has no unexpected dimensions — only `time` and an optional
       `region` dimension are allowed.
    3. The number of timepoints in `seed_signals` matches `data`.
    4. When both arrays carry a `time` coordinate, those coordinates match within the
       default coordinate-comparison tolerance (`rtol=1e-5`, `atol=1e-8`).

    Parameters
    ----------
    seed_signals : xarray.DataArray
        Pre-computed seed region signal(s). Must be 1D `(time,)` or 2D
        `(time, region)`.
    data : xarray.DataArray
        Reference fUSI data array that `seed_signals` will be correlated against.

    Raises
    ------
    ValueError
        If any of the above checks fail.
    """
    validate_time_series(seed_signals, operation_name="SeedBasedMaps.fit")

    unexpected_dims = [str(d) for d in seed_signals.dims if d not in ("time", "region")]
    if unexpected_dims:
        raise ValueError(
            f"seed_signals has unexpected dimensions {unexpected_dims}. "
            f"Only 'time' and an optional 'region' dimension are allowed."
        )

    if seed_signals.sizes["time"] != data.sizes["time"]:
        raise ValueError(
            f"seed_signals has {seed_signals.sizes['time']} timepoints but data has "
            f"{data.sizes['time']}. They must have the same number of timepoints."
        )

    if "time" in seed_signals.coords and "time" in data.coords:
        try:
            validate_matching_coordinates(seed_signals, data, "time")
        except ValueError as exc:
            raise ValueError(
                "seed_signals time coordinates do not match data time coordinates."
            ) from exc


class SeedBasedMaps(BaseEstimator):
    """Seed-based functional connectivity maps from fUSI data.

    Computes voxel-wise Pearson correlation maps between one or more seed region signals
    and every voxel in a VoxelData array.

    Two ways to supply the seed signal are supported:

    - **Mask-based** (`seed_masks`): integer label maps are passed and the seed signals
      are extracted from the (optionally cleaned) data via
      [`extract_with_labels`][voxeldata.extract.labels.extract_with_labels]. Signal cleaning
      via [`clean`][confusius.signal.clean] is applied to the full data array *before*
      seed extraction so that both the seed signal and the per-voxel signals are
      preprocessed consistently.
    - **Signal-based** (`seed_signals`): pre-computed `(time, region)` seed signals are
      provided directly. In this case extraction is skipped entirely and the supplied
      signals are correlated against the (optionally cleaned) data.  This is useful when
      the seed signal has been computed externally or originates from a different
      modality.

    Exactly one of `seed_masks` or `seed_signals` must be provided.

    Parameters
    ----------
    seed_masks : xarray.DataArray, optional
        Integer label maps defining the seed region(s). Two formats are accepted (same
        as [`extract_with_labels`][voxeldata.extract.labels.extract_with_labels]):

        - **Flat label map**: spatial dims only, e.g. `(k, j, i)`.
          Background voxels are `0`; each unique non-zero integer is a
          separate seed region.
        - **Stacked mask format**: leading `mask` dim followed by spatial
          dims, e.g. `(mask, k, j, i)`.  Each layer has values in `{0,
          region_id}` and regions may overlap.

        A boolean mask can be used by converting it first: `mask.astype(int)`. Mutually
        exclusive with `seed_signals`.
    seed_signals : xarray.DataArray, optional
        Pre-computed seed signals with a `time` dimension and an optional `region`
        dimension.  When provided, seed extraction from the data is skipped and these
        signals are used directly to compute Pearson correlations. `clean_kwargs` is
        still applied to the *data* array before computing correlations, but the seed
        signals themselves are used as-is. Mutually exclusive with `seed_masks`.
    labels_reduction : {"mean", "sum", "median", "min", "max", "var", "std"}, \
            default: "mean"
        Aggregation function applied across voxels within each seed region when
        extracting seed signals from `seed_masks`.  Ignored when `seed_signals` is
        provided.
    clean_kwargs : dict, optional
        Keyword arguments forwarded to [`clean`][confusius.signal.clean]. Cleaning is
        applied before computing correlations. If `mask` is provided, cleaning is
        applied to the masked `(time, space)` signals for efficiency. If not provided,
        no cleaning is applied.

        !!! warning "Chunking along time"
            Any operation in `clean_kwargs` that involves detrending or filtering
            requires the `time` dimension to be un-chunked. Rechunk your data before
            calling `fit`: `data.chunk({'time': -1})`.

    mask : xarray.DataArray, optional
        Boolean spatial mask selecting which voxels are included in the correlation
        computation. When provided, voxel signals are first extracted with
        [`extract_with_mask`][voxeldata.extract.mask.extract_with_mask], so cleaning and
        correlation are computed only on masked voxels. Output maps retain the full
        spatial geometry, with voxels outside the mask set to `0`.

    Attributes
    ----------
    seed_signals_ : (time, region) xarray.DataArray
        Extracted (and cleaned) seed region signals when `seed_masks` is used, or the
        supplied signals (possibly transposed to `(time, region)` order) when
        `seed_signals` is used. Set after
        [`fit`][confusius.connectivity.SeedBasedMaps.fit].
    maps_ : (region, ...) xarray.DataArray
        Voxel-wise Pearson r maps, one per seed region, set after
        [`fit`][confusius.connectivity.SeedBasedMaps.fit]. `region` is the leading
        dimension; the remaining dimensions match the spatial dimensions of the data
        passed to [`fit`][confusius.connectivity.SeedBasedMaps.fit]. If a single region
        is present the `region` dimension is squeezed out. `attrs["cmap"]` is set to
        `"berlin"`, `attrs["norm"]` to `Normalize(vmin=-1, vmax=1)`, and
        `attrs["long_name"]` to `"Pearson r"` so that plotting functions pick up
        sensible defaults automatically.

    Examples
    --------
    Mask-based usage: two seed regions from a flat integer label map.

    >>> import numpy as np
    >>> import xarray as xr
    >>> from confusius.connectivity import SeedBasedMaps
    >>> from confusius.xarray import create_voxeldata
    >>>
    >>> rng = np.random.default_rng(0)
    >>> data = create_voxeldata(
    ...     rng.standard_normal((200, 1, 10, 20)),
    ...     dims=("time", "k", "j", "i"),
    ...     dt=0.1,
    ...     spacing=(1.0, 1.0, 1.0),
    ... )
    >>>
    >>> labels = create_voxeldata(
    ...     np.zeros((1, 10, 20), dtype=int),
    ...     dims=("k", "j", "i"),
    ...     spacing=(1.0, 1.0, 1.0),
    ... )
    >>> labels[:, :3, :] = 1   # Region 1: first 3 j-slices.
    >>> labels[:, 3:6, :] = 2  # Region 2: next 3 j-slices.
    >>>
    >>> mapper = SeedBasedMaps(seed_masks=labels)
    >>> mapper.fit(data)
    SeedBasedMaps(seed_masks=...)
    >>> mapper.maps_.dims
    ('region', 'k', 'j', 'i')
    >>> mapper.maps_.coords["region"].values
    array([1, 2])
    >>>
    >>> # Single seed from a boolean mask converted to integer.
    >>> mask = create_voxeldata(
    ...     np.zeros((1, 10, 20), dtype=bool),
    ...     dims=("k", "j", "i"),
    ...     spacing=(1.0, 1.0, 1.0),
    ... )
    >>> mask[:, :3, :] = True
    >>> mapper_single = SeedBasedMaps(seed_masks=mask.astype(int))
    >>> mapper_single.fit(data)
    SeedBasedMaps(seed_masks=...)
    >>> mapper_single.maps_.dims  # region dim is squeezed for a single seed
    ('k', 'j', 'i')

    Signal-based usage: provide seed signals directly.

    >>> seed_signal = xr.DataArray(
    ...     rng.standard_normal(200),
    ...     dims=["time"],
    ...     coords={"time": np.arange(200) * 0.1},
    ... )
    >>> mapper_sig = SeedBasedMaps(seed_signals=seed_signal)
    >>> mapper_sig.fit(data)
    SeedBasedMaps(seed_signals=...)
    >>> mapper_sig.maps_.dims  # single signal, region dim squeezed
    ('k', 'j', 'i')
    """

    def __init__(
        self,
        *,
        seed_masks: xr.DataArray | None = None,
        seed_signals: xr.DataArray | None = None,
        labels_reduction: Literal[
            "mean", "sum", "median", "min", "max", "var", "std"
        ] = "mean",
        clean_kwargs: dict | None = None,
        mask: xr.DataArray | None = None,
    ) -> None:
        self.seed_masks = seed_masks
        self.seed_signals = seed_signals
        self.labels_reduction = labels_reduction
        self.clean_kwargs = clean_kwargs
        self.mask = mask

    def fit(self, X: xr.DataArray, y: None = None) -> SeedBasedMaps:
        """Compute the seed-based correlation maps.

        Parameters
        ----------
        X : (time, ...) xarray.DataArray
            VoxelData array to estimate seed-based maps from. Must have
            a `time` dimension. The spatial dimensions must be compatible with `seed_masks` when
            using mask-based seeding.

            !!! warning "Chunking along time"
                The `time` dimension must NOT be chunked when `clean_kwargs` includes
                detrending or filtering steps. Rechunk first: `X.chunk({'time': -1})`.

        y : None, optional
            Ignored. Present for sklearn API compatibility.

        Returns
        -------
        SeedBasedMaps
            Fitted estimator.

        Raises
        ------
        ValueError
            If neither or both of `seed_masks` and `seed_signals` are provided, if `X`
            has no `time` dimension, fewer than 2 timepoints, or if the `time` dimension
            is chunked when required. When `seed_signals` is provided: also raised if it
            has unexpected dimensions, a `time` size that differs from `X`, or `time`
            coordinates that do not match `X`.
        TypeError
            If `seed_masks` is not an integer-dtype DataArray.
        """
        if self.seed_masks is None and self.seed_signals is None:
            raise ValueError(
                "Exactly one of 'seed_masks' or 'seed_signals' must be provided, "
                "but neither was given."
            )
        if self.seed_masks is not None and self.seed_signals is not None:
            raise ValueError(
                "Exactly one of 'seed_masks' or 'seed_signals' must be provided, "
                "but both were given."
            )

        X = canonicalize_voxeldata(X, require_time=True)

        if self.seed_masks is not None:
            self.seed_masks = canonicalize_voxeldata(self.seed_masks, allow_pose=False)
            validate_labels(self.seed_masks, X, "seed_masks")
        else:
            # self.seed_signals is not None, guaranteed by the mutual-exclusivity check
            # above.
            assert self.seed_signals is not None
            _validate_seed_signals(self.seed_signals, X)

        if self.mask is not None:
            self.mask = canonicalize_voxeldata(
                self.mask, allow_pose=False, allow_extra_dims=False
            )
            validate_mask(self.mask, X, "mask")
            # unmask takes space transforms from the mask; a mask built without them
            # must not strip the data's from the maps.
            reconstruction_mask = use_transforms_like(self.mask, X)

        if self.mask is not None:
            X_masked = extract_with_mask(X, self.mask)
            X_for_corr = (
                clean(X_masked, **self.clean_kwargs)
                if self.clean_kwargs is not None
                else X_masked
            )
        else:
            X_for_corr = (
                clean(X, **self.clean_kwargs) if self.clean_kwargs is not None else X
            )

        if self.seed_masks is not None:
            if self.mask is not None:
                extracted = _extract_with_labels_from_masked_space(
                    X_for_corr,
                    self.seed_masks,
                    self.mask,
                    reduction=self.labels_reduction,
                )
            else:
                extracted = extract_with_labels(
                    X_for_corr, self.seed_masks, reduction=self.labels_reduction
                )
        else:
            # self.seed_signals is not None, guaranteed by the mutual-exclusivity check
            # above.
            assert self.seed_signals is not None
            extracted = self.seed_signals

        if extracted.dims[0] != "time":
            extracted = extracted.transpose("time", ...)

        # _compute_correlation_maps must always receive a 2D input.
        if extracted.ndim == 1:
            extracted = extracted.expand_dims("region", axis=1)

        self.seed_signals_ = extracted

        maps_masked = _compute_correlation_maps(X_for_corr, extracted)
        maps = (
            unmask(maps_masked, reconstruction_mask, fill_value=0.0)
            if self.mask is not None
            else maps_masked
        )

        if maps.sizes.get("region", 0) == 1:
            maps = maps.isel(region=0, drop=False)

        # Annotate with display defaults so plotting functions pick them up without
        # requiring the caller to pass cmap/vmin/vmax explicitly.
        maps.attrs.update(
            {
                "long_name": "Pearson r",
                "cmap": "berlin",
                "norm": Normalize(vmin=-1.0, vmax=1.0),
            }
        )

        self.maps_: xr.DataArray = maps
        return self

    def __sklearn_is_fitted__(self) -> bool:
        """Check whether the estimator has been fitted."""
        return hasattr(self, "maps_")


def _extract_with_labels_from_masked_space(
    data: xr.DataArray,
    labels: xr.DataArray,
    mask: xr.DataArray,
    reduction: Literal["mean", "sum", "median", "min", "max", "var", "std"],
) -> xr.DataArray:
    """Extract region signals from masked `(time, space)` data without unmasking."""
    spatial_dims = tuple(str(d) for d in mask.dims)
    labels_spatial_dims = tuple(str(d) for d in labels.dims if d != "mask")
    if set(labels_spatial_dims) != set(spatial_dims):
        raise ValueError(
            "labels spatial dimensions must match mask dimensions for masked "
            f"extraction. Expected {spatial_dims}, got {labels_spatial_dims}."
        )

    # Regions are selected with host indexers, which every backend of `data` accepts,
    # whereas CuPy rejects conditions living on another device.
    labels, mask = move_to_host(labels), move_to_host(mask)

    # `fit` checked both grids; the plain variable skips alignment, which requires
    # identical space transforms.
    if "mask" in labels.dims:
        labels_masked = labels.where(mask.variable, other=0).transpose(
            "mask", *spatial_dims
        )
        labels_masked = labels_masked.stack(space=list(spatial_dims))
        labels_masked = labels_masked.sel(space=data.coords["space"])

        region_signals: list[xr.DataArray] = []
        region_names: list[object] = []
        for i in range(labels_masked.sizes["mask"]):
            layer = labels_masked.isel(mask=i)
            selected = data.isel(space=to_numpy(layer.data) != 0)
            region_signals.append(getattr(selected, reduction)(dim="space"))
            region_names.append(labels_masked.coords["mask"].values[i])

        return (
            xr.concat(region_signals, dim="region")
            .assign_coords(region=region_names)
            .transpose("time", "region")
        )

    labels_masked = labels.where(mask.variable, other=0).transpose(*spatial_dims)
    labels_masked = labels_masked.stack(space=list(spatial_dims))
    labels_masked = labels_masked.sel(space=data.coords["space"])

    labels_values = to_numpy(labels_masked.data)
    region_ids = np.unique(labels_values)
    region_ids = region_ids[region_ids != 0]
    region_signals = [
        getattr(data.isel(space=labels_values == region_id), reduction)(dim="space")
        for region_id in region_ids
    ]
    return (
        xr.concat(region_signals, dim="region")
        .assign_coords(region=region_ids)
        .transpose("time", "region")
    )


def _compute_correlation_maps(
    data: xr.DataArray,
    seed_signals: xr.DataArray,
) -> xr.DataArray:
    """Compute one Pearson r map per seed region.

    Uses native xarray/Dask operations (mean, dot, sum) over the `time`
    dimension only; no stacking of spatial dims required.

    Parameters
    ----------
    data : (time, ...) xarray.DataArray
        Clean fUSI data.
    seed_signals : (time, region) xarray.DataArray
        Extracted seed signals.

    Returns
    -------
    (region, ...) xarray.DataArray
        Pearson r maps with `region` as the leading dimension.
    """
    spatial_dims = [str(d) for d in data.dims if d != "time"]

    data_c = data - data.mean("time")
    seeds_c = seed_signals - seed_signals.mean("time")

    # Dot product over time gives (*spatial_dims, region).
    numerator = xr.dot(data_c, seeds_c, dim="time")

    data_norm = np.sqrt((data_c**2).sum("time"))  # (*spatial_dims,)
    seeds_norm = np.sqrt((seeds_c**2).sum("time"))  # (region,)

    # A zero norm means an all-zero centered series, hence a zero numerator: dividing
    # by one there gives r = 0 without a scalar fill, which Dask arrays of CuPy chunks
    # reject in `xr.where`.
    denominator = data_norm * seeds_norm
    r = numerator / (denominator + (denominator == 0))

    return r.transpose("region", *spatial_dims)
