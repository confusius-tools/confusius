"""Utilities for processing beamformed IQ data."""

import warnings
from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING, Any, Concatenate, Literal, cast

import numpy as np
import numpy.typing as npt
import xarray as xr
from voxeldata.coordinates import get_representative_step

from confusius._utils.backends import get_array_modules
from confusius._utils.filtering import (
    design_butterworth_filter,
    validate_sos_filter_length,
)
from confusius._utils.stack import find_stack_level
from confusius.iq._utils import (
    ensure_iq_voxeldata,
    get_chunked_iq_data,
    get_clutter_filtered_dtype,
    get_clutter_mask,
    resolve_iq_window,
)
from confusius.iq.clutter_filters import (
    clutter_filter_butterworth,
    clutter_filter_svd_from_cumulative_energy,
    clutter_filter_svd_from_energy,
    clutter_filter_svd_from_indices,
)
from confusius.timing import (
    TIMING_REFERENCE_FACTORS,
    VolumeAcquisitionReference,
    convert_time_reference,
    get_representative_time_step,
    get_time_coord_to_seconds_factor,
)
from confusius.xarray import create_voxeldata

if TYPE_CHECKING:
    import dask.array as da


def _format_clutter_filter_spec(
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ],
    low_cutoff: float | None,
    high_cutoff: float | None,
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
) -> str:
    """Format a human-readable BIDS clutter filter specification.

    Parameters
    ----------
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}
        Clutter filter family.
    low_cutoff : int or float or None
        Lower filter cutoff, when applicable.
    high_cutoff : int or float or None
        Upper filter cutoff, when applicable.
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        SVD solver, named in the specification unless it is the default or the
        filter is Butterworth.

    Returns
    -------
    str
        Human-readable clutter filter specification suitable for the fUSI-BIDS
        `ClutterFilters` field.
    """
    labels = {
        "svd_indices": "Index-based SVD",
        "svd_energy": "Energy-based SVD",
        "svd_cumulative_energy": "Cumulative energy SVD",
        "butterworth": "Butterworth",
    }
    label = labels[filter_method]
    if filter_method != "butterworth" and svd_solver != "evd_double":
        label = f"{label} ({svd_solver} solver)"

    if low_cutoff is None and high_cutoff is None:
        return label

    low = "-inf" if low_cutoff is None else f"{low_cutoff:g}"
    high = "+inf" if high_cutoff is None else f"{high_cutoff:g}"
    closing = "[" if filter_method == "svd_indices" else "]"
    return f"{label} [{low}, {high}{closing}"


def _attach_iq_output_geometry(
    result: "np.ndarray | da.Array",
    iq: xr.DataArray,
    *,
    name: str,
    time: xr.DataArray,
    attrs: dict[str, Any],
) -> xr.DataArray:
    """Build a processed-IQ output DataArray, carrying over `iq`'s voxel-to-world geometry.

    Processing only ever resamples the `time` axis (via sliding windows); the spatial
    voxel labels, grid affine, units, and space transforms are copied from `iq`.

    Parameters
    ----------
    result : numpy.ndarray or dask.array.Array
        Output array with dims matching `iq.dims`, spatial sizes matching `iq`, and a
        (possibly different) `time` size matching `time`.
    iq : xarray.DataArray
        Source IQ data the output derives its spatial geometry from.
    name : str
        Name for the output DataArray.
    time : xarray.DataArray
        Output `time` coordinate.
    attrs : dict[str, Any]
        Attributes for the output DataArray.

    Returns
    -------
    xarray.DataArray
        Output DataArray with `iq`'s voxel-to-world geometry (native voxel dims and
        derived world coordinates) reattached.
    """
    return create_voxeldata(
        result,
        dims=tuple(str(dim) for dim in iq.dims),
        dt=time.attrs["volume_acquisition_duration"],
        t0=float(np.asarray(time.values)[0]),
        pose=iq.coords["pose"] if "pose" in iq.dims else None,
        k=iq.coords["k"],
        j=iq.coords["j"],
        i=iq.coords["i"],
        voxel_to_world=iq.vd.voxel_to_world,
        transforms=iq.vd.transforms,
        units=iq.vd.world_units,
        name=name,
        attrs=attrs,
    ).assign_coords(time=time)


def _normalize_spatial_kernel(
    spatial_kernel: int | tuple[int, int, int] | list[int],
    spatial_shape: tuple[int, int, int] | None = None,
) -> tuple[int, int, int]:
    """Return a validated `(k, j, i)` median-filter kernel.

    Parameters
    ----------
    spatial_kernel : int or tuple[int, int, int] or list[int]
        Median-filter kernel size as a scalar or explicit `(k, j, i)` sizes.
    spatial_shape : tuple[int, int, int], optional
        Spatial data shape used to clip each kernel axis to the available size. An
        even size is then rounded down instead of up when rounding up would exceed
        the axis.

    Returns
    -------
    tuple[int, int, int]
        Validated odd kernel sizes for `(k, j, i)`.

    Raises
    ------
    ValueError
        If `spatial_kernel` is not a positive int or a length-3 sequence of positive
        ints.
    """
    if isinstance(spatial_kernel, int):
        kernel = (spatial_kernel, spatial_kernel, spatial_kernel)
    elif len(spatial_kernel) == 3 and all(
        isinstance(size, int) for size in spatial_kernel
    ):
        kernel = tuple(spatial_kernel)
    else:
        raise ValueError(
            "`spatial_kernel` must be a positive int or a length-3 sequence of positive ints."
        )

    if any(size < 1 for size in kernel):
        raise ValueError("`spatial_kernel` values must be positive.")

    odd_kernel: list[int] = []
    for axis, size in enumerate(kernel):
        dim = None if spatial_shape is None else spatial_shape[axis]
        if dim is not None:
            size = min(size, dim)
        if size % 2 == 0:
            # Round down when rounding up would exceed the axis: a kernel clipped to
            # an even axis size was rounded up past it, so SciPy's `medfilt` warned
            # that the kernel exceeded the volume extent.
            size = size + 1 if dim is None or size < dim else size - 1
        odd_kernel.append(size)
    return (odd_kernel[0], odd_kernel[1], odd_kernel[2])


def _get_filter_sampling_frequency(
    iq: xr.DataArray,
    *,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ],
    window_width: int,
    window_stride: int,
    low_cutoff: float | None,
    high_cutoff: float | None,
    butterworth_order: int,
    butterworth_padtype: str | None,
    butterworth_padlen: int | None,
) -> float | None:
    """Return a sampling frequency, validating Butterworth windows and settings.

    Parameters
    ----------
    iq : xarray.DataArray
        Input IQ VoxelData array.
    filter_method : str
        Clutter filtering method.
    window_width : int
        Clutter window width in volumes.
    window_stride : int
        Clutter window stride in volumes.
    low_cutoff, high_cutoff : float, optional
        Filter cutoff frequencies, when using Butterworth filtering.
    butterworth_order : int
        Filter order, when using Butterworth filtering.
    butterworth_padtype : {"odd", "even", "constant", None}
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length. If not provided, uses SciPy's default.

    Returns
    -------
    float or None
        Sampling frequency in hertz, or `None` when spacing is undefined.

    Raises
    ------
    ValueError
        If Butterworth windows are not regularly sampled at one shared rate within
        a 1% relative tolerance, their cutoff frequencies or order are invalid, or
        they are too short for the filter's edge padding.
    """
    if filter_method == "butterworth":
        times = iq.coords["time"].values * get_time_coord_to_seconds_factor(iq)
        time_step, _ = get_representative_step(times[:window_width])
        for start in range(0, len(times) - window_width + 1, window_stride):
            if time_step is None or not np.allclose(
                np.diff(times[start : start + window_width]),
                time_step,
                rtol=1e-2,
                atol=0.0,
            ):
                raise ValueError(
                    "Butterworth clutter filtering requires a regularly sampled `time` "
                    "coordinate at the same sampling rate in every clutter window; "
                    f"invalid window starts at volume {start}."
                )
    else:
        time_step, _ = get_representative_time_step(iq, unit="s")
    fs = None if time_step is None else 1.0 / time_step
    if (
        filter_method == "butterworth"
        and fs is not None
        and (low_cutoff is not None or high_cutoff is not None)
    ):
        sos = design_butterworth_filter(fs, low_cutoff, high_cutoff, butterworth_order)
        validate_sos_filter_length(
            window_width, sos, butterworth_padtype, butterworth_padlen
        )
    return fs


def _summarize_window_duration(
    durations: npt.NDArray,
    *,
    description: str,
    uniformity_tolerance: float = 1e-2,
) -> float:
    """Return a representative window duration for metadata.

    When output windows have slightly or substantially different durations, metadata
    fields can only store a single representative value. In that case the median window
    duration is used and a warning is emitted.

    Parameters
    ----------
    durations : array_like
        Durations of the output windows, in coordinate units.
    description : str
        Description of the duration being summarized, used in the warning message if
        durations are not uniform.
    uniformity_tolerance : float, default: 1e-2
        Maximum allowed per-interval relative deviation from the median duration. Each
        duration must satisfy `|duration - median| <= uniformity_tolerance * |median|`
        for the durations to be considered uniform.

    Returns
    -------
    float
        Representative window duration. If durations are uniform within the specified
        tolerance, returns the common duration. Otherwise, returns the median duration
        and emits a warning.
    """
    if durations.size == 1:
        return float(durations[0])

    median = float(np.median(durations))
    is_uniform = bool(
        np.allclose(durations, median, rtol=uniformity_tolerance, atol=0.0)
    )

    if not is_uniform:
        warnings.warn(
            f"{description} varies across output windows. Storing the median duration "
            "in `time.attrs['volume_acquisition_duration']`.",
            stacklevel=find_stack_level(),
        )

    return median


def _compute_clutter_filter_window_metadata(
    iq: xr.DataArray, *, clutter_window_width: int, clutter_window_stride: int
) -> tuple[float, float]:
    """Compute representative clutter-filter window duration and stride metadata.

    Parameters
    ----------
    iq : xarray.DataArray
        Input IQ data.
    clutter_window_width : int
        Width of the clutter-filter window, in volumes.
    clutter_window_stride : int
        Stride of the clutter-filter window, in volumes.

    Returns
    -------
    clutter_window_duration : float
        Representative clutter-filter window duration in the input time-coordinate
        units.
    clutter_window_stride_duration : float
        Representative clutter-filter window stride in the input time-coordinate
        units.
    """
    iq_time_reference = iq.time.volume_acquisition_reference
    iq_volume_duration = iq.time.volume_acquisition_duration
    iq_volume_timings = np.asarray(iq.coords["time"].values)
    window_starts = convert_time_reference(
        iq_volume_timings,
        iq_volume_duration,
        from_reference=iq_time_reference,
        to_reference="start",
    )

    n_outer_windows = (
        len(iq_volume_timings) - clutter_window_width
    ) // clutter_window_stride + 1
    outer_starts = np.arange(n_outer_windows) * clutter_window_stride
    outer_ends = outer_starts + clutter_window_width - 1

    clutter_window_durations = (
        iq_volume_timings[outer_ends]
        - iq_volume_timings[outer_starts]
        + iq_volume_duration
    )
    clutter_window_duration = _summarize_window_duration(
        clutter_window_durations, description="Clutter filter window duration"
    )

    if n_outer_windows > 1:
        clutter_window_stride_duration = _summarize_window_duration(
            np.diff(window_starts[outer_starts]),
            description="Clutter filter window stride",
        )
    else:
        time_step, _ = get_representative_time_step(iq)
        if time_step is None:
            clutter_window_stride_duration = clutter_window_stride * iq_volume_duration
        else:
            clutter_window_stride_duration = clutter_window_stride * time_step

    return clutter_window_duration, float(clutter_window_stride_duration)


def compute_processed_volume_timings(
    iq: xr.DataArray,
    *,
    clutter_window_width: int,
    clutter_window_stride: int,
    inner_window_width: int,
    inner_window_stride: int,
    processed_time_reference: VolumeAcquisitionReference | None = None,
) -> tuple[npt.NDArray[np.floating], npt.NDArray[np.floating]]:
    """Compute timings from processing input IQ volumes with nested sliding windows.

    The IQ processing functions
    [`process_iq_to_power_doppler`][confusius.iq.process_iq_to_power_doppler] and
    [`process_iq_to_axial_velocity`][confusius.iq.process_iq_to_axial_velocity] use
    nested sliding windows:

    1. **Outer windows** (clutter filtering): Defined by `clutter_window_width` and
       `clutter_window_stride`.
    2. **Inner windows** (Doppler/velocity): Within each outer window, defined by
       `inner_window_width` and `inner_window_stride`.

    This function computes timings and durations for the output volumes corresponding to
    the inner windows, based on the input IQ timing metadata and the windowing
    parameters.

    Parameters
    ----------
    iq : xarray.DataArray
        Input IQ data. Timing information is read from `iq.coords["time"]` and its
        attributes.
    clutter_window_width : int
        Width of the outer (clutter filtering) window, in volumes.
    clutter_window_stride : int
        Stride of the outer window, in volumes.
    inner_window_width : int
        Width of the inner (Doppler/velocity) window, in volumes.
    inner_window_stride : int
        Stride of the inner window, in volumes.
    processed_time_reference : {"start", "center", "end"}, optional
        Which point of the output window bin to use as the output timings:

        - `"start"`: Start of the first volume's bin (onset).
        - `"center"`: Midpoint of the full window bin.
        - `"end"`: End of the last volume's bin.

        If not provided, the input `volume_acquisition_reference` is reused.

    Returns
    -------
    output_timings : numpy.ndarray
        Timings for each output volume, in the same units as `iq.coords["time"]`.
    output_durations : numpy.ndarray
        Duration of each output window, in the same units as `iq.coords["time"]`.

    Raises
    ------
    ValueError
        If `processed_time_reference` is not one of `"start"`, `"center"`, or `"end"`.

    Examples
    --------
    >>> import numpy as np
    >>> import xarray as xr
    >>> from confusius.iq import compute_processed_volume_timings
    >>> from confusius.xarray import create_voxeldata
    >>> # 100 volumes at 10 Hz, volume_duration = 0.1 s
    >>> iq = create_voxeldata(
    ...     np.ones((100, 1, 1, 1), dtype=np.complex128),
    ...     dims=("time", "k", "j", "i"),
    ...     time=xr.DataArray(
    ...         np.arange(100) * 0.1,
    ...         dims=("time",),
    ...         attrs={
    ...             "units": "s",
    ...             "volume_acquisition_duration": 0.1,
    ...             "volume_acquisition_reference": "start",
    ...         },
    ...     ),
    ...     spacing=(1.0, 1.0, 1.0),
    ...     origin=(0.0, 0.0, 0.0),
    ... )
    >>> output_timings, output_durations = compute_processed_volume_timings(
    ...     iq,
    ...     clutter_window_width=50,
    ...     clutter_window_stride=50,
    ...     inner_window_width=25,
    ...     inner_window_stride=25,
    ...     processed_time_reference="center",
    ... )
    >>> output_timings
    array([1.25, 3.75, 6.25, 8.75])
    >>> output_durations
    array([2.5, 2.5, 2.5, 2.5])
    """
    iq = ensure_iq_voxeldata(iq)

    iq_time_reference = iq.time.volume_acquisition_reference
    if processed_time_reference is None:
        processed_time_reference = iq_time_reference
    iq_volume_duration = iq.time.volume_acquisition_duration
    iq_volume_timings = np.asarray(iq.coords["time"].values)

    if processed_time_reference not in TIMING_REFERENCE_FACTORS:
        raise ValueError(
            "Unknown processed_time_reference: "
            f"{processed_time_reference!r}. Must be 'start', 'center', or 'end'."
        )

    window_starts = convert_time_reference(
        iq_volume_timings,
        iq_volume_duration,
        from_reference=iq_time_reference,
        to_reference="start",
    )

    clutter_window_width, clutter_window_stride, n_outer_windows = resolve_iq_window(
        len(iq_volume_timings),
        clutter_window_width,
        clutter_window_stride,
        name_prefix="clutter_",
    )
    inner_window_width, inner_window_stride, n_inner_windows = resolve_iq_window(
        clutter_window_width,
        inner_window_width,
        inner_window_stride,
        name_prefix="inner_",
        limit_name="`clutter_window_width`",
    )

    outer_starts = np.arange(n_outer_windows) * clutter_window_stride
    inner_offsets = np.arange(n_inner_windows) * inner_window_stride

    # Timings of the first and last IQ volumes in each inner window. Shape:
    # (n_outer_windows, n_inner_windows), then flatten.
    inner_window_first_volume_indices = (
        outer_starts[:, np.newaxis] + inner_offsets[np.newaxis, :]
    ).ravel()
    inner_window_last_volume_indices = (
        inner_window_first_volume_indices + inner_window_width - 1
    )

    inner_window_first_volume_timings = iq_volume_timings[
        inner_window_first_volume_indices
    ]
    inner_window_last_volume_timings = iq_volume_timings[
        inner_window_last_volume_indices
    ]

    inner_window_durations = (
        inner_window_last_volume_timings
        - inner_window_first_volume_timings
        + iq_volume_duration
    )

    # Recover the onset from whatever reference the input timings use, then apply the
    # requested output reference within the actual window span. The span is based on the
    # observed first/last timing plus one volume duration, so it remains correct when
    # there is dead time between acquisitions.
    output_timings = convert_time_reference(
        window_starts[inner_window_first_volume_indices],
        inner_window_durations,
        from_reference="start",
        to_reference=processed_time_reference,
    )
    return output_timings, inner_window_durations


def process_iq_block_with_clutter_filter(
    block: npt.NDArray,
    process_block_func: Callable[Concatenate[npt.NDArray, ...], npt.NDArray],
    *,
    clutter_mask: npt.NDArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    window_width: int | None = None,
    window_stride: int | None = None,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ] = "svd_indices",
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
    fs: float | None = None,
    butterworth_order: int = 4,
    butterworth_padtype: str | None = "odd",
    butterworth_padlen: int | None = None,
    **kwargs: Any,
) -> npt.NDArray:
    """Process a block of IQ data into new volumes using clutter filtering.

    Four clutter filters are available (see `filter_method`). After clutter filtering,
    reduction is performed using a sliding window across volumes and a user-provided
    processing function (`process_block_func`).

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Array of complex IQ data.
    process_block_func : callable
        Function used to process a set of IQ volumes into a single volume.
        `process_block_func` must accept a `(time, k, j, i)` array of complex IQ
        data as first argument and return a `(k, j, i)` array corresponding to the
        processed volume. `process_block_func` may accept additional arguments
        provided via `kwargs`, but must ignore any extra keyword arguments. Note that
        `fs` will be passed to `process_block_func`.
        The array it receives is a view of the clutter-filtered block, which is
        `block` itself when the filter is a no-op, and overlaps the next window's
        view when `window_stride` is smaller than `window_width`.
        `process_block_func` must therefore not modify it in place.
    clutter_mask : (k, j, i) numpy.ndarray, optional
        Boolean mask to define clutter regions. Only used by SVD-based clutter filters
        to compute clutter vectors from masked voxels. If not provided, all voxels are
        used.
    low_cutoff : int or float, optional
        Low cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the lower bound of the range is used.
    high_cutoff : int or float, optional
        High cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the upper bound of the range is used.
    window_width : int, optional
        Width of the sliding window. If not provided, the window width will be set to
        the number of IQ volumes.
    window_stride : int, optional
        Stride of the sliding window. If not provided, `window_stride` will be set to
        `window_width`.
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}, \
            default: "svd_indices"
        `"svd_indices"`:
            By default, `filter_method` is `"svd_indices"` to use a static SVD clutter
            filter based on singular vector indices. Assuming singular vectors in
            decreasing singular value order, singular vectors with indices outside
            `[low_cutoff, high_cutoff[` are regressed out.

        `"svd_energy"`:
            The `"svd_energy"` clutter filter is an adaptive SVD clutter filter based
            on singular vector energy. Singular vectors with energy outside
            `[low_cutoff, high_cutoff]` are regressed out.

        `"svd_cumulative_energy"`:
            The `"svd_cumulative_energy"` clutter filter is an adaptive SVD clutter filter
            based on singular vector cumulative energy. Singular vectors with cumulative
            energy outside `[low_cutoff, high_cutoff]` are regressed out.

        `"butterworth"`:
            The `"butterworth"` clutter filter uses a Butterworth low-pass, high-pass,
            or band-pass filter.
    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How SVD clutter filters compute singular vectors. Ignored by the Butterworth
        filter. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.
    fs : float, optional
        When using the Butterworth clutter filter, the sampling frequency, in hertz.
    butterworth_order : int, default: 4
        When using the Butterworth clutter filter, the order of the filter.
    butterworth_padtype : {"odd", "even", "constant", None}, default: "odd"
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.
    **kwargs
        Additional keyword arguments passed to `process_block_func`.

    Returns
    -------
    (windows, k, j, i) numpy.ndarray
        The computed volumes, with `windows` the number of sliding windows used.

    Raises
    ------
    ValueError
        If `block` is not 4D, if a Butterworth cutoff is specified without `fs`, if
        `filter_method` is `"svd_indices"` and `low_cutoff`/`high_cutoff` are not both
        integers or `None`, or if `filter_method` is not one of `"svd_indices"`,
        `"svd_energy"`, `"svd_cumulative_energy"`, or `"butterworth"`.
    """
    if block.ndim != 4:
        raise ValueError(f"'block' must be 4D, got {block.ndim}D")

    window_width, window_stride, _ = resolve_iq_window(
        block.shape[0], window_width, window_stride
    )

    if filter_method == "butterworth":
        if low_cutoff is None and high_cutoff is None:
            filtered_block = block
        else:
            if fs is None:
                raise ValueError(
                    "When using the Butterworth clutter filter, the sampling frequency "
                    "must be provided."
                )
            filtered_block = clutter_filter_butterworth(
                block,
                fs=fs,
                low_cutoff=low_cutoff,
                high_cutoff=high_cutoff,
                order=butterworth_order,
                padtype=butterworth_padtype,
                padlen=butterworth_padlen,
            )
    elif filter_method == "svd_indices":
        if not (
            (isinstance(low_cutoff, int) or low_cutoff is None)
            and (isinstance(high_cutoff, int) or high_cutoff is None)
        ):
            raise ValueError(
                "When using the static SVD clutter filter, low and high cutoffs must "
                "both be integers or None."
            )

        filtered_block = clutter_filter_svd_from_indices(
            block,
            mask=clutter_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            svd_solver=svd_solver,
        )
    elif filter_method == "svd_energy":
        filtered_block = clutter_filter_svd_from_energy(
            block,
            mask=clutter_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            svd_solver=svd_solver,
        )
    elif filter_method == "svd_cumulative_energy":
        filtered_block = clutter_filter_svd_from_cumulative_energy(
            block,
            mask=clutter_mask,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            svd_solver=svd_solver,
        )
    else:
        raise ValueError(f"Unknown clutter filter method: {filter_method}.")

    volumes = np.stack(
        [
            process_block_func(filtered_block[i : i + window_width], fs=fs, **kwargs)
            for i in range(0, block.shape[0] - window_width + 1, window_stride)
        ],
        axis=0,
    )

    return volumes


def compute_power_doppler_volume(
    block: npt.NDArray,
    *,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ] = "svd_indices",
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
    clutter_mask: npt.NDArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    fs: float | None = None,
    butterworth_order: int = 4,
    butterworth_padtype: str | None = "odd",
    butterworth_padlen: int | None = None,
    doppler_window_width: int | None = None,
    doppler_window_stride: int | None = None,
) -> npt.NDArray:
    """Compute power Doppler volumes from beamformed IQ data.

    This function computes power Doppler volumes by first applying clutter filtering to
    remove tissue clutter, then averaging the squared magnitude of the filtered IQ data
    within sliding temporal windows.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}, \
            default: "svd_indices"
        Clutter filtering method to apply before power Doppler computation.

        - `"svd_indices"`: Static SVD filter using singular vector indices.
        - `"svd_energy"`: Adaptive SVD filter using singular vector energies.
        - `"svd_cumulative_energy"`: Adaptive SVD filter using cumulative energies.
        - `"butterworth"`: Butterworth frequency-domain filter.

    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How SVD clutter filters compute singular vectors. Ignored by the Butterworth
        filter. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.
    clutter_mask : (k, j, i) numpy.ndarray, optional
        Boolean mask to define clutter regions. Only used by SVD-based clutter filters
        to compute clutter vectors from masked voxels. If not provided, all voxels are
        used.
    low_cutoff : int or float, optional
        Low cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the lower bound of the range is used.
    high_cutoff : int or float, optional
        High cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the upper bound of the range is used.
    fs : float, optional
        When using the Butterworth clutter filter, sampling frequency in hertz.
    butterworth_order : int, default: 4
        Order of Butterworth filter. Effective order is doubled due to forward-backward
        filtering.
    butterworth_padtype : {"odd", "even", "constant", None}, default: "odd"
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.
    doppler_window_width : int, optional
        Width of the sliding temporal window for power Doppler integration, in volumes.
        If not provided, uses all available volumes.
    doppler_window_stride : int, optional
        Stride of the sliding temporal window, in volumes. If not provided, equals
        `doppler_window_width`.

    Returns
    -------
    (windows, k, j, i) numpy.ndarray
        Power Doppler volumes, where `windows` is the number of temporal sliding
        windows and `(k, j, i)` are spatial dimensions.
    """

    def process_block_func(block: npt.NDArray, **_: Any) -> npt.NDArray:
        """Compute power Doppler signals from an array of IQ data.

        Parameters
        ----------
        block : (time, k, j, i) numpy.ndarray
            Complex IQ data.
        **_
            Additional unused keyword arguments (absorbed and ignored).

        Returns
        -------
        (k, j, i) numpy.ndarray
            Power Doppler volume.
        """
        return np.mean(np.abs(block) ** 2, axis=0)

    return process_iq_block_with_clutter_filter(
        block=block,
        process_block_func=process_block_func,
        clutter_mask=clutter_mask,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
        window_width=doppler_window_width,
        window_stride=doppler_window_stride,
        filter_method=filter_method,
        svd_solver=svd_solver,
        fs=fs,
        butterworth_order=butterworth_order,
        butterworth_padtype=butterworth_padtype,
        butterworth_padlen=butterworth_padlen,
    )


def compute_bmode_volume(
    block: npt.NDArray,
    **_: Any,
) -> npt.NDArray:
    """Compute a B-mode volume from beamformed IQ data.

    This function computes a B-mode volume by averaging the magnitude of the IQ data
    across the temporal dimension. Unlike power Doppler, no clutter filtering is applied
    and the magnitude (not squared magnitude) is averaged.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    **_
        Additional unused keyword arguments (absorbed and ignored).

    Returns
    -------
    (1, k, j, i) numpy.ndarray
        B-mode volume, computed as the mean magnitude of the IQ data across time.
    """
    return np.mean(np.abs(block), axis=0)[np.newaxis]


def _validate_velocity_lag(lag: int, window_width: int) -> int:
    """Validate an autocorrelation lag against its integration window.

    Parameters
    ----------
    lag : int
        Temporal lag in volumes.
    window_width : int
        Integration window width in volumes.

    Returns
    -------
    int
        Lag as a Python integer for indexing and velocity scaling.

    Raises
    ------
    ValueError
        If the lag is not a positive integer smaller than the window width.
    """
    if (
        not isinstance(lag, (int, np.integer))
        or isinstance(lag, (bool, np.bool_))
        or not 0 < lag < window_width
    ):
        raise ValueError(
            "`lag` must be a positive integer smaller than the velocity window."
        )
    return int(lag)


def compute_axial_velocity_volume(
    block: npt.NDArray,
    fs: float,
    *,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ] = "svd_indices",
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
    clutter_mask: npt.NDArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    butterworth_order: int = 4,
    butterworth_padtype: str | None = "odd",
    butterworth_padlen: int | None = None,
    velocity_window_width: int | None = None,
    velocity_window_stride: int | None = None,
    lag: int = 1,
    spatial_kernel: int | tuple[int, int, int] | list[int] = 1,
    transmit_frequency: float = 15.625e6,
    beamforming_sound_velocity: float = 1540,
) -> npt.NDArray:
    """Compute axial velocity volumes from beamformed IQ data.

    This function computes axial blood flow velocity volumes by first applying clutter
    filtering to remove tissue signals, then estimating velocity using the Kasai
    autocorrelation method within sliding temporal windows. Axial velocity imaging
    measures blood flow velocity along the ultrasound beam direction.

    Parameters
    ----------
    block : (time, k, j, i) numpy.ndarray or cupy.ndarray
        Complex beamformed IQ data, where `time` is the temporal dimension and
        `(k, j, i)` are spatial dimensions.
    fs : float
        Volume sampling frequency in hertz.
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}, \
            default: "svd_indices"
        Clutter filtering method to apply before velocity computation.

        - `"svd_indices"`: Static SVD filter using singular vector indices
        - `"svd_energy"`: Adaptive SVD filter using singular vector energies
        - `"svd_cumulative_energy"`: Adaptive SVD filter using cumulative energies
        - `"butterworth"`: Butterworth frequency-domain filter

    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How SVD clutter filters compute singular vectors. Ignored by the Butterworth
        filter. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.
    clutter_mask : (k, j, i) numpy.ndarray, optional
        Boolean mask to define clutter regions. Only used by SVD-based clutter filters
        to compute clutter vectors from masked voxels. If not provided, all voxels are
        used.
    low_cutoff : int or float, optional
        Low cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the lower bound of the range is used.
    high_cutoff : int or float, optional
        High cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the upper bound of the range is used.
    butterworth_order : int, default: 4
        Order of Butterworth filter. Effective order is doubled due to forward-backward
        filtering.
    butterworth_padtype : {"odd", "even", "constant", None}, default: "odd"
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.
    velocity_window_width : int, optional
        Width of the sliding temporal window for velocity estimation, in volumes.
        If not provided, uses all available volumes.
    velocity_window_stride : int, optional
        Stride of the sliding temporal window, in volumes. If not provided, equals
        `velocity_window_width`.
    lag : int, default: 1
        Temporal lag in volumes for autocorrelation computation. Must be positive.
    spatial_kernel : int or tuple[int, int, int] or list[int], default: 1
        Size of the median filter kernel applied spatially to denoise. A scalar uses
        the same kernel size on all spatial axes; a length-3 sequence specifies
        `(k, j, i)` sizes directly. Values must be positive. Sizes are clipped to the
        volume, and even sizes are rounded up to the next odd size, or down when that
        would exceed the volume. If all sizes are `1`, no spatial filtering is
        applied.
    transmit_frequency : float, default: 15.625e6
        Ultrasound transmit frequency in hertz.
    beamforming_sound_velocity : float, default: 1540
        Speed of sound assumed during beamforming, in meters per second.

    Returns
    -------
    (windows, k, j, i) numpy.ndarray
        Axial velocity volumes, where `windows` is the number of temporal sliding
        windows and `(k, j, i)` are spatial dimensions. Velocity values are in meters
        per second.

    Notes
    -----
    The Kasai estimator computes velocity from the phase shift of the autocorrelation
    function between IQ volumes separated by `lag` volumes.
    """

    lag = _validate_velocity_lag(
        lag, block.shape[0] if velocity_window_width is None else velocity_window_width
    )

    def process_block_func(
        block: npt.NDArray,
        spatial_kernel: int | tuple[int, int, int] | list[int],
        lag: int,
        fs: float,
        transmit_frequency: float,
        beamforming_sound_velocity: float,
        **_,
    ) -> npt.NDArray:
        """Compute the Kasai estimator from an array of IQ data.

        Parameters
        ----------
        block : (time, k, j, i) numpy.ndarray
            Complex IQ data.
        spatial_kernel : int or tuple[int, int, int] or list[int]
            Size of the median filter kernel applied spatially to denoise. A scalar
            uses the same size on all spatial axes; a length-3 sequence specifies
            `(k, j, i)` sizes directly.
        lag : int
            Temporal lag in volumes for autocorrelation computation.
        fs : float
            Volume sampling frequency in hertz.
        transmit_frequency : float
            Ultrasound transmit frequency in hertz.
        beamforming_sound_velocity : float
            Speed of sound in the imaged medium, in meters per second.
        **_
            Additional unused keyword arguments (absorbed and ignored).

        Returns
        -------
        (k, j, i) numpy.ndarray
            Axial velocity volume in meters per second.
        """
        autocorrelation = cast("npt.NDArray", block[lag:] * np.conj(block[:-lag]))
        average_autocorrelation_phase = np.angle(autocorrelation.mean(axis=0))

        kernel_size = _normalize_spatial_kernel(spatial_kernel, block.shape[1:])
        if any(size > 1 for size in kernel_size):
            _, xp_scipy = get_array_modules(average_autocorrelation_phase)
            average_autocorrelation_phase = xp_scipy.signal.medfilt(
                average_autocorrelation_phase, kernel_size
            )

        return (
            average_autocorrelation_phase
            * fs
            * beamforming_sound_velocity
            / (4 * np.pi * transmit_frequency * lag)
        )

    return process_iq_block_with_clutter_filter(
        block=block,
        process_block_func=process_block_func,
        clutter_mask=clutter_mask,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
        window_width=velocity_window_width,
        window_stride=velocity_window_stride,
        filter_method=filter_method,
        svd_solver=svd_solver,
        butterworth_order=butterworth_order,
        butterworth_padtype=butterworth_padtype,
        butterworth_padlen=butterworth_padlen,
        fs=fs,
        transmit_frequency=transmit_frequency,
        spatial_kernel=spatial_kernel,
        lag=lag,
        beamforming_sound_velocity=beamforming_sound_velocity,
    )


def process_iq_blocks(
    iq: "da.Array",
    process_func: Callable[[npt.NDArray], npt.NDArray],
    *,
    output_shape: tuple[int, ...],
    output_dtype: npt.DTypeLike,
    window_width: int | None = None,
    window_stride: int | None = None,
    windows_per_task: int | None = None,
) -> "da.Array":
    """Process blocks of IQ data using sliding windows.

    This function applies a processing operation to IQ data using Dask. It uses
    `dask.array.map_blocks` for non-overlapping windows. When temporal overlap is
    required, it batches multiple sliding windows into each task, applies explicit
    overlap between batches, and runs `process_func` on each window within the batch.
    Graph construction does not read IQ samples or invoke `process_func`. Output
    metadata describes one window, independently of execution batching.

    !!! warning
        Depending on the window width and stride, some input volumes may be dropped if
        they do not fit into a complete window.

    Parameters
    ----------
    iq : (time, k, j, i) dask.array.Array
        Dask array of complex IQ data, with NumPy or CuPy chunks.
    process_func : callable
        Function accepting one `(window_volumes, k, j, i)` array of the input's
        chunk type and returning an array of that type with `output_shape` and
        `output_dtype`. Configure
        additional callback arguments with [`functools.partial`][functools.partial].
    output_shape : tuple[int, ...]
        Fixed shape returned by one callback on one temporal window. The leading
        axis is output time: `(2, k, j, i)` produces two time points per window;
        `(1, 2, k, j, i)` produces one time point with two component maps. All
        sizes must be positive integers. Non-temporal axis mapping is automatic.
    output_dtype : numpy.typing.DTypeLike
        Dtype returned by every callback invocation. This declares the dtype;
        it does not cast callback outputs.
    window_width : int, optional
        Width of the sliding temporal window, in volumes. If not provided, uses the
        chunk size along the first dimension.
    window_stride : int, optional
        Stride of the sliding temporal window, in volumes. Must be less than or equal
        to `window_width`. If not provided, equals `window_width`.
    windows_per_task : int, optional
        Requested number of outer windows per Dask task. If not provided, uses
        the minimum needed for temporal overlap. Smaller requests are increased
        to that minimum. Larger batches do not change scientific windows, but
        increase task memory and can reduce parallelism.

    Returns
    -------
    dask.array.Array
        Processed array.

    Raises
    ------
    ValueError
        If window sizes are invalid, no complete window fits, input sizes are
        unknown, output sizes are invalid, or a callback returns the wrong shape.
    TypeError
        If `iq` is not a Dask array, or a callback returns an array of another type
        than the input's chunks or a dtype different from `output_dtype`. Callback errors occur at execution.
    """
    import dask.array as da

    if not isinstance(iq, da.Array):
        raise TypeError("`iq` must be a Dask array.")
    if not iq.ndim or any(not isinstance(size, (int, np.integer)) for size in iq.shape):
        raise ValueError("`iq` must have at least one axis and known dimension sizes.")
    if (
        not isinstance(output_shape, tuple)
        or not output_shape
        or any(
            not isinstance(size, (int, np.integer))
            or isinstance(size, (bool, np.bool_))
            or size < 1
            for size in output_shape
        )
    ):
        raise ValueError(
            "`output_shape` must be a nonempty tuple of positive integers."
        )
    dtype = np.dtype(output_dtype)
    xp, _ = get_array_modules(iq)
    # Outputs share the input's chunk type, so CuPy windows stay on the GPU.
    meta = xp.empty((0,) * len(output_shape), dtype=dtype)
    # Only time is chunk-mapped; full spatial windows make output rank sufficient.
    rank_change = len(output_shape) - iq.ndim
    drop_axes = tuple(range(1, 1 - rank_change)) if rank_change < 0 else ()
    new_axes = tuple(range(1, 1 + rank_change)) if rank_change > 0 else ()

    n_volumes = iq.shape[0]
    window_width, window_stride, n_windows = resolve_iq_window(
        n_volumes, window_width, window_stride, default_width=max(iq.chunks[0])
    )
    if window_stride > window_width:
        raise ValueError(
            "`window_stride` must be less than or equal to `window_width`."
        )

    overlap_width = window_width - window_stride
    total_volumes_in_windows = window_width + (n_windows - 1) * window_stride
    remaining_volumes = n_volumes - total_volumes_in_windows

    if remaining_volumes > 0:
        warnings.warn(
            f"{remaining_volumes} input volumes will be dropped because they do not fit "
            "into a complete window. Adjust `window_width` and `window_stride` to avoid "
            "this.",
            stacklevel=find_stack_level(),
        )
        iq = iq[:total_volumes_in_windows]

    def process_window(block: npt.NDArray) -> npt.NDArray:
        """Apply the callback and enforce its declared output contract.

        Parameters
        ----------
        block : numpy.ndarray
            One input temporal window.

        Returns
        -------
        numpy.ndarray
            Callback output with the declared shape and dtype.

        Raises
        ------
        TypeError
            If the callback returns an array of another type than its input, or
            the wrong dtype.
        ValueError
            If the callback returns the wrong shape.
        """
        result = process_func(block)
        if not isinstance(result, type(meta)):
            raise TypeError(
                f"`process_func` must return a {type(meta).__name__}, like its input."
            )
        if result.shape != output_shape:
            raise ValueError(
                f"`process_func` returned shape {result.shape}; expected {output_shape}."
            )
        if result.dtype != dtype:
            raise TypeError(
                f"`process_func` returned dtype {result.dtype}; expected {dtype}."
            )
        return result

    if windows_per_task is not None and (
        not isinstance(windows_per_task, (int, np.integer))
        or isinstance(windows_per_task, (bool, np.bool_))
        or windows_per_task < 1
    ):
        raise ValueError("`windows_per_task` must be a positive integer.")
    batch_size = max(
        1,
        (overlap_width + window_stride - 1) // window_stride,
        int(windows_per_task) if windows_per_task is not None else 1,
    )
    if overlap_width == 0 and batch_size == 1:
        chunks_volumes = (window_width,) + (window_stride,) * (n_windows - 1)
        iq = iq.rechunk((chunks_volumes,) + iq.shape[1:])

        return da.map_blocks(
            process_window,
            iq,
            chunks=output_shape,
            drop_axis=drop_axes,
            new_axis=new_axes,
            dtype=dtype,
            meta=meta,
        )

    overlap_window_width = window_width
    overlap_window_stride = window_stride

    # Batch several overlapping windows into each task so every post-first chunk is at
    # least as large as the requested overlap. Otherwise Dask auto-rechunks the tiny
    # stride-sized chunks and breaks the expected one-output-block-per-input-block
    # mapping.
    first_block_windows = n_windows % batch_size or batch_size
    windows_per_block = (first_block_windows,) + (batch_size,) * (
        (n_windows - first_block_windows) // batch_size
    )
    chunks_volumes = (
        overlap_window_width + (first_block_windows - 1) * overlap_window_stride,
    ) + tuple(
        n_block_windows * overlap_window_stride
        for n_block_windows in windows_per_block[1:]
    )
    iq = iq.rechunk((chunks_volumes,) + iq.shape[1:])
    if overlap_width:
        iq = da.overlap.overlap(
            iq,
            depth={0: (overlap_width, 0)},
            boundary="none",
            allow_rechunk=False,
        )

    def process_batch(block: npt.NDArray) -> npt.NDArray:
        """Apply `process_func` to every outer window in a batch.

        Parameters
        ----------
        block : numpy.ndarray
            Batched input block containing one or more overlapping windows.

        Returns
        -------
        numpy.ndarray
            Concatenated outputs from all sliding windows in `block`.
        """
        outputs = [
            process_window(block[start : start + overlap_window_width])
            for start in range(
                0,
                block.shape[0] - overlap_window_width + 1,
                overlap_window_stride,
            )
        ]
        return np.concatenate(outputs, axis=0)

    output_chunks = (
        tuple(count * output_shape[0] for count in windows_per_block),
    ) + tuple((axis_size,) for axis_size in output_shape[1:])
    return da.map_blocks(
        process_batch,
        iq,
        chunks=output_chunks,
        drop_axis=drop_axes,
        new_axis=new_axes,
        dtype=dtype,
        meta=meta,
    )


def process_iq_to_power_doppler(
    iq: xr.DataArray,
    *,
    clutter_window_width: int | None = None,
    clutter_window_stride: int | None = None,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ] = "svd_indices",
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
    clutter_mask: xr.DataArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    butterworth_order: int = 4,
    butterworth_padtype: str | None = "odd",
    butterworth_padlen: int | None = None,
    doppler_window_width: int | None = None,
    doppler_window_stride: int | None = None,
) -> xr.DataArray:
    """Process blocks of beamformed IQ into power Doppler volumes using sliding windows.

    This function computes power Doppler volumes from blocks of beamformed IQ data using
    nested sliding windows. A first sliding window is used for clutter filtering. Inside
    each clutter-filtered window, power Doppler volumes are computed using a second
    sliding window. See the notes section for an illustration of the nested sliding
    window approach. Butterworth filtering requires regular sampling at the same rate in
    every clutter window (1% tolerance); gaps between windows are allowed. With no
    cutoffs, power Doppler uses the unfiltered samples and needs no sampling rate.

    Parameters
    ----------
    iq : xarray.DataArray
        VoxelData array containing complex beamformed IQ data with
        dimensions `(time, k, j, i)`, where `time` is the temporal dimension and
        `(k, j, i)` are native voxel spatial dimensions.
    clutter_window_width : int, optional
        Width of the sliding temporal window for clutter filtering, in volumes. If not
        provided, uses the chunk size of the IQ data along the temporal dimension.
    clutter_window_stride : int, optional
        Stride of the sliding temporal window for clutter filtering, in volumes. If not
        provided, equals `clutter_window_width`.
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}, \
            default: "svd_indices"
        Clutter filtering method to apply before power Doppler computation.

        - `"svd_indices"`: Static SVD filter using singular vector indices.
        - `"svd_energy"`: Adaptive SVD filter using singular vector energies.
        - `"svd_cumulative_energy"`: Adaptive SVD filter using cumulative energies.
        - `"butterworth"`: Butterworth frequency-domain filter.

    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How SVD clutter filters compute singular vectors. Ignored by the Butterworth
        filter. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.
    clutter_mask : (k, j, i) xarray.DataArray, optional
        Boolean mask to define clutter regions. Only used by SVD-based clutter filters
        to compute clutter vectors from masked voxels. If not provided, all voxels are
        used. The mask must be on the same voxel grid as the IQ data.
    low_cutoff : int or float, optional
        Low cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the lower bound of the range is used.
    high_cutoff : int or float, optional
        High cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the upper bound of the range is used.
    butterworth_order : int, default: 4
        Order of Butterworth filter. Effective order is doubled due to forward-backward
        filtering.
    butterworth_padtype : {"odd", "even", "constant", None}, default: "odd"
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.
    doppler_window_width : int, optional
        Width of the sliding temporal window for power Doppler integration, in volumes.
        If not provided, equals `clutter_window_width`.
    doppler_window_stride : int, optional
        Stride of the sliding temporal window for power Doppler integration, in volumes.
        If not provided, equals `doppler_window_width`.

    Returns
    -------
    (clutter_windows * doppler_windows, k, j, i) xarray.DataArray
        Power Doppler volumes as a VoxelData array with updated time
        coordinates and `iq`'s voxel-to-world geometry carried over, where
        `clutter_windows` is the number of clutter filter sliding windows and
        `doppler_windows` is the number of power Doppler sliding windows per clutter
        window.

    Notes
    -----
    The nested sliding window approach can be visualized as follows::

        Input IQ volumes (temporal dimension):
        [0][1][2][3][4][5][6][7][8][9][10][11]

        ┌─────────────────────────────────────────────────────────────────────┐
        │ OUTER WINDOWS: Clutter Filtering (width=6, stride=3)                │
        └─────────────────────────────────────────────────────────────────────┘

         Window 1:  [0][1][2][3][4][5][6][7][8][9][10][11]
                    [════════════════]
                            │
                            ├─ Clutter filter applied
                            │
                            └─ INNER WINDOWS: Power Doppler (width=3, stride=2)
                               ┌───────────────────┐
                               │[0][1][2] ──> PD output 1
                               │      [2][3][4] ──> PD output 2
                               │            [4][5] ──> (incomplete, dropped)
                               └───────────────────┘

         Window 2:  [0][1][2][3][4][5][6][7][8][9][10][11]
                             [════════════════]
                                     │
                                     ├─ Clutter filter applied
                                     │
                                     └─ INNER WINDOWS: Power Doppler (width=3, stride=2)
                                        ┌───────────────────┐
                                        │[3][4][5] ──> PD output 3
                                        │      [5][6][7] ──> PD output 4
                                        │            [7][8] ──> (incomplete, dropped)
                                        └───────────────────┘

         Window 3:  [0][1][2][3][4][5][6][7][8][9][10][11]
                                      [══════════════════]
                                               │
                                                └─ (...)
    """
    iq = ensure_iq_voxeldata(iq)

    clutter_mask_array = get_clutter_mask(clutter_mask, iq)

    dask_iq = get_chunked_iq_data(iq)

    clutter_window_width, clutter_window_stride, _ = resolve_iq_window(
        dask_iq.shape[0],
        clutter_window_width,
        clutter_window_stride,
        default_width=max(dask_iq.chunks[0]),
        name_prefix="clutter_",
    )
    doppler_window_width, doppler_window_stride, n_outputs = resolve_iq_window(
        clutter_window_width,
        doppler_window_width,
        doppler_window_stride,
        name_prefix="doppler_",
        limit_name="`clutter_window_width`",
    )
    filtered_dtype = get_clutter_filtered_dtype(
        dask_iq.dtype,
        filter_method,
        low_cutoff,
        high_cutoff,
        clutter_window_width,
        int(clutter_mask_array.sum())
        if clutter_mask_array is not None
        else int(np.prod(dask_iq.shape[1:])),
        svd_solver=svd_solver,
    )

    fs = None
    if filter_method == "butterworth" and (
        low_cutoff is not None or high_cutoff is not None
    ):
        fs = _get_filter_sampling_frequency(
            iq,
            filter_method=filter_method,
            window_width=clutter_window_width,
            window_stride=clutter_window_stride,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            butterworth_order=butterworth_order,
            butterworth_padtype=butterworth_padtype,
            butterworth_padlen=butterworth_padlen,
        )

    result = process_iq_blocks(
        dask_iq,
        partial(
            compute_power_doppler_volume,
            filter_method=filter_method,
            svd_solver=svd_solver,
            clutter_mask=clutter_mask_array,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            fs=fs,
            butterworth_order=butterworth_order,
            butterworth_padtype=butterworth_padtype,
            butterworth_padlen=butterworth_padlen,
            doppler_window_width=doppler_window_width,
            doppler_window_stride=doppler_window_stride,
        ),
        output_shape=(n_outputs,) + dask_iq.shape[1:],
        output_dtype=np.finfo(filtered_dtype).dtype,
        window_width=clutter_window_width,
        window_stride=clutter_window_stride,
    )

    output_times_values, doppler_window_durations = compute_processed_volume_timings(
        iq,
        clutter_window_width=clutter_window_width,
        clutter_window_stride=clutter_window_stride,
        inner_window_width=doppler_window_width,
        inner_window_stride=doppler_window_stride,
    )
    doppler_window_duration = _summarize_window_duration(
        doppler_window_durations,
        description="Power Doppler integration duration",
    )
    clutter_window_duration, clutter_window_stride_duration = (
        _compute_clutter_filter_window_metadata(
            iq,
            clutter_window_width=clutter_window_width,
            clutter_window_stride=clutter_window_stride,
        )
    )
    output_times = xr.DataArray(
        output_times_values,
        dims="time",
        attrs={
            **iq.coords["time"].attrs,
            "volume_acquisition_reference": iq.time.volume_acquisition_reference,
            "volume_acquisition_duration": doppler_window_duration,
        },
    )

    output_attrs: dict[str, str | int | float] = {
        "units": "a.u.",
        "long_name": "Power Doppler intensity",
        "cmap": "gray",
        "clutter_filters": _format_clutter_filter_spec(
            filter_method, low_cutoff, high_cutoff, svd_solver
        ),
        "clutter_filter_window_duration": clutter_window_duration,
        "clutter_filter_window_stride": clutter_window_stride_duration,
        "power_doppler_integration_duration": doppler_window_duration,
    }
    return _attach_iq_output_geometry(
        result,
        iq,
        name="power_doppler",
        time=output_times,
        attrs={**iq.attrs, **output_attrs},
    )


def process_iq_to_bmode(
    iq: xr.DataArray,
    *,
    bmode_window_width: int | None = None,
    bmode_window_stride: int | None = None,
) -> xr.DataArray:
    """Process blocks of beamformed IQ into B-mode volumes using sliding windows.

    This function computes B-mode volumes from beamformed IQ data using a single sliding
    temporal window. Unlike power Doppler, no clutter filtering is applied; the mean
    magnitude (not squared magnitude) of the IQ data within each window is computed.

    Parameters
    ----------
    iq : xarray.DataArray
        VoxelData array containing complex beamformed IQ data with
        dimensions `(time, k, j, i)`, where `time` is the temporal dimension and
        `(k, j, i)` are native voxel spatial dimensions.
    bmode_window_width : int, optional
        Width of the sliding temporal window for B-mode integration, in volumes. If not
        provided, uses the chunk size of the IQ data along the temporal dimension.
    bmode_window_stride : int, optional
        Stride of the sliding temporal window, in volumes. If not provided, equals
        `bmode_window_width`.

    Returns
    -------
    (windows, k, j, i) xarray.DataArray
        B-mode volumes as a VoxelData array with updated time
        coordinates and `iq`'s voxel-to-world geometry carried over, where `windows`
        is the number of sliding windows.
    """
    iq = ensure_iq_voxeldata(iq)

    dask_iq = get_chunked_iq_data(iq)

    bmode_window_width, bmode_window_stride, _ = resolve_iq_window(
        dask_iq.shape[0],
        bmode_window_width,
        bmode_window_stride,
        default_width=max(dask_iq.chunks[0]),
        name_prefix="bmode_",
    )

    result = process_iq_blocks(
        dask_iq,
        process_func=compute_bmode_volume,
        window_width=bmode_window_width,
        window_stride=bmode_window_stride,
        output_shape=(1,) + dask_iq.shape[1:],
        output_dtype=np.finfo(dask_iq.dtype).dtype,
    )

    output_times_values, bmode_window_durations = compute_processed_volume_timings(
        iq,
        clutter_window_width=bmode_window_width,
        clutter_window_stride=bmode_window_stride,
        inner_window_width=bmode_window_width,
        inner_window_stride=bmode_window_width,
    )
    bmode_window_duration = _summarize_window_duration(
        bmode_window_durations,
        description="B-mode integration duration",
    )
    output_times = xr.DataArray(
        output_times_values,
        dims="time",
        attrs={
            **iq.coords["time"].attrs,
            "volume_acquisition_reference": iq.time.volume_acquisition_reference,
            "volume_acquisition_duration": bmode_window_duration,
        },
    )

    output_attrs: dict[str, str | int | float] = {
        "units": "a.u.",
        "long_name": "B-mode intensity",
        "cmap": "gray",
        "bmode_integration_duration": bmode_window_duration,
    }

    return _attach_iq_output_geometry(
        result,
        iq,
        name="bmode",
        time=output_times,
        attrs={**iq.attrs, **output_attrs},
    )


def process_iq_to_axial_velocity(
    iq: xr.DataArray,
    *,
    clutter_window_width: int | None = None,
    clutter_window_stride: int | None = None,
    filter_method: Literal[
        "svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"
    ] = "svd_indices",
    svd_solver: Literal["evd_double", "svd_single", "evd_mixed"] = "evd_double",
    clutter_mask: xr.DataArray | None = None,
    low_cutoff: float | None = None,
    high_cutoff: float | None = None,
    butterworth_order: int = 4,
    butterworth_padtype: str | None = "odd",
    butterworth_padlen: int | None = None,
    velocity_window_width: int | None = None,
    velocity_window_stride: int | None = None,
    lag: int = 1,
    spatial_kernel: int | tuple[int, int, int] | list[int] = 1,
) -> xr.DataArray:
    """Process blocks of beamformed IQ into axial velocity volumes using sliding windows.

    This function computes axial velocity volumes from blocks of beamformed IQ data using
    nested sliding windows. A first sliding window is used for clutter filtering. Inside
    each clutter-filtered window, axial velocity volumes are computed using a second
    sliding window. See the notes section for an illustration of the nested sliding
    window approach. Butterworth filtering requires regular sampling at the same rate
    in every clutter window (1% tolerance); gaps between windows are allowed.

    Parameters
    ----------
    iq : xarray.DataArray
        VoxelData array containing complex beamformed IQ data with
        dimensions `(time, k, j, i)`, where `time` is the temporal dimension and
        `(k, j, i)` are native voxel spatial dimensions. The DataArray must have the
        following attributes:

        - `transmit_frequency`: Ultrasound transmit frequency in hertz.
        - `beamforming_sound_velocity`: Speed of sound assumed during beamforming in
          meters per second.
    clutter_window_width : int, optional
        Width of the sliding temporal window for clutter filtering, in volumes. If not
        provided, uses the chunk size of the IQ data along the temporal dimension.
    clutter_window_stride : int, optional
        Stride of the sliding temporal window for clutter filtering, in volumes. If not
        provided, equals `clutter_window_width`.
    filter_method : {"svd_indices", "svd_energy", "svd_cumulative_energy", "butterworth"}, \
            default: "svd_indices"
        Clutter filtering method to apply before velocity computation.

        - `"svd_indices"`: Static SVD filter using singular vector indices.
        - `"svd_energy"`: Adaptive SVD filter using singular vector energies.
        - `"svd_cumulative_energy"`: Adaptive SVD filter using cumulative energies.
        - `"butterworth"`: Butterworth frequency-domain filter.

    svd_solver : {"evd_double", "svd_single", "evd_mixed"}, default: "evd_double"
        How SVD clutter filters compute singular vectors. Ignored by the Butterworth
        filter. See
        [`clutter_filter_svd_from_indices`][confusius.iq.clutter_filters.clutter_filter_svd_from_indices]
        for the options and their accuracy.
    clutter_mask : (k, j, i) xarray.DataArray, optional
        Boolean mask to define clutter regions. Only used by SVD-based clutter filters
        to compute clutter vectors from masked voxels. If not provided, all voxels are
        used. The mask must be on the same voxel grid as the IQ data.
    low_cutoff : int or float, optional
        Low cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the lower bound of the range is used.
    high_cutoff : int or float, optional
        High cutoff of the clutter filter. See `filter_method` for details. If not
        provided, the upper bound of the range is used.
    butterworth_order : int, default: 4
        Order of Butterworth filter. Effective order is doubled due to forward-backward
        filtering.
    butterworth_padtype : {"odd", "even", "constant", None}, default: "odd"
        Butterworth padding extension type. Pass `None` to disable padding.
    butterworth_padlen : int, optional
        Butterworth padding length in samples. If not provided, uses SciPy's default.
        Ignored when padding is disabled.
    velocity_window_width : int, optional
        Width of the sliding temporal window for velocity estimation, in volumes.
        If not provided, equals `clutter_window_width`.
    velocity_window_stride : int, optional
        Stride of the sliding temporal window for velocity estimation, in volumes.
        If not provided, equals `velocity_window_width`.
    lag : int, default: 1
        Temporal lag in volumes for autocorrelation computation. Must be positive.
    spatial_kernel : int or tuple[int, int, int] or list[int], default: 1
        Size of the median filter kernel applied spatially to denoise. A scalar uses
        the same kernel size on all spatial axes; a length-3 sequence specifies
        `(k, j, i)` sizes directly. Values must be positive. Sizes are clipped to the
        volume, and even sizes are rounded up to the next odd size, or down when that
        would exceed the volume. If all sizes are `1`, no spatial filtering is
        applied.

    Returns
    -------
    (clutter_windows * velocity_windows, k, j, i) xarray.DataArray
        Axial velocity volumes as a VoxelData array with updated time
        coordinates and `iq`'s voxel-to-world geometry carried over, where
        `clutter_windows` is the number of clutter filter sliding windows and
        `velocity_windows` is the number of velocity sliding windows per clutter
        window.
        Velocity values are in meters per second.

    Notes
    -----
    The nested sliding window approach can be visualized as follows::

        Input IQ volumes (temporal dimension):
        [0][1][2][3][4][5][6][7][8][9][10][11]

        ┌─────────────────────────────────────────────────────────────────────┐
        │ OUTER WINDOWS: Clutter filtering (width=6, stride=3)                │
        └─────────────────────────────────────────────────────────────────────┘

         Window 1:  [0][1][2][3][4][5][6][7][8][9][10][11]
                    [════════════════]
                            │
                            ├─ Clutter filter applied
                            │
                            └─ INNER WINDOWS: Axial velocity (width=3, stride=2)
                               ┌───────────────────┐
                               │[0][1][2] ──> AV output 1
                               │      [2][3][4] ──> AV output 2
                               │            [4][5] ──> (incomplete, dropped)
                               └───────────────────┘

         Window 2:  [0][1][2][3][4][5][6][7][8][9][10][11]
                             [════════════════]
                                     │
                                     ├─ Clutter filter applied
                                     │
                                     └─ INNER WINDOWS: Axial velocity (width=3, stride=2)
                                        ┌───────────────────┐
                                        │[3][4][5] ──> AV output 3
                                        │      [5][6][7] ──> AV output 4
                                        │            [7][8] ──> (incomplete, dropped)
                                        └───────────────────┘

         Window 3:  [0][1][2][3][4][5][6][7][8][9][10][11]
                                      [══════════════════]
                                               │
                                               └─ (...)
    """
    iq = ensure_iq_voxeldata(iq, require_velocity_attrs=True)

    clutter_mask_array = get_clutter_mask(clutter_mask, iq)

    dask_iq = get_chunked_iq_data(iq)

    clutter_window_width, clutter_window_stride, _ = resolve_iq_window(
        dask_iq.shape[0],
        clutter_window_width,
        clutter_window_stride,
        default_width=max(dask_iq.chunks[0]),
        name_prefix="clutter_",
    )
    velocity_window_width, velocity_window_stride, n_outputs = resolve_iq_window(
        clutter_window_width,
        velocity_window_width,
        velocity_window_stride,
        name_prefix="velocity_",
        limit_name="`clutter_window_width`",
    )
    filtered_dtype = get_clutter_filtered_dtype(
        dask_iq.dtype,
        filter_method,
        low_cutoff,
        high_cutoff,
        clutter_window_width,
        int(clutter_mask_array.sum())
        if clutter_mask_array is not None
        else int(np.prod(dask_iq.shape[1:])),
        svd_solver=svd_solver,
    )
    lag = _validate_velocity_lag(lag, velocity_window_width)
    # `compute_axial_velocity_volume` normalizes the kernel per block; this call only
    # rejects invalid sizes before any IQ is read.
    _normalize_spatial_kernel(spatial_kernel)

    fs = _get_filter_sampling_frequency(
        iq,
        filter_method=filter_method,
        window_width=clutter_window_width,
        window_stride=clutter_window_stride,
        low_cutoff=low_cutoff,
        high_cutoff=high_cutoff,
        butterworth_order=butterworth_order,
        butterworth_padtype=butterworth_padtype,
        butterworth_padlen=butterworth_padlen,
    )

    # Validation ensures these attributes exist, so we can safely access them here.
    transmit_frequency = iq.attrs["transmit_frequency"]
    beamforming_sound_velocity = iq.attrs["beamforming_sound_velocity"]

    result = process_iq_blocks(
        dask_iq,
        partial(
            compute_axial_velocity_volume,
            fs=cast(float, fs),
            filter_method=filter_method,
            svd_solver=svd_solver,
            clutter_mask=clutter_mask_array,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            butterworth_order=butterworth_order,
            butterworth_padtype=butterworth_padtype,
            butterworth_padlen=butterworth_padlen,
            velocity_window_width=velocity_window_width,
            velocity_window_stride=velocity_window_stride,
            lag=lag,
            spatial_kernel=spatial_kernel,
            transmit_frequency=transmit_frequency,
            beamforming_sound_velocity=beamforming_sound_velocity,
        ),
        output_shape=(n_outputs,) + dask_iq.shape[1:],
        output_dtype=np.result_type(
            np.finfo(filtered_dtype).dtype,
            fs,
            beamforming_sound_velocity,
            4 * np.pi * transmit_frequency * lag,
        ),
        window_width=clutter_window_width,
        window_stride=clutter_window_stride,
    )

    output_times_values, velocity_window_durations = compute_processed_volume_timings(
        iq,
        clutter_window_width=clutter_window_width,
        clutter_window_stride=clutter_window_stride,
        inner_window_width=velocity_window_width,
        inner_window_stride=velocity_window_stride,
    )
    velocity_window_duration = _summarize_window_duration(
        velocity_window_durations,
        description="Axial velocity integration duration",
    )
    clutter_window_duration, clutter_window_stride_duration = (
        _compute_clutter_filter_window_metadata(
            iq,
            clutter_window_width=clutter_window_width,
            clutter_window_stride=clutter_window_stride,
        )
    )
    output_times = xr.DataArray(
        output_times_values,
        dims="time",
        attrs={
            **iq.coords["time"].attrs,
            "volume_acquisition_reference": iq.time.volume_acquisition_reference,
            "volume_acquisition_duration": velocity_window_duration,
        },
    )

    output_attrs = {
        "units": "m/s",
        "long_name": "Axial velocity",
        "cmap": "berlin",
        "clutter_filters": _format_clutter_filter_spec(
            filter_method, low_cutoff, high_cutoff, svd_solver
        ),
        "clutter_filter_window_duration": clutter_window_duration,
        "clutter_filter_window_stride": clutter_window_stride_duration,
        "axial_velocity_lag": lag,
        "axial_velocity_spatial_kernel": spatial_kernel,
        "transmit_frequency": transmit_frequency,
        "beamforming_sound_velocity": beamforming_sound_velocity,
        "axial_velocity_integration_duration": velocity_window_duration,
    }
    return _attach_iq_output_geometry(
        result,
        iq,
        name="axial_velocity",
        time=output_times,
        attrs={**iq.attrs, **output_attrs},
    )
