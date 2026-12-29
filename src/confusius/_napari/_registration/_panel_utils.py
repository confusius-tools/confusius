"""Shared utility helpers for the napari registration panel."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import xarray as xr
from qtpy.QtCore import QRegularExpression
from qtpy.QtGui import QValidator
from qtpy.QtWidgets import QDoubleSpinBox, QSizePolicy, QWidget
from voxeldata import assign_index, reindex_voxels_like

from confusius._dims import TIME_DIM, VOXEL_DIMS, WORLD_DIMS
from confusius._utils.napari import build_napari_layer_data, format_napari_unit
from confusius.registration import resample_like

if TYPE_CHECKING:
    import napari
    from napari.layers import Layer


@contextmanager
def _preserve_view(viewer: napari.Viewer) -> Generator[None, None, None]:
    """Keep the viewer camera and dims state across a block that adds layers.

    Adding image layers makes napari recompute `camera.center` and re-apply
    `napari.imshow`'s default `ndisplay`/`order` to the dims, which yanks the canvas
    back to a default framing. Wrapping the layer creation in this context manager
    snapshots the current pan, zoom, rotation, and slider position and restores them
    once the block exits, so the user keeps the view they were on when starting a
    registration run.

    Parameters
    ----------
    viewer : napari.Viewer
        Viewer whose camera and dims state are snapshotted and restored.

    Yields
    ------
    None
        Control returns to the wrapped block; the saved state is restored when
        it exits, including on early return or exception.
    """
    camera = viewer.scene.camera
    dims = viewer.dims
    center = tuple(camera.center)
    zoom = camera.zoom
    angles = tuple(camera.angles)
    ndisplay = dims.ndisplay
    order = tuple(dims.order)
    current_step = tuple(dims.current_step)
    try:
        yield
    finally:
        dims.ndisplay = ndisplay
        dims.order = order
        dims.current_step = current_step
        camera.center = center
        camera.zoom = zoom
        camera.angles = angles


def _get_default_dims_for_ndim(ndim: int) -> tuple[str, ...]:
    """Return fallback dimension names for a raw napari layer.

    Parameters
    ----------
    ndim : int
        Number of array dimensions.

    Returns
    -------
    tuple of str
        Default dimension names compatible with ConfUSIus conventions when possible.
    """
    defaults: dict[int, tuple[str, ...]] = {
        1: WORLD_DIMS[-1:],
        2: WORLD_DIMS[-2:],
        3: WORLD_DIMS,
        4: (TIME_DIM, *WORLD_DIMS),
    }
    return defaults.get(ndim, tuple(f"dim{i}" for i in range(ndim)))


def _normalize_layer_sequence(values: Any, ndim: int, fill: Any) -> list[Any]:
    """Return a layer property as a list with length `ndim`.

    Parameters
    ----------
    values : Any
        Layer property such as `scale`, `translate`, `units`, or `axis_labels`.
    ndim : int
        Number of dimensions expected on the layer data.
    fill : Any
        Value used to pad missing entries.

    Returns
    -------
    list of Any
        Normalized sequence with exactly `ndim` elements.
    """
    if values is None:
        return [fill] * ndim
    seq = list(values)
    if len(seq) < ndim:
        return ([fill] * (ndim - len(seq))) + seq
    if len(seq) > ndim:
        return seq[-ndim:]
    return seq


def _reconstruct_layer_dataarray(layer: Layer) -> xr.DataArray:
    """Reconstruct VoxelData from the current napari layer state.

    Parameters
    ----------
    layer : napari.layers.Layer
        Napari layer to convert.

    Returns
    -------
    xarray.DataArray
        DataArray reconstructed from the layer's current axis labels, scale, translate,
        and units. Every ConfUSIus DataArray always carries all three voxel dims
        `k`/`j`/`i` plus a voxel-to-world index, so when the layer reports fewer than 3
        spatial axes, leading singleton voxel dims are padded in (axis-aligned, unit
        scale). The affine itself is derived from the layer's scale/translate (a plain
        napari layer has no rotation/shear, so it is always axis-aligned).
    """
    data = np.asarray(layer.data)
    ndim = data.ndim

    raw_labels = _normalize_layer_sequence(
        getattr(layer, "axis_labels", None), ndim, None
    )
    axis_labels = tuple(
        str(label) if label not in (None, "") else default
        for label, default in zip(
            raw_labels, _get_default_dims_for_ndim(ndim), strict=False
        )
    )

    scale = [
        float(v)
        for v in _normalize_layer_sequence(getattr(layer, "scale", None), ndim, 1.0)
    ]
    translate = [
        float(v)
        for v in _normalize_layer_sequence(getattr(layer, "translate", None), ndim, 0.0)
    ]
    raw_units = _normalize_layer_sequence(getattr(layer, "units", None), ndim, None)
    units = [format_napari_unit(unit) for unit in raw_units]

    n_spatial = min(ndim, len(VOXEL_DIMS))
    n_leading = ndim - n_spatial
    n_pad = len(VOXEL_DIMS) - n_spatial

    # Every ConfUSIus DataArray always carries all three voxel dims k/j/i, so when the
    # layer reports fewer than 3 spatial axes, pad with leading singleton voxel dims
    # (axis-aligned, unit scale) instead of building a partial-dim DataArray.
    data = np.expand_dims(data, axis=tuple(range(n_leading, n_leading + n_pad)))
    dims = (*axis_labels[:n_leading], *VOXEL_DIMS)
    padded_scale = [1.0] * n_pad + scale[n_leading:]
    padded_translate = [0.0] * n_pad + translate[n_leading:]
    padded_units: list[str | None] = [None] * n_pad + units[n_leading:]

    coords: dict[str, xr.DataArray] = {}
    for dim, n, spacing, origin, unit in zip(
        axis_labels[:n_leading],
        data.shape[:n_leading],
        scale[:n_leading],
        translate[:n_leading],
        units[:n_leading],
        strict=False,
    ):
        attrs: dict[str, Any] = {}
        if unit is not None:
            attrs["units"] = unit
        coords[dim] = xr.DataArray(
            origin + np.arange(n) * spacing, dims=[dim], attrs=attrs
        )
    for dim, n in zip(VOXEL_DIMS, data.shape[n_leading:], strict=True):
        coords[dim] = xr.DataArray(np.arange(n), dims=[dim])

    da = xr.DataArray(data, dims=dims, coords=coords)

    voxel_to_world = np.eye(len(VOXEL_DIMS) + 1)
    voxel_to_world[: len(VOXEL_DIMS), : len(VOXEL_DIMS)] = np.diag(padded_scale)
    voxel_to_world[: len(VOXEL_DIMS), len(VOXEL_DIMS)] = padded_translate
    # napari layers can carry per-axis units, but ConfUSIus's world space has a
    # single shared unit; use the first one a voxel axis declares.
    world_units = next((unit for unit in padded_units if unit is not None), "mm")
    return assign_index(da, voxel_to_world, units=world_units)


def _get_mask_dataarray(layer: Layer, image_layer: Layer) -> xr.DataArray:
    """Read the current registration mask on its image's source voxel grid.

    Parameters
    ----------
    layer : napari.layers.Layer
        Labels layer containing the mask, painted on the displayed grid of
        `image_layer`.
    image_layer : napari.layers.Layer
        Fixed or moving image layer to which the mask applies.

    Returns
    -------
    xarray.DataArray
        Boolean VoxelData array on the grid of the array registration runs on (see
        `_get_source_dataarray`). Positive labels in the layer select voxels for
        registration. A mask painted over oblique data is mapped from the displayed
        grid with nearest-neighbor interpolation.

    Raises
    ------
    ValueError
        If the mask and the displayed image occupy different grids, or if the mask
        selects no voxel of the image.
    """
    displayed = _get_displayed_dataarray(image_layer)
    source = _get_source_dataarray(image_layer)
    if TIME_DIM in source.dims:
        source = source.isel({TIME_DIM: 0}, drop=True)
    mask = _map_mask_to_source(layer, displayed, source)
    if not mask.any():
        # ITK otherwise finds no valid point and returns the initial transform as a
        # completed registration.
        raise ValueError(
            f"Mask layer {layer.name!r} selects no voxel of {image_layer.name!r}."
        )
    return mask


def _map_mask_to_source(
    layer: Layer, displayed: xr.DataArray, source: xr.DataArray
) -> xr.DataArray:
    """Map a mask layer from the displayed grid of its image to the source grid.

    Parameters
    ----------
    layer : napari.layers.Layer
        Labels layer containing the mask.
    displayed : xarray.DataArray
        Array the image layer displays.
    source : xarray.DataArray
        Spatial array the image layer was created from.

    Returns
    -------
    xarray.DataArray
        Boolean VoxelData array on the grid of `source`.

    Raises
    ------
    ValueError
        If the mask and the displayed image occupy different grids.
    """
    own_source = layer.metadata.get("source_xarray")
    own_displayed = layer.metadata.get("displayed_xarray")
    # An unedited mask that is already on the source grid, such as one saved from the
    # viewer and reloaded, is used as is: mapping its displayed copy back would move
    # voxels on its border.
    if (
        own_source is not None
        and own_displayed is not None
        and own_source.shape == source.shape
        and own_source.xindexes["z"].equals(source.xindexes["z"])
        and np.array_equal(layer.data, own_displayed.values)
    ):
        return own_source > 0
    # Layer metadata and cached reconstructions can miss painting or replaced data.
    mask = _reconstruct_layer_dataarray(layer) > 0
    try:
        # Scale and translate alone cannot recover cropped or strided voxel labels.
        mask = reindex_voxels_like(mask, displayed)
    except ValueError as error:
        raise ValueError(
            f"Mask layer {layer.name!r} does not match the grid of its image: {error}"
        ) from error
    if source is displayed or displayed.xindexes["z"].equals(source.xindexes["z"]):
        return mask
    # Registration runs on the source array, whose grid differs from the displayed
    # one the mask was painted on, such as for oblique data (#646).
    return (
        resample_like(
            mask.astype(np.uint8),
            source,
            np.eye(4),
            interpolation="nearest",
            fill_value=0,
        )
        > 0
    )


def _set_layer_dataarray(
    layer: Layer, data: xr.DataArray, layer_data: tuple[Any, ...] | None = None
) -> None:
    """Show a VoxelData array in an existing image layer.

    The layer gets the data, position, and metadata that
    [`plot_napari`][confusius.plotting.plot_napari] would give a new layer, so oblique
    `data` is resampled onto an axis-aligned grid for display and kept as is in
    `layer.metadata["source_xarray"]`.

    Parameters
    ----------
    layer : napari.layers.Layer
        Image layer to update in place.
    data : xarray.DataArray
        VoxelData array to display.
    layer_data : tuple, optional
        Layer data already built from the values of `data` by
        `build_napari_layer_data`, such as in a worker thread. If not provided, it is
        built here.
    """
    displayed, kwargs, _ = (
        layer_data or build_napari_layer_data(data, layer_type="image")[0]
    )
    # napari's stubs declare `data` read-only on the base layer class.
    cast("Any", layer).data = np.asarray(displayed)
    layer.scale = kwargs["scale"]
    layer.translate = kwargs["translate"]
    layer.metadata.update(kwargs["metadata"])
    if layer_data is not None:
        # Attributes added to `data` after `layer_data` was built must not be lost.
        layer.metadata["source_xarray"] = data
        layer.metadata["displayed_xarray"] = kwargs["metadata"][
            "displayed_xarray"
        ].assign_attrs(data.attrs)


def _is_registration_source_layer(layer: Layer) -> bool:
    """Return whether `layer` can be converted to a registration source.

    Only Image layers are registration sources; Labels layers serve as masks.
    ConfUSIus-managed layers carry the original `xarray.DataArray` in metadata. For
    plain napari image layers we can reconstruct one from eager NumPy data. Lazy
    non-NumPy layers (for example the video viewer's frame-on-demand array) are
    intentionally excluded: forcing `np.asarray` on them can trigger expensive decoding
    or backend errors while the registration panel is merely refreshing.

    Parameters
    ----------
    layer : napari.layers.Layer
        Layer whose registration-source eligibility should be checked.

    Returns
    -------
    bool
        Whether `layer` can be converted into a registration source.
    """
    # Labels layers opened from a file carry their DataArray in metadata too, which
    # listed label maps as moving and fixed images.
    if layer._type_string != "image":
        return False
    if layer.metadata.get("displayed_xarray") is not None:
        return True
    if layer.metadata.get("confusius_cached_registration_xarray") is not None:
        return True
    return isinstance(layer.data, np.ndarray)


def _get_source_dataarray(layer: Layer) -> xr.DataArray:
    """Return the DataArray a napari layer was created from.

    Registration and transforms run on this array, not on the copy that oblique data
    is resampled into for display (#646).

    Parameters
    ----------
    layer : napari.layers.Layer
        Napari layer to convert.

    Returns
    -------
    xarray.DataArray
        `layer.metadata["source_xarray"]` when the layer has one, otherwise the
        displayed DataArray (see `_get_displayed_dataarray`).

    Raises
    ------
    TypeError
        If the layer is backed by a lazy non-NumPy array that the registration
        panel should ignore.
    """
    # A `source_xarray` key holding `None` must not hide the displayed copy.
    source = layer.metadata.get("source_xarray")
    if source is not None:
        return cast("xr.DataArray", source)
    return _get_displayed_dataarray(layer)


def _get_displayed_dataarray(layer: Layer) -> xr.DataArray:
    """Return the DataArray on the grid a napari layer displays.

    Parameters
    ----------
    layer : napari.layers.Layer
        Napari layer to convert.

    Returns
    -------
    xarray.DataArray
        Displayed ConfUSIus DataArray when present in `layer.metadata`, otherwise a
        cached reconstruction captured before later manual napari transforms mutate the
        layer pose.

    Raises
    ------
    TypeError
        If the layer is backed by a lazy non-NumPy array that the registration
        panel should ignore.
    """
    existing = layer.metadata.get("displayed_xarray")
    if existing is not None:
        return cast("xr.DataArray", existing)

    cached = layer.metadata.get("confusius_cached_registration_xarray")
    if cached is not None:
        return cast("xr.DataArray", cached)

    if not isinstance(layer.data, np.ndarray):
        raise TypeError(
            f"Layer {layer.name!r} is not backed by eager NumPy data and cannot be used "
            "for registration."
        )

    reconstructed = _reconstruct_layer_dataarray(layer)
    layer.metadata["confusius_cached_registration_xarray"] = reconstructed
    return reconstructed


def _prepare_between_scan_data(data: xr.DataArray) -> xr.DataArray:
    """Return a spatial-only DataArray for between-scan registration.

    Parameters
    ----------
    data : xarray.DataArray
        Input layer data.

    Returns
    -------
    xarray.DataArray
        Spatial-only data. If the input has a time dimension, it is averaged over time
        with attributes preserved.
    """
    if TIME_DIM not in data.dims:
        return data
    averaged = data.mean(dim=TIME_DIM, keep_attrs=True)
    averaged.attrs = data.attrs.copy()
    return averaged


def _get_image_display_kwargs_from_layer(layer: Layer) -> dict[str, Any]:
    """Return image-display kwargs copied from an existing napari layer.

    Parameters
    ----------
    layer : napari.layers.Layer
        Source layer whose visual settings should be reused when possible.

    Returns
    -------
    dict[str, Any]
        Keyword arguments suitable for [`plot_napari`][confusius.plotting.plot_napari].
    """
    kwargs: dict[str, Any] = {}
    for attr in ("colormap", "gamma", "opacity"):
        if hasattr(layer, attr):
            kwargs[attr] = getattr(layer, attr)

    # Forcing any possible image layer with integers to remain image layers after
    # registration.
    kwargs["layer_type"] = "image"
    return kwargs


def _parse_comma_separated_ints(text: str, expected_len: int = 3) -> tuple[int, ...]:
    """Parse comma-separated integers from a text field.

    Parameters
    ----------
    text : str
        Comma-separated text to parse, e.g. `"1, 2, 3"`.
    expected_len : int, default: 3
        Required number of integers in the parsed result.

    Returns
    -------
    tuple of int
        Parsed integers of length `expected_len` on success, or an empty tuple
        when the input is empty, contains a non-numeric value, or does not yield
        exactly `expected_len` integers.
    """
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        return ()
    try:
        values = tuple(int(float(p)) for p in parts)
    except ValueError:
        return ()
    if len(values) != expected_len:
        return ()
    return values


class ScientificDoubleSpinBox(QDoubleSpinBox):
    """`QDoubleSpinBox` variant that accepts scientific notation.

    Parameters
    ----------
    parent : QWidget, optional
        Parent widget.
    """

    _ACCEPTABLE_RE = QRegularExpression(
        r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?$"
    )
    _INTERMEDIATE_RE = QRegularExpression(
        r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))?(?:[eE][+-]?\d*)?$"
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setDecimals(10)
        self.setKeyboardTracking(False)
        self.setAccelerated(True)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def validate(
        self, input: str | None, pos: int
    ) -> tuple[QValidator.State, str, int]:
        """Validate decimals and scientific notation while the user types.

        Parameters
        ----------
        input : str, optional
            Current text being edited.
        pos : int
            Cursor position.

        Returns
        -------
        state : QValidator.State
            Validation state.
        text : str
            Normalized text.
        pos : int
            Cursor position.
        """
        normalized = input or ""
        if normalized in {"", "+", "-", ".", "+.", "-."}:
            return (QValidator.State.Intermediate, normalized, pos)
        if self._ACCEPTABLE_RE.match(normalized).hasMatch():
            return (QValidator.State.Acceptable, normalized, pos)
        if self._INTERMEDIATE_RE.match(normalized).hasMatch():
            return (QValidator.State.Intermediate, normalized, pos)
        return (QValidator.State.Invalid, normalized, pos)

    def valueFromText(self, text: str | None) -> float:
        """Parse the current text into a float value.

        Parameters
        ----------
        text : str, optional
            Text to parse.

        Returns
        -------
        float
            Parsed numeric value.
        """
        return float(text or 0.0)

    def textFromValue(self, v: float) -> str:
        """Format values compactly, using scientific notation when helpful.

        Parameters
        ----------
        v : float
            Value to format.

        Returns
        -------
        str
            Formatted text.
        """
        return f"{v:.12g}"

    def stepBy(self, steps: int) -> None:
        """Apply additive stepping using the configured single-step size.

        Parameters
        ----------
        steps : int
            Number of steps to apply.
        """
        self.setValue(self.value() + (steps * self.singleStep()))
