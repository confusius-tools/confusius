"""Shared input-type checks used across ConfUSIus validators."""

from typing import SupportsFloat, SupportsIndex

import numpy as np
import xarray as xr


def require_dataarray(data: object, name: str = "data") -> None:
    """Raise `TypeError` if `data` is not an `xarray.DataArray`.

    Parameters
    ----------
    data : object
        Candidate value.
    name : str, default: "data"
        Name used in the raised error message.

    Raises
    ------
    TypeError
        If `data` is not an `xarray.DataArray`.
    """
    if not isinstance(data, xr.DataArray):
        raise TypeError(
            f"{name} must be an xarray.DataArray, got {type(data).__name__}."
        )


def require_positive_finite(
    value: str | SupportsFloat | SupportsIndex, name: str
) -> float:
    """Return `value` as a float, requiring it to be finite and positive.

    Parameters
    ----------
    value : str or SupportsFloat or SupportsIndex
        Value to convert and check.
    name : str
        Name used in the raised error message.

    Returns
    -------
    float
        `value` as a float.

    Raises
    ------
    ValueError
        If `value` is not numeric, finite, and positive.
    """
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be positive and finite.") from exc
    if not np.isfinite(result) or result <= 0:
        raise ValueError(f"{name} must be positive and finite.")
    return result
