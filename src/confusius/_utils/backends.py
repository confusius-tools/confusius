"""Array backend dispatch between NumPy and CuPy."""

import warnings
from types import ModuleType
from typing import Any

import numpy as np


def is_cuda_array(array: Any) -> bool:
    """Return whether an array, or a Dask array's chunks, live on a CUDA device.

    Parameters
    ----------
    array : Any
        NumPy or CuPy array, or a Dask array of either.

    Returns
    -------
    bool
        Whether the array, or the chunk type a Dask array declares, exposes the CUDA
        array interface.
    """
    # Dask arrays declare their chunk type through `_meta`.
    return hasattr(getattr(array, "_meta", array), "__cuda_array_interface__")


def get_array_modules(array: Any) -> tuple[ModuleType, ModuleType]:
    """Return the array and SciPy-like modules matching an array's device.

    Parameters
    ----------
    array : Any
        NumPy or CuPy array, or a Dask array of either.

    Returns
    -------
    xp : module
        `numpy`, or `cupy` for arrays on a CUDA device.
    xp_scipy : module
        `scipy`, or `cupyx.scipy` for arrays on a CUDA device. Its `linalg`,
        `ndimage`, `signal` and `special` submodules are imported.
    """
    if is_cuda_array(array):
        import cupy

        # cupyx.scipy.signal imports cupyx.jit, which warns that it is experimental.
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "cupyx.jit", FutureWarning)
            import cupyx.scipy.linalg
            import cupyx.scipy.ndimage
            import cupyx.scipy.signal
            import cupyx.scipy.special

        return cupy, cupyx.scipy

    import scipy.linalg
    import scipy.ndimage
    import scipy.signal
    import scipy.special

    return np, scipy


def to_numpy(array: Any) -> np.ndarray:
    """Return an array's values as a NumPy array on the host.

    Use it for small arrays that host-only code needs, such as masks, confounds, or
    per-component statistics, never for full recordings.

    Parameters
    ----------
    array : Any
        NumPy or CuPy array, or a Dask array of either.

    Returns
    -------
    numpy.ndarray
        Computed values, copied from the GPU when they live there.
    """
    if hasattr(array, "compute"):
        array = array.compute()
    if hasattr(array, "__cuda_array_interface__"):
        return array.get()
    return np.asarray(array)
