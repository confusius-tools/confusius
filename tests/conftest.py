"""Global fixtures shared across all tests."""

import os
import sys
from typing import ClassVar

import numpy as np
import pytest

# Use the offscreen Qt backend when no display is available (e.g. CI).
# Must be set before any Qt import so that QApplication does not try to
# connect to an X server and abort.
# QT offscreen + vispy OpenGL crashes on Windows and macOS:
# https://github.com/napari/napari/issues/5355
# https://github.com/napari/napari/issues/804
# Windows: real headless display is set up via GitHub Actions (Mesa3D).
# macOS: the runner already has a window server, so no offscreen needed.
if sys.platform not in ("win32", "darwin"):
    # Linux CI usually has no display; use the offscreen Qt backend.
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


@pytest.fixture
def rng():
    """Seeded random number generator for reproducible tests.

    Function-scoped, so every test draws the same values whatever ran before it.
    """
    return np.random.default_rng(42)


class _StandInDeviceArray(np.ndarray):
    """NumPy array that presents itself as a CuPy array."""

    __cuda_array_interface__: ClassVar[dict] = {}

    def get(self) -> np.ndarray:
        """Return the samples as a plain NumPy array, like `cupy.ndarray.get`.

        Returns
        -------
        numpy.ndarray
            The same samples.
        """
        return np.asarray(self)


@pytest.fixture
def cupy_stand_in(monkeypatch):
    """Route ConfUSIus's CuPy code paths to NumPy, so they run without a GPU.

    `cupy` and `cupyx.scipy` are replaced by NumPy and SciPy, and arrays wrapped by
    the returned function advertise a CUDA array interface. This exercises the GPU
    dispatch in CI; CuPy's own behavior is tested by the `test_gpu.py` modules on a
    real device.

    Parameters
    ----------
    monkeypatch : pytest.MonkeyPatch
        Fixture used to swap the modules for the duration of the test.

    Returns
    -------
    callable
        Function taking a NumPy-backed DataArray and returning it with lazy samples
        that ConfUSIus treats as CuPy chunks.
    """
    import types

    import dask.array as da
    import scipy
    import scipy.linalg
    import scipy.signal
    from xarray.namedarray import pycompat

    # Namespaces stand in for the modules: imports only look them up in sys.modules.
    cupy = types.SimpleNamespace(**{**vars(np), "ndarray": _StandInDeviceArray})
    cupyx = types.SimpleNamespace(scipy=scipy)
    for name, module in {
        "cupy": cupy,
        "cupyx": cupyx,
        "cupyx.scipy": scipy,
        "cupyx.scipy.linalg": scipy.linalg,
        "cupyx.scipy.signal": scipy.signal,
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    # xarray caches the array type of each duck-array module; a fresh cache keeps the
    # stand-in from leaking into real CuPy tests later in the session.
    monkeypatch.setattr(pycompat, "_cached_duck_array_modules", {})

    def to_stand_in_device(data):
        meta = np.empty((0,) * data.ndim, dtype=data.dtype).view(_StandInDeviceArray)
        chunks = da.from_array(data.data, chunks=-1)
        return data.copy(
            data=chunks.map_blocks(lambda b: b.view(_StandInDeviceArray), meta=meta)
        )

    return to_stand_in_device
