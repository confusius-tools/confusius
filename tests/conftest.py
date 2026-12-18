"""Global fixtures shared across all tests."""

import os
import sys
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import pytest
import xarray as xr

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


@dataclass(frozen=True)
class GPUBackend:
    """CuPy backend that a test moves its data to.

    Attributes
    ----------
    name : str
        Backend identifier.
    lazy : bool
        Whether data are Dask arrays of CuPy chunks rather than CuPy arrays.
    """

    name: str
    lazy: bool

    def to_device(self, data: xr.DataArray) -> xr.DataArray:
        """Move a DataArray's samples to the GPU.

        Parameters
        ----------
        data : xarray.DataArray
            NumPy-backed DataArray.

        Returns
        -------
        xarray.DataArray
            The same DataArray backed by a CuPy array, or by a single-chunk Dask
            array of CuPy chunks when `lazy`.
        """
        import cupy as cp

        if not self.lazy:
            return data.copy(data=cp.asarray(data.data))
        chunked = data.chunk(dict.fromkeys(data.dims, -1))
        return chunked.copy(data=chunked.data.map_blocks(cp.asarray))

    def to_host(
        self, result: xr.DataArray, *, keeps_laziness: bool = True
    ) -> np.ndarray:
        """Check that a result stayed on the GPU, then copy it to the host.

        Parameters
        ----------
        result : xarray.DataArray
            Output of a function given data from `to_device`.
        keeps_laziness : bool, default: True
            Whether the function keeps Dask inputs lazy. Disable it for functions that
            compute their result, such as GLM fits.

        Returns
        -------
        numpy.ndarray
            Computed samples.
        """
        import cupy as cp
        import dask.array as da

        data = result.data
        # Lazy inputs must give lazy results; eager inputs may give either.
        assert isinstance(data, da.Array) or not (self.lazy and keeps_laziness)
        if isinstance(data, da.Array):
            data = data.compute()
        assert isinstance(data, cp.ndarray)
        return data.get()


@pytest.fixture(params=["cupy", "dask-cupy"])
def gpu_backend(request: pytest.FixtureRequest) -> GPUBackend:
    """Exercise eager CuPy arrays and Dask arrays of CuPy chunks.

    Skipped without CuPy or a CUDA device; run with `just test-gpu`.

    Parameters
    ----------
    request : pytest.FixtureRequest
        Backend identifier for this test.

    Returns
    -------
    GPUBackend
        Backend that moves data to the GPU and checks results stay there.
    """
    cp = pytest.importorskip("cupy")
    try:
        n_devices = cp.cuda.runtime.getDeviceCount()
    except cp.cuda.runtime.CUDARuntimeError:
        n_devices = 0
    if not n_devices:
        pytest.skip("No CUDA device available.")
    return GPUBackend(request.param, lazy=request.param == "dask-cupy")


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
    import scipy.interpolate
    import scipy.linalg
    import scipy.ndimage
    import scipy.signal
    import scipy.special
    from xarray.namedarray import pycompat

    # Namespaces stand in for the modules: imports only look them up in sys.modules.
    cupy = types.SimpleNamespace(**{**vars(np), "ndarray": _StandInDeviceArray})
    cupyx = types.SimpleNamespace(scipy=scipy)
    for name, module in {
        "cupy": cupy,
        "cupyx": cupyx,
        "cupyx.scipy": scipy,
        "cupyx.scipy.interpolate": scipy.interpolate,
        "cupyx.scipy.linalg": scipy.linalg,
        "cupyx.scipy.ndimage": scipy.ndimage,
        "cupyx.scipy.signal": scipy.signal,
        "cupyx.scipy.special": scipy.special,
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
