"""Global fixtures shared across all tests."""

import os
import sys
from dataclasses import dataclass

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
