"""Shared fixtures for signal processing tests."""

from collections.abc import Callable

import pytest
import xarray as xr


@pytest.fixture
def make_sample_confounds(rng) -> Callable[..., xr.DataArray]:
    """Return a factory of Gaussian confounds on the time grid of some signals.

    The factory takes the signals, which need a `time` coordinate, and the number of
    confounds (2 by default), and returns a `(time, confound)` DataArray drawn from
    `rng`.
    """

    def make(signals: xr.DataArray, n_confounds: int = 2) -> xr.DataArray:
        """Draw Gaussian confounds on the time grid of `signals`.

        Parameters
        ----------
        signals : xarray.DataArray
            Signals with a `time` coordinate, whose time grid the confounds share.
        n_confounds : int, default: 2
            Number of confounds.

        Returns
        -------
        (time, confound) xarray.DataArray
            Standard normal confounds with the `time` coordinate of `signals`.
        """
        return xr.DataArray(
            rng.standard_normal((signals.sizes["time"], n_confounds)),
            dims=["time", "confound"],
            coords={"time": signals.coords["time"]},
        )

    return make
