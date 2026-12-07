"""Fixtures shared by the plotting tests."""

import numpy as np
import pytest
import xarray as xr

from confusius.xarray import create_voxeldata


@pytest.fixture
def planar_voxeldata() -> xr.DataArray:
    """Single-plane `(k, j, i)` volume whose plane is normal to world `x`.

    The affine permutes the axes like a 2D scan: world `z` decreases along `i`
    (`z = 6.785 - 0.11 i`), world `y` increases along `j` (`y = 65 + 0.1 j`), and
    the singleton `k` axis maps to world `x = -2.7`.

    Shape: (1, 4, 5), with values `0..19`.
    """
    return create_voxeldata(
        np.arange(1 * 4 * 5, dtype=float).reshape(1, 4, 5),
        dims=("k", "j", "i"),
        voxel_to_world=np.array(
            [
                [0.0, 0.0, -0.11, 6.785],
                [0.0, 0.1, 0.0, 65.0],
                [1.0, 0.0, 0.0, -2.7],
                [0.0, 0.0, 0.0, 1.0],
            ]
        ),
    )
