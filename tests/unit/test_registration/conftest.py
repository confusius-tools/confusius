"""Shared fixtures for registration tests."""

from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr

from confusius.registration import RegistrationDiagnostics, register_volume
from confusius.xarray import create_voxeldata

_FEATURE_BLOBS = (
    ((0.30, 0.30, 0.35), 100.0, 0.12),
    ((0.70, 0.40, 0.60), 70.0, 0.10),
    ((0.45, 0.75, 0.30), 50.0, 0.14),
    ((0.60, 0.65, 0.75), 85.0, 0.09),
)
"""Gaussian blobs as `(centre, amplitude, width)`, in field-of-view fractions."""


class RegistrationCase(NamedTuple):
    """A registration of a volume displaced by a known transform.

    Attributes
    ----------
    moving : xarray.DataArray
        `fixed` displaced by `displacement`.
    fixed : xarray.DataArray
        Reference volume.
    displacement : (4, 4) numpy.ndarray
        Known fixed-to-moving world transform, which registration should recover.
    registered : xarray.DataArray
        `moving` resampled onto `fixed` by `register_volume`.
    transform : numpy.ndarray or xarray.DataArray
        Transform estimated by `register_volume`.
    diagnostics : confusius.registration.RegistrationDiagnostics
        Diagnostics returned by `register_volume`.
    """

    moving: xr.DataArray
    fixed: xr.DataArray
    displacement: npt.NDArray[np.float64]
    registered: xr.DataArray
    transform: npt.NDArray[np.floating] | xr.DataArray
    diagnostics: RegistrationDiagnostics


def _make_translation(offset: tuple[float, float, float]) -> npt.NDArray[np.float64]:
    """Return a homogeneous world translation.

    Parameters
    ----------
    offset : tuple of float
        Translation along world `(z, y, x)`.

    Returns
    -------
    (4, 4) numpy.ndarray
        Translation matrix.
    """
    translation = np.eye(4)
    translation[:3, 3] = offset
    return translation


@pytest.fixture(scope="session")
def make_feature_volume() -> Callable[..., xr.DataArray]:
    """Factory for a smooth `(k, j, i)` volume of off-centre Gaussian blobs.

    Returns a callable `make(shape, spacing, origin, displacement=None)`. The blobs
    are an analytic function of the world position, so `displacement` (a `(4, 4)`
    world transform) moves the content exactly, without resampling: registering the
    displaced volume to the undisplaced one recovers `displacement`. Smooth,
    asymmetric content keeps the optimum unique and reachable in few iterations.
    """

    def _make(
        shape: tuple[int, int, int] = (16, 16, 16),
        spacing: tuple[float, float, float] = (0.2, 0.1, 0.15),
        origin: tuple[float, float, float] = (1.0, 2.0, 3.0),
        displacement: npt.NDArray[np.float64] | None = None,
    ) -> xr.DataArray:
        """Build the feature volume on the requested grid.

        Parameters
        ----------
        shape : tuple of int, default: (16, 16, 16)
            Number of voxels along `(k, j, i)`.
        spacing : tuple of float, default: (0.2, 0.1, 0.15)
            Voxel spacing along `(k, j, i)`.
        origin : tuple of float, default: (1.0, 2.0, 3.0)
            World position of the first voxel along `(z, y, x)`.
        displacement : (4, 4) numpy.ndarray, optional
            World transform applied to the content. If not provided, the blobs stay
            at their reference positions.

        Returns
        -------
        xarray.DataArray
            Float32 VoxelData volume.
        """
        steps = np.asarray(spacing, dtype=np.float64)
        start = np.asarray(origin, dtype=np.float64)
        points = start[:, None] + steps[:, None] * np.indices(shape).reshape(3, -1)
        if displacement is not None:
            pull = np.linalg.inv(displacement)
            points = pull[:3, :3] @ points + pull[:3, 3:]
        extent = (np.asarray(shape) - 1) * steps
        # A singleton axis has no extent: blobs then sit in its plane, unit wide.
        scale = np.where(extent > 0, extent, 1.0)
        values = np.zeros(points.shape[1])
        for centre, amplitude, width in _FEATURE_BLOBS:
            offset = points - (start + np.asarray(centre) * extent)[:, None]
            offset /= width * scale[:, None]
            values += amplitude * np.exp(-0.5 * (offset**2).sum(axis=0))
        return create_voxeldata(
            values.reshape(shape).astype(np.float32),
            dims=("k", "j", "i"),
            spacing=spacing,
            origin=origin,
        )

    return _make


@pytest.fixture
def sample_voxeldata_2d_registration():
    """Singleton-k registration image with a centred square and 0.1 mm in-plane spacing."""
    img = np.zeros((1, 32, 32), dtype=np.float32)
    img[:, 12:20, 12:20] = 100.0
    return create_voxeldata(
        img,
        dims=("k", "j", "i"),
        spacing=(1.0, 0.1, 0.1),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def sample_voxeldata_3d_registration():
    """3D registration volume with a centred cube and unit spacing."""
    vol = np.zeros((16, 16, 16), dtype=np.float32)
    vol[6:10, 6:10, 6:10] = 100.0
    return create_voxeldata(
        vol,
        dims=("k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def sample_voxeldata_3d_feature_registration(make_feature_volume):
    """Smooth 3D registration volume with off-centre blobs and anisotropic spacing.

    Shape: (16, 16, 16), spacing (0.2, 0.1, 0.15), origin (1.0, 2.0, 3.0).
    """
    return make_feature_volume()


@pytest.fixture
def sample_voxeldata_2dt_registration(sample_voxeldata_2d_registration):
    """Singleton-k+time registration DataArray with five identical frames."""
    n_frames = 5
    return create_voxeldata(
        np.stack([sample_voxeldata_2d_registration.values] * n_frames, axis=0),
        dims=("time", "k", "j", "i"),
        time=np.arange(n_frames) * 0.1,
        spacing=(1.0, 0.1, 0.1),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def sample_voxeldata_3dt_registration(sample_voxeldata_3d_registration):
    """3D+time registration DataArray with three identical frames."""
    n_frames = 3
    return create_voxeldata(
        np.stack([sample_voxeldata_3d_registration.values] * n_frames, axis=0),
        dims=("time", "k", "j", "i"),
        time=np.arange(n_frames) * 0.1,
        spacing=(1.0, 1.0, 1.0),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture
def sample_voxeldata_2d_extra_dim_registration(sample_voxeldata_2d_registration):
    """Singleton-k registration DataArray with a `component` and a `time` extra dim.

    Each `(component, time)` slice has a distinct off-centre square so that
    resampling results can be told apart per slice.
    """
    n_components, n_frames = 3, 2
    base = np.zeros((1, 32, 32), dtype=np.float32)
    slices = []
    for c in range(n_components):
        for _t in range(n_frames):
            frame = base.copy()
            offset = 2 * c
            frame[:, 10 + offset : 18 + offset, 10 + offset : 18 + offset] = 100.0
            slices.append(frame)
    data = np.stack(slices, axis=0).reshape(n_components, n_frames, 1, 32, 32)
    return create_voxeldata(
        data,
        dims=("component", "time", "k", "j", "i"),
        extra_coords={"component": np.arange(n_components)},
        time=np.arange(n_frames) * 0.1,
        spacing=(1.0, 0.1, 0.1),
        origin=(0.0, 0.0, 0.0),
    )


@pytest.fixture(scope="module")
def translation_registration(make_feature_volume) -> RegistrationCase:
    """Translation registration of a feature volume shifted by a known offset.

    Module-scoped so that the tests reading one registration share it; they must
    not modify it.
    """
    fixed = make_feature_volume()
    displacement = _make_translation((0.25, -0.13, 0.18))
    moving = fixed.vd.apply_affine(displacement)
    registered, transform, diagnostics = register_volume(
        moving,
        fixed,
        transform_type="translation",
        learning_rate=0.5,
        number_of_iterations=50,
    )
    return RegistrationCase(
        moving, fixed, displacement, registered, transform, diagnostics
    )


@pytest.fixture(scope="module")
def bspline_registration(make_feature_volume) -> RegistrationCase:
    """B-spline registration of a feature volume shifted by a known offset.

    Module-scoped because it is the slowest registration of the suite; the tests
    reading it must not modify it. The learning rate stays `"auto"`: a fixed rate
    diverges on B-spline control points.
    """
    fixed = make_feature_volume()
    displacement = _make_translation((0.3, -0.2, 0.25))
    moving = fixed.vd.apply_affine(displacement)
    registered, transform, diagnostics = register_volume(
        moving, fixed, transform_type="bspline", mesh_size=(1, 1, 1)
    )
    return RegistrationCase(
        moving, fixed, displacement, registered, transform, diagnostics
    )
