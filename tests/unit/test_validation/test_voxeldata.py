"""Tests for the acquisition checks ConfUSIus adds to VoxelData validation.

Generic model validation (dimensions, coordinates, geometry, canonicalization) is
tested in the `voxeldata` package.
"""

from typing import Any

import numpy as np
import pytest
import voxeldata
import xarray as xr

from confusius.validation import canonicalize_voxeldata, validate_voxeldata
from confusius.xarray import create_voxeldata

_SLICE_TIME_ATTRS = {
    "units": "s",
    "volume_acquisition_reference": "start",
    "volume_acquisition_duration": 0.1,
}


def _add_slice_time(
    data: xr.DataArray,
    *,
    offset: float = 0.0,
    attrs: dict[str, Any] = _SLICE_TIME_ATTRS,
) -> xr.DataArray:
    """Attach `(time, k)` slice timestamps to a time series.

    Parameters
    ----------
    data : xarray.DataArray
        VoxelData time series.
    offset : float, default: 0.0
        Delay between each volume's onset and its first slice. Successive slices
        along `k` follow 0.1 s apart.
    attrs : dict[str, Any], default: _SLICE_TIME_ATTRS
        Attributes of the `slice_time` coordinate.

    Returns
    -------
    xarray.DataArray
        `data` with a `slice_time` coordinate.
    """
    values = data.time.values[:, np.newaxis] + offset + np.arange(data.sizes["k"]) * 0.1
    return data.assign_coords(
        slice_time=xr.DataArray(values, dims=("time", "k"), attrs=attrs)
    )


def test_validate_voxeldata_accepts_time_first_slice_time(sample_voxeldata_3dt) -> None:
    """`slice_time` is a valid optional VoxelData timing coordinate."""
    validate_voxeldata(_add_slice_time(sample_voxeldata_3dt))


@pytest.mark.parametrize(
    ("slice_time_options", "match"),
    [
        ({"attrs": {}}, "missing required 'units'"),
        ({"attrs": {"units": "s"}}, "missing 'volume_acquisition_reference'"),
        (
            {"attrs": {**_SLICE_TIME_ATTRS, "volume_acquisition_reference": "middle"}},
            "'volume_acquisition_reference' must be one of",
        ),
        (
            {"attrs": {"units": "s", "volume_acquisition_reference": "start"}},
            "missing 'volume_acquisition_duration'",
        ),
        ({"offset": np.nan}, "non-finite"),
        # The last slice would end 0.6 s after onsets that are 0.5 s apart.
        ({"offset": 0.2}, "fall outside their own volume"),
    ],
    ids=[
        "no-units",
        "no-reference",
        "invalid-reference",
        "no-duration",
        "non-finite",
        "outside-volume-window",
    ],
)
def test_validate_voxeldata_rejects_invalid_slice_time(
    sample_voxeldata_3dt, slice_time_options, match
) -> None:
    """`slice_time` needs metadata and finite values within each volume's window."""
    data = _add_slice_time(sample_voxeldata_3dt, **slice_time_options)

    with pytest.raises(ValueError, match=match):
        validate_voxeldata(data)


@pytest.mark.parametrize("dims", [("k", "time"), ("k",), ("time", "k", "j")])
def test_validate_voxeldata_rejects_slice_time_not_time_by_sweep(
    sample_voxeldata_3dt, dims
) -> None:
    """Time-series `slice_time` must have dims `(time, <sweep_dim>)`."""
    data = sample_voxeldata_3dt.assign_coords(
        slice_time=xr.DataArray(
            np.zeros([sample_voxeldata_3dt.sizes[dim] for dim in dims]),
            dims=dims,
            attrs=_SLICE_TIME_ATTRS,
        )
    )

    with pytest.raises(ValueError, match="must have dims"):
        validate_voxeldata(data)


def test_validate_voxeldata_requires_1d_slice_time_with_scalar_time(
    sample_voxeldata_3dt,
) -> None:
    """Single-volume snapshots can keep 1D `slice_time` metadata, but not 2D."""
    snapshot = sample_voxeldata_3dt.isel(time=0)
    data = snapshot.assign_coords(
        slice_time=xr.DataArray(
            np.arange(snapshot.sizes["k"]) * 0.1, dims=("k",), attrs=_SLICE_TIME_ATTRS
        )
    )
    grid = snapshot.assign_coords(
        slice_time=xr.DataArray(
            np.zeros((snapshot.sizes["k"], snapshot.sizes["j"])),
            dims=("k", "j"),
            attrs=_SLICE_TIME_ATTRS,
        )
    )

    validate_voxeldata(data)
    with pytest.raises(ValueError, match="must be 1D when `time` is scalar"):
        validate_voxeldata(grid)


def test_canonicalize_voxeldata_defaults_slice_time_metadata(
    sample_voxeldata_3dt,
) -> None:
    """Missing `slice_time` metadata defaults to seconds, onsets, and the slice step."""
    data = _add_slice_time(sample_voxeldata_3dt, attrs={})

    with pytest.warns(UserWarning, match="'slice_time' coordinate is missing"):
        result = canonicalize_voxeldata(data)

    assert result.slice_time.attrs == {
        "units": "s",
        "volume_acquisition_reference": "start",
        "volume_acquisition_duration": pytest.approx(0.1),
    }
    assert data.slice_time.attrs == {}


def test_validate_voxeldata_can_forbid_extra_dims(
    sample_voxeldata_3dt, sample_voxeldata_3dt_pose
) -> None:
    """`allow_extra_dims=False` rejects dimensions other than time, pose and voxels."""
    data = sample_voxeldata_3dt.expand_dims(region=["roi"])

    validate_voxeldata(data)
    validate_voxeldata(sample_voxeldata_3dt_pose, allow_extra_dims=False)
    with pytest.raises(ValueError, match="Unexpected dimensions"):
        validate_voxeldata(data, allow_extra_dims=False)


def test_validate_voxeldata_can_require_time(sample_voxeldata_3d) -> None:
    """`require_time=True` rejects arrays without a time dimension."""
    with pytest.raises(ValueError, match="must have a 'time' dimension"):
        validate_voxeldata(sample_voxeldata_3d, require_time=True)


def test_validate_voxeldata_can_forbid_pose(sample_voxeldata_3dt_pose) -> None:
    """`allow_pose=False` rejects valid multi-pose VoxelData arrays."""
    with pytest.raises(ValueError, match="must not have a 'pose' dimension"):
        validate_voxeldata(sample_voxeldata_3dt_pose, allow_pose=False)


def test_validate_voxeldata_rejects_pose_without_labels(
    sample_voxeldata_3dt_pose,
) -> None:
    """Poses are identified by label, so a `pose` dimension needs a coordinate."""
    unlabeled = sample_voxeldata_3dt_pose.drop_vars("pose")

    with pytest.raises(
        ValueError, match="Missing required coordinate for dimension 'pose'"
    ):
        validate_voxeldata(unlabeled)


def test_validate_voxeldata_regular_spacing_core_includes_time(
    sample_voxeldata_3dt,
) -> None:
    """`core` regular-spacing checks include `time`; `space` ones ignore it."""
    time = sample_voxeldata_3dt.time.values.copy()
    time[3] += 0.2
    irregular = sample_voxeldata_3dt.assign_coords(
        time=sample_voxeldata_3dt.time.copy(data=time)
    )

    validate_voxeldata(
        irregular, require_regular_spacing=True, regular_spacing_dims="space"
    )
    with pytest.raises(ValueError, match="must have regular spacing"):
        validate_voxeldata(
            irregular, require_regular_spacing=True, regular_spacing_dims="core"
        )


def test_validate_voxeldata_regular_spacing_core_includes_pose() -> None:
    """`core` regular-spacing checks include pose labels, which VoxelData ignores."""
    data = create_voxeldata(
        np.arange(3),
        dims=("pose",),
        pose=[0, 1, 4],
        voxel_to_world=np.stack([np.eye(4)] * 3),
    )

    validate_voxeldata(data)
    with pytest.raises(ValueError, match="pose.*regular spacing"):
        validate_voxeldata(
            data, require_regular_spacing=True, regular_spacing_dims="core"
        )


def test_validate_voxeldata_can_require_uniform_time(sample_voxeldata_3dt) -> None:
    """`require_uniform_time=True` rejects irregularly sampled time."""
    time = sample_voxeldata_3dt.time.values.copy()
    time[3] += 0.2
    irregular = sample_voxeldata_3dt.assign_coords(
        time=sample_voxeldata_3dt.time.copy(data=time)
    )

    validate_voxeldata(sample_voxeldata_3dt, require_uniform_time=True)
    with pytest.raises(ValueError, match="Non-uniform 'time' coordinates"):
        validate_voxeldata(irregular, require_uniform_time=True)


@pytest.mark.parametrize(
    ("key", "match"),
    [
        ("units", "missing required 'units' metadata"),
        ("volume_acquisition_reference", "missing 'volume_acquisition_reference'"),
        ("volume_acquisition_duration", "missing 'volume_acquisition_duration'"),
    ],
)
def test_validate_voxeldata_rejects_missing_time_metadata(
    sample_voxeldata_3dt, key, match
) -> None:
    """The `time` coordinate must carry its units and acquisition metadata."""
    del sample_voxeldata_3dt.time.attrs[key]

    with pytest.raises(ValueError, match=match):
        validate_voxeldata(sample_voxeldata_3dt)


@pytest.mark.parametrize(
    ("key", "value", "match"),
    [
        (
            "volume_acquisition_reference",
            "middle",
            "volume_acquisition_reference.*start.*center.*end",
        ),
        (
            "volume_acquisition_duration",
            0.0,
            "volume_acquisition_duration must be positive and finite",
        ),
    ],
)
def test_validate_voxeldata_rejects_invalid_time_metadata(
    sample_voxeldata_3dt, key, value, match
) -> None:
    """Acquisition metadata must name a known reference and a positive duration."""
    sample_voxeldata_3dt.time.attrs[key] = value

    with pytest.raises(ValueError, match=match):
        validate_voxeldata(sample_voxeldata_3dt)


def test_validate_voxeldata_rejects_geometry_depending_on_other_dims() -> None:
    """Only `pose` may index the affine stack in ConfUSIus, unlike in VoxelData."""
    affines = np.tile(np.eye(4), (3, 1, 1))
    affines[:, 2, 3] = [0.0, 0.3, 0.6]
    data = voxeldata.create_voxeldata(
        np.zeros((3, 1, 4, 4)),
        dims=("time", "k", "j", "i"),
        time=[0.0, 1.0, 2.0],
        voxel_to_world=affines,
        geometry_dims=("time",),
    )

    with pytest.raises(ValueError, match=r"one per label of \['time'\]"):
        validate_voxeldata(data)


def test_canonicalize_voxeldata_reorders_slice_time(sample_voxeldata_3dt) -> None:
    """`slice_time` is made time-first again along with the array."""
    data = _add_slice_time(sample_voxeldata_3dt)

    result = canonicalize_voxeldata(data.transpose("k", "j", "i", "time"))

    assert result["slice_time"].dims == ("time", "k")
    assert result.dims == data.dims


@pytest.mark.parametrize(
    "dims",
    [
        ("time", "component", "pose", "k", "j", "i"),
        ("pose", "time", "component", "k", "j", "i"),
    ],
)
def test_canonicalize_voxeldata_keeps_leading_dimension_order(dims) -> None:
    """Leading dims and pose-dependent `time` keep their order through validation."""
    sizes = {"time": 3, "component": 2, "pose": 2, "k": 1, "j": 2, "i": 3}
    values = np.arange(np.prod([sizes[dim] for dim in dims])).reshape(
        tuple(sizes[dim] for dim in dims)
    )
    data = create_voxeldata(
        values,
        dims=dims,
        voxel_to_world=np.stack([np.eye(4)] * 2),
        dt=1.0,
        t0=[0.0, 0.2],
    )
    validate_voxeldata(data.assign_coords(time=data.time.transpose("pose", "time")))

    canonical = canonicalize_voxeldata(data)

    assert canonical.dims == dims
    np.testing.assert_array_equal(canonical.values, values)
    np.testing.assert_allclose(
        canonical.time.transpose("time", "pose"), [[0, 0.2], [1, 1.2], [2, 2.2]]
    )


def test_canonicalize_voxeldata_defaults_time_metadata() -> None:
    """Missing `time` metadata defaults to onsets and the sampling step, with a warning."""
    data = voxeldata.create_voxeldata(
        np.zeros((3, 1, 2, 3)),
        dims=("time", "k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
        dt=0.5,
    )

    with pytest.warns(UserWarning, match="defaulting"):
        result = canonicalize_voxeldata(data)

    assert result.time.attrs["volume_acquisition_reference"] == "start"
    assert result.time.attrs["volume_acquisition_duration"] == 0.5
    assert "volume_acquisition_duration" not in data.time.attrs


def test_canonicalize_voxeldata_cannot_default_single_volume_duration() -> None:
    """One timestamp has no sampling step, so a missing duration is not invented."""
    data = voxeldata.create_voxeldata(
        np.zeros((1, 1, 2, 3)),
        dims=("time", "k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
        dt=0.5,
    )

    with (
        pytest.warns(UserWarning, match="defaulting"),
        pytest.raises(ValueError, match="missing 'volume_acquisition_duration'"),
    ):
        canonicalize_voxeldata(data)


def test_canonicalize_voxeldata_forwards_requirements(sample_voxeldata_3dt) -> None:
    """Canonicalization checks the same `require_*` options as validation."""
    with pytest.raises(ValueError, match="transmit_frequency"):
        canonicalize_voxeldata(sample_voxeldata_3dt, require_velocity_attrs=True)
    with pytest.raises(ValueError, match="time"):
        canonicalize_voxeldata(sample_voxeldata_3dt.isel(time=0), require_time=True)
