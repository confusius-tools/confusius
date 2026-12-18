"""Unit tests for confusius.io.nifti module."""

import json
import warnings
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Literal
from unittest.mock import patch

import dask
import dask.array as da
import nibabel as nib
import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from dask import delayed
from voxeldata import apply_affine

from confusius.io.nifti import (
    convert_from_nifti,
    convert_to_nifti,
    load_nifti,
    save_nifti,
)
from confusius.multipose import stack_poses
from confusius.xarray import create_voxeldata

_TIMING_FIELDS = frozenset(
    {
        "RepetitionTime",
        "DelayAfterTrigger",
        "DelayTime",
        "VolumeTiming",
        "FrameAcquisitionDuration",
    }
)
"""Sidecar fields that describe volume timing."""


def _swap_axis_order(affine: npt.ArrayLike) -> np.ndarray:
    """Convert an affine between NIfTI and ConfUSIus axis orders.

    Parameters
    ----------
    affine : (4, 4) array-like
        Affine in NIfTI `(x, y, z)` or ConfUSIus `(z, y, x)` order.

    Returns
    -------
    (4, 4) numpy.ndarray
        The same affine with its spatial rows and columns reversed.
    """
    return np.asarray(affine)[[2, 1, 0, 3]][:, [2, 1, 0, 3]]


def _make_image(
    shape: tuple[int, ...],
    *,
    zooms: tuple[float, ...] | None = None,
    xyzt_units: tuple[str, str] | None = None,
) -> nib.Nifti1Image:
    """Build an identity-affine NIfTI-1 image holding distinct voxel values.

    Parameters
    ----------
    shape : tuple[int, ...]
        Image shape in NIfTI axis order.
    zooms : tuple[float, ...], optional
        Header `pixdim` entries, one per axis. If not provided, NiBabel's defaults
        are kept.
    xyzt_units : tuple[str, str], optional
        NIfTI spatial and temporal unit names. If not provided, both stay unknown.

    Returns
    -------
    nibabel.nifti1.Nifti1Image
        In-memory image with `float32` values `0, 1, 2, ...`.
    """
    data = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    image = nib.Nifti1Image(data, np.eye(4))
    if zooms is not None:
        image.header.set_zooms(zooms)
    if xyzt_units is not None:
        image.header.set_xyzt_units(*xyzt_units)
    return image


def _get_sidecar_path(nifti_path: Path) -> Path:
    """Return the JSON sidecar path of a `.nii` or `.nii.gz` file.

    Parameters
    ----------
    nifti_path : pathlib.Path
        Path to the NIfTI file.

    Returns
    -------
    pathlib.Path
        Path to the sidecar next to `nifti_path`.
    """
    return nifti_path.with_suffix("").with_suffix(".json")


def _write_nifti(
    path: Path, image: nib.Nifti1Image, sidecar: dict[str, Any] | None = None
) -> Path:
    """Write a NIfTI image and, optionally, its JSON sidecar.

    Parameters
    ----------
    path : pathlib.Path
        Output `.nii` or `.nii.gz` path.
    image : nibabel.nifti1.Nifti1Image
        Image to write.
    sidecar : dict[str, Any], optional
        Sidecar content. If not provided, no sidecar is written.

    Returns
    -------
    pathlib.Path
        `path`, for chaining into `load_nifti`.
    """
    image.to_filename(path)
    if sidecar is not None:
        _get_sidecar_path(path).write_text(json.dumps(sidecar))
    return path


def _read_sidecar(nifti_path: Path) -> dict[str, Any]:
    """Read the JSON sidecar written next to a NIfTI file.

    Parameters
    ----------
    nifti_path : pathlib.Path
        Path to the NIfTI file.

    Returns
    -------
    dict[str, Any]
        Sidecar content.
    """
    return json.loads(_get_sidecar_path(nifti_path).read_text())


def _make_slice_time(
    values: npt.ArrayLike,
    dims: tuple[str, ...],
    *,
    reference: str = "start",
    duration: float | np.floating = 0.05,
    units: str = "s",
) -> xr.DataArray:
    """Build a `slice_time` coordinate carrying its acquisition metadata.

    Parameters
    ----------
    values : array-like
        Absolute slice timestamps.
    dims : tuple[str, ...]
        Dimensions of `values`.
    reference : {"start", "center", "end"}, default: "start"
        Part of each slice acquisition the timestamps refer to.
    duration : float or numpy.floating, default: 0.05
        Acquisition duration of one slice, in `units`.
    units : str, default: "s"
        Time units of `values` and `duration`.

    Returns
    -------
    xarray.DataArray
        Coordinate to assign as `slice_time`.
    """
    return xr.DataArray(
        values,
        dims=dims,
        attrs={
            "units": units,
            "volume_acquisition_reference": reference,
            "volume_acquisition_duration": duration,
        },
    )


@contextmanager
def _warns_each(*patterns: str) -> Generator[None, None, None]:
    """Expect a `UserWarning` matching each pattern, and no other warning.

    Nested `pytest.warns` contexts re-emit the warnings they do not match, so any
    warning left unmatched reaches the suite's `error` filter.

    Parameters
    ----------
    *patterns : str
        Regular expressions, each matched by at least one emitted warning.

    Yields
    ------
    None
        Control to the block expected to warn.
    """
    with ExitStack() as stack:
        for pattern in patterns:
            stack.enter_context(pytest.warns(UserWarning, match=pattern))
        yield


@pytest.fixture
def spatial_volume(sample_voxeldata_3d: xr.DataArray) -> xr.DataArray:
    """`sample_voxeldata_3d` without the scalar `time` that adds timing metadata."""
    return sample_voxeldata_3d.drop_vars("time")


class TestLoadNifti:
    """Tests for load_nifti function."""

    @pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
    @pytest.mark.parametrize("indices", [(10, 2, 1), (2,)])
    def test_load_chunk_template(self, tmp_path, rng, extension, indices):
        """Templates stack numeric chunks lazily with their geometry and timing."""
        paths = {}
        for index in indices:
            label = "01" if index == 1 else str(index)
            path = tmp_path / f"sub-01_chunk-{label}_pwd{extension}"
            affine = np.eye(4)
            affine[0, 3] = index
            image = nib.Nifti1Image(rng.random((2, 3, 4, 5)).astype(np.float32), affine)
            image.header.set_xyzt_units("mm", "sec")
            image.header["toffset"] = index
            image.to_filename(path)
            paths[index] = path
        # Non-integer chunks and unrelated filenames must not be loaded.
        (tmp_path / f"sub-01_chunk-other_pwd{extension}").touch()
        (tmp_path / f"sub-02_chunk-03_pwd{extension}").touch()
        (tmp_path / f"sub-01_chunk-03_pwd{extension}").mkdir()
        template = tmp_path / f"sub-01_chunk-{{chunk}}_pwd{extension}"
        actual = load_nifti(template, chunks=1, coordinate_affine="sform")
        ordered = sorted(indices)
        expected = stack_poses(
            [
                load_nifti(paths[i], chunks=1, coordinate_affine="sform")
                for i in ordered
            ],
            pose=ordered,
        )
        xr.testing.assert_equal(actual, expected)
        np.testing.assert_array_equal(
            actual.vd.voxel_to_world, expected.vd.voxel_to_world
        )
        np.testing.assert_array_equal(actual.vd.transforms["sform"], np.eye(4))
        np.testing.assert_array_equal(actual.pose, ordered)
        assert actual.chunks is not None
        assert max(actual.chunks[0]) == 1

    def test_load_chunk_template_no_matches(self, tmp_path):
        """An unmatched template reports the missing chunks explicitly."""
        with pytest.raises(FileNotFoundError, match="No NIfTI chunks match"):
            load_nifti(tmp_path / "sub-01_chunk-{chunk}_pwd.nii")

    @pytest.mark.parametrize(
        "template", ["{chunk}/pwd.nii", "chunk-{chunk}_{chunk}_pwd.nii"]
    )
    def test_load_chunk_template_invalid(self, tmp_path, template):
        """Only one filename placeholder is supported."""
        with pytest.raises(ValueError, match="exactly one"):
            load_nifti(tmp_path / template)

    @pytest.mark.parametrize(
        ("shape", "expected_dims"),
        [
            ((5,), ("k", "j", "i")),
            ((8, 6), ("k", "j", "i")),
            ((10, 8, 6), ("k", "j", "i")),
            ((7, 5, 4, 3), ("time", "k", "j", "i")),
            ((2, 3, 4, 5, 6), ("dim4", "time", "k", "j", "i")),
        ],
    )
    def test_load_nifti_reverses_axes_into_canonical_dims(
        self, tmp_path: Path, shape: tuple[int, ...], expected_dims: tuple[str, ...]
    ) -> None:
        """Axes load lazily in reversed order, with missing voxel dims as singletons."""
        image = _make_image(shape)

        loaded = load_nifti(_write_nifti(tmp_path / "image.nii.gz", image))

        reversed_values = np.asarray(image.dataobj).T
        padding = (1,) * (len(expected_dims) - reversed_values.ndim)
        assert loaded.dims == expected_dims
        assert isinstance(loaded.data, da.Array)
        assert loaded.dtype == np.float32
        np.testing.assert_array_equal(
            loaded.values, reversed_values.reshape(padding + reversed_values.shape)
        )

    @pytest.mark.parametrize(("repetition_time", "step"), [(0.5, 0.5), (0.0, 1.0)])
    def test_load_nifti_spaces_time_by_header_repetition_time(
        self, tmp_path: Path, repetition_time: float, step: float
    ) -> None:
        """`pixdim[4]` spaces the time coordinate; a zero TR yields frame indices."""
        image = _make_image((2, 3, 4, 5), zooms=(1.0, 1.0, 1.0, repetition_time))

        loaded = load_nifti(_write_nifti(tmp_path / "recording.nii.gz", image))

        np.testing.assert_allclose(loaded.time, step * np.arange(5))

    def test_load_nifti_sizes_auto_chunks_for_scaled_values(
        self, tmp_path: Path
    ) -> None:
        """Auto chunks stay within the chunk-size limit once int16 is scaled to float64."""
        img = nib.Nifti1Image(
            np.zeros((32, 32, 32), dtype=np.int16), np.eye(4), dtype=np.int16
        )
        img.header.set_slope_inter(0.5, 0.0)
        nifti_path = tmp_path / "scaled.nii"
        img.to_filename(nifti_path)

        with dask.config.set({"array.chunk-size": "1KiB"}):
            data = load_nifti(nifti_path, chunks="auto")

        assert data.data.blocks[0, 0, 0].compute().nbytes <= 1024

    def test_load_nifti_labels_extra_dims_from_sidecar(self, tmp_path: Path) -> None:
        """Sidecar names and coordinates label extra axes and leave no attrs behind."""
        path = _write_nifti(
            tmp_path / "two_extras.nii.gz",
            _make_image((6, 5, 3, 4, 2, 3)),
            {
                "ConfUSIusDim4Name": "channel",
                "ConfUSIusDim5Name": "echo",
                "ConfUSIusDim4Coordinates": [3.0, 7.0],
                "ConfUSIusDim5Coordinates": [10.0, 20.0, 30.0],
            },
        )

        loaded = load_nifti(path)

        assert loaded.dims == ("channel", "echo", "time", "k", "j", "i")
        np.testing.assert_array_equal(loaded.channel, [3.0, 7.0])
        np.testing.assert_array_equal(loaded.echo, [10.0, 20.0, 30.0])
        assert not any(str(key).startswith("dim") for key in loaded.attrs)

    @pytest.mark.parametrize(
        ("pixdim", "expected"),
        [(2.5, [0.0, 2.5, 5.0]), (-2.0, [0.0, -2.0, -4.0]), (0.0, [0.0, 1.0, 2.0])],
    )
    def test_load_nifti_spaces_unlabelled_extra_dim_by_pixdim(
        self, tmp_path: Path, pixdim: float, expected: list[float]
    ) -> None:
        """A named axis without sidecar labels uses its signed `pixdim`, or indices."""
        image = _make_image((6, 5, 4, 1, 3))
        image.header["pixdim"][5] = pixdim
        path = _write_nifti(
            tmp_path / "component.nii.gz", image, {"ConfUSIusDim4Name": "component"}
        )

        loaded = load_nifti(path)

        # The singleton NIfTI time slot only pads the extra axis to position 4.
        assert loaded.dims == ("component", "k", "j", "i")
        np.testing.assert_array_equal(loaded.component, expected)

    def test_load_nifti_rejects_reserved_extra_dim_names(self, tmp_path: Path) -> None:
        """Extra axes named like a voxel or world dim keep their `dim{N}` name."""
        path = _write_nifti(
            tmp_path / "reserved.nii.gz",
            _make_image((1, 1, 2, 1, 3, 2)),
            {"ConfUSIusDim4Name": "k", "ConfUSIusDim5Name": "x"},
        )

        with _warns_each("dim4_name 'k' is a reserved", "dim5_name 'x' is a reserved"):
            loaded = load_nifti(path)

        assert loaded.dims == ("dim4", "dim5", "k", "j", "i")
        assert loaded.shape == (3, 2, 2, 1, 1)
        np.testing.assert_array_equal(loaded.dim4, [0.0, 1.0, 2.0])

    @pytest.mark.parametrize(
        ("header_unit", "expected"),
        [("meter", "m"), ("mm", "mm"), ("micron", "um"), ("unknown", "mm")],
    )
    def test_load_nifti_world_units_from_header(
        self, tmp_path: Path, header_unit: str, expected: str
    ) -> None:
        """World units follow the header, and unknown units are read as millimeters."""
        image = _make_image((4, 3, 2), xyzt_units=(header_unit, "sec"))

        loaded = load_nifti(_write_nifti(tmp_path / "units.nii.gz", image))

        assert loaded.vd.world_units == expected
        assert {loaded.coords[name].attrs["units"] for name in "zyx"} == {expected}

    def test_load_nifti_creates_slice_time_coordinate_from_sidecar(
        self, tmp_path: Path
    ) -> None:
        """Slice timing sidecar metadata becomes a `slice_time` coordinate on load."""
        path = _write_nifti(
            tmp_path / "slice_time_sidecar.nii.gz",
            _make_image((2, 3, 4, 5)),
            {
                "RepetitionTime": 1.0,
                "SliceTiming": [0.0, 0.1, 0.2, 0.3],
                "SliceEncodingDirection": "k",
            },
        )

        loaded = load_nifti(path)

        assert loaded.coords["slice_time"].dims == ("time", "k")
        np.testing.assert_allclose(
            loaded.coords["slice_time"].values,
            np.arange(5)[:, np.newaxis] + np.array([0.0, 0.1, 0.2, 0.3]),
        )

    @pytest.mark.parametrize(
        ("header_unit", "time_unit", "factor"),
        [
            ("sec", "s", 1),
            ("msec", "ms", 1000),
            ("usec", "us", 1_000_000),
            ("unknown", None, 1),
        ],
    )
    def test_load_nifti_scalar_time_sidecar_converts_to_header_time_units(
        self, tmp_path: Path, header_unit, time_unit, factor
    ) -> None:
        """Timing and processing metadata use the loaded time coordinate's units."""
        path = _write_nifti(
            tmp_path / "scalar_time.nii.gz",
            _make_image((5, 4, 3), xyzt_units=("mm", header_unit)),
            {
                "VolumeTiming": [2.05],
                "FrameAcquisitionDuration": 0.4,
                "SliceTiming": [0.0, 0.1, 0.2],
                "SliceEncodingDirection": "k",
                "ClutterFilterWindowDuration": 400,
                "ClutterFilterWindowStride": 300,
                "PowerDopplerIntegrationDuration": 200,
                "ConfUSIusAxialVelocityIntegrationDuration": 160,
                "ConfUSIusBmodeIntegrationDuration": 100,
            },
        )

        loaded = load_nifti(path)

        time = loaded.coords["time"]
        assert time.dims == ()
        assert time.item() == pytest.approx(2.05 * factor)
        assert time.attrs.get("units") == time_unit
        assert time.attrs["volume_acquisition_reference"] == "start"
        assert time.attrs["volume_acquisition_duration"] == pytest.approx(0.4 * factor)
        assert loaded.coords["slice_time"].dims == ("k",)
        np.testing.assert_allclose(
            loaded.coords["slice_time"].values,
            np.array([2.05, 2.15, 2.25]) * factor,
        )
        assert not {"volume_timing", "volume_acquisition_duration"} & set(loaded.attrs)
        for attr, seconds in {
            "clutter_filter_window_duration": 0.4,
            "clutter_filter_window_stride": 0.3,
            "power_doppler_integration_duration": 0.2,
            "axial_velocity_integration_duration": 0.16,
            "bmode_integration_duration": 0.1,
        }.items():
            assert loaded.attrs[attr] == pytest.approx(seconds * factor)
        with pytest.warns(UserWarning, match="slice_time.*missing"):
            save_nifti(loaded, tmp_path / "roundtrip.nii.gz")
        roundtripped = _read_sidecar(tmp_path / "roundtrip.nii.gz")
        for key, milliseconds in {
            "ClutterFilterWindowDuration": 400,
            "ClutterFilterWindowStride": 300,
            "PowerDopplerIntegrationDuration": 200,
            "ConfUSIusAxialVelocityIntegrationDuration": 160,
            "ConfUSIusBmodeIntegrationDuration": 100,
        }.items():
            assert roundtripped[key] == pytest.approx(milliseconds)

    def test_load_nifti_scalar_time_invalid_slice_direction_preserves_fields(
        self, tmp_path: Path
    ) -> None:
        """Invalid scalar `SliceEncodingDirection` leaves slice fields untouched."""
        path = _write_nifti(
            tmp_path / "invalid_slice_direction.nii.gz",
            _make_image((5, 4, 3)),
            {
                "VolumeTiming": [2.05],
                "SliceTiming": [0.0, 0.1, 0.2],
                "SliceEncodingDirection": "invalid",
            },
        )

        with pytest.warns(UserWarning, match="SliceEncodingDirection"):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(2.05)
        assert "slice_time" not in loaded.coords
        assert loaded.attrs["slice_timing"] == [0.0, 0.1, 0.2]
        assert loaded.attrs["slice_encoding_direction"] == "invalid"

    def test_load_nifti_scalar_time_uses_first_of_several_volume_timings(
        self, tmp_path: Path
    ) -> None:
        """Scalar reconstruction uses the first timestamp when `VolumeTiming` is longer."""
        path = _write_nifti(
            tmp_path / "several_volume_timings.nii.gz",
            _make_image((5, 4, 3)),
            {"VolumeTiming": [2.05, 3.05]},
        )

        with _warns_each("multiple entries", "FrameAcquisitionDuration is REQUIRED"):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(2.05)

    def test_load_nifti_scalar_time_invalid_volume_timing_omits_time_coordinate(
        self, tmp_path: Path
    ) -> None:
        """Non-1D scalar `VolumeTiming` metadata is ignored after warning."""
        path = _write_nifti(
            tmp_path / "invalid_volume_timing.nii.gz",
            _make_image((5, 4, 3)),
            {"VolumeTiming": [[2.05]]},
        )

        with _warns_each("VolumeTiming", "not a non-empty 1D array"):
            loaded = load_nifti(path)

        assert "time" not in loaded.coords

    @pytest.mark.parametrize(
        ("sidecar", "expected_time", "warning"),
        [
            ({"RepetitionTime": 1.0}, 0.0, None),
            ({"RepetitionTime": 1.0, "DelayAfterTrigger": 1.25}, 1.25, None),
            (
                {"DelayAfterTrigger": 1.25},
                1.25,
                "recommends providing either RepetitionTime or VolumeTiming",
            ),
        ],
    )
    def test_load_nifti_scalar_time_starts_at_delay_after_trigger(
        self, tmp_path: Path, sidecar, expected_time, warning
    ) -> None:
        """Without `VolumeTiming`, a 3D payload is timed by its trigger delay."""
        path = _write_nifti(tmp_path / "delay.nii.gz", _make_image((5, 4, 3)), sidecar)

        with _warns_each(*([warning] if warning else [])):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(expected_time)
        assert not {"repetition_time", "delay_after_trigger"} & set(loaded.attrs)

    def test_load_nifti_scalar_time_invalid_slice_timing_shape_skips_slice_coordinate(
        self, tmp_path: Path
    ) -> None:
        """Non-1D scalar `SliceTiming` metadata is ignored after scalar time recovery."""
        path = _write_nifti(
            tmp_path / "invalid_slice_timing_shape.nii.gz",
            _make_image((5, 4, 3)),
            {
                "VolumeTiming": [2.05],
                "SliceTiming": [[0.0, 0.1, 0.2]],
                "SliceEncodingDirection": "k",
            },
        )

        with pytest.warns(UserWarning, match="SliceTiming"):
            loaded = load_nifti(path)

        assert loaded.coords["time"].item() == pytest.approx(2.05)
        assert "slice_time" not in loaded.coords

    def test_load_nifti_scalar_time_reverse_slice_direction_reverses_slice_order(
        self, tmp_path: Path
    ) -> None:
        """Scalar `SliceEncodingDirection` with trailing `-` reverses slice timing."""
        path = _write_nifti(
            tmp_path / "reverse_slice_direction.nii.gz",
            _make_image((5, 4, 3)),
            {
                "VolumeTiming": [2.0],
                "SliceTiming": [0.0, 1.0, 2.0],
                "SliceEncodingDirection": "k-",
            },
        )

        loaded = load_nifti(path)

        np.testing.assert_allclose(loaded.coords["slice_time"].values, [4.0, 3.0, 2.0])

    def test_load_nifti_delay_time_greater_than_repetition_time_warns(
        self, tmp_path: Path
    ) -> None:
        """Loading warns when `DelayTime` prevents inferring a positive duration."""
        path = _write_nifti(
            tmp_path / "delay_time_too_large.nii.gz",
            _make_image((2, 3, 4, 5), zooms=(1.0, 1.0, 1.0, 1.0)),
            {"RepetitionTime": 1.0, "DelayTime": 1.5},
        )

        with pytest.warns(UserWarning, match="cannot be inferred"):
            loaded = load_nifti(path)

        # The actual acquisition duration is unknown (`DelayTime` >= `RepetitionTime`
        # makes it non-positive), so `create_voxeldata` backfills a best-effort
        # duration from the time coordinate's own regular spacing (the repetition
        # time) -- the warning above is the only guard against that guess.
        assert loaded.coords["time"].attrs["volume_acquisition_duration"] == 1.0

    @pytest.mark.parametrize(
        ("header_unit", "time_unit", "factor"),
        [("sec", "s", 1), ("msec", "ms", 1000)],
    )
    def test_load_nifti_times_volumes_from_repetition_time_and_delays(
        self, tmp_path: Path, header_unit: str, time_unit: str, factor: int
    ) -> None:
        """Sidecar TR and delays give onsets and duration in the header's time units."""
        path = _write_nifti(
            tmp_path / "delays.nii.gz",
            _make_image(
                (2, 3, 4, 5),
                zooms=(1.0, 1.0, 1.0, 2.0 * factor),
                xyzt_units=("mm", header_unit),
            ),
            {"RepetitionTime": 2.0, "DelayAfterTrigger": 0.5, "DelayTime": 0.25},
        )

        loaded = load_nifti(path)

        time = loaded.coords["time"]
        assert time.attrs["units"] == time_unit
        np.testing.assert_allclose(
            time.values, np.array([0.5, 2.5, 4.5, 6.5, 8.5]) * factor
        )
        assert time.attrs["volume_acquisition_reference"] == "start"
        assert time.attrs["volume_acquisition_duration"] == pytest.approx(1.75 * factor)

    def test_load_nifti_volume_timing_sidecar_converts_to_header_time_units(
        self, tmp_path: Path
    ) -> None:
        """Sidecar `VolumeTiming` follows header time units when present."""
        path = _write_nifti(
            tmp_path / "volume_timing_ms.nii.gz",
            _make_image((2, 3, 4, 5), xyzt_units=("mm", "msec")),
            {"VolumeTiming": [0.0, 1.5, 2.8, 4.6, 6.0]},
        )

        with pytest.warns(
            UserWarning,
            match="FrameAcquisitionDuration is REQUIRED when VolumeTiming is used",
        ):
            loaded = load_nifti(path)

        assert loaded.coords["time"].attrs["units"] == "ms"
        np.testing.assert_allclose(
            loaded.coords["time"].values,
            [0.0, 1500.0, 2800.0, 4600.0, 6000.0],
        )

    @pytest.mark.parametrize(
        ("repetition_time", "fallback", "expected"),
        [
            (2.0, r"using NIfTI header `pixdim\[4\]`", [0, 2, 4, 6, 8]),
            (0.0, "Falling back to frame indices", [0, 1, 2, 3, 4]),
        ],
    )
    def test_load_nifti_ignores_volume_timing_of_wrong_length(
        self, tmp_path: Path, repetition_time: float, fallback: str, expected: list[int]
    ) -> None:
        """Mismatched `VolumeTiming` is replaced by the header TR, or by indices."""
        path = _write_nifti(
            tmp_path / "volume_timing_bad_length.nii.gz",
            _make_image((2, 3, 4, 5), zooms=(1.0, 1.0, 1.0, repetition_time)),
            {"FrameAcquisitionDuration": 0.25, "VolumeTiming": [0.0, 1.0, 2.0]},
        )

        with _warns_each("`VolumeTiming` length", fallback):
            loaded = load_nifti(path)

        np.testing.assert_allclose(loaded.coords["time"].values, expected)

    def test_load_nifti_invalid_volume_timing_uses_header_timing(
        self, tmp_path: Path
    ) -> None:
        """Invalid 4D `VolumeTiming` metadata is ignored after warning."""
        path = _write_nifti(
            tmp_path / "invalid_volume_timing_4d.nii.gz",
            _make_image((2, 3, 4, 5), zooms=(1.0, 1.0, 1.0, 2.0)),
            {"VolumeTiming": [[0.0, 1.0]]},
        )

        with _warns_each("VolumeTiming", "not a non-empty 1D array"):
            loaded = load_nifti(path)

        np.testing.assert_allclose(loaded.coords["time"].values, [0, 2, 4, 6, 8])

    def test_load_nifti_repetition_time_pixdim_mismatch_warns(
        self, tmp_path: Path
    ) -> None:
        """A sidecar `RepetitionTime` contradicting `pixdim[4]` wins, with a warning."""
        path = _write_nifti(
            tmp_path / "mismatch.nii.gz",
            _make_image((3, 4, 5, 6), zooms=(1.0, 1.0, 1.0, 2.0)),
            {"RepetitionTime": 1.0},
        )

        with pytest.warns(UserWarning, match="RepetitionTime"):
            loaded = load_nifti(path)

        np.testing.assert_allclose(
            loaded.coords["time"].values, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
        )

    def test_load_nifti_invalid_sidecar_warns(self, tmp_path: Path) -> None:
        """Loading warns when the sidecar violates fUSI-BIDS validation rules."""
        path = _write_nifti(
            tmp_path / "invalid_sidecar.nii.gz",
            _make_image((2, 3, 4, 5), zooms=(1.0, 1.0, 1.0, 1.0)),
            {"RepetitionTime": 1.0, "VolumeTiming": [0.0, 1.5, 2.0, 3.0, 4.0]},
        )

        with pytest.warns(
            UserWarning, match="fUSI-BIDS validation warning.*mutually exclusive"
        ):
            loaded = load_nifti(path)

        np.testing.assert_allclose(loaded.time, [0.0, 1.5, 2.0, 3.0, 4.0])

    def test_load_nifti_prefixes_validator_warnings_raised_as_errors(
        self, tmp_path: Path
    ) -> None:
        """A validator warning escalated to an error still names fUSI-BIDS validation."""
        path = _write_nifti(
            tmp_path / "delay_only.nii.gz",
            _make_image((5, 4, 3)),
            {"DelayAfterTrigger": 1.25},
        )

        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with pytest.raises(
                UserWarning, match="fUSI-BIDS validation warning: fUSI-BIDS recommends"
            ):
                load_nifti(path)

    @pytest.mark.parametrize(
        ("sform_code", "qform_code", "coordinate_affine", "primary"),
        [
            (5, 1, "auto", "sform"),
            (5, 0, "auto", "sform"),
            (0, 1, "auto", "qform"),
            (5, 1, "sform", "sform"),
            (5, 1, "qform", "qform"),
        ],
    )
    def test_load_nifti_coordinate_affine_selects_primary_form(
        self, tmp_path: Path, sform_code, qform_code, coordinate_affine, primary
    ) -> None:
        """The primary form is the geometry; the other valid form is stored against it."""
        forms = {
            "sform": np.diag([2.0, 3.0, 4.0, 1.0]),
            "qform": np.diag([5.0, 6.0, 7.0, 1.0]),
        }
        forms["sform"][:3, 3] = [10.0, 20.0, 30.0]
        forms["qform"][:3, 3] = [1.0, 2.0, 3.0]
        codes = {"sform": sform_code, "qform": qform_code}
        image = _make_image((4, 3, 2))
        # The image-level setters keep `image.affine` in sync with the header, so
        # NiBabel does not rewrite the forms on save.
        image.set_qform(forms["qform"], code=qform_code)
        image.set_sform(forms["sform"], code=sform_code)

        loaded = load_nifti(
            _write_nifti(tmp_path / "forms.nii.gz", image),
            coordinate_affine=coordinate_affine,
        )

        secondary = "qform" if primary == "sform" else "sform"
        voxel_to_world = loaded.vd.voxel_to_world
        np.testing.assert_allclose(
            voxel_to_world, _swap_axis_order(forms[primary]), atol=1e-5
        )
        np.testing.assert_array_equal(loaded.vd.transforms[f"{primary}"], np.eye(4))
        if codes[secondary]:
            # Composing with the geometry must give back the secondary header form.
            np.testing.assert_allclose(
                loaded.vd.transforms[f"{secondary}"] @ voxel_to_world,
                _swap_axis_order(forms[secondary]),
                atol=1e-5,
            )
        else:
            assert set(loaded.vd.transforms) == {f"{primary}"}
        assert {form: loaded.attrs.get(f"{form}_code", 0) for form in codes} == codes

    @pytest.mark.parametrize("form", ["sform", "qform"])
    def test_load_nifti_forced_coordinate_affine_requires_valid_form(
        self, tmp_path: Path, form: Literal["sform", "qform"]
    ) -> None:
        """Forcing a form whose code is zero raises, even if the other form is valid."""
        image = _make_image((4, 3, 2))
        affine = np.diag([2.0, 3.0, 4.0, 1.0])
        image.set_qform(affine, code=int(form != "qform"))
        image.set_sform(affine, code=int(form != "sform"))
        path = _write_nifti(tmp_path / "one_form.nii.gz", image)

        with pytest.raises(ValueError, match=f"coordinate_affine='{form}'"):
            load_nifti(path, coordinate_affine=form)

    @pytest.mark.parametrize(
        "linear",
        [
            # 90° rotation around z with voxel sizes (2, 3, 4).
            [[0.0, -3.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 4.0]],
            # Shear of y along x, which no rotation and zoom can express.
            [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        ],
        ids=["rotated", "sheared"],
    )
    def test_load_nifti_keeps_oblique_sform_exactly(
        self, tmp_path: Path, linear: list[list[float]]
    ) -> None:
        """Rotation and shear land in `voxel_to_world` whole, with no residual frame."""
        sform = np.eye(4)
        sform[:3, :3] = linear
        sform[:3, 3] = [10.0, 20.0, 30.0]
        image = _make_image((5, 4, 3))
        image.set_sform(sform, code=1)

        loaded = load_nifti(_write_nifti(tmp_path / "oblique.nii.gz", image))

        np.testing.assert_allclose(loaded.vd.voxel_to_world, _swap_axis_order(sform))
        np.testing.assert_array_equal(loaded.vd.transforms["sform"], np.eye(4))

    @pytest.mark.parametrize(
        ("shape", "zooms", "expected_scales"),
        [
            ((4, 3, 2), (2.0, 3.0, 4.0), (4.0, 3.0, 2.0)),
            ((4, 3), (2.0, 3.0), (1.0, 3.0, 2.0)),
        ],
    )
    def test_load_nifti_without_valid_form_builds_geometry_from_pixdim(
        self, tmp_path: Path, shape, zooms, expected_scales
    ) -> None:
        """Zero form codes warn and give an origin-anchored grid of the voxel sizes."""
        image = _make_image(shape, zooms=zooms, xyzt_units=("micron", "sec"))
        image.set_qform(None, code=0)
        image.set_sform(None, code=0)
        path = _write_nifti(tmp_path / "no_form.nii", image)

        with pytest.warns(UserWarning, match="sform_code and qform_code are 0"):
            loaded = load_nifti(path)

        np.testing.assert_allclose(
            loaded.vd.voxel_to_world, np.diag([*expected_scales, 1.0])
        )
        assert loaded.vd.world_units == "um"
        assert not loaded.vd.transforms
        assert not {"sform_code", "qform_code"} & set(loaded.attrs)

    @pytest.mark.parametrize(("slope", "inter"), [(1.0, 0.0), (0.5, 2.0), (1.0, -3.0)])
    def test_load_nifti_does_not_materialize_array_proxy(
        self, tmp_path: Path, slope: float, inter: float
    ) -> None:
        """Loading never eagerly reads nibabel's ArrayProxy into memory (issue #329).

        Regression test for the bug where `np.asanyarray(img.dataobj)` converted the
        lazy `ArrayProxy` into a concrete `numpy.memmap` before wrapping it in Dask,
        which then copied the whole array while building the graph. `ArrayProxy.__array__`
        is exactly the method that eager conversion goes through, so it must not be
        called until the resulting Dask array is actually computed.
        """
        from nibabel.arrayproxy import ArrayProxy

        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_no_materialize.nii.gz"
        img = nib.Nifti1Image(data, np.eye(4))
        img.header.set_slope_inter(slope, inter)
        img.to_filename(nifti_path)
        expected = np.asarray(nib.Nifti1Image.from_filename(nifti_path).dataobj).T

        with (
            patch.object(
                ArrayProxy,
                "__array__",
                side_effect=AssertionError("proxy materialized"),
            ),
            patch.object(
                ArrayProxy,
                "__getitem__",
                side_effect=AssertionError("eager voxel read"),
            ),
        ):
            result = load_nifti(nifti_path)

        assert result.dtype == expected.dtype
        np.testing.assert_array_equal(result.data.compute(), expected)

    @pytest.mark.parametrize(
        ("shape", "target", "expected_chunks"),
        [
            ((5, 4), 40, ((1,), (4,), (5,))),
            ((5, 4), 21, ((1,), (2, 2), (5,))),
            ((5, 4), 4, ((1,), (1,) * 4, (2, 2, 1))),
            ((5, 4, 3), 80, ((2, 1), (4,), (5,))),
            ((5, 4, 3), 21, ((1,) * 3, (2, 2), (5,))),
        ],
    )
    def test_auto_chunks_for_spatial_images(
        self,
        tmp_path: Path,
        shape: tuple[int, ...],
        target: int,
        expected_chunks: tuple[tuple[int, ...], ...],
    ) -> None:
        """Spatial images split in disk order when they exceed the byte target."""
        data = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
        path = tmp_path / "image.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": target}):
            result = load_nifti(path)

        assert result.chunks == expected_chunks
        expected = data.T[np.newaxis] if data.ndim == 2 else data.T
        np.testing.assert_array_equal(result.values, expected)

    @pytest.mark.parametrize(
        ("target", "time_chunks"), [(500, (2, 2, 1)), (100, (1,) * 5)]
    )
    def test_auto_chunks_keep_volumes_intact(
        self, tmp_path: Path, target: int, time_chunks: tuple[int, ...]
    ) -> None:
        """Automatic chunks group whole frames up to the configured byte target."""
        data = np.arange(4 * 5 * 6 * 5, dtype=np.int16).reshape(4, 5, 6, 5)
        path = tmp_path / "recording.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": target}):
            result = load_nifti(path)

        assert result.chunks == (time_chunks, (6,), (5,), (4,))
        np.testing.assert_array_equal(result.values, data.T)

    @pytest.mark.parametrize(
        ("outer_shape", "volume_budget", "outer_chunks"),
        [
            ((1, 5), 2, ((2, 2, 1),)),
            ((5, 3), 2, ((1, 1, 1), (2, 2, 1))),
            ((3, 5, 2), 7, ((2, 2, 1), (1, 1), (3,))),
            ((3, 2, 2, 5), 24, ((2,), (2,), (2, 2, 1), (3,))),
        ],
    )
    def test_auto_chunks_follow_disk_order(
        self,
        tmp_path: Path,
        outer_shape: tuple[int, ...],
        volume_budget: int,
        outer_chunks: tuple[tuple[int, ...], ...],
    ) -> None:
        """Chunks span slower axes only after all faster axes fit."""
        shape = (2, 3, 4, *outer_shape)
        data = np.arange(np.prod(shape), dtype=np.int16).reshape(shape)
        path = tmp_path / "multidimensional.nii"
        nib.Nifti1Image(data, np.eye(4)).to_filename(path)

        with dask.config.set({"array.chunk-size": volume_budget * 48}):
            result = load_nifti(path)

        assert result.chunks == (*outer_chunks, (4,), (3,), (2,))
        expected = data.transpose(*range(4, data.ndim), 3, 2, 1, 0)
        np.testing.assert_array_equal(result.values, expected.squeeze())

    def test_load_nifti_explicit_tuple_chunks(self, tmp_path: Path) -> None:
        """Loading with an explicit tuple `chunks` produces the requested chunk shape.

        `chunks` is documented in ConfUSIus (post-transpose) axis order; internally it
        must be reversed before being applied to the pre-transpose `ArrayProxy` so
        the resulting per-axis chunk sizes line up correctly after transposing.
        """
        data = np.random.default_rng(0).random((8, 6, 4)).astype(np.float32)
        nifti_path = tmp_path / "test_tuple_chunks.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        # ConfUSIus order is (z, y, x) = (4, 6, 8); request chunks of (2, 3, 4).
        result = load_nifti(nifti_path, chunks=(2, 3, 4))

        assert result.data.chunksize == (2, 3, 4)
        np.testing.assert_allclose(result.data.compute(), data.T)

    def test_load_nifti_mismatched_tuple_chunks_length(self, tmp_path: Path) -> None:
        """A wrong-length tuple `chunks` is passed through unchanged; Dask errors."""
        path = _write_nifti(tmp_path / "test_bad_chunks.nii.gz", _make_image((8, 6, 4)))

        with pytest.raises(ValueError, match="Chunks and shape must be"):
            load_nifti(path, chunks=(2, 3))

    def test_load_nifti_rejects_non_nifti_image(self, tmp_path: Path) -> None:
        """Loading rejects files that NiBabel reads as another image format."""
        mgh_path = tmp_path / "volume.mgz"
        nib.MGHImage(np.zeros((2, 2, 2), dtype=np.float32), np.eye(4)).to_filename(
            mgh_path
        )

        with pytest.raises(ValueError, match="Only NIfTI-1 and NIfTI-2 formats"):
            load_nifti(mgh_path)

    @pytest.mark.parametrize(
        "filename",
        ["recording.nii", "recording.nii.gz", "sub-01.nii.gz", "sub-01_pwd.nii.gz"],
    )
    def test_load_nifti_reads_local_sidecar(
        self, tmp_path: Path, filename: str
    ) -> None:
        """Outside a BIDS dataset, the same-named JSON file supplies the attributes."""
        path = _write_nifti(
            tmp_path / filename,
            _make_image((4, 3, 2)),
            {"TaskName": "rest", "custom_meta": "kept"},
        )

        loaded = load_nifti(path)

        assert loaded.attrs["task_name"] == "rest"
        assert loaded.attrs["custom_meta"] == "kept"

    def test_load_nifti_inherits_bids_sidecars(self, tmp_path: Path) -> None:
        """BIDS sidecars inherit from root to recording-specific JSON files."""
        bids_root = tmp_path / "dataset"
        fusi_dir = bids_root / "rawdata" / "sub-01" / "ses-01" / "fusi"
        fusi_dir.mkdir(parents=True)
        (bids_root / "dataset_description.json").write_text("{}")
        (bids_root / "pwd.json").write_text(
            json.dumps({"TaskName": "rest", "Manufacturer": "root"})
        )
        (bids_root / "task-other_pwd.json").write_text(
            json.dumps({"ignored_task": "ignored"})
        )
        (bids_root / "task-rest_angio.json").write_text(
            json.dumps({"ignored_suffix": "ignored"})
        )
        (fusi_dir / "sub-01_ses-01_task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "local", "custom_meta": "kept"})
        )

        data = np.zeros((2, 3, 4), dtype=np.float32)
        nifti_path = fusi_dir / "sub-01_ses-01_task-rest_acq-3dfusi_pwd.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        da = load_nifti(nifti_path)

        assert da.attrs["task_name"] == "rest"
        assert da.attrs["manufacturer"] == "local"
        assert da.attrs["custom_meta"] == "kept"
        assert "ignored_task" not in da.attrs
        assert "ignored_suffix" not in da.attrs

    def test_load_nifti_warns_and_ignores_same_level_bids_sidecars(
        self, tmp_path: Path
    ) -> None:
        """Multiple applicable sidecars in the same BIDS folder are ignored."""
        bids_root = tmp_path / "dataset"
        fusi_dir = bids_root / "rawdata" / "sub-01" / "ses-01" / "fusi"
        fusi_dir.mkdir(parents=True)
        (bids_root / "dataset_description.json").write_text("{}")
        (bids_root / "pwd.json").write_text(
            json.dumps({"TaskName": "rest", "Manufacturer": "root"})
        )
        (fusi_dir / "task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "folder", "InstitutionName": "folder"})
        )
        (fusi_dir / "sub-01_ses-01_task-rest_pwd.json").write_text(
            json.dumps({"Manufacturer": "local", "custom_meta": "ignored"})
        )

        data = np.zeros((2, 3, 4), dtype=np.float32)
        nifti_path = fusi_dir / "sub-01_ses-01_task-rest_acq-3dfusi_pwd.nii.gz"
        nib.Nifti1Image(data, np.eye(4)).to_filename(nifti_path)

        with pytest.warns(UserWarning, match="Multiple BIDS JSON sidecars"):
            da = load_nifti(nifti_path)

        assert da.attrs["task_name"] == "rest"
        assert da.attrs["manufacturer"] == "root"
        assert "institution_name" not in da.attrs
        assert "custom_meta" not in da.attrs

    def test_load_nifti_preserves_sidecar_extra_affines(self, tmp_path: Path) -> None:
        """Sidecar `ConfUSIusAffines` entries survive the merge with header forms."""
        extra_affine = [
            [1.0, 0.0, 0.0, 0.5],
            [0.0, 1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 2.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        # Both forms are valid, so the header contributes two entries of its own.
        image = _make_image((8, 6, 4))
        image.set_qform(np.eye(4), code=1)
        image.set_sform(np.eye(4), code=2)
        path = _write_nifti(
            tmp_path / "extra_affines.nii.gz",
            image,
            {"ConfUSIusAffines": {"bspline_initialization": extra_affine}},
        )

        loaded = load_nifti(path)

        assert set(loaded.vd.transforms) == {
            "bspline_initialization",
            "sform",
            "qform",
        }
        np.testing.assert_allclose(
            loaded.vd.transforms["bspline_initialization"], extra_affine
        )

    def test_load_nifti_warns_when_sidecar_reference_form_is_invalid(
        self, tmp_path: Path
    ) -> None:
        """Sidecar transforms relative to a form missing from the header stay as-is."""
        extra_affine = np.diag([2.0, 2.0, 2.0, 1.0]).tolist()
        image = _make_image((8, 6, 4))
        image.set_qform(np.eye(4), code=1)
        image.set_sform(None, code=0)
        path = _write_nifti(
            tmp_path / "invalid_reference.nii.gz",
            image,
            {
                "ConfUSIusAffines": {"lab": extra_affine},
                "ConfUSIusAffinesReference": "sform",
            },
        )

        with pytest.warns(UserWarning, match="relative to the sform, which is not"):
            loaded = load_nifti(path)

        np.testing.assert_array_equal(loaded.vd.transforms["lab"], extra_affine)

    def test_load_nifti_renames_former_sidecar_transforms(self, tmp_path: Path) -> None:
        """Sidecars saved before 0.11.0 name transforms `world_to_<space>`."""
        brain = np.diag([2.0, 2.0, 2.0, 1.0]).tolist()
        path = _write_nifti(
            tmp_path / "old.nii.gz",
            _make_image((2, 3, 4)),
            {"ConfUSIusAffines": {"world_to_brain": brain}},
        )

        with pytest.warns(FutureWarning, match="'world_to_brain' was renamed 'brain'"):
            loaded = load_nifti(path)

        assert "world_to_brain" not in loaded.vd.transforms
        np.testing.assert_array_equal(loaded.vd.transforms["brain"], brain)

    def test_save_nifti_accepts_former_transform_names(self, tmp_path: Path) -> None:
        """`sform="world_to_<space>"` selects the transform renamed `<space>`."""
        brain = np.diag([2.0, 2.0, 2.0, 1.0])
        data = create_voxeldata(
            np.zeros((2, 3, 4), np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=np.eye(4),
        ).vd.assign_transforms(brain=brain)

        with pytest.warns(FutureWarning, match="'world_to_brain' was renamed 'brain'"):
            save_nifti(data, tmp_path / "data.nii.gz", sform="world_to_brain")

        image = nib.nifti1.Nifti1Image.from_filename(tmp_path / "data.nii.gz")
        np.testing.assert_array_equal(image.get_sform(), brain)


class TestSaveNifti:
    """Tests for `save_nifti` function."""

    @pytest.mark.parametrize("extension", [".nii", ".nii.gz"])
    @pytest.mark.parametrize("nifti_version", [1, 2])
    @pytest.mark.parametrize("single_pose", [False, True])
    def test_save_chunk_template_roundtrip(
        self, tmp_path, sample_voxeldata_3dt_pose, extension, nifti_version, single_pose
    ):
        """Chunks preserve pose labels, voxel values, geometry, timing, and options."""
        # Build the labeled stack through the supported pose constructor.
        original = stack_poses(
            [sample_voxeldata_3dt_pose.isel(pose=p) for p in range(2)],
            pose=[2, 10],
        )
        if single_pose:
            original = original.isel(pose=[0])
        template = tmp_path / f"sub-01_chunk-{{chunk}}_pwd{extension}"
        original.fusi.save(template, nifti_version=nifti_version, sform_code=4)

        actual = load_nifti(template)
        np.testing.assert_array_equal(actual.pose, original.pose)
        np.testing.assert_allclose(actual.values, original.values)
        for position in range(original.sizes["pose"]):
            np.testing.assert_allclose(
                actual.isel(pose=position).time, original.isel(pose=position).time
            )
        np.testing.assert_allclose(
            actual.vd.voxel_to_world,
            original.vd.voxel_to_world,
            atol=1e-6,
        )
        for label in original.pose.values:
            path = tmp_path / f"sub-01_chunk-{label}_pwd{extension}"
            image = nib.load(path)
            image_class = nib.Nifti1Image if nifti_version == 1 else nib.Nifti2Image
            # `Nifti2Image` subclasses `Nifti1Image`, so also compare the exact type.
            assert isinstance(image, image_class)
            assert type(image) is image_class
            assert image.header["sform_code"] == 4
            assert (tmp_path / f"sub-01_chunk-{label}_pwd.json").is_file()
        assert not template.exists()

    @pytest.mark.parametrize(
        "template", ["{chunk}/pwd.nii", "chunk-{chunk}_{chunk}_pwd.nii"]
    )
    def test_save_chunk_template_invalid(
        self, tmp_path, sample_voxeldata_3dt_pose, template
    ):
        """Invalid placeholders fail before creating files."""
        with pytest.raises(ValueError, match="exactly one"):
            save_nifti(sample_voxeldata_3dt_pose, tmp_path / template)
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("template", [False, True])
    def test_save_chunk_sidecar_states_zero_trigger_delay(
        self, tmp_path, sample_voxeldata_3dt_pose, template
    ):
        """A zero trigger delay is explicit in both literal and templated chunk files."""
        data = sample_voxeldata_3dt_pose
        time = data.time.copy(data=data.time.values - data.time.values[0, 0])
        time.attrs["volume_acquisition_reference"] = "start"
        data = data.assign_coords(time=time)
        if template:
            save_nifti(data, tmp_path / "sub-01_chunk-{chunk}_pwd.nii")
            later = json.loads((tmp_path / "sub-01_chunk-1_pwd.json").read_text())
            assert later["DelayAfterTrigger"] == pytest.approx(0.25)
        else:
            save_nifti(data.isel(pose=0), tmp_path / "sub-01_chunk-0_pwd.nii")
        first = json.loads((tmp_path / "sub-01_chunk-0_pwd.json").read_text())
        assert first["RepetitionTime"] == pytest.approx(0.5)
        assert first["DelayAfterTrigger"] == 0.0

    def test_save_chunk_template_requires_pose(self, tmp_path, sample_voxeldata_3dt):
        """A template requires an actual pose dimension."""
        with pytest.raises(ValueError, match="requires a 'pose' dimension"):
            save_nifti(sample_voxeldata_3dt, tmp_path / "chunk-{chunk}.nii")
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("labels", [[-1, 2], [0.5, 1.5], ["a", "b"]])
    def test_save_chunk_template_invalid_labels(
        self, tmp_path, sample_voxeldata_3dt_pose, labels
    ):
        """Labels that cannot number files are rejected with the relabelling call."""
        original = sample_voxeldata_3dt_pose.vd.assign_geometry_coords(pose=labels)

        with pytest.raises(ValueError, match=r"assign_geometry_coords\(pose="):
            save_nifti(original, tmp_path / "chunk-{chunk}.nii")
        assert not list(tmp_path.iterdir())

    def test_save_chunk_template_loads_poses_sorted_by_label(
        self, tmp_path, sample_voxeldata_3dt_pose
    ):
        """Unsorted integer labels are valid; chunks come back in numeric order."""
        original = sample_voxeldata_3dt_pose.vd.assign_geometry_coords(pose=[7, 3])
        path = tmp_path / "sub-01_chunk-{chunk}_pwd.nii.gz"

        save_nifti(original, path)
        loaded = load_nifti(path)

        np.testing.assert_array_equal(loaded.pose, [3, 7])
        for label in (3, 7):
            np.testing.assert_allclose(
                loaded.sel(pose=label).values, original.sel(pose=label).values
            )

    def test_save_invalid_extension_raises(self, tmp_path, spatial_volume):
        """Saving rejects paths without a NIfTI extension."""
        with pytest.raises(ValueError, match=r"\.nii or \.nii\.gz"):
            save_nifti(spatial_volume, tmp_path / "not_nifti.json")

    def test_save_rejects_pose_dimension(
        self, tmp_path, sample_voxeldata_3dt_pose
    ) -> None:
        """A `pose` dimension is rejected; NIfTI has only one spatial qform/sform."""
        with pytest.raises(ValueError, match=r"\{chunk\} placeholder"):
            save_nifti(sample_voxeldata_3dt_pose, tmp_path / "grid.nii.gz")

    def test_save_rejects_invalid_voxeldata(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """An array failing VoxelData validation is rejected before any file is written."""
        invalid = sample_voxeldata_3dt.assign_coords(
            slice_time=_make_slice_time(
                np.zeros(sample_voxeldata_3dt.sizes["k"]), ("k",)
            )
        )

        with pytest.raises(ValueError, match="must have dims"):
            save_nifti(invalid, tmp_path / "invalid.nii.gz")
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize(
        ("dims", "shape", "nifti_shape"),
        [
            (("j", "i"), (6, 8), (8, 6, 1)),
            (("k", "i"), (4, 6), (6, 1, 4)),
            (("k", "j", "i"), (4, 6, 8), (8, 6, 4)),
            (("time", "k", "j", "i"), (3, 4, 6, 8), (8, 6, 4, 3)),
            (("channel", "time", "k", "j", "i"), (2, 3, 4, 5, 6), (6, 5, 4, 3, 2)),
            (("component", "k", "j", "i"), (3, 4, 5, 6), (6, 5, 4, 1, 3)),
        ],
    )
    def test_save_writes_axes_in_nifti_order(
        self, tmp_path, dims, shape, nifti_shape
    ) -> None:
        """Axes are written as `(i, j, k, time, extra)`, with singletons where absent."""
        values = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        data = create_voxeldata(
            values,
            dims=dims,
            spacing=(1.0, 1.0, 1.0),
            dt=1.0 if "time" in dims else None,
        )
        path = tmp_path / "layout.nii.gz"

        save_nifti(data, path)

        written = nib.Nifti1Image.from_filename(path)
        assert written.shape == nifti_shape
        np.testing.assert_array_equal(
            np.asarray(written.dataobj), values.T.reshape(nifti_shape)
        )

    @pytest.mark.parametrize(
        ("labels", "pixdim", "in_sidecar"),
        [
            ([0.0, 1.0, 2.0], 1.0, False),
            ([0.0, -2.0, -4.0], -2.0, False),
            ([0.0], 1.0, False),
            ([3.5, 7.0], 3.5, True),
            ([0.0, 0.0, 0.0], 0.0, True),
            (["z", "y", "x"], 1.0, True),
        ],
    )
    def test_save_extra_dim_labels_roundtrip_through_pixdim_or_sidecar(
        self, tmp_path, labels, pixdim, in_sidecar
    ) -> None:
        """Zero-based regular labels fit `pixdim`; any others are listed in the sidecar."""
        shape = (len(labels), 2, 3, 4)
        data = create_voxeldata(
            np.arange(np.prod(shape), dtype=np.float32).reshape(shape),
            dims=("component", "k", "j", "i"),
            extra_coords={"component": labels},
            spacing=(1.0, 1.0, 1.0),
        )
        path = tmp_path / "extra_dim.nii.gz"

        save_nifti(data, path)

        # The synthetic time slot ahead of the extra axis holds no repetition time.
        np.testing.assert_allclose(
            nib.Nifti1Image.from_filename(path).header["pixdim"][4:6], [0.0, pixdim]
        )
        sidecar = _read_sidecar(path)
        assert sidecar["ConfUSIusDim4Name"] == "component"
        assert sidecar.get("ConfUSIusDim4Coordinates") == (
            labels if in_sidecar else None
        )
        loaded = load_nifti(path)
        assert loaded.dims == data.dims
        np.testing.assert_array_equal(loaded.component, labels)
        np.testing.assert_array_equal(loaded.values, data.values)

    def test_save_extra_dim_coord_attrs_roundtrip_through_sidecar(
        self, tmp_path, spatial_volume
    ) -> None:
        """Extra-dim coordinate attrs are preserved through the JSON sidecar."""
        attrs = {"units": "a.u.", "long_name": "Channel"}
        data = spatial_volume.expand_dims(channel=[0.0, 2.0])
        data.coords["channel"].attrs.update(attrs)
        path = tmp_path / "channel_attrs.nii.gz"

        save_nifti(data, path)

        assert _read_sidecar(path)["ConfUSIusDim4Attrs"] == attrs
        assert load_nifti(path).coords["channel"].attrs == attrs

    @pytest.mark.parametrize("with_time", [False, True])
    def test_save_three_extra_dims_fill_remaining_nifti_axes(
        self, tmp_path, with_time: bool
    ) -> None:
        """Three extra dims take NIfTI axes 4 to 6, with or without `time`."""
        dims = ("a", "b", "c", *(["time"] if with_time else []), "k", "j", "i")
        shape = (2, 3, 2, *([4] if with_time else []), 2, 3, 4)
        data = create_voxeldata(
            np.arange(np.prod(shape), dtype=np.float32).reshape(shape),
            dims=dims,
            spacing=(1.0, 1.0, 1.0),
            dt=0.1 if with_time else None,
        )
        path = tmp_path / "three_extras.nii.gz"

        save_nifti(data, path)

        assert nib.Nifti1Image.from_filename(path).shape == (
            4,
            3,
            2,
            4 if with_time else 1,
            2,
            3,
            2,
        )
        sidecar = _read_sidecar(path)
        assert [sidecar[f"ConfUSIusDim{axis}Name"] for axis in (4, 5, 6)] == [
            "a",
            "b",
            "c",
        ]
        loaded = load_nifti(path)
        assert loaded.dims == dims
        np.testing.assert_array_equal(loaded.values, data.values)

    def test_save_too_many_extras_raises(self, tmp_path) -> None:
        """Saving more extra dims than NIfTI supports raises ValueError."""
        data = create_voxeldata(
            np.zeros((2, 2, 2, 2, 2, 3, 4), dtype=np.float32),
            dims=("a", "b", "c", "d", "k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
        )

        with pytest.raises(ValueError, match="extra dimensions"):
            save_nifti(data, tmp_path / "too_many.nii.gz")

    def test_save_negative_spatial_coord_roundtrips_via_signed_affine(
        self, tmp_path
    ) -> None:
        """Regular negative spatial coords round-trip through the NIfTI affine."""
        voxel_to_world = np.diag([1.0, 1.0, -1.0, 1.0])
        data = create_voxeldata(
            np.zeros((2, 3, 4), dtype=np.float32),
            dims=("k", "j", "i"),
            voxel_to_world=voxel_to_world,
        )
        path = tmp_path / "negative_x.nii.gz"

        save_nifti(data, path)

        np.testing.assert_allclose(load_nifti(path).vd.voxel_to_world, voxel_to_world)

    def test_save_irregular_voxel_coordinate_raises(
        self, tmp_path: Path, sample_voxeldata_3d_irregular_voxels
    ) -> None:
        """Saving a voxel-to-world DataArray with irregular voxel spacing raises.

        NIfTI's `pixdim`-based grid geometry requires a single regular step per
        axis; a native voxel coordinate that is not regularly sampled cannot be
        represented and must be rejected rather than silently approximated.
        """
        with pytest.raises(
            ValueError, match="requires regularly sampled voxel coordinates.*'j'"
        ):
            save_nifti(
                sample_voxeldata_3d_irregular_voxels, tmp_path / "irregular_j.nii.gz"
            )

    def test_save_creates_sidecar(self, tmp_path, spatial_volume):
        """Saving always writes a JSON sidecar with fUSI-BIDS field names."""
        spatial_volume.attrs.update(
            {
                "task_name": "test",
                "custom": "value",
                "probe_number_of_elements": 128,
                "beamforming_sound_velocity": 1520.0,
            }
        )
        path = tmp_path / "with_sidecar.nii.gz"

        save_nifti(spatial_volume, path)

        assert _read_sidecar(path) == {
            "TaskName": "test",
            "custom": "value",
            "ProbeNumberOfElements": 128,
            "BeamformingSoundVelocity": 1520.0,
            "ConfUSIusLongName": "Intensity",
            "ConfUSIusUnits": "a.u.",
        }

    def test_save_drops_non_json_serializable_attrs(
        self, tmp_path, spatial_volume
    ) -> None:
        """Non-JSON-serializable attrs (e.g. matplotlib colormaps) are dropped, not
        stringified, and do not prevent the sidecar from being written."""
        from matplotlib.colors import ListedColormap

        spatial_volume.attrs["cmap"] = ListedColormap(["red", "blue"])
        spatial_volume.attrs["task_name"] = "test"
        path = tmp_path / "non_serializable.nii.gz"

        with pytest.warns(UserWarning, match="non-JSON-serializable"):
            save_nifti(spatial_volume, path)

        sidecar = _read_sidecar(path)
        assert "ConfUSIusCmap" not in sidecar
        assert "cmap" not in sidecar
        assert sidecar["TaskName"] == "test"

    def test_save_maps_processing_metadata_to_sidecar_fields(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Processing metadata uses BIDS fields or ConfUSIus-prefixed equivalents."""
        da = sample_voxeldata_3dt.copy()
        # Use non-uniform time to force VolumeTiming (instead of RepetitionTime) in the
        # sidecar — BIDS disallows FrameAcquisitionDuration alongside RepetitionTime.
        da = da.assign_coords(
            time=xr.DataArray(
                [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.6],
                dims=["time"],
                attrs={
                    "units": "s",
                    "volume_acquisition_duration": 0.3,
                    "volume_acquisition_reference": "start",
                },
            )
        )
        da.attrs.update(
            {
                "long_name": "Power Doppler intensity",
                "cmap": "gray",
                "compound_sampling_frequency": 500.0,
                "clutter_filters": "Index-based SVD [50, +inf[",
                "clutter_filter_window_duration": 0.6,
                "clutter_filter_window_stride": 0.6,
                "axial_velocity_lag": 2,
                "axial_velocity_spatial_kernel": 3,
            }
        )

        output_path = tmp_path / "processing_metadata.nii.gz"
        with pytest.warns(UserWarning, match="non-uniform sampling"):
            save_nifti(da, output_path)

        sidecar = _read_sidecar(output_path)

        assert sidecar["ClutterFilters"] == "Index-based SVD [50, +inf["
        assert sidecar["ClutterFilterWindowDuration"] == pytest.approx(600)
        assert sidecar["ClutterFilterWindowStride"] == pytest.approx(600)
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(0.3)
        assert sidecar["ConfUSIusAxialVelocityLag"] == 2
        assert sidecar["ConfUSIusAxialVelocitySpatialKernel"] == 3
        assert sidecar["ConfUSIusLongName"] == "Power Doppler intensity"
        assert sidecar["ConfUSIusCmap"] == "gray"
        assert "long_name" not in sidecar
        assert "clutter_filters" not in sidecar
        assert "clutter_filter_window_duration" not in sidecar
        assert "volume_acquisition_duration" not in sidecar
        assert "volume_acquisition_reference" not in sidecar

    @pytest.mark.parametrize(
        ("time_unit", "factor"),
        [("s", 0.001), ("ms", 1), ("us", 1000), (None, 0.001)],
    )
    def test_save_converts_processing_duration_attrs_to_milliseconds(
        self, tmp_path, sample_voxeldata_3dt, time_unit, factor
    ) -> None:
        """JSON processing fields use milliseconds regardless of coordinate units."""
        da = sample_voxeldata_3dt.copy().assign_coords(
            time=xr.DataArray(
                np.arange(sample_voxeldata_3dt.sizes["time"]) * 100.0 * factor,
                dims=["time"],
                attrs={
                    "units": time_unit,
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 100.0 * factor,
                },
            )
        )
        da.attrs.update(
            {
                "clutter_filter_window_duration": 300.0 * factor,
                "clutter_filter_window_stride": 200.0 * factor,
                "power_doppler_integration_duration": 80.0 * factor,
                "axial_velocity_integration_duration": 160.0 * factor,
                "bmode_integration_duration": 100.0 * factor,
            }
        )

        if time_unit is None:
            da = da.isel(time=0, drop=True)

        nifti_path = tmp_path / "processing_duration_ms.nii.gz"
        save_nifti(da, nifti_path)

        sidecar = _read_sidecar(nifti_path)

        assert sidecar["ClutterFilterWindowDuration"] == pytest.approx(300)
        assert sidecar["ClutterFilterWindowStride"] == pytest.approx(200)
        assert sidecar["PowerDopplerIntegrationDuration"] == pytest.approx(80)
        assert sidecar["ConfUSIusAxialVelocityIntegrationDuration"] == pytest.approx(
            160
        )
        assert sidecar["ConfUSIusBmodeIntegrationDuration"] == pytest.approx(100)
        loaded = load_nifti(nifti_path)
        if time_unit is None:
            assert "time" not in loaded.coords
        else:
            assert loaded.time.attrs["units"] == "s"
        for attr, seconds in {
            "clutter_filter_window_duration": 0.3,
            "clutter_filter_window_stride": 0.2,
            "power_doppler_integration_duration": 0.08,
            "axial_velocity_integration_duration": 0.16,
            "bmode_integration_duration": 0.1,
        }.items():
            assert loaded.attrs[attr] == pytest.approx(seconds)

    def test_save_rejects_world_units_nifti_cannot_declare(
        self, tmp_path, sample_voxeldata_3d
    ):
        """Units without a NIfTI code raise instead of reloading as millimeters."""
        da = sample_voxeldata_3d.vd.convert_world_units("cm")

        with pytest.raises(ValueError, match="convert_world_units"):
            save_nifti(da, tmp_path / "centimeters.nii.gz")

    def test_save_boolean_data_writes_uint8(self, tmp_path, spatial_volume) -> None:
        """Boolean payloads are stored as uint8 because NIfTI does not support bool."""
        da = spatial_volume > float(spatial_volume.mean())
        output_path = tmp_path / "bool_payload.nii.gz"

        save_nifti(da, output_path)

        loaded = nib.nifti1.Nifti1Image.from_filename(output_path)
        assert loaded.get_data_dtype() == np.dtype(np.uint8)
        np.testing.assert_array_equal(
            np.asarray(loaded.dataobj),
            da.values.transpose(2, 1, 0).astype(np.uint8),
        )

    def test_save_evaluates_lazy_payload_once(self, tmp_path, sample_voxeldata_3d):
        """Saving must not evaluate a lazy payload once for preparation and again for writing."""
        evaluations = []

        @delayed(pure=False)
        def get_payload():
            """Return the source values and record each evaluation."""
            evaluations.append(1)
            return sample_voxeldata_3d.values

        data = sample_voxeldata_3d.drop_vars("time").copy(
            data=da.from_delayed(
                get_payload(),
                shape=sample_voxeldata_3d.shape,
                dtype=sample_voxeldata_3d.dtype,
            )
        )
        path = tmp_path / "lazy.nii"
        save_nifti(data, path)

        assert len(evaluations) == 1
        np.testing.assert_array_equal(
            np.asarray(nib.Nifti1Image.from_filename(path).dataobj),
            sample_voxeldata_3d.values.T,
        )

    def test_save_invalid_time_units_raises(self, tmp_path, sample_voxeldata_3dt):
        """Saving rejects unsupported time units."""
        da = sample_voxeldata_3dt.copy()
        da.coords["time"].attrs["units"] = "fortnight"

        with pytest.raises(ValueError, match="Unknown time unit"):
            save_nifti(da, tmp_path / "invalid_time_units.nii.gz")

    def test_save_invalid_time_reference_raises(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Saving rejects invalid `volume_acquisition_reference` values."""
        snapshot = sample_voxeldata_3dt.isel(time=0)
        snapshot.coords["time"].attrs["volume_acquisition_reference"] = "middle"

        with pytest.raises(
            ValueError, match="Unknown time volume_acquisition_reference"
        ):
            save_nifti(snapshot, tmp_path / "invalid_time_reference.nii.gz")

    @pytest.mark.parametrize(
        ("values", "attrs", "expected", "pixdim", "onsets"),
        [
            pytest.param(
                [0.5, 1.0, 1.5, 2.0],
                {"reference": "start", "duration": 0.5},
                {"RepetitionTime": 0.5, "DelayAfterTrigger": 0.5},
                0.5,
                [0.5, 1.0, 1.5, 2.0],
                id="regular",
            ),
            pytest.param(
                [0.0, 0.5, 1.0, 1.5],
                {"reference": "start", "duration": 0.5},
                {"RepetitionTime": 0.5},
                0.5,
                [0.0, 0.5, 1.0, 1.5],
                id="regular-from-zero",
            ),
            pytest.param(
                [0.5, 1.0, 1.5, 2.0],
                {"reference": "center", "duration": 0.5},
                {"RepetitionTime": 0.5, "DelayAfterTrigger": 0.25},
                0.5,
                [0.25, 0.75, 1.25, 1.75],
                id="center-reference",
            ),
            pytest.param(
                [0.4, 2.8, 5.2, 7.6],
                {"reference": "end", "duration": 0.4},
                {"RepetitionTime": 2.4, "DelayTime": 2.0},
                2.4,
                [0.0, 2.4, 4.8, 7.2],
                id="end-reference-with-dead-time",
            ),
            pytest.param(
                [0.0, 2.4, 4.8, 7.2],
                {"reference": "start", "duration": 2.6},
                # BIDS has no negative `DelayTime` for overlapping acquisitions.
                {
                    "VolumeTiming": [0.0, 2.4, 4.8, 7.2],
                    "FrameAcquisitionDuration": 2.6,
                },
                2.4,
                [0.0, 2.4, 4.8, 7.2],
                id="overlapping-windows",
            ),
            pytest.param(
                [0.0, 1000.0, 2000.0, 3000.0],
                {"reference": "start", "duration": 1000.0, "units": "ms"},
                {"RepetitionTime": 1.0},
                1.0,
                [0.0, 1.0, 2.0, 3.0],
                id="milliseconds",
            ),
            pytest.param(
                [10.0],
                {"reference": "start", "duration": 0.25},
                {"VolumeTiming": [10.0], "FrameAcquisitionDuration": 0.25},
                0.0,
                [10.0],
                id="single-volume",
            ),
        ],
    )
    def test_save_writes_regular_timing_as_onsets_in_seconds(
        self, tmp_path, sample_voxeldata_3dt, values, attrs, expected, pixdim, onsets
    ) -> None:
        """Timestamps become onset-referenced BIDS timing that reloads unchanged."""
        attrs = {"units": "s", **attrs}
        data = sample_voxeldata_3dt.isel(time=slice(len(values))).assign_coords(
            time=xr.DataArray(
                values,
                dims=["time"],
                attrs={
                    "units": attrs["units"],
                    "volume_acquisition_reference": attrs["reference"],
                    "volume_acquisition_duration": attrs["duration"],
                },
            )
        )
        path = tmp_path / "timing.nii.gz"

        save_nifti(data, path)

        sidecar = _read_sidecar(path)
        assert _TIMING_FIELDS & set(sidecar) == set(expected)
        for field, value in expected.items():
            assert sidecar[field] == pytest.approx(value)
        header = nib.Nifti1Image.from_filename(path).header
        assert header["pixdim"][4] == pytest.approx(pixdim)
        time = load_nifti(path).time
        np.testing.assert_allclose(time, onsets)
        assert time.attrs["volume_acquisition_reference"] == "start"
        assert time.attrs["volume_acquisition_duration"] == pytest.approx(
            float(attrs["duration"]) / (1000.0 if attrs["units"] == "ms" else 1.0)
        )

    @pytest.mark.parametrize(
        ("values", "reference"),
        [([0.0, 1.5, 2.8, 4.6], "start"), ([1.0, 2.5, 3.8, 5.6], "end")],
    )
    # NumPy scalars other than float64 are not `float` instances; they were ignored.
    @pytest.mark.parametrize("duration", [0.4, np.float32(0.4), np.int64(1)])
    def test_save_writes_irregular_timing_as_volume_timing(
        self, tmp_path, sample_voxeldata_3dt, values, reference, duration
    ) -> None:
        """Irregular timestamps go to `VolumeTiming` as onsets, with a zero `pixdim[4]`."""
        data = sample_voxeldata_3dt.isel(time=slice(4)).assign_coords(
            time=xr.DataArray(
                values,
                dims=["time"],
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": reference,
                    "volume_acquisition_duration": duration,
                },
            )
        )
        path = tmp_path / "volume_timing.nii.gz"

        with pytest.warns(UserWarning, match="non-uniform sampling"):
            save_nifti(data, path)

        sidecar = _read_sidecar(path)
        assert _TIMING_FIELDS & set(sidecar) == {
            "VolumeTiming",
            "FrameAcquisitionDuration",
        }
        onsets = np.subtract(values, float(duration) if reference == "end" else 0.0)
        assert sidecar["VolumeTiming"] == pytest.approx(onsets)
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(float(duration))
        header = nib.Nifti1Image.from_filename(path).header
        assert header["pixdim"][4] == pytest.approx(0.0)
        time = load_nifti(path).time
        np.testing.assert_allclose(time, onsets)
        assert time.attrs["volume_acquisition_duration"] == pytest.approx(
            float(duration)
        )

    def test_save_irregular_time_approximates_frame_acquisition_duration_from_spacing(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Irregular timings fall back to median time spacing when no better duration exists."""
        original = sample_voxeldata_3dt.isel(time=slice(0, 4)).assign_coords(
            time=xr.DataArray(
                [0.0, 1.5, 2.8, 4.6],
                dims=["time"],
                attrs={"units": "s", "volume_acquisition_reference": "start"},
            )
        )
        path = tmp_path / "approx_frame_duration.nii.gz"

        # `canonicalize_voxeldata` (called at `save_nifti` entry) infers the missing
        # `volume_acquisition_duration` from the median `time` spacing before
        # nifti.py's own equivalent fallback ever runs.
        with _warns_each(
            r"missing \['volume_acquisition_duration'\]", "non-uniform sampling"
        ):
            save_nifti(original, path)

        sidecar = _read_sidecar(path)
        assert sidecar["VolumeTiming"] == pytest.approx([0.0, 1.5, 2.8, 4.6])
        assert sidecar["FrameAcquisitionDuration"] == pytest.approx(1.5)

    @pytest.mark.parametrize(
        ("dropped", "warning", "expected"),
        [
            ((), None, {"VolumeTiming": [10.0], "FrameAcquisitionDuration": 0.5}),
            (
                ("volume_acquisition_reference",),
                "Assuming timings correspond to volume acquisition onset",
                {"VolumeTiming": [10.0], "FrameAcquisitionDuration": 0.5},
            ),
            (
                ("volume_acquisition_duration",),
                "FrameAcquisitionDuration is REQUIRED",
                {"VolumeTiming": [10.0]},
            ),
            # Without a duration, a missing reference cannot shift the onset.
            (
                ("volume_acquisition_reference", "volume_acquisition_duration"),
                "FrameAcquisitionDuration is REQUIRED",
                {"VolumeTiming": [10.0]},
            ),
        ],
    )
    def test_save_scalar_time_writes_single_volume_timing(
        self, tmp_path, sample_voxeldata_3dt, dropped, warning, expected
    ) -> None:
        """A scalar `time` is one volume onset, and missing metadata is reported."""
        snapshot = sample_voxeldata_3dt.isel(time=0)
        for attr in dropped:
            del snapshot.coords["time"].attrs[attr]
        path = tmp_path / "scalar_time.nii.gz"

        with _warns_each(*([warning] if warning else [])):
            save_nifti(snapshot, path)

        sidecar = _read_sidecar(path)
        assert {field: sidecar[field] for field in _TIMING_FIELDS & set(sidecar)} == (
            expected
        )

    @pytest.mark.parametrize("units, scale", [("s", 1), ("ms", 1e3), ("us", 1e6)])
    @pytest.mark.parametrize("snapshot", [False, True])
    def test_save_exports_slice_timing_as_onset_offsets_in_seconds(
        self, sample_voxeldata_3dt, snapshot, units, scale
    ):
        """Center-referenced timestamps export as onset offsets in seconds."""
        data = sample_voxeldata_3dt
        offsets = np.arange(data.sizes["k"]) * 0.1
        data = data.assign_coords(
            slice_time=_make_slice_time(
                (data.time.values[:, None] + offsets + 0.01) * scale,
                ("time", "k"),
                reference="center",
                duration=0.02 * scale,
                units=units,
            )
        )
        if snapshot:
            data = data.isel(time=0)
        _, metadata = convert_to_nifti(data)
        np.testing.assert_allclose(metadata["SliceTiming"], offsets, atol=1e-12)
        assert metadata["SliceEncodingDirection"] == "k"

    def test_save_slice_timing_accepts_numpy_scalar_slice_duration(self) -> None:
        """A float32 slice duration still converts end-referenced slice times.

        Regression test: NumPy scalars other than float64 are not `float` instances,
        so the conversion to onsets was skipped.
        """
        data = create_voxeldata(
            np.zeros((2, 3, 2), dtype=np.float32),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
        ).assign_coords(
            time=xr.DataArray(
                10.0,
                attrs={
                    "units": "s",
                    "volume_acquisition_duration": 0.25,
                    "volume_acquisition_reference": "start",
                },
            ),
            slice_time=_make_slice_time(
                [10.2, 10.4], ("k",), reference="end", duration=np.float32(0.2)
            ),
        )

        _, metadata = convert_to_nifti(data)

        np.testing.assert_allclose(metadata["SliceTiming"], [0.0, 0.2], atol=1e-6)

    def test_save_slice_timing_is_relative_to_end_referenced_volume_onsets(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """Slice offsets are measured from onsets derived from end-referenced volumes."""
        time_values = np.array([0.4, 2.8, 5.2, 7.6])
        offsets = np.array([0.0, 0.3, 0.1, 0.2])
        data = sample_voxeldata_3dt.isel(time=slice(4)).assign_coords(
            time=xr.DataArray(
                time_values,
                dims=["time"],
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "end",
                    "volume_acquisition_duration": 0.4,
                },
            )
        )
        data = data.assign_coords(
            slice_time=_make_slice_time(
                time_values[:, np.newaxis] - 0.4 + offsets, ("time", "k")
            )
        )
        path = tmp_path / "end_referenced.nii.gz"

        save_nifti(data, path)

        sidecar = _read_sidecar(path)
        assert sidecar["SliceTiming"] == pytest.approx(offsets)
        assert sidecar["SliceEncodingDirection"] == "k"

    def test_save_skips_inconsistent_2d_slice_time_coordinate(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 2D `slice_time` is omitted when relative slice timing varies across volumes."""
        da = sample_voxeldata_3dt.copy()
        time_values = da.coords["time"].values
        varying_offsets = np.tile(np.array([0.0, 0.1, 0.2, 0.3]), (da.sizes["time"], 1))
        varying_offsets[1, -1] += 0.05
        da = da.assign_coords(
            slice_time=_make_slice_time(
                time_values[:, np.newaxis] + varying_offsets, ("time", "k")
            )
        )

        output_path = tmp_path / "slice_time_2d_inconsistent.nii.gz"
        with pytest.warns(UserWarning, match="cannot represent per-volume variation"):
            save_nifti(da, output_path)

        sidecar = _read_sidecar(output_path)
        assert "SliceTiming" not in sidecar
        assert "SliceEncodingDirection" not in sidecar

    def test_per_slice_frame_selection_omits_slice_timing(
        self, sample_voxeldata_3dt
    ) -> None:
        """Selecting a different frame per slice leaves no shared volume onset."""
        series = sample_voxeldata_3dt
        offsets = np.arange(series.sizes["k"]) * 0.05
        series = series.assign_coords(
            slice_time=_make_slice_time(
                series.time.values[:, None] + offsets, ("time", "k")
            )
        )
        snapshot = series.isel(
            time=xr.DataArray(np.arange(series.sizes["k"]), dims="k")
        )

        with pytest.warns(UserWarning, match="requires a scalar `time`"):
            image, sidecar = convert_to_nifti(snapshot)

        np.testing.assert_array_equal(image.dataobj, snapshot.values.T)
        assert "SliceTiming" not in sidecar
        assert "SliceEncodingDirection" not in sidecar

    def test_save_1d_slice_time_without_time_coordinate_warns(
        self, tmp_path, spatial_volume
    ) -> None:
        """A 1D `slice_time` without `time` cannot be exported to BIDS."""
        data = spatial_volume.assign_coords(
            slice_time=_make_slice_time([0.0, 0.1, 0.2, 0.3], ("k",))
        )
        path = tmp_path / "slice_time_1d_no_time.nii.gz"

        with pytest.warns(UserWarning, match="without a `time` coordinate"):
            save_nifti(data, path)

        assert "SliceTiming" not in _read_sidecar(path)

    def test_save_1d_slice_time_without_frame_duration_warns(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A scalar-time snapshot without frame duration cannot export `SliceTiming`."""
        snapshot = sample_voxeldata_3dt.isel(time=0)
        del snapshot.coords["time"].attrs["volume_acquisition_duration"]
        snapshot = snapshot.assign_coords(
            slice_time=_make_slice_time(10.0 + np.arange(4) * 0.1, ("k",))
        )
        path = tmp_path / "slice_time_1d_no_duration.nii.gz"

        with _warns_each(
            "Cannot infer frame acquisition duration for a 1D `slice_time` coordinate",
            "FrameAcquisitionDuration is REQUIRED",
        ):
            save_nifti(snapshot, path)

        assert "SliceTiming" not in _read_sidecar(path)

    def test_save_invalid_1d_slice_time_dimension_is_skipped(
        self, tmp_path, sample_voxeldata_3dt
    ) -> None:
        """A 1D `slice_time` on a non-spatial dimension is skipped silently."""
        data = sample_voxeldata_3dt.isel(time=0).expand_dims(channel=[0, 1])
        data = data.assign_coords(
            slice_time=_make_slice_time([10.0, 10.1], ("channel",))
        )
        path = tmp_path / "slice_time_1d_invalid_dim.nii.gz"

        save_nifti(data, path)

        assert "SliceTiming" not in _read_sidecar(path)

    def test_save_writes_selected_affines_to_header_and_others_to_sidecar(
        self, tmp_path, spatial_volume
    ):
        """`qform=`/`sform=` name the header affines; unselected ones go to the sidecar."""
        template = np.eye(4)
        template[:3, 3] = [4.0, 5.0, 6.0]
        # 90° rotation about y, which a qform can represent.
        scanner = np.array(
            [
                [0.0, 0.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 2.0],
                [-1.0, 0.0, 0.0, 3.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        lab = np.eye(4)
        lab[:3, 3] = [-1.0, -2.0, -3.0]
        data = spatial_volume
        for name, affine in {
            "template": template,
            "scanner": scanner,
            "lab": lab,
        }.items():
            data = data.vd.assign_transforms({name: affine})
        path = tmp_path / "selected_affines.nii.gz"

        save_nifti(data, path, sform="template", qform="scanner")

        header = nib.Nifti1Image.from_filename(path).header
        voxel_to_world = data.vd.voxel_to_world
        sform, sform_code = header.get_sform(coded=True)
        qform, qform_code = header.get_qform(coded=True)
        np.testing.assert_allclose(
            sform, _swap_axis_order(template @ voxel_to_world), atol=1e-5
        )
        np.testing.assert_allclose(
            qform, _swap_axis_order(scanner @ voxel_to_world), atol=1e-5
        )
        assert (qform_code, sform_code) == (2, 2)
        sidecar = _read_sidecar(path)
        # Sidecar transforms are stored relative to the sform's world space.
        assert sidecar["ConfUSIusAffinesReference"] == "sform"
        np.testing.assert_allclose(
            sidecar["ConfUSIusAffines"]["lab"], lab @ np.linalg.inv(template)
        )

    @pytest.mark.parametrize("form", ["qform", "sform"])
    def test_save_missing_affine_key_raises(self, tmp_path, spatial_volume, form):
        """Selecting an affine key that is not stored raises a clear error."""
        selection: dict[str, Any] = {form: "scanner"}
        with pytest.raises(
            ValueError,
            match=rf"{form}='scanner' not found in data_array\.vd\.transforms",
        ):
            save_nifti(
                spatial_volume,
                tmp_path / "missing_key.nii.gz",
                **selection,
            )

    def test_save_sidecar_keeps_qform_affine_when_qform_not_written(
        self, tmp_path, spatial_volume
    ):
        """A stored qform affine stays in the sidecar when `qform_code` is 0."""
        qform_affine = np.eye(4)
        qform_affine[:3, 3] = [4.0, 5.0, 6.0]
        data = spatial_volume.vd.assign_transforms(qform=qform_affine)
        path = tmp_path / "qform_not_written.nii.gz"

        save_nifti(data, path, qform_code=0)

        assert _read_sidecar(path)["ConfUSIusAffines"] == {
            "qform": qform_affine.tolist()
        }

    def test_sheared_coordinate_defining_affine_is_written_to_sform(
        self, tmp_path, spatial_volume
    ):
        """A sheared coordinate-defining affine is written to sform and preserves pixdim."""
        sheared_affine = np.eye(4)
        sheared_affine[0, 1] = 0.25
        sheared_affine[:3, 3] = [4.0, 5.0, 6.0]
        data = spatial_volume.vd.assign_transforms(qform=sheared_affine)
        path = tmp_path / "sheared_qform_promoted.nii.gz"

        with pytest.warns(
            UserWarning, match="coordinate-defining affine contains shear"
        ):
            save_nifti(data, path)

        header = nib.Nifti1Image.from_filename(path).header
        assert header.get_qform(coded=True)[1] == 0
        assert header.get_sform(coded=True)[1] == 2
        np.testing.assert_allclose(
            header.get_sform(),
            _swap_axis_order(sheared_affine @ data.vd.voxel_to_world),
            atol=1e-5,
        )
        np.testing.assert_allclose(header["pixdim"][1:4], [0.05, 0.1, 0.2])
        assert "ConfUSIusAffines" not in _read_sidecar(path)

    def test_sheared_qform_with_explicit_sform_disables_qform_without_overwriting_sform(
        self, tmp_path, spatial_volume
    ):
        """A sheared qform can't be rescued into an already-requested sform.

        It must instead disable qform, leave the explicitly requested sform
        untouched, and keep the sheared geometry recoverable from the
        ConfUSIusAffines sidecar (not written to the NIfTI header).
        """
        sheared_affine = np.eye(4)
        sheared_affine[0, 1] = 0.25
        sheared_affine[:3, 3] = [4.0, 5.0, 6.0]
        world_to_template = np.diag([2.0, 2.0, 2.0, 1.0])
        data = spatial_volume.vd.assign_transforms(qform=sheared_affine)
        data = data.vd.assign_transforms(template=world_to_template)
        path = tmp_path / "sheared_qform_explicit_sform.nii.gz"

        with pytest.warns(
            UserWarning, match="sform is already used for a different affine"
        ):
            save_nifti(data, path, sform="template")

        header = nib.Nifti1Image.from_filename(path).header
        assert header.get_qform(coded=True)[1] == 0
        np.testing.assert_allclose(
            header.get_sform(),
            _swap_axis_order(world_to_template @ data.vd.voxel_to_world),
            atol=1e-5,
        )
        sidecar_affines = _read_sidecar(path)["ConfUSIusAffines"]
        assert set(sidecar_affines) == {"qform"}
        np.testing.assert_allclose(
            sidecar_affines["qform"], sheared_affine @ np.linalg.inv(world_to_template)
        )


class TestConvertToNifti:
    """Tests for conversion to in-memory NIfTI images and metadata."""

    @pytest.mark.parametrize("nifti_version", [1, 2])
    def test_explicit_zero_transform_codes_survive_writing(
        self, tmp_path, spatial_volume, nifti_version
    ):
        """NiBabel keeps both forms disabled when serializing the converted image."""
        img, _ = convert_to_nifti(
            spatial_volume, nifti_version, qform_code=0, sform_code=0
        )
        path = tmp_path / "uncoded.nii"
        img.to_filename(path)
        for image in (img, type(img).from_filename(path)):
            assert (image.header["qform_code"], image.header["sform_code"]) == (0, 0)
            np.testing.assert_allclose(image.affine, image.header.get_best_affine())

    @pytest.mark.parametrize(
        ("attrs", "kwargs", "expected"),
        [
            ({}, {}, (2, 2)),
            ({"qform_code": 1, "sform_code": 4}, {}, (1, 4)),
            (
                {"qform_code": 1, "sform_code": 4},
                {"qform_code": 3, "sform_code": 5},
                (3, 5),
            ),
        ],
    )
    def test_transform_codes_come_from_arguments_then_attrs_then_aligned(
        self, spatial_volume, attrs, kwargs, expected
    ):
        """Explicit codes win over `attrs` codes, which win over the aligned default."""
        spatial_volume.attrs.update(attrs)

        img, metadata = convert_to_nifti(spatial_volume, **kwargs)

        assert (int(img.header["qform_code"]), int(img.header["sform_code"])) == (
            expected
        )
        assert not any("form" in key.lower() for key in metadata)

    def test_invalid_metadata_warns(self, sample_voxeldata_3dt):
        """Object conversion reports the offending BIDS field on export."""
        sample_voxeldata_3dt.attrs["transmit_frequency"] = -42
        with pytest.warns(UserWarning, match="TransmitFrequency"):
            convert_to_nifti(sample_voxeldata_3dt)

    @pytest.mark.parametrize(
        ("kwargs", "image_class"),
        [
            ({}, nib.Nifti1Image),
            ({"nifti_version": 1}, nib.Nifti1Image),
            ({"nifti_version": 2}, nib.Nifti2Image),
        ],
    )
    def test_to_nifti_version_selects_image_class(
        self, spatial_volume, kwargs, image_class
    ):
        """Conversion returns a NIfTI-1 image by default and NIfTI-2 on request."""
        img, _ = convert_to_nifti(spatial_volume, **kwargs)

        # `Nifti2Image` subclasses `Nifti1Image`, so compare the exact type.
        assert type(img) is image_class

    def test_to_nifti_matches_save_nifti_header(self, tmp_path, spatial_volume):
        """Conversion and saving agree on header fields, values, and metadata."""
        da = spatial_volume

        in_memory_img, metadata = convert_to_nifti(da)
        assert in_memory_img.get_data_dtype() == da.dtype
        assert in_memory_img.header.get_xyzt_units() == ("mm", "sec")
        assert int(in_memory_img.header["qform_code"]) == 2
        assert int(in_memory_img.header["sform_code"]) == 2
        np.testing.assert_allclose(in_memory_img.header.get_zooms(), [0.05, 0.1, 0.2])
        # Without stored affines, both forms carry the voxel-to-world geometry.
        expected_affine = _swap_axis_order(da.vd.voxel_to_world)
        for affine in (
            in_memory_img.header.get_sform(),
            in_memory_img.header.get_qform(),
        ):
            np.testing.assert_allclose(affine, expected_affine, atol=1e-6)
        np.testing.assert_array_equal(np.asarray(in_memory_img.dataobj), da.values.T)
        assert metadata["ConfUSIusLongName"] == "Intensity"

        nifti_path = tmp_path / "matches.nii.gz"
        save_nifti(da, nifti_path)
        on_disk_img = nib.nifti1.Nifti1Image.from_filename(nifti_path)
        assert metadata == json.loads((tmp_path / "matches.json").read_text())
        assert in_memory_img.get_data_dtype() == on_disk_img.get_data_dtype()
        assert (
            in_memory_img.header.get_xyzt_units() == on_disk_img.header.get_xyzt_units()
        )
        for field in ("pixdim", "qform_code", "sform_code"):
            np.testing.assert_array_equal(
                in_memory_img.header[field], on_disk_img.header[field]
            )

        np.testing.assert_allclose(
            in_memory_img.header.get_best_affine(),
            on_disk_img.header.get_best_affine(),
            atol=1e-6,
        )
        np.testing.assert_array_equal(
            np.asarray(in_memory_img.dataobj), np.asarray(on_disk_img.dataobj)
        )

    @pytest.mark.parametrize("copy", [False, True])
    def test_to_nifti_copy_decouples_image_from_input(self, sample_voxeldata_3d, copy):
        """Editing the image in place reaches the input only when `copy` is False."""
        da = sample_voxeldata_3d.drop_vars("time")
        original = da.values.copy()

        img, _ = convert_to_nifti(da, copy=copy)
        np.testing.assert_array_equal(np.asarray(img.dataobj), original.T)
        np.asarray(img.dataobj)[0, 0, 0] = -1.0

        assert (da.values[0, 0, 0] == -1.0) == (not copy)


class TestConvertFromNifti:
    """Tests for conversion from NiBabel images and fUSI-BIDS metadata."""

    @pytest.mark.parametrize(
        ("storage", "slope", "inter"),
        [
            ("int16", np.float32(0.5), np.float32(0)),
            ("int16", np.float32(1e38), np.float32(0)),
            ("uint32", np.float32(0.5), np.float32(0)),
            ("float32", np.float64(1), np.float32(0.25)),
            ("complex64", np.float32(2), np.float64(0)),
            (">i2", 1, 0),
        ],
    )
    def test_scaled_proxy_dtype_matches_nibabel(self, tmp_path, storage, slope, inter):
        """Chunk metadata matches NiBabel's native precision and overflow promotion."""
        from nibabel.arrayproxy import ArrayProxy

        raw = np.arange(4, dtype=storage).reshape(1, 1, 4)
        path = tmp_path / "voxels.bin"
        raw.tofile(path)
        proxy = ArrayProxy(path, (raw.shape, raw.dtype, 0, slope, inter))
        img = nib.Nifti1Image(proxy, np.eye(4))
        expected = np.asarray(proxy).T

        data = convert_from_nifti(img)
        assert data.dtype == expected.dtype
        # The declared dtype must be the one the computed chunks actually have.
        assert data.values.dtype == expected.dtype
        np.testing.assert_array_equal(data.values, expected)

    @pytest.mark.filterwarnings("ignore:'slice_time' coordinate is missing")
    @pytest.mark.parametrize("direction", [None, "i-"])
    def test_slice_direction_comes_from_sidecar_then_header_slice_axis(self, direction):
        """A missing direction uses the header and an explicit direction takes priority."""
        img = nib.Nifti1Image(np.zeros((2, 3, 2, 3)), np.eye(4))
        img.header.set_dim_info(slice=2)
        sidecar = {"RepetitionTime": 1.0, "SliceTiming": [0.1, 0.2]}
        if direction is None:
            data = convert_from_nifti(img, sidecar=sidecar)
            expected_dim, offsets, axis = "k", [0.1, 0.2], 2
        else:
            sidecar["SliceEncodingDirection"] = direction
            with pytest.warns(UserWarning, match="disagrees with the NIfTI slice axis"):
                data = convert_from_nifti(img, sidecar=sidecar)
            expected_dim, offsets, axis = "i", [0.2, 0.1], 0
        assert data.slice_time.dims == ("time", expected_dim)
        np.testing.assert_allclose(data.slice_time, np.arange(3)[:, None] + offsets)
        exported, metadata = convert_to_nifti(data)
        assert exported.header.get_dim_info()[2] == axis
        assert metadata["SliceEncodingDirection"] == expected_dim
        np.testing.assert_allclose(metadata["SliceTiming"], offsets)

    def test_from_nifti_rejects_non_nifti_image(self):
        """Conversion rejects objects that are not NiBabel NIfTI images."""
        with pytest.raises(TypeError, match="nibabel.Nifti1Image"):
            convert_from_nifti(np.zeros((4, 3, 2)))  # ty: ignore[invalid-argument-type]

    def test_from_nifti_builds_voxeldata_from_in_memory_image(self):
        """Conversion reconstructs VoxelData geometry from an in-memory image."""
        rng = np.random.default_rng(0)
        data = rng.random((8, 6, 4)).astype(np.float32)
        affine = np.diag([0.5, 0.5, 1.0, 1.0])
        affine[:3, 3] = [1.0, 2.0, 3.0]
        img = nib.Nifti1Image(data, affine)

        da = convert_from_nifti(img)

        assert da.dims == ("k", "j", "i")
        np.testing.assert_array_almost_equal(np.asarray(da), data.T, decimal=5)
        expected_z_y_x_affine = affine[[2, 1, 0, 3]][:, [2, 1, 0, 3]]
        np.testing.assert_allclose(
            da.vd.voxel_to_world, expected_z_y_x_affine, atol=1e-6
        )

    @pytest.fixture
    def nifti_4d_with_sidecar(self, tmp_path):
        """Write a 4D NIfTI with 1 s header spacing and a 0.4 s sidecar spacing."""
        path = tmp_path / "test.nii.gz"
        img = nib.Nifti1Image(np.zeros((4, 3, 2, 5), dtype=np.float32), np.eye(4))
        img.header.set_xyzt_units(xyz="mm", t="sec")
        img.to_filename(path)
        (tmp_path / "test.json").write_text(json.dumps({"RepetitionTime": 0.4}))
        return path

    def test_from_nifti_does_not_look_up_sidecar_on_disk(self, nifti_4d_with_sidecar):
        """Without `sidecar`, timing comes from the header even if a JSON file exists."""
        img = nib.nifti1.Nifti1Image.from_filename(nifti_4d_with_sidecar)

        da = convert_from_nifti(img)

        np.testing.assert_allclose(da.time.values, [0.0, 1.0, 2.0, 3.0, 4.0])

    @pytest.mark.filterwarnings("ignore:Sidecar RepetitionTime")
    def test_from_nifti_with_sidecar_matches_load_nifti(self, nifti_4d_with_sidecar):
        """Sidecar attrs passed explicitly reproduce what load_nifti reads from disk."""
        img = nib.nifti1.Nifti1Image.from_filename(nifti_4d_with_sidecar)

        da = convert_from_nifti(img, sidecar={"RepetitionTime": 0.4})

        expected = load_nifti(nifti_4d_with_sidecar)
        np.testing.assert_allclose(da.time.values, [0.0, 0.4, 0.8, 1.2, 1.6])
        xr.testing.assert_identical(da, expected)

    @pytest.mark.parametrize("filename", ["test.nii", "test.nii.gz"])
    def test_from_nifti_names_file_backed_image_like_load_nifti(
        self, tmp_path, filename
    ):
        """A file-backed image is named after its file, without the NIfTI extension."""
        nifti_path = tmp_path / filename
        nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), np.eye(4)).to_filename(
            nifti_path
        )
        img = nib.nifti1.Nifti1Image.from_filename(nifti_path)

        assert convert_from_nifti(img).name == load_nifti(nifti_path).name == "test"

    def test_from_nifti_leaves_in_memory_image_unnamed(self):
        """An image with no backing file has no filename to derive a name from."""
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), np.eye(4))

        assert convert_from_nifti(img).name is None


class TestRoundtrip:
    """Tests for save/load roundtrip consistency."""

    def test_two_extra_dimensions_roundtrip(self, sample_voxeldata_3dt):
        """Distinct extra axes preserve labels, chunk order and voxel values."""
        data = sample_voxeldata_3dt.expand_dims(channel=["a", "b"], lag=[-1, 0, 1])
        data = data.copy(
            data=np.arange(data.size, dtype=np.float32).reshape(data.shape)
        )
        img, sidecar = convert_to_nifti(data)
        chunks = (1, 3, 2, 1, 2, 4)
        actual = convert_from_nifti(img, chunks=chunks, sidecar=sidecar)
        assert actual.dims == data.dims
        assert actual.data.chunksize == chunks
        np.testing.assert_array_equal(actual.channel, data.channel)
        np.testing.assert_array_equal(actual.lag, data.lag)
        np.testing.assert_array_equal(actual.values, data.values)

    def test_object_roundtrip_preserves_sidecar_metadata(self, sample_voxeldata_3dt):
        """BIDS metadata preserves slice timing, extra coordinates, and processing units."""
        original = sample_voxeldata_3dt.expand_dims(component=["left", "right"])
        original.coords["component"].attrs["long_name"] = "Component"
        original.attrs["task_name"] = "rest"
        original.attrs["bmode_integration_duration"] = 0.08
        slice_times = (
            original.time.values[:, None] + np.arange(original.sizes["k"]) * 0.05
        )
        original = original.assign_coords(
            slice_time=_make_slice_time(slice_times, ("time", "k"))
        )

        img, metadata = convert_to_nifti(original)
        assert metadata["TaskName"] == "rest"
        assert metadata["ConfUSIusBmodeIntegrationDuration"] == pytest.approx(80)
        assert metadata["ConfUSIusDim4Name"] == "component"
        np.testing.assert_allclose(metadata["SliceTiming"], [0, 0.05, 0.1, 0.15])
        assert img.header.get_xyzt_units() == ("mm", "sec")
        assert img.header.get_zooms()[3] == pytest.approx(0.5)
        assert json.loads(json.dumps(metadata)) == metadata

        reloaded = convert_from_nifti(img, sidecar=metadata)
        assert reloaded.dims == original.dims
        assert reloaded.dtype == original.dtype
        np.testing.assert_array_equal(reloaded.values, original.values)
        np.testing.assert_allclose(reloaded.time.values, original.time.values)
        np.testing.assert_allclose(reloaded.slice_time.values, slice_times)
        np.testing.assert_allclose(
            reloaded.vd.voxel_to_world,
            original.vd.voxel_to_world,
            atol=1e-6,
        )
        xr.testing.assert_identical(reloaded.component, original.component)
        assert reloaded.attrs["task_name"] == "rest"
        assert reloaded.attrs["bmode_integration_duration"] == pytest.approx(0.08)

    def test_file_roundtrip_preserves_values_geometry_timing_and_attrs(
        self, tmp_path, sample_voxeldata_3dt
    ):
        """A saved recording loads back with its values, affine, times, and attrs."""
        original = sample_voxeldata_3dt
        original.attrs.update(
            {
                "task_name": "rest",
                "manufacturer": "Verasonics",
                "probe_center_frequency": 15.0,
            }
        )
        path = tmp_path / "roundtrip.nii.gz"

        save_nifti(original, path)
        loaded = load_nifti(path)

        assert loaded.name == "roundtrip"
        assert loaded.dims == original.dims
        assert loaded.dtype == original.dtype
        np.testing.assert_array_equal(loaded.values, original.values)
        np.testing.assert_allclose(loaded.time, original.time)
        np.testing.assert_allclose(
            loaded.vd.voxel_to_world,
            original.vd.voxel_to_world,
            atol=1e-6,
        )
        assert loaded.attrs == {**original.attrs, "qform_code": 2, "sform_code": 2}

    def test_roundtrip_preserves_units(self, tmp_path, spatial_volume):
        """Spatial units survive a save/load roundtrip."""
        da = spatial_volume.vd.set_world_units("um")

        nifti_path = tmp_path / "units_roundtrip.nii.gz"
        save_nifti(da, nifti_path)

        loaded = load_nifti(nifti_path)

        assert loaded.vd.world_units == "um"

    def test_roundtrip_preserves_differing_qform(self, tmp_path):
        """A load->save->load roundtrip preserves the full qform and sform."""
        # 45° rotation in XY plane + zoom + translation — not a diagonal affine.
        sform = np.array(
            [
                [1.41421356, -1.41421356, 0.0, 10.0],
                [1.41421356, 2.82842712, 0.0, -5.0],
                [0.0, 0.0, 4.0, 2.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        # qform: different orientation (90 deg about x), unit zoom, origin [5, 6, 7].
        qform = np.array(
            [
                [1.0, 0.0, 0.0, 5.0],
                [0.0, 0.0, -1.0, 6.0],
                [0.0, 1.0, 0.0, 7.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        )
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), sform)
        img.header.set_sform(sform, code=5)
        img.header.set_qform(qform, code=1)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        out_path = tmp_path / "out.nii.gz"
        save_nifti(load_nifti(in_path), out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        # sform survives (primary frame); qform must survive too, codes included.
        saved_sform, saved_sform_code = reloaded.header.get_sform(coded=True)
        saved_qform, saved_qform_code = reloaded.header.get_qform(coded=True)
        np.testing.assert_allclose(saved_sform, sform, atol=1e-4)
        np.testing.assert_allclose(saved_qform, qform, atol=1e-4)
        assert (saved_sform_code, saved_qform_code) == (5, 1)

    def test_roundtrip_qform_after_apply_affine_with_singleton_dim(self, tmp_path):
        """Applying `qform` before saving still round-trips the qform.

        Regression (#244): the scan has a singleton spatial axis, whose saved
        spacing cannot come from coordinate steps and falls back to the
        voxel-to-world affine. `apply_affine` must rescale that affine along with
        the coordinates, otherwise the saved qform carries the stale voxel size
        on that axis.

        Sform (primary here) starts with an identity `sform` entry, which
        `apply_affine` re-expresses against the new qform-anchored world space, so
        both header forms survive the round trip.
        """
        sform = np.diag([2.0, 3.0, 4.0, 1.0])
        sform[:3, 3] = [10.0, -5.0, 2.0]
        qform = np.diag([0.5, 1.5, 2.5, 1.0])
        qform[:3, 3] = [5.0, 6.0, 7.0]
        # NIfTI shape (x, y, z): z is the singleton axis.
        img = nib.Nifti1Image(np.zeros((4, 3, 1), dtype=np.float32), sform)
        img.header.set_sform(sform, code=1)
        img.header.set_qform(qform, code=1)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        da = load_nifti(in_path)
        da = apply_affine(da, da.vd.transforms["qform"])
        out_path = tmp_path / "out.nii.gz"
        save_nifti(da, out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        np.testing.assert_allclose(
            reloaded.header.get_qform(coded=True)[0], qform, atol=1e-4
        )
        np.testing.assert_allclose(
            reloaded.header.get_sform(coded=True)[0], sform, atol=1e-4
        )

    @pytest.mark.parametrize("coordinate_affine", ["auto", "qform"])
    def test_roundtrip_reexpresses_sidecar_transforms_in_loaded_world(
        self, tmp_path, spatial_volume, coordinate_affine
    ):
        """Sidecar transforms follow the world space the loader picks.

        Regression (#665): saving with an `sform` transform and reloading with
        the sform as world space returned the sidecar `lab` transform unchanged, i.e.
        relative to the old (lab) world instead of the new (sform) one.
        """
        probe = np.eye(4)
        probe[:3, 3] = [0.5, -1.0, 2.0]
        moving_to_atlas = np.eye(4)
        moving_to_atlas[0, 1] = 0.2
        moving_to_atlas[:3, 3] = [1.0, 2.0, 3.0]
        data = spatial_volume.vd.assign_transforms(
            lab=np.eye(4), probe=probe, sform=moving_to_atlas
        )
        path = tmp_path / "registered.nii.gz"
        save_nifti(data, path)

        loaded = load_nifti(path, coordinate_affine=coordinate_affine)

        # Every transform must place a voxel where it was before saving.
        for name in ("lab", "probe", "sform"):
            np.testing.assert_allclose(
                loaded.vd.transforms[name] @ loaded.vd.voxel_to_world,
                data.vd.transforms[name] @ data.vd.voxel_to_world,
                atol=1e-5,
            )

    def test_roundtrip_qform_after_applying_added_sform_key(self, tmp_path):
        """Applying a user-added `sform` by key keeps the original qform.

        Regression (#397): a qform-only file gets a `sform` entry, which is
        then applied in place. The saved header must still carry the original qform
        (code preserved) alongside the new sform.
        """
        qform = np.diag([1.0, 2.0, 3.0, 1.0])
        qform[:3, 3] = [10.0, 20.0, 30.0]
        img = nib.Nifti1Image(np.zeros((4, 3, 2), dtype=np.float32), qform)
        img.header.set_qform(qform, code=1)
        img.header.set_sform(None, code=0)
        in_path = tmp_path / "in.nii.gz"
        img.to_filename(in_path)

        da = load_nifti(in_path)
        # Sheared world-to-sform in ConfUSIus (z, y, x) order.
        world_to_sform = np.eye(4)
        world_to_sform[0, 1] = 0.3
        world_to_sform[:3, 3] = [1.0, 2.0, 3.0]
        da.vd.assign_transforms(sform=world_to_sform, inplace=True)
        da.vd.set_world_space("sform", inplace=True)
        out_path = tmp_path / "out.nii.gz"
        save_nifti(da, out_path)
        reloaded = nib.nifti1.Nifti1Image.from_filename(out_path)

        saved_qform, saved_qform_code = reloaded.header.get_qform(coded=True)
        assert saved_qform_code == 1
        np.testing.assert_allclose(saved_qform, qform, atol=1e-4)
        expected_sform = world_to_sform[[2, 1, 0, 3]][:, [2, 1, 0, 3]] @ qform
        np.testing.assert_allclose(
            reloaded.header.get_sform(coded=True)[0], expected_sform, atol=1e-4
        )
