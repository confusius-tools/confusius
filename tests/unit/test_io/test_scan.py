"""Unit tests for the HDF5 SCAN v1 loader and BPS sidecar in confusius.io.scan.

Expected geometry is derived by hand from the synthetic files written by the `scan_*`
fixtures in `tests/unit/conftest.py`, never from the loader's own helpers. Their
`voxelsToProbe` has steps of 0.3 mm (lateral), 0.4 mm (elevation), and -0.2 mm (depth,
Iconeus z points up) and offsets of -1.2, 0, and -3 mm, applied to one-based voxel
indices. A zero-based ConfUSIus voxel `(k, j, i)` therefore sits at probe coordinates
`(z, y, x) = (0.4 k + 0.4, 0.2 j + 3.2, 0.3 i - 0.9)` mm. Every fixture's `probeToLab`
starts with the raw rotation of a typical coronal acquisition, which the loader's
constant rotation undoes, leaving the translations and rotations listed with each test.
"""

from pathlib import Path

import dask.array as dask_array
import h5py
import numpy as np
import pytest
import xarray as xr

from confusius.io.scan import load_bps, load_scan

_VOXEL_TO_PROBE = np.array(
    [
        [0.4, 0.0, 0.0, 0.4],
        [0.0, 0.2, 0.0, 3.2],
        [0.0, 0.0, 0.3, -0.9],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""Zero-based `(k, j, i)` voxels to probe `(z, y, x)` millimeters, for every fixture."""

_WORLD_TO_BRAIN = np.array(
    [
        [0.001, 0.0, 0.0, -0.01],
        [0.0, 0.0, -0.001, -0.02],
        [0.0, -0.001, 0.0, -0.03],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
"""World `(z, y, x)` millimeters to Iconeus brain `(x, y, z)` meters for `bps_path`.

The fixture's `BrainToLab` only translates by (10, 20, 30) mm, and world `(z, y, x)` is
Iconeus lab `(x, -z, -y)`.
"""


def _replace_dataset(path: Path, name: str, data: np.ndarray | str) -> None:
    """Overwrite one dataset of a synthetic SCAN file in place.

    Parameters
    ----------
    path : pathlib.Path
        SCAN file to modify.
    name : str
        HDF5 path of the dataset to replace.
    data : numpy.ndarray or str
        New content. A string is stored as MATLAB writes it: a `(1, 1)` object dataset.
    """
    if isinstance(data, str):
        data = np.array([[data.encode()]], dtype=object)
    with h5py.File(path, "r+") as f:
        del f[name]
        f.create_dataset(name, data=data)


def _read_data_in_voxel_order(path: Path, block_axis: int | None) -> np.ndarray:
    """Read a SCAN file's payload and reorder it to `(..., k, j, i)`.

    Parameters
    ----------
    path : pathlib.Path
        SCAN file to read.
    block_axis : int, optional
        Singleton block-repeat axis to drop. If not provided, no axis is dropped.

    Returns
    -------
    numpy.ndarray
        Payload whose last axes are (elevation, depth, lateral), where the file stores
        (depth, elevation, lateral).
    """
    with h5py.File(path, "r") as f:
        raw = f["/Data"][()]
    if block_axis is not None:
        raw = raw.squeeze(axis=block_axis)
    return np.swapaxes(raw, -3, -2)


class TestLoadScanData:
    """Payload, timing, and provenance of v1 files."""

    @pytest.mark.parametrize(
        ("path_fixture", "block_axis", "dims", "mode"),
        [
            ("scan_2d_path", None, ("time", "k", "j", "i"), "2Dscan"),
            ("scan_3d_path", 1, ("pose", "k", "j", "i"), "3Dscan"),
            # A matrix probe has several elevation voxels, so the depth/elevation swap
            # is not hidden behind a singleton axis.
            ("scan_3d_matrix_path", 1, ("pose", "k", "j", "i"), "3Dscan"),
            ("scan_4d_path", 2, ("time", "pose", "k", "j", "i"), "4Dscan"),
        ],
    )
    def test_payload_loads_lazily_in_voxel_order(
        self,
        request: pytest.FixtureRequest,
        path_fixture: str,
        block_axis: int | None,
        dims: tuple[str, ...],
        mode: str,
    ) -> None:
        """Each mode yields its dims and the file's float64 values, Dask-backed."""
        path = request.getfixturevalue(path_fixture)

        da = load_scan(path)

        assert da.dims == dims
        # A mode without a time or pose axis carries no such coordinate either.
        for name in ("time", "pose"):
            assert (name in da.coords) == (name in dims)
        assert da.attrs["iconeus_acquisition_mode"] == mode
        assert isinstance(da.data, dask_array.Array)
        assert da.dtype == np.float64
        np.testing.assert_array_equal(
            da.values, _read_data_in_voxel_order(path, block_axis)
        )

    def test_4dscan_custom_loads_like_4dscan(self, scan_4d_path: Path) -> None:
        """`4DscanCustom` files use the `4Dscan` layout and keep their mode label."""
        _replace_dataset(scan_4d_path, "acqMetaData/acquisitionMode", "4DscanCustom")

        da = load_scan(scan_4d_path)

        assert da.dims == ("time", "pose", "k", "j", "i")
        assert da.attrs["iconeus_acquisition_mode"] == "4DscanCustom"
        np.testing.assert_array_equal(
            da.values, _read_data_in_voxel_order(scan_4d_path, block_axis=2)
        )

    def test_4dscan_block_repeats_are_merged_into_time(
        self, scan_4d_multiblock_path: Path, scan_4d_multiblock: xr.DataArray
    ) -> None:
        """`nblockRepeat > 1` is folded into the time dimension, data and timestamps."""
        with h5py.File(scan_4d_multiblock_path, "r") as f:
            raw = f["/Data"][()]
        # Stored as (scan repeat, pose, block repeat, depth, elevation, lateral).
        expected = np.transpose(raw, [0, 2, 1, 4, 3, 5]).reshape(6, 3, 1, 12, 8)

        np.testing.assert_array_equal(scan_4d_multiblock.values, expected)
        np.testing.assert_allclose(
            scan_4d_multiblock.coords["time"].values,
            0.1 * np.arange(1, 19).reshape(6, 3),
        )

    @pytest.mark.parametrize("fixture", ["scan_2d", "scan_2d_transposed_time"])
    def test_2dscan_time_holds_end_referenced_frame_times(
        self, request: pytest.FixtureRequest, fixture: str
    ) -> None:
        """Frame times load as 1D seconds whether stored as `(1, T)` or `(T, 1)`."""
        time = request.getfixturevalue(fixture).coords["time"]

        assert time.dims == ("time",)
        np.testing.assert_allclose(time.values, [0.05, 0.1, 0.15, 0.2, 0.25])
        assert time.attrs == {
            "units": "s",
            "volume_acquisition_reference": "end",
            "volume_acquisition_duration": pytest.approx(0.05),
        }

    def test_4dscan_time_holds_each_pose_timestamps(
        self, scan_4d: xr.DataArray
    ) -> None:
        """4Dscan time is `(time, pose)`: the flat file times in acquisition order."""
        time = scan_4d.coords["time"]

        assert time.dims == ("time", "pose")
        np.testing.assert_allclose(time.values, 0.1 * np.arange(1, 16).reshape(5, 3))
        assert time.attrs == {
            "units": "s",
            "volume_acquisition_reference": "end",
            "volume_acquisition_duration": pytest.approx(0.1),
        }

    def test_4dscan_duration_inferred_from_first_timestamp(
        self, scan_4d_offset_path: Path
    ) -> None:
        """The end-referenced duration is the first timestamp, not the time step."""
        time = load_scan(scan_4d_offset_path).coords["time"]

        assert time.attrs["volume_acquisition_duration"] == pytest.approx(0.4)

    def test_attrs_and_name_come_from_scan_metadata(
        self, scan_2d: xr.DataArray
    ) -> None:
        """Provenance fields are mapped to attrs and the scan tag names the array."""
        assert scan_2d.attrs == {
            "device_serial_number": "SN-0001",
            "software_version": "1.0",
            "iconeus_acquisition_mode": "2Dscan",
            "iconeus_subject": "sub-01",
            "iconeus_session": "ses-01",
            "iconeus_scan": "scan-01",
            "iconeus_project": "proj-01",
            "iconeus_datetime": "2025-01-01T12:34:56+00:00",
        }
        assert scan_2d.name == "scan-01"

    def test_unparseable_date_kept_raw(self, scan_2d_path: Path) -> None:
        """A `Date` string that is not a date is stored unchanged."""
        _replace_dataset(scan_2d_path, "scanMetaData/Date", "unknown")

        assert load_scan(scan_2d_path).attrs["iconeus_datetime"] == "unknown"


class TestLoadScanGeometry:
    """Lab-space voxel-to-world affines and named frames of v1 files."""

    @pytest.mark.parametrize(
        ("fixture", "voxel_to_world", "world_to_probe"),
        [
            # probeToLab translates by (1, 2, 3) mm: world = probe + (2, -3, 1).
            (
                "scan_2d",
                [
                    [0.4, 0.0, 0.0, 2.4],
                    [0.0, 0.2, 0.0, 0.2],
                    [0.0, 0.0, 0.3, 0.1],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [
                    [1.0, 0.0, 0.0, -2.0],
                    [0.0, 1.0, 0.0, 3.0],
                    [0.0, 0.0, 1.0, -1.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ),
            # probeToLab also turns the probe by 90 degrees about its elevation axis:
            # world (z, y, x) = probe (z + 2, x - 3, 5 - y).
            (
                "scan_2d_rotated",
                [
                    [0.4, 0.0, 0.0, 2.4],
                    [0.0, 0.0, 0.3, -3.9],
                    [0.0, -0.2, 0.0, 1.8],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                [
                    [1.0, 0.0, 0.0, -2.0],
                    [0.0, 0.0, -1.0, 5.0],
                    [0.0, 1.0, 0.0, 3.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
            ),
        ],
    )
    def test_2dscan_world_is_lab_space(
        self,
        request: pytest.FixtureRequest,
        fixture: str,
        voxel_to_world: list[list[float]],
        world_to_probe: list[list[float]],
    ) -> None:
        """`probeToLab` is folded into the affine and kept as `world_to_probe`."""
        da = request.getfixturevalue(fixture)

        np.testing.assert_allclose(da.vd.voxel_to_world, voxel_to_world, atol=1e-12)
        assert da.vd.world_units == "mm"
        assert set(da.vd.affines) == {"world_to_lab", "world_to_probe"}
        np.testing.assert_array_equal(da.vd.affines["world_to_lab"], np.eye(4))
        np.testing.assert_allclose(
            da.vd.affines["world_to_probe"], world_to_probe, atol=1e-12
        )

    @pytest.mark.parametrize("fixture", ["scan_3d", "scan_4d"])
    def test_multipose_scan_has_one_lab_affine_per_pose(
        self, request: pytest.FixtureRequest, fixture: str
    ) -> None:
        """Each pose keeps its own affine; `world_to_probe` refers to the first pose."""
        da = request.getfixturevalue(fixture)
        # The probe steps by 1 mm along its elevation axis between poses.
        expected = np.stack([_VOXEL_TO_PROBE] * 3)
        expected[:, 0, 3] += [0.0, 1.0, 2.0]

        assert da.vd.geometry_dims == ("pose",)
        np.testing.assert_array_equal(da.coords["pose"].values, [0, 1, 2])
        np.testing.assert_allclose(da.vd.voxel_to_world, expected, atol=1e-12)
        np.testing.assert_allclose(
            da.vd.affines["world_to_probe"], np.eye(4), atol=1e-12
        )

    def test_acquisition_without_coronal_rotation_loads_rotated(
        self, scan_2d_path: Path
    ) -> None:
        """Without the usual raw lab rotation, the constant rotation shows in world."""
        probe_to_lab = np.eye(4)
        probe_to_lab[:3, 3] = [0.001, 0.002, 0.003]
        _replace_dataset(scan_2d_path, "acqMetaData/probeToLab", probe_to_lab)

        da = load_scan(scan_2d_path)

        # World (z, y, x) = probe (x + 1, y - 3, -z - 2).
        np.testing.assert_allclose(
            da.vd.voxel_to_world,
            [
                [0.0, 0.0, 0.3, 0.1],
                [0.0, 0.2, 0.0, 0.2],
                [-0.4, 0.0, 0.0, -2.4],
                [0.0, 0.0, 0.0, 1.0],
            ],
            atol=1e-12,
        )


class TestLoadScanErrors:
    """Error handling of v1 files."""

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        """A non-existent SCAN path is rejected."""
        with pytest.raises(ValueError, match="path argument must be a valid file"):
            load_scan(tmp_path / "nonexistent.scan")

    def test_unknown_mode_raises(self, scan_2d_path: Path) -> None:
        """An `acquisitionMode` outside the supported modes is rejected."""
        _replace_dataset(scan_2d_path, "acqMetaData/acquisitionMode", "BadMode")

        with pytest.raises(ValueError, match="Unknown acquisitionMode: 'BadMode'"):
            load_scan(scan_2d_path)


class TestLoadScanWithBPS:
    """BPS sidecars and the `world_to_brain` frame they add."""

    def test_load_bps_reexpresses_lab_side_in_world_space(self, bps_path: Path) -> None:
        """`load_bps` maps brain meters to world `(z, y, x)` millimeters."""
        np.testing.assert_allclose(
            load_bps(bps_path),
            [
                [1000.0, 0.0, 0.0, 10.0],
                [0.0, 0.0, -1000.0, -30.0],
                [0.0, -1000.0, 0.0, -20.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            atol=1e-9,
        )

    @pytest.mark.parametrize(
        "path_fixture", ["scan_2d_path", "scan_3d_path", "scan_4d_path"]
    )
    def test_world_to_brain_is_one_affine_for_every_mode(
        self, request: pytest.FixtureRequest, path_fixture: str, bps_path: Path
    ) -> None:
        """World is lab space for every pose, so one `(4, 4)` affine reaches brain."""
        da = load_scan(request.getfixturevalue(path_fixture), bps_path=bps_path)

        np.testing.assert_allclose(
            da.vd.affines["world_to_brain"], _WORLD_TO_BRAIN, atol=1e-12
        )

    def test_voxel_brain_coordinates_match_native_iconeus_chain(
        self, scan_2d_path: Path, bps_path: Path, brain_to_lab: np.ndarray
    ) -> None:
        """A voxel lands where Iconeus' own matrices put it, in native units."""
        with h5py.File(scan_2d_path, "r") as f:
            voxels_to_probe = f["acqMetaData/voxelsToProbe"][()]
            probe_to_lab = f["acqMetaData/probeToLab"][()]
        da = load_scan(scan_2d_path, bps_path=bps_path)

        # ConfUSIus voxel (k, j, i) = (0, 3, 5) is the one-based Iconeus voxel
        # (lateral, elevation, depth) = (6, 1, 4).
        brain = da.vd.affines["world_to_brain"] @ da.vd.voxel_to_world @ [0, 3, 5, 1]
        expected = (
            np.linalg.inv(brain_to_lab) @ probe_to_lab @ voxels_to_probe @ [6, 1, 4, 1]
        )

        np.testing.assert_allclose(brain, expected, atol=1e-12)

    def test_missing_bps_path_raises(self, scan_2d_path: Path, tmp_path: Path) -> None:
        """A non-existent `bps_path` is rejected."""
        with pytest.raises(ValueError, match="bps_path argument must be a valid file"):
            load_scan(scan_2d_path, bps_path=tmp_path / "nonexistent.bps")
