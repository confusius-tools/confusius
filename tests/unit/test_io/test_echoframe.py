"""Unit tests for confusius.io.echoframe module."""

from pathlib import Path
from unittest.mock import patch

import dask.array as da
import h5py
import numpy as np
import pytest

from confusius.io.echoframe import load_echoframe_dat, load_echoframe_metadata


def _create_echoframe_metadata(
    path: Path,
    n_x: int = 4,
    n_z: int = 6,
    n_volumes: int = 3,
    cropping_roi: list[int] | None = None,
) -> None:
    """Create a synthetic EchoFrame MAT metadata file.

    Parameters
    ----------
    path : pathlib.Path
        Path to create the MAT file.
    n_x : int, default: 4
        Number of lateral samples of the full reconstruction grid.
    n_z : int, default: 6
        Number of depth samples of the full reconstruction grid.
    n_volumes : int, default: 3
        Number of volumes per block.
    cropping_roi : list[int], optional
        One-based, inclusive cropping ROI `[z_start, z_end, x_start, x_end]`. If not
        provided, cropping is disabled.
    """
    with h5py.File(path, "w") as f:
        recon_spec = f.create_group("ReconSpec")
        receive_spec = f.create_group("ReceiveSpec")
        probe_spec = f.create_group("ProbeSpec")
        transmit_spec = f.create_group("TransmitSpec")

        recon_spec["cropBF"] = np.array([cropping_roi is not None], dtype=np.uint8)
        if cropping_roi is not None:
            recon_spec["croppingROI"] = np.array([cropping_roi], dtype=np.float64)
        else:
            recon_spec["nz"] = np.array([[n_z]], dtype=np.int32)
            recon_spec["nx"] = np.array([[n_x]], dtype=np.int32)

        receive_spec["nRepeats"] = np.array([n_volumes], dtype=np.int32)
        receive_spec["transmitReceiveTimeMus"] = np.array([200.0])

        recon_spec["xAxis"] = np.linspace(0, n_x * 0.1, n_x)
        recon_spec["zAxis"] = np.linspace(0, n_z * 0.05, n_z)
        recon_spec["c0"] = np.array([1540.0])
        recon_spec["method"] = np.array([ord(c) for c in "DAS"], dtype=np.uint8)
        probe_spec["Fc"] = np.array([15.625e6])
        probe_spec["nElementsX"] = np.array([128])
        probe_spec["pitchX"] = np.array([0.0003])
        transmit_spec["steerX"] = np.array([-10.0, -5.0, 0.0, 5.0, 10.0])


def _create_echoframe_dat_file(
    path: Path,
    n_blocks: int = 2,
    n_x: int = 4,
    n_z: int = 6,
    n_volumes: int = 3,
    padding_bytes: int = 0,
) -> np.ndarray:
    """Create a synthetic EchoFrame DAT file.

    The `n`-th complex sample of the file, padding aside, is `n + (n + 1)j`, so every
    sample is unique.

    Parameters
    ----------
    path : pathlib.Path
        Path to create the DAT file.
    n_blocks : int, default: 2
        Number of acquisition blocks.
    n_x : int, default: 4
        Number of lateral samples.
    n_z : int, default: 6
        Number of depth samples.
    n_volumes : int, default: 3
        Number of volumes per block.
    padding_bytes : int, default: 0
        Padding bytes written after each block (0 for cleaned files).

    Returns
    -------
    (n_blocks * n_volumes, 1, n_z, n_x) numpy.ndarray
        The samples in the `(time, k, j, i)` order `load_echoframe_dat` must return.
    """
    samples_per_block = n_volumes * n_x * n_z
    with path.open("wb") as f:
        # Header: version, header size in bytes, block count, samples per block,
        # padding bytes per block.
        np.array(
            [1, 40, n_blocks, samples_per_block, padding_bytes], dtype=np.uint64
        ).tofile(f)
        for block in range(n_blocks):
            sample = block * samples_per_block + np.arange(samples_per_block)
            (sample + 1j * (sample + 1)).astype(np.complex64).tofile(f)
            f.write(b"\xa5" * padding_bytes)

    # Blocks store (volume, lateral, depth) with depth varying fastest.
    time, depth, lateral = np.ogrid[: n_blocks * n_volumes, :n_z, :n_x]
    sample = (time * n_x + lateral) * n_z + depth
    return (sample + 1j * (sample + 1)).astype(np.complex64)[:, np.newaxis]


@pytest.fixture
def echoframe_meta_file(tmp_path: Path) -> Path:
    """Synthetic EchoFrame MAT metadata file for an uncropped 6 x 4 grid."""
    meta_path = tmp_path / "ScanParameters.mat"
    _create_echoframe_metadata(meta_path)
    return meta_path


@pytest.fixture
def echoframe_cropped_meta_file(tmp_path: Path) -> Path:
    """Synthetic EchoFrame MAT metadata file cropping a 6 x 6 grid to 4 x 3.

    The one-based ROI keeps depth samples 2 to 5 and lateral samples 2 to 4.
    """
    meta_path = tmp_path / "ScanParameters.mat"
    _create_echoframe_metadata(meta_path, n_x=6, n_z=6, cropping_roi=[2, 5, 2, 4])
    return meta_path


class TestLoadEchoFrameDat:
    """Tests for load_echoframe_dat function."""

    @pytest.mark.parametrize("padding_bytes", [0, 13])
    def test_loads_blocks_lazily_as_time_chunks(
        self, tmp_path, echoframe_meta_file, padding_bytes
    ):
        """Every sample lands at its `(time, k, j, i)` position, block padding aside.

        Nothing is mapped while building the array, and each acquisition block is one
        chunk along time.
        """
        path = tmp_path / "fUSi_BF.dat"
        expected = _create_echoframe_dat_file(path, padding_bytes=padding_bytes)

        with patch.object(np, "memmap", side_effect=AssertionError("Eager mapping")):
            data = load_echoframe_dat(path, echoframe_meta_file)

        assert data.dims == ("time", "k", "j", "i")
        assert data.dtype == np.complex64
        assert isinstance(data.data, da.Array)
        assert data.data.chunks[0] == (3, 3)
        np.testing.assert_array_equal(data.values, expected)

    @pytest.mark.parametrize("padding_bytes", [0, 13])
    def test_distributed_workers_reopen_file(
        self, tmp_path, echoframe_meta_file, padding_bytes
    ):
        """Process workers map the file themselves, including unaligned padding."""
        from distributed import Client, LocalCluster

        path = tmp_path / "fUSi_BF.dat"
        expected = _create_echoframe_dat_file(path, padding_bytes=padding_bytes)
        data = load_echoframe_dat(path, echoframe_meta_file)

        with (
            LocalCluster(
                n_workers=2,
                threads_per_worker=1,
                processes=True,
                dashboard_address=None,
                scheduler_kwargs={"dashboard_address": ":0"},
            ) as cluster,
            Client(cluster) as client,
        ):
            result = client.compute(data.isel(time=slice(1, 5))).result()

        np.testing.assert_array_equal(result.values, expected[1:5])

    def test_cropping_roi_sets_grid_size_and_origin(
        self, tmp_path, echoframe_cropped_meta_file
    ):
        """A cropped sequence is read on the ROI grid, placed at the ROI's corner."""
        path = tmp_path / "fUSi_BF.dat"
        expected = _create_echoframe_dat_file(path, n_blocks=1, n_x=3, n_z=4)

        data = load_echoframe_dat(path, echoframe_cropped_meta_file)

        np.testing.assert_array_equal(data.values, expected)
        # The full grid steps by 0.06 mm in depth and 0.12 mm laterally from zero;
        # the ROI starts at its second sample along both.
        np.testing.assert_allclose(
            data.vd.voxel_to_world,
            [
                [0.4, 0.0, 0.0, 0.0],
                [0.0, 0.06, 0.0, 0.06],
                [0.0, 0.0, 0.12, 0.12],
                [0.0, 0.0, 0.0, 1.0],
            ],
        )

    def test_empty_acquisition_file_raises(self, tmp_path, echoframe_meta_file):
        """An EchoFrame file with no acquisition blocks fails before computation."""
        path = tmp_path / "empty.dat"
        _create_echoframe_dat_file(path, n_blocks=0)
        with pytest.raises(ValueError, match="dimensions must be positive"):
            load_echoframe_dat(path, echoframe_meta_file)

    @pytest.mark.parametrize("padding_bytes", [0, 13])
    def test_truncated_payload_raises(
        self, tmp_path, echoframe_meta_file, padding_bytes
    ):
        """Missing payload or trailing padding bytes fail before computation."""
        path = tmp_path / "truncated.dat"
        _create_echoframe_dat_file(path, padding_bytes=padding_bytes)
        with path.open("r+b") as stream:
            stream.truncate(path.stat().st_size - 1)
        with pytest.raises(ValueError, match="shorter than the expected payload"):
            load_echoframe_dat(path, echoframe_meta_file)

    def test_missing_dat_file_raises(self, tmp_path, echoframe_meta_file):
        """A missing DAT file is rejected."""
        with pytest.raises(ValueError, match="dat_path argument must be a valid file"):
            load_echoframe_dat(tmp_path / "nonexistent.dat", echoframe_meta_file)

    def test_missing_meta_file_raises(self, tmp_path):
        """A missing metadata file is rejected, whether given or looked up."""
        path = tmp_path / "fUSi_BF.dat"
        _create_echoframe_dat_file(path)

        with pytest.raises(ValueError, match="meta_path argument must be a valid file"):
            load_echoframe_dat(path, tmp_path / "nonexistent.mat")
        with pytest.raises(ValueError, match="meta_path argument must be a valid file"):
            load_echoframe_dat(path)

    def test_default_meta_path_discovery(self, tmp_path, echoframe_meta_file):
        """`load_echoframe_dat` finds `ScanParameters.mat` next to `dat_path` by default."""
        path = tmp_path / "fUSi_BF.dat"
        expected = _create_echoframe_dat_file(path)

        data = load_echoframe_dat(path)

        np.testing.assert_array_equal(data.values, expected)

    def test_geometry_time_and_attrs_come_from_metadata(
        self, tmp_path, echoframe_meta_file
    ):
        """The grid, frame times, and acquisition attrs follow the sequence file."""
        path = tmp_path / "fUSi_BF.dat"
        _create_echoframe_dat_file(path)

        data = load_echoframe_dat(path, echoframe_meta_file)

        # Depth spans 0 to 0.3 mm over six samples and lateral 0 to 0.4 mm over four;
        # elevation uses the 0.4 mm placeholder spacing.
        np.testing.assert_allclose(
            data.vd.voxel_to_world, np.diag([0.4, 0.06, 0.4 / 3, 1.0])
        )
        # Five plane waves every 200 µs give one compound frame per millisecond.
        np.testing.assert_allclose(data.coords["time"].values, np.arange(6) / 1000.0)
        assert data.coords["time"].attrs == {
            "long_name": "Time",
            "units": "s",
            "volume_acquisition_reference": "start",
            "volume_acquisition_duration": pytest.approx(0.001),
        }
        attrs = dict(data.attrs)
        np.testing.assert_array_equal(
            attrs.pop("plane_wave_angles"), [-10.0, -5.0, 0.0, 5.0, 10.0]
        )
        assert attrs == {
            "probe_number_of_elements": 128,
            "probe_pitch": pytest.approx(0.3),
            "compound_sampling_frequency": pytest.approx(1000.0),
            "pulse_repetition_frequency": pytest.approx(5000.0),
            "beamforming_method": "DAS",
            "transmit_frequency": 15.625e6,
            "beamforming_sound_velocity": 1540.0,
        }


class TestLoadEchoFrameMetadata:
    """Tests for `load_echoframe_metadata` function."""

    def test_decodes_fields_and_converts_units(self, echoframe_meta_file):
        """Fields are read, decoded, and converted to ConfUSIus units."""
        meta = load_echoframe_metadata(echoframe_meta_file)

        np.testing.assert_allclose(meta["lateral_coords"], np.linspace(0, 0.4, 4))
        np.testing.assert_allclose(meta["axial_coords"], np.linspace(0, 0.3, 6))
        assert meta["transmit_frequency"] == 15.625e6
        assert meta["probe_number_of_elements"] == 128
        # Stored in meters, returned in millimeters.
        assert meta["probe_pitch"] == pytest.approx(0.3)
        assert meta["beamforming_sound_velocity"] == 1540.0
        np.testing.assert_array_equal(
            meta["plane_wave_angles"], [-10.0, -5.0, 0.0, 5.0, 10.0]
        )
        # A 200 µs transmit-receive period is a 5 kHz PRF, shared by five angles.
        assert meta["pulse_repetition_frequency"] == pytest.approx(5000.0)
        assert meta["compound_sampling_frequency"] == pytest.approx(1000.0)
        # Stored as ASCII character codes.
        assert meta["beamforming_method"] == "DAS"
        assert meta["n_volumes_per_block"] == 3

    def test_legacy_snake_case_axes(self, echoframe_meta_file):
        """`load_echoframe_metadata` supports legacy EchoFrame axis names."""
        with h5py.File(echoframe_meta_file, "r+") as f:
            recon_spec = f["ReconSpec"]
            recon_spec.move("xAxis", "x_axis")
            recon_spec.move("zAxis", "z_axis")

        meta = load_echoframe_metadata(echoframe_meta_file)

        np.testing.assert_allclose(meta["lateral_coords"], np.linspace(0, 0.4, 4))
        np.testing.assert_allclose(meta["axial_coords"], np.linspace(0, 0.3, 6))

    def test_cropping_applied_to_coords(self, echoframe_cropped_meta_file):
        """`load_echoframe_metadata` applies the cropping ROI to spatial coordinates."""
        meta = load_echoframe_metadata(echoframe_cropped_meta_file)

        # ROI [2, 5, 2, 4] (1-indexed) → z/x coordinates come from the full grid.
        np.testing.assert_allclose(meta["axial_coords"], np.linspace(0, 0.3, 6)[1:5])
        np.testing.assert_allclose(meta["lateral_coords"], np.linspace(0, 0.6, 6)[1:4])

    def test_missing_file_raises(self, tmp_path):
        """A missing metadata file is rejected."""
        with pytest.raises(ValueError, match="meta_path argument must be a valid file"):
            load_echoframe_metadata(tmp_path / "nonexistent.mat")
