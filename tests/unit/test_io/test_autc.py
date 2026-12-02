"""Unit tests for confusius.io.autc module."""

from pathlib import Path

import numpy as np
import pytest

from confusius.io.autc import AUTCDAT, AUTCDATsLoader

_BLOCK_SHAPE = (4, 6, 3)
"""Shape `(n_x, n_z, n_frames)` of every synthetic block."""


def _block_values(acquisition_index: int) -> np.ndarray:
    """Return the IQ samples of one synthetic block.

    Parameters
    ----------
    acquisition_index : int
        One-based acquisition block index stored in the block header.

    Returns
    -------
    (4, 6, 3) numpy.ndarray
        Complex samples that differ for every block and every position in it, so that
        a misplaced block or a swapped axis changes the values.
    """
    position = np.arange(np.prod(_BLOCK_SHAPE), dtype=np.float32).reshape(_BLOCK_SHAPE)
    return (1000 * acquisition_index + position - 1j * position).astype(np.complex64)


def _write_autc_dat(path: Path, acquisition_indices: list[int]) -> None:
    """Write a synthetic AUTC DAT file holding one block per acquisition index.

    Parameters
    ----------
    path : pathlib.Path
        File to create.
    acquisition_indices : list[int]
        One-based acquisition block indices, in file order.
    """
    n_x, n_z, n_frames = _BLOCK_SHAPE
    with path.open("wb") as f:
        for acquisition_index in acquisition_indices:
            # Ten int32 header fields: block index, sample count, n_z, n_x, n_frames,
            # then five unused ones.
            header = [acquisition_index, n_x * n_z * n_frames, n_z, n_x, n_frames]
            f.write(np.array(header + [0] * 5, dtype=np.int32).tobytes())
            f.write(_block_values(acquisition_index).tobytes())


@pytest.fixture
def autc_dat_path(tmp_path: Path) -> Path:
    """AUTC DAT file holding acquisition blocks 1 and 5."""
    path = tmp_path / "bf0part000.dat"
    _write_autc_dat(path, [1, 5])
    return path


@pytest.fixture
def autc_dats_root(tmp_path: Path) -> Path:
    """Directory of three AUTC DAT files holding acquisition blocks 1 to 17.

    The first file by name holds the middle blocks, so that reading files in name
    order does not give acquisition order.
    """
    _write_autc_dat(tmp_path / "bf0part000.dat", [9, 13])
    _write_autc_dat(tmp_path / "bf0part001.dat", [1, 5])
    _write_autc_dat(tmp_path / "bf0part002.dat", [17])
    return tmp_path


class TestAUTCDAT:
    """Tests for `AUTCDAT` class."""

    def test_reports_block_layout_from_headers(self, autc_dat_path: Path) -> None:
        """Shape, block counts, and acquisition indices are read from the headers."""
        autc = AUTCDAT(autc_dat_path)

        assert autc.shape == (2, 4, 6, 3)
        assert autc.n_blocks == len(autc) == 2
        assert autc.n_frames_per_block == 3
        np.testing.assert_array_equal(autc.acquisition_block_indices, [1, 5])

    @pytest.mark.parametrize(
        "index",
        [0, slice(0, 2), (1, slice(None), slice(None, 2), slice(1, 3)), (1, 2, 3, 1)],
    )
    def test_indexing_returns_block_samples(self, autc_dat_path: Path, index) -> None:
        """NumPy-style indexing returns the complex64 samples, skipping headers."""
        expected = np.stack([_block_values(1), _block_values(5)])

        data = AUTCDAT(autc_dat_path)[index]

        assert data.dtype == np.complex64
        np.testing.assert_array_equal(data, expected[index])

    def test_nonexistent_file_raises(self, tmp_path: Path) -> None:
        """A missing DAT file is rejected."""
        with pytest.raises(ValueError, match="path argument must be a valid file"):
            AUTCDAT(tmp_path / "nonexistent.dat")


class TestAUTCDATsLoader:
    """Tests for `AUTCDATsLoader` class."""

    def test_indexes_blocks_of_every_file(self, autc_dats_root: Path) -> None:
        """Blocks of all files are listed once, sorted by acquisition index."""
        loader = AUTCDATsLoader(autc_dats_root, show_progress=False)

        assert len(loader.dats) == 3
        assert loader.shape == (5, 4, 6, 3)
        np.testing.assert_array_equal(loader.blocks, [1, 5, 9, 13, 17])

    @pytest.mark.parametrize(
        ("index", "equivalent"),
        [
            # An integer keeps the block axis, unlike NumPy.
            (0, np.s_[0:1]),
            (slice(0, 3), np.s_[0:3]),
            # Blocks 5, 9, and 13 span two files.
            (slice(1, 4), np.s_[1:4]),
            ((slice(0, 2), slice(None, 2), slice(None, 3)), np.s_[0:2, :2, :3]),
            # An integer on a later axis also keeps that axis.
            ((slice(3, 5), 1, slice(None), slice(1, 3)), np.s_[3:5, 1:2, :, 1:3]),
        ],
    )
    def test_indexing_returns_blocks_in_acquisition_order(
        self, autc_dats_root: Path, index, equivalent
    ) -> None:
        """Indexing reads across files as if blocks were one sorted array."""
        full = np.stack([_block_values(block) for block in (1, 5, 9, 13, 17)])

        data = AUTCDATsLoader(autc_dats_root, show_progress=False)[index]

        np.testing.assert_array_equal(data, full[equivalent])

    def test_empty_file_is_skipped_with_warning(self, autc_dats_root: Path) -> None:
        """A zero-byte DAT file is reported and left out of the index."""
        (autc_dats_root / "bf0part003.dat").touch()

        with pytest.warns(UserWarning, match="Skipping empty AUTC DAT file"):
            loader = AUTCDATsLoader(autc_dats_root, show_progress=False)

        assert len(loader.dats) == 3
        np.testing.assert_array_equal(loader.blocks, [1, 5, 9, 13, 17])

    def test_no_matching_files_raises(self, tmp_path: Path) -> None:
        """A directory without files matching the pattern is rejected."""
        with pytest.raises(FileNotFoundError, match="No AUTC DAT files found"):
            AUTCDATsLoader(tmp_path, show_progress=False)

    def test_nonexistent_root_raises(self, tmp_path: Path) -> None:
        """A missing root directory is rejected."""
        with pytest.raises(ValueError, match="root argument must be a valid directory"):
            AUTCDATsLoader(tmp_path / "nonexistent", show_progress=False)

    @pytest.mark.parametrize("index", ["invalid", [0, 1, 2]])
    def test_unsupported_index_type_raises(self, autc_dats_root: Path, index) -> None:
        """Only integers, slices, and tuples of them index the loader."""
        loader = AUTCDATsLoader(autc_dats_root, show_progress=False)

        with pytest.raises(TypeError, match="must be an int, slice, or tuple"):
            loader[index]
