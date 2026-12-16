"""Shared fixtures for I/O integration tests."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest

_N_X = 4
_N_Z = 6
_N_FRAMES = 3
_ACQUISITION_INDICES = (1, 5, 9, 13)
"""One-based acquisition block indices of the session, two per DAT file."""


def _get_sample(acquisition_index: int, x: int, z: int, frame: int) -> complex:
    """Return the synthetic IQ sample at one position of one block.

    Parameters
    ----------
    acquisition_index : int
        One-based acquisition block index.
    x : int
        Lateral sample index.
    z : int
        Depth sample index.
    frame : int
        Frame index within the block.

    Returns
    -------
    complex
        Value that differs for every block, frame, depth, and lateral position.
    """
    return complex(1000 * acquisition_index + 100 * frame + 10 * z + x, frame + 1)


def _write_autc_dat(path: Path, acquisition_indices: tuple[int, ...]) -> None:
    """Write a synthetic AUTC DAT file holding one block per acquisition index.

    Parameters
    ----------
    path : pathlib.Path
        File to create.
    acquisition_indices : tuple[int, ...]
        One-based acquisition block indices, in file order.
    """
    with path.open("wb") as f:
        for acquisition_index in acquisition_indices:
            # Ten int32 header fields: block index, sample count, n_z, n_x, n_frames,
            # then five unused ones.
            header = [acquisition_index, _N_X * _N_Z * _N_FRAMES, _N_Z, _N_X, _N_FRAMES]
            f.write(np.array(header + [0] * 5, dtype=np.int32).tobytes())
            # Blocks are stored as (x, z, frame).
            block = np.array(
                [
                    [
                        [
                            _get_sample(acquisition_index, x, z, frame)
                            for frame in range(_N_FRAMES)
                        ]
                        for z in range(_N_Z)
                    ]
                    for x in range(_N_X)
                ],
                dtype=np.complex64,
            )
            f.write(block.tobytes())


@pytest.fixture
def synthetic_autc_session(tmp_path: Path) -> Path:
    """Directory of two AUTC DAT files, each holding two blocks of three frames."""
    session_dir = tmp_path / "session"
    session_dir.mkdir()
    _write_autc_dat(session_dir / "bf0part000.dat", _ACQUISITION_INDICES[:2])
    _write_autc_dat(session_dir / "bf0part001.dat", _ACQUISITION_INDICES[2:])
    return session_dir


@pytest.fixture
def synthetic_autc_iq() -> npt.NDArray[np.complex64]:
    """IQ samples of `synthetic_autc_session` in converted `(time, k, j, i)` order.

    Shape `(12, 1, 6, 4)`: blocks follow acquisition order, each contributing three
    frames, with depth along `j` and lateral position along `i`.
    """
    iq = np.empty((len(_ACQUISITION_INDICES) * _N_FRAMES, 1, _N_Z, _N_X), np.complex64)
    for block, acquisition_index in enumerate(_ACQUISITION_INDICES):
        for frame in range(_N_FRAMES):
            for z in range(_N_Z):
                for x in range(_N_X):
                    iq[block * _N_FRAMES + frame, 0, z, x] = _get_sample(
                        acquisition_index, x, z, frame
                    )
    return iq
