"""Unit tests for confusius.io.utils module."""

import sys
from pathlib import Path

import pytest

from confusius.io.utils import check_path


@pytest.mark.parametrize("path_type", [str, Path])
def test_check_path_returns_resolved_path(tmp_path, path_type):
    """Strings and Path objects both come back as a normalized absolute Path."""
    file_path = tmp_path / "test.txt"
    file_path.touch()
    (tmp_path / "sub").mkdir()

    result = check_path(path_type(tmp_path / "sub" / ".." / "test.txt"), type="file")

    assert isinstance(result, Path)
    assert result == file_path.resolve()


def test_check_path_expands_tilde(tmp_path, monkeypatch):
    """Tilde expands to home directory."""
    file_path = tmp_path / "test.txt"
    file_path.touch()

    monkeypatch.setenv("HOME", str(tmp_path))
    if sys.platform == "win32":
        # On Windows, Path.expanduser() uses USERPROFILE, not HOME.
        monkeypatch.setenv("USERPROFILE", str(tmp_path))
    result = check_path("~/test.txt", type="file")

    assert result == file_path.resolve()


def test_check_path_existing_directory(tmp_path):
    """type='dir' with existing directory succeeds."""
    assert check_path(tmp_path, label="data_root", type="dir") == tmp_path.resolve()


def test_check_path_no_type_check(tmp_path):
    """type=None (no type check) succeeds even if path doesn't exist."""
    non_existent = tmp_path / "does_not_exist"

    assert check_path(non_existent, type=None) == non_existent.resolve()


@pytest.mark.parametrize(
    ("name", "expected_type", "kind"),
    [
        ("does_not_exist.txt", "file", "file"),
        ("a_directory", "file", "file"),
        ("does_not_exist", "dir", "directory"),
        ("a_file.txt", "dir", "directory"),
    ],
)
def test_check_path_wrong_kind_raises_with_label(tmp_path, name, expected_type, kind):
    """A missing path or one of the other kind raises, naming the argument."""
    (tmp_path / "a_file.txt").touch()
    (tmp_path / "a_directory").mkdir()

    with pytest.raises(
        ValueError, match=f"my_arg argument must be a valid {kind} path"
    ):
        check_path(tmp_path / name, label="my_arg", type=expected_type)


@pytest.mark.parametrize("path", [None, 123])
def test_check_path_invalid_type(path):
    """Invalid path type raises `TypeError`."""
    with pytest.raises(TypeError, match="path argument must be a pathlib.Path"):
        check_path(path, label="path", type="file")
