"""Shared fixtures for napari-related tests."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType

import pytest

from confusius._napari._signals._store import SignalStore


@pytest.fixture
def viewer(make_napari_viewer):
    """Return a napari viewer with a window, for widgets that need one."""
    return make_napari_viewer()


@pytest.fixture
def signals_store():
    """Return a fresh SignalStore instance."""
    return SignalStore()


@pytest.fixture
def signals_csv(tmp_path):
    """Return a path to a valid CSV signals file."""
    path = tmp_path / "series.csv"
    path.write_text("time,a,b\n0,1,4\n1,2,5\n2,3,6\n")
    return path


@pytest.fixture
def signals_tsv(tmp_path):
    """Return a path to a valid TSV signals file."""
    path = tmp_path / "series.tsv"
    path.write_text("time\tregion\n0\t1.0\n0\t2.0\n1\t3.0\n")
    return path


class SignalSpy:
    """Spy object to count signal emissions."""

    def __init__(self):
        self.count = 0

    def __call__(self):
        self.count += 1


@pytest.fixture
def signal_spy():
    """Return a factory for signal spy objects."""
    return SignalSpy


@pytest.fixture
def notification_spy(monkeypatch) -> Callable[..., dict[str, list[str]]]:
    """Return a function that records the napari notifications a module shows.

    The returned function takes the module, or its dotted name, followed by the
    notification kinds to record (for example `"error"` and `"info"`). It replaces the
    module's `show_<kind>` functions and returns the messages shown, by kind.
    """

    def spy(module: ModuleType | str, *kinds: str) -> dict[str, list[str]]:
        """Record the notifications of `kinds` that `module` shows.

        Parameters
        ----------
        module : types.ModuleType or str
            Module, or its dotted name, whose notification functions to replace.
        *kinds : str
            Notification kinds to record, such as `"error"` or `"info"`.

        Returns
        -------
        dict[str, list[str]]
            Messages shown, by kind, in the order they were shown.
        """
        module_name = module if isinstance(module, str) else module.__name__
        shown: dict[str, list[str]] = {kind: [] for kind in kinds}
        for kind in kinds:
            monkeypatch.setattr(f"{module_name}.show_{kind}", shown[kind].append)
        return shown

    return spy
