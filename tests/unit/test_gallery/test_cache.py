"""Tests for tools.gallery.cache."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.gallery._types import ExampleSpec
from tools.gallery.cache import cache_key


def _spec(source: Path) -> ExampleSpec:
    return ExampleSpec(
        source=source, base_name=source.stem, section="io", section_intro=""
    )


def test_cache_key_is_deterministic(tmp_path: Path) -> None:
    src = tmp_path / "ex.py"
    src.write_text("print('hi')\n")
    deps = "confusius==0.2.0\nmatplotlib==3.10.7\n"

    k1 = cache_key(_spec(src), deps_fingerprint=deps, python_version="3.13.1")
    k2 = cache_key(_spec(src), deps_fingerprint=deps, python_version="3.13.1")

    assert k1 == k2
    assert len(k1) == 64  # sha256 hex digest


@pytest.mark.parametrize(
    ("source", "deps", "python_version"),
    [
        pytest.param("print('bye')\n", "a", "3.13.1", id="source"),
        pytest.param("print('hi')\n", "b", "3.13.1", id="deps"),
        pytest.param("print('hi')\n", "a", "3.13.2", id="python-version"),
    ],
)
def test_cache_key_changes_when_any_input_changes(
    tmp_path: Path, source: str, deps: str, python_version: str
) -> None:
    """Each input of the key invalidates a cached result on its own."""
    src = tmp_path / "ex.py"
    src.write_text("print('hi')\n")
    k1 = cache_key(_spec(src), deps_fingerprint="a", python_version="3.13.1")

    src.write_text(source)
    k2 = cache_key(_spec(src), deps_fingerprint=deps, python_version=python_version)

    assert k1 != k2
