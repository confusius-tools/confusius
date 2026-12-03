"""Tests for the build_gallery CLI entry point."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]


def _make_sandbox(tmp_path: Path, title: str = "Hello") -> tuple[Path, Path]:
    """Build a mini-project with one example and a copy of the gallery tools.

    The builder resolves its paths from its own location, so running the copied
    script keeps every output and the cache inside `tmp_path`.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Directory in which to create the sandbox.
    title : str, default: "Hello"
        Markdown title of the example.

    Returns
    -------
    sandbox : pathlib.Path
        Root of the mini-project.
    examples : pathlib.Path
        Its `docs/examples` directory.
    """
    sandbox = tmp_path / "sandbox"
    examples = sandbox / "docs" / "examples"
    (examples / "_assets").mkdir(parents=True)
    (examples / "_assets" / "default_thumb.png").write_bytes(b"\x89PNG\r\n")
    (examples / "io").mkdir()
    (examples / "io" / "_section.md").write_text("## Input/Output\n\nIO.\n")
    (examples / "io" / "hello.py").write_text(
        f"# %% [markdown]\n# # {title}\n\n# %%\nprint('hi')\n", encoding="utf-8"
    )
    shutil.copytree(REPO_ROOT / "tools", sandbox / "tools")
    # The deps fingerprint reads `uv.lock`, whose content is irrelevant here.
    (sandbox / "uv.lock").write_text("# placeholder\n")
    return sandbox, examples


@pytest.mark.slow
def test_cli_runs_to_completion_when_examples_dir_exists(tmp_path: Path) -> None:
    """Running the CLI directly via `python tools/build_gallery.py` succeeds."""
    # A non-ASCII title checks that pages are read and written as UTF-8.
    sandbox, examples = _make_sandbox(tmp_path, title="Hello ┏")

    proc = subprocess.run(
        [sys.executable, str(sandbox / "tools" / "build_gallery.py")],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    markdown = (examples / "_built" / "io" / "hello.md").read_text(encoding="utf-8")
    assert "# Hello ┏" in markdown
    assert (examples / "index.md").is_file()


def test_cli_no_run_renders_every_example_without_executing(tmp_path: Path) -> None:
    """`--no-run` renders code and prose only, and caches nothing."""
    sandbox, examples = _make_sandbox(tmp_path)

    proc = subprocess.run(
        [sys.executable, str(sandbox / "tools" / "build_gallery.py"), "--no-run"],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"
    markdown = (examples / "_built" / "io" / "hello.md").read_text(encoding="utf-8")
    assert "print('hi')" in markdown
    assert "gallery-output" not in markdown
    assert "[not run]" in proc.stdout
    assert not list((sandbox / ".gallery-cache").glob("**/hello"))


def test_cli_no_run_rejects_example_paths(tmp_path: Path) -> None:
    sandbox, examples = _make_sandbox(tmp_path)

    proc = subprocess.run(
        [
            sys.executable,
            str(sandbox / "tools" / "build_gallery.py"),
            "--no-run",
            str(examples / "io" / "hello.py"),
        ],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 2
    assert "--no-run cannot be combined" in proc.stderr


def test_cli_returns_1_when_examples_dir_missing(tmp_path: Path) -> None:
    """If the docs/examples/ tree doesn't exist, the CLI exits 1."""
    sandbox = tmp_path / "sandbox"
    sandbox.mkdir()
    shutil.copytree(REPO_ROOT / "tools", sandbox / "tools")
    (sandbox / "uv.lock").write_text("# placeholder\n")

    proc = subprocess.run(
        [sys.executable, str(sandbox / "tools" / "build_gallery.py")],
        cwd=sandbox,
        capture_output=True,
        text=True,
        check=False,
    )

    assert proc.returncode == 1
    assert "No examples directory" in proc.stderr
