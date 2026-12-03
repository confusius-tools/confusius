"""Tests for tools.gallery.discover."""

from __future__ import annotations

from pathlib import Path

from tools.gallery.discover import discover


def test_discover_returns_examples_in_section_order_skipping_underscores(
    gallery_tree: Path,
) -> None:
    """Sections are visited in sorted order and `_`-prefixed scripts are skipped."""
    specs = discover(gallery_tree)

    paths = [spec.source.relative_to(gallery_tree).as_posix() for spec in specs]
    assert paths == ["glm/first_level.py", "io/load_autc.py"]


def test_discover_attaches_section_metadata(gallery_tree: Path) -> None:
    """Each example carries its section and intro, empty without `_section.md`."""
    specs = {spec.source.name: spec for spec in discover(gallery_tree)}

    assert specs["load_autc.py"].section == "io"
    assert specs["load_autc.py"].section_intro == "# Input/Output\n\nIO examples.\n"
    assert specs["first_level.py"].section == "glm"
    assert specs["first_level.py"].section_intro == ""


def test_discover_strips_numeric_prefixes_from_names(tmp_path: Path) -> None:
    """Numeric prefixes order sections and files but do not appear in output names."""
    root = tmp_path / "examples"
    section = root / "02_decomposition"
    section.mkdir(parents=True)
    (section / "02_fastica_single_recording.py").write_text(
        "# %% [markdown]\n# # FastICA\n\n# %%\npass\n"
    )
    (section / "01_pca_single_recording.py").write_text(
        "# %% [markdown]\n# # PCA\n\n# %%\npass\n"
    )

    specs = discover(root)

    assert [(spec.section, spec.base_name) for spec in specs] == [
        ("decomposition", "pca_single_recording"),
        ("decomposition", "fastica_single_recording"),
    ]
