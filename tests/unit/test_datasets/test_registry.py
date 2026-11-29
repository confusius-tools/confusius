"""Tests for the datasets registry and list_datasets()."""

from __future__ import annotations

import pytest

from confusius.datasets import is_dataset_cached, list_datasets
from confusius.datasets._registry import _REGISTRY

# ---------------------------------------------------------------------------
# is_dataset_cached()
# ---------------------------------------------------------------------------


def test_is_dataset_cached_follows_the_recorded_release_inventory(tmp_path):
    name, _, root = _REGISTRY[0]
    assert is_dataset_cached(name, data_dir=tmp_path) is False

    (tmp_path / root).mkdir()
    assert is_dataset_cached(name, data_dir=tmp_path) is False

    (tmp_path / root / "s3_index.json").write_text("{}")
    assert is_dataset_cached(name, data_dir=tmp_path) is True


def test_is_dataset_cached_is_false_for_the_streamed_iq_sample(tmp_path):
    """The IQ sample keeps only its release inventory on disk, never its data."""
    root = next(
        root for name, _, root in _REGISTRY if name == "fetch_sample_beamformed_iq"
    )
    (tmp_path / root).mkdir()
    (tmp_path / root / "s3_index.json").write_text("{}")

    assert is_dataset_cached("fetch_sample_beamformed_iq", data_dir=tmp_path) is False


def test_is_dataset_cached_unknown_fetcher_raises(tmp_path):
    with pytest.raises(KeyError, match="Unknown dataset fetcher 'fetch_nope'"):
        is_dataset_cached("fetch_nope", data_dir=tmp_path)


# ---------------------------------------------------------------------------
# _REGISTRY
# ---------------------------------------------------------------------------


def test_registry_is_nonempty_tuple_of_triples():
    assert isinstance(_REGISTRY, tuple)
    assert len(_REGISTRY) > 0
    for name, size, bids_root in _REGISTRY:
        assert isinstance(name, str)
        assert isinstance(size, int)
        assert size > 0
        assert isinstance(bids_root, str)
        assert bids_root


def test_registry_entries_are_importable():
    """Each fetcher name in the registry should be importable from the package."""
    import confusius.datasets as ds

    for name, _, _ in _REGISTRY:
        assert hasattr(ds, name), f"{name} not found in confusius.datasets"


def test_registry_lists_every_exported_fetcher():
    """Every public fetcher appears in the registry, BrainGlobe atlases excepted."""
    import confusius.datasets as ds

    # BrainGlobe atlases live in BrainGlobe's own cache, outside the registry.
    exported = {name for name in ds.__all__ if name.startswith("fetch_")} - {
        "fetch_brainglobe_atlas"
    }
    assert {name for name, _, _ in _REGISTRY} == exported


# ---------------------------------------------------------------------------
# list_datasets()
# ---------------------------------------------------------------------------


def test_list_datasets_prints_table(tmp_path, capsys):
    list_datasets(data_dir=tmp_path)
    captured = capsys.readouterr().out
    assert "Available Datasets" in captured
    assert "On disk" in captured
    for name, _, _ in _REGISTRY:
        assert name in captured


def test_list_datasets_marks_cached_datasets(tmp_path, capsys):
    """Datasets with a recorded release inventory are marked as cached."""
    cached_name, _, cached_root = _REGISTRY[0]
    (tmp_path / cached_root).mkdir()
    (tmp_path / cached_root / "s3_index.json").write_text("{}")

    sample_cache = tmp_path / "sample-beamformed-iq"
    sample_cache.mkdir()
    (sample_cache / "s3_index.json").write_text("{}")

    list_datasets(data_dir=tmp_path)
    captured = capsys.readouterr().out

    # Find the line containing each fetcher name and check its marker.
    for name, _, _ in _REGISTRY:
        line = next(ln for ln in captured.splitlines() if name in ln)
        if name == cached_name:
            assert "✓" in line
        else:
            assert "✗" in line


def test_list_datasets_shows_human_readable_sizes(tmp_path, capsys):
    list_datasets(data_dir=tmp_path)
    captured = capsys.readouterr().out
    assert any(unit in captured for unit in (" KB", " MB", " GB", " TB"))
