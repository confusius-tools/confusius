"""`list_datasets` lists every fetcher with its size and cache state."""

from __future__ import annotations

import re

import pytest

from confusius import datasets
from confusius.datasets import fetch_pereira_2025, list_datasets

# BrainGlobe atlases live in BrainGlobe's own cache, outside the registry.
_FETCHERS = sorted(
    name
    for name in datasets.__all__
    if name.startswith("fetch_") and name != "fetch_brainglobe_atlas"
)


def _get_table_rows(capsys: pytest.CaptureFixture[str]) -> dict[str, str]:
    """Return the printed table rows, checking they list exactly the exported fetchers.

    Parameters
    ----------
    capsys : pytest.CaptureFixture[str]
        Capture holding the output of `list_datasets`.

    Returns
    -------
    dict[str, str]
        Table rows keyed by fetcher name.
    """
    printed = capsys.readouterr().out
    assert "Available Datasets" in printed
    rows = {}
    for line in printed.splitlines():
        match = re.search(r" (fetch_\w+) ", line)
        if match is not None:
            assert match.group(1) not in rows, f"{match.group(1)} is listed twice"
            rows[match.group(1)] = line
    # Neither a missing fetcher nor a stale entry for a removed one is accepted.
    assert sorted(rows) == _FETCHERS
    return rows


def test_list_datasets_lists_every_exported_fetcher_with_its_size(tmp_path, capsys):
    """Each public fetcher has one row with an SI size, uncached in an empty cache."""
    list_datasets(data_dir=tmp_path)

    for row in _get_table_rows(capsys).values():
        assert re.search(r" \d+(\.\d+)? (KB|MB|GB|TB) ", row)
        assert "✗" in row


def test_list_datasets_marks_only_fetched_datasets_as_cached(
    tmp_path, publish_release, capsys
):
    """A fetched dataset is marked cached; the streamed IQ sample never is."""
    publish_release("datasets", "pereira-2025-bids", "1.0.0", {"README.md": b"readme"})
    fetch_pereira_2025(data_dir=tmp_path, print_citation=False)
    # The streamed sample records its release inventory without caching any data.
    (tmp_path / "sample-beamformed-iq").mkdir()
    (tmp_path / "sample-beamformed-iq" / "s3_index.json").write_text("{}")
    capsys.readouterr()

    list_datasets(data_dir=tmp_path)

    for name, row in _get_table_rows(capsys).items():
        assert ("✓" if name == "fetch_pereira_2025" else "✗") in row
