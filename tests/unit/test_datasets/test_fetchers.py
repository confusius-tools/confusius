"""Behaviour the dataset fetchers share: cache directory, citation, and validation."""

from __future__ import annotations

from unittest.mock import patch

import pytest

from confusius import datasets
from confusius.datasets import get_datasets_dir


def test_get_datasets_dir_returns_and_creates_provided_path(tmp_path, monkeypatch):
    """An explicit directory wins over the environment and is created."""
    monkeypatch.setenv("CONFUSIUS_DATA", str(tmp_path / "from_env"))

    assert get_datasets_dir(tmp_path / "custom") == tmp_path / "custom"
    assert (tmp_path / "custom").is_dir()
    assert not (tmp_path / "from_env").exists()


def test_get_datasets_dir_uses_env_var(tmp_path, monkeypatch):
    """`CONFUSIUS_DATA` is used when no directory is given."""
    monkeypatch.setenv("CONFUSIUS_DATA", str(tmp_path / "from_env"))

    assert get_datasets_dir() == tmp_path / "from_env"
    assert (tmp_path / "from_env").is_dir()


def test_get_datasets_dir_defaults_to_os_cache(tmp_path, monkeypatch):
    """Without argument or environment variable, the platform cache is used."""
    monkeypatch.delenv("CONFUSIUS_DATA", raising=False)
    with patch(
        "confusius.datasets._utils.pooch.os_cache",
        return_value=str(tmp_path / "cache"),
    ):
        result = get_datasets_dir()

    assert result == tmp_path / "cache"
    assert result.is_dir()


@pytest.mark.parametrize(
    ("fetcher", "name", "doi"),
    [
        (
            "fetch_nunez_elizalde_2022",
            "nunez-elizalde-2022-bids",
            "10.1016/j.neuron.2022.02.012",
        ),
        ("fetch_pereira_2025", "pereira-2025-bids", "10.1016/j.ebiom.2025.105777"),
        (
            "fetch_cybis_pereira_2026",
            "cybis-pereira-2026-bids",
            "10.1016/j.celrep.2025.116791",
        ),
        (
            "fetch_pepe_mariani_2026",
            "pepe-mariani-2026-bids",
            "10.64898/2026.02.05.704055",
        ),
        ("fetch_landemard_2026", "landemard-2026-bids", "10.1038/s41586-026-10350-9"),
        ("fetch_khallaf_2026", "khallaf-2026-bids", "10.1038/s41586-026-10772-5"),
    ],
)
def test_fetcher_prints_its_citation_unless_disabled(
    tmp_path, publish_release, capsys, fetcher, name, doi
):
    """Each dataset asks to be cited with its own DOI, and stays silent on request."""
    publish_release("datasets", name, "1.0.0", {"README.md": b"readme"})
    fetch = getattr(datasets, fetcher)

    fetch(data_dir=tmp_path)
    printed = capsys.readouterr().out
    assert (
        "If you use this dataset in your work, please cite the following source:"
        in printed
    )
    assert f"https://doi.org/{doi}" in printed

    fetch(data_dir=tmp_path, print_citation=False)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("fetcher", "argument"),
    [
        ("fetch_nunez_elizalde_2022", "datasets"),
        ("fetch_nunez_elizalde_2022", "datatypes"),
        ("fetch_cybis_pereira_2026", "datasets"),
        ("fetch_cybis_pereira_2026", "datatypes"),
        ("fetch_pepe_mariani_2026", "datasets"),
        ("fetch_pepe_mariani_2026", "datatypes"),
        ("fetch_landemard_2026", "datasets"),
        ("fetch_landemard_2026", "datatypes"),
        ("fetch_khallaf_2026", "datasets"),
        ("fetch_khallaf_2026", "reconstruction"),
    ],
)
def test_fetcher_rejects_unknown_selection_value(tmp_path, fetcher, argument):
    """An unknown dataset, datatype or reconstruction raises and names the value."""
    with pytest.raises(
        ValueError, match=f"Unknown {argument.removesuffix('s')}.*nonexistent"
    ):
        getattr(datasets, fetcher)(data_dir=tmp_path, **{argument: "nonexistent"})
