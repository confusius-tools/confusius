"""File selection of `fetch_khallaf_2026`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_khallaf_2026

_FILES = {
    # Top-level metadata.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    "readme": "README.md",
    # Rawdata: sub-5622 has raw runs 1 and 2 and a resampled run 1, sub-6036 a raw run.
    "5622_raw_run1": (
        "sub-5622/ses-IPM/fusi/sub-5622_ses-IPM_task-olfactory_run-1_pwd.nii"
    ),
    "5622_raw_run1_sidecar": (
        "sub-5622/ses-IPM/fusi/sub-5622_ses-IPM_task-olfactory_run-1_pwd.json"
    ),
    "5622_raw_run2": (
        "sub-5622/ses-IPM/fusi/sub-5622_ses-IPM_task-olfactory_run-2_pwd.nii"
    ),
    "5622_resampled_run1": (
        "sub-5622/ses-IPM/fusi/"
        "sub-5622_ses-IPM_task-olfactory_rec-resampled_run-1_space-5622run1_pwd.nii"
    ),
    "5622_resampled_run1_sidecar": (
        "sub-5622/ses-IPM/fusi/"
        "sub-5622_ses-IPM_task-olfactory_rec-resampled_run-1_space-5622run1_pwd.json"
    ),
    "5622_scans": "sub-5622/ses-IPM/sub-5622_ses-IPM_scans.tsv",
    "6036_raw_run1": (
        "sub-6036/ses-Air/fusi/sub-6036_ses-Air_task-olfactory_run-1_pwd.nii"
    ),
    # Derivatives: subject- and group-level GLM maps; bootstrapping ships both a
    # folder and a loose archive.
    "glm_5622": (
        "derivatives/glm/sub-5622/ses-IPM/"
        "sub-5622_ses-IPM_task-olfactory_desc-mean_pwd.nii"
    ),
    "glm_group": "derivatives/glm/desc-replicate_pwd.nii",
    "bootstrapping_5622": "derivatives/bootstrapping/sub-5622_bootstrap.nii",
    "bootstrapping_archive": "derivatives/bootstrapping.zip",
    # Sourcedata is opt-in and never entity-filtered.
    "source_5622": "sourcedata/IPM/IPM_5622_4Dscan_5.source.scan",
    "source_6036": "sourcedata/IPM/IPM_6036_4Dscan_7.source.bps",
}
"""Published release files, keyed by the label the expectations below refer to."""

_SOURCEDATA = {"source_5622", "source_6036"}
_RAWDATA = {label for label in _FILES if label.startswith(("5622", "6036"))}
_GLM = {"glm_5622", "glm_group"}
_BOOTSTRAPPING = {"bootstrapping_5622", "bootstrapping_archive"}
_5622_RAW = {"5622_raw_run1", "5622_raw_run1_sidecar", "5622_raw_run2"}
_5622_RESAMPLED = {"5622_resampled_run1", "5622_resampled_run1_sidecar"}


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        pytest.param({}, _SOURCEDATA, id="default-skips-sourcedata"),
        pytest.param(
            {"datasets": "rawdata"}, _SOURCEDATA | _GLM | _BOOTSTRAPPING, id="rawdata"
        ),
        pytest.param(
            {"datasets": "bootstrapping"},
            _SOURCEDATA | _RAWDATA | _GLM,
            id="bootstrapping-folder-and-archive",
        ),
        # Files without the filtered entity (group maps, archive) pass through.
        pytest.param(
            {"subjects": "5622"}, _SOURCEDATA | {"6036_raw_run1"}, id="subject"
        ),
        pytest.param(
            {"sessions": "Air"},
            _SOURCEDATA | (_RAWDATA - {"6036_raw_run1"}) | {"glm_5622"},
            id="session",
        ),
        pytest.param(
            {"runs": "2"},
            _SOURCEDATA
            | {"5622_raw_run1", "5622_raw_run1_sidecar", "6036_raw_run1"}
            | _5622_RESAMPLED,
            id="run",
        ),
        # The reconstruction only selects among rawdata `fusi/` volumes.
        pytest.param(
            {"reconstruction": "raw"}, _SOURCEDATA | _5622_RESAMPLED, id="raw"
        ),
        pytest.param(
            {"reconstruction": "resampled"},
            _SOURCEDATA | _5622_RAW | {"6036_raw_run1"},
            id="resampled",
        ),
        pytest.param(
            {"subjects": "5622", "reconstruction": "resampled"},
            _SOURCEDATA | _5622_RAW | {"6036_raw_run1"},
            id="subject-and-reconstruction",
        ),
        pytest.param(
            {"subjects": "5622", "sourcedata": True},
            {"6036_raw_run1"},
            id="sourcedata-ignores-subject-filter",
        ),
        pytest.param(
            {"subjects": ["5622", "6036"], "runs": ["1"]},
            _SOURCEDATA | {"5622_raw_run2"},
            id="lists",
        ),
        # Numeric identifiers must match their string form instead of nothing.
        pytest.param(
            {"subjects": 5622, "runs": [1]},
            _SOURCEDATA | {"5622_raw_run2", "6036_raw_run1"},
            id="integers",
        ),
    ],
)
def test_fetch_khallaf_2026_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], excluded: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_khallaf_2026, "khallaf-2026-bids", _FILES.values(), **filters
    )

    assert downloaded == {
        path for label, path in _FILES.items() if label not in excluded
    }
