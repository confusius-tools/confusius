"""File selection of `fetch_pereira_2025`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_pereira_2025

_FILES = {
    # Top-level BIDS metadata, including an events file that names a task.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    "stim_events": "task-stim_events.tsv",
    # Rawdata: two subjects, the first with two sessions; every recording is rest.
    "r11582_sessions": "sub-r11582/sub-r11582_sessions.tsv",
    "r11582_baseline": (
        "sub-r11582/ses-awakebaseline/fusi/"
        "sub-r11582_ses-awakebaseline_task-rest_acq-2dfus_run-01_pwd.nii.gz"
    ),
    "r11582_1h": (
        "sub-r11582/ses-awake1h/fusi/"
        "sub-r11582_ses-awake1h_task-rest_acq-2dfus_run-01_pwd.nii.gz"
    ),
    "r21595_baseline": (
        "sub-r21595/ses-awakebaseline/fusi/"
        "sub-r21595_ses-awakebaseline_task-rest_acq-2dfus_run-01_pwd.nii.gz"
    ),
}
"""Published release files, keyed by the label the expectations below refer to."""


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        pytest.param(
            {"subjects": "r11582", "sessions": "awakebaseline", "tasks": "rest"},
            {"r11582_1h", "r21595_baseline"},
            id="subject-session-and-task-single-strings",
        ),
        pytest.param(
            {"sessions": ["awake1h"]},
            {"r11582_baseline", "r21595_baseline"},
            id="session",
        ),
        # Top-level files are kept whatever task their name carries.
        pytest.param(
            {"tasks": ["stim"]},
            {"r11582_baseline", "r11582_1h", "r21595_baseline"},
            id="task-without-recordings",
        ),
    ],
)
def test_fetch_pereira_2025_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], excluded: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_pereira_2025, "pereira-2025-bids", _FILES.values(), **filters
    )

    assert downloaded == {
        path for label, path in _FILES.items() if label not in excluded
    }
