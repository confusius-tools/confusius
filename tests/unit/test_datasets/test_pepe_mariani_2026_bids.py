"""File selection of `fetch_pepe_mariani_2026`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_pepe_mariani_2026

_FILES = {
    # Top-level BIDS metadata.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    # Rawdata: one reference recording, and one variant of it per filtered entity.
    "m01_sessions": "sub-m01/sub-m01_sessions.tsv",
    "m01_rest_fusi_coronal": (
        "sub-m01/ses-rest/fusi/"
        "sub-m01_ses-rest_task-rest_acq-coronal_chunk-01_pwd.nii.gz"
    ),
    "m01_rest_fusi_sagittal": (
        "sub-m01/ses-rest/fusi/"
        "sub-m01_ses-rest_task-rest_acq-sagittal_chunk-01_pwd.nii.gz"
    ),
    "m01_rest_susi_coronal": (
        "sub-m01/ses-rest/susi/sub-m01_ses-rest_acq-coronal_pwd.nii.gz"
    ),
    "m01_other_fusi_coronal": (
        "sub-m01/ses-other/fusi/"
        "sub-m01_ses-other_task-rest_acq-coronal_chunk-01_pwd.nii.gz"
    ),
    "m02_rest_fusi_coronal": (
        "sub-m02/ses-rest/fusi/"
        "sub-m02_ses-rest_task-rest_acq-coronal_chunk-01_pwd.nii.gz"
    ),
    # Derivatives: the same variants in `registered`, plus two other derivatives.
    "registered_m01_rest_fusi": (
        "derivatives/registered/sub-m01/ses-rest/fusi/"
        "sub-m01_ses-rest_task-rest_acq-coronal_pwd.nii.gz"
    ),
    "registered_m01_rest_susi": (
        "derivatives/registered/sub-m01/ses-rest/susi/"
        "sub-m01_ses-rest_acq-coronal_pwd.nii.gz"
    ),
    "registered_m01_other_fusi": (
        "derivatives/registered/sub-m01/ses-other/fusi/"
        "sub-m01_ses-other_task-rest_acq-coronal_pwd.nii.gz"
    ),
    "registered_m02_rest_fusi": (
        "derivatives/registered/sub-m02/ses-rest/fusi/"
        "sub-m02_ses-rest_task-rest_acq-coronal_pwd.nii.gz"
    ),
    "preprocessed_m01_rest_fusi": (
        "derivatives/preprocessed/sub-m01/ses-rest/fusi/"
        "sub-m01_ses-rest_task-rest_acq-coronal_pwd.nii.gz"
    ),
    "params_m01": "derivatives/Params/sub-m01/sub-m01_params.tsv",
}
"""Published release files, keyed by the label the expectations below refer to."""


@pytest.mark.parametrize(
    ("filters", "selected"),
    [
        pytest.param(
            {
                "datasets": ["rawdata"],
                "subjects": ["m01"],
                "sessions": ["rest"],
                "acqs": ["coronal"],
                "datatypes": ["fusi"],
            },
            # The sessions table declares none of the filtered entities.
            {"m01_sessions", "m01_rest_fusi_coronal"},
            id="rawdata",
        ),
        pytest.param(
            {
                "datasets": "registered",
                "subjects": "m01",
                "sessions": "rest",
                "acqs": "coronal",
                "datatypes": "fusi",
            },
            {"registered_m01_rest_fusi"},
            id="derivative-single-strings",
        ),
    ],
)
def test_fetch_pepe_mariani_2026_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], selected: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_pepe_mariani_2026, "pepe-mariani-2026-bids", _FILES.values(), **filters
    )

    assert downloaded == {
        _FILES[label] for label in {"description", "participants"} | selected
    }
