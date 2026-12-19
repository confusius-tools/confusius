"""File selection of `fetch_cybis_pereira_2026`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_cybis_pereira_2026

_FILES = {
    # Top-level BIDS metadata.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    # Rawdata: sub-rat83 has two sessions and two acquisitions, sub-rat84 a single
    # session without acquisition entity. The scans table has no datatype layer.
    "rat83_ses23_fusi_slice32": (
        "sub-rat83/ses-20220523/fusi/"
        "sub-rat83_ses-20220523_task-openfield_acq-slice32_pwd.nii.gz"
    ),
    "rat83_ses23_fusi_slice42": (
        "sub-rat83/ses-20220523/fusi/"
        "sub-rat83_ses-20220523_task-openfield_acq-slice42_pwd.nii.gz"
    ),
    "rat83_ses23_susi_slice32": (
        "sub-rat83/ses-20220523/susi/"
        "sub-rat83_ses-20220523_acq-slice32_rec-minframe2d_pwd.nii.gz"
    ),
    "rat83_ses23_scans": "sub-rat83/ses-20220523/sub-rat83_ses-20220523_scans.tsv",
    "rat83_ses24_fusi_slice32": (
        "sub-rat83/ses-20220524/fusi/"
        "sub-rat83_ses-20220524_task-openfield_acq-slice32_pwd.nii.gz"
    ),
    "rat84_fusi": (
        "sub-rat84/ses-20210407/fusi/sub-rat84_ses-20210407_task-openfield_pwd.nii.gz"
    ),
    "rat84_susi": (
        "sub-rat84/ses-20210407/susi/sub-rat84_ses-20210407_rec-minframe2d_pwd.nii.gz"
    ),
    # Derivatives: subject-level maps (no session), one session-level file under a
    # datatype directory, and a second derivative.
    "glm_description": "derivatives/glm-speed/dataset_description.json",
    "glm_rat83_slice32": (
        "derivatives/glm-speed/sub-rat83/sub-rat83_acq-slice32_stat-t_statmap.nii.gz"
    ),
    "glm_rat83_slice42": (
        "derivatives/glm-speed/sub-rat83/sub-rat83_acq-slice42_stat-t_statmap.nii.gz"
    ),
    "glm_rat83_ses23_fusi_slice32": (
        "derivatives/glm-speed/sub-rat83/ses-20220523/fusi/"
        "sub-rat83_ses-20220523_task-openfield_acq-slice32_dm.tsv"
    ),
    "glm_rat84": "derivatives/glm-speed/sub-rat84/sub-rat84_stat-t_statmap.nii.gz",
    "decode_rat83_slice32": (
        "derivatives/decode-speed/sub-rat83/"
        "sub-rat83_acq-slice32_desc-accuracy_decode.tsv"
    ),
}
"""Published release files, keyed by the label the expectations below refer to."""

_RAWDATA = {label for label in _FILES if label.startswith("rat")}
_DERIVATIVES = {label for label in _FILES if label.startswith(("glm", "decode"))}


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        pytest.param({}, set(), id="no-filter"),
        pytest.param({"datasets": ["rawdata"]}, _DERIVATIVES, id="rawdata"),
        pytest.param(
            {"datasets": ["glm-speed"]},
            _RAWDATA | {"decode_rat83_slice32"},
            id="one-derivative",
        ),
        pytest.param(
            {"subjects": ["rat83"]},
            {"rat84_fusi", "rat84_susi", "glm_rat84"},
            id="subject",
        ),
        # Subject-level derivatives declare no session and pass through.
        pytest.param(
            {"sessions": ["20220523"]},
            {"rat83_ses24_fusi_slice32", "rat84_fusi", "rat84_susi"},
            id="session",
        ),
        # Files without acquisition entity pass through.
        pytest.param(
            {"acqs": ["slice32"]},
            {"rat83_ses23_fusi_slice42", "glm_rat83_slice42"},
            id="acquisition",
        ),
        pytest.param(
            {"sessions": ["20220523"], "acqs": ["slice42"]},
            {
                "rat83_ses23_fusi_slice32",
                "rat83_ses23_susi_slice32",
                "rat83_ses24_fusi_slice32",
                "rat84_fusi",
                "rat84_susi",
                "glm_rat83_slice32",
                "glm_rat83_ses23_fusi_slice32",
                "decode_rat83_slice32",
            },
            id="session-and-acquisition",
        ),
        # Files outside a datatype directory pass through.
        pytest.param(
            {"datatypes": ["fusi"]},
            {"rat83_ses23_susi_slice32", "rat84_susi"},
            id="fusi",
        ),
        pytest.param(
            {"datatypes": ["susi"]},
            {
                "rat83_ses23_fusi_slice32",
                "rat83_ses23_fusi_slice42",
                "rat83_ses24_fusi_slice32",
                "rat84_fusi",
                "glm_rat83_ses23_fusi_slice32",
            },
            id="susi",
        ),
        pytest.param(
            {
                "datasets": "rawdata",
                "subjects": "rat83",
                "sessions": "20220523",
                "acqs": "slice32",
                "datatypes": "fusi",
            },
            set(_FILES)
            - {
                "description",
                "participants",
                "rat83_ses23_fusi_slice32",
                "rat83_ses23_scans",
            },
            id="single-strings",
        ),
    ],
)
def test_fetch_cybis_pereira_2026_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], excluded: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_cybis_pereira_2026, "cybis-pereira-2026-bids", _FILES.values(), **filters
    )

    assert downloaded == {
        path for label, path in _FILES.items() if label not in excluded
    }
