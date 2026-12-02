"""File selection of `fetch_nunez_elizalde_2022`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_nunez_elizalde_2022

_FILES = {
    # Top-level BIDS metadata.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    # Rawdata: sub-CR020 has two sessions, each with angiography and task recordings.
    "cr020_sessions": "sub-CR020/sub-CR020_sessions.tsv",
    "cr020_ses22_susi": "sub-CR020/ses-20191122/susi/sub-CR020_ses-20191122_pwd.nii.gz",
    "cr020_ses22_kalatsky_slice01": (
        "sub-CR020/ses-20191122/fusi/"
        "sub-CR020_ses-20191122_task-kalatsky_acq-slice01_pwd.nii.gz"
    ),
    "cr020_ses22_spontaneous_slice01": (
        "sub-CR020/ses-20191122/fusi/"
        "sub-CR020_ses-20191122_task-spontaneous_acq-slice01_pwd.nii.gz"
    ),
    "cr020_ses22_spontaneous_slice03": (
        "sub-CR020/ses-20191122/fusi/"
        "sub-CR020_ses-20191122_task-spontaneous_acq-slice03_pwd.nii.gz"
    ),
    "cr020_ses21_susi": "sub-CR020/ses-20191121/susi/sub-CR020_ses-20191121_pwd.nii.gz",
    "cr020_ses21_kalatsky_slice01": (
        "sub-CR020/ses-20191121/fusi/"
        "sub-CR020_ses-20191121_task-kalatsky_acq-slice01_pwd.nii.gz"
    ),
    "other_sessions": "sub-OTHER/sub-OTHER_sessions.tsv",
    "other_ses22_susi": "sub-OTHER/ses-20191122/susi/sub-OTHER_ses-20191122_pwd.nii.gz",
    # Derivatives: shared files and per-session segmentations, which sit under `fusi/`
    # but declare neither task nor acquisition.
    "align_description": "derivatives/allenccf_align/dataset_description.json",
    "align_structure_tree": "derivatives/allenccf_align/structure_tree_safe_2017.csv",
    "align_cr020_ses22": (
        "derivatives/allenccf_align/sub-CR020/ses-20191122/fusi/"
        "sub-CR020_ses-20191122_space-fusi_desc-allenccf_dseg.nii.gz"
    ),
    "align_cr020_ses21": (
        "derivatives/allenccf_align/sub-CR020/ses-20191121/fusi/"
        "sub-CR020_ses-20191121_space-fusi_desc-allenccf_dseg.nii.gz"
    ),
    "align_other_ses22": (
        "derivatives/allenccf_align/sub-OTHER/ses-20191122/fusi/"
        "sub-OTHER_ses-20191122_space-fusi_desc-allenccf_dseg.nii.gz"
    ),
    # Sourcedata belongs to the dataset named by its second path component.
    "source_cr022": (
        "sourcedata/allenccf_align/sub-CR022/ses-20201011/fusi/"
        "2020-10-11_CR022_estimated_probe00_3Dtrack_manual.hdf"
    ),
    "source_other": (
        "sourcedata/allenccf_align/sub-OTHER/ses-20201011/fusi/"
        "2020-10-11_OTHER_estimated_probe00_3Dtrack_manual.hdf"
    ),
}
"""Published release files, keyed by the label the expectations below refer to."""

_NOT_CR020 = {
    "other_sessions",
    "other_ses22_susi",
    "align_other_ses22",
    "source_cr022",
    "source_other",
}
_NOT_SES22 = {
    "cr020_ses21_susi",
    "cr020_ses21_kalatsky_slice01",
    "align_cr020_ses21",
    "source_cr022",
    "source_other",
}


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        pytest.param({}, set(), id="no-filter"),
        pytest.param(
            {"datasets": ["rawdata"]},
            {label for label in _FILES if label.startswith(("align", "source"))},
            id="rawdata",
        ),
        pytest.param(
            {
                "datasets": ["allenccf_align"],
                "subjects": ["CR022"],
                "sessions": ["20201011"],
                "datatypes": ["fusi"],
            },
            set(_FILES)
            - {
                "description",
                "participants",
                "align_description",
                "align_structure_tree",
                "source_cr022",
            },
            id="derivative-with-its-sourcedata",
        ),
        pytest.param({"subjects": ["CR020"]}, _NOT_CR020, id="subject"),
        pytest.param({"sessions": ["20191122"]}, _NOT_SES22, id="session"),
        pytest.param(
            {"subjects": ["CR020"], "sessions": ["20191122"]},
            _NOT_CR020 | _NOT_SES22,
            id="subject-and-session",
        ),
        # Tasks and acquisitions select `fusi/` recordings only: angiography and the
        # unlabelled derivative segmentations pass through.
        pytest.param(
            {"tasks": ["kalatsky"]},
            {"cr020_ses22_spontaneous_slice01", "cr020_ses22_spontaneous_slice03"},
            id="task",
        ),
        pytest.param(
            {"acqs": ["slice03"]},
            {
                "cr020_ses22_kalatsky_slice01",
                "cr020_ses22_spontaneous_slice01",
                "cr020_ses21_kalatsky_slice01",
            },
            id="acquisition",
        ),
        pytest.param(
            {"subjects": "CR020", "sessions": "20191122", "tasks": "spontaneous"},
            _NOT_CR020 | _NOT_SES22 | {"cr020_ses22_kalatsky_slice01"},
            id="task-keeps-unlabelled-derivatives",
        ),
        pytest.param(
            {
                "subjects": "CR020",
                "sessions": "20191122",
                "tasks": "spontaneous",
                "acqs": "slice03",
            },
            _NOT_CR020
            | _NOT_SES22
            | {"cr020_ses22_kalatsky_slice01", "cr020_ses22_spontaneous_slice01"},
            id="task-and-acquisition-keep-unlabelled-derivatives",
        ),
        pytest.param(
            {"datatypes": ["fusi"]},
            {"cr020_ses22_susi", "cr020_ses21_susi", "other_ses22_susi"},
            id="fusi",
        ),
        pytest.param(
            {
                "datasets": "rawdata",
                "subjects": "CR020",
                "sessions": "20191122",
                "tasks": "kalatsky",
                "acqs": "slice01",
                "datatypes": "fusi",
            },
            set(_FILES)
            - {
                "description",
                "participants",
                "cr020_sessions",
                "cr020_ses22_kalatsky_slice01",
            },
            id="single-strings",
        ),
    ],
)
def test_fetch_nunez_elizalde_2022_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], excluded: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_nunez_elizalde_2022,
        "nunez-elizalde-2022-bids",
        _FILES.values(),
        **filters,
    )

    assert downloaded == {
        path for label, path in _FILES.items() if label not in excluded
    }
