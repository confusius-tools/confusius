"""File selection of `fetch_landemard_2026`, downloaded from a local release."""

from __future__ import annotations

import pytest

from confusius.datasets import fetch_landemard_2026

_FILES = {
    # Top-level BIDS metadata.
    "description": "dataset_description.json",
    "participants": "participants.tsv",
    "readme": "README.txt",
    # Rawdata has no session layer. sub-ALD001 has angiography, two acquisitions
    # (one with a physio sidecar) and a recording without acquisition entity.
    "ald001_susi": "sub-ALD001/susi/sub-ALD001_pwd.nii.gz",
    "ald001_susi_sidecar": "sub-ALD001/susi/sub-ALD001_pwd.json",
    "ald001_fusi_ref04": "sub-ALD001/fusi/sub-ALD001_task-awake_acq-ref04_pwd.nii.gz",
    "ald001_fusi_ref04_sidecar": (
        "sub-ALD001/fusi/sub-ALD001_task-awake_acq-ref04_pwd.json"
    ),
    "ald001_fusi_ref11": (
        "sub-ALD001/fusi/sub-ALD001_task-awake_acq-ref11_run-1_pwd.nii.gz"
    ),
    "ald001_fusi_ref11_physio": (
        "sub-ALD001/fusi/"
        "sub-ALD001_task-awake_acq-ref11_run-1_recording-wheel_physio.tsv.gz"
    ),
    "ald001_fusi_no_acq": "sub-ALD001/fusi/sub-ALD001_task-awake_pwd.nii.gz",
    "ald001_scans": "sub-ALD001/sub-ALD001_scans.tsv",
    "ald002_fusi_ref04": "sub-ALD002/fusi/sub-ALD002_task-awake_acq-ref04_pwd.nii.gz",
    "ald002_fusi_ref04_sidecar": (
        "sub-ALD002/fusi/sub-ALD002_task-awake_acq-ref04_pwd.json"
    ),
    "ald002_scans": "sub-ALD002/sub-ALD002_scans.tsv",
    # Derivatives: atlas_mapping is per subject, processed_data is dataset-level with
    # the subject only in the file name.
    "atlas_description": "derivatives/atlas_mapping/dataset_description.json",
    "atlas_ald001": "derivatives/atlas_mapping/sub-ALD001/Atlas_alignment_ALD001.npz",
    "atlas_ald002": "derivatives/atlas_mapping/sub-ALD002/Atlas_alignment_ALD002.npz",
    "processed_ald001": "derivatives/processed_data/Compact_data_regions_ALD001.npz",
    "processed_ald002": "derivatives/processed_data/Compact_data_regions_ALD002.npz",
}
"""Published release files, keyed by the label the expectations below refer to."""

_RAWDATA = {label for label in _FILES if label.startswith("ald")}
_ATLAS_MAPPING = {label for label in _FILES if label.startswith("atlas")}
_PROCESSED_DATA = {"processed_ald001", "processed_ald002"}
_ALD002 = {
    "ald002_fusi_ref04",
    "ald002_fusi_ref04_sidecar",
    "ald002_scans",
    "atlas_ald002",
}
_REF11 = {"ald001_fusi_ref11", "ald001_fusi_ref11_physio"}
_SUSI = {"ald001_susi", "ald001_susi_sidecar"}


@pytest.mark.parametrize(
    ("filters", "excluded"),
    [
        pytest.param({}, set(), id="no-filter"),
        pytest.param(
            {"datasets": ["rawdata"]}, _ATLAS_MAPPING | _PROCESSED_DATA, id="rawdata"
        ),
        pytest.param(
            {"datasets": ["atlas_mapping"]},
            _RAWDATA | _PROCESSED_DATA,
            id="atlas-mapping",
        ),
        pytest.param(
            {"datasets": ["processed_data"]},
            _RAWDATA | _ATLAS_MAPPING,
            id="processed-data",
        ),
        pytest.param(
            {"datasets": ["rawdata", "atlas_mapping"]},
            _PROCESSED_DATA,
            id="rawdata-and-derivative",
        ),
        # Dataset-level processed_data has no subject directory and passes through.
        pytest.param({"subjects": ["ALD001"]}, _ALD002, id="subject"),
        # Files without acquisition entity pass through.
        pytest.param({"acqs": ["ref04"]}, _REF11, id="acquisition"),
        # Every sidecar of the matching acquisition comes along.
        pytest.param(
            {"acqs": ["ref11"]},
            {
                "ald001_fusi_ref04",
                "ald001_fusi_ref04_sidecar",
                "ald002_fusi_ref04",
                "ald002_fusi_ref04_sidecar",
            },
            id="acquisition-with-sidecars",
        ),
        # Files outside a datatype directory pass through.
        pytest.param({"datatypes": ["fusi"]}, _SUSI, id="fusi"),
        pytest.param(
            {"datatypes": ["susi"]},
            {
                label
                for label in _FILES
                if label.startswith(("ald001_fusi", "ald002_fusi"))
            },
            id="susi",
        ),
        pytest.param(
            {"subjects": ["ALD001"], "acqs": ["ref04"], "datatypes": ["fusi"]},
            _ALD002 | _REF11 | _SUSI,
            id="subject-acquisition-and-datatype",
        ),
        pytest.param(
            {
                "datasets": "rawdata",
                "subjects": "ALD001",
                "acqs": "ref04",
                "datatypes": "fusi",
            },
            set(_FILES)
            - {
                "description",
                "participants",
                "readme",
                "ald001_fusi_ref04",
                "ald001_fusi_ref04_sidecar",
                "ald001_fusi_no_acq",
                "ald001_scans",
            },
            id="single-strings",
        ),
    ],
)
def test_fetch_landemard_2026_downloads_only_files_matching_filters(
    fetch_release_paths, filters: dict[str, object], excluded: set[str]
) -> None:
    """Only top-level metadata and the files passing every filter are downloaded."""
    downloaded = fetch_release_paths(
        fetch_landemard_2026, "landemard-2026-bids", _FILES.values(), **filters
    )

    assert downloaded == {
        path for label, path in _FILES.items() if label not in excluded
    }
