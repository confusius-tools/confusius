"""The beamformed IQ sample is streamed lazily from a local release."""

import dask.array as da
import numpy.testing as npt
import pytest

from confusius.datasets import fetch_sample_beamformed_iq
from confusius.io import save

_NAME = "sample-beamformed-iq"
_STORE = f"/datasets/{_NAME}/1.0.0/sub-ALD019_task-awake_acq-ref25_iq.zarr"
_CATALOG = ["/last_versions.conf", f"/datasets/{_NAME}/1.0.0/manifest.json"]


@pytest.fixture
def sample_requests(tmp_path, release_server, publish_release, sample_voxeldata_3d):
    """Publish `sample_voxeldata_3d` as the sample store and return the GET log."""
    store = tmp_path / "input.zarr"
    save(sample_voxeldata_3d.rename("iq"), store)
    publish_release(
        "datasets",
        _NAME,
        "1.0.0",
        {
            f"{_STORE.rsplit('/', 1)[1]}/{file.relative_to(store).as_posix()}": (
                file.read_bytes()
            )
            for file in store.rglob("*")
            if file.is_file()
        },
    )
    _, requests = release_server
    return requests


def test_sample_is_streamed_lazily_with_geometry(
    tmp_path, sample_requests, sample_voxeldata_3d, capsys
):
    """Signal chunks are requested on compute only, and never cached locally."""
    data = fetch_sample_beamformed_iq(data_dir=tmp_path / "cache")

    assert "10.1038/s41586-026-10350-9" in capsys.readouterr().out
    assert "10.1038/s41586-026-10350-9" in data.attrs["citation"]
    assert isinstance(data.data, da.Array)
    assert f"{_STORE}/iq/c/0/0/0" not in sample_requests
    npt.assert_allclose(data.vd.voxel_to_world, sample_voxeldata_3d.vd.voxel_to_world)
    npt.assert_allclose(data.compute().values, sample_voxeldata_3d.values)
    assert f"{_STORE}/iq/c/0/0/0" in sample_requests
    assert [file.name for file in (tmp_path / "cache" / _NAME).iterdir()] == [
        "s3_index.json"
    ]


def test_release_metadata_cached_until_refresh(tmp_path, sample_requests):
    """Reuse the release index without catalog requests unless refreshed."""
    fetch_sample_beamformed_iq(data_dir=tmp_path, print_citation=False)
    assert [path for path in sample_requests if path in _CATALOG] == _CATALOG

    sample_requests.clear()
    fetch_sample_beamformed_iq(data_dir=tmp_path, print_citation=False)
    assert [path for path in sample_requests if path in _CATALOG] == []

    fetch_sample_beamformed_iq(data_dir=tmp_path, refresh=True, print_citation=False)
    assert [path for path in sample_requests if path in _CATALOG] == _CATALOG
