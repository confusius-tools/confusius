"""Public template fetchers preserve image geometry, sidecars, and citations."""

from __future__ import annotations

import nibabel as nib
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import confusius as cf


@pytest.mark.parametrize(
    "fetcher,name,filename,coordinate_affine",
    [
        (
            cf.datasets.fetch_template_brunner_grillet_2021,
            "brunner-grillet-2021-template",
            "brunner-grillet-2021-fusi-template.nii.gz",
            "sform",
        ),
        (
            cf.datasets.fetch_template_pepe_mariani_2026,
            "pepe-mariani-2026-template",
            "pepe-mariani-2026-fusi-template.nii.gz",
            "qform",
        ),
    ],
)
def test_template_fetcher_loads_cached_nifti_with_geometry_and_citation(
    tmp_path,
    release_server,
    publish_release,
    capsys,
    fetcher,
    name,
    filename,
    coordinate_affine,
):
    """The template loads like the published NIfTI, cites its source, and is cached."""
    source = tmp_path / filename
    values = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    image = nib.Nifti1Image(values, np.diag([0.1, 0.2, 0.3, 1.0]))
    image.set_qform(np.diag([0.4, 0.5, 0.6, 1.0]), code=1)
    sform = np.diag([0.1, 0.2, 0.3, 1.0])
    sform[0, 1] = 0.02
    image.set_sform(sform, code=5 if name == "pepe-mariani-2026-template" else 1)
    image.header.set_xyzt_units("mm", "sec")
    nib.save(image, source)
    sidecar = filename.removesuffix(".nii.gz") + ".json"
    publish_release(
        "templates",
        name,
        "1.0.0",
        {
            filename: source.read_bytes(),
            sidecar: b"{}",
        },
    )
    expected = cf.load(source, coordinate_affine=coordinate_affine)
    actual = fetcher(data_dir=tmp_path / "cache")
    assert_array_equal(actual.values, expected.values)
    assert_allclose(actual.vd.voxel_to_world, expected.vd.voxel_to_world)
    assert_allclose(
        actual.vd.affines["world_to_sform"], expected.vd.affines["world_to_sform"]
    )
    if name == "pepe-mariani-2026-template":
        assert actual.attrs["qform_code"] == 1
        assert actual.attrs["sform_code"] == 5
    assert actual.attrs["citation"]
    if name == "brunner-grillet-2021-template":
        assert "10.1038/s41596-021-00548-8" in actual.attrs["citation"]
        assert "10.5281/zenodo.4905862" in actual.attrs["citation"]
    assert "[italic]" not in actual.attrs["citation"]
    assert "If you use this template" in capsys.readouterr().out
    cached = tmp_path / "cache" / name / "1.0.0"
    assert (cached / filename).read_bytes() == source.read_bytes()
    assert (cached / sidecar).read_bytes() == b"{}"
    _, calls = release_server
    calls.clear()
    again = fetcher(data_dir=tmp_path / "cache", print_citation=False)
    assert_array_equal(again.values, expected.values)
    assert calls == []
    assert capsys.readouterr().out == ""
