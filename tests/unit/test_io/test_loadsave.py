"""Unit tests for confusius.io.loadsave module."""

import warnings
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from typing import ClassVar
from unittest.mock import MagicMock, patch
from urllib.parse import parse_qsl, urlsplit

import dask.array as dask_array
import numpy as np
import numpy.testing as npt
import pytest
import voxeldata as vd
import xarray as xr
from voxeldata.geometry import (
    get_voxel_to_world_affine,
    get_voxel_to_world_units,
)

from confusius._dims import WORLD_DIMS
from confusius.io.loadsave import load, save
from confusius.validation import canonicalize_voxeldata
from confusius.xarray import create_voxeldata


@pytest.fixture
def saveable_volume(sample_voxeldata_3d: xr.DataArray) -> xr.DataArray:
    """Canonical fUSI volume accepted by public save APIs."""
    return sample_voxeldata_3d.copy(deep=True)


class TestLoadDispatch:
    """Extension-based dispatch correctness."""

    def test_remote_zarr_query_reaches_metadata_and_chunks(
        self, tmp_path, saveable_volume
    ):
        """Read a store that requires the same query on every object request."""
        save(saveable_volume.rename("volume"), tmp_path / "sample.zarr")
        requests = []
        expected_params = [
            ("token", "a+b/c="),
            ("tag", ""),
            ("tag", "b"),
            ("extra", "c"),
        ]

        class Handler(SimpleHTTPRequestHandler):
            def do_GET(self):
                url = urlsplit(self.path)
                requests.append(url.path)
                if parse_qsl(url.query, keep_blank_values=True) != expected_params:
                    self.send_error(403)
                    return
                super().do_GET()

        with ThreadingHTTPServer(
            ("127.0.0.1", 0), partial(Handler, directory=tmp_path)
        ) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            try:
                url = f"http://127.0.0.1:{server.server_port}/sample.zarr"
                result = load(
                    url + "?token=a%2Bb%2Fc%3D&tag=&tag=b",
                    storage_options={"params": {"extra": "c"}},
                )
                npt.assert_array_equal(result.compute().values, saveable_volume.values)
            finally:
                server.shutdown()
                thread.join()

        assert "/sample.zarr/zarr.json" in requests
        assert any(path.startswith("/sample.zarr/volume/c/") for path in requests)

    def test_remote_non_zarr_rejected(self):
        """Remote URLs are supported only for Zarr stores."""
        with pytest.raises(ValueError, match="only supported for Zarr"):
            load("https://example.org/data.nii")

    def test_nii_gz_dispatches_to_load_nifti(self, tmp_path):
        """.nii.gz extension calls load_nifti."""
        path = tmp_path / "data.nii.gz"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_compound_nii_gz_extension(self, tmp_path):
        """.source.nii.gz compound extension calls load_nifti."""
        path = tmp_path / "data.source.nii.gz"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_nii_dispatches_to_load_nifti(self, tmp_path):
        """.nii extension calls load_nifti."""
        path = tmp_path / "data.nii"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_scan_dispatches_to_load_scan(self, tmp_path):
        """.scan extension calls load_scan."""
        path = tmp_path / "data.scan"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.scan.load_scan", return_value=mock_da) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_compound_scan_extension(self, tmp_path):
        """.source.scan compound extension calls load_scan."""
        path = tmp_path / "data.source.scan"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.scan.load_scan", return_value=mock_da) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_dat_dispatches_to_load_echoframe_dat(self, tmp_path):
        """.dat extension calls load_echoframe_dat."""
        path = tmp_path / "data.dat"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch(
            "confusius.io.echoframe.load_echoframe_dat", return_value=mock_da
        ) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_compound_dat_extension(self, tmp_path):
        """.source.dat compound extension calls load_echoframe_dat."""
        path = tmp_path / "data.source.dat"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch(
            "confusius.io.echoframe.load_echoframe_dat", return_value=mock_da
        ) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_raw_dispatches_to_load_iconeus_raw(self, tmp_path):
        """.raw extension calls load_iconeus_raw."""
        path = tmp_path / "data.raw"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch(
            "confusius.io.iconeus_raw.load_iconeus_raw", return_value=mock_da
        ) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_compound_raw_extension(self, tmp_path):
        """.source.raw compound extension calls load_iconeus_raw."""
        path = tmp_path / "data.source.raw"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch(
            "confusius.io.iconeus_raw.load_iconeus_raw", return_value=mock_da
        ) as mock:
            result = load(path)
        mock.assert_called_once_with(path.resolve())
        assert result is mock_da

    def test_kwargs_forwarded_to_loader(self, tmp_path):
        """Extra kwargs are forwarded to the underlying loader."""
        path = tmp_path / "data.nii.gz"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da) as mock:
            load(path, chunks=None)
        mock.assert_called_once_with(path.resolve(), chunks=None)

    def test_kwargs_forwarded_to_echoframe_loader(self, tmp_path):
        """Extra kwargs are forwarded to the EchoFrame loader."""
        path = tmp_path / "data.dat"
        mock_da = MagicMock(spec=xr.DataArray)
        with patch(
            "confusius.io.echoframe.load_echoframe_dat", return_value=mock_da
        ) as mock:
            load(path, meta_path="ScanParameters.mat")
        mock.assert_called_once_with(path.resolve(), meta_path="ScanParameters.mat")

    @pytest.mark.parametrize("suffix", [".hdf5", ".nc", ".netcdf"])
    def test_unsupported_extension_raises(self, tmp_path, suffix):
        """Unsupported extensions, including NetCDF, remain outside the dispatcher."""
        path = tmp_path / f"data{suffix}"
        with pytest.raises(ValueError, match="Unsupported file extension"):
            load(path)


class TestSaveDispatch:
    """Extension-based dispatch correctness for save()."""

    def test_nii_gz_dispatches_to_save_nifti(self, tmp_path, saveable_volume):
        """.nii.gz extension calls save_nifti."""
        path = tmp_path / "data.nii.gz"
        da = saveable_volume
        with patch("confusius.io.nifti.save_nifti") as mock:
            save(da, path)
        mock.assert_called_once_with(da, path.resolve())

    def test_compound_nii_gz_save_extension(self, tmp_path, saveable_volume):
        """.source.nii.gz compound extension calls save_nifti."""
        path = tmp_path / "data.source.nii.gz"
        da = saveable_volume
        with patch("confusius.io.nifti.save_nifti") as mock:
            save(da, path)
        mock.assert_called_once_with(da, path.resolve())

    def test_nii_dispatches_to_save_nifti(self, tmp_path, saveable_volume):
        """.nii extension calls save_nifti."""
        path = tmp_path / "data.nii"
        da = saveable_volume
        with patch("confusius.io.nifti.save_nifti") as mock:
            save(da, path)
        mock.assert_called_once_with(da, path.resolve())

    def test_zarr_delegates_to_voxeldata(self, tmp_path, saveable_volume):
        """Zarr serialization is owned by VoxelData, including writer options."""
        path = tmp_path / "data.zarr"
        with patch("voxeldata.save") as mock:
            save(saveable_volume, path, mode="w", zarr_format=2)
        mock.assert_called_once()
        args, kwargs = mock.call_args
        xr.testing.assert_identical(args[0], canonicalize_voxeldata(saveable_volume))
        assert args[1] == path.resolve()
        assert kwargs == {"mode": "w", "zarr_format": 2, "preserve_dim_order": True}

    def test_zarr_writes_readable_store(self, tmp_path, saveable_volume):
        """.zarr extension writes a store that reloads to the same data."""
        path = tmp_path / "data.zarr"
        da = saveable_volume
        save(da, path)
        npt.assert_array_equal(load(path).values, da.values)

    def test_zarr_roundtrips_pose_dependent_geometry(self, tmp_path):
        """A pose-stacked voxel-to-world affine survives a Zarr round trip."""
        affine = np.stack(
            [
                np.eye(4),
                np.array(
                    [
                        [1.0, 0.0, 0.0, 100.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                        [0.0, 0.0, 0.0, 1.0],
                    ]
                ),
            ]
        )
        da = create_voxeldata(
            np.arange(2 * 2 * 3 * 4).reshape(2, 2, 3, 4),
            dims=("pose", "k", "j", "i"),
            voxel_to_world=affine,
        )
        path = tmp_path / "data.zarr"

        save(da, path)
        loaded = load(path)

        assert loaded.dims == da.dims
        npt.assert_array_equal(loaded.coords["pose"].values, da.coords["pose"].values)
        npt.assert_allclose(loaded.coords["z"].values, da.coords["z"].values)
        npt.assert_allclose(
            get_voxel_to_world_affine(loaded), get_voxel_to_world_affine(da)
        )

    def test_compound_zarr_extension(self, tmp_path, saveable_volume):
        """.source.zarr compound extension writes a readable store."""
        path = tmp_path / "data.source.zarr"
        da = saveable_volume
        save(da, path)
        npt.assert_array_equal(load(path).values, da.values)

    def test_zarr_suppresses_consolidated_metadata_warning(
        self, tmp_path, saveable_volume
    ):
        """Zarr v3 consolidated-metadata warning from xarray/zarr is hidden."""
        path = tmp_path / "data.zarr"
        da = saveable_volume

        def fake_to_zarr(*args, **kwargs) -> None:
            warnings.warn(
                "Consolidated metadata is currently not part in the Zarr format 3 specification.",
                UserWarning,
            )

        with (
            patch.object(xr.DataArray, "to_zarr", side_effect=fake_to_zarr),
            warnings.catch_warnings(record=True) as caught,
        ):
            warnings.simplefilter("always")
            save(da, path)

        assert not caught

    def test_kwargs_forwarded_to_saver(self, tmp_path, saveable_volume):
        """Extra kwargs are forwarded to the underlying saver."""
        path = tmp_path / "data.nii.gz"
        da = saveable_volume
        with patch("confusius.io.nifti.save_nifti") as mock:
            save(da, path, nifti_version=2)
        mock.assert_called_once_with(da, path.resolve(), nifti_version=2)

    @pytest.mark.parametrize("suffix", [".scan", ".nc", ".netcdf"])
    def test_unsupported_extension_raises(self, tmp_path, suffix):
        """Unsupported extension is reported before fUSI data validation."""
        with pytest.raises(ValueError, match="Unsupported file extension"):
            save(xr.DataArray(np.zeros((2, 2))), tmp_path / f"data{suffix}")


class TestSaveZarrSanitizesAttrs:
    """Non-JSON-serializable attrs are handled when saving to Zarr."""

    def test_nested_numpy_affines_round_trip(self, tmp_path, saveable_volume):
        """`.vd.affines` numpy arrays survive a round-trip and reload as arrays."""
        affines = {
            "world_to_custom": np.eye(4),
            "translated": np.array(
                [
                    [1.0, 0.0, 0.0, 2.0],
                    [0.0, 1.0, 0.0, 3.0],
                    [0.0, 0.0, 1.0, 4.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            ),
        }
        da = saveable_volume.vd.set_voxel_to_world(
            saveable_volume.vd.voxel_to_world, named_affines=affines
        )
        path = tmp_path / "affines.zarr"
        save(da, path)

        loaded = load(path)
        for key, expected in affines.items():
            restored = loaded.vd.affines[key]
            assert isinstance(restored, np.ndarray)
            npt.assert_array_equal(restored, expected)

    def test_numpy_scalar_and_list_attrs_round_trip(self, tmp_path, saveable_volume):
        """Numpy scalars and lists containing numpy values are kept, not dropped."""
        da = saveable_volume.assign_attrs(
            code=np.int16(3), angles=[np.float64(1.5), np.float64(-2.0)]
        )
        path = tmp_path / "scalars.zarr"
        save(da, path)

        loaded = load(path)
        assert loaded.attrs["code"] == 3
        npt.assert_array_equal(loaded.attrs["angles"], [1.5, -2.0])

    def test_non_serializable_attr_dropped_with_warning(
        self, tmp_path, saveable_volume
    ):
        """Attrs that cannot be JSON-encoded are dropped, with a warning naming them."""
        da = saveable_volume.assign_attrs(units="dB", cmap=object())
        path = tmp_path / "drop.zarr"
        with pytest.warns(UserWarning, match="cmap"):
            save(da, path)

        loaded = load(path)
        assert loaded.attrs["units"] == "dB"
        assert "cmap" not in loaded.attrs

    def test_save_does_not_mutate_input_attrs(self, tmp_path, saveable_volume):
        """The caller's DataArray keeps its original numpy attrs after saving."""
        da = saveable_volume.vd.set_voxel_to_world(
            saveable_volume.vd.voxel_to_world, named_affines={"m": np.eye(4)}
        )
        save(da, tmp_path / "nomutate.zarr")
        assert isinstance(da.vd.affines["m"], np.ndarray)


class TestLoadZarr:
    """Zarr variable extraction logic."""

    @pytest.fixture
    def single_var_zarr(self, tmp_path):
        """Zarr store with one variable, written via confusius.io.save()."""
        da = create_voxeldata(
            np.zeros((4, 3, 2)),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            name="iq",
        )
        path = tmp_path / "data.zarr"
        save(da, path)
        return path

    @pytest.fixture
    def multi_var_zarr(self, tmp_path):
        """Zarr store with two variables, each canonical (attrs['voxel_to_world'] set
        the same way confusius.io.save() would, since save() only writes one variable
        per store)."""
        power = create_voxeldata(
            np.ones((4, 3, 2)),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            name="power",
        )
        iq = create_voxeldata(
            np.zeros((4, 3, 2)),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            name="iq",
        )
        path = tmp_path / "data.zarr"
        variables = {}
        for da in (power, iq):
            voxel_to_world = get_voxel_to_world_affine(da)
            units = get_voxel_to_world_units(da)
            da = da.drop_vars(WORLD_DIMS)
            da.attrs = {
                **da.attrs,
                "voxel_to_world": voxel_to_world,
                "voxel_to_world_units": units,
            }
            variables[da.name] = da
        xr.Dataset(variables).to_zarr(path)
        return path

    @pytest.mark.parametrize("chunks", ["auto", None])
    def test_zarr_delegates_to_voxeldata(self, tmp_path, saveable_volume, chunks):
        """The adapter forwards variable selection and explicit chunk options."""
        path = tmp_path / "data.zarr"
        with patch("voxeldata.load_array", return_value=saveable_volume) as mock:
            result = load(path, variable="power", chunks=chunks)
        mock.assert_called_once_with(
            path.resolve(), variable="power", chunks=chunks, preserve_dim_order=True
        )
        assert result is saveable_volume

    def test_zarr_default_remains_dask_backed(self, single_var_zarr):
        """ConfUSIus preserves its Dask-backed default over VoxelData's default."""
        with load(single_var_zarr) as result:
            assert isinstance(result.data, dask_array.Array)
            npt.assert_array_equal(result.compute(), np.zeros((4, 3, 2)))

    def test_zarr_warns_about_legacy_named_affines(self, tmp_path, saveable_volume):
        """Frames left in the legacy `attrs["affines"]` format are flagged, not read."""
        path = tmp_path / "legacy.zarr"
        legacy = saveable_volume.assign_attrs(
            affines={"world_to_brain": np.eye(4).tolist()}
        )
        # Bypass ConfUSIus, which would migrate the frames onto the index.
        vd.save(legacy, path)

        with pytest.warns(UserWarning, match="legacy attrs\\['affines'\\]"):
            loaded = load(path)

        assert loaded.vd.affines == {}

    def test_zarr_backend_indexing_can_be_requested(self, single_var_zarr):
        """Explicit chunks=None opts into backend indexing instead of Dask."""
        with load(single_var_zarr, chunks=None) as result:
            assert not isinstance(result.data, dask_array.Array)
            npt.assert_array_equal(result, np.zeros((4, 3, 2)))

    def test_zarr_selects_only_variable(self, single_var_zarr):
        """variable=None returns the only variable as a DataArray."""
        result = load(single_var_zarr)
        assert isinstance(result, xr.DataArray)
        assert result.name == "iq"

    def test_zarr_multiple_variables_load_first_with_deprecation(self, multi_var_zarr):
        """Omitting variable= loads the first variable, warning until 0.12.0."""
        with pytest.warns(FutureWarning, match="0.12.0"):
            result = load(multi_var_zarr)
        first = str(next(iter(xr.open_zarr(multi_var_zarr).data_vars)))
        xr.testing.assert_identical(result, load(multi_var_zarr, variable=first))

    def test_zarr_named_variable(self, multi_var_zarr):
        """variable='iq' returns the iq DataArray."""
        result = load(multi_var_zarr, variable="iq")
        assert isinstance(result, xr.DataArray)
        assert result.name == "iq"

    def test_zarr_rejects_store_without_voxel_to_world(self, tmp_path):
        """A Zarr store not written by save() (no attrs['voxel_to_world']) is rejected."""
        path = tmp_path / "foreign.zarr"
        xr.Dataset({"data": xr.DataArray(np.zeros((4, 3)))}).to_zarr(path)

        with pytest.raises(ValueError, match="Missing attrs.*voxel_to_world"):
            load(path)


def test_voxeldata_store_restores_confusius_atlas_colors(tmp_path):
    """VoxelData-authored stores receive ConfUSIus-specific color restoration."""
    data = create_voxeldata(
        np.array([[[0, 1], [2, 1]]], dtype=np.int32),
        dims=("k", "j", "i"),
        spacing=(1.0, 1.0, 1.0),
        attrs={"rgb_lookup": {1: [255, 0, 0], 2: [0, 255, 0]}},
    )
    path = tmp_path / "annotation.zarr"
    vd.save(data, path)
    with load(path) as actual:
        npt.assert_array_equal(actual, data)
        cmap, norm = actual.attrs["cmap"], actual.attrs["norm"]
        npt.assert_allclose(cmap(norm(1)), [1, 0, 0, 1])
        npt.assert_allclose(cmap(norm(2)), [0, 1, 0, 1])


class TestLoadRestoresAtlasCmapAndNorm:
    """cmap/norm are rebuilt from rgb_lookup when missing after a round-trip."""

    RGB_LOOKUP: ClassVar[dict[int, list[int]]] = {1: [255, 0, 0], 2: [0, 255, 0]}

    @pytest.fixture
    def atlas_like_zarr(self, tmp_path):
        """Zarr store mimicking an Atlas annotation: rgb_lookup present, no cmap/norm."""
        da = create_voxeldata(
            np.array([[[0, 1], [2, 1]]], dtype=np.int32),
            dims=("k", "j", "i"),
            spacing=(1.0, 1.0, 1.0),
            name="annotation",
            attrs={"rgb_lookup": self.RGB_LOOKUP},
        )
        path = tmp_path / "annotation.zarr"
        save(da, path)
        return path

    def test_rebuilds_cmap_and_norm_from_rgb_lookup(self, atlas_like_zarr):
        """cmap/norm reproduce the exact rgb_lookup colors, not just the right types."""
        result = load(atlas_like_zarr)

        cmap = result.attrs["cmap"]
        norm = result.attrs["norm"]
        for label_id, expected_rgb in self.RGB_LOOKUP.items():
            expected_rgba = tuple(c / 255 for c in expected_rgb) + (1.0,)
            npt.assert_allclose(cmap(norm(label_id)), expected_rgba)

    def test_does_not_override_existing_cmap_and_norm(self, tmp_path):
        """Existing cmap/norm attrs are left untouched."""
        mock_da = MagicMock(spec=xr.DataArray)
        mock_da.attrs = {
            "rgb_lookup": {1: [255, 0, 0]},
            "cmap": "sentinel_cmap",
            "norm": "sentinel_norm",
        }
        path = tmp_path / "data.nii.gz"
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da):
            result = load(path)

        assert result.attrs["cmap"] == "sentinel_cmap"
        assert result.attrs["norm"] == "sentinel_norm"

    def test_no_rgb_lookup_leaves_attrs_untouched(self, tmp_path):
        """DataArrays without rgb_lookup are returned unmodified."""
        mock_da = MagicMock(spec=xr.DataArray)
        mock_da.attrs = {"task_name": "test"}
        path = tmp_path / "data.nii.gz"
        with patch("confusius.io.nifti.load_nifti", return_value=mock_da):
            result = load(path)

        assert result.attrs == {"task_name": "test"}


@pytest.mark.parametrize("order", [("time", "pose"), ("pose", "time")])
def test_multipose_zarr_preserves_acquisition_order(tmp_path, order):
    values = np.arange(6).reshape(2, 3, 1, 1, 1)
    data = create_voxeldata(
        values,
        dims=("pose", "time", "k", "j", "i"),
        dt=1,
        t0=[0, 0.2],
        voxel_to_world=np.stack([np.eye(4)] * 2),
        name="signal",
    )
    data = data.transpose(*order, ...)
    path = tmp_path / "multipose.zarr"
    save(data, path)
    with xr.open_zarr(path) as store, load(path) as result:
        assert store.signal.dims == result.dims == data.dims
        npt.assert_array_equal(result, data.values)
        npt.assert_allclose(
            result.time.transpose("time", "pose"), [[0, 0.2], [1, 1.2], [2, 2.2]]
        )


def test_pose_first_zarr_preserves_time_first_slice_timestamps(tmp_path):
    data = create_voxeldata(
        np.arange(6).reshape(2, 3),
        dims=("pose", "time"),
        dt=1,
        voxel_to_world=np.stack([np.eye(4)] * 2),
    ).assign_coords(
        slice_time=xr.DataArray(
            [[0.0, 0.2], [1.0, 1.2], [2.0, 2.2]],
            dims=("time", "pose"),
            attrs={
                "units": "s",
                "volume_acquisition_reference": "start",
                "volume_acquisition_duration": 0.2,
            },
        )
    )
    path = tmp_path / "timed.zarr"
    save(data, path)
    with load(path) as loaded:
        assert loaded.dims == data.dims
        xr.testing.assert_identical(loaded.slice_time, data.slice_time)
