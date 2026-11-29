"""Unit tests for the ConfUSIus CLI entry point."""

from __future__ import annotations

from pathlib import Path

import pytest


class TestBuildParser:
    """The default parser accepts zero, one, or many positional paths."""

    def test_no_path(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args([])
        assert ns.path == []
        assert ns.lazy is False
        assert ns.video is None

    def test_one_path(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args(["fixed.nii"])
        assert ns.path == [Path("fixed.nii")]

    def test_two_paths(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args(["fixed.nii", "moving.nii"])
        assert ns.path == [Path("fixed.nii"), Path("moving.nii")]

    def test_three_paths_with_various_extensions(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args(["a.nii", "b.nii.gz", "c.scan"])
        assert ns.path == [Path("a.nii"), Path("b.nii.gz"), Path("c.scan")]

    def test_atlas_takes_one_name_and_template_several(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args(
            [
                "a.nii",
                "--atlas",
                "allen_mouse_25um",
                "--template",
                "brunner_grillet_2021",
                "pepe_mariani_2026",
            ]
        )
        assert ns.path == [Path("a.nii")]
        assert ns.atlas == "allen_mouse_25um"
        assert ns.template == ["brunner_grillet_2021", "pepe_mariani_2026"]

    def test_atlas_and_template_default_empty(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args([])
        assert ns.atlas is None
        assert ns.template == []

    def test_unknown_template_rejected(self, capsys) -> None:
        import pytest

        from confusius._cli import build_parser

        with pytest.raises(SystemExit):
            build_parser().parse_args(["--template", "Brunner 2021"])
        assert "brunner_grillet_2021" in capsys.readouterr().err

    def test_lazy_and_video(self) -> None:
        from confusius._cli import build_parser

        ns = build_parser().parse_args(["fixed.nii", "--lazy", "--video", "v.mp4"])
        assert ns.lazy is True
        assert ns.video == Path("v.mp4")

    def test_version_flag(self, capsys) -> None:
        from importlib import metadata

        import pytest

        from confusius._cli import build_parser

        with pytest.raises(SystemExit) as exc:
            build_parser().parse_args(["--version"])
        assert exc.value.code == 0
        assert metadata.version("confusius") in capsys.readouterr().out


class TestDatasetsNamespace:
    """The `datasets` namespace parses `--list` and dispatches to `list_datasets`."""

    def test_list_flag_parsed(self) -> None:
        from confusius._cli import build_datasets_parser

        ns = build_datasets_parser().parse_args(["--list"])
        assert ns.list is True

    def test_list_defaults_false(self) -> None:
        from confusius._cli import build_datasets_parser

        ns = build_datasets_parser().parse_args([])
        assert ns.list is False

    def test_run_datasets_list_calls_list_datasets(self, monkeypatch) -> None:
        import confusius.datasets
        from confusius._cli import build_datasets_parser, run_datasets

        called = False

        def fake_list_datasets() -> None:
            nonlocal called
            called = True

        monkeypatch.setattr(confusius.datasets, "list_datasets", fake_list_datasets)
        run_datasets(build_datasets_parser().parse_args(["--list"]))
        assert called

    def test_main_dispatches_to_datasets(self, monkeypatch) -> None:
        import confusius._cli as cli

        seen = {}

        def fake_run_datasets(args) -> None:
            seen["list"] = args.list

        monkeypatch.setattr("sys.argv", ["confusius", "datasets", "--list"])
        monkeypatch.setattr(cli, "run_datasets", fake_run_datasets)
        cli.main()
        assert seen == {"list": True}


class TestRun:
    """`run` opens each requested file as a layer named after the file."""

    def test_no_path_adds_nothing(self, make_napari_viewer) -> None:
        from confusius._cli import build_parser, run

        args = build_parser().parse_args([])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)
        assert len(viewer.layers) == 0

    def test_one_path_adds_one_layer(
        self, make_napari_viewer, scan_2d_path: Path
    ) -> None:
        from confusius._cli import build_parser, run

        args = build_parser().parse_args([str(scan_2d_path)])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)

        assert len(viewer.layers) == 1
        assert viewer.layers[scan_2d_path.name].name == scan_2d_path.name

    def test_multipose_path_adds_positioned_layers(
        self, make_napari_viewer, monkeypatch, sample_voxeldata_3dt_pose
    ) -> None:
        """The CLI opens every pose and preserves file-based naming and geometry."""
        import numpy.testing as npt

        from confusius._cli import build_parser, run

        monkeypatch.setattr("confusius.io.load", lambda path: sample_voxeldata_3dt_pose)
        viewer = make_napari_viewer()
        run(build_parser().parse_args(["multipose.scan"]), viewer=viewer)

        assert [layer.name for layer in viewer.layers] == [
            "multipose.scan [pose 0]",
            "multipose.scan [pose 1]",
        ]
        for p, layer in enumerate(viewer.layers):
            npt.assert_array_equal(layer.data, sample_voxeldata_3dt_pose.isel(pose=p))
            npt.assert_allclose(
                layer.translate, [10.0 + 0.25 * p, 1.0 + 0.4 * p, 2.0, 3.0]
            )

    def test_two_paths_adds_two_layers_in_order(
        self, make_napari_viewer, tmp_path: Path, scan_2d_path: Path
    ) -> None:
        from confusius._cli import build_parser, run

        # Make a second file via copy so the two paths have distinct basenames.
        second = tmp_path / "second.scan"
        second.write_bytes(scan_2d_path.read_bytes())

        args = build_parser().parse_args([str(scan_2d_path), str(second)])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)

        assert len(viewer.layers) == 2
        names = {layer.name for layer in viewer.layers}
        assert names == {scan_2d_path.name, second.name}
        # Returned order matches the input order.
        layer_names = [layer.name for layer in viewer.layers]
        assert layer_names.index(scan_2d_path.name) < layer_names.index(second.name)

    @pytest.mark.parametrize("with_scan", [True, False])
    def test_video_opens_video_viewer(
        self,
        make_napari_viewer,
        scan_2d_path: Path,
        tmp_path: Path,
        monkeypatch,
        with_scan: bool,
    ) -> None:
        import numpy as np

        import confusius._napari._video._video_panel as panel_module
        from confusius._cli import build_parser, run

        class _FakeVideo:
            number_of_frames = 10
            frame_rate = 30.0
            frame_shape = (8, 6, 3)
            dtype = np.uint8

            def __getitem__(self, idx):
                return np.zeros((8, 6, 3), np.uint8)

        video_path = tmp_path / "v.mp4"
        video_path.touch()
        monkeypatch.setattr(panel_module, "VideoReaderNP", lambda p, **kw: _FakeVideo())

        paths = [str(scan_2d_path)] if with_scan else []
        args = build_parser().parse_args([*paths, "--video", str(video_path)])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)

        panel = viewer.window.dock_widgets["ConfUSIus"]._video_panel
        try:
            assert len(viewer.layers) == len(paths)
            assert [layer.name for layer in panel._video_viewer.model.layers] == [
                "Video: v"
            ]
        finally:
            panel._video_viewer.close()

    def test_integer_nifti_opens_as_labels_layer(
        self, make_napari_viewer, integer_nifti_path: Path
    ) -> None:
        from napari.layers import Labels

        from confusius._cli import build_parser, run

        args = build_parser().parse_args([str(integer_nifti_path)])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)

        layer = viewer.layers[integer_nifti_path.name]
        assert isinstance(layer, Labels)

    def test_float_nifti_opens_as_image_layer(
        self, make_napari_viewer, float_nifti_path: Path
    ) -> None:
        from napari.layers import Image

        from confusius._cli import build_parser, run

        args = build_parser().parse_args([str(float_nifti_path)])
        viewer = make_napari_viewer()
        run(args, viewer=viewer)

        layer = viewer.layers[float_nifti_path.name]
        assert isinstance(layer, Image)


class TestRunAtlasAndTemplate:
    """`--atlas` / `--template` load through the Atlas tab in background workers."""

    @pytest.fixture
    def offline(self, monkeypatch, atlas_ds, sample_voxeldata_3d):
        monkeypatch.setattr(
            "confusius._napari._atlas._panel.is_brainglobe_atlas_cached",
            lambda name: True,
        )
        monkeypatch.setattr(
            "confusius._napari._atlas._panel.fetch_brainglobe_atlas",
            lambda name, **kwargs: atlas_ds,
        )
        monkeypatch.setattr(
            "confusius._napari._atlas._panel.is_template_cached", lambda name: True
        )
        monkeypatch.setattr(
            "confusius._napari._atlas._panel.fetch_template",
            lambda name, **kwargs: sample_voxeldata_3d,
        )

    def test_opens_with_atlas_and_template_loaded(
        self, qtbot, make_napari_viewer, offline
    ) -> None:
        from confusius._cli import build_parser, run

        args = build_parser().parse_args(
            ["--atlas", "allen_mouse_25um", "--template", "brunner_grillet_2021"]
        )
        viewer = make_napari_viewer()
        run(args, viewer=viewer)
        qtbot.waitUntil(lambda: len(viewer.layers) == 4, timeout=10_000)

        names = {layer.name for layer in viewer.layers}
        assert names == {
            "allen_mouse_25um template",
            "allen_mouse_25um annotation",
            "allen_mouse_25um hemispheres",
            "brunner_grillet_2021",
        }
