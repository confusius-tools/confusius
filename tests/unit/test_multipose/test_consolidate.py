"""Unit tests for confusius.multipose module."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import xarray as xr
from voxeldata.geometry import get_voxel_to_world_affine

from confusius.io.scan import load_scan
from confusius.multipose import consolidate_poses
from confusius.xarray import create_voxeldata

_NPOSE = 3
_SIZE_Y = 1
_T = 5


def _make_rotated_sweep(
    npose: int = 3, n_k: int = 2
) -> tuple[xr.DataArray, npt.NDArray[np.float64]]:
    """Build a pose stack whose voxel axes are rotated 30 degrees about world x.

    Poses step along the rotated `k` column by `n_k` voxels, so they tile without
    gaps in ascending order.

    Returns
    -------
    da : xarray.DataArray
        `(pose, k, j, i)` VoxelData with a pose-dependent primary geometry.
    linear : (3, 3) numpy.ndarray
        Shared linear block (rotation @ spacing) of every pose's affine.
    """
    theta = np.deg2rad(30)
    rotation = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    linear = rotation @ np.diag([0.4, 0.1, 0.1])
    affines = np.zeros((npose, 4, 4))
    for grid in range(npose):
        affines[grid, :3, :3] = linear
        affines[grid, :3, 3] = [1.0, 2.0, 3.0] + grid * n_k * linear[:, 0]
        affines[grid, 3, 3] = 1.0
    da = create_voxeldata(
        np.random.default_rng(0).random((npose, n_k, 3, 4)),
        dims=("pose", "k", "j", "i"),
        pose=np.arange(npose),
        voxel_to_world=affines,
    )
    return da, linear


def _assert_world_positions_preserved(
    source: xr.DataArray, result: xr.DataArray
) -> None:
    """Check that every source voxel keeps its world position after consolidation.

    Source poses must already be sorted along the sweep and tile without gaps, so
    the consolidated sweep index is `pose * n_sweep + sweep_index` and the source
    world coordinates reshape directly onto the result's voxel grid.
    """
    for world_dim in ("z", "y", "x"):
        expected = source.coords[world_dim].values.reshape(
            result.coords[world_dim].shape
        )
        np.testing.assert_allclose(
            result.coords[world_dim].values, expected, atol=1e-12
        )


# ---------------------------------------------------------------------------
# Tests: consolidate_poses
# ---------------------------------------------------------------------------


class TestConsolidatePoses:
    """Tests for consolidate_poses."""

    @pytest.mark.parametrize("fixture_name", ["scan_3d", "scan_4d"])
    def test_scan_preserves_world_positions(
        self, fixture_name: str, request: pytest.FixtureRequest
    ) -> None:
        """Every SCAN voxel keeps its lab-space world position after consolidation."""
        da = request.getfixturevalue(fixture_name)
        result = consolidate_poses(da)
        assert get_voxel_to_world_affine(result).shape == (4, 4)
        _assert_world_positions_preserved(da, result)

    @pytest.mark.parametrize(
        "selection",
        [
            {"i": slice(None, None, -1)},
            {"j": slice(None, None, 2)},
            {"j": slice(1, 3)},
        ],
        ids=["flipped", "strided", "cropped"],
    )
    def test_non_swept_voxel_labels_keep_world_positions(
        self, selection: dict[str, slice]
    ) -> None:
        """Flipped, strided, or cropped non-swept axes keep their world positions.

        The affine acts on voxel labels, so the consolidated array must keep the
        non-swept labels rather than renumber them from zero.
        """
        affines = np.stack([np.diag([0.4, 0.1, 0.2, 1.0])] * 3)
        affines[:, 0, 3] = [0.0, 0.4, 0.8]
        data = create_voxeldata(
            np.arange(3 * 4 * 5, dtype=float).reshape(3, 1, 4, 5),
            dims=("pose", "k", "j", "i"),
            voxel_to_world=affines,
        ).isel(selection)

        result = consolidate_poses(data)

        # Each pose holds one slice, so pose p becomes slice k=p.
        for world in ("z", "y", "x"):
            np.testing.assert_allclose(
                result[world].values, data[world].isel(k=0).values, atol=1e-12
            )
        np.testing.assert_array_equal(result.values, data.isel(k=0).values)

    def test_result_keeps_input_name(self) -> None:
        """The consolidated array is named after its input."""
        affines = np.stack([np.diag([0.4, 0.1, 0.1, 1.0])] * 3)
        affines[:, 0, 3] = [0.0, 0.4, 0.8]
        data = create_voxeldata(
            np.zeros((3, 1, 2, 2)),
            dims=("pose", "k", "j", "i"),
            voxel_to_world=affines,
            name="power_doppler",
        )

        assert consolidate_poses(data).name == "power_doppler"

    def test_rotated_geometry_preserves_world_positions(self) -> None:
        """Rotated per-pose geometry survives consolidation in the output affine.

        The output voxel-to-world affine must carry the input's rotation, not just
        per-axis spacings: with a rotated frame, every voxel would otherwise land at
        a wrong world position.
        """
        da, linear = _make_rotated_sweep()

        result = consolidate_poses(da)

        np.testing.assert_allclose(
            get_voxel_to_world_affine(result)[:3, :3], linear, atol=1e-12
        )
        _assert_world_positions_preserved(da, result)

    def test_constant_per_grid_frame_collapses_to_shared_frame(self) -> None:
        """An identical world frame on every grid remains valid after merging."""
        da, _ = _make_rotated_sweep()
        frame = np.eye(4)
        frame[:3, 3] = [5.0, -2.0, 1.0]
        frames = np.broadcast_to(frame, (da.sizes["pose"], 4, 4)).copy()
        da = da.vd.set_affine("world_to_shared", frames)

        result = consolidate_poses(da)

        np.testing.assert_array_equal(result.vd.affines["world_to_shared"], frame)

    def test_scan_affines_pass_through(self, scan_3d: xr.DataArray) -> None:
        """Consolidation keeps the single (4, 4) SCAN affines unchanged.

        `world_to_lab` and `world_to_probe` are not per-pose stacks, so they are not
        re-linked to the consolidated primary geometry.
        """
        result = consolidate_poses(scan_3d)
        assert set(result.vd.affines) == {"world_to_lab", "world_to_probe"}
        for key, value in scan_3d.vd.affines.items():
            np.testing.assert_array_equal(result.vd.affines[key], value)

    def test_4dscan_updates_time_coord_from_pose_timing(
        self, scan_4d: xr.DataArray
    ) -> None:
        """4Dscan consolidation derives whole-volume timings from pose timings."""
        result = consolidate_poses(scan_4d)

        np.testing.assert_allclose(
            result.coords["time"].values, [0.3, 0.6, 0.9, 1.2, 1.5]
        )
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "end"
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.3)

    def test_consolidates_plain_1d_time_shared_across_poses(self) -> None:
        """A plain 1D `time` coordinate (identical across poses) consolidates as-is.

        Pose-dependent primary geometry doesn't require a pose-dependent `time`
        coordinate too (see stack_poses's "shared time stays 1D" behavior) -- when
        every pose shares the same timestamps, `time` stays a plain 1D coordinate,
        and consolidation must use it directly rather than the (time, pose) path.
        """
        npose = 3
        n_sweep = 2
        intra_step = 0.2
        inter_step = n_sweep * intra_step
        time_values = np.arange(4) * 0.5
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for p in range(npose):
            affines[p, 0, 3] = p * inter_step

        data = np.random.default_rng(5).random((4, npose, n_sweep, 4, 3))
        da = create_voxeldata(
            data,
            dims=["time", "pose", "k", "j", "i"],
            time=xr.DataArray(
                time_values,
                dims=["time"],
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "start",
                    "volume_acquisition_duration": 0.5,
                },
            ),
            pose=np.arange(npose),
            voxel_to_world=affines @ np.diag([intra_step, intra_step, intra_step, 1.0]),
        )

        result = consolidate_poses(da)

        np.testing.assert_array_equal(result.coords["time"].values, time_values)
        assert "slice_time" not in result.coords

    def test_4dscan_slice_time_values(self, scan_4d: xr.DataArray) -> None:
        """4Dscan consolidation keeps absolute per-slice timestamps on (time, k)."""
        result = consolidate_poses(scan_4d)
        assert result.dims == ("time", "k", "j", "i")
        assert "pose" not in result.dims
        assert "slice_time" in result.coords
        assert result.coords["slice_time"].dims == ("time", "k")
        assert result.coords["slice_time"].shape == (_T, _NPOSE * _SIZE_Y)
        assert result.coords["slice_time"].attrs.get("units") == "s"
        orig_pt = scan_4d.coords["time"].values  # (T, npose)
        # Recover which original pose each consolidated z-slice came from, reading
        # exact per-(pose, k) world positions directly from scan_4d's own
        # (already lab-space) world coordinates -- (pose, k, j, i)-shaped since
        # scan_4d's primary geometry is itself pose-dependent.
        lab_pos_flat = np.stack(
            [
                scan_4d.coords[name].isel(j=0, i=0).values.reshape(-1)
                for name in ("z", "y", "x")
            ],
            axis=-1,
        )
        centered = lab_pos_flat - lab_pos_flat.mean(axis=0)
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        sweep_axis = vt[0]
        if sweep_axis[np.argmax(np.abs(sweep_axis))] < 0:
            sweep_axis = -sweep_axis
        proj = lab_pos_flat @ sweep_axis
        sorted_flat = np.argsort(proj)
        pose_idx = sorted_flat // _SIZE_Y
        expected = orig_pt[:, pose_idx]
        np.testing.assert_array_equal(result.coords["slice_time"].values, expected)

    def test_4dscan_updates_volume_timing_when_pose_duration_is_known(
        self, scan_4d: xr.DataArray
    ) -> None:
        """Known per-pose duration lets consolidation derive full-volume timing."""
        scan_4d = scan_4d.drop_vars("time").assign_coords(
            time=xr.DataArray(
                [
                    [0.4, 1.0, 1.6],
                    [2.2, 2.8, 3.4],
                    [4.0, 4.6, 5.2],
                    [5.8, 6.4, 7.0],
                    [7.6, 8.2, 8.8],
                ],
                dims=("time", "pose"),
                attrs={
                    "units": "s",
                    "volume_acquisition_reference": "end",
                    "volume_acquisition_duration": 0.4,
                },
            ),
        )

        result = consolidate_poses(scan_4d)

        np.testing.assert_allclose(
            result.coords["time"].values, [1.6, 3.4, 5.2, 7.0, 8.8]
        )
        assert result.coords["time"].attrs["volume_acquisition_reference"] == "end"
        assert result.coords["time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(1.6)
        assert (
            result.coords["slice_time"].attrs["volume_acquisition_reference"] == "end"
        )
        assert result.coords["slice_time"].attrs[
            "volume_acquisition_duration"
        ] == pytest.approx(0.4)

    def test_3dscan_no_slice_time(self, scan_3d: xr.DataArray) -> None:
        """3Dscan consolidation produces no slice_time coordinate."""
        result = consolidate_poses(scan_3d)
        assert "slice_time" not in result.coords

    def test_world_to_brain_consolidated_with_bps(
        self, scan_3d_path: Path, bps_path: Path
    ) -> None:
        """Consolidating a 3Dscan loaded with BPS preserves world_to_brain unchanged.

        World coordinates are already lab space, so world_to_brain is a single
        (4, 4) affine independent of pose (see `_add_world_to_brain`); it does not
        match the (npose, 4, 4) main per-pose stack shape, so
        `_consolidate_linked_affines` passes it through unchanged rather than
        treating it as a per-pose-linked affine.
        """
        da = load_scan(scan_3d_path, bps_path=bps_path)
        world_to_brain = da.vd.affines["world_to_brain"]
        assert np.asarray(world_to_brain).shape == (4, 4)

        result = consolidate_poses(da)

        np.testing.assert_allclose(
            result.vd.affines["world_to_brain"], world_to_brain, rtol=1e-10
        )

    def test_unlinked_extra_per_pose_affine_raises(self, scan_3d: xr.DataArray) -> None:
        """An extra per-pose affine that is not a constant left-link of the main
        affine must raise `ValueError` rather than silently producing a wrong
        consolidated affine.
        """
        ptl = get_voxel_to_world_affine(scan_3d)
        # Perturb pose 1 only: link derived from pose 0 is identity, so the chain
        # `link @ probe_to_lab` cannot reproduce the perturbed pose.
        unlinked = ptl.copy()
        unlinked[1, :3, 3] += np.array([0.5, 0.0, 0.0])
        scan_3d.vd.set_affine("world_to_unlinked", unlinked, inplace=True)

        with pytest.raises(
            ValueError, match="Cannot consolidate pose-dependent named affine"
        ):
            consolidate_poses(scan_3d)

    def test_static_affine_passed_through(self, scan_3d: xr.DataArray) -> None:
        """A static `(4, 4)` affine is carried through consolidation unchanged."""
        static = np.eye(4, dtype=np.float64)
        static[:3, 3] = [1.0, 2.0, 3.0]
        scan_3d.vd.set_affine("world_to_static", static, inplace=True)

        result = consolidate_poses(scan_3d)

        assert "world_to_static" in result.vd.affines
        np.testing.assert_array_equal(result.vd.affines["world_to_static"], static)

    def test_no_pose_dim_raises(self, scan_2d: xr.DataArray) -> None:
        """consolidate_poses raises ValueError when there is no pose dimension."""
        with pytest.raises(ValueError, match="no 'pose' dimension"):
            consolidate_poses(scan_2d)

    def test_pose_sharing_one_affine_is_rejected(self, scan_3d: xr.DataArray) -> None:
        """A `pose` dimension without per-pose geometry is not a ConfUSIus pose."""
        # Reduce the geometry to a single affine, then reinstate a plain
        # (non-geometry) `pose` dimension.
        da = scan_3d.isel(pose=0).expand_dims(pose=[0])

        with pytest.raises(ValueError, match="Every pose must carry its own affine"):
            consolidate_poses(da)

    def test_geometry_depending_on_another_dimension_raises(self):
        """A sweep is only defined when geometry depends on `pose` alone."""
        affines = np.broadcast_to(np.eye(4), (2, 2, 4, 4)).copy()
        affines[:, 1, 0, 3] = 1
        data = create_voxeldata(
            np.zeros((2, 2, 1, 2, 2)),
            dims=("view", "pose", "k", "j", "i"),
            voxel_to_world=affines,
            geometry_dims=("view", "pose"),
        )
        with pytest.raises(ValueError, match="depends on 'pose' alone"):
            consolidate_poses(data)

    def test_irregular_positions_raises(self, scan_3d_irregular_path: Path) -> None:
        """consolidate_poses raises ValueError when positions are not regularly spaced."""
        da = load_scan(scan_3d_irregular_path)
        with pytest.raises(ValueError, match="not regularly spaced"):
            consolidate_poses(da)

    def test_small_step_jitter_within_default_tolerance(self) -> None:
        """A few micrometers of jitter on a 100 um step passes the default tolerance.

        A pure 1% relative tolerance would only allow ~1 um of jitter on a 100 um
        step -- tighter than real stepper-motor-driven stage repeatability (see
        #363). The default `atol` (5 um) should dominate here and absorb it.
        """
        npose = 3
        # A single k voxel per pose isolates pose-to-pose spacing from intra-pose
        # voxel spacing, so only the pose step jitter under test affects regularity.
        data = np.random.default_rng(17).random((npose, 1, 4, 3))
        nominal_step = 0.1  # mm, i.e. a typical 100 um fUSI pose step.
        jitters = [0.0, 0.003, -0.001]  # mm, a few um of positioning jitter.
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, 3][0] = i * nominal_step + jitters[i]

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        result = consolidate_poses(da)
        assert result.sizes["k"] == npose

    def test_gross_irregularity_still_raises_with_default_tolerance(self) -> None:
        """Spacing deviations well beyond real stage jitter still raise ValueError."""
        npose = 3
        data = np.random.default_rng(19).random((npose, 1, 4, 3))
        # Steps of 0.1 mm and 0.25 mm: a 0.15 mm deviation, far beyond any
        # realistic stage jitter at this step size.
        positions = [0.0, 0.1, 0.35]
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, 3][0] = positions[i]

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        with pytest.raises(ValueError, match="not regularly spaced"):
            consolidate_poses(da)

    def test_non_1d_sweep_warns(self, scan_3d_2d_sweep_path: Path) -> None:
        """consolidate_poses warns when the sweep has a significant secondary component.

        The 2D sweep fixture also produces irregular spacings after projection onto the
        diagonal axis, so a ValueError follows the warning. Both are expected here,
        regardless of which voxel axis auto-detection picks (equally aligned with `k`
        and `i` here): a sweep that steps along two voxel axes at once can never form
        a regular grid along either single one.
        """
        da = load_scan(scan_3d_2d_sweep_path)
        with (
            pytest.warns(UserWarning, match="not purely 1D"),
            pytest.raises(ValueError, match="not regularly spaced"),
        ):
            consolidate_poses(da)

    def test_varying_rotation_raises(self, scan_3d_varying_rotation_path: Path) -> None:
        """consolidate_poses raises ValueError when rotation varies across poses."""
        da = load_scan(scan_3d_varying_rotation_path)
        with pytest.raises(ValueError, match="not constant across poses"):
            consolidate_poses(da)

    def test_secondary_affine_rebase_before_consolidate(self) -> None:
        """Consolidating around a secondary affine requires rebasing onto it first.

        consolidate_poses always reads positions from primary (index-based)
        geometry. To consolidate around a different, secondary named affine
        linked in attrs["affines"] (e.g. "world_to_brain" alongside a primary
        "probe_to_lab"-equivalent index) rather than the current primary,
        `.vd.apply(<key>)` rebases the primary index onto it first,
        giving the same consolidated result as data whose primary geometry was
        that affine from the start.
        """
        npose = 3
        n_sweep = 2
        intra_step = 0.2
        inter_step = n_sweep * intra_step  # poses tile without gaps
        data = np.random.default_rng(3).random((npose, n_sweep, 4, 3))
        spacing_diag = np.diag([intra_step, intra_step, intra_step, 1.0])
        translations = np.stack([np.eye(4) for _ in range(npose)])
        for p in range(npose):
            translations[p, 0, 3] = p * inter_step  # along k, auto-detected

        da_primary = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=translations @ spacing_diag,
        )
        # Primary geometry here is trivially pose-dependent (identical spacing per
        # grid, no translation): the real per-pose translation lives only in the
        # secondary "my_affine" entry.
        da_secondary = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=np.stack([spacing_diag] * npose),
            affines={"my_affine": translations},
            attrs={},
        )

        result_primary = consolidate_poses(da_primary)
        result_rebased = consolidate_poses(da_secondary.vd.apply("my_affine"))
        np.testing.assert_array_equal(result_primary.values, result_rebased.values)
        # The applied key stays as identity: the consolidated world frame still is
        # the "my_affine" space.
        np.testing.assert_array_equal(result_rebased.vd.affines["my_affine"], np.eye(4))
        np.testing.assert_array_equal(
            result_primary.coords["k"].values, result_rebased.coords["k"].values
        )

    @pytest.mark.parametrize(
        ("sweep_dim", "sweep_unit"),
        [("k", "um"), ("j", "mm"), ("i", "m")],
    )
    def test_consolidates_all_sweep_dims(self, sweep_dim: str, sweep_unit: str) -> None:
        """consolidate_poses auto-detects and merges poses for any sweep dimension.

        This test constructs a DataArray whose affine translates along the requested
        sweep column (so auto-detection should pick it up unprompted) and verifies
        that:

        - the output dims are `(sweep_dim, <other1>, <other2>)` with no `pose`;
        - the consolidated coordinate is the expected regular grid with propagated units;
        - each consolidated slice contains exactly the data values from the correct
          `(pose, sweep_dim)` combination.
        """
        npose = 3
        sizes = {"k": 2, "j": 4, "i": 3}
        intra_step = 0.2  # mm voxel pitch

        _SWEEP_DIM_TO_COL = {"k": 0, "j": 1, "i": 2}
        sweep_col = _SWEEP_DIM_TO_COL[sweep_dim]
        n_sweep = sizes[sweep_dim]
        inter_step = n_sweep * intra_step  # poses tile without gaps

        rng = np.random.default_rng(7)
        data = rng.random((npose, sizes["k"], sizes["j"], sizes["i"]))

        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, 3][sweep_col] = i * inter_step
        spacing_diag = np.diag([intra_step, intra_step, intra_step, 1.0])

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines @ spacing_diag,
        ).vd.set_world_units(sweep_unit)

        result = consolidate_poses(da)

        other_dims = [d for d in ["k", "j", "i"] if d != sweep_dim]
        assert result.dims == ("k", "j", "i")
        assert "pose" not in result.dims
        assert result.sizes[sweep_dim] == npose * n_sweep
        world_sweep_dim = {"k": "z", "j": "y", "i": "x"}[sweep_dim]
        # The world coordinate is (k, j, i)-shaped (backed by a single joint
        # VoxelToWorldIndex), but only genuinely varies along sweep_dim for
        # axis-aligned geometry; reduce the other voxel dims to compare.
        sweep_coord = result.coords[world_sweep_dim].isel(dict.fromkeys(other_dims, 0))
        np.testing.assert_allclose(
            sweep_coord.values,
            np.arange(npose * n_sweep) * intra_step,
        )
        assert result.coords[world_sweep_dim].attrs.get("units") == sweep_unit

        # Verify data values: for each pose p and local sweep index si, the
        # consolidated flat index is p*n_sweep + si (poses are sorted ascending).
        for p in range(npose):
            for si in range(n_sweep):
                flat_idx = p * n_sweep + si
                # Expected slice: fix pose and sweep dim, free other dims.
                dim_order = ["k", "j", "i"]
                idx_dict: dict[str, int | slice] = {d: slice(None) for d in dim_order}
                idx_dict[sweep_dim] = si
                idx_tuple = (p,) + tuple(idx_dict[d] for d in dim_order)
                expected = data[idx_tuple]
                np.testing.assert_array_equal(
                    result.isel({sweep_dim: flat_idx}).values, expected
                )

    def test_non_pose_dependent_primary_geometry_raises(self) -> None:
        """consolidate_poses raises ValueError when primary geometry isn't pose-dependent.

        A `pose` dimension alone isn't enough; the primary `voxel_to_world` affine
        must itself be a per-pose stack (not shared identically across poses).
        """
        npose = 3
        data = np.random.default_rng(11).random((npose, 2, 4, 3))
        # A per-pose stack can still describe coincident grids.
        affine = np.diag([0.2, 0.2, 0.2, 1.0])
        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=np.broadcast_to(affine, (npose, 4, 4)).copy(),
        )

        with pytest.raises(ValueError, match="poses have identical world positions"):
            consolidate_poses(da)

    def test_single_pose_raises(self) -> None:
        """consolidate_poses raises ValueError when there is only one pose.

        The swept voxel dimension is detected from the per-pose translation's
        dominant direction, which requires at least two poses to define.
        """
        data = np.random.default_rng(3).random((1, 2, 4, 3))
        affine = np.eye(4)[np.newaxis, ...]

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(1),
            voxel_to_world=affine,
        )

        with pytest.raises(
            ValueError, match="Cannot detect the swept voxel dimension from a single"
        ):
            consolidate_poses(da)

    def test_identical_pose_positions_raises(self) -> None:
        """consolidate_poses raises ValueError when poses share the same world
        position, so no sweep direction can be inferred.
        """
        npose = 3
        data = np.random.default_rng(5).random((npose, 2, 4, 3))
        # Every pose uses the exact same affine, including translation.
        affines = np.stack([np.eye(4) for _ in range(npose)])

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        with pytest.raises(
            ValueError,
            match="poses have identical world positions",
        ):
            consolidate_poses(da)

    def test_near_identical_pose_positions_raise(self) -> None:
        """Numerically identical pose translations are rejected as no sweep."""
        npose = 3
        data = np.random.default_rng(17).random((npose, 2, 4, 3))
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, 3][0] = i * 1e-14

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        with pytest.raises(ValueError, match="poses have identical world positions"):
            consolidate_poses(da)

    def test_degenerate_voxel_axis_raises(self) -> None:
        """consolidate_poses raises ValueError when the primary voxel-to-world
        geometry has a degenerate (effectively zero-length) voxel axis, since the
        swept voxel dimension can't be matched against that rotation column.
        """
        npose = 3
        data = np.random.default_rng(13).random((npose, 2, 4, 3))
        # A near-zero column for `k` makes the rotation block degenerate along one axis.
        linear = np.diag([1e-14, 0.2, 0.2])
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, :3] = linear
            affines[i, :3, 3][0] = i * 0.4

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines,
        )

        with pytest.raises(
            ValueError,
            match="degenerate \\(zero-length\\) voxel axis",
        ):
            consolidate_poses(da)

    def test_singleton_output_dim_derives_spacing_from_affine(self) -> None:
        """A non-swept output dim with a single voxel still gets its spacing from the
        input affine column norm.

        With only one voxel along an output spatial dimension, there is no pair of
        consecutive positions from which to infer spacing via `numpy.diff`. The affine
        is ground truth regardless of axis length, so the output voxel-to-world index
        construction must derive spacing from the affine column.
        """
        npose = 3
        intra_step = 0.2
        data = np.random.default_rng(7).random((npose, 2, 1, 3))
        affines = np.stack([np.eye(4) for _ in range(npose)])
        for i in range(npose):
            affines[i, :3, 3][0] = i * 2 * intra_step
        spacing_diag = np.diag([intra_step, intra_step, intra_step, 1.0])

        da = create_voxeldata(
            data,
            dims=["pose", "k", "j", "i"],
            pose=np.arange(npose),
            voxel_to_world=affines @ spacing_diag,
        )

        result = consolidate_poses(da)

        assert result.sizes["j"] == 1
        output_affine = get_voxel_to_world_affine(result)
        spacing_y = np.linalg.norm(output_affine[:3, 1])
        assert spacing_y == pytest.approx(intra_step)
