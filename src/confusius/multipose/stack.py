"""Assembling single-pose VoxelData arrays into one pose-dependent DataArray."""

from collections.abc import Hashable, Sequence

import numpy as np
import xarray as xr
from voxeldata.geometry import (
    attach_voxel_to_world_index,
    get_voxel_to_world_affine,
    get_voxel_to_world_units,
)

from confusius._dims import CORE_DIMS, POSE_DIM, TIME_DIM
from confusius.validation import canonicalize_voxeldata, validate_voxeldata


def stack_poses(
    poses: Sequence[xr.DataArray],
    pose: Sequence[Hashable] | None = None,
) -> xr.DataArray:
    """Stack independently loaded single-pose VoxelData arrays into one pose-dependent array.

    Unlike a direct [`xr.concat(..., dim="pose")`][xarray.concat] call on
    single-pose inputs, this function preserves each input's voxel-to-world affine
    in a pose-dependent `VoxelToWorldIndex`. The output's world coordinates
    (`z`/`y`/`x`) therefore reflect each probe position, with pose labels and
    affines kept in input order.

    Parameters
    ----------
    poses : sequence[xarray.DataArray]
        VoxelData arrays to stack, one per pose, in pose order. Each
        must have no existing `pose` dimension (see the `allow_pose` parameter of
        [validate_voxeldata][confusius.validation.validate_voxeldata]).
        Voxel dimensions, shape, voxel-space (`k`/`j`/`i`) coordinate values, and any
        non-core dimensions must otherwise agree across poses, exactly as required to
        merge non-concatenated variables in any `xr.concat` call. All poses must
        use the same world units and carry the same space transforms.
    pose : sequence[hashable], optional
        Unique labels, one per entry of `poses`, in any order and of any hashable
        type. If not provided, defaults to `0, 1, ..., len(poses) - 1`. Saving
        poses as NIfTI chunks requires non-negative integers.

    Returns
    -------
    xarray.DataArray
        Stacked DataArray with a new `pose` dimension and pose-dependent
        voxel-to-world geometry (an `(npose, 4, 4)` affine stack, one affine per
        input). A space transform that is identical across poses stays a shared
        `(4, 4)` matrix; otherwise it becomes an `(npose, 4, 4)` stack. If a `time`
        dimension is present and every pose shares identical
        `time` values, `time` stays an ordinary 1D dimension coordinate. If per-pose
        `time` values differ (poses acquired sequentially rather than
        simultaneously), `time` instead becomes a genuine `(time, pose)`-shaped
        coordinate holding each pose's own real timestamp directly -- there is no
        single answer for "the" time of a `(pose, k, j, i)` voxel any more than
        there is a single answer for its `z`/`y`/`x` position, so `time` requires a
        scalar `pose` selection first, exactly like world coordinates already do.
        A 2D `time` is not itself an index (xarray dimension coordinates must be
        1D), so `.sel(time=...)` is unavailable until a pose is selected; after
        that, `.set_xindex("time")` promotes the resulting 1D `time` back into a
        real, selectable index.

    Raises
    ------
    ValueError
        If `poses` is empty, if `pose` does not have one unique, finite label per
        entry of `poses`, if any pose already has a `pose` dimension, if poses
        have mismatched `time` lengths, if they use different world units, or if
        they do not carry the same space transforms.
    xarray.AlignmentError
        If voxel coordinates or non-core dimensions differ across poses.
    """
    if not poses:
        raise ValueError("poses must contain at least one DataArray.")
    if pose is not None and len(pose) != len(poses):
        raise ValueError(
            f"pose must have one label per entry of poses; got {len(pose)} labels "
            f"for {len(poses)} poses."
        )

    poses = [canonicalize_voxeldata(p, allow_pose=False) for p in poses]
    pose_labels = list(range(len(poses))) if pose is None else list(pose)
    # Checked before stacking: duplicate or NaN labels otherwise fail later with
    # an unrelated index error.
    label_values = np.asarray(pose_labels)
    if len(set(pose_labels)) != len(pose_labels) or (
        label_values.dtype.kind == "f" and not np.all(np.isfinite(label_values))
    ):
        raise ValueError(f"pose labels must be unique and finite, got {pose_labels!r}.")
    # Checked before stacking: mixed units otherwise surface as an alignment error
    # on the world coordinates that does not mention units.
    world_units = [get_voxel_to_world_units(da) for da in poses]
    if len(set(world_units)) != 1:
        raise ValueError(
            f"All poses must use the same world units, got {world_units!r}. Convert "
            "them with .vd.convert_world_units() first."
        )
    has_time = TIME_DIM in poses[0].dims

    per_pose_time: np.ndarray | None = None
    time_attrs: dict[str, object] = {}
    if has_time:
        time_lengths = {da.sizes[TIME_DIM] for da in poses}
        if len(time_lengths) != 1:
            raise ValueError(
                f"All poses must have the same {TIME_DIM!r} length; got "
                f"{sorted(time_lengths)!r}."
            )
        time_values = np.stack(
            [np.asarray(da.coords[TIME_DIM].values) for da in poses], axis=1
        )  # (time, pose)
        if not np.all(time_values == time_values[:, [0]]):
            per_pose_time = time_values
            time_attrs = dict(poses[0].coords[TIME_DIM].attrs)

    promoted = []
    for da, label in zip(poses, pose_labels, strict=True):
        affine = get_voxel_to_world_affine(da)[np.newaxis]
        expanded = da.expand_dims({POSE_DIM: [label]})
        if per_pose_time is not None:
            expanded = expanded.drop_vars(TIME_DIM)
        promoted.append(
            attach_voxel_to_world_index(
                expanded,
                affine,
                units=get_voxel_to_world_units(da),
                geometry_dims=(POSE_DIM,),
            )
        )

    space_names = set(poses[0].vd.transforms)
    if any(set(value.vd.transforms) != space_names for value in poses[1:]):
        raise ValueError("All probe poses must carry the same space transforms.")
    transforms = {}
    for name in sorted(space_names):
        stack = np.stack([value.vd.transforms[name] for value in poses])
        transforms[name] = stack[0] if np.allclose(stack, stack[0]) else stack

    stacked = xr.concat(promoted, dim=POSE_DIM, join="exact")
    stacked = stacked.vd.set_voxel_to_world(
        stacked.vd.voxel_to_world,
        geometry_dims=stacked.vd.geometry_dims,
        transforms=transforms,
    )
    # expand_dims prepends "pose" at axis 0; restore canonical core dim order
    # (...extra, time, pose, k, j, i).
    extra_dims = [d for d in stacked.dims if d not in CORE_DIMS]
    ordered_core = [d for d in CORE_DIMS if d in stacked.dims]
    stacked = stacked.transpose(*extra_dims, *ordered_core)
    if per_pose_time is not None:
        stacked = stacked.assign_coords(
            {TIME_DIM: ((TIME_DIM, POSE_DIM), per_pose_time, time_attrs)}
        )
    validate_voxeldata(stacked)
    return stacked
