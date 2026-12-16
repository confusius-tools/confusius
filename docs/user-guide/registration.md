---
icon: lucide/images
---

# Registration

!!! info "Coming soon"
    This page is currently under construction. The `registration` module provides tools
    for motion correction and spatial alignment:

    **Motion correction:**
    
    - [`register_volumewise`][confusius.registration.register_volumewise]: Register each frame in a 4D series to a reference volume.
    - [`extract_motion_parameters`][confusius.registration.extract_motion_parameters]: Extract rigid-body motion parameters from transformation matrices.
    - [`compute_framewise_displacement`][confusius.registration.compute_framewise_displacement]: Compute frame-to-frame displacement from motion parameters.
    - [`create_motion_dataframe`][confusius.registration.create_motion_dataframe]: Create a DataFrame with motion parameters for visualization.

    **Volume registration:**
    
    - [`register_volume`][confusius.registration.register_volume]: Register a 3D volume to a reference using rigid, affine, or deformable transforms.
    - [`resample_volume`][confusius.registration.resample_volume]: Resample a volume onto a target grid (sizes, spacing, origin, direction).
    - [`resample_like`][confusius.registration.resample_like]: Resample a volume onto the grid of a reference.
    - [`initialize_single_slice_rigid_transform`][confusius.registration.initialize_single_slice_rigid_transform]: Build a rigid initializer for single-slice volumes.

    **Affine utilities:**
    
    - [`compose_affine`][confusius.registration.compose_affine]: Compose multiple affine transformations into one.
    - [`decompose_affine`][confusius.registration.decompose_affine]: Decompose an affine matrix into translation, rotation, and scaling components.

    **Displacement fields:**

    - [`invert_displacement_field`][confusius.registration.invert_displacement_field]: Invert a dense displacement field.
    - [`sample_displacement_field`][confusius.registration.sample_displacement_field] / [`sample_displacement_field_like`][confusius.registration.sample_displacement_field_like]: Sample a registration transform as a displacement field on an explicit grid, or on the grid of a reference.

    Moving, fixed, and transform arrays must use the same
    [world units](voxeldata.md#world-units): convert one with
    `.vd.convert_world_units()` first. B-spline transforms keep their affine
    initialization in `.vd.transforms["bspline_initialization"]`.

    Please refer to the [API Reference](../api/registration.md)
    for more information.
