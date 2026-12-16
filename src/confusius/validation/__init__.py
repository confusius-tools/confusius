"""Data validation utilities for ConfUSIus.

These validators add fUSI acquisition checks, such as time metadata and one affine
per `pose`, on top of VoxelData's
[`validate_voxeldata`][voxeldata.validation.validate_voxeldata].
"""

from confusius.validation.atlas import validate_atlas
from confusius.validation.coordinates import validate_matching_coordinates
from confusius.validation.mask import (
    canonicalize_labels,
    canonicalize_mask,
    validate_labels,
    validate_mask,
)
from confusius.validation.registration import (
    validate_bspline,
    validate_displacement_field,
)
from confusius.validation.time_series import (
    ensure_time_aligned,
    validate_time_series,
)
from confusius.validation.units import validate_matching_spatial_units
from confusius.validation.voxeldata import (
    canonicalize_voxeldata,
    validate_voxeldata,
)

# Deprecated, so kept out of `__all__` and the API docs; removed in 0.12.0.
from confusius.validation.voxeldata import ensure_voxeldata as ensure_voxeldata

__all__ = [
    "canonicalize_labels",
    "canonicalize_mask",
    "canonicalize_voxeldata",
    "ensure_time_aligned",
    "validate_atlas",
    "validate_bspline",
    "validate_displacement_field",
    "validate_labels",
    "validate_mask",
    "validate_matching_coordinates",
    "validate_matching_spatial_units",
    "validate_time_series",
    "validate_voxeldata",
]
