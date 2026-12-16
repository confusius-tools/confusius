"""Xarray extensions for fUSI data analysis.

Geometry (affines, space transforms, world units) lives on VoxelData's
[`.vd`][voxeldata.accessors.VoxelDataAccessor] accessor; `.fusi` adds fUSI analysis.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

__all__ = [
    "FUSIAccessor",
    "FUSIConnectivityAccessor",
    "FUSIIQAccessor",
    "FUSIPlotAccessor",
    "FUSIRegistrationAccessor",
    "FUSIScaleAccessor",
    "create_voxeldata",
    "db_scale",
    "log_scale",
    "power_scale",
]

from confusius.xarray.accessors import FUSIAccessor

_ATTR_TO_MODULE = {
    "create_voxeldata": "confusius.xarray.create",
    "FUSIConnectivityAccessor": "confusius.xarray.connectivity",
    "FUSIIQAccessor": "confusius.xarray.iq",
    "FUSIPlotAccessor": "confusius.xarray.plotting",
    "FUSIRegistrationAccessor": "confusius.xarray.registration",
    "FUSIScaleAccessor": "confusius.xarray.scale",
    "db_scale": "confusius.xarray.scale",
    "log_scale": "confusius.xarray.scale",
    "power_scale": "confusius.xarray.scale",
}

_DEPRECATED_VOXELDATA_FUNCTIONS = {
    "apply_flip": "apply_flip",
    "apply_rotation": "apply_rotation",
    "apply_translation": "apply_translation",
    "apply_zoom": "apply_zoom",
    "get_bounding_box": "get_bounding_box",
    "get_geometry_center": "get_geometry_center",
    "reindex_voxels": "reindex_voxels",
    "reindex_voxels_like": "reindex_voxels_like",
}
"""Former geometry functions, mapped to their `voxeldata.geometry` replacements."""

_DEPRECATED_WRAPPERS = ("apply_affine", "get_relative_affine")
"""Former geometry functions that still accept `world_to_` names; they warn when called."""


# SPEC-0001 recommends PEP 562-based lazy loading for public namespaces.
def __getattr__(name: str) -> Any:
    if name in _DEPRECATED_VOXELDATA_FUNCTIONS:
        from confusius._utils.deprecation import warn_deprecated

        new = _DEPRECATED_VOXELDATA_FUNCTIONS[name]
        warn_deprecated(
            f"confusius.xarray.{name}", f"voxeldata.geometry.{new}", removed_in="0.12.0"
        )
        return getattr(import_module("voxeldata.geometry"), new)

    if name in _DEPRECATED_WRAPPERS:
        return getattr(import_module("confusius.xarray.affine"), name)

    module_name = _ATTR_TO_MODULE.get(name)
    if module_name is None:
        raise AttributeError(f"module 'confusius.xarray' has no attribute {name!r}")

    return getattr(import_module(module_name), name)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))


if TYPE_CHECKING:
    from confusius.xarray.connectivity import FUSIConnectivityAccessor
    from confusius.xarray.create import create_voxeldata
    from confusius.xarray.iq import FUSIIQAccessor
    from confusius.xarray.plotting import FUSIPlotAccessor
    from confusius.xarray.registration import FUSIRegistrationAccessor
    from confusius.xarray.scale import (
        FUSIScaleAccessor,
        db_scale,
        log_scale,
        power_scale,
    )

# Accessor is registered automatically via @xr.register_dataarray_accessor decorator.
