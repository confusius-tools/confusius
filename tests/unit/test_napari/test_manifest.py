"""Unit tests for the napari plugin manifest."""

from pathlib import Path

from npe2 import PluginManifest

import confusius._napari


def test_manifest_python_names_resolve() -> None:
    """Every command in the manifest points at a real function."""
    manifest = PluginManifest.from_file(
        Path(confusius._napari.__file__).with_name("napari.yaml")
    )
    manifest.validate_imports()
