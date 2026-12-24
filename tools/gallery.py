"""The integration classes of the example gallery.

The gallery is built by [zallery](https://github.com/confusius-tools/zallery), whose
defaults set the look of the figures. A class here changes one of them: name it under
`integrations` in `[tool.zallery]` of `pyproject.toml`.
"""

from __future__ import annotations

from collections.abc import Mapping

from zallery.integration.matplotlib import Matplotlib


class Figures(Matplotlib):
    """zallery's matplotlib look, with one more colormap pair.

    Attributes
    ----------
    cmaps : Mapping[str, str]
        Colormap of the light page, mapped to the one that replaces it on the dark page:
        zallery's pairs, and `inferno_r`, whose low values are bright yellow.
    """

    cmaps: Mapping[str, str] = {**Matplotlib.cmaps, "inferno_r": "inferno"}
