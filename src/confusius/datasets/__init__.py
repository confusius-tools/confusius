"""Datasets for confusius examples and tutorials."""

from __future__ import annotations

from ._brainglobe import fetch_brainglobe_atlas, is_brainglobe_atlas_cached
from ._brunner_grillet_2021 import fetch_template_brunner_grillet_2021
from ._cybis_pereira_2026 import fetch_cybis_pereira_2026
from ._khallaf_2026 import fetch_khallaf_2026
from ._landemard_2026 import fetch_landemard_2026
from ._nunez_elizalde_2022 import fetch_nunez_elizalde_2022
from ._pepe_mariani_2026 import fetch_template_pepe_mariani_2026
from ._pepe_mariani_2026_bids import fetch_pepe_mariani_2026
from ._pereira_2025 import fetch_pereira_2025
from ._registry import is_dataset_cached, list_datasets
from ._sample_beamformed_iq import fetch_sample_beamformed_iq
from ._utils import get_datasets_dir

__all__ = [
    "fetch_brainglobe_atlas",
    "fetch_cybis_pereira_2026",
    "fetch_khallaf_2026",
    "fetch_landemard_2026",
    "fetch_nunez_elizalde_2022",
    "fetch_pepe_mariani_2026",
    "fetch_pereira_2025",
    "fetch_sample_beamformed_iq",
    "fetch_template_brunner_grillet_2021",
    "fetch_template_pepe_mariani_2026",
    "get_datasets_dir",
    "is_brainglobe_atlas_cached",
    "is_dataset_cached",
    "list_datasets",
]
