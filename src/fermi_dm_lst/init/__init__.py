"""Stage 1: Fermi-LAT data preparation layer.

Responsibilities:

- Stage weekly photon files (``photon_list.txt``) and optional spacecraft FT2 copy.
- Extract per-target photon event files (``gtselect`` / ``gtmktime`` with ``roicut=no``).
- Build semi-annual all-sky livetime cubes (``gtltcube``) and merge them with ``gtltsum``,
  tracking incremental state in ``ltcube_manifest.json``.
"""

from __future__ import annotations

from .extract import extract_manifest_path_for, run_extract, target_dir_for
from .ltcube import (
    ltcube_dir_for,
    ltcube_manifest_path_for,
    plan_time_chunks,
    run_ltcube,
    select_gti_source_evfile,
)
from .manifests import (
    ChunkRecord,
    CommandRecord,
    ExtractManifest,
    FullLtcubeRecord,
    LtcubeManifest,
)
from .weekly import (
    StagedInputs,
    WeeklyFileInfo,
    find_weekly_gaps,
    scan_weekly_files,
    stage_inputs,
)

__all__ = [
    "ChunkRecord",
    "CommandRecord",
    "ExtractManifest",
    "FullLtcubeRecord",
    "LtcubeManifest",
    "StagedInputs",
    "WeeklyFileInfo",
    "extract_manifest_path_for",
    "find_weekly_gaps",
    "ltcube_dir_for",
    "ltcube_manifest_path_for",
    "plan_time_chunks",
    "run_extract",
    "run_ltcube",
    "scan_weekly_files",
    "select_gti_source_evfile",
    "stage_inputs",
    "target_dir_for",
]
