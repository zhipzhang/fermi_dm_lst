"""Stage 0: Fermi-LAT catalog screening, Class A/B classification, and diagnostics."""

from __future__ import annotations

from .config import (
    AssociationCutConfig,
    CatalogPlotConfig,
    CatalogSourceConfig,
    CatalogWorkflowConfig,
    ClassACutConfig,
    ClassBCutConfig,
    SignificanceCutConfig,
    SpatialCutConfig,
    VariabilityCutConfig,
    apply_catalog_cli_overrides,
    load_catalog_config,
)
from .export import render_stage1_targets_toml
from .loader import LoadedCatalog, enrich_catalog_table, load_and_enrich_catalog
from .pipeline import CatalogPipelineResult, run_catalog_pipeline, run_catalog_plots
from .plotting import generate_catalog_plots
from .select import (
    CutStageRecord,
    SelectionResult,
    compute_variability_threshold,
    inspect_source,
    select_candidates,
)

__all__ = [
    "AssociationCutConfig",
    "CatalogPipelineResult",
    "CatalogPlotConfig",
    "CatalogSourceConfig",
    "CatalogWorkflowConfig",
    "ClassACutConfig",
    "ClassBCutConfig",
    "CutStageRecord",
    "LoadedCatalog",
    "SelectionResult",
    "SignificanceCutConfig",
    "SpatialCutConfig",
    "VariabilityCutConfig",
    "apply_catalog_cli_overrides",
    "compute_variability_threshold",
    "enrich_catalog_table",
    "generate_catalog_plots",
    "inspect_source",
    "load_and_enrich_catalog",
    "load_catalog_config",
    "render_stage1_targets_toml",
    "run_catalog_pipeline",
    "run_catalog_plots",
    "select_candidates",
]
