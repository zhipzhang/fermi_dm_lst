"""Stage 0 (``fermi_dm_lst.catalog``) configuration schema, loading, and validation."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

LA_PALMA_LATITUDE_DEG: float = 28.7616

VALID_FLAGS_MODES = frozenset({"zero", "exclude_bits", "ignore"})
VALID_VARIABILITY_MODES = frozenset({"auto_chi2", "fixed"})
VALID_CURVATURE_COLUMNS = frozenset({"PLEC_SigCurv", "LP_SigCurv", "max_both"})
VALID_CUTOFF_METRICS = frozenset({"epeak", "ecut"})
VALID_HE_SIGNIF_METRICS = frozenset({"sqrt_sum_ts", "max_band"})
VALID_PLOT_FORMATS = frozenset({"png", "pdf", "svg"})
VALID_SED_SORT_KEYS = frozenset({"Signif_Avg", "Flux1000", "plec_epeak_gev", "plec_ecut_gev"})

_SAFE_RUN_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")


def _load_section(
    raw_table: Mapping[str, Any],
    cls: type[Any],
    section: str,
    *,
    converters: Mapping[str, Any] | None = None,
) -> Any:
    """Construct dataclass ``cls`` from a TOML mapping, rejecting unknown keys."""
    allowed = {f.name for f in fields(cls)}
    unknown = sorted(set(raw_table) - allowed)
    if unknown:
        raise ValueError(f"Unknown keys in [{section}]: {', '.join(unknown)}.")
    conv = converters or {}
    kwargs = {k: (conv[k](v) if k in conv else v) for k, v in raw_table.items()}
    return cls(**kwargs)


def _check_finite(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be a finite number, got {val!r}.")
    return float(val)


def _check_choice(val: Any, allowed: frozenset[str], name: str) -> str:
    if not isinstance(val, str) or val.strip() not in allowed:
        raise ValueError(f"{name} must be one of {{{', '.join(sorted(allowed))}}}, got {val!r}.")
    return val.strip()


def _parse_optional_path(val: Any) -> Path | None:
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"catalog.manifest_path must be a string path, got {val!r}.")
    cleaned = val.strip()
    return Path(cleaned).expanduser().resolve() if cleaned else None


@dataclass(frozen=True)
class CatalogSourceConfig:
    """Catalog source identifier and output location."""

    source: str = "FL16Y"
    output_dir: Path = Path("./outputs")
    run_name: str = ""
    manifest_path: Path | None = None

    def validate(self) -> None:
        if not isinstance(self.source, str) or not self.source.strip():
            raise ValueError("catalog.source must be a non-empty string.")
        if not isinstance(self.run_name, str):
            raise ValueError(f"catalog.run_name must be a string, got {self.run_name!r}.")
        cleaned = self.run_name.strip()
        if cleaned and not _SAFE_RUN_NAME_RE.match(cleaned):
            raise ValueError(
                f"catalog.run_name {self.run_name!r} must be empty or match "
                f"{_SAFE_RUN_NAME_RE.pattern!r}."
            )


@dataclass(frozen=True)
class SpatialCutConfig:
    """Galactic latitude, confusion flags, extension, neighbor, and visibility cuts."""

    min_abs_glat_deg: float = 10.0
    exclude_extended: bool = True
    flags_mode: str = "zero"
    exclude_flag_bits: tuple[int, ...] = ()
    min_neighbor_sep_deg: float = 0.0
    enable_zmin_cut: bool = True
    max_la_palma_zmin_deg: float = 45.0

    def validate(self) -> None:
        glat = _check_finite(self.min_abs_glat_deg, "selection.spatial.min_abs_glat_deg")
        if not (0.0 <= glat < 90.0):
            raise ValueError(
                f"selection.spatial.min_abs_glat_deg must be in [0, 90), got {glat!r}."
            )
        mode = _check_choice(self.flags_mode, VALID_FLAGS_MODES, "selection.spatial.flags_mode")
        for bit in self.exclude_flag_bits:
            if isinstance(bit, bool) or not isinstance(bit, int) or not (1 <= bit <= 30):
                raise ValueError(
                    f"selection.spatial.exclude_flag_bits must be ints in 1..30, got {bit!r}."
                )
        if mode == "exclude_bits" and not self.exclude_flag_bits:
            raise ValueError(
                "selection.spatial.exclude_flag_bits must be non-empty when "
                "flags_mode == 'exclude_bits'."
            )
        sep = _check_finite(self.min_neighbor_sep_deg, "selection.spatial.min_neighbor_sep_deg")
        if not (0.0 <= sep <= 180.0):
            raise ValueError(
                f"selection.spatial.min_neighbor_sep_deg must be in [0, 180], got {sep!r}."
            )
        zmax = _check_finite(self.max_la_palma_zmin_deg, "selection.spatial.max_la_palma_zmin_deg")
        if not (0.0 < zmax <= 180.0):
            raise ValueError(
                f"selection.spatial.max_la_palma_zmin_deg must be in (0, 180], got {zmax!r}."
            )


@dataclass(frozen=True)
class AssociationCutConfig:
    """Multi-wavelength association and unidentified-source selection criteria."""

    require_no_assoc1: bool = True
    require_no_assoc2: bool = True
    allow_unk_class: bool = False
    exclude_tev: bool = True
    max_assoc_prob: float = 0.2

    def validate(self) -> None:
        for name in ("require_no_assoc1", "require_no_assoc2", "allow_unk_class", "exclude_tev"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"selection.association.{name} must be a boolean.")
        prob = _check_finite(self.max_assoc_prob, "selection.association.max_assoc_prob")
        if not (0.0 <= prob <= 1.0):
            raise ValueError(
                f"selection.association.max_assoc_prob must be in [0, 1], got {prob!r}."
            )


@dataclass(frozen=True)
class VariabilityCutConfig:
    """Steady-source variability threshold configuration."""

    mode: str = "auto_chi2"
    confidence_level: float = 0.99
    max_variability_index: float = 30.58

    def validate(self) -> None:
        _check_choice(self.mode, VALID_VARIABILITY_MODES, "selection.variability.mode")
        cl = _check_finite(self.confidence_level, "selection.variability.confidence_level")
        if not (0.0 < cl < 1.0):
            raise ValueError(
                f"selection.variability.confidence_level must be in (0, 1), got {cl!r}."
            )
        if (
            _check_finite(self.max_variability_index, "selection.variability.max_variability_index")
            <= 0
        ):
            raise ValueError("selection.variability.max_variability_index must be > 0.")


@dataclass(frozen=True)
class SignificanceCutConfig:
    """Broadband and optional high-energy band detection significance thresholds."""

    min_signif_avg: float = 4.0
    he_energy_min_gev: float = 10.0
    he_metric: str = "sqrt_sum_ts"
    min_he_signif: float = 0.0

    def validate(self) -> None:
        if _check_finite(self.min_signif_avg, "selection.significance.min_signif_avg") < 0.0:
            raise ValueError("selection.significance.min_signif_avg must be >= 0.")
        if _check_finite(self.he_energy_min_gev, "selection.significance.he_energy_min_gev") <= 0.0:
            raise ValueError("selection.significance.he_energy_min_gev must be > 0.")
        _check_choice(
            self.he_metric, VALID_HE_SIGNIF_METRICS, "selection.significance.he_metric"
        )
        if _check_finite(self.min_he_signif, "selection.significance.min_he_signif") < 0.0:
            raise ValueError("selection.significance.min_he_signif must be >= 0.")


@dataclass(frozen=True)
class ClassACutConfig:
    """Class A: hard spectrum without significant spectral curvature/cutoff."""

    max_pl_index: float = 2.0
    max_curvature_sigma: float = 2.0
    curvature_column: str = "PLEC_SigCurv"

    def validate(self) -> None:
        if _check_finite(self.max_pl_index, "selection.class_a.max_pl_index") <= 0.0:
            raise ValueError("selection.class_a.max_pl_index must be > 0.")
        if _check_finite(self.max_curvature_sigma, "selection.class_a.max_curvature_sigma") <= 0.0:
            raise ValueError("selection.class_a.max_curvature_sigma must be > 0.")
        _check_choice(
            self.curvature_column, VALID_CURVATURE_COLUMNS, "selection.class_a.curvature_column"
        )


@dataclass(frozen=True)
class ClassBCutConfig:
    """Class B: hint of curvature/cutoff with high-energy peak/cutoff (> 10 GeV)."""

    min_curvature_sigma: float = 2.0
    cutoff_metric: str = "epeak"
    min_cutoff_energy_gev: float = 10.0
    epeak_upper_sigma: float = 0.0
    require_positive_expfactor: bool = True
    max_pl_index: float = 99.0

    def validate(self) -> None:
        if _check_finite(self.min_curvature_sigma, "selection.class_b.min_curvature_sigma") <= 0.0:
            raise ValueError("selection.class_b.min_curvature_sigma must be > 0.")
        _check_choice(self.cutoff_metric, VALID_CUTOFF_METRICS, "selection.class_b.cutoff_metric")
        if (
            _check_finite(self.min_cutoff_energy_gev, "selection.class_b.min_cutoff_energy_gev")
            <= 0.0
        ):
            raise ValueError("selection.class_b.min_cutoff_energy_gev must be > 0.")
        if _check_finite(self.epeak_upper_sigma, "selection.class_b.epeak_upper_sigma") < 0.0:
            raise ValueError("selection.class_b.epeak_upper_sigma must be >= 0.")
        if not isinstance(self.require_positive_expfactor, bool):
            raise ValueError("selection.class_b.require_positive_expfactor must be a boolean.")
        if _check_finite(self.max_pl_index, "selection.class_b.max_pl_index") <= 0.0:
            raise ValueError("selection.class_b.max_pl_index must be > 0.")


@dataclass(frozen=True)
class CatalogPlotConfig:
    """Diagnostic figure generation settings."""

    enabled: bool = True
    dpi: int = 200
    format: str = "png"
    max_sed_candidates: int = 20
    sed_sort_by: str = "Signif_Avg"
    show_known_populations: bool = True

    def validate(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ValueError("plotting.enabled must be a boolean.")
        if (
            isinstance(self.dpi, bool)
            or not isinstance(self.dpi, int)
            or not (50 <= self.dpi <= 600)
        ):
            raise ValueError(f"plotting.dpi must be an integer in [50, 600], got {self.dpi!r}.")
        _check_choice(self.format, VALID_PLOT_FORMATS, "plotting.format")
        if (
            isinstance(self.max_sed_candidates, bool)
            or not isinstance(self.max_sed_candidates, int)
            or not (1 <= self.max_sed_candidates <= 100)
        ):
            raise ValueError("plotting.max_sed_candidates must be an integer in [1, 100].")
        _check_choice(self.sed_sort_by, VALID_SED_SORT_KEYS, "plotting.sed_sort_by")
        if not isinstance(self.show_known_populations, bool):
            raise ValueError("plotting.show_known_populations must be a boolean.")

    def to_params(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class CatalogWorkflowConfig:
    """Complete validated Stage 0 catalog screening workflow configuration."""

    catalog: CatalogSourceConfig = CatalogSourceConfig()
    spatial: SpatialCutConfig = SpatialCutConfig()
    association: AssociationCutConfig = AssociationCutConfig()
    variability: VariabilityCutConfig = VariabilityCutConfig()
    significance: SignificanceCutConfig = SignificanceCutConfig()
    class_a: ClassACutConfig = ClassACutConfig()
    class_b: ClassBCutConfig = ClassBCutConfig()
    plotting: CatalogPlotConfig = CatalogPlotConfig()
    config_path: Path | None = None

    @property
    def run_dir(self) -> Path:
        cleaned = self.catalog.run_name.strip()
        if cleaned:
            return self.catalog.output_dir / "catalog" / cleaned
        return self.catalog.output_dir

    @property
    def manifest_path(self) -> Path:
        if self.catalog.manifest_path is not None:
            return self.catalog.manifest_path
        return self.run_dir / "manifest.json"

    @property
    def workspace_dir(self) -> Path:
        return self.manifest_path.parent

    def validate(self) -> None:
        for sub in (
            self.catalog,
            self.spatial,
            self.association,
            self.variability,
            self.significance,
            self.class_a,
            self.class_b,
            self.plotting,
        ):
            sub.validate()
        if self.class_a.max_curvature_sigma > self.class_b.min_curvature_sigma:
            raise ValueError(
                "Class A and Class B curvature ranges overlap: "
                f"class_a.max_curvature_sigma ({self.class_a.max_curvature_sigma}) must be <= "
                f"class_b.min_curvature_sigma ({self.class_b.min_curvature_sigma})."
            )

    def selection_params(self) -> dict[str, Any]:
        """Return canonical JSON-serializable selection parameters for trackyou."""
        spatial = asdict(self.spatial)
        spatial["exclude_flag_bits"] = list(spatial["exclude_flag_bits"])
        return {
            "spatial": spatial,
            "association": asdict(self.association),
            "variability": asdict(self.variability),
            "significance": asdict(self.significance),
            "class_a": asdict(self.class_a),
            "class_b": asdict(self.class_b),
        }


def load_catalog_config(path: str | Path) -> CatalogWorkflowConfig:
    """Load and validate a Stage 0 catalog screening TOML configuration file."""
    cfg_path = Path(path).expanduser().resolve()
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Catalog configuration file not found: {cfg_path}")

    with cfg_path.open("rb") as handle:
        raw = tomllib.load(handle)

    unknown_root = sorted(set(raw) - {"catalog", "selection", "plotting"})
    if unknown_root:
        raise ValueError(f"Unknown keys in [root]: {', '.join(unknown_root)}.")

    sel = raw.get("selection") or {}
    unknown_sel = sorted(
        set(sel) - {"spatial", "association", "variability", "significance", "class_a", "class_b"}
    )
    if unknown_sel:
        raise ValueError(f"Unknown keys in [selection]: {', '.join(unknown_sel)}.")

    config = CatalogWorkflowConfig(
        catalog=_load_section(
            raw.get("catalog") or {},
            CatalogSourceConfig,
            "catalog",
            converters={
                "output_dir": lambda v: Path(v).expanduser().resolve(),
                "manifest_path": _parse_optional_path,
            },
        ),
        spatial=_load_section(
            sel.get("spatial") or {},
            SpatialCutConfig,
            "selection.spatial",
            converters={"exclude_flag_bits": tuple},
        ),
        association=_load_section(
            sel.get("association") or {}, AssociationCutConfig, "selection.association"
        ),
        variability=_load_section(
            sel.get("variability") or {}, VariabilityCutConfig, "selection.variability"
        ),
        significance=_load_section(
            sel.get("significance") or {}, SignificanceCutConfig, "selection.significance"
        ),
        class_a=_load_section(sel.get("class_a") or {}, ClassACutConfig, "selection.class_a"),
        class_b=_load_section(sel.get("class_b") or {}, ClassBCutConfig, "selection.class_b"),
        plotting=_load_section(raw.get("plotting") or {}, CatalogPlotConfig, "plotting"),
        config_path=cfg_path,
    )
    config.validate()
    return config


def apply_catalog_cli_overrides(
    config: CatalogWorkflowConfig,
    *,
    source: str | None = None,
    output_dir: str | Path | None = None,
    run_name: str | None = None,
    manifest_path: str | Path | None = None,
    no_plot: bool = False,
) -> CatalogWorkflowConfig:
    """Return a validated copy of ``config`` with CLI overrides applied."""
    cat_cfg = config.catalog
    if source is not None:
        cat_cfg = replace(cat_cfg, source=source.strip())
    if output_dir is not None:
        cat_cfg = replace(cat_cfg, output_dir=Path(output_dir).expanduser().resolve())
    if run_name is not None:
        cat_cfg = replace(cat_cfg, run_name=run_name.strip())
    if manifest_path is not None:
        raw_mp = str(manifest_path).strip()
        cat_cfg = replace(
            cat_cfg,
            manifest_path=Path(raw_mp).expanduser().resolve() if raw_mp else None,
        )
    plot_cfg = replace(config.plotting, enabled=False) if no_plot else config.plotting
    updated = replace(config, catalog=cat_cfg, plotting=plot_cfg)
    updated.validate()
    return updated
