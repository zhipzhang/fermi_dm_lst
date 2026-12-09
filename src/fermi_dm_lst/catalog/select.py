"""Step-by-step cut-flow catalog screening, Class A/B classification, and source inspection."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

from fermi_dm_lst.catalog.config import CatalogWorkflowConfig, VariabilityCutConfig
from fermi_dm_lst.catalog.loader import (
    col_as_float,
    decode_string_column,
    parse_energy_bounds_from_meta,
)


@dataclass(frozen=True)
class CutStageRecord:
    """Single step in the sequential catalog cut-flow."""

    key: str
    label: str
    n_passed_alone: int
    n_remaining: int
    n_removed: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionResult:
    """Result of catalog screening and Class A / Class B classification."""

    catalog_name: str
    variability_threshold: float
    n_flux_history_bins: int | None
    cutflow: tuple[CutStageRecord, ...]
    n_total: int
    n_preselected: int
    n_class_a: int
    n_class_b: int
    n_unclassified: int
    table: Any

    def cutflow_payload(self, config: CatalogWorkflowConfig) -> dict[str, Any]:
        """Return JSON-serializable cut-flow summary payload."""
        return {
            "catalog_name": self.catalog_name,
            "n_total": self.n_total,
            "n_preselected": self.n_preselected,
            "n_class_a": self.n_class_a,
            "n_class_b": self.n_class_b,
            "n_unclassified": self.n_unclassified,
            "n_flux_history_bins": self.n_flux_history_bins,
            "variability_threshold": round(float(self.variability_threshold), 6),
            "selection_params": config.selection_params(),
            "cutflow": [stage.to_dict() for stage in self.cutflow],
        }


def compute_variability_threshold(
    config: VariabilityCutConfig, *, n_flux_history_bins: int | None
) -> float:
    """Compute the ``Variability_Index`` threshold for steady sources."""
    if config.mode == "fixed" or n_flux_history_bins is None or n_flux_history_bins < 2:
        return float(config.max_variability_index)
    from scipy.stats import chi2

    return float(chi2.ppf(float(config.confidence_level), df=int(n_flux_history_bins) - 1))


def select_candidates(
    enriched_table: Any,
    config: CatalogWorkflowConfig,
    *,
    catalog_name: str | None = None,
) -> SelectionResult:
    """Apply sequential DM-subhalo screening cuts and classify Class A / Class B sources."""
    import numpy as np
    from astropy.table import Table

    config.validate()
    table = Table(enriched_table, copy=True)
    n_total = len(table)
    cat_label = catalog_name or str(table.meta.get("CATNAME") or config.catalog.source)

    meta_bins = table.meta.get("NFLXBIN")
    if isinstance(meta_bins, int) and not isinstance(meta_bins, bool) and meta_bins >= 2:
        n_flux_bins: int | None = meta_bins
    elif (
        "Flux_History" in table.colnames
        and n_total > 0
        and np.asarray(table["Flux_History"]).ndim >= 2
    ):
        n_flux_bins = int(np.asarray(table["Flux_History"]).shape[1])
    else:
        n_flux_bins = None

    var_threshold = compute_variability_threshold(
        config.variability, n_flux_history_bins=n_flux_bins
    )

    def str_arr(name: str) -> Any:
        vals = decode_string_column(table[name]) if name in table.colnames else [""] * n_total
        return np.array(vals, dtype=f"U{max((len(s) for s in vals), default=1)}")

    abs_glat = (
        col_as_float(table, "abs_glat_deg")
        if "abs_glat_deg" in table.colnames
        else np.abs(col_as_float(table, "GLAT"))
    )
    ext_name = str_arr("Extended_Source_Name")
    flags = col_as_float(table, "Flags", default=0.0).astype(int)
    neighbor_sep = col_as_float(table, "nearest_neighbor_deg", default=180.0)
    zmin_deg = col_as_float(table, "la_palma_zmin_deg")
    class1 = str_arr("CLASS1")
    class2 = str_arr("CLASS2")
    assoc1 = str_arr("ASSOC1")
    assoc2 = str_arr("ASSOC2")
    tev_flag = str_arr("TEVCAT_FLAG")
    assoc_tev = str_arr("ASSOC_TEV")
    assoc_prob_bay = col_as_float(table, "ASSOC_PROB_BAY")
    assoc_prob_lr = col_as_float(table, "ASSOC_PROB_LR")
    var_index = col_as_float(table, "Variability_Index")
    signif_avg = col_as_float(table, "Signif_Avg")
    pl_index = col_as_float(table, "PL_Index")
    plec_sigcurv = col_as_float(table, "PLEC_SigCurv")
    lp_sigcurv = col_as_float(table, "LP_SigCurv")
    plec_expfactor = col_as_float(table, "PLEC_ExpfactorS")
    plec_epeak_gev = col_as_float(table, "plec_epeak_gev")
    unc_plec_epeak_gev = (
        col_as_float(table, "unc_plec_epeak_gev")
        if "unc_plec_epeak_gev" in table.colnames
        else col_as_float(table, "Unc_PLEC_EPeak") / 1000.0
    )
    plec_ecut_gev = col_as_float(table, "plec_ecut_gev")

    # Base selection masks
    pass_high_glat = np.isfinite(abs_glat) & (abs_glat >= config.spatial.min_abs_glat_deg)
    pass_point_like = (
        (ext_name == "") if config.spatial.exclude_extended else np.ones(n_total, bool)
    )

    if config.spatial.flags_mode == "zero":
        pass_clean_flags = flags == 0
        flags_label = "Flags == 0 (clean background/confusion)"
    elif config.spatial.flags_mode == "exclude_bits":
        bitmask = sum(1 << (b - 1) for b in config.spatial.exclude_flag_bits)
        pass_clean_flags = (flags & bitmask) == 0
        flags_label = f"Flags bits {list(config.spatial.exclude_flag_bits)} clear"
    else:
        pass_clean_flags = np.ones(n_total, bool)
        flags_label = "Flags ignored"

    pass_neighbor_sep = (
        np.isfinite(neighbor_sep) & (neighbor_sep >= config.spatial.min_neighbor_sep_deg)
        if config.spatial.min_neighbor_sep_deg > 0.0
        else np.ones(n_total, bool)
    )
    pass_zmin = (
        np.isfinite(zmin_deg) & (zmin_deg <= config.spatial.max_la_palma_zmin_deg)
        if config.spatial.enable_zmin_cut
        else np.ones(n_total, bool)
    )

    pass_unid = np.ones(n_total, bool)
    if config.association.require_no_assoc1:
        pass_unid &= assoc1 == ""
    if config.association.require_no_assoc2:
        pass_unid &= assoc2 == ""
    c1_low = np.char.lower(class1)
    c2_low = np.char.lower(class2)
    if config.association.allow_unk_class:
        pass_unid &= ((c1_low == "") | (c1_low == "unk")) & ((c2_low == "") | (c2_low == "unk"))
    else:
        pass_unid &= (c1_low == "") & (c2_low == "")
    if config.association.exclude_tev:
        tev_up = np.char.upper(tev_flag)
        pass_unid &= ((tev_up == "") | (tev_up == "N")) & (assoc_tev == "")
    if config.association.max_assoc_prob < 1.0:
        pmax = config.association.max_assoc_prob
        pass_unid &= (~np.isfinite(assoc_prob_bay) | (assoc_prob_bay <= pmax)) & (
            ~np.isfinite(assoc_prob_lr) | (assoc_prob_lr <= pmax)
        )

    pass_steady = np.isfinite(var_index) & (var_index < var_threshold)
    pass_signif = np.isfinite(signif_avg) & (signif_avg > config.significance.min_signif_avg)

    # High-energy band significance (e.g. >= 10 GeV) from Sqrt_TS_Band
    he_sqrt_sum_ts = np.full(n_total, np.nan, dtype=float)
    he_max_band_ts = np.full(n_total, np.nan, dtype=float)
    if "Sqrt_TS_Band" in table.colnames and n_total > 0:
        ebounds = parse_energy_bounds_from_meta(table)
        sts = np.asarray(table["Sqrt_TS_Band"], dtype=float)
        if sts.ndim == 2:
            he_idx = [
                i
                for i, (lo, _hi) in enumerate(ebounds)
                if i < sts.shape[1] and lo >= config.significance.he_energy_min_gev - 1e-9
            ]
            if he_idx:
                he_slice = sts[:, he_idx]
                has_any = np.any(np.isfinite(he_slice), axis=1)
                with np.errstate(invalid="ignore"):
                    ts_sum = np.nansum(
                        np.where(np.isfinite(he_slice), np.maximum(he_slice, 0.0) ** 2, 0.0), axis=1
                    )
                    he_sqrt_sum_ts = np.where(has_any, np.sqrt(ts_sum), np.nan)
                    max_vals = np.where(
                        has_any,
                        np.nanmax(np.where(np.isfinite(he_slice), he_slice, -np.inf), axis=1),
                        np.nan,
                    )
                    he_max_band_ts = np.where(np.isfinite(max_vals), max_vals, np.nan)

    he_sig_metric = (
        he_sqrt_sum_ts if config.significance.he_metric == "sqrt_sum_ts" else he_max_band_ts
    )
    pass_he_signif = (
        np.isfinite(he_sig_metric) & (he_sig_metric > config.significance.min_he_signif)
        if config.significance.min_he_signif > 0.0
        else np.ones(n_total, bool)
    )

    # Sequential cut-flow: all-sky intrinsic cuts first, then La Palma visibility
    stages: list[tuple[str, str, Any]] = [
        ("high_glat", f"|GLAT| >= {config.spatial.min_abs_glat_deg:g} deg", pass_high_glat),
    ]
    if config.spatial.exclude_extended:
        stages.append(("point_like", "Point-like (not extended)", pass_point_like))
    if config.spatial.flags_mode != "ignore":
        stages.append(("clean_flags", flags_label, pass_clean_flags))
    if config.spatial.min_neighbor_sep_deg > 0.0:
        stages.append(
            (
                "neighbor_sep",
                f"Nearest neighbor >= {config.spatial.min_neighbor_sep_deg:g} deg",
                pass_neighbor_sep,
            )
        )
    unid_label = (
        f"Unidentified (no MWL assoc, P_assoc <= {config.association.max_assoc_prob:g})"
        if config.association.max_assoc_prob < 1.0
        else "Unidentified (no MWL association)"
    )
    stages.extend(
        [
            ("unidentified", unid_label, pass_unid),
            ("steady", f"Steady (Variability_Index < {var_threshold:.2f})", pass_steady),
            (
                "signif_avg",
                f"Signif_Avg > {config.significance.min_signif_avg:g} sigma",
                pass_signif,
            ),
        ]
    )
    if config.significance.min_he_signif > 0.0:
        he_name = "sqrt(sum TS)" if config.significance.he_metric == "sqrt_sum_ts" else "max band"
        stages.append(
            (
                "he_signif",
                f"HE (>= {config.significance.he_energy_min_gev:g} GeV) {he_name} "
                f"> {config.significance.min_he_signif:g} sigma",
                pass_he_signif,
            )
        )
    if config.spatial.enable_zmin_cut:
        stages.append(
            (
                "la_palma_zmin",
                f"La Palma z_min <= {config.spatial.max_la_palma_zmin_deg:g} deg",
                pass_zmin,
            )
        )

    cutflow = [CutStageRecord("total", f"Total sources in {cat_label}", n_total, n_total, 0)]
    cumulative = np.ones(n_total, bool)
    for key, label, mask in stages:
        before = int(np.sum(cumulative))
        cumulative &= mask
        after = int(np.sum(cumulative))
        cutflow.append(CutStageRecord(key, label, int(np.sum(mask)), after, before - after))

    pass_base = cumulative

    # Spectral classification: Class A (hard, no cutoff) vs Class B (cutoff hint, > 10 GeV)
    if config.class_a.curvature_column == "PLEC_SigCurv":
        curv_a = plec_sigcurv
    elif config.class_a.curvature_column == "LP_SigCurv":
        curv_a = lp_sigcurv
    else:
        with np.errstate(invalid="ignore"):
            curv_a = np.fmax(plec_sigcurv, lp_sigcurv)

    pass_class_a = (
        pass_base
        & np.isfinite(pl_index)
        & (pl_index < config.class_a.max_pl_index)
        & np.isfinite(curv_a)
        & (curv_a < config.class_a.max_curvature_sigma)
    )

    if config.class_b.cutoff_metric == "epeak":
        if config.class_b.epeak_upper_sigma > 0.0:
            unc_pad = np.where(
                np.isfinite(unc_plec_epeak_gev) & (unc_plec_epeak_gev > 0.0),
                config.class_b.epeak_upper_sigma * unc_plec_epeak_gev,
                0.0,
            )
            cutoff_energy_gev = plec_epeak_gev + unc_pad
        else:
            cutoff_energy_gev = plec_epeak_gev
    else:
        cutoff_energy_gev = plec_ecut_gev
    pass_class_b = (
        pass_base
        & ~pass_class_a
        & np.isfinite(plec_sigcurv)
        & (plec_sigcurv >= config.class_b.min_curvature_sigma)
        & np.isfinite(cutoff_energy_gev)
        & (cutoff_energy_gev > config.class_b.min_cutoff_energy_gev)
        & np.isfinite(pl_index)
        & (pl_index < config.class_b.max_pl_index)
    )
    if config.class_b.require_positive_expfactor:
        pass_class_b &= np.isfinite(plec_expfactor) & (plec_expfactor > 0.0)

    dm_class = np.where(pass_class_a, "A", np.where(pass_class_b, "B", "none")).astype("U4")

    for name, arr in (
        ("he_sqrt_sum_ts", he_sqrt_sum_ts),
        ("he_max_band_ts", he_max_band_ts),
        ("pass_high_glat", pass_high_glat),
        ("pass_point_like", pass_point_like),
        ("pass_clean_flags", pass_clean_flags),
        ("pass_neighbor_sep", pass_neighbor_sep),
        ("pass_unidentified", pass_unid),
        ("pass_steady", pass_steady),
        ("pass_signif", pass_signif),
        ("pass_he_signif", pass_he_signif),
        ("pass_zmin", pass_zmin),
        ("pass_base", pass_base),
        ("pass_class_a", pass_class_a),
        ("pass_class_b", pass_class_b),
        ("dm_class", dm_class),
    ):
        table[name] = arr

    table.meta["CATNAME"] = cat_label
    table.meta["VARTHR"] = float(var_threshold)
    table.meta["CUTMETR"] = config.class_b.cutoff_metric

    n_pre, n_a, n_b = int(np.sum(pass_base)), int(np.sum(pass_class_a)), int(np.sum(pass_class_b))
    return SelectionResult(
        catalog_name=cat_label,
        variability_threshold=var_threshold,
        n_flux_history_bins=n_flux_bins,
        cutflow=tuple(cutflow),
        n_total=n_total,
        n_preselected=n_pre,
        n_class_a=n_a,
        n_class_b=n_b,
        n_unclassified=n_pre - n_a - n_b,
        table=table,
    )


def inspect_source(
    selection_table: Any,
    source_name: str,
    config: CatalogWorkflowConfig,
    *,
    variability_threshold: float | None = None,
) -> dict[str, Any]:
    """Return detailed per-cut pass/fail diagnostics for a single source."""
    target_norm = " ".join(source_name.strip().upper().split())
    if not target_norm:
        raise ValueError("source_name must be a non-empty string.")

    matched_idx: int | None = None
    matched_col: str | None = None
    for col in ("Source_Name", "ASSOC_4FGL", "ASSOC_FGL"):
        if col not in selection_table.colnames:
            continue
        for idx, text in enumerate(decode_string_column(selection_table[col])):
            if " ".join(text.upper().split()) == target_norm:
                matched_idx, matched_col = idx, col
                break
        if matched_idx is not None:
            break

    if matched_idx is None:
        raise KeyError(f"Source {source_name!r} not found in catalog table.")

    row = selection_table[matched_idx]
    cols = set(selection_table.colnames)
    var_thr = (
        float(variability_threshold)
        if variability_threshold is not None
        else float(selection_table.meta.get("VARTHR", config.variability.max_variability_index))
    )

    def get_f(col: str) -> float | None:
        if col not in cols:
            return None
        v = row[col]
        if hasattr(v, "mask") and bool(getattr(v, "mask", False)):
            return None
        num = float(v)
        return num if math.isfinite(num) else None

    def get_s(col: str) -> str:
        return decode_string_column([row[col]])[0] if col in cols else ""

    cutoff_col = "plec_epeak_gev" if config.class_b.cutoff_metric == "epeak" else "plec_ecut_gev"
    checks = [
        {
            "key": "high_glat",
            "passed": bool(row["pass_high_glat"]),
            "value": get_f("abs_glat_deg"),
            "criterion": f"|GLAT| >= {config.spatial.min_abs_glat_deg:g} deg",
        },
        {
            "key": "point_like",
            "passed": bool(row["pass_point_like"]),
            "value": get_s("Extended_Source_Name"),
            "criterion": "Extended_Source_Name == ''"
            if config.spatial.exclude_extended
            else "disabled",
        },
        {
            "key": "clean_flags",
            "passed": bool(row["pass_clean_flags"]),
            "value": int(row["Flags"]) if "Flags" in cols else 0,
            "criterion": f"flags_mode={config.spatial.flags_mode}",
        },
        {
            "key": "neighbor_sep",
            "passed": bool(row["pass_neighbor_sep"]),
            "value": get_f("nearest_neighbor_deg"),
            "criterion": f">= {config.spatial.min_neighbor_sep_deg:g} deg",
        },
        {
            "key": "la_palma_zmin",
            "passed": bool(row["pass_zmin"]),
            "value": get_f("la_palma_zmin_deg"),
            "criterion": f"<= {config.spatial.max_la_palma_zmin_deg:g} deg"
            if config.spatial.enable_zmin_cut
            else "disabled (annotation only)",
        },
        {
            "key": "unidentified",
            "passed": bool(row["pass_unidentified"]),
            "value": {
                "CLASS1": get_s("CLASS1"),
                "CLASS2": get_s("CLASS2"),
                "ASSOC1": get_s("ASSOC1"),
                "ASSOC2": get_s("ASSOC2"),
                "ASSOC_PROB_BAY": get_f("ASSOC_PROB_BAY"),
                "ASSOC_PROB_LR": get_f("ASSOC_PROB_LR"),
                "TEVCAT_FLAG": get_s("TEVCAT_FLAG"),
            },
            "criterion": (
                f"no_assoc1={config.association.require_no_assoc1}, "
                f"no_assoc2={config.association.require_no_assoc2}, "
                f"allow_unk={config.association.allow_unk_class}, "
                f"max_prob={config.association.max_assoc_prob:g}"
            ),
        },
        {
            "key": "steady",
            "passed": bool(row["pass_steady"]),
            "value": get_f("Variability_Index"),
            "criterion": f"Variability_Index < {var_thr:.2f}",
        },
        {
            "key": "signif_avg",
            "passed": bool(row["pass_signif"]),
            "value": get_f("Signif_Avg"),
            "criterion": f"Signif_Avg > {config.significance.min_signif_avg:g}",
        },
        {
            "key": "he_signif",
            "passed": bool(row["pass_he_signif"]) if "pass_he_signif" in cols else True,
            "value": {
                "he_sqrt_sum_ts": get_f("he_sqrt_sum_ts"),
                "he_max_band_ts": get_f("he_max_band_ts"),
            },
            "criterion": (
                f"E >= {config.significance.he_energy_min_gev:g} GeV "
                f"{config.significance.he_metric} > {config.significance.min_he_signif:g}"
                if config.significance.min_he_signif > 0.0
                else "disabled (annotation only)"
            ),
        },
        {
            "key": "class_a",
            "passed": bool(row["pass_class_a"]),
            "value": {
                "PL_Index": get_f("PL_Index"),
                "PLEC_SigCurv": get_f("PLEC_SigCurv"),
                "LP_SigCurv": get_f("LP_SigCurv"),
            },
            "criterion": (
                f"base & PL_Index < {config.class_a.max_pl_index:g} & "
                f"{config.class_a.curvature_column} < {config.class_a.max_curvature_sigma:g}"
            ),
        },
        {
            "key": "class_b",
            "passed": bool(row["pass_class_b"]),
            "value": {
                "PLEC_SigCurv": get_f("PLEC_SigCurv"),
                cutoff_col: get_f(cutoff_col),
                "unc_plec_epeak_gev": get_f("unc_plec_epeak_gev"),
                "PLEC_ExpfactorS": get_f("PLEC_ExpfactorS"),
                "PL_Index": get_f("PL_Index"),
            },
            "criterion": (
                f"base & PLEC_SigCurv >= {config.class_b.min_curvature_sigma:g} & "
                + (
                    f"{cutoff_col} + {config.class_b.epeak_upper_sigma:g}*unc"
                    if config.class_b.cutoff_metric == "epeak"
                    and config.class_b.epeak_upper_sigma > 0.0
                    else cutoff_col
                )
                + f" > {config.class_b.min_cutoff_energy_gev:g} GeV"
            ),
        },
    ]

    return {
        "source_name": get_s("Source_Name"),
        "matched_column": matched_col,
        "dm_class": get_s("dm_class"),
        "pass_base": bool(row["pass_base"]),
        "properties": {
            "ra_deg": get_f("RAJ2000"),
            "dec_deg": get_f("DEJ2000"),
            "glon_deg": get_f("GLON"),
            "glat_deg": get_f("GLAT"),
            "la_palma_zmin_deg": get_f("la_palma_zmin_deg"),
            "nearest_neighbor_deg": get_f("nearest_neighbor_deg"),
            "signif_avg": get_f("Signif_Avg"),
            "he_sqrt_sum_ts": get_f("he_sqrt_sum_ts"),
            "he_max_band_ts": get_f("he_max_band_ts"),
            "variability_index": get_f("Variability_Index"),
            "pl_index": get_f("PL_Index"),
            "plec_sigcurv": get_f("PLEC_SigCurv"),
            "lp_sigcurv": get_f("LP_SigCurv"),
            "plec_epeak_gev": get_f("plec_epeak_gev"),
            "unc_plec_epeak_gev": get_f("unc_plec_epeak_gev"),
            "plec_ecut_gev": get_f("plec_ecut_gev"),
            "plec_expfactor_s": get_f("PLEC_ExpfactorS"),
            "flux1000": get_f("Flux1000"),
            "assoc_prob_bay": get_f("ASSOC_PROB_BAY"),
            "assoc_prob_lr": get_f("ASSOC_PROB_LR"),
            "flags": int(row["Flags"]) if "Flags" in cols else 0,
            "spectrum_type": get_s("SpectrumType"),
        },
        "checks": checks,
    }
