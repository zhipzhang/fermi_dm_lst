"""Decoupled publication-quality diagnostic plotting for Stage 0 (``fermi_dm_lst.catalog``)."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from fermi_dm_lst.catalog.config import LA_PALMA_LATITUDE_DEG, CatalogWorkflowConfig
from fermi_dm_lst.catalog.export import filter_and_sort_rows
from fermi_dm_lst.catalog.loader import (
    col_as_float,
    decode_string_column,
    parse_energy_bounds_from_meta,
)

PLOT_FILENAMES: dict[str, str] = {
    "cutflow": "01_cutflow",
    "skymap": "02_skymap_galactic",
    "spectral": "03_spectral_plane",
    "variability": "04_variability_signif",
    "sed_gallery": "05_sed_gallery",
}

# Publication-grade typography and axis styling applied via plt.rc_context
_PUB_RC: dict[str, Any] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "axes.edgecolor": "#1f2937",
    "axes.linewidth": 1.0,
    "axes.labelcolor": "#111827",
    "axes.titlecolor": "#111827",
    "axes.titlesize": 13.0,
    "axes.labelsize": 12.0,
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.major.width": 0.9,
    "ytick.major.width": 0.9,
    "xtick.major.size": 4.5,
    "ytick.major.size": 4.5,
    "legend.fontsize": 10.0,
    "legend.framealpha": 0.92,
    "legend.edgecolor": "#d1d5db",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
}


def expected_plot_paths(plots_dir: Path, fmt: str) -> dict[str, Path]:
    """Return canonical output paths for all 5 catalog diagnostic plots."""
    return {key: plots_dir / f"{stem}.{fmt}" for key, stem in PLOT_FILENAMES.items()}


def _save_and_close(
    fig: Any,
    dest: Path,
    *,
    dpi: int,
    fmt: str,
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    import matplotlib.pyplot as plt

    dest.parent.mkdir(parents=True, exist_ok=True)
    target = temp_path_fn(dest) if temp_path_fn is not None else dest
    fig.savefig(target, dpi=dpi, format=fmt, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)
    return dest


def _scatter_populations(
    ax: Any,
    x: Any,
    y: Any,
    table: Any,
    *,
    valid: Any,
    show_known: bool,
) -> None:
    """Plot background populations, base-preselected, Class A, and Class B on ``ax``."""
    import numpy as np

    pass_base = np.asarray(table["pass_base"], dtype=bool) & valid
    pass_a = np.asarray(table["pass_class_a"], dtype=bool) & valid
    pass_b = np.asarray(table["pass_class_b"], dtype=bool) & valid

    if show_known and "population_group" in table.colnames:
        pop = np.array(decode_string_column(table["population_group"]), dtype="U16")
        for tag, color, size, alpha, label in (
            ("blazar", "#b8bec8", 12, 0.35, "Known Blazars"),
            ("psr_msp", "#7c6fb0", 20, 0.52, "Known PSR/MSP"),
        ):
            m = valid & (pop == tag)
            if np.any(m):
                ax.scatter(x[m], y[m], s=size, c=color, alpha=alpha, linewidths=0, label=label)

    m_other = pass_base & ~pass_a & ~pass_b
    if np.any(m_other):
        ax.scatter(
            x[m_other],
            y[m_other],
            s=24,
            c="#5b7c99",
            alpha=0.68,
            linewidths=0,
            label="Preselected (other)",
        )
    if np.any(pass_a):
        ax.scatter(
            x[pass_a],
            y[pass_a],
            s=95,
            marker="*",
            c="#d95f02",
            edgecolors="#1f2937",
            linewidths=0.5,
            label=f"Class A ({int(np.sum(pass_a))})",
            zorder=5,
        )
    if np.any(pass_b):
        ax.scatter(
            x[pass_b],
            y[pass_b],
            s=66,
            marker="D",
            c="#1b9e77",
            edgecolors="#1f2937",
            linewidths=0.6,
            label=f"Class B ({int(np.sum(pass_b))})",
            zorder=6,
        )


def plot_cutflow(
    cutflow_payload: Mapping[str, Any],
    dest: Path,
    *,
    dpi: int = 200,
    fmt: str = "png",
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Plot a publication-quality overview of sequential cuts, selectivity, and Class A/B split."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    stages = list(cutflow_payload.get("cutflow") or [])
    n_total = max(int(cutflow_payload.get("n_total") or 1), 1)
    n_pre = int(cutflow_payload.get("n_preselected") or 0)
    n_a = int(cutflow_payload.get("n_class_a") or 0)
    n_b = int(cutflow_payload.get("n_class_b") or 0)
    n_uncl = int(cutflow_payload.get("n_unclassified") or 0)
    cat_name = str(cutflow_payload.get("catalog_name") or "Catalog")
    var_thr = cutflow_payload.get("variability_threshold")
    sel_params = cutflow_payload.get("selection_params") or {}
    cb_params = sel_params.get("class_b") or {}
    ca_params = sel_params.get("class_a") or {}
    sp_params = sel_params.get("spatial") or {}

    col_hints = {
        "total": "All catalog entries",
        "high_glat": "col: GLAT",
        "point_like": "col: Extended_Source_Name",
        "clean_flags": "col: Flags",
        "neighbor_sep": "cols: RAJ2000, DEJ2000",
        "la_palma_zmin": "col: DEJ2000 (LST-1 La Palma)",
        "unidentified": "cols: ASSOC1/2, CLASS1/2, PROB_BAY/LR, TEVCAT",
        "steady": "cols: Variability_Index, Flux_History",
        "signif_avg": "col: Signif_Avg",
        "he_signif": "col: Sqrt_TS_Band",
    }

    seq_labels: list[str] = []
    seq_counts: list[int] = []
    seq_prev: list[int] = []
    seq_removed: list[int] = []
    for i, st in enumerate(stages):
        key = str(st.get("key") or "")
        hint = col_hints.get(key, "")
        label = str(st["label"])
        seq_labels.append(f"{label}\n({hint})" if hint else label)
        cnt = int(st["n_remaining"])
        seq_counts.append(cnt)
        seq_prev.append(int(stages[i - 1]["n_remaining"]) if i > 0 else cnt)
        seq_removed.append(int(st.get("n_removed") or 0))

    is_epeak_metric = cb_params.get("cutoff_metric", "epeak") == "epeak"
    ep_sigma = float(cb_params.get("epeak_upper_sigma", 0.0) or 0.0)
    if is_epeak_metric and ep_sigma > 0.0:
        metric_tag = f"PLEC_EPeak + {ep_sigma:g}σ"
    else:
        metric_tag = "PLEC_EPeak" if is_epeak_metric else "PLEC4 E_c"
    ecut_val = cb_params.get("min_cutoff_energy_gev", 10.0)
    ca_idx = ca_params.get("max_pl_index", 2.0)
    ca_curv = ca_params.get("max_curvature_sigma", 2.0)
    cb_curv = cb_params.get("min_curvature_sigma", 2.0)

    branch_labels = [
        f"Class A: Hard, no cutoff\n(PL_Index < {ca_idx:g}, curv < {ca_curv:g}σ)",
        f"Class B: High-E cutoff\n(PLEC_SigCurv ≥ {cb_curv:g}σ, {metric_tag} > {ecut_val:g} GeV)",
    ]
    all_labels = seq_labels + branch_labels
    all_counts = seq_counts + [n_a, n_b]

    n_seq = len(seq_labels)
    slate_cmap = plt.cm.Blues(np.linspace(0.84, 0.44, max(n_seq, 2)))
    bar_colors = [slate_cmap[i] for i in range(n_seq)] + ["#d95f02", "#1b9e77"]

    with plt.rc_context(_PUB_RC):
        fig = plt.figure(figsize=(16.2, max(7.6, 0.72 * len(all_labels) + 2.0)))
        gs = GridSpec(
            2, 2, width_ratios=[1.62, 1.0], height_ratios=[1.35, 1.0], wspace=0.38, hspace=0.44
        )
        ax_flow = fig.add_subplot(gs[:, 0])
        ax_alone = fig.add_subplot(gs[0, 1])
        ax_split = fig.add_subplot(gs[1, 1])

        # --- Panel A (left): Sequential Cut-Flow ---
        y_pos = np.arange(len(all_labels))
        ghost_vals = seq_prev + [n_pre, n_pre]
        ax_flow.barh(
            y_pos,
            [max(v, 0.7) for v in ghost_vals],
            height=0.68,
            color="#eef2f6",
            edgecolor="#cbd5e1",
            linewidth=0.7,
            zorder=1,
        )
        ax_flow.barh(
            y_pos,
            [max(c, 0.7) if c > 0 else 0.7 for c in all_counts],
            height=0.68,
            color=bar_colors,
            edgecolor="#1f2937",
            linewidth=0.7,
            alpha=0.93,
            zorder=2,
        )

        ax_flow.invert_yaxis()
        ax_flow.set_yticks(y_pos, all_labels, fontsize=10.2)
        ax_flow.set_xscale("log")
        max_val = max(max(all_counts, default=1), 1)
        ax_flow.set_xlim(0.7, max_val * 55.0)
        ax_flow.set_xlabel("Surviving Sources (log scale)", fontsize=12.0, fontweight="bold")
        ax_flow.set_title("Sequential Cut-Flow Funnel", fontsize=13.5, fontweight="bold", pad=12)
        ax_flow.grid(axis="x", which="major", linestyle=":", alpha=0.55, zorder=0)
        ax_flow.spines["top"].set_visible(False)
        ax_flow.spines["right"].set_visible(False)

        ax_flow.axhline(n_seq - 0.5, color="#374151", linestyle="--", linewidth=1.1, alpha=0.85)
        ax_flow.text(
            max_val * 46.0,
            n_seq - 0.62,
            f"Base pool: {n_pre:,} sources",
            ha="right",
            va="bottom",
            fontsize=9.8,
            style="italic",
            color="#374151",
        )

        for idx, count in enumerate(all_counts):
            pct_tot = 100.0 * count / n_total
            anchor_x = max(ghost_vals[idx], count, 0.85) * 1.22
            if idx == 0:
                ann = f"{count:,}  (100%)"
            elif idx < n_seq:
                dropped = seq_removed[idx]
                drop_str = f"  [−{dropped:,}]" if dropped > 0 else "  [−0]"
                ann = f"{count:,}  ({pct_tot:.1f}%){drop_str}"
            else:
                pct_pre = (100.0 * count / n_pre) if n_pre > 0 else 0.0
                ann = f"{count:,}  ({pct_tot:.2f}% total | {pct_pre:.1f}% base)"

            ax_flow.text(
                anchor_x,
                y_pos[idx],
                ann,
                va="center",
                ha="left",
                fontsize=10.0,
                fontweight="bold" if idx in (0, n_seq - 1, n_seq, n_seq + 1) else "normal",
                color="#111827",
            )

        # --- Panel B (top right): Individual Cut Selectivity ---
        cut_only = [st for st in stages if str(st.get("key") or "") != "total"]
        short_names = {
            "high_glat": "High |GLAT|",
            "point_like": "Point-like",
            "clean_flags": "Clean Flags",
            "neighbor_sep": "Neighbor Sep",
            "la_palma_zmin": "La Palma z_min",
            "unidentified": "Unidentified",
            "steady": "Steady",
            "signif_avg": "Signif_Avg",
            "he_signif": "HE Signif",
        }
        if cut_only:
            y_al = np.arange(len(cut_only))
            al_labels = [
                short_names.get(str(st["key"]), str(st["key"]).replace("_", " ").title())
                for st in cut_only
            ]
            al_pcts = [100.0 * int(st["n_passed_alone"]) / n_total for st in cut_only]
            al_colors = [
                "#dc2626" if p < 35.0 else "#2563eb" if p < 75.0 else "#64748b" for p in al_pcts
            ]

            ax_alone.barh(
                y_al,
                al_pcts,
                height=0.62,
                color=al_colors,
                edgecolor="#1f2937",
                linewidth=0.6,
                alpha=0.88,
            )
            ax_alone.invert_yaxis()
            ax_alone.set_yticks(y_al, al_labels, fontsize=10.2)
            ax_alone.set_xlim(0.0, 152.0)
            ax_alone.set_xlabel("Pass Rate Independently [%]", fontsize=11.0, fontweight="bold")
            ax_alone.set_title(
                "Single-Cut Selectivity (vs Full Catalog)", fontsize=12.5, fontweight="bold", pad=10
            )
            ax_alone.grid(axis="x", linestyle=":", alpha=0.5)
            ax_alone.spines["top"].set_visible(False)
            ax_alone.spines["right"].set_visible(False)
            for idx, (st, pct) in enumerate(zip(cut_only, al_pcts, strict=True)):
                ax_alone.text(
                    pct + 2.5,
                    y_al[idx],
                    f"{pct:.1f}% ({int(st['n_passed_alone']):,})",
                    va="center",
                    ha="left",
                    fontsize=9.6,
                    color="#1f2937",
                )
        else:
            ax_alone.axis("off")

        # --- Panel C (bottom right): Preselected Base Pool Spectral Split ---
        split_names = ["Class A\n(Hard)", "Class B\n(High-E cut)", "Unclassified\n(Soft / Low-Ep)"]
        split_vals = [n_a, n_b, n_uncl]
        split_colors = ["#d95f02", "#1b9e77", "#cbd5e1"]
        x_sp = np.arange(len(split_names))
        bars_sp = ax_split.bar(
            x_sp,
            split_vals,
            width=0.56,
            color=split_colors,
            edgecolor="#1f2937",
            linewidth=0.7,
            alpha=0.93,
        )
        ax_split.set_xticks(x_sp, split_names, fontsize=10.2)
        ax_split.set_ylabel("Sources in Base Pool", fontsize=11.0, fontweight="bold")
        ax_split.set_title(
            f"Base Pool Spectral Split (N = {n_pre:,})", fontsize=12.5, fontweight="bold", pad=10
        )
        ax_split.set_ylim(0, max(max(split_vals, default=1) * 1.32, 1.0))
        ax_split.grid(axis="y", linestyle=":", alpha=0.5)
        ax_split.spines["top"].set_visible(False)
        ax_split.spines["right"].set_visible(False)
        for bar, val in zip(bars_sp, split_vals, strict=True):
            pct = (100.0 * val / n_pre) if n_pre > 0 else 0.0
            ax_split.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + max(max(split_vals, default=1) * 0.035, 0.05),
                f"{val:,}\n({pct:.1f}%)",
                ha="center",
                va="bottom",
                fontsize=10.2,
                fontweight="bold",
                color="#111827",
            )

        glat_cut = sp_params.get("min_abs_glat_deg", 10.0)
        flags_mode = sp_params.get("flags_mode", "zero")
        zmin_part = (
            f"  |  z_min ≤ {sp_params.get('max_la_palma_zmin_deg', 45.0):g}°"
            if sp_params.get("enable_zmin_cut")
            else ""
        )
        var_str = f"VarIdx < {float(var_thr):.2f}" if isinstance(var_thr, (int, float)) else ""
        subtitle = (
            f"Catalog: {cat_name} (N = {n_total:,})  |  |GLAT| ≥ {glat_cut:g}°{zmin_part}  |  "
            f"Flags: {flags_mode}  |  {var_str}  |  Selected: {n_a} Class A + {n_b} Class B"
        )
        fig.suptitle(
            f"{cat_name} Dark Matter Subhalo Candidate Screening Summary",
            fontsize=16.5,
            fontweight="bold",
            y=0.985,
        )
        fig.text(0.5, 0.935, subtitle, ha="center", va="top", fontsize=11.0, color="#4b5563")
        fig.subplots_adjust(top=0.865, bottom=0.09, left=0.25, right=0.97)
        return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)


def plot_skymap(
    table: Any,
    config: CatalogWorkflowConfig,
    dest: Path,
    *,
    dpi: int = 200,
    fmt: str = "png",
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Plot Galactic Mollweide sky distribution with |b| cut and La Palma z_min contours."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    cat_name = str(table.meta.get("CATNAME") or config.catalog.source)
    glon = col_as_float(table, "GLON")
    glat = col_as_float(table, "GLAT")
    valid = np.isfinite(glon) & np.isfinite(glat)

    x_all = -np.radians(((glon + 180.0) % 360.0) - 180.0)
    y_all = np.radians(glat)
    pass_base = np.asarray(table["pass_base"], dtype=bool) & valid
    pass_a = np.asarray(table["pass_class_a"], dtype=bool) & valid
    pass_b = np.asarray(table["pass_class_b"], dtype=bool) & valid

    with plt.rc_context(_PUB_RC):
        fig = plt.figure(figsize=(13.2, 7.0))
        ax = fig.add_subplot(111, projection="mollweide")
        ax.scatter(
            x_all[valid],
            y_all[valid],
            s=6,
            c="#c7cdd6",
            alpha=0.45,
            linewidths=0,
            label=f"All catalog ({int(np.sum(valid)):,})",
            zorder=1,
        )
        if np.any(pass_base):
            ax.scatter(
                x_all[pass_base],
                y_all[pass_base],
                s=22,
                c="#5b7c99",
                alpha=0.72,
                linewidths=0,
                label=f"Base preselected ({int(np.sum(pass_base)):,})",
                zorder=2,
            )
        if np.any(pass_a):
            ax.scatter(
                x_all[pass_a],
                y_all[pass_a],
                s=115,
                marker="*",
                c="#d95f02",
                edgecolors="#1f2937",
                linewidths=0.5,
                label=f"Class A ({int(np.sum(pass_a))})",
                zorder=4,
            )
        if np.any(pass_b):
            ax.scatter(
                x_all[pass_b],
                y_all[pass_b],
                s=76,
                marker="D",
                c="#1b9e77",
                edgecolors="#1f2937",
                linewidths=0.6,
                label=f"Class B ({int(np.sum(pass_b))})",
                zorder=5,
            )

        if config.spatial.min_abs_glat_deg > 0.0:
            lon_grid = np.linspace(-np.pi, np.pi, 360)
            for sign in (-1.0, 1.0):
                ax.plot(
                    lon_grid,
                    np.full_like(lon_grid, np.radians(sign * config.spatial.min_abs_glat_deg)),
                    color="#374151",
                    linestyle="--",
                    linewidth=1.1,
                    alpha=0.85,
                    label=f"|b| = {config.spatial.min_abs_glat_deg:g}°" if sign > 0 else None,
                )

        for z_val, style in ((30.0, ":"), (45.0, "-.")):
            labeled = False
            for dec_deg in (LA_PALMA_LATITUDE_DEG - z_val, LA_PALMA_LATITUDE_DEG + z_val):
                if not (-89.5 <= dec_deg <= 89.5):
                    continue
                ra = np.linspace(0.0, 360.0, 361)
                gal = SkyCoord(
                    ra=ra * u.deg, dec=np.full_like(ra, dec_deg) * u.deg, frame="icrs"
                ).galactic
                cx = -np.radians(((gal.l.deg + 180.0) % 360.0) - 180.0)
                cy = np.radians(gal.b.deg)
                # Break segments across the +/-180 deg Mollweide wrap instead of sorting by cx,
                # which would zig-zag back and forth across closed circumpolar ellipses.
                breaks = np.where(np.abs(np.diff(cx)) > np.pi)[0] + 1
                if len(breaks) > 0:
                    cx = np.insert(cx, breaks, np.nan)
                    cy = np.insert(cy, breaks, np.nan)
                ax.plot(
                    cx,
                    cy,
                    color="#6d59a8",
                    linestyle=style,
                    linewidth=1.2,
                    alpha=0.75,
                    label=f"La Palma z_min = {z_val:g}°" if not labeled else None,
                )
                labeled = True

        ax.set_xticklabels(
            ["150°", "120°", "90°", "60°", "30°", "0°", "330°", "300°", "270°", "240°", "210°"],
            fontsize=10.5,
        )
        ax.tick_params(axis="y", labelsize=10.5)
        ax.grid(True, linestyle=":", alpha=0.55)
        ax.set_title(
            f"{cat_name} Galactic Sky Distribution (DM Subhalo Candidates)",
            fontsize=15.0,
            fontweight="bold",
            pad=22,
        )
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, -0.22),
            ncol=3,
            fontsize=10.5,
            frameon=True,
        )
        return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)


def plot_spectral_plane(
    table: Any,
    config: CatalogWorkflowConfig,
    dest: Path,
    *,
    dpi: int = 200,
    fmt: str = "png",
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Plot PL_Index vs PLEC_SigCurv and Cutoff Energy vs PLEC_SigCurv."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat_name = str(table.meta.get("CATNAME") or config.catalog.source)
    pl_index = col_as_float(table, "PL_Index")
    plec_curv = col_as_float(table, "PLEC_SigCurv")
    is_epeak = config.class_b.cutoff_metric == "epeak"
    cutoff_val = col_as_float(table, "plec_epeak_gev" if is_epeak else "plec_ecut_gev")

    with plt.rc_context(_PUB_RC):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 6.4))

        valid1 = np.isfinite(pl_index) & np.isfinite(plec_curv)
        y_top = min(
            max(12.0, float(np.nanpercentile(plec_curv[valid1], 99)) if np.any(valid1) else 12.0),
            35.0,
        )

        # Subtle target-box shading
        ax1.fill_between(
            [1.0, config.class_a.max_pl_index],
            -0.3,
            config.class_a.max_curvature_sigma,
            color="#d95f02",
            alpha=0.07,
            zorder=0,
        )
        _scatter_populations(
            ax1,
            pl_index,
            plec_curv,
            table,
            valid=valid1,
            show_known=config.plotting.show_known_populations,
        )
        ax1.axvline(config.class_a.max_pl_index, color="#d95f02", linestyle="--", linewidth=1.3)
        ax1.axhline(
            config.class_a.max_curvature_sigma, color="#374151", linestyle="--", linewidth=1.2
        )
        ax1.set_xlim(1.0, 3.5)
        ax1.set_ylim(-0.3, y_top)
        ax1.set_xlabel("Broadband PL_Index", fontweight="bold")
        ax1.set_ylabel("PLEC_SigCurv [σ]", fontweight="bold")
        ax1.set_title("Broadband Slope vs Curvature Significance", fontweight="bold", pad=10)
        ax1.grid(True, linestyle=":", alpha=0.5)
        ax1.spines["top"].set_visible(False)
        ax1.spines["right"].set_visible(False)
        if ax1.get_legend_handles_labels()[0]:
            ax1.legend(loc="upper right", fontsize=10.0)

        valid2 = np.isfinite(cutoff_val) & (cutoff_val > 0.0) & np.isfinite(plec_curv)
        ax2.fill_between(
            [config.class_b.min_cutoff_energy_gev, 500.0],
            config.class_b.min_curvature_sigma,
            y_top,
            color="#1b9e77",
            alpha=0.07,
            zorder=0,
        )
        _scatter_populations(
            ax2,
            cutoff_val,
            plec_curv,
            table,
            valid=valid2,
            show_known=config.plotting.show_known_populations,
        )
        ax2.axvline(
            config.class_b.min_cutoff_energy_gev, color="#1b9e77", linestyle="--", linewidth=1.3
        )
        ax2.axhline(
            config.class_b.min_curvature_sigma, color="#374151", linestyle="--", linewidth=1.2
        )
        ax2.set_xscale("log")
        ax2.set_xlim(0.05, 500.0)
        ax2.set_ylim(-0.3, y_top)
        ax2.set_xlabel(
            "PLEC_EPeak [GeV] (SED Peak)" if is_epeak else "Derived PLEC4 E_c [GeV]",
            fontweight="bold",
        )
        ax2.set_ylabel("PLEC_SigCurv [σ]", fontweight="bold")
        ax2.set_title("Cutoff Energy Scale vs Curvature Significance", fontweight="bold", pad=10)
        ax2.grid(True, which="both", linestyle=":", alpha=0.45)
        ax2.spines["top"].set_visible(False)
        ax2.spines["right"].set_visible(False)
        if ax2.get_legend_handles_labels()[0]:
            ax2.legend(loc="upper right", fontsize=10.0)

        fig.suptitle(
            f"{cat_name} Spectral Diagnostics (Class A & Class B)",
            fontsize=15.5,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)


def plot_variability_signif(
    table: Any,
    cutflow_payload: Mapping[str, Any],
    config: CatalogWorkflowConfig,
    dest: Path,
    *,
    dpi: int = 200,
    fmt: str = "png",
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Plot Variability_Index vs Signif_Avg with steady and significance thresholds."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat_name = str(cutflow_payload.get("catalog_name") or config.catalog.source)
    var_thr = float(
        cutflow_payload.get("variability_threshold") or config.variability.max_variability_index
    )
    sig = col_as_float(table, "Signif_Avg")
    var = col_as_float(table, "Variability_Index")
    valid = np.isfinite(sig) & (sig > 0.0) & np.isfinite(var) & (var > 0.0)

    with plt.rc_context(_PUB_RC):
        fig, ax = plt.subplots(figsize=(9.8, 6.8))
        _scatter_populations(
            ax, sig, var, table, valid=valid, show_known=config.plotting.show_known_populations
        )
        ax.axvline(
            config.significance.min_signif_avg,
            color="#374151",
            linestyle="--",
            linewidth=1.3,
            label=f"Signif_Avg = {config.significance.min_signif_avg:g}σ",
        )
        ax.axhline(
            var_thr,
            color="#c0392b",
            linestyle="--",
            linewidth=1.4,
            label=f"Steady threshold = {var_thr:.2f}",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Signif_Avg [σ]", fontweight="bold")
        ax.set_ylabel("Variability_Index", fontweight="bold")
        ax.set_title(
            f"{cat_name} Variability vs Average Significance",
            fontsize=14.5,
            fontweight="bold",
            pad=12,
        )
        ax.grid(True, which="both", linestyle=":", alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper left", fontsize=10.2)
        return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)


def plot_sed_gallery(
    table: Any,
    config: CatalogWorkflowConfig,
    dest: Path,
    *,
    dpi: int = 200,
    fmt: str = "png",
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> Path:
    """Plot catalog multi-band SEDs (``nuFnu_Band``) for top Class A / Class B candidates."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cat_name = str(table.meta.get("CATNAME") or config.catalog.source)
    subset = filter_and_sort_rows(
        table,
        classes=("A", "B"),
        sort_by=config.plotting.sed_sort_by,
        top_n=config.plotting.max_sed_candidates,
    )

    n_cand = len(subset)
    with plt.rc_context(_PUB_RC):
        if n_cand == 0 or "nuFnu_Band" not in subset.colnames or "Flux_Band" not in subset.colnames:
            fig, ax = plt.subplots(figsize=(8.0, 3.8))
            ax.axis("off")
            msg = (
                "No Class A / Class B candidates passed selection."
                if n_cand == 0
                else "Catalog table does not include nuFnu_Band / Flux_Band columns."
            )
            ax.text(0.5, 0.5, msg, ha="center", va="center", fontsize=12.5, color="#4b5563")
            ax.set_title(f"{cat_name} Catalog SED Gallery", fontsize=14.0, fontweight="bold")
            return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)

        ebounds = parse_energy_bounds_from_meta(subset)
        e_lo = np.array([lo for lo, _ in ebounds], dtype=float)
        e_hi = np.array([hi for _, hi in ebounds], dtype=float)
        e_mid = np.sqrt(e_lo * e_hi)

        ncols = min(4, n_cand)
        nrows = math.ceil(n_cand / ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 3.6 * nrows), sharex=True)
        axes_flat = list(np.ravel(axes)) if n_cand > 1 else [axes]

        sig_arr = col_as_float(subset, "Signif_Avg")
        pl_arr = col_as_float(subset, "PL_Index")
        ep_arr = col_as_float(subset, "plec_epeak_gev")
        zmin_arr = col_as_float(subset, "la_palma_zmin_deg")
        names = decode_string_column(subset["Source_Name"])
        classes = decode_string_column(subset["dm_class"])

        for idx, ax in enumerate(axes_flat):
            if idx >= n_cand:
                ax.axis("off")
                continue

            row = subset[idx]
            color = "#d95f02" if classes[idx] == "A" else "#1b9e77"
            nf = np.asarray(row["nuFnu_Band"], dtype=float)
            fl = np.asarray(row["Flux_Band"], dtype=float)
            n_b = min(len(e_mid), len(nf), len(fl))
            unc = (
                np.asarray(row["Unc_Flux_Band"], dtype=float)[:n_b]
                if "Unc_Flux_Band" in subset.colnames
                else None
            )
            sts = (
                np.asarray(row["Sqrt_TS_Band"], dtype=float)[:n_b]
                if "Sqrt_TS_Band" in subset.colnames
                else None
            )

            det: list[tuple[float, float, float, float, float, float]] = []
            uls: list[tuple[float, float]] = []
            for b_i in range(n_b):
                if not (
                    math.isfinite(nf[b_i])
                    and nf[b_i] > 0
                    and math.isfinite(fl[b_i])
                    and fl[b_i] > 0
                ):
                    continue
                lo_err = hi_err = 0.0
                is_ul = False
                if unc is not None and unc.ndim == 2 and unc.shape[1] >= 2:
                    u_lo, u_hi = float(unc[b_i, 0]), float(unc[b_i, 1])
                    if not math.isfinite(u_lo):
                        pad = 2.0 * u_hi if math.isfinite(u_hi) and u_hi > 0 else 0.0
                        uls.append((e_mid[b_i], nf[b_i] * max((fl[b_i] + pad) / fl[b_i], 1.0)))
                        is_ul = True
                    else:
                        lo_err = min(abs(u_lo) / fl[b_i] * nf[b_i], nf[b_i] * 0.95)
                        hi_err = abs(u_hi) / fl[b_i] * nf[b_i] if math.isfinite(u_hi) else lo_err
                if not is_ul and sts is not None and math.isfinite(sts[b_i]) and sts[b_i] < 2.0:
                    uls.append((e_mid[b_i], nf[b_i] + hi_err))
                    is_ul = True
                if not is_ul:
                    det.append(
                        (
                            e_mid[b_i],
                            nf[b_i],
                            e_mid[b_i] - e_lo[b_i],
                            e_hi[b_i] - e_mid[b_i],
                            lo_err,
                            hi_err,
                        )
                    )

            if det:
                d = np.array(det)
                ax.errorbar(
                    d[:, 0],
                    d[:, 1],
                    xerr=[d[:, 2], d[:, 3]],
                    yerr=[d[:, 4], d[:, 5]],
                    fmt="o",
                    markersize=5.5,
                    color=color,
                    ecolor=color,
                    elinewidth=1.2,
                    capsize=2.5,
                    zorder=4,
                )
            if uls:
                u_arr = np.array(uls)
                ax.errorbar(
                    u_arr[:, 0],
                    u_arr[:, 1],
                    yerr=u_arr[:, 1] * 0.35,
                    uplims=True,
                    fmt="v",
                    markersize=4.8,
                    color="#6b7280",
                    ecolor="#6b7280",
                    elinewidth=1.0,
                    alpha=0.85,
                )

            ax.axvline(10.0, color="#374151", linestyle="--", linewidth=0.95, alpha=0.75)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(0.04, 1200.0)
            ax.grid(True, which="both", linestyle=":", alpha=0.4)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.set_title(
                f"[{classes[idx]}] {names[idx]}", fontsize=10.8, color=color, fontweight="bold"
            )
            ep_str = f"Ep={ep_arr[idx]:.1f} GeV" if math.isfinite(ep_arr[idx]) else "Ep=--"
            ax.text(
                0.04,
                0.05,
                (
                    f"Sig={sig_arr[idx]:.1f}σ  Γ={pl_arr[idx]:.2f}\n"
                    f"{ep_str}  zmin={zmin_arr[idx]:.0f}°"
                ),
                transform=ax.transAxes,
                fontsize=9.2,
                va="bottom",
                ha="left",
                bbox={
                    "boxstyle": "round,pad=0.28",
                    "facecolor": "white",
                    "alpha": 0.88,
                    "edgecolor": "#d1d5db",
                },
            )
            if idx % ncols == 0:
                ax.set_ylabel(r"$E^2 dN/dE$ [erg cm$^{-2}$ s$^{-1}$]", fontsize=10.5)
            if idx >= (nrows - 1) * ncols:
                ax.set_xlabel("Energy [GeV]", fontsize=10.5)

        fig.suptitle(
            f"{cat_name} Top {n_cand} Candidates Catalog SEDs "
            f"(sorted by {config.plotting.sed_sort_by})",
            fontsize=15.0,
            fontweight="bold",
            y=1.01,
        )
        fig.tight_layout()
        return _save_and_close(fig, dest, dpi=dpi, fmt=fmt, temp_path_fn=temp_path_fn)


def generate_catalog_plots(
    selection_table: Any,
    cutflow_payload: Mapping[str, Any],
    config: CatalogWorkflowConfig,
    plots_dir: Path,
    *,
    temp_path_fn: Callable[[Path], Path] | None = None,
) -> dict[str, Path]:
    """Generate all five decoupled Stage 0 diagnostic plots."""
    paths = expected_plot_paths(plots_dir, config.plotting.format)
    kw = {"dpi": config.plotting.dpi, "fmt": config.plotting.format, "temp_path_fn": temp_path_fn}

    plot_cutflow(cutflow_payload, paths["cutflow"], **kw)
    plot_skymap(selection_table, config, paths["skymap"], **kw)
    plot_spectral_plane(selection_table, config, paths["spectral"], **kw)
    plot_variability_signif(selection_table, cutflow_payload, config, paths["variability"], **kw)
    plot_sed_gallery(selection_table, config, paths["sed_gallery"], **kw)
    return paths
