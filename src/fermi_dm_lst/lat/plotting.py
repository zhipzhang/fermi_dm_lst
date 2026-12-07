"""Read-only diagnostic plotting for Stage 2 (``fermi_dm_lst.lat``) products."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig, met_to_utc
from fermi_dm_lst.init.manifests import atomic_write_json, utc_now_iso
from fermi_dm_lst.lat.config import LatWorkflowConfig
from fermi_dm_lst.lat.runtime import is_finite_number
from fermi_dm_lst.lat.state import lat_target_dir_for


def _import_pyplot() -> Any:
    """Lazily configure the headless Agg backend and return ``matplotlib.pyplot``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _read_json_if_present(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _finite_or_none(value: Any) -> float | None:
    return float(value) if is_finite_number(value) else None


def _format_ul_label(ul_confidence: Any) -> str:
    conf = _finite_or_none(ul_confidence)
    effective = conf if (conf is not None and 0.0 < conf < 1.0) else 0.95
    pct = effective * 100.0
    if math.isclose(pct, round(pct), rel_tol=0.0, abs_tol=1e-6):
        return f"{int(round(pct))}% UL"
    return f"{pct:g}% UL"


def _format_energy_threshold(energy_mev: float) -> str:
    if energy_mev >= 1000.0:
        gev = energy_mev / 1000.0
        return f"{gev:g} GeV"
    return f"{energy_mev:g} MeV"


def _resolve_step_file(raw_path: Any, step_dir: Path, fallback_name: Any = None) -> Path | None:
    for candidate_raw in (raw_path, fallback_name):
        if not isinstance(candidate_raw, str) or not candidate_raw.strip():
            continue
        candidate = Path(candidate_raw.strip())
        if candidate.is_file():
            return candidate
        in_step = step_dir / candidate.name
        if in_step.is_file():
            return in_step
    return None


def _sky_offsets_arcmin(
    ra_deg: float, dec_deg: float, ref_ra_deg: float, ref_dec_deg: float
) -> tuple[float, float]:
    dra = ((float(ra_deg) - float(ref_ra_deg) + 180.0) % 360.0) - 180.0
    dx_arcmin = dra * math.cos(math.radians(float(ref_dec_deg))) * 60.0
    dy_arcmin = (float(dec_deg) - float(ref_dec_deg)) * 60.0
    return dx_arcmin, dy_arcmin


def _save_figure(fig: Any, out_path: Path, plt: Any) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out_path


def _open_fits_2d_and_wcs(fits_path: Path) -> tuple[Any, Any | None]:
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    with fits.open(fits_path) as hdul:
        if len(hdul) == 0 or hdul[0].data is None:
            raise ValueError(f"FITS file {fits_path} has no primary image data.")
        data = np.asarray(hdul[0].data, dtype=float)
        while data.ndim > 2 and data.shape[0] == 1:
            data = data[0]
        if data.ndim != 2 or data.size == 0:
            raise ValueError(f"FITS file {fits_path} primary HDU is not a 2D image.")
        try:
            wcs = WCS(hdul[0].header)
            if not getattr(wcs, "has_celestial", False):
                wcs = None
        except Exception:
            wcs = None
    return data, wcs


def _world_to_pixel_celestial(
    wcs: Any, ra_deg: float, dec_deg: float
) -> tuple[float, float] | None:
    if wcs is None or not getattr(wcs, "has_celestial", False):
        return None
    from astropy.coordinates import SkyCoord

    coord = SkyCoord(float(ra_deg), float(dec_deg), unit="deg", frame="icrs")
    px, py = wcs.celestial.world_to_pixel(coord)
    px_f, py_f = float(px), float(py)
    if math.isfinite(px_f) and math.isfinite(py_f):
        return px_f, py_f
    return None


def _add_sky_subplot(fig: Any, nrows: int, ncols: int, index: int, wcs: Any | None) -> Any:
    if wcs is not None and getattr(wcs, "has_celestial", False):
        try:
            return fig.add_subplot(nrows, ncols, index, projection=wcs.celestial)
        except Exception:
            pass
    return fig.add_subplot(nrows, ncols, index)


def _draw_loc_contour(
    ax: Any,
    *,
    center: tuple[float, float],
    radius_deg: float | None,
    semimajor_deg: float | None,
    semiminor_deg: float | None,
    pos_err_deg: float | None,
    pos_angle_deg: float | None,
    color: str,
    linestyle: str,
    label: str | None = None,
) -> float:
    from matplotlib.patches import Circle, Ellipse

    if radius_deg is None or radius_deg <= 0.0:
        return 0.0
    r_arcmin = radius_deg * 60.0
    if (
        semimajor_deg is not None
        and semimajor_deg > 0.0
        and semiminor_deg is not None
        and semiminor_deg > 0.0
    ):
        ref = (
            pos_err_deg
            if (pos_err_deg is not None and pos_err_deg > 0.0)
            else math.sqrt(semimajor_deg * semiminor_deg)
        )
        a_arcmin = r_arcmin * (semimajor_deg / ref)
        b_arcmin = r_arcmin * (semiminor_deg / ref)
        # In tangent-plane axes with +x East (inverted) and +y North, PA East of North is -PA.
        patch = Ellipse(
            center,
            width=2.0 * b_arcmin,
            height=2.0 * a_arcmin,
            angle=-(pos_angle_deg or 0.0),
            fill=False,
            edgecolor=color,
            linestyle=linestyle,
            linewidth=1.5,
            label=label,
        )
        max_extent = max(a_arcmin, b_arcmin)
    else:
        patch = Circle(
            center,
            radius=r_arcmin,
            fill=False,
            edgecolor=color,
            linestyle=linestyle,
            linewidth=1.5,
            label=label,
        )
        max_extent = r_arcmin
    ax.add_patch(patch)
    return max_extent


def plot_localization(target_dir: Path, plots_dir: Path) -> Path | None:
    """Plot primary localization contours, catalog position, and optional overlays."""
    loc_data = _read_json_if_present(target_dir / "02_localize" / "localization.json")
    if loc_data is None:
        return None

    primary = loc_data["primary"] if isinstance(loc_data.get("primary"), Mapping) else loc_data
    ra0 = _finite_or_none(primary.get("ra"))
    if ra0 is None:
        ra0 = _finite_or_none(loc_data.get("ra"))
    dec0 = _finite_or_none(primary.get("dec"))
    if dec0 is None:
        dec0 = _finite_or_none(loc_data.get("dec"))
    if ra0 is None or dec0 is None:
        return None

    def _loc_float(key: str) -> float | None:
        val = _finite_or_none(primary.get(key))
        return val if val is not None else _finite_or_none(loc_data.get(key))

    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    ax.plot(
        0.0,
        0.0,
        marker="+",
        markersize=11,
        markeredgewidth=2.0,
        color="#1f77b4",
        label="Primary loc.",
    )

    semimajor = _loc_float("pos_err_semimajor")
    semiminor = _loc_float("pos_err_semiminor")
    pos_err = _loc_float("pos_err")
    pos_angle = _loc_float("pos_angle")
    extent_arcmin = 2.0
    for cl_label, key, ls in (
        ("r68", "pos_r68", "-"),
        ("r95", "pos_r95", "--"),
        ("r99", "pos_r99", ":"),
    ):
        radius_deg = _loc_float(key)
        drawn_ext = _draw_loc_contour(
            ax,
            center=(0.0, 0.0),
            radius_deg=radius_deg,
            semimajor_deg=semimajor,
            semiminor_deg=semiminor,
            pos_err_deg=pos_err,
            pos_angle_deg=pos_angle,
            color="#1f77b4",
            linestyle=ls,
            label=f"Primary {cl_label}" if radius_deg is not None else None,
        )
        extent_arcmin = max(extent_arcmin, drawn_ext * 1.35)

    ra_pre = _loc_float("ra_preloc")
    dec_pre = _loc_float("dec_preloc")
    if ra_pre is not None and dec_pre is not None:
        dx_pre, dy_pre = _sky_offsets_arcmin(ra_pre, dec_pre, ra0, dec0)
        ax.plot(
            dx_pre,
            dy_pre,
            marker="*",
            markersize=10,
            linestyle="none",
            color="#2ca02c",
            label="Catalog / preloc",
        )
        extent_arcmin = max(extent_arcmin, max(abs(dx_pre), abs(dy_pre)) * 1.25)

    he = loc_data.get("high_energy")
    if isinstance(he, Mapping) and he.get("fit_success") is True and he.get("fit_inbounds") is True:
        he_ra = _finite_or_none(he.get("ra"))
        he_dec = _finite_or_none(he.get("dec"))
        if he_ra is not None and he_dec is not None:
            dx_he, dy_he = _sky_offsets_arcmin(he_ra, he_dec, ra0, dec0)
            ax.plot(
                dx_he,
                dy_he,
                marker="x",
                markersize=8,
                markeredgewidth=2.0,
                linestyle="none",
                color="#d62728",
                label=">10 GeV loc.",
            )
            he_r95 = _finite_or_none(he.get("pos_r95"))
            he_r68 = _finite_or_none(he.get("pos_r68"))
            he_radius = he_r95 if he_r95 is not None else he_r68
            he_label = ">10 GeV r95" if he_r95 is not None else ">10 GeV r68"
            he_ext = _draw_loc_contour(
                ax,
                center=(dx_he, dy_he),
                radius_deg=he_radius,
                semimajor_deg=_finite_or_none(he.get("pos_err_semimajor")),
                semiminor_deg=_finite_or_none(he.get("pos_err_semiminor")),
                pos_err_deg=_finite_or_none(he.get("pos_err")),
                pos_angle_deg=_finite_or_none(he.get("pos_angle")),
                color="#d62728",
                linestyle="-.",
                label=he_label if he_radius is not None else None,
            )
            extent_arcmin = max(extent_arcmin, (max(abs(dx_he), abs(dy_he)) + he_ext) * 1.2)

    ext_data = _read_json_if_present(target_dir / "03_extension" / "extension.json")
    if ext_data is not None and ext_data.get("is_extended") is True:
        ext_width_deg = _finite_or_none(ext_data.get("spatial_width"))
        best_pos = ext_data.get("best_position") or ext_data.get("position") or {}
        ext_ra = _finite_or_none(best_pos.get("ra")) if isinstance(best_pos, Mapping) else None
        ext_dec = _finite_or_none(best_pos.get("dec")) if isinstance(best_pos, Mapping) else None
        if ext_ra is None or ext_dec is None:
            ext_dx, ext_dy = 0.0, 0.0
        else:
            ext_dx, ext_dy = _sky_offsets_arcmin(ext_ra, ext_dec, ra0, dec0)
        if ext_width_deg is not None and ext_width_deg > 0.0:
            ext_model = str(ext_data.get("spatial_model") or "Extended")
            ext_arcmin = _draw_loc_contour(
                ax,
                center=(ext_dx, ext_dy),
                radius_deg=ext_width_deg,
                semimajor_deg=None,
                semiminor_deg=None,
                pos_err_deg=None,
                pos_angle_deg=None,
                color="#9467bd",
                linestyle="--",
                label=f"{ext_model} ({ext_width_deg:.3f}°)",
            )
            extent_arcmin = max(extent_arcmin, (max(abs(ext_dx), abs(ext_dy)) + ext_arcmin) * 1.15)

    photons_data = _read_json_if_present(target_dir / "07_photons" / "high_energy_photons.json")
    if photons_data is not None and isinstance(photons_data.get("photons"), Sequence):
        px_list: list[float] = []
        py_list: list[float] = []
        prob_list: list[float] = []
        for row in photons_data["photons"]:
            if not isinstance(row, Mapping):
                continue
            energy_mev = _finite_or_none(row.get("energy_mev"))
            p_ra = _finite_or_none(row.get("ra"))
            p_dec = _finite_or_none(row.get("dec"))
            if energy_mev is None or energy_mev < 10000.0 or p_ra is None or p_dec is None:
                continue
            dx_p, dy_p = _sky_offsets_arcmin(p_ra, p_dec, ra0, dec0)
            px_list.append(dx_p)
            py_list.append(dy_p)
            prob = _finite_or_none(row.get("target_prob"))
            prob_list.append(prob if prob is not None else 0.0)
        if px_list:
            sc = ax.scatter(
                px_list,
                py_list,
                c=prob_list,
                cmap="plasma",
                vmin=0.0,
                vmax=1.0,
                s=[30.0 + 70.0 * max(0.0, min(1.0, p)) for p in prob_list],
                edgecolors="black",
                linewidths=0.6,
                alpha=0.85,
                zorder=4,
                label=">10 GeV photons",
            )
            cbar = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
            cbar.set_label("Target probability")

    ax.set_xlim(extent_arcmin, -extent_arcmin)
    ax.set_ylim(-extent_arcmin, extent_arcmin)
    ax.set_aspect("equal", adjustable="box")
    ax.axhline(0.0, color="0.8", linewidth=0.7, zorder=0)
    ax.axvline(0.0, color="0.8", linewidth=0.7, zorder=0)
    ax.set_xlabel(r"$\Delta\mathrm{RA}\cos(\mathrm{Dec})$ [arcmin]")
    ax.set_ylabel(r"$\Delta\mathrm{Dec}$ [arcmin]")
    source_name = str(loc_data.get("source_name") or loc_data.get("target_id") or "")
    ax.set_title(f"{source_name} Localization (RA={ra0:.4f}°, Dec={dec0:.4f}°)")
    ax.grid(True, linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=8, framealpha=0.9)
    return _save_figure(fig, plots_dir / "localization.png", plt)


def _extract_sed_energies_mev(sed_data: Mapping[str, Any]) -> list[float] | None:
    e_ctr = sed_data.get("e_ctr") or sed_data.get("e_ref")
    if isinstance(e_ctr, Sequence) and not isinstance(e_ctr, (str, bytes)):
        vals = [_finite_or_none(v) for v in e_ctr]
        if any(v is not None for v in vals):
            return [v if v is not None else math.nan for v in vals]
    loge_ctr = sed_data.get("loge_ctr")
    if isinstance(loge_ctr, Sequence) and not isinstance(loge_ctr, (str, bytes)):
        return [10.0 ** float(v) if is_finite_number(v) else math.nan for v in loge_ctr]
    e_min = sed_data.get("e_min")
    e_max = sed_data.get("e_max")
    if isinstance(e_min, Sequence) and isinstance(e_max, Sequence):
        return [
            math.sqrt(float(lo) * float(hi))
            if (is_finite_number(lo) and is_finite_number(hi) and float(lo) > 0 and float(hi) > 0)
            else math.nan
            for lo, hi in zip(e_min, e_max, strict=False)
        ]
    loge_bins = sed_data.get("loge_bins")
    if isinstance(loge_bins, Sequence) and len(loge_bins) >= 2:
        return [
            10.0 ** (0.5 * (float(lo) + float(hi)))
            if (is_finite_number(lo) and is_finite_number(hi))
            else math.nan
            for lo, hi in zip(loge_bins[:-1], loge_bins[1:], strict=False)
        ]
    return None


def plot_sed(target_dir: Path, plots_dir: Path) -> Path | None:
    """Plot broadband SED points, dynamic-CL upper limits, and optional bowtie."""
    sed_data = _read_json_if_present(target_dir / "04_spectrum" / "sed.json")
    if sed_data is None:
        return None
    energies_mev = _extract_sed_energies_mev(sed_data)
    if not energies_mev:
        return None

    spec_data = _read_json_if_present(target_dir / "04_spectrum" / "spectrum.json")
    raw_thresh = sed_data.get("ul_ts_threshold")
    ts_threshold = (
        float(raw_thresh) if (raw_thresh is not None and is_finite_number(raw_thresh)) else 4.0
    )
    ul_label = _format_ul_label(sed_data.get("ul_confidence"))

    def _seq(key: str) -> Sequence[Any] | None:
        val = sed_data.get(key)
        return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else None

    e_min_seq, e_max_seq = _seq("e_min"), _seq("e_max")
    e2dnde_seq = _seq("e2dnde")
    err_seq, err_lo_seq, err_hi_seq = (
        _seq("e2dnde_err"),
        _seq("e2dnde_err_lo"),
        _seq("e2dnde_err_hi"),
    )
    ul_seq, ul95_seq = _seq("e2dnde_ul"), _seq("e2dnde_ul95")
    ts_seq, is_ul_seq = _seq("ts"), _seq("is_upper_limit")

    det_x: list[float] = []
    det_y: list[float] = []
    det_yerr_lo: list[float] = []
    det_yerr_hi: list[float] = []
    det_xerr_lo: list[float] = []
    det_xerr_hi: list[float] = []
    ul_x: list[float] = []
    ul_y: list[float] = []
    ul_xerr_lo: list[float] = []
    ul_xerr_hi: list[float] = []

    for idx, e_mev in enumerate(energies_mev):
        if not math.isfinite(e_mev) or e_mev <= 0.0:
            continue
        e_gev = e_mev / 1000.0
        lo_mev = (
            _finite_or_none(e_min_seq[idx])
            if e_min_seq is not None and idx < len(e_min_seq)
            else None
        )
        hi_mev = (
            _finite_or_none(e_max_seq[idx])
            if e_max_seq is not None and idx < len(e_max_seq)
            else None
        )
        dx_lo = (e_gev - lo_mev / 1000.0) if (lo_mev is not None and lo_mev > 0.0) else 0.0
        dx_hi = (hi_mev / 1000.0 - e_gev) if (hi_mev is not None and hi_mev > 0.0) else 0.0

        explicit_ul = is_ul_seq[idx] if is_ul_seq is not None and idx < len(is_ul_seq) else None
        if explicit_ul is not None:
            is_ul = bool(explicit_ul)
        else:
            ts_val = (
                _finite_or_none(ts_seq[idx]) if ts_seq is not None and idx < len(ts_seq) else None
            )
            is_ul = ts_val is None or ts_val < ts_threshold

        if not is_ul:
            y_val = (
                _finite_or_none(e2dnde_seq[idx])
                if e2dnde_seq is not None and idx < len(e2dnde_seq)
                else None
            )
            if y_val is not None and y_val > 0.0:
                elo = (
                    _finite_or_none(err_lo_seq[idx])
                    if err_lo_seq is not None and idx < len(err_lo_seq)
                    else None
                )
                ehi = (
                    _finite_or_none(err_hi_seq[idx])
                    if err_hi_seq is not None and idx < len(err_hi_seq)
                    else None
                )
                esym = (
                    _finite_or_none(err_seq[idx])
                    if err_seq is not None and idx < len(err_seq)
                    else None
                )
                y_lo = elo if elo is not None else (esym if esym is not None else 0.0)
                y_hi = ehi if ehi is not None else (esym if esym is not None else 0.0)
                y_lo = min(max(0.0, y_lo), 0.99 * y_val)
                det_x.append(e_gev)
                det_y.append(y_val)
                det_yerr_lo.append(y_lo)
                det_yerr_hi.append(max(0.0, y_hi))
                det_xerr_lo.append(max(0.0, dx_lo))
                det_xerr_hi.append(max(0.0, dx_hi))
                continue

        ul_val = _finite_or_none(ul_seq[idx]) if ul_seq is not None and idx < len(ul_seq) else None
        if ul_val is None and ul95_seq is not None and idx < len(ul95_seq):
            ul_val = _finite_or_none(ul95_seq[idx])
        if ul_val is not None and ul_val > 0.0:
            ul_x.append(e_gev)
            ul_y.append(ul_val)
            ul_xerr_lo.append(max(0.0, dx_lo))
            ul_xerr_hi.append(max(0.0, dx_hi))

    bowtie = sed_data.get("bowtie")
    bt_e_gev: list[float] = []
    bt_nom: list[float] = []
    bt_lo: list[float] = []
    bt_hi: list[float] = []
    if isinstance(bowtie, Mapping):
        bt_e = bowtie.get("energies")
        if bt_e is None and isinstance(bowtie.get("log_energies"), Sequence):
            bt_e = [
                10.0 ** float(v) if is_finite_number(v) else math.nan
                for v in bowtie["log_energies"]
            ]
        bt_dnde = bowtie.get("dnde")
        bt_dnde_lo = bowtie.get("dnde_lo")
        bt_dnde_hi = bowtie.get("dnde_hi")
        bt_dnde_err = bowtie.get("dnde_err")
        if isinstance(bt_e, Sequence) and isinstance(bt_dnde, Sequence):
            for idx, (e_raw, d_raw) in enumerate(zip(bt_e, bt_dnde, strict=False)):
                e_mev = _finite_or_none(e_raw)
                d_val = _finite_or_none(d_raw)
                if e_mev is None or e_mev <= 0.0 or d_val is None or d_val <= 0.0:
                    continue
                d_lo = (
                    _finite_or_none(bt_dnde_lo[idx])
                    if isinstance(bt_dnde_lo, Sequence) and idx < len(bt_dnde_lo)
                    else None
                )
                d_hi = (
                    _finite_or_none(bt_dnde_hi[idx])
                    if isinstance(bt_dnde_hi, Sequence) and idx < len(bt_dnde_hi)
                    else None
                )
                if d_lo is None or d_hi is None:
                    d_err = (
                        _finite_or_none(bt_dnde_err[idx])
                        if isinstance(bt_dnde_err, Sequence) and idx < len(bt_dnde_err)
                        else None
                    )
                    if d_err is not None:
                        d_lo = max(1e-30, d_val - d_err)
                        d_hi = d_val + d_err
                e2 = e_mev * e_mev
                bt_e_gev.append(e_mev / 1000.0)
                bt_nom.append(e2 * d_val)
                bt_lo.append(e2 * d_lo if (d_lo is not None and d_lo > 0.0) else e2 * d_val)
                bt_hi.append(e2 * d_hi if (d_hi is not None and d_hi > 0.0) else e2 * d_val)

    if not det_x and not ul_x and not bt_e_gev:
        return None

    plt = _import_pyplot()
    fig, ax = plt.subplots(figsize=(7.5, 5.2))
    if bt_e_gev:
        ax.fill_between(bt_e_gev, bt_lo, bt_hi, color="#1f77b4", alpha=0.22, label="Model bowtie")
        ax.plot(bt_e_gev, bt_nom, color="#1f77b4", linewidth=1.4)
    if det_x:
        ax.errorbar(
            det_x,
            det_y,
            yerr=[det_yerr_lo, det_yerr_hi],
            xerr=[det_xerr_lo, det_xerr_hi] if any(det_xerr_lo) or any(det_xerr_hi) else None,
            fmt="o",
            color="black",
            markersize=5.5,
            capsize=2.5,
            label="Detected SED bins",
            zorder=4,
        )
    if ul_x:
        ax.errorbar(
            ul_x,
            ul_y,
            yerr=[0.35 * y for y in ul_y],
            xerr=[ul_xerr_lo, ul_xerr_hi] if any(ul_xerr_lo) or any(ul_xerr_hi) else None,
            fmt="v",
            uplims=True,
            color="#d62728",
            markersize=5.5,
            capsize=2.5,
            label=ul_label,
            zorder=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Energy [GeV]")
    ax.set_ylabel(r"$E^2\,\mathrm{d}N/\mathrm{d}E\ [\mathrm{MeV\ cm^{-2}\ s^{-1}}]$")

    source_name = str(sed_data.get("source_name") or sed_data.get("target_id") or "")
    spec_type = sed_data.get("spectrum_type")
    ts_curv = None
    if spec_data is not None:
        if spec_type is None and isinstance(spec_data.get("source_summary"), Mapping):
            spec_type = spec_data["source_summary"].get("spectrum_type")
        curv = spec_data.get("curvature")
        if isinstance(curv, Mapping):
            ts_curv = _finite_or_none(curv.get("ts_curv"))
            if ts_curv is None:
                ts_curv = _finite_or_none(curv.get("lp_ts_curv"))
    subtitle_parts: list[str] = []
    if spec_type:
        subtitle_parts.append(f"Model: {spec_type}")
    if ts_curv is not None:
        subtitle_parts.append(f"TS_curv = {ts_curv:.2f}")
    title = f"{source_name} Spectral Energy Distribution"
    if subtitle_parts:
        title += "\n" + " | ".join(subtitle_parts)
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.4)
    ax.legend(loc="best", fontsize=9)
    return _save_figure(fig, plots_dir / "sed.png", plt)


def plot_tsmaps(target_dir: Path, plots_dir: Path) -> Path | None:
    """Plot residual and target-excluded multi-index TS maps from FITS outputs."""
    step_dir = target_dir / "05_tsmap"
    tsmap_data = _read_json_if_present(step_dir / "tsmap.json")
    if tsmap_data is None:
        tsmap_data = _read_json_if_present(step_dir / "tsmap_summary.json")
    if tsmap_data is None:
        return None

    panels: list[tuple[str, Path, float | None, float | None]] = []
    outputs = tsmap_data.get("outputs") if isinstance(tsmap_data.get("outputs"), Mapping) else {}

    res_entry = tsmap_data.get("residual")
    if isinstance(res_entry, Mapping):
        res_fits = _resolve_step_file(
            res_entry.get("fits") or outputs.get("residual_tsmap_fits"),
            step_dir,
            res_entry.get("file"),
        )
        if res_fits is not None:
            res_idx = _finite_or_none(res_entry.get("index"))
            if res_idx is None:
                res_idx = _finite_or_none(tsmap_data.get("residual_index"))
            panels.append(
                (
                    "Residual TS",
                    res_fits,
                    res_idx,
                    _finite_or_none(res_entry.get("peak_ts")),
                )
            )
    elif outputs.get("residual_tsmap_fits") is not None:
        res_fits = _resolve_step_file(outputs.get("residual_tsmap_fits"), step_dir)
        if res_fits is not None:
            panels.append(
                ("Residual TS", res_fits, _finite_or_none(tsmap_data.get("residual_index")), None)
            )

    target_maps = tsmap_data.get("target_maps")
    target_outputs = (
        outputs.get("target_tsmaps") if isinstance(outputs.get("target_tsmaps"), Mapping) else {}
    )
    if isinstance(target_maps, Mapping):

        def _target_map_sort_key(kv: tuple[str, Any]) -> tuple[float, str]:
            idx = _finite_or_none(kv[1].get("index")) if isinstance(kv[1], Mapping) else None
            return (idx if idx is not None else math.inf, kv[0])

        sorted_entries = sorted(target_maps.items(), key=_target_map_sort_key)
        for prefix, entry in sorted_entries:
            if not isinstance(entry, Mapping):
                continue
            out_entry = (
                target_outputs.get(prefix)
                if isinstance(target_outputs.get(prefix), Mapping)
                else {}
            )
            fits_path = _resolve_step_file(
                entry.get("fits") or out_entry.get("fits"), step_dir, entry.get("file")
            )
            if fits_path is not None:
                panels.append(
                    (
                        "Target Excl. TS",
                        fits_path,
                        _finite_or_none(entry.get("index")),
                        _finite_or_none(entry.get("peak_ts")),
                    )
                )

    if not panels:
        return None

    pos = tsmap_data.get("position") if isinstance(tsmap_data.get("position"), Mapping) else {}
    target_ra = _finite_or_none(pos.get("ra"))
    target_dec = _finite_or_none(pos.get("dec"))

    plt = _import_pyplot()
    import numpy as np

    ncols = min(3, len(panels))
    nrows = math.ceil(len(panels) / ncols)
    fig = plt.figure(figsize=(4.8 * ncols, 4.3 * nrows))

    for panel_idx, (kind_label, fits_path, spec_idx, peak_ts) in enumerate(panels, start=1):
        data, wcs = _open_fits_2d_and_wcs(fits_path)
        ax = _add_sky_subplot(fig, nrows, ncols, panel_idx, wcs)
        finite_vals = data[np.isfinite(data)]
        vmin = 0.0 if (finite_vals.size > 0 and float(np.max(finite_vals)) > 0.0) else None
        im = ax.imshow(data, origin="lower", cmap="inferno", vmin=vmin)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="TS")

        if target_ra is not None and target_dec is not None:
            px_py = _world_to_pixel_celestial(wcs, target_ra, target_dec)
            if px_py is not None:
                ax.plot(
                    px_py[0],
                    px_py[1],
                    marker="+",
                    markersize=10,
                    markeredgewidth=1.8,
                    color="cyan",
                )
        title_parts = [kind_label]
        if spec_idx is not None:
            title_parts.append(f"idx={spec_idx:g}")
        if peak_ts is not None:
            title_parts.append(f"max={peak_ts:.1f}")
        ax.set_title(" | ".join(title_parts), fontsize=10)
        if wcs is not None:
            ax.set_xlabel("RA")
            ax.set_ylabel("Dec")
        else:
            ax.set_xlabel("Pixel X")
            ax.set_ylabel("Pixel Y")

    source_name = str(tsmap_data.get("source_name") or tsmap_data.get("target_id") or "")
    fig.suptitle(f"{source_name} Test Statistic Maps", fontsize=12, y=1.01)
    fig.tight_layout()
    return _save_figure(fig, plots_dir / "tsmaps.png", plt)


def _met_to_mpl_date(met_seconds: float) -> float:
    import matplotlib.dates as mdates

    dt = datetime.fromisoformat(met_to_utc(float(met_seconds)))
    return float(mdates.date2num(dt))


def _format_var_stats_box(band_data: Mapping[str, Any]) -> str:
    ts_var = band_data.get("ts_var") if isinstance(band_data.get("ts_var"), Mapping) else {}
    chi2_var = band_data.get("chi2_var") if isinstance(band_data.get("chi2_var"), Mapping) else {}

    def _fmt_row(name: str, stat_key: str, stats: Mapping[str, Any]) -> str:
        val = _finite_or_none(stats.get(stat_key))
        dof = stats.get("dof")
        pval = _finite_or_none(stats.get("p_value"))
        sig = _finite_or_none(stats.get("significance_sigma"))
        val_txt = f"{val:.2f}" if val is not None else "N/A"
        dof_txt = str(dof) if dof is not None else "N/A"
        p_txt = f"{pval:.2e}" if pval is not None else "N/A"
        sig_txt = f"{sig:.2f}σ" if sig is not None else "N/A"
        return f"{name}={val_txt} (dof={dof_txt}, p={p_txt}, {sig_txt})"

    return "\n".join(
        [
            _fmt_row("TS_var", "ts_var", ts_var),
            _fmt_row("χ²_var", "chi2_var", chi2_var),
        ]
    )


def plot_lightcurves(target_dir: Path, plots_dir: Path) -> Path | None:
    """Plot multi-band light curves with dynamic UL labels and variability statistics."""
    step_dir = target_dir / "06_lightcurve"
    summary = _read_json_if_present(step_dir / "lightcurve_summary.json")
    if summary is None:
        return None

    outputs = summary.get("outputs") if isinstance(summary.get("outputs"), Mapping) else {}
    bands_out = outputs.get("bands") if isinstance(outputs.get("bands"), Mapping) else {}
    bands_meta = summary.get("bands") if isinstance(summary.get("bands"), Mapping) else {}
    band_keys = list(bands_meta.keys()) or list(bands_out.keys())
    if not band_keys:
        return None

    loaded_bands: list[tuple[str, dict[str, Any]]] = []
    for band_key in band_keys:
        band_out = bands_out.get(band_key) if isinstance(bands_out.get(band_key), Mapping) else {}
        raw_json = band_out.get("lightcurve_json")
        candidates = [
            Path(raw_json) if isinstance(raw_json, str) and raw_json.strip() else None,
            step_dir / band_key / "lightcurve.json",
        ]
        band_data = next(
            (
                payload
                for cand in candidates
                if cand is not None and (payload := _read_json_if_present(cand)) is not None
            ),
            None,
        )
        if (
            band_data is not None
            and isinstance(band_data.get("bins"), Sequence)
            and band_data["bins"]
        ):
            loaded_bands.append((band_key, band_data))

    if not loaded_bands:
        return None

    photons_data = _read_json_if_present(target_dir / "07_photons" / "high_energy_photons.json")
    he_ticks_10_30: list[float] = []
    he_ticks_ge30: list[float] = []
    if photons_data is not None and isinstance(photons_data.get("photons"), Sequence):
        for row in photons_data["photons"]:
            if not isinstance(row, Mapping):
                continue
            energy_mev = _finite_or_none(row.get("energy_mev"))
            time_met = _finite_or_none(row.get("time_met"))
            if energy_mev is None or energy_mev < 10000.0 or time_met is None or time_met < 0.0:
                continue
            t_num = _met_to_mpl_date(time_met)
            if energy_mev >= 30000.0:
                he_ticks_ge30.append(t_num)
            else:
                he_ticks_10_30.append(t_num)

    plt = _import_pyplot()
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(
        len(loaded_bands),
        1,
        figsize=(9.0, 3.3 * len(loaded_bands)),
        sharex=True,
        squeeze=False,
    )

    for ax, (band_key, band_data) in zip(axes[:, 0], loaded_bands, strict=True):
        raw_conf = band_data.get("ul_confidence")
        if raw_conf is None:
            raw_conf = summary.get("ul_confidence")
        ul_label = _format_ul_label(raw_conf)

        det_t: list[float] = []
        det_f: list[float] = []
        det_ferr: list[float] = []
        det_xerr_lo: list[float] = []
        det_xerr_hi: list[float] = []
        ul_t: list[float] = []
        ul_f: list[float] = []
        ul_xerr_lo: list[float] = []
        ul_xerr_hi: list[float] = []

        for row in band_data["bins"]:
            if not isinstance(row, Mapping):
                continue
            tstart = _finite_or_none(row.get("tstart_met"))
            tend = _finite_or_none(row.get("tend_met"))
            tmid = _finite_or_none(row.get("tmid_met"))
            if tmid is None and tstart is not None and tend is not None:
                tmid = 0.5 * (tstart + tend)
            if tmid is None or tmid < 0.0:
                continue
            x_mid = _met_to_mpl_date(tmid)
            dx_lo = (
                (x_mid - _met_to_mpl_date(tstart))
                if (tstart is not None and tstart >= 0.0)
                else 0.0
            )
            dx_hi = (_met_to_mpl_date(tend) - x_mid) if (tend is not None and tend >= 0.0) else 0.0

            is_ul = bool(row.get("is_upper_limit", True))
            flux = _finite_or_none(row.get("flux"))
            if not is_ul and flux is not None:
                flux_err = _finite_or_none(row.get("flux_err"))
                det_t.append(x_mid)
                det_f.append(flux)
                det_ferr.append(flux_err if flux_err is not None else 0.0)
                det_xerr_lo.append(max(0.0, dx_lo))
                det_xerr_hi.append(max(0.0, dx_hi))
            else:
                ul_val = _finite_or_none(row.get("flux_ul"))
                if ul_val is None:
                    ul_val = _finite_or_none(row.get("flux_ul95"))
                if ul_val is not None:
                    ul_t.append(x_mid)
                    ul_f.append(ul_val)
                    ul_xerr_lo.append(max(0.0, dx_lo))
                    ul_xerr_hi.append(max(0.0, dx_hi))

        flux_const = _finite_or_none(band_data.get("flux_const"))
        y_values = det_f + ul_f + ([flux_const] if flux_const is not None else [])
        use_log = bool(y_values) and all(val > 0.0 for val in y_values)

        if flux_const is not None:
            ax.axhline(flux_const, color="0.4", linestyle="--", linewidth=1.2, label="Const. flux")
        if det_t:
            yerr_vals = [
                min(max(0.0, err), 0.99 * val) if use_log else max(0.0, err)
                for val, err in zip(det_f, det_ferr, strict=True)
            ]
            ax.errorbar(
                det_t,
                det_f,
                yerr=yerr_vals,
                xerr=[det_xerr_lo, det_xerr_hi],
                fmt="o",
                color="#1f77b4",
                markersize=5,
                capsize=2.5,
                label="Detected flux",
                zorder=4,
            )
        if ul_t:
            ul_arrow = [0.3 * abs(y) if y != 0.0 else 0.1 for y in ul_f]
            ax.errorbar(
                ul_t,
                ul_f,
                yerr=ul_arrow,
                xerr=[ul_xerr_lo, ul_xerr_hi],
                fmt="v",
                uplims=True,
                color="#d62728",
                markersize=5,
                capsize=2.5,
                label=ul_label,
                zorder=3,
            )

        for idx, t_num in enumerate(he_ticks_10_30):
            ax.axvline(
                t_num,
                color="#ff7f0e",
                linestyle=":",
                linewidth=1.1,
                alpha=0.75,
                label="10–30 GeV photon" if idx == 0 else None,
            )
        for idx, t_num in enumerate(he_ticks_ge30):
            ax.axvline(
                t_num,
                color="#9467bd",
                linestyle="-.",
                linewidth=1.3,
                alpha=0.85,
                label="≥30 GeV photon" if idx == 0 else None,
            )

        if use_log:
            ax.set_yscale("log")
        emin = _finite_or_none(band_data.get("energy_min_mev"))
        emax = _finite_or_none(band_data.get("energy_max_mev"))
        band_title = (
            f"{_format_energy_threshold(emin)} – {_format_energy_threshold(emax)}"
            if (emin is not None and emax is not None)
            else band_key
        )
        ax.set_ylabel(r"Flux [$\mathrm{cm^{-2}\ s^{-1}}$]")
        ax.set_title(band_title, loc="left", fontsize=10, fontweight="bold")
        ax.text(
            0.015,
            0.94,
            _format_var_stats_box(band_data),
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=8,
            bbox={
                "boxstyle": "round,pad=0.3",
                "facecolor": "white",
                "alpha": 0.85,
                "edgecolor": "0.7",
            },
        )
        ax.grid(True, linestyle=":", alpha=0.4)
        ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    axes[-1, 0].xaxis_date()
    axes[-1, 0].xaxis.set_major_formatter(
        mdates.AutoDateFormatter(axes[-1, 0].xaxis.get_major_locator())
    )
    axes[-1, 0].set_xlabel("UTC Time")
    source_name = str(summary.get("source_name") or summary.get("target_id") or "")
    fig.suptitle(f"{source_name} Multi-Band Light Curves", fontsize=12, y=1.01)
    fig.tight_layout()
    return _save_figure(fig, plots_dir / "lightcurves.png", plt)


def plot_photons_cmaps(target_dir: Path, plots_dir: Path) -> Path | None:
    """Plot zoomed high-energy counts maps overlaid with target-probability photons."""
    step_dir = target_dir / "07_photons"
    summary = _read_json_if_present(step_dir / "photons_summary.json")
    if summary is None:
        return None

    outputs = summary.get("outputs") if isinstance(summary.get("outputs"), Mapping) else {}
    cmaps_map = summary.get("cmaps") if isinstance(summary.get("cmaps"), Mapping) else {}
    if not cmaps_map and isinstance(outputs.get("cmaps"), Mapping):
        cmaps_map = outputs["cmaps"]

    resolved_cmaps: list[tuple[str, Mapping[str, Any], Path]] = []
    for cmap_key, entry in cmaps_map.items():
        if not isinstance(entry, Mapping):
            continue
        out_entry = (
            outputs.get("cmaps", {}).get(cmap_key, {})
            if isinstance(outputs.get("cmaps"), Mapping)
            else {}
        )
        tag = str(entry.get("tag") or cmap_key.removeprefix("cmap_"))
        fits_path = _resolve_step_file(
            entry.get("fits")
            or (out_entry.get("fits") if isinstance(out_entry, Mapping) else None),
            step_dir,
            f"cmap_{tag}.fits",
        )
        if fits_path is not None:
            resolved_cmaps.append((cmap_key, entry, fits_path))

    if not resolved_cmaps:
        return None

    photons_path = _resolve_step_file(
        outputs.get("high_energy_photons_json"), step_dir, "high_energy_photons.json"
    )
    photons_data = _read_json_if_present(photons_path or (step_dir / "high_energy_photons.json"))
    photons_list = (
        photons_data.get("photons")
        if (photons_data is not None and isinstance(photons_data.get("photons"), Sequence))
        else []
    )

    pos = summary.get("position") if isinstance(summary.get("position"), Mapping) else {}
    target_ra = _finite_or_none(pos.get("ra"))
    target_dec = _finite_or_none(pos.get("dec"))

    plt = _import_pyplot()
    fig = plt.figure(figsize=(5.0 * len(resolved_cmaps), 4.6))
    image_axes: list[Any] = []
    last_scatter = None

    for panel_idx, (cmap_key, entry, fits_path) in enumerate(resolved_cmaps, start=1):
        data, wcs = _open_fits_2d_and_wcs(fits_path)
        ax = _add_sky_subplot(fig, 1, len(resolved_cmaps), panel_idx, wcs)
        image_axes.append(ax)
        im = ax.imshow(data, origin="lower", cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Counts")

        if target_ra is not None and target_dec is not None:
            px_py = _world_to_pixel_celestial(wcs, target_ra, target_dec)
            if px_py is not None:
                ax.plot(
                    px_py[0],
                    px_py[1],
                    marker="+",
                    markersize=11,
                    markeredgewidth=2.0,
                    color="white",
                )

        emin_val = _finite_or_none(entry.get("energy_min_mev"))
        emin_mev = emin_val if emin_val is not None else 10000.0
        px_pts: list[float] = []
        py_pts: list[float] = []
        probs: list[float] = []
        if wcs is not None:
            for row in photons_list:
                if not isinstance(row, Mapping):
                    continue
                p_e = _finite_or_none(row.get("energy_mev"))
                p_ra = _finite_or_none(row.get("ra"))
                p_dec = _finite_or_none(row.get("dec"))
                if p_e is None or p_e < emin_mev or p_ra is None or p_dec is None:
                    continue
                px_py = _world_to_pixel_celestial(wcs, p_ra, p_dec)
                if px_py is None:
                    continue
                prob = _finite_or_none(row.get("target_prob"))
                px_pts.append(px_py[0])
                py_pts.append(px_py[1])
                probs.append(max(0.0, min(1.0, prob if prob is not None else 0.0)))

        if px_pts:
            last_scatter = ax.scatter(
                px_pts,
                py_pts,
                c=probs,
                cmap="plasma",
                vmin=0.0,
                vmax=1.0,
                s=[35.0 + 130.0 * p for p in probs],
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )

        total_counts = entry.get("total_counts")
        title = f"E ≥ {_format_energy_threshold(emin_mev)}"
        if total_counts is not None:
            title += f" (N={total_counts})"
        elif not title:
            title = cmap_key
        ax.set_title(title, fontsize=10)
        if wcs is not None:
            ax.set_xlabel("RA")
            ax.set_ylabel("Dec")
        else:
            ax.set_xlabel("Pixel X")
            ax.set_ylabel("Pixel Y")

    if last_scatter is not None:
        fig.colorbar(last_scatter, ax=image_axes, fraction=0.025, pad=0.04, label="Target prob")

    source_name = str(summary.get("source_name") or summary.get("target_id") or "")
    fig.suptitle(f"{source_name} High-Energy Counts Maps", fontsize=12, y=1.02)
    return _save_figure(fig, plots_dir / "photons_cmaps.png", plt)


def generate_target_plots(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Generate all available Stage 2 diagnostic plots for ``target``."""
    output_dir = config.base.paths.output_dir
    target_dir = lat_target_dir_for(output_dir, target.id)
    plots_dir = target_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    plotters = (
        ("localization", plot_localization),
        ("sed", plot_sed),
        ("tsmaps", plot_tsmaps),
        ("lightcurves", plot_lightcurves),
        ("photons_cmaps", plot_photons_cmaps),
    )

    generated: dict[str, str] = {}
    skipped: list[str] = []
    for name, plotter in plotters:
        out_path = plotter(target_dir, plots_dir)
        if out_path is not None:
            generated[name] = str(out_path)
        else:
            skipped.append(name)

    summary: dict[str, Any] = {
        "target_id": target.id,
        "target_dir": str(target_dir),
        "plots_dir": str(plots_dir),
        "updated_at": utc_now_iso(),
        "generated": generated,
        "skipped": skipped,
    }
    atomic_write_json(plots_dir / "plots_summary.json", summary)
    return summary
