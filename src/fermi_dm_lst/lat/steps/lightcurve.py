"""Step 06 (``06_lightcurve``): time-chunked light-curve extraction and variability tests."""

from __future__ import annotations

import copy
import csv
import hashlib
import io
import json
import math
import multiprocessing
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.fermitools import isolated_pfiles_env
from fermi_dm_lst.init.ltcube import ltcube_manifest_path_for
from fermi_dm_lst.init.manifests import (
    atomic_write_json,
    atomic_write_text,
    exclusive_lock,
    file_fingerprint,
    from_manifest_path,
    read_ltcube_manifest,
    utc_now_iso,
)
from fermi_dm_lst.lat.config import LatWorkflowConfig, resolve_source_name
from fermi_dm_lst.lat.preflight import resolve_diffuse_paths
from fermi_dm_lst.lat.render import build_fermipy_config, write_fermipy_config
from fermi_dm_lst.lat.runtime import (
    angular_separation_deg,
    apply_saved_spectrum,
    extract_source_summary,
    fit_roi,
    free_if_present,
    get_roi_source,
    is_finite_number,
    sanitize_for_json,
    source_field,
)
from fermi_dm_lst.lat.state import (
    TargetState,
    is_step_completed,
    lat_target_dir_for,
    load_target_state,
    save_target_state,
    step_dir_for,
)
from fermi_dm_lst.lat.steps._common import (
    energy_threshold_tag,
    load_stage1_inputs,
    record_step_failure,
    resolve_authoritative_roi_xml,
    xml_stem_for_load_xml,
)

STEP_NAME = "06_lightcurve"

_NULLABLE_METRIC_KEYS = tuple(
    "fit_status fit_quality ts npred flux flux_err flux_ul flux_ul95 "
    "eflux eflux_err eflux_ul eflux_ul95 flux_const loglike loglike_const".split()
)
_CSV_COLUMNS = (
    *"chunk_id chunk_index tstart_met tend_met tmid_met tstart_utc tend_utc".split(),
    *"energy_min_mev energy_max_mev fit_success".split(),
    *_NULLABLE_METRIC_KEYS,
    *"ul_confidence is_upper_limit error".split(),
)


@dataclass(frozen=True)
class LightcurveChunkJob:
    """Picklable self-contained specification for a single light-curve time bin."""

    chunk_id: str
    chunk_index: int
    band_tag: str
    yaml_path: Path
    chunk_result_path: Path
    source_name: str
    tstart_met: float
    tend_met: float
    tstart_utc: str
    tend_utc: str
    energy_min_mev: float
    energy_max_mev: float
    ltcube_path: Path
    active_ra_deg: float
    active_dec_deg: float
    active_morphology: dict[str, Any]
    saved_spectrum_state: dict[str, Any]
    free_neighbor_radius_deg: float
    free_neighbor_min_ts: float
    ul_ts_threshold: float
    ul_confidence: float
    optimizer: str
    min_fit_quality: int
    retries: int
    verbosity: int
    chunk_fingerprint: str
    roi_xml_path: Path | None = None
    free_galdiff_norm: bool = False
    free_isodiff_norm: bool = False
    cleanup_chunks: bool = True


def _finite_float(value: Any) -> float | None:
    return float(value) if is_finite_number(value) else None


def _sha256_fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(sanitize_for_json(dict(payload)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _chi2_p_value_and_sigma(statistic: float, dof: int) -> tuple[float | None, float | None]:
    """Return ``(p_value, significance_sigma)`` using stdlib math with SciPy fallback."""
    if dof <= 0:
        return None, None
    nonneg_stat = max(0.0, float(statistic))
    if nonneg_stat == 0.0:
        return 1.0, 0.0
    if dof == 1:
        p_value = math.erfc(math.sqrt(nonneg_stat / 2.0))
    elif dof == 2:
        p_value = math.exp(-nonneg_stat / 2.0)
    else:
        try:
            from scipy.stats import chi2

            p_value = float(chi2.sf(nonneg_stat, dof))
        except ImportError:
            half_dof, half_stat = 0.5 * dof, 0.5 * nonneg_stat
            prefactor = math.exp(
                -half_stat + half_dof * math.log(half_stat) - math.lgamma(half_dof)
            )
            if half_stat < half_dof + 1.0:
                ap, term, series_sum = half_dof, 1.0 / half_dof, 1.0 / half_dof
                while abs(term) > abs(series_sum) * 1e-15:
                    ap += 1.0
                    term *= half_stat / ap
                    series_sum += term
                p_value = 1.0 - series_sum * prefactor
            else:
                tiny = 1e-300
                coeff_b = half_stat + 1.0 - half_dof
                coeff_c, coeff_d = 1.0 / tiny, 1.0 / (coeff_b if abs(coeff_b) > tiny else tiny)
                estimate = coeff_d
                for iteration in range(1, 2000):
                    coeff_a = -iteration * (iteration - half_dof)
                    coeff_b += 2.0
                    coeff_d = 1.0 / (coeff_a * coeff_d + coeff_b or tiny)
                    coeff_c = coeff_b + coeff_a / coeff_c or tiny
                    delta = coeff_d * coeff_c
                    estimate *= delta
                    if abs(delta - 1.0) <= 1e-15:
                        break
                p_value = prefactor * estimate
    p_value = min(1.0, max(0.0, p_value))
    if p_value >= 0.5:
        return p_value, 0.0
    if p_value >= 1e-15:
        return p_value, float(NormalDist().inv_cdf(1.0 - p_value))
    half_dof, half_stat = 0.5 * dof, 0.5 * nonneg_stat
    log_p = (
        math.log(p_value)
        if p_value > 0.0
        else -half_stat + (half_dof - 1.0) * math.log(half_stat) - math.lgamma(half_dof)
    )
    two_neg_log_p = -2.0 * log_p
    sigma = math.sqrt(max(0.0, two_neg_log_p - math.log(max(1.0, 2.0 * math.pi * two_neg_log_p))))
    return p_value, float(sigma)


def compute_ts_var(
    loglikes: Sequence[float | None],
    loglikes_const: Sequence[float | None],
    flux_errs: Sequence[float | None],
    flux_const: float | None,
    *,
    systematic_error: float = 0.02,
) -> dict[str, Any]:
    """Compute the 2FGL signed likelihood-ratio variability index ``TS_var``."""
    if not (len(loglikes) == len(loglikes_const) == len(flux_errs)):
        raise ValueError("loglikes, loglikes_const, and flux_errs must have equal length.")
    if not is_finite_number(systematic_error) or float(systematic_error) < 0.0:
        raise ValueError(f"systematic_error must be finite and >= 0, got {systematic_error!r}.")

    sys_fraction = float(systematic_error)
    valid_flux_const = _finite_float(flux_const)
    sys_flux_sq = (
        (sys_fraction * valid_flux_const) ** 2
        if sys_fraction > 0.0 and valid_flux_const is not None
        else 0.0
    )
    ts_var_sum, n_valid = 0.0, 0
    for loglike_bin, loglike_const_bin, flux_err_bin in zip(
        loglikes, loglikes_const, flux_errs, strict=True
    ):
        if not is_finite_number(loglike_bin) or not is_finite_number(loglike_const_bin):
            continue
        err_sq = float(flux_err_bin) ** 2 if is_finite_number(flux_err_bin) else 0.0
        # Match fermipy/lightcurve.py:257 (err_sq=0 damps to 0 when sys_flux_sq > 0).
        factor = err_sq / (err_sq + sys_flux_sq) if sys_flux_sq > 0.0 else 1.0
        # 2FGL Eq. 4 / fermipy/lightcurve.py:246-259 sums signed bin loglike differences.
        ts_var_sum += 2.0 * factor * (float(loglike_bin) - float(loglike_const_bin))
        n_valid += 1

    dof = max(0, n_valid - 1)
    p_value, sigma = _chi2_p_value_and_sigma(ts_var_sum, dof) if n_valid >= 2 else (None, None)
    return sanitize_for_json(
        {
            "ts_var": ts_var_sum if n_valid > 0 else None,
            "dof": dof,
            "p_value": p_value,
            "significance_sigma": sigma,
            "n_valid": n_valid,
            "flux_const": valid_flux_const,
            "systematic_error": sys_fraction,
        }
    )


def compute_chi2_var(
    fluxes: Sequence[float | None],
    flux_errs: Sequence[float | None],
    is_upper_limit: Sequence[bool],
    *,
    systematic_error: float = 0.02,
) -> dict[str, Any]:
    """Compute detected-bin weighted-mean flux and Pearson chi-square variability.

    Unlike ``compute_ts_var`` (which anchors its systematic term to ``flux_const``),
    the per-bin systematic variance here scales with each detected bin's own flux.
    """
    if not (len(fluxes) == len(flux_errs) == len(is_upper_limit)):
        raise ValueError("fluxes, flux_errs, and is_upper_limit must have equal length.")
    if not is_finite_number(systematic_error) or float(systematic_error) < 0.0:
        raise ValueError(f"systematic_error must be finite and >= 0, got {systematic_error!r}.")

    sys_fraction = float(systematic_error)
    detected_points: list[tuple[float, float]] = []
    for flux_bin, flux_err_bin, is_ul_bin in zip(fluxes, flux_errs, is_upper_limit, strict=True):
        if is_ul_bin or not is_finite_number(flux_bin) or not is_finite_number(flux_err_bin):
            continue
        if float(flux_err_bin) <= 0.0:
            continue
        flux_val = float(flux_bin)
        detected_points.append(
            (flux_val, 1.0 / (float(flux_err_bin) ** 2 + (sys_fraction * flux_val) ** 2))
        )

    n_used = len(detected_points)
    if n_used == 0:
        return sanitize_for_json(
            {
                "weighted_mean_flux": None,
                "chi2_var": None,
                "dof": 0,
                "p_value": None,
                "significance_sigma": None,
                "n_detected_used": 0,
                "systematic_error": sys_fraction,
            }
        )
    weight_sum = sum(weight for _, weight in detected_points)
    mean_flux = sum(val * weight for val, weight in detected_points) / weight_sum
    chi2_var = sum(weight * (val - mean_flux) ** 2 for val, weight in detected_points)
    dof = max(0, n_used - 1)
    p_value, sigma = _chi2_p_value_and_sigma(chi2_var, dof) if n_used >= 2 else (None, None)
    return sanitize_for_json(
        {
            "weighted_mean_flux": mean_flux,
            "chi2_var": chi2_var,
            "dof": dof,
            "p_value": p_value,
            "significance_sigma": sigma,
            "n_detected_used": n_used,
            "systematic_error": sys_fraction,
        }
    )


def _compute_confidence_upper_limits(
    gta: Any,
    *,
    source_name: str,
    target_source: Any,
    ul_confidence: float,
) -> tuple[float | None, float | None, float | None, float | None]:
    """Compute ``(flux_ul, eflux_ul, flux_ul95, eflux_ul95)`` via fermipy profile scans.

    Matches ``fermipy/gtanalysis.py:4282-4331`` and ``fermipy/sed.py:494-511``: reuse
    ``flux_ul95``/``eflux_ul95`` and the profile scan arrays populated by ``gta.fit()``,
    falling back to ``gta.profile_norm()`` only when scans are absent, and evaluate
    non-95% confidence limits with ``fermipy.utils.get_parameter_limits``.
    """
    is_ul95 = math.isclose(ul_confidence, 0.95, rel_tol=0.0, abs_tol=1e-6)
    flux_ul95 = _finite_float(source_field(target_source, "flux_ul95"))
    eflux_ul95 = _finite_float(source_field(target_source, "eflux_ul95"))
    if is_ul95 and flux_ul95 is not None and eflux_ul95 is not None:
        return flux_ul95, eflux_ul95, flux_ul95, eflux_ul95

    dloglike_scan = source_field(target_source, "dloglike_scan")
    flux_scan = source_field(target_source, "flux_scan")
    eflux_scan = source_field(target_source, "eflux_scan")
    if dloglike_scan is None or (flux_scan is None and eflux_scan is None):
        profile_fn = getattr(gta, "profile_norm", None)
        if callable(profile_fn):
            try:
                profile_raw = profile_fn(source_name)
            except Exception:
                profile_raw = None
            if isinstance(profile_raw, Mapping):
                dloglike_scan = profile_raw.get("dloglike")
                if dloglike_scan is None:
                    dloglike_scan = profile_raw.get("loglike")
                flux_scan = profile_raw.get("flux")
                eflux_scan = profile_raw.get("eflux")

    if dloglike_scan is None:
        return (
            flux_ul95 if is_ul95 else None,
            eflux_ul95 if is_ul95 else None,
            flux_ul95,
            eflux_ul95,
        )

    from fermipy.utils import get_parameter_limits

    def _limit_from_scan(x_scan: Any, confidence: float) -> float | None:
        if x_scan is None:
            return None
        try:
            lims = get_parameter_limits(x_scan, dloglike_scan, cl_limit=confidence)
        except Exception:
            return None
        return _finite_float(lims.get("ul")) if isinstance(lims, Mapping) else None

    if flux_ul95 is None:
        flux_ul95 = _limit_from_scan(flux_scan, 0.95)
    if eflux_ul95 is None:
        eflux_ul95 = _limit_from_scan(eflux_scan, 0.95)
    if is_ul95:
        return flux_ul95, eflux_ul95, flux_ul95, eflux_ul95
    return (
        _limit_from_scan(flux_scan, ul_confidence),
        _limit_from_scan(eflux_scan, ul_confidence),
        flux_ul95,
        eflux_ul95,
    )


def _make_chunk_row(job: LightcurveChunkJob, **overrides: Any) -> dict[str, Any]:
    row = dict.fromkeys(_NULLABLE_METRIC_KEYS)
    row.update(
        {
            "chunk_id": job.chunk_id,
            "chunk_index": job.chunk_index,
            "band_tag": job.band_tag,
            "chunk_fingerprint": job.chunk_fingerprint,
            "tstart_met": job.tstart_met,
            "tend_met": job.tend_met,
            "tmid_met": 0.5 * (job.tstart_met + job.tend_met),
            "tstart_utc": job.tstart_utc,
            "tend_utc": job.tend_utc,
            "energy_min_mev": job.energy_min_mev,
            "energy_max_mev": job.energy_max_mev,
            "ltcube_path": str(job.ltcube_path),
            "fit_success": False,
            "ul_confidence": float(job.ul_confidence),
            "is_upper_limit": True,
            "error": None,
            **overrides,
        }
    )
    return sanitize_for_json(row)


_CHUNK_CLEANUP_GLOBS: tuple[str, ...] = (
    "ft1_*.fits",
    "ccube*.fits",
    "bexpmap*.fits",
    "srcmap_*.fits",
    "srcmdl_*.xml",
    "*.par",
)


def _cleanup_chunk_intermediates(chunk_dir: Path) -> None:
    """Remove bulky per-chunk Fermitools FITS/XML intermediates after saving ``chunk_result.json``."""
    for pattern in _CHUNK_CLEANUP_GLOBS:
        for artifact in chunk_dir.glob(pattern):
            try:
                if artifact.is_file():
                    artifact.unlink()
            except OSError:
                pass


def _run_single_chunk(job: LightcurveChunkJob) -> dict[str, Any]:
    """Execute likelihood fitting for a single light-curve time bin."""
    try:
        from fermipy.gtanalysis import GTAnalysis

        with isolated_pfiles_env(f"fermipy_lc_{job.chunk_id}"):
            gta = GTAnalysis(str(job.yaml_path), logging={"verbosity": job.verbosity})
            gta.setup(overwrite=True)

            target_source = get_roi_source(gta, job.source_name)
            canonical_name = str(source_field(target_source, "name") or job.source_name)
            current_ra, current_dec = (
                source_field(target_source, "ra"),
                source_field(target_source, "dec"),
            )
            current_spatial = str(
                source_field(target_source, "SpatialModel")
                or source_field(target_source, "spatial_model")
                or "PointSource"
            )
            current_width = source_field(target_source, "SpatialWidth")
            if current_width is None:
                current_width = source_field(target_source, "spatial_width")

            target_is_extended = job.active_morphology.get("is_extended") is True
            spatial_model = str(job.active_morphology.get("spatial_model") or "PointSource")
            spatial_width = job.active_morphology.get("spatial_width")
            position_mismatch = (
                not is_finite_number(current_ra)
                or not is_finite_number(current_dec)
                or angular_separation_deg(
                    float(current_ra), float(current_dec), job.active_ra_deg, job.active_dec_deg
                )
                > 1e-6
            )
            width_mismatch = (
                target_is_extended
                and is_finite_number(spatial_width)
                and (
                    not is_finite_number(current_width)
                    or abs(float(current_width) - float(spatial_width)) > 1e-6
                )
            )
            if position_mismatch or current_spatial != spatial_model or width_mismatch:
                spatial_pars: dict[str, Any] = {"ra": job.active_ra_deg, "dec": job.active_dec_deg}
                if target_is_extended and is_finite_number(spatial_width):
                    spatial_pars["SpatialWidth"] = float(spatial_width)
                gta.set_source_morphology(
                    canonical_name,
                    spatial_model=spatial_model,
                    spatial_pars=spatial_pars,
                    update_source=True,
                )

            if job.roi_xml_path is not None and hasattr(gta, "load_xml"):
                # Synchronize full Step 04 ROI model (galdiff, isodiff, background sources,
                # and target spectrum) so frozen diffuse components remain at their full-mission
                # best-fit normalizations rather than catalog default 1.0.
                gta.load_xml(xml_stem_for_load_xml(job.roi_xml_path))
            else:
                spectrum_state = TargetState(
                    target_id="",
                    source_name=job.source_name,
                    fl16y_name="",
                    fgl4_name="",
                    initial_position={
                        "ra_deg": job.active_ra_deg,
                        "dec_deg": job.active_dec_deg,
                    },
                    spectrum=copy.deepcopy(job.saved_spectrum_state),
                )
                apply_saved_spectrum(gta, job.source_name, spectrum_state)

            # Keep time-invariant diffuse backgrounds frozen at their loaded Step 04 values
            # by default (overridable via free_galdiff_norm / free_isodiff_norm).
            gta.free_sources(free=False)
            if job.free_galdiff_norm:
                free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
            if job.free_isodiff_norm:
                free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
            exclude_names = list(
                dict.fromkeys(["galdiff", "isodiff", job.source_name, canonical_name])
            )
            gta.free_sources(
                free=True,
                distance=job.free_neighbor_radius_deg,
                minmax_ts=[job.free_neighbor_min_ts, None],
                pars="norm",
                exclude=exclude_names,
            )

            # Constant-flux null evaluation (matching fermipy/lightcurve.py:208-227).
            gta.free_source(job.source_name, free=False)
            const_fit = fit_roi(
                gta,
                optimizer=job.optimizer,
                min_fit_quality=job.min_fit_quality,
                retries=job.retries,
                context=f"Lightcurve null fit ({job.band_tag} {job.chunk_id})",
            )
            flux_const = _finite_float(extract_source_summary(gta, job.source_name).get("flux"))
            loglike_const = _finite_float(const_fit.get("loglike"))
            if loglike_const is None:
                raise RuntimeError("Constant-flux null fit returned non-finite loglike.")

            # Free-target norm fit.
            gta.free_source(job.source_name, free=True, pars="norm")
            free_fit = fit_roi(
                gta,
                optimizer=job.optimizer,
                min_fit_quality=job.min_fit_quality,
                retries=job.retries,
                context=f"Lightcurve norm fit ({job.band_tag} {job.chunk_id})",
            )
            free_summary = extract_source_summary(gta, job.source_name)
            updated_source = get_roi_source(gta, job.source_name)
            loglike = _finite_float(free_fit.get("loglike"))
            if loglike is None:
                raise RuntimeError("Free-norm lightcurve fit returned non-finite loglike.")

            ts_value = _finite_float(free_summary.get("ts"))
            flux, flux_err = (
                _finite_float(free_summary.get("flux")),
                _finite_float(free_summary.get("flux_err")),
            )
            eflux, eflux_err = (
                _finite_float(free_summary.get("eflux")),
                _finite_float(free_summary.get("eflux_err")),
            )
            flux_ul, eflux_ul, flux_ul95, eflux_ul95 = _compute_confidence_upper_limits(
                gta,
                source_name=job.source_name,
                target_source=updated_source,
                ul_confidence=job.ul_confidence,
            )

        row = _make_chunk_row(
            job,
            fit_success=True,
            fit_status=free_fit.get("fit_status"),
            fit_quality=free_fit.get("fit_quality"),
            ts=ts_value,
            npred=_finite_float(free_summary.get("npred")),
            flux=flux,
            flux_err=flux_err,
            flux_ul=flux_ul,
            flux_ul95=flux_ul95,
            eflux=eflux,
            eflux_err=eflux_err,
            eflux_ul=eflux_ul,
            eflux_ul95=eflux_ul95,
            is_upper_limit=(ts_value is None) or (ts_value < job.ul_ts_threshold),
            flux_const=flux_const,
            loglike=loglike,
            loglike_const=loglike_const,
        )
    except Exception as exc:
        row = _make_chunk_row(job, error=f"{type(exc).__name__}: {exc}")

    atomic_write_json(job.chunk_result_path, row)
    if job.cleanup_chunks and row.get("fit_success") is True:
        _cleanup_chunk_intermediates(job.yaml_path.parent)
    return row


def _load_reusable_chunk_result(path: Path, *, expected_fingerprint: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("fit_success") is not True:
        return None
    if payload.get("chunk_fingerprint") != expected_fingerprint:
        return None
    return payload


def _cached_lightcurve_valid(
    cached: Mapping[str, Any],
    *,
    expected_summary_fingerprint: str,
    expected_band_keys: Sequence[str],
) -> bool:
    if cached.get("summary_fingerprint") != expected_summary_fingerprint:
        return False
    outputs = cached.get("outputs")
    bands_out = outputs.get("bands") if isinstance(outputs, Mapping) else None
    if not isinstance(bands_out, Mapping) or set(bands_out.keys()) != set(expected_band_keys):
        return False
    for band_key in expected_band_keys:
        entry = bands_out.get(band_key)
        if not isinstance(entry, Mapping):
            return False
        for file_key in ("lightcurve_json", "lightcurve_csv"):
            raw = entry.get(file_key)
            if not isinstance(raw, str) or not raw.strip() or not Path(raw).is_file():
                return False
    return True


def _write_band_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({col: row.get(col) for col in _CSV_COLUMNS} for row in rows)
    atomic_write_text(csv_path, buffer.getvalue())


def _execute_band_jobs(
    pending_jobs: list[LightcurveChunkJob], *, n_workers: int, in_process: bool
) -> dict[str, dict[str, Any]]:
    results: dict[str, dict[str, Any]] = {}
    effective_workers = min(n_workers, len(pending_jobs)) if pending_jobs else 0
    if not in_process and effective_workers > 1 and len(pending_jobs) > 1:
        mp_ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=effective_workers, mp_context=mp_ctx) as pool:
            futures = {pool.submit(_run_single_chunk, job): job for job in pending_jobs}
            for future in as_completed(futures):
                job = futures[future]
                try:
                    chunk_row = future.result()
                except Exception as exc:
                    chunk_row = _make_chunk_row(job, error=f"{type(exc).__name__}: {exc}")
                    atomic_write_json(job.chunk_result_path, chunk_row)
                results[job.chunk_id] = chunk_row
        return results

    for job in pending_jobs:
        results[job.chunk_id] = _run_single_chunk(job)
    return results


def run_lightcurve(
    config: LatWorkflowConfig, target: TargetConfig, *, in_process: bool = False
) -> dict[str, Any]:
    """Execute Step 06 multi-band, chunked light-curve extraction and variability testing."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, lc_cfg = config.common, config.lightcurve
    source_name = resolve_source_name(target, common.catalog)

    band_tags = [energy_threshold_tag(emin) for emin in lc_cfg.energy_min_mev_list]
    if len(set(band_tags)) != len(band_tags):
        raise ValueError("lat.lightcurve.energy_min_mev_list produces duplicate band tags.")

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    summary_path = step_dir / "lightcurve_summary.json"

    with exclusive_lock(target_dir / ".lat.lock"):
        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            stage1 = load_stage1_inputs(output_dir, target)
            ltcube_manifest = read_ltcube_manifest(ltcube_manifest_path_for(output_dir))
            completed_chunks = sorted(
                (chunk for chunk in ltcube_manifest.chunks if chunk.status == "completed"),
                key=lambda chunk: chunk.index,
            )
            if not completed_chunks:
                raise RuntimeError("No completed Stage 1 livetime cube chunks available.")

            chunk_ltcubes: list[tuple[Any, Path]] = []
            for chunk in completed_chunks:
                ltcube_path = from_manifest_path(chunk.path, output_dir)
                if not ltcube_path.is_file():
                    raise RuntimeError(
                        f"Missing Stage 1 ltcube for chunk {chunk.chunk_id!r}: {ltcube_path}"
                    )
                chunk_ltcubes.append((chunk, ltcube_path))

            diffuse = resolve_diffuse_paths(common, lc_cfg.evclass)
            active_ra, active_dec = state.active_position(include_extension=True)
            active_morphology = state.active_morphology()
            saved_spectrum = copy.deepcopy(state.spectrum)
            roi_xml_path = resolve_authoritative_roi_xml(
                output_dir,
                target.id,
                state,
                explicit_roi_xml=lc_cfg.input_roi_xml,
                require_exists=lc_cfg.input_roi_xml is not None,
            )
            roi_xml_stat = file_fingerprint(roi_xml_path) if roi_xml_path is not None else None
            roi_width_deg = config.resolve_roi_width_deg(target)

            # Shared fit inputs for chunk-level caching (deliberately excludes
            # ul_ts_threshold and systematic_error so threshold/systematic tweaks
            # re-aggregate without refitting chunks).
            shared_model_inputs = {
                "source_name": source_name,
                "catalog": common.catalog,
                "evclass": int(lc_cfg.evclass),
                "evtype": int(lc_cfg.evtype),
                "galdiff": str(diffuse.galdiff),
                "isodiff": str(diffuse.isodiff),
                "evfile": str(stage1.evfile),
                "scfile": str(stage1.scfile),
                "zmax_deg": float(config.base.fermi.zmax_deg),
                "gtmktime_filter": config.base.fermi.gtmktime_filter,
                "roi_width_deg": float(roi_width_deg),
                "pixel_size_deg": float(lc_cfg.pixel_size_deg),
                "energy_bins_per_decade": int(lc_cfg.energy_bins_per_decade),
                "free_neighbor_radius_deg": float(lc_cfg.free_neighbor_radius_deg),
                "free_neighbor_min_ts": float(lc_cfg.free_neighbor_min_ts),
                "free_galdiff_norm": bool(lc_cfg.free_galdiff_norm),
                "free_isodiff_norm": bool(lc_cfg.free_isodiff_norm),
                "active_ra_deg": float(active_ra),
                "active_dec_deg": float(active_dec),
                "active_morphology": active_morphology,
                "saved_spectrum": saved_spectrum,
                "roi_xml_path": str(roi_xml_path) if roi_xml_path is not None else None,
                "roi_xml_size": roi_xml_stat["size"] if roi_xml_stat is not None else None,
                "roi_xml_mtime_ns": roi_xml_stat["mtime_ns"] if roi_xml_stat is not None else None,
                "added_sources": state.added_sources,
                "optimizer": common.optimizer,
                "min_fit_quality": int(common.min_fit_quality),
                "ul_confidence": float(lc_cfg.ul_confidence),
            }
            expected_band_keys = [f"band_{tag}" for tag in band_tags]
            summary_fingerprint = _sha256_fingerprint(
                {
                    **shared_model_inputs,
                    "energy_min_mev_list": [float(emin) for emin in lc_cfg.energy_min_mev_list],
                    "energy_max_mev": float(lc_cfg.energy_max_mev),
                    "ul_ts_threshold": float(lc_cfg.ul_ts_threshold),
                    "systematic_error": float(lc_cfg.systematic_error),
                    "chunks": [
                        {
                            "chunk_id": chunk.chunk_id,
                            "tstart_met": float(chunk.tstart_met),
                            "tend_met": float(chunk.tend_met),
                            "ltcube_path": str(ltcube_path),
                        }
                        for chunk, ltcube_path in chunk_ltcubes
                    ],
                }
            )
            cached = is_step_completed(summary_path, overwrite=common.overwrite)
            if cached is not None and _cached_lightcurve_valid(
                cached,
                expected_summary_fingerprint=summary_fingerprint,
                expected_band_keys=expected_band_keys,
            ):
                return cached

            step_dir.mkdir(parents=True, exist_ok=True)
            bands_summary: dict[str, dict[str, Any]] = {}
            band_outputs: dict[str, dict[str, str]] = {}

            for emin_mev, band_tag in zip(lc_cfg.energy_min_mev_list, band_tags, strict=True):
                band_key = f"band_{band_tag}"
                band_dir = step_dir / band_key
                results_by_id: dict[str, dict[str, Any]] = {}
                pending_jobs: list[LightcurveChunkJob] = []

                for chunk, ltcube_path in chunk_ltcubes:
                    chunk_dir = band_dir / "chunks" / chunk.chunk_id
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    yaml_path = chunk_dir / "config.yaml"
                    chunk_result_path = chunk_dir / "chunk_result.json"
                    chunk_fingerprint = _sha256_fingerprint(
                        {
                            **shared_model_inputs,
                            "chunk_id": chunk.chunk_id,
                            "ltcube_path": str(ltcube_path),
                            "tstart_met": float(chunk.tstart_met),
                            "tend_met": float(chunk.tend_met),
                            "energy_min_mev": float(emin_mev),
                            "energy_max_mev": float(lc_cfg.energy_max_mev),
                        }
                    )
                    if not common.overwrite:
                        reused = _load_reusable_chunk_result(
                            chunk_result_path, expected_fingerprint=chunk_fingerprint
                        )
                        if reused is not None:
                            results_by_id[chunk.chunk_id] = reused
                            continue

                    fermipy_cfg = build_fermipy_config(
                        common=common,
                        evfile=stage1.evfile,
                        scfile=stage1.scfile,
                        ltcube=ltcube_path,
                        output_dir=chunk_dir,
                        ra_deg=active_ra,
                        dec_deg=active_dec,
                        tmin=float(chunk.tstart_met),
                        tmax=float(chunk.tend_met),
                        energy_min_mev=float(emin_mev),
                        energy_max_mev=float(lc_cfg.energy_max_mev),
                        zmax_deg=config.base.fermi.zmax_deg,
                        gtmktime_filter=config.base.fermi.gtmktime_filter,
                        roi_width_deg=roi_width_deg,
                        evclass=lc_cfg.evclass,
                        galdiff_path=diffuse.galdiff,
                        isodiff_path=diffuse.isodiff,
                        evtype=lc_cfg.evtype,
                        pixel_size_deg=lc_cfg.pixel_size_deg,
                        energy_bins_per_decade=lc_cfg.energy_bins_per_decade,
                        added_sources=state.added_sources,
                    )
                    write_fermipy_config(fermipy_cfg, yaml_path)
                    pending_jobs.append(
                        LightcurveChunkJob(
                            chunk_id=chunk.chunk_id,
                            chunk_index=int(chunk.index),
                            band_tag=band_tag,
                            yaml_path=yaml_path,
                            chunk_result_path=chunk_result_path,
                            source_name=source_name,
                            tstart_met=float(chunk.tstart_met),
                            tend_met=float(chunk.tend_met),
                            tstart_utc=chunk.tstart_utc,
                            tend_utc=chunk.tend_utc,
                            energy_min_mev=float(emin_mev),
                            energy_max_mev=float(lc_cfg.energy_max_mev),
                            ltcube_path=ltcube_path,
                            active_ra_deg=float(active_ra),
                            active_dec_deg=float(active_dec),
                            active_morphology=copy.deepcopy(active_morphology),
                            saved_spectrum_state=copy.deepcopy(saved_spectrum),
                            roi_xml_path=roi_xml_path,
                            free_neighbor_radius_deg=float(lc_cfg.free_neighbor_radius_deg),
                            free_neighbor_min_ts=float(lc_cfg.free_neighbor_min_ts),
                            free_galdiff_norm=bool(lc_cfg.free_galdiff_norm),
                            free_isodiff_norm=bool(lc_cfg.free_isodiff_norm),
                            ul_ts_threshold=float(lc_cfg.ul_ts_threshold),
                            ul_confidence=float(lc_cfg.ul_confidence),
                            optimizer=common.optimizer,
                            min_fit_quality=int(common.min_fit_quality),
                            retries=int(common.retries),
                            verbosity=int(common.verbosity),
                            chunk_fingerprint=chunk_fingerprint,
                            cleanup_chunks=bool(lc_cfg.cleanup_chunks),
                        )
                    )

                results_by_id.update(
                    _execute_band_jobs(
                        pending_jobs, n_workers=common.n_workers, in_process=in_process
                    )
                )
                # Recompute is_upper_limit at aggregation time so ul_ts_threshold updates
                # take effect immediately on reused chunks.
                ordered_rows = []
                for chunk in completed_chunks:
                    row = dict(results_by_id[chunk.chunk_id])
                    ts_val = _finite_float(row.get("ts"))
                    row["is_upper_limit"] = (
                        row.get("fit_success") is not True
                        or ts_val is None
                        or ts_val < float(lc_cfg.ul_ts_threshold)
                    )
                    ordered_rows.append(row)
                valid_rows = [
                    row
                    for row in ordered_rows
                    if row.get("fit_success") is True
                    and is_finite_number(row.get("loglike"))
                    and is_finite_number(row.get("loglike_const"))
                ]
                if not valid_rows:
                    raise RuntimeError(
                        f"All {len(ordered_rows)} lightcurve chunks failed for {band_key!r}."
                    )

                # Retain first successful bin's finite flux_const (fermipy/lightcurve.py:471-472).
                flux_const = next(
                    (
                        float(row["flux_const"])
                        for row in valid_rows
                        if is_finite_number(row.get("flux_const"))
                    ),
                    None,
                )
                ts_var_stats = compute_ts_var(
                    [row.get("loglike") for row in valid_rows],
                    [row.get("loglike_const") for row in valid_rows],
                    [row.get("flux_err") for row in valid_rows],
                    flux_const,
                    systematic_error=lc_cfg.systematic_error,
                )
                chi2_var_stats = compute_chi2_var(
                    [row.get("flux") for row in valid_rows],
                    [row.get("flux_err") for row in valid_rows],
                    [bool(row.get("is_upper_limit", True)) for row in valid_rows],
                    systematic_error=lc_cfg.systematic_error,
                )

                band_json, band_csv = band_dir / "lightcurve.json", band_dir / "lightcurve.csv"
                band_info = {
                    "band_tag": band_tag,
                    "energy_min_mev": float(emin_mev),
                    "energy_max_mev": float(lc_cfg.energy_max_mev),
                    "n_chunks_total": len(ordered_rows),
                    "n_chunks_succeeded": len(valid_rows),
                    "n_chunks_failed": len(ordered_rows) - len(valid_rows),
                    "flux_const": flux_const,
                    "ts_var": ts_var_stats,
                    "chi2_var": chi2_var_stats,
                }
                band_out = {
                    "dir": str(band_dir),
                    "lightcurve_json": str(band_json),
                    "lightcurve_csv": str(band_csv),
                }
                atomic_write_json(
                    band_json,
                    sanitize_for_json(
                        {
                            "step": STEP_NAME,
                            "target_id": target.id,
                            "source_name": source_name,
                            "band": band_key,
                            **band_info,
                            "evclass": int(lc_cfg.evclass),
                            "evtype": int(lc_cfg.evtype),
                            "ul_ts_threshold": float(lc_cfg.ul_ts_threshold),
                            "ul_confidence": float(lc_cfg.ul_confidence),
                            "systematic_error": float(lc_cfg.systematic_error),
                            "bins": ordered_rows,
                            "outputs": band_out,
                        }
                    ),
                )
                _write_band_csv(band_csv, ordered_rows)
                bands_summary[band_key], band_outputs[band_key] = band_info, band_out

            result = sanitize_for_json(
                {
                    "step": STEP_NAME,
                    "target_id": target.id,
                    "source_name": source_name,
                    "status": "completed",
                    "summary_fingerprint": summary_fingerprint,
                    "updated_at": utc_now_iso(),
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "position": {"ra": float(active_ra), "dec": float(active_dec)},
                    "morphology": active_morphology,
                    "evclass": int(lc_cfg.evclass),
                    "evtype": int(lc_cfg.evtype),
                    "roi_xml": str(roi_xml_path) if roi_xml_path is not None else None,
                    "free_galdiff_norm": bool(lc_cfg.free_galdiff_norm),
                    "free_isodiff_norm": bool(lc_cfg.free_isodiff_norm),
                    "cleanup_chunks": bool(lc_cfg.cleanup_chunks),
                    "energy_min_mev_list": [float(emin) for emin in lc_cfg.energy_min_mev_list],
                    "energy_max_mev": float(lc_cfg.energy_max_mev),
                    "ul_ts_threshold": float(lc_cfg.ul_ts_threshold),
                    "ul_confidence": float(lc_cfg.ul_confidence),
                    "systematic_error": float(lc_cfg.systematic_error),
                    "n_chunks": len(completed_chunks),
                    "bands": bands_summary,
                    "outputs": {
                        "dir": str(step_dir),
                        "summary_json": str(summary_path),
                        "bands": band_outputs,
                    },
                }
            )
            atomic_write_json(summary_path, result)

            state.lightcurve = copy.deepcopy(
                {
                    "summary_json": str(summary_path),
                    "energy_min_mev_list": result["energy_min_mev_list"],
                    "energy_max_mev": result["energy_max_mev"],
                    "evclass": int(lc_cfg.evclass),
                    "evtype": int(lc_cfg.evtype),
                    "bands": {
                        band_key: {**band_info, **band_outputs[band_key]}
                        for band_key, band_info in bands_summary.items()
                    },
                }
            )
            state.record_step(STEP_NAME, "completed")
            save_target_state(output_dir, state)
            return result
        except Exception as exc:
            record_step_failure(
                summary_path,
                state,
                output_dir,
                STEP_NAME,
                target.id,
                source_name,
                exc,
                time.monotonic() - started_at,
            )
            raise
