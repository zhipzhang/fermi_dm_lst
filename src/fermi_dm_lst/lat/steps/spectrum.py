"""Step 04 (``04_spectrum``): broadband spectral fit, curvature tests, and SED extraction."""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.fermitools import isolated_pfiles_env
from fermi_dm_lst.init.manifests import atomic_write_json, exclusive_lock, utc_now_iso
from fermi_dm_lst.lat.config import LatWorkflowConfig, resolve_source_name
from fermi_dm_lst.lat.preflight import resolve_diffuse_paths
from fermi_dm_lst.lat.render import build_fermipy_config, write_fermipy_config
from fermi_dm_lst.lat.runtime import (
    angular_separation_deg,
    compute_aligned_loge_bins,
    extract_source_summary,
    fit_roi,
    free_if_present,
    get_roi_source,
    is_finite_number,
    sanitize_for_json,
    source_field,
)
from fermi_dm_lst.lat.state import (
    is_step_completed,
    lat_target_dir_for,
    load_target_state,
    save_target_state,
    step_dir_for,
)
from fermi_dm_lst.lat.steps._common import (
    load_stage1_inputs,
    record_step_failure,
    resolve_roi_load_path,
    resolve_written_file,
    resolve_written_xml,
    workspace_matches_selection,
)

STEP_NAME = "04_spectrum"

_CURVATURE_SCALAR_FIELDS: tuple[str, ...] = (
    "loglike_pl",
    "loglike_lp",
    "loglike_ple",
    "loglike_ple_free",
    "lp_ts_curv",
    "ple_ts_curv",
    "ple_free_ts_curv",
    "ts_curv",
    "Index2",
)

_BOWTIE_ARRAY_FIELDS: tuple[str, ...] = (
    "energies",
    "log_energies",
    "dnde",
    "dnde_lo",
    "dnde_hi",
    "dnde_err",
    "dnde_ferr",
)

_SED_DATA_FIELDS: tuple[str, ...] = (
    "loge_min",
    "loge_max",
    "loge_ctr",
    "loge_ref",
    "e_min",
    "e_max",
    "e_ctr",
    "e_ref",
    "ref_flux",
    "ref_eflux",
    "ref_dnde",
    "ref_dnde_e_min",
    "ref_dnde_e_max",
    "ref_e2dnde",
    "ref_npred",
    "norm",
    "norm_err",
    "norm_err_lo",
    "norm_err_hi",
    "norm_ul95",
    "norm_ul",
    "flux",
    "flux_err",
    "flux_err_lo",
    "flux_err_hi",
    "flux_ul95",
    "flux_ul",
    "eflux",
    "eflux_err",
    "eflux_err_lo",
    "eflux_err_hi",
    "eflux_ul95",
    "eflux_ul",
    "dnde",
    "dnde_err",
    "dnde_err_lo",
    "dnde_err_hi",
    "dnde_ul95",
    "dnde_ul",
    "e2dnde",
    "e2dnde_err",
    "e2dnde_err_lo",
    "e2dnde_err_hi",
    "e2dnde_ul95",
    "e2dnde_ul",
    "ts",
    "loglike",
    "npred",
    "index",
    "fit_quality",
    "fit_status",
    "norm_scan",
    "dloglike_scan",
    "loglike_scan",
    "param_names",
    "param_values",
    "param_errors",
    "param_covariance",
    "param_correlation",
)


def _extract_curvature_output(curvature_raw: Any) -> dict[str, Any]:
    """Extract JSON-safe spectral curvature metrics from ``GTAnalysis.curvature``."""
    output: dict[str, Any] = {}
    for key in _CURVATURE_SCALAR_FIELDS:
        raw_val = source_field(curvature_raw, key)
        output[key] = float(raw_val) if is_finite_number(raw_val) else None
    return sanitize_for_json(output)


def _extract_bowtie_output(bowtie_raw: Any) -> dict[str, Any] | None:
    """Extract JSON-safe spectral uncertainty band from ``GTAnalysis.bowtie``."""
    if not isinstance(bowtie_raw, Mapping):
        return None
    output: dict[str, Any] = {
        key: sanitize_for_json(bowtie_raw[key]) if key in bowtie_raw else None
        for key in _BOWTIE_ARRAY_FIELDS
    }
    pivot_energy = bowtie_raw.get("pivot_energy")
    output["pivot_energy"] = float(pivot_energy) if is_finite_number(pivot_energy) else None
    return sanitize_for_json(output)


def _build_sed_payload(
    sed_raw: Any,
    *,
    target_id: str,
    source_name: str,
    source_summary: Mapping[str, Any],
    loge_bins: list[float],
    ul_ts_threshold: float,
    sed_bin_index: float,
    sed_use_local_index: bool,
    bowtie: Mapping[str, Any] | None,
    sed_fits_path: Path,
    sed_npy_path: Path,
) -> dict[str, Any]:
    """Build the Stage 4 (``lst``/``gammapy``-ready) ``sed.json`` payload."""
    raw_map = sed_raw if isinstance(sed_raw, Mapping) else {}
    raw_name = raw_map.get("name")
    spectrum_type = source_summary.get("spectrum_type") or raw_map.get("SpectrumType")

    payload: dict[str, Any] = {
        "name": str(raw_name).strip()
        if raw_name is not None and str(raw_name).strip()
        else source_name,
        "target_id": target_id,
        "source_name": source_name,
        "spectrum_type": str(spectrum_type) if spectrum_type is not None else None,
        "spectral_pars": source_summary.get("spectral_pars"),
        "loge_bins": [float(edge) for edge in loge_bins],
        "n_bins": len(loge_bins) - 1,
        "ul_ts_threshold": float(ul_ts_threshold),
        "sed_bin_index": float(sed_bin_index),
        "sed_use_local_index": bool(sed_use_local_index),
        "sed_fits": str(sed_fits_path),
        "sed_npy": str(sed_npy_path),
        "bowtie": dict(bowtie) if bowtie is not None else None,
    }
    for key in _SED_DATA_FIELDS:
        payload[key] = sanitize_for_json(raw_map[key]) if key in raw_map else None
    return sanitize_for_json(payload)


def _advertised_outputs_exist(
    cached_result: Mapping[str, Any],
    *,
    require_curvature: bool,
) -> bool:
    """Return True when every non-null advertised output file in ``cached_result`` exists."""
    outputs = cached_result.get("outputs")
    if not isinstance(outputs, Mapping):
        return False

    required_keys = (
        "config_yaml",
        "roi_fits",
        "roi_xml",
        "sed_json",
        "sed_fits",
        "sed_npy",
    )
    for key in required_keys:
        raw_path = outputs.get(key)
        if not isinstance(raw_path, str) or not raw_path.strip() or not Path(raw_path).is_file():
            return False

    model_comparison_path = outputs.get("model_comparison_json")
    if require_curvature or model_comparison_path is not None:
        if (
            not isinstance(model_comparison_path, str)
            or not model_comparison_path.strip()
            or not Path(model_comparison_path).is_file()
        ):
            return False

    return True


def run_spectrum(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 04 broadband spectral fitting, curvature tests, and SED extraction."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, spectrum = config.common, config.spectrum
    source_name = resolve_source_name(target, common.catalog)

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    result_path = step_dir / "spectrum.json"
    sed_json_path = step_dir / "sed.json"
    model_comparison_path = step_dir / "model_comparison.json"

    with exclusive_lock(target_dir / ".lat.lock"):
        cached = is_step_completed(result_path, overwrite=common.overwrite)
        if cached is not None and _advertised_outputs_exist(
            cached, require_curvature=spectrum.run_curvature_test
        ):
            return cached

        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            step_dir.mkdir(parents=True, exist_ok=True)
            stage1 = load_stage1_inputs(output_dir, target)
            diffuse = resolve_diffuse_paths(common, spectrum.evclass)

            active_ra_deg, active_dec_deg = state.active_position(include_extension=True)
            active_morphology = state.active_morphology()

            reuse_roi_path: Path | None = None
            workspace_dir = step_dir
            if spectrum.input_roi_dir is not None:
                explicit_ws = Path(spectrum.input_roi_dir).expanduser().resolve()
                explicit_yaml = explicit_ws / "config.yaml"
                if not explicit_yaml.is_file():
                    raise FileNotFoundError(
                        f"Explicit spectrum input_roi_dir is missing config.yaml: {explicit_yaml}"
                    )
                reuse_roi_path = resolve_roi_load_path(explicit_ws, spectrum.input_roi_name)
                if reuse_roi_path is None:
                    raise FileNotFoundError(
                        f"Saved ROI {spectrum.input_roi_name!r} not found in {explicit_ws}."
                    )
                workspace_dir = explicit_ws
            elif common.reuse_workspaces:
                recorded_fb = state.workspaces.get("fullband")
                if workspace_matches_selection(
                    recorded_fb,
                    evclass=spectrum.evclass,
                    evtype=spectrum.evtype,
                    energy_min_mev=spectrum.energy_min_mev,
                    energy_max_mev=spectrum.energy_max_mev,
                    pixel_size_deg=common.pixel_size_deg,
                ):
                    candidate_ws = Path(str(recorded_fb["dir"]))
                    candidate_roi = resolve_roi_load_path(candidate_ws, spectrum.input_roi_name)
                    if candidate_roi is not None:
                        workspace_dir = candidate_ws
                        reuse_roi_path = candidate_roi

            yaml_path = workspace_dir / "config.yaml"
            if reuse_roi_path is None:
                fermipy_config = build_fermipy_config(
                    common=common,
                    evfile=stage1.evfile,
                    scfile=stage1.scfile,
                    ltcube=stage1.ltcube,
                    output_dir=workspace_dir,
                    ra_deg=active_ra_deg,
                    dec_deg=active_dec_deg,
                    tmin=stage1.tmin_met,
                    tmax=stage1.tmax_met,
                    energy_min_mev=spectrum.energy_min_mev,
                    energy_max_mev=spectrum.energy_max_mev,
                    zmax_deg=config.base.fermi.zmax_deg,
                    gtmktime_filter=config.base.fermi.gtmktime_filter,
                    roi_width_deg=config.resolve_roi_width_deg(target),
                    evclass=spectrum.evclass,
                    galdiff_path=diffuse.galdiff,
                    isodiff_path=diffuse.isodiff,
                    evtype=spectrum.evtype,
                    added_sources=state.added_sources,
                )
                write_fermipy_config(fermipy_config, yaml_path)

            from fermipy.gtanalysis import GTAnalysis

            curvature_output: dict[str, Any] | None = None
            bowtie_output: dict[str, Any] | None = None

            with isolated_pfiles_env("fermipy_spectrum"):
                gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
                if reuse_roi_path is not None and hasattr(gta, "load_roi"):
                    gta.setup(overwrite=False)
                    gta.load_roi(str(reuse_roi_path))
                else:
                    gta.setup(overwrite=True)

                target_source = get_roi_source(gta, source_name)
                canonical_name = str(source_field(target_source, "name") or source_name)
                current_ra = source_field(target_source, "ra")
                current_dec = source_field(target_source, "dec")
                current_spatial = str(
                    source_field(target_source, "SpatialModel")
                    or source_field(target_source, "spatial_model")
                    or "PointSource"
                )
                current_width = source_field(target_source, "SpatialWidth")
                if current_width is None:
                    current_width = source_field(target_source, "spatial_width")

                target_is_extended = active_morphology.get("is_extended") is True
                target_spatial_model = str(active_morphology.get("spatial_model") or "PointSource")
                target_spatial_width = active_morphology.get("spatial_width")

                position_mismatch = (
                    not is_finite_number(current_ra)
                    or not is_finite_number(current_dec)
                    or angular_separation_deg(
                        float(current_ra),
                        float(current_dec),
                        float(active_ra_deg),
                        float(active_dec_deg),
                    )
                    > 1e-6
                )
                spatial_model_mismatch = current_spatial != target_spatial_model
                width_mismatch = (
                    target_is_extended
                    and is_finite_number(target_spatial_width)
                    and (
                        not is_finite_number(current_width)
                        or abs(float(current_width) - float(target_spatial_width)) > 1e-6
                    )
                )
                if position_mismatch or spatial_model_mismatch or width_mismatch:
                    spatial_pars: dict[str, Any] = {
                        "ra": float(active_ra_deg),
                        "dec": float(active_dec_deg),
                    }
                    if target_is_extended and is_finite_number(target_spatial_width):
                        spatial_pars["SpatialWidth"] = float(target_spatial_width)
                    gta.set_source_morphology(
                        canonical_name,
                        spatial_model=target_spatial_model,
                        spatial_pars=spatial_pars,
                        update_source=True,
                    )

                if reuse_roi_path is None:
                    gta.optimize()
                gta.free_sources(free=False)
                free_if_present(gta, "galdiff", free=False)
                free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
                free_if_present(gta, "isodiff", free=False)
                free_if_present(gta, "isodiff", free=True, pars=["Normalization"])

                gta.free_sources(
                    free=True,
                    distance=spectrum.free_norm_radius_deg,
                    minmax_ts=[spectrum.free_norm_min_ts, None],
                    pars="norm",
                    exclude=["galdiff", "isodiff"],
                )
                gta.free_sources(
                    free=True,
                    distance=spectrum.free_shape_radius_deg,
                    minmax_ts=[spectrum.free_shape_min_ts, None],
                    exclude=["galdiff", "isodiff"],
                )
                gta.free_source(source_name, free=True)

                fit_result = fit_roi(
                    gta,
                    optimizer=common.optimizer,
                    min_fit_quality=common.min_fit_quality,
                    retries=common.retries,
                    context=f"Spectrum global fit for {source_name!r}",
                )

                if spectrum.run_curvature_test:
                    curvature_raw = gta.curvature(
                        source_name,
                        Index2=spectrum.curvature_index2,
                        free_Index2=spectrum.curvature_free_index2,
                    )
                    curvature_output = _extract_curvature_output(curvature_raw)

                loge_bins = compute_aligned_loge_bins(
                    gta.log_energies,
                    sed_bins_per_decade=spectrum.sed_bins_per_decade,
                    explicit_loge_bins=spectrum.sed_loge_bins,
                )
                sed_outfile_arg = (
                    str(step_dir / "sed")
                    if step_dir.resolve() != workspace_dir.resolve()
                    else "sed"
                )
                sed_raw = gta.sed(
                    source_name,
                    loge_bins=loge_bins,
                    bin_index=spectrum.sed_bin_index,
                    use_local_index=spectrum.sed_use_local_index,
                    ul_ts_threshold=spectrum.sed_ul_ts_threshold,
                    write_fits=True,
                    write_npy=True,
                    make_plots=False,
                    outfile=sed_outfile_arg,
                )

                # fermipy's gta.sed() already runs bowtie() and stores it in sed_raw["model_flux"].
                sed_model_flux = sed_raw.get("model_flux") if isinstance(sed_raw, Mapping) else None
                if isinstance(sed_model_flux, Mapping) and sed_model_flux:
                    bowtie_output = _extract_bowtie_output(sed_model_flux)
                elif hasattr(gta, "bowtie"):
                    bowtie_output = _extract_bowtie_output(gta.bowtie(source_name))

                # write_roi() writes roi_final.fits, .npy, and component XMLs internally.
                gta.write_roi("roi_final", make_plots=False)
                source_summary = extract_source_summary(gta, source_name)

            roi_fits_path = resolve_written_file(workspace_dir, "roi_final", ".fits")
            roi_npy_path = resolve_written_file(workspace_dir, "roi_final", ".npy")
            roi_xml_path = resolve_written_xml(workspace_dir, "roi_final")
            sed_fits_path = step_dir / "sed.fits"
            sed_npy_path = step_dir / "sed.npy"
            for label, artifact_path in (
                ("roi_final FITS", roi_fits_path),
                ("roi_final XML", roi_xml_path),
                ("sed FITS", sed_fits_path),
                ("sed NPY", sed_npy_path),
            ):
                if not artifact_path.is_file():
                    raise FileNotFoundError(
                        f"Expected {label} output not produced: {artifact_path}"
                    )

            sed_payload = _build_sed_payload(
                sed_raw,
                target_id=target.id,
                source_name=source_name,
                source_summary=source_summary,
                loge_bins=loge_bins,
                ul_ts_threshold=spectrum.sed_ul_ts_threshold,
                sed_bin_index=spectrum.sed_bin_index,
                sed_use_local_index=spectrum.sed_use_local_index,
                bowtie=bowtie_output,
                sed_fits_path=sed_fits_path,
                sed_npy_path=sed_npy_path,
            )
            atomic_write_json(sed_json_path, sed_payload)

            if spectrum.run_curvature_test and curvature_output is not None:
                model_comparison_payload = sanitize_for_json(
                    {
                        "target_id": target.id,
                        "source_name": source_name,
                        "updated_at": utc_now_iso(),
                        "baseline_spectrum_type": source_summary.get("spectrum_type"),
                        "curvature_index2": float(spectrum.curvature_index2),
                        "curvature_free_index2": bool(spectrum.curvature_free_index2),
                        **curvature_output,
                    }
                )
                atomic_write_json(model_comparison_path, model_comparison_payload)
            elif model_comparison_path.is_file():
                model_comparison_path.unlink()

            outputs: dict[str, Any] = {
                "dir": str(step_dir),
                "workspace_dir": str(workspace_dir),
                "reused_roi": str(reuse_roi_path) if reuse_roi_path is not None else None,
                "config_yaml": str(yaml_path),
                "roi_fits": str(roi_fits_path),
                "roi_npy": str(roi_npy_path) if roi_npy_path.is_file() else None,
                "roi_xml": str(roi_xml_path),
                "sed_json": str(sed_json_path),
                "sed_fits": str(sed_fits_path),
                "sed_npy": str(sed_npy_path),
                "model_comparison_json": (
                    str(model_comparison_path) if spectrum.run_curvature_test else None
                ),
                "spectrum_json": str(result_path),
            }

            result = sanitize_for_json(
                {
                    "step": STEP_NAME,
                    "target_id": target.id,
                    "source_name": source_name,
                    "status": "completed",
                    "updated_at": utc_now_iso(),
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "position": {"ra": float(active_ra_deg), "dec": float(active_dec_deg)},
                    "morphology": active_morphology,
                    "evclass": int(spectrum.evclass),
                    "evtype": int(spectrum.evtype),
                    "energy_min_mev": float(spectrum.energy_min_mev),
                    "energy_max_mev": float(spectrum.energy_max_mev),
                    "fit_result": fit_result,
                    "source_summary": source_summary,
                    "curvature": curvature_output,
                    "sed_n_bins": len(loge_bins) - 1,
                    "sed_loge_bins": [float(edge) for edge in loge_bins],
                    "outputs": outputs,
                }
            )
            atomic_write_json(result_path, result)

            state.spectrum = copy.deepcopy(
                {
                    "source_summary": result["source_summary"],
                    "curvature": result["curvature"],
                    "sed_n_bins": result["sed_n_bins"],
                    "workspace_dir": str(workspace_dir),
                    "roi_final_xml": str(roi_xml_path),
                    "roi_final_fits": str(roi_fits_path),
                    "roi_final_npy": str(roi_npy_path) if roi_npy_path.is_file() else None,
                    "sed_json": str(sed_json_path),
                    "sed_fits": str(sed_fits_path),
                    "model_comparison_json": outputs["model_comparison_json"],
                    "spectrum_json": str(result_path),
                    "evclass": int(spectrum.evclass),
                    "evtype": int(spectrum.evtype),
                }
            )
            fullband_ws = dict(state.workspaces.get("fullband", {}))
            fullband_ws.update(
                {
                    "dir": str(workspace_dir),
                    "config_yaml": str(yaml_path),
                    "evclass": int(spectrum.evclass),
                    "evtype": int(spectrum.evtype),
                    "energy_min_mev": float(spectrum.energy_min_mev),
                    "energy_max_mev": float(spectrum.energy_max_mev),
                    "pixel_size_deg": float(common.pixel_size_deg),
                    "roi_final_fits": str(roi_fits_path),
                    "roi_final_npy": str(roi_npy_path) if roi_npy_path.is_file() else None,
                    "roi_final_xml": str(roi_xml_path),
                }
            )
            state.workspaces["fullband"] = sanitize_for_json(fullband_ws)
            state.record_step(STEP_NAME, "completed")
            save_target_state(output_dir, state)
            return result
        except Exception as exc:
            record_step_failure(
                result_path,
                state,
                output_dir,
                STEP_NAME,
                target.id,
                source_name,
                exc,
                time.monotonic() - started_at,
            )
            raise
