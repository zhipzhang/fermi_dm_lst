"""Step 01 (``01_baseline``): full-band baseline ROI fit and residual source discovery."""

from __future__ import annotations

import copy
import math
import time
from collections.abc import Mapping
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.fermitools import isolated_pfiles_env
from fermi_dm_lst.init.manifests import atomic_write_json, exclusive_lock, utc_now_iso
from fermi_dm_lst.lat.config import LatWorkflowConfig, resolve_source_name
from fermi_dm_lst.lat.preflight import resolve_diffuse_paths
from fermi_dm_lst.lat.render import build_fermipy_config, write_fermipy_config
from fermi_dm_lst.lat.runtime import (
    angular_separation_deg,
    extract_source_summary,
    fit_roi,
    free_if_present,
    get_roi_source,
    is_finite_number,
    sanitize_for_json,
    source_field,
)
from fermi_dm_lst.lat.state import (
    fullband_workspace_dir_for,
    is_step_completed,
    lat_target_dir_for,
    load_target_state,
    save_target_state,
    step_dir_for,
)
from fermi_dm_lst.lat.steps._common import (
    load_stage1_inputs,
    record_step_failure,
    resolve_written_file,
    resolve_written_xml,
)

STEP_NAME = "01_baseline"


def _read_parameter_value(par_spec: Any) -> float | None:
    if isinstance(par_spec, Mapping) and is_finite_number(par_spec.get("value")):
        scale_raw = par_spec.get("scale")
        scale = float(scale_raw) if is_finite_number(scale_raw) else 1.0
        return float(par_spec["value"]) * scale
    return float(par_spec) if is_finite_number(par_spec) else None


def _extract_added_source_record(source: Any) -> dict[str, Any]:
    """Convert a ``find_sources`` source into a ``fermipy`` ``model.sources`` entry."""
    spectral_pars = source_field(source, "spectral_pars")
    pars_map = spectral_pars if isinstance(spectral_pars, Mapping) else {}

    def read_par(name: str) -> float | None:
        if name in pars_map:
            value = _read_parameter_value(pars_map[name])
            if value is not None:
                return value
        return _read_parameter_value(source_field(source, name))

    spectrum_type = (
        source_field(source, "SpectrumType") or source_field(source, "spectrum_type") or "PowerLaw"
    )
    spatial_model = (
        source_field(source, "SpatialModel")
        or source_field(source, "spatial_model")
        or "PointSource"
    )
    raw_index = read_par("Index")
    scale = read_par("Scale")
    ts_value = source_field(source, "ts")

    return sanitize_for_json(
        {
            "name": str(source_field(source, "name")),
            "ra": source_field(source, "ra"),
            "dec": source_field(source, "dec"),
            "SpectrumType": str(spectrum_type),
            "SpatialModel": str(spatial_model),
            "Prefactor": read_par("Prefactor"),
            "Index": abs(raw_index) if raw_index is not None else 2.0,
            "Scale": scale if scale is not None else 1000.0,
            "ts": float(ts_value) if is_finite_number(ts_value) else None,
        }
    )


def _roi_source_names(gta: Any) -> list[str]:
    roi = getattr(gta, "roi", None)
    sources = getattr(roi, "sources", None)
    if sources is not None:
        return [
            str(source_field(source, "name"))
            for source in sources
            if source_field(source, "name") is not None
        ]
    if isinstance(roi, Mapping):
        return [str(name) for name in roi]
    return []


def run_baseline(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 01 full-band baseline ROI modeling and new-source discovery for ``target``."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, baseline = config.common, config.baseline
    source_name = resolve_source_name(target, common.catalog)

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    workspace_dir = (
        fullband_workspace_dir_for(output_dir, target.id)
        if common.reuse_workspaces
        else step_dir
    )
    result_path = step_dir / "baseline.json"
    new_sources_path = step_dir / "new_sources.json"
    yaml_path = workspace_dir / "config.yaml"

    with exclusive_lock(target_dir / ".lat.lock"):
        required_files = (
            new_sources_path,
            resolve_written_file(workspace_dir, "roi_baseline", ".fits"),
            resolve_written_xml(workspace_dir, "roi_baseline"),
        )
        cached = is_step_completed(
            result_path, overwrite=common.overwrite, required_files=required_files
        )
        if cached is not None:
            return cached

        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            step_dir.mkdir(parents=True, exist_ok=True)
            workspace_dir.mkdir(parents=True, exist_ok=True)
            stage1 = load_stage1_inputs(output_dir, target)
            diffuse = resolve_diffuse_paths(common, baseline.evclass)

            fermipy_config = build_fermipy_config(
                common=common,
                evfile=stage1.evfile,
                scfile=stage1.scfile,
                ltcube=stage1.ltcube,
                output_dir=workspace_dir,
                ra_deg=target.ra_deg,
                dec_deg=target.dec_deg,
                tmin=stage1.tmin_met,
                tmax=stage1.tmax_met,
                energy_min_mev=baseline.energy_min_mev,
                energy_max_mev=baseline.energy_max_mev,
                zmax_deg=config.base.fermi.zmax_deg,
                gtmktime_filter=config.base.fermi.gtmktime_filter,
                roi_width_deg=config.resolve_roi_width_deg(target),
                evclass=baseline.evclass,
                galdiff_path=diffuse.galdiff,
                isodiff_path=diffuse.isodiff,
                evtype=baseline.evtype,
            )
            write_fermipy_config(fermipy_config, yaml_path)

            from fermipy.gtanalysis import GTAnalysis

            retained_sources: list[dict[str, Any]] = []
            excluded_near_target: list[dict[str, Any]] = []

            with isolated_pfiles_env("fermipy_baseline"):
                gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
                gta.setup(overwrite=True)
                gta.optimize()
                gta.free_sources(free=False)

                free_if_present(gta, "galdiff", free=False)
                galdiff_free_pars = [
                    par
                    for enabled, par in (
                        (baseline.free_galdiff_norm, "Prefactor"),
                        (baseline.free_galdiff_index, "Index"),
                    )
                    if enabled
                ]
                if galdiff_free_pars:
                    free_if_present(gta, "galdiff", free=True, pars=galdiff_free_pars)

                free_if_present(gta, "isodiff", free=False)
                if baseline.free_isodiff_norm:
                    free_if_present(gta, "isodiff", free=True, pars=["Normalization"])

                gta.free_sources(
                    free=True,
                    distance=baseline.free_norm_radius_deg,
                    minmax_ts=[baseline.free_norm_min_ts, None],
                    pars="norm",
                    exclude=["galdiff", "isodiff"],
                )
                gta.free_sources(
                    free=True,
                    distance=baseline.free_shape_radius_deg,
                    minmax_ts=[baseline.free_shape_min_ts, None],
                    exclude=["galdiff", "isodiff"],
                )
                gta.free_source(source_name, free=True)

                fit_result = fit_roi(
                    gta,
                    optimizer=common.optimizer,
                    min_fit_quality=common.min_fit_quality,
                    retries=common.retries,
                    context=f"Baseline initial fit for {source_name!r}",
                )

                if baseline.find_new_sources:
                    target_source = get_roi_source(gta, source_name)
                    target_ra_deg = source_field(target_source, "ra")
                    target_dec_deg = source_field(target_source, "dec")
                    if not is_finite_number(target_ra_deg) or not is_finite_number(target_dec_deg):
                        target_ra_deg, target_dec_deg = state.active_position()

                    existing_names = set(_roi_source_names(gta))
                    gta.find_sources(
                        model={"Index": 2.0, "SpatialModel": "PointSource"},
                        sqrt_ts_threshold=baseline.new_source_sqrt_ts_threshold,
                        min_separation=baseline.new_source_min_separation_deg,
                        max_iter=baseline.new_source_max_iter,
                    )
                    candidate_names = [
                        name for name in _roi_source_names(gta) if name not in existing_names
                    ]

                    retained_candidate_names: list[str] = []
                    roi_changed = False
                    for candidate_name in candidate_names:
                        candidate_source = get_roi_source(gta, candidate_name)
                        candidate_ra_deg = source_field(candidate_source, "ra")
                        candidate_dec_deg = source_field(candidate_source, "dec")
                        candidate_ts = source_field(candidate_source, "ts")
                        separation_deg = (
                            angular_separation_deg(
                                float(target_ra_deg),
                                float(target_dec_deg),
                                float(candidate_ra_deg),
                                float(candidate_dec_deg),
                            )
                            if is_finite_number(candidate_ra_deg)
                            and is_finite_number(candidate_dec_deg)
                            else math.inf
                        )
                        if separation_deg <= baseline.exclude_target_radius_deg:
                            gta.delete_source(candidate_name)
                            excluded_near_target.append(
                                {
                                    "name": candidate_name,
                                    "ra": candidate_ra_deg,
                                    "dec": candidate_dec_deg,
                                    "separation_deg": separation_deg,
                                    "ts": candidate_ts,
                                }
                            )
                            roi_changed = True
                            continue

                        retained_candidate_names.append(candidate_name)
                        if (
                            is_finite_number(candidate_ts)
                            and float(candidate_ts) >= baseline.free_shape_min_ts
                        ):
                            gta.free_source(candidate_name, free=True)
                        else:
                            gta.free_source(candidate_name, free=True, pars="norm")
                        roi_changed = True

                    if roi_changed:
                        fit_result = fit_roi(
                            gta,
                            optimizer=common.optimizer,
                            min_fit_quality=common.min_fit_quality,
                            retries=common.retries,
                            context=f"Baseline joint refit for {source_name!r}",
                        )

                    retained_sources = [
                        _extract_added_source_record(get_roi_source(gta, candidate_name))
                        for candidate_name in retained_candidate_names
                    ]

                # write_roi() writes roi_baseline.fits, .npy, and component XMLs internally.
                gta.write_roi("roi_baseline", make_plots=False)
                source_summary = extract_source_summary(gta, source_name)

            roi_fits_path = resolve_written_file(workspace_dir, "roi_baseline", ".fits")
            roi_npy_path = resolve_written_file(workspace_dir, "roi_baseline", ".npy")
            roi_xml_path = resolve_written_xml(workspace_dir, "roi_baseline")
            for label, artifact_path in (
                ("roi_baseline FITS", roi_fits_path),
                ("roi_baseline XML", roi_xml_path),
            ):
                if not artifact_path.is_file():
                    raise FileNotFoundError(
                        f"Expected {label} output not produced by write_roi(): {artifact_path}"
                    )

            new_sources_payload = sanitize_for_json(
                {
                    "target_id": target.id,
                    "source_name": source_name,
                    "find_new_sources_enabled": baseline.find_new_sources,
                    "sqrt_ts_threshold": baseline.new_source_sqrt_ts_threshold,
                    "min_separation_deg": baseline.new_source_min_separation_deg,
                    "exclude_target_radius_deg": baseline.exclude_target_radius_deg,
                    "added_sources": retained_sources,
                    "excluded_near_target": excluded_near_target,
                }
            )
            atomic_write_json(new_sources_path, new_sources_payload)

            result = sanitize_for_json(
                {
                    "step": STEP_NAME,
                    "target_id": target.id,
                    "source_name": source_name,
                    "status": "completed",
                    "updated_at": utc_now_iso(),
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "workspace_dir": str(workspace_dir),
                    "config_yaml": str(yaml_path),
                    "roi_fits": str(roi_fits_path),
                    "roi_npy": str(roi_npy_path) if roi_npy_path.is_file() else None,
                    "roi_xml": str(roi_xml_path),
                    "new_sources_json": str(new_sources_path),
                    "fit_result": fit_result,
                    "source_summary": source_summary,
                    "added_sources": retained_sources,
                    "excluded_near_target": excluded_near_target,
                }
            )
            atomic_write_json(result_path, result)

            state.added_sources = copy.deepcopy(retained_sources)
            state.workspaces["fullband"] = sanitize_for_json(
                {
                    "dir": str(workspace_dir),
                    "config_yaml": str(yaml_path),
                    "evclass": int(baseline.evclass),
                    "evtype": int(baseline.evtype),
                    "energy_min_mev": float(baseline.energy_min_mev),
                    "energy_max_mev": float(baseline.energy_max_mev),
                    "pixel_size_deg": float(common.pixel_size_deg),
                    "roi_baseline_fits": str(roi_fits_path),
                    "roi_baseline_npy": str(roi_npy_path) if roi_npy_path.is_file() else None,
                    "roi_baseline_xml": str(roi_xml_path),
                }
            )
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
