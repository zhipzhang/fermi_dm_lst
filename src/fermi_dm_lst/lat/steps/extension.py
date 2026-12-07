"""Step 03 (``03_extension``): joint-PSF spatial extension testing."""

from __future__ import annotations

import copy
import time
from collections.abc import Mapping, Sequence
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
    energy_threshold_tag,
    load_stage1_inputs,
    record_step_failure,
    resolve_roi_load_path,
    workspace_matches_selection,
)

STEP_NAME = "03_extension"

_EXTENSION_SCALAR_FIELDS: tuple[str, ...] = (
    "ext",
    "ext_err",
    "ext_err_lo",
    "ext_err_hi",
    "ext_ul95",
    "ts_ext",
    "loglike_ptsrc",
    "loglike_ext",
    "loglike_init",
    "loglike_base",
    "ra",
    "dec",
)
_EXTENSION_ARRAY_FIELDS: tuple[str, ...] = ("width", "dloglike", "loglike")


def _extract_extension_output(
    extension_raw: Any,
    *,
    source_name: str,
    spatial_model: str,
) -> dict[str, Any]:
    """Extract JSON-safe ``GTAnalysis.extension`` diagnostics for one spatial model."""
    raw_map = extension_raw if isinstance(extension_raw, Mapping) else {}
    raw_name = raw_map.get("name")
    raw_file = raw_map.get("file")

    output: dict[str, Any] = {
        "name": str(raw_name).strip()
        if raw_name is not None and str(raw_name).strip()
        else source_name,
        "spatial_model": spatial_model,
    }
    for key in _EXTENSION_SCALAR_FIELDS:
        raw_val = raw_map.get(key)
        output[key] = float(raw_val) if is_finite_number(raw_val) else None
    for key in _EXTENSION_ARRAY_FIELDS:
        raw_arr = raw_map.get(key)
        output[key] = sanitize_for_json(raw_arr) if raw_arr is not None else None
    output["file"] = str(raw_file) if raw_file is not None and str(raw_file).strip() else None
    return sanitize_for_json(output)


def _select_best_morphology(
    models: Sequence[Mapping[str, Any]],
    *,
    ts_ext_threshold: float,
) -> tuple[bool, str, float | None, float | None]:
    """Select the highest-``ts_ext`` extended model passing both TS and positive-width gates."""
    best_finite_ts_ext: float | None = None
    best_qualifying: tuple[str, float, float] | None = None

    for model in models:
        raw_ts = model.get("ts_ext")
        raw_ext = model.get("ext")
        raw_spatial = model.get("spatial_model")

        if not is_finite_number(raw_ts):
            continue
        ts_val = float(raw_ts)
        if best_finite_ts_ext is None or ts_val > best_finite_ts_ext:
            best_finite_ts_ext = ts_val

        if (
            ts_val >= float(ts_ext_threshold)
            and is_finite_number(raw_ext)
            and float(raw_ext) > 0.0
            and isinstance(raw_spatial, str)
            and raw_spatial.strip()
        ):
            ext_val = float(raw_ext)
            if best_qualifying is None or ts_val > best_qualifying[2]:
                best_qualifying = (raw_spatial.strip(), ext_val, ts_val)

    if best_qualifying is not None:
        return (True, best_qualifying[0], best_qualifying[1], best_qualifying[2])
    return (False, "PointSource", None, best_finite_ts_ext)


def _model_files_exist(model_outputs: Any) -> bool:
    if not isinstance(model_outputs, Mapping) or not model_outputs:
        return False
    for entry in model_outputs.values():
        if not isinstance(entry, Mapping):
            return False
        for key in ("fits", "npy"):
            raw_path = entry.get(key)
            if (
                not isinstance(raw_path, str)
                or not raw_path.strip()
                or not Path(raw_path).is_file()
            ):
                return False
    return True


def _advertised_outputs_exist(
    cached_result: Mapping[str, Any],
    *,
    require_full_band: bool,
) -> bool:
    """Return True when every non-null advertised output file in ``cached_result`` exists."""
    outputs = cached_result.get("outputs")
    if not isinstance(outputs, Mapping):
        return False

    primary_cfg = outputs.get("config_yaml")
    if (
        not isinstance(primary_cfg, str)
        or not primary_cfg.strip()
        or not Path(primary_cfg).is_file()
    ):
        return False
    if not _model_files_exist(outputs.get("models")):
        return False

    full_band_cfg = outputs.get("full_band_config_yaml")
    if require_full_band or full_band_cfg is not None:
        if (
            not isinstance(full_band_cfg, str)
            or not full_band_cfg.strip()
            or not Path(full_band_cfg).is_file()
        ):
            return False
        if not _model_files_exist(outputs.get("full_band_models")):
            return False

    return True


def _run_extension_band(
    yaml_path: Path,
    config: LatWorkflowConfig,
    source_name: str,
    target_ra_deg: float,
    target_dec_deg: float,
    *,
    output_dir: Path | None = None,
    reuse_roi_path: Path | None = None,
) -> dict[str, Any]:
    """Run one joint-PSF ``GTAnalysis.extension`` sequence inside isolated ``PFILES``.

    When ``reuse_roi_path`` is supplied (e.g. ``roi_psf_gt1gev/roi_localized.npy`` from Step 02),
    ``gta.setup(overwrite=False)`` + ``gta.load_roi(reuse_roi_path)`` reuses the existing 4-PSF
    counts/exposure/source maps and fitted background model directly without regenerating cubes.
    """
    from fermipy.gtanalysis import GTAnalysis

    common, extension = config.common, config.extension
    target_out_dir = output_dir if output_dir is not None else yaml_path.parent
    target_out_dir.mkdir(parents=True, exist_ok=True)

    with isolated_pfiles_env("fermipy_extension"):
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
        current_spatial = (
            source_field(target_source, "SpatialModel")
            or source_field(target_source, "spatial_model")
            or "PointSource"
        )
        position_mismatch = (
            not is_finite_number(current_ra)
            or not is_finite_number(current_dec)
            or angular_separation_deg(
                float(current_ra),
                float(current_dec),
                float(target_ra_deg),
                float(target_dec_deg),
            )
            > 1e-6
        )
        if position_mismatch or str(current_spatial) != "PointSource":
            gta.set_source_morphology(
                canonical_name,
                spatial_model="PointSource",
                spatial_pars={"ra": float(target_ra_deg), "dec": float(target_dec_deg)},
                update_source=True,
            )

        if reuse_roi_path is not None and not position_mismatch and str(current_spatial) == "PointSource":
            prefit_result: dict[str, Any] = {
                "reused_roi": str(reuse_roi_path),
                "fit_success": True,
                "fit_status": 0,
                "fit_quality": common.min_fit_quality,
            }
        else:
            gta.optimize()
            gta.free_sources(free=False)
            free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
            free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
            gta.free_sources(
                free=True,
                distance=extension.free_neighbor_radius_deg,
                minmax_ts=[extension.free_neighbor_min_ts, None],
                pars="norm",
                exclude=["galdiff", "isodiff"],
            )
            gta.free_source(source_name, free=True)
            prefit_result = fit_roi(
                gta,
                optimizer=common.optimizer,
                min_fit_quality=common.min_fit_quality,
                retries=common.retries,
                context=f"Extension pre-fit for {source_name!r}",
            )

        models: list[dict[str, Any]] = []
        model_files: dict[str, dict[str, str]] = {}
        for spatial_model in extension.spatial_models:
            outfile_stem = f"ext_{spatial_model.lower()}"
            outfile_arg = (
                str(target_out_dir / outfile_stem)
                if target_out_dir.resolve() != yaml_path.parent.resolve()
                else outfile_stem
            )
            extension_raw = gta.extension(
                source_name,
                spatial_model=spatial_model,
                fit_position=extension.fit_position,
                width_min=extension.width_min_deg,
                width_max=extension.width_max_deg,
                width_nstep=extension.width_nsteps,
                free_background=extension.free_background,
                update=False,
                make_tsmap=False,
                make_plots=False,
                write_fits=True,
                write_npy=True,
                outfile=outfile_arg,
            )
            fits_path = target_out_dir / f"{outfile_stem}.fits"
            npy_path = target_out_dir / f"{outfile_stem}.npy"
            for label, artifact_path in (
                (f"{spatial_model} FITS", fits_path),
                (f"{spatial_model} NPY", npy_path),
            ):
                if not artifact_path.is_file():
                    raise FileNotFoundError(
                        f"Expected {label} output not produced by gta.extension(): {artifact_path}"
                    )
            model_entry = _extract_extension_output(
                extension_raw,
                source_name=source_name,
                spatial_model=spatial_model,
            )
            model_entry["file"] = str(fits_path)
            model_entry["fits_path"] = str(fits_path)
            model_entry["npy_path"] = str(npy_path)
            models.append(model_entry)
            model_files[spatial_model] = {"fits": str(fits_path), "npy": str(npy_path)}

    return sanitize_for_json(
        {"fit_result": prefit_result, "models": models, "model_files": model_files}
    )


def run_extension(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 03 joint-PSF spatial extension testing (and optional full-band check)."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, baseline, extension = config.common, config.baseline, config.extension
    source_name = resolve_source_name(target, common.catalog)

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    primary_out_dir = step_dir / f"gt{energy_threshold_tag(extension.energy_min_mev)}"
    full_band_dir = step_dir / "full_band"
    result_path = step_dir / "extension.json"
    full_band_yaml_path = full_band_dir / "config.yaml"

    with exclusive_lock(target_dir / ".lat.lock"):
        required_files: list[Path] = []
        if extension.run_full_band_check:
            required_files.append(full_band_yaml_path)
        cached = is_step_completed(
            result_path, overwrite=common.overwrite, required_files=required_files
        )
        if cached is not None and _advertised_outputs_exist(
            cached, require_full_band=extension.run_full_band_check
        ):
            return cached

        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            primary_out_dir.mkdir(parents=True, exist_ok=True)
            stage1 = load_stage1_inputs(output_dir, target)
            diffuse = resolve_diffuse_paths(
                common, extension.evclass, psf_evtypes=extension.psf_evtypes
            )

            # Never feed a previous extension centroid back into 03_extension.
            active_ra_deg, active_dec_deg = state.active_position(include_extension=False)

            reuse_roi_path: Path | None = None
            primary_workspace_dir = primary_out_dir
            if extension.input_roi_dir is not None:
                explicit_ws = Path(extension.input_roi_dir).expanduser().resolve()
                explicit_yaml = explicit_ws / "config.yaml"
                if not explicit_yaml.is_file():
                    raise FileNotFoundError(
                        f"Explicit extension input_roi_dir is missing config.yaml: {explicit_yaml}"
                    )
                reuse_roi_path = resolve_roi_load_path(explicit_ws, extension.input_roi_name)
                if reuse_roi_path is None:
                    raise FileNotFoundError(
                        f"Saved ROI {extension.input_roi_name!r} not found in {explicit_ws}."
                    )
                primary_workspace_dir = explicit_ws
            elif common.reuse_workspaces:
                recorded_psf = state.workspaces.get("psf_primary")
                if workspace_matches_selection(
                    recorded_psf,
                    evclass=extension.evclass,
                    psf_evtypes=extension.psf_evtypes,
                    energy_min_mev=extension.energy_min_mev,
                    energy_max_mev=extension.energy_max_mev,
                    pixel_size_deg=extension.pixel_size_deg,
                ):
                    candidate_ws = Path(str(recorded_psf["dir"]))
                    candidate_roi = resolve_roi_load_path(candidate_ws, extension.input_roi_name)
                    if candidate_roi is not None:
                        primary_workspace_dir = candidate_ws
                        reuse_roi_path = candidate_roi

            primary_yaml_path = primary_workspace_dir / "config.yaml"

            common_render_kwargs: dict[str, Any] = {
                "common": common,
                "evfile": stage1.evfile,
                "scfile": stage1.scfile,
                "ltcube": stage1.ltcube,
                "ra_deg": active_ra_deg,
                "dec_deg": active_dec_deg,
                "tmin": stage1.tmin_met,
                "tmax": stage1.tmax_met,
                "zmax_deg": config.base.fermi.zmax_deg,
                "gtmktime_filter": config.base.fermi.gtmktime_filter,
                "roi_width_deg": config.resolve_roi_width_deg(target),
                "evclass": extension.evclass,
                "galdiff_path": diffuse.galdiff,
                "psf_evtypes": extension.psf_evtypes,
                "psf_isodiff_paths": diffuse.psf_isodiffs,
                "pixel_size_deg": extension.pixel_size_deg,
                "added_sources": state.added_sources,
            }
            if reuse_roi_path is None:
                primary_fermipy_config = build_fermipy_config(
                    **common_render_kwargs,
                    output_dir=primary_workspace_dir,
                    energy_min_mev=extension.energy_min_mev,
                    energy_max_mev=extension.energy_max_mev,
                )
                write_fermipy_config(primary_fermipy_config, primary_yaml_path)

            full_band_emin: float | None = None
            full_band_emax: float | None = None
            if extension.run_full_band_check:
                target_extract = config.base.resolve_target_extract_params(target)
                full_band_emin = max(baseline.energy_min_mev, target_extract.emin_mev)
                full_band_emax = min(baseline.energy_max_mev, target_extract.emax_mev)
                if full_band_emin >= full_band_emax:
                    raise ValueError(
                        f"Full-band extension check energy range [{full_band_emin}, "
                        f"{full_band_emax}] MeV is empty for target {target.id!r}."
                    )
                full_band_dir.mkdir(parents=True, exist_ok=True)
                full_band_fermipy_config = build_fermipy_config(
                    **common_render_kwargs,
                    output_dir=full_band_dir,
                    energy_min_mev=full_band_emin,
                    energy_max_mev=full_band_emax,
                )
                write_fermipy_config(full_band_fermipy_config, full_band_yaml_path)

            primary_band = _run_extension_band(
                primary_yaml_path,
                config,
                source_name,
                active_ra_deg,
                active_dec_deg,
                output_dir=primary_out_dir,
                reuse_roi_path=reuse_roi_path,
            )
            is_extended, spatial_model, spatial_width, ts_ext = _select_best_morphology(
                primary_band["models"], ts_ext_threshold=extension.ts_ext_threshold
            )

            best_position: dict[str, float] | None = None
            if is_extended and extension.fit_position:
                chosen_model = next(
                    (
                        model
                        for model in primary_band["models"]
                        if model.get("spatial_model") == spatial_model
                        and model.get("ts_ext") == ts_ext
                        and is_finite_number(model.get("ext"))
                        and float(model["ext"]) > 0.0
                    ),
                    None,
                )
                if (
                    chosen_model is not None
                    and is_finite_number(chosen_model.get("ra"))
                    and is_finite_number(chosen_model.get("dec"))
                ):
                    best_position = {
                        "ra": float(chosen_model["ra"]),
                        "dec": float(chosen_model["dec"]),
                    }

            full_band: dict[str, Any] | None = None
            full_band_model_files: dict[str, dict[str, str]] | None = None
            if extension.run_full_band_check:
                fb_band = _run_extension_band(
                    full_band_yaml_path, config, source_name, active_ra_deg, active_dec_deg
                )
                full_band_model_files = fb_band["model_files"]
                fb_is_extended, fb_spatial_model, fb_spatial_width, fb_ts_ext = (
                    _select_best_morphology(
                        fb_band["models"], ts_ext_threshold=extension.ts_ext_threshold
                    )
                )
                full_band = {
                    "energy_min_mev": float(full_band_emin),
                    "energy_max_mev": float(full_band_emax),
                    "is_extended": fb_is_extended,
                    "spatial_model": fb_spatial_model,
                    "spatial_width": fb_spatial_width,
                    "ts_ext": fb_ts_ext,
                    "models": fb_band["models"],
                    "fit_result": fb_band["fit_result"],
                }

            outputs: dict[str, Any] = {
                "dir": str(primary_out_dir),
                "workspace_dir": str(primary_workspace_dir),
                "reused_roi": str(reuse_roi_path) if reuse_roi_path is not None else None,
                "config_yaml": str(primary_yaml_path),
                "models": primary_band["model_files"],
                "full_band_dir": str(full_band_dir) if extension.run_full_band_check else None,
                "full_band_config_yaml": (
                    str(full_band_yaml_path) if extension.run_full_band_check else None
                ),
                "full_band_models": full_band_model_files,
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
                    "fit_position": bool(extension.fit_position),
                    "best_position": best_position,
                    "ts_ext_threshold": float(extension.ts_ext_threshold),
                    "is_extended": is_extended,
                    "spatial_model": spatial_model,
                    "spatial_width": spatial_width,
                    "ts_ext": ts_ext,
                    "models": primary_band["models"],
                    "fit_result": primary_band["fit_result"],
                    "full_band": full_band,
                    "outputs": outputs,
                }
            )
            atomic_write_json(result_path, result)

            morphology_state: dict[str, Any] = {
                "is_extended": is_extended,
                "spatial_model": spatial_model,
                "spatial_width": spatial_width,
                "ts_ext": ts_ext,
                "ts_ext_threshold": float(extension.ts_ext_threshold),
                "fit_position": bool(extension.fit_position),
                "models": primary_band["models"],
            }
            if best_position is not None:
                morphology_state["ra"] = best_position["ra"]
                morphology_state["dec"] = best_position["dec"]

            state.morphology = copy.deepcopy(morphology_state)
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
