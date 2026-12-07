"""Step 02 (``02_localize``): joint-PSF target localization and >10 GeV comparison."""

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
    psf_workspace_dir_for,
    save_target_state,
    step_dir_for,
)
from fermi_dm_lst.lat.steps._common import (
    energy_threshold_tag,
    load_stage1_inputs,
    record_step_failure,
    resolve_written_file,
    resolve_written_xml,
)

STEP_NAME = "02_localize"

_LOCALIZE_NUMERIC_FIELDS: tuple[str, ...] = (
    "ra",
    "dec",
    "ra_err",
    "dec_err",
    "glon",
    "glat",
    "glon_err",
    "glat_err",
    "ra_preloc",
    "dec_preloc",
    "pos_offset",
    "pos_err",
    "pos_r68",
    "pos_r95",
    "pos_r99",
    "pos_err_semimajor",
    "pos_err_semiminor",
    "pos_angle",
    "pos_ecc",
    "loglike_init",
    "loglike_base",
    "loglike_loc",
    "dloglike_loc",
)


def _strict_bool_flag(raw_value: Any) -> bool:
    """Accept only Python or NumPy boolean scalars; fail safe to ``False`` otherwise."""
    if isinstance(raw_value, bool):
        return raw_value
    if hasattr(raw_value, "item") and callable(raw_value.item):
        try:
            scalar = raw_value.item()
        except Exception:
            return False
        if isinstance(scalar, bool):
            return scalar
    return False


def _extract_localize_output(localize_raw: Any) -> dict[str, Any]:
    """Extract JSON-safe localization diagnostics with fail-safe convergence flags."""
    raw_map = localize_raw if isinstance(localize_raw, Mapping) else {}
    output: dict[str, Any] = {}
    for key in _LOCALIZE_NUMERIC_FIELDS:
        raw_val = raw_map.get(key)
        output[key] = float(raw_val) if is_finite_number(raw_val) else None
    for flag_key in ("fit_success", "fit_inbounds"):
        output[flag_key] = _strict_bool_flag(raw_map.get(flag_key))
    return output


def _advertised_outputs_exist(cached_result: Mapping[str, Any]) -> bool:
    """Return True when every non-null advertised output file in ``cached_result`` exists."""
    outputs = cached_result.get("outputs")
    if not isinstance(outputs, Mapping):
        return False
    primary_outputs = outputs.get("primary")
    if not isinstance(primary_outputs, Mapping):
        return False
    for key in ("config_yaml", "roi_fits", "roi_xml"):
        raw_path = primary_outputs.get(key)
        if not isinstance(raw_path, str) or not Path(raw_path).is_file():
            return False
    high_energy_outputs = outputs.get("high_energy")
    if isinstance(high_energy_outputs, Mapping):
        for key in ("config_yaml", "roi_fits", "roi_xml"):
            raw_path = high_energy_outputs.get(key)
            if raw_path is not None and (
                not isinstance(raw_path, str) or not Path(raw_path).is_file()
            ):
                return False
    return True


def _offset_record(
    ra1_deg: float, dec1_deg: float, ra2_deg: Any, dec2_deg: Any
) -> dict[str, float] | None:
    """Compute angular offset in degrees and arcminutes when the reference position is finite."""
    if not is_finite_number(ra2_deg) or not is_finite_number(dec2_deg):
        return None
    sep_deg = angular_separation_deg(ra1_deg, dec1_deg, float(ra2_deg), float(dec2_deg))
    return {"deg": sep_deg, "arcmin": sep_deg * 60.0}


def _run_single_localize(
    yaml_path: Path,
    config: LatWorkflowConfig,
    source_name: str,
    *,
    roi_stem: str,
) -> dict[str, Any]:
    """Run one joint-PSF ``GTAnalysis.localize`` sequence inside isolated ``PFILES``."""
    from fermipy.gtanalysis import GTAnalysis

    common, localize = config.common, config.localize

    with isolated_pfiles_env("fermipy_localize"):
        gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
        gta.setup(overwrite=True)
        gta.optimize()
        gta.free_sources(free=False)
        free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
        free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
        gta.free_sources(
            free=True,
            distance=localize.free_neighbor_radius_deg,
            minmax_ts=[localize.free_neighbor_min_ts, None],
            pars="norm",
            exclude=["galdiff", "isodiff"],
        )
        gta.free_source(source_name, free=True)
        prefit_result = fit_roi(
            gta,
            optimizer=common.optimizer,
            min_fit_quality=common.min_fit_quality,
            retries=common.retries,
            context=f"Localization pre-fit for {source_name!r}",
        )
        # Work around Fermitools 2.5.1 + fermipy 1.4.2 bug where setSourceMapImage()
        # does not refresh FITS-loaded sparse SourceMaps during _scan_position().
        if hasattr(gta, "set_source_morphology"):
            target_source = get_roi_source(gta, source_name)
            canonical_name = str(source_field(target_source, "name") or source_name)
            current_ra = source_field(target_source, "ra")
            current_dec = source_field(target_source, "dec")
            if is_finite_number(current_ra) and is_finite_number(current_dec):
                gta.set_source_morphology(
                    canonical_name,
                    spatial_model="PointSource",
                    spatial_pars={"ra": float(current_ra), "dec": float(current_dec)},
                    use_pylike=True,
                )
        localize_raw = gta.localize(
            source_name,
            dtheta_max=localize.search_radius_deg,
            nstep=localize.grid_steps,
            free_background=localize.free_background,
            update=True,
            make_plots=False,
            write_fits=True,
            write_npy=True,
        )
        # write_roi() writes roi_localized.fits, .npy, and component XMLs internally.
        gta.write_roi(roi_stem, make_plots=False)
        source_summary = extract_source_summary(gta, source_name)

    localize_output = _extract_localize_output(localize_raw)
    return sanitize_for_json(
        {
            **localize_output,
            "prefit_result": prefit_result,
            "source_summary": source_summary,
        }
    )


def run_localize(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 02 joint-PSF target localization (and optional >10 GeV comparison)."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, localize = config.common, config.localize
    source_name = resolve_source_name(target, common.catalog)

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    primary_tag = energy_threshold_tag(localize.primary_energy_min_mev)
    he_tag = energy_threshold_tag(localize.high_energy_min_mev)
    primary_dir = (
        psf_workspace_dir_for(output_dir, target.id, primary_tag)
        if common.reuse_workspaces
        else step_dir / f"psf_gt{primary_tag}"
    )
    high_energy_dir = (
        psf_workspace_dir_for(output_dir, target.id, he_tag)
        if common.reuse_workspaces
        else step_dir / f"gt{he_tag}"
    )
    result_path = step_dir / "localization.json"
    primary_yaml_path = primary_dir / "config.yaml"
    high_energy_yaml_path = high_energy_dir / "config.yaml"

    with exclusive_lock(target_dir / ".lat.lock"):
        required_files = (
            primary_yaml_path,
            resolve_written_file(primary_dir, "roi_localized", ".fits"),
            resolve_written_xml(primary_dir, "roi_localized"),
        )
        cached = is_step_completed(
            result_path, overwrite=common.overwrite, required_files=required_files
        )
        if cached is not None and _advertised_outputs_exist(cached):
            return cached

        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            step_dir.mkdir(parents=True, exist_ok=True)
            primary_dir.mkdir(parents=True, exist_ok=True)
            stage1 = load_stage1_inputs(output_dir, target)
            diffuse = resolve_diffuse_paths(
                common, localize.evclass, psf_evtypes=localize.psf_evtypes
            )

            common_render_kwargs: dict[str, Any] = {
                "common": common,
                "evfile": stage1.evfile,
                "scfile": stage1.scfile,
                "ltcube": stage1.ltcube,
                "ra_deg": target.ra_deg,
                "dec_deg": target.dec_deg,
                "tmin": stage1.tmin_met,
                "tmax": stage1.tmax_met,
                "zmax_deg": config.base.fermi.zmax_deg,
                "gtmktime_filter": config.base.fermi.gtmktime_filter,
                "roi_width_deg": config.resolve_roi_width_deg(target),
                "evclass": localize.evclass,
                "galdiff_path": diffuse.galdiff,
                "psf_evtypes": localize.psf_evtypes,
                "psf_isodiff_paths": diffuse.psf_isodiffs,
                "added_sources": state.added_sources,
            }
            primary_fermipy_config = build_fermipy_config(
                **common_render_kwargs,
                output_dir=primary_dir,
                energy_min_mev=localize.primary_energy_min_mev,
                energy_max_mev=localize.primary_energy_max_mev,
                pixel_size_deg=localize.primary_pixel_size_deg,
            )
            write_fermipy_config(primary_fermipy_config, primary_yaml_path)

            if localize.compare_high_energy:
                high_energy_dir.mkdir(parents=True, exist_ok=True)
                high_energy_fermipy_config = build_fermipy_config(
                    **common_render_kwargs,
                    output_dir=high_energy_dir,
                    energy_min_mev=localize.high_energy_min_mev,
                    energy_max_mev=localize.high_energy_max_mev,
                    pixel_size_deg=localize.high_energy_pixel_size_deg,
                )
                write_fermipy_config(high_energy_fermipy_config, high_energy_yaml_path)

            primary = _run_single_localize(
                primary_yaml_path, config, source_name, roi_stem="roi_localized"
            )
            if (
                primary.get("fit_success") is not True
                or primary.get("fit_inbounds") is not True
                or not is_finite_number(primary.get("ra"))
                or not is_finite_number(primary.get("dec"))
            ):
                raise RuntimeError(
                    f"Primary localization for {source_name!r} failed convergence or bounds check "
                    f"(fit_success={primary.get('fit_success')!r}, "
                    f"fit_inbounds={primary.get('fit_inbounds')!r}, "
                    f"ra={primary.get('ra')!r}, dec={primary.get('dec')!r}). "
                    "Inspect the primary localization outputs or widen "
                    "lat.localize.search_radius_deg."
                )

            primary_roi_fits = resolve_written_file(primary_dir, "roi_localized", ".fits")
            primary_roi_npy = resolve_written_file(primary_dir, "roi_localized", ".npy")
            primary_roi_xml = resolve_written_xml(primary_dir, "roi_localized")
            for label, artifact_path in (
                ("primary roi_localized FITS", primary_roi_fits),
                ("primary roi_localized XML", primary_roi_xml),
            ):
                if not artifact_path.is_file():
                    raise FileNotFoundError(
                        f"Expected {label} output not produced by write_roi(): {artifact_path}"
                    )

            primary["energy_min_mev"] = float(localize.primary_energy_min_mev)
            primary["energy_max_mev"] = float(localize.primary_energy_max_mev)
            primary["pixel_size_deg"] = float(localize.primary_pixel_size_deg)
            primary["psf_evtypes"] = [int(evtype) for evtype in localize.psf_evtypes]

            high_energy: dict[str, Any] | None = None
            high_energy_outputs: dict[str, Any] | None = None
            if localize.compare_high_energy:
                try:
                    high_energy = _run_single_localize(
                        high_energy_yaml_path, config, source_name, roi_stem="roi_localized"
                    )
                    if (
                        high_energy.get("fit_success") is not True
                        or high_energy.get("fit_inbounds") is not True
                    ):
                        high_energy["error"] = (
                            "High-energy localization did not converge in bounds "
                            f"(fit_success={high_energy.get('fit_success')!r}, "
                            f"fit_inbounds={high_energy.get('fit_inbounds')!r})."
                        )
                    elif not is_finite_number(high_energy.get("ra")) or not is_finite_number(
                        high_energy.get("dec")
                    ):
                        high_energy["fit_success"] = False
                        high_energy["error"] = (
                            "High-energy localization returned non-finite sky coordinates."
                        )
                    else:
                        high_energy["error"] = None
                except Exception as exc:
                    high_energy = {
                        "fit_success": False,
                        "fit_inbounds": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                high_energy["energy_min_mev"] = float(localize.high_energy_min_mev)
                high_energy["energy_max_mev"] = float(localize.high_energy_max_mev)
                high_energy["pixel_size_deg"] = float(localize.high_energy_pixel_size_deg)
                high_energy["psf_evtypes"] = [int(evtype) for evtype in localize.psf_evtypes]

                he_fits = resolve_written_file(high_energy_dir, "roi_localized", ".fits")
                he_xml = resolve_written_xml(high_energy_dir, "roi_localized")
                high_energy_outputs = {
                    "dir": str(high_energy_dir),
                    "config_yaml": str(high_energy_yaml_path),
                    "roi_fits": str(he_fits) if he_fits.is_file() else None,
                    "roi_xml": str(he_xml) if he_xml.is_file() else None,
                }

            primary_ra = float(primary["ra"])
            primary_dec = float(primary["dec"])
            offsets = {
                "vs_target_config": _offset_record(
                    primary_ra, primary_dec, target.ra_deg, target.dec_deg
                ),
                "vs_preloc": _offset_record(
                    primary_ra, primary_dec, primary.get("ra_preloc"), primary.get("dec_preloc")
                ),
                "vs_high_energy": (
                    _offset_record(
                        primary_ra,
                        primary_dec,
                        high_energy.get("ra"),
                        high_energy.get("dec"),
                    )
                    if (
                        high_energy is not None
                        and high_energy.get("fit_success") is True
                        and high_energy.get("fit_inbounds") is True
                    )
                    else None
                ),
            }

            outputs = {
                "primary": {
                    "dir": str(primary_dir),
                    "config_yaml": str(primary_yaml_path),
                    "roi_fits": str(primary_roi_fits),
                    "roi_npy": str(primary_roi_npy) if primary_roi_npy.is_file() else None,
                    "roi_xml": str(primary_roi_xml),
                },
                "high_energy": high_energy_outputs,
            }

            result = sanitize_for_json(
                {
                    "step": STEP_NAME,
                    "target_id": target.id,
                    "source_name": source_name,
                    "status": "completed",
                    "updated_at": utc_now_iso(),
                    "elapsed_sec": round(time.monotonic() - started_at, 3),
                    "catalog": common.catalog,
                    "ra": primary["ra"],
                    "dec": primary["dec"],
                    "pos_r68": primary["pos_r68"],
                    "pos_r95": primary["pos_r95"],
                    "pos_r99": primary["pos_r99"],
                    "pos_err_semimajor": primary["pos_err_semimajor"],
                    "pos_err_semiminor": primary["pos_err_semiminor"],
                    "pos_angle": primary["pos_angle"],
                    "ra_preloc": primary["ra_preloc"],
                    "dec_preloc": primary["dec_preloc"],
                    "primary": primary,
                    "high_energy": high_energy,
                    "offsets": offsets,
                    "outputs": outputs,
                }
            )
            atomic_write_json(result_path, result)

            state.localization = copy.deepcopy(
                {
                    "ra": result["ra"],
                    "dec": result["dec"],
                    "pos_r68": result["pos_r68"],
                    "pos_r95": result["pos_r95"],
                    "pos_r99": result["pos_r99"],
                    "pos_err_semimajor": result["pos_err_semimajor"],
                    "pos_err_semiminor": result["pos_err_semiminor"],
                    "pos_angle": result["pos_angle"],
                    "ra_preloc": result["ra_preloc"],
                    "dec_preloc": result["dec_preloc"],
                    "primary": result["primary"],
                    "high_energy": result["high_energy"],
                    "offsets": result["offsets"],
                }
            )
            state.workspaces["psf_primary"] = sanitize_for_json(
                {
                    "dir": str(primary_dir),
                    "config_yaml": str(primary_yaml_path),
                    "evclass": int(localize.evclass),
                    "psf_evtypes": [int(evtype) for evtype in localize.psf_evtypes],
                    "energy_min_mev": float(localize.primary_energy_min_mev),
                    "energy_max_mev": float(localize.primary_energy_max_mev),
                    "pixel_size_deg": float(localize.primary_pixel_size_deg),
                    "roi_localized_fits": str(primary_roi_fits),
                    "roi_localized_npy": (
                        str(primary_roi_npy) if primary_roi_npy.is_file() else None
                    ),
                    "roi_localized_xml": str(primary_roi_xml),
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
