"""Step 05 (``05_tsmap``): residual and multi-index target TS map generation."""

from __future__ import annotations

import copy
import math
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
    apply_saved_spectrum,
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
    workspace_matches_selection,
    xml_stem_for_load_xml,
)

STEP_NAME = "05_tsmap"


def _format_index_token(index: float) -> str:
    """Format a spectral index without lossy rounding so distinct indices never collide."""
    return repr(float(index))


def _residual_map_prefix(index: float) -> str:
    return f"residual_idx{_format_index_token(index)}"


def _target_map_prefix(index: float) -> str:
    return f"target_idx{_format_index_token(index)}"


def _is_existing_file(raw_path: Any) -> bool:
    return isinstance(raw_path, str) and bool(raw_path.strip()) and Path(raw_path).is_file()


def _advertised_outputs_exist(
    cached_result: Mapping[str, Any],
    *,
    expected_target_indices: Sequence[float],
    expected_residual_index: float | None = None,
) -> bool:
    """Return True when every advertised TS map deliverable in ``cached_result`` exists."""
    outputs = cached_result.get("outputs")
    if not isinstance(outputs, Mapping):
        return False

    if not _is_existing_file(outputs.get("config_yaml")):
        return False
    if not _is_existing_file(outputs.get("residual_tsmap_fits")):
        return False
    residual_npy = outputs.get("residual_tsmap_npy")
    if residual_npy is not None and not _is_existing_file(residual_npy):
        return False

    if expected_residual_index is not None:
        cached_residual_idx = cached_result.get("residual_index")
        if (
            not is_finite_number(cached_residual_idx)
            or abs(float(cached_residual_idx) - float(expected_residual_index)) > 1e-9
        ):
            return False

    expected_prefixes = [_target_map_prefix(index) for index in expected_target_indices]
    target_tsmaps = outputs.get("target_tsmaps")
    if not isinstance(target_tsmaps, Mapping):
        return False
    if set(target_tsmaps.keys()) != set(expected_prefixes):
        return False

    for prefix in expected_prefixes:
        entry = target_tsmaps.get(prefix)
        if not isinstance(entry, Mapping):
            return False
        if not _is_existing_file(entry.get("fits")):
            return False
        npy_path = entry.get("npy")
        if npy_path is not None and not _is_existing_file(npy_path):
            return False

    cached_target_maps = cached_result.get("target_maps")
    if isinstance(cached_target_maps, Mapping):
        if len(cached_target_maps) != len(expected_target_indices):
            return False
        for prefix, expected_idx in zip(expected_prefixes, expected_target_indices, strict=True):
            map_entry = cached_target_maps.get(prefix)
            if not isinstance(map_entry, Mapping):
                return False
            cached_idx = map_entry.get("index")
            if (
                not is_finite_number(cached_idx)
                or abs(float(cached_idx) - float(expected_idx)) > 1e-9
            ):
                return False

    return True


def _resolve_tsmap_fits(step_dir: Path, prefix: str, tsmap_raw: Any) -> Path:
    """Resolve the FITS file produced by ``GTAnalysis.tsmap`` in ``step_dir``."""
    raw_file = tsmap_raw.get("file") if isinstance(tsmap_raw, Mapping) else None
    if isinstance(raw_file, str) and raw_file.strip():
        candidate = Path(raw_file.strip())
        resolved = candidate if candidate.is_absolute() else (step_dir / candidate)
        if resolved.is_file():
            return resolved

    if step_dir.is_dir():
        for pattern in (f"{prefix}_*tsmap*.fits", f"{prefix}*.fits"):
            for candidate in sorted(step_dir.glob(pattern)):
                if candidate.is_file():
                    return candidate

    raise FileNotFoundError(
        f"Expected TS map FITS output not produced in {step_dir} for prefix {prefix!r} "
        f"(reported file={raw_file!r})."
    )


def _squeeze_leading_unit_axes(array: Any) -> Any:
    while getattr(array, "ndim", 0) > 2 and array.shape[0] == 1:
        array = array[0]
    return array


def _extract_wcs_from_map_obj(map_obj: Any) -> Any | None:
    geom = getattr(map_obj, "geom", None)
    if geom is not None:
        wcs = getattr(geom, "wcs", None)
        if wcs is not None:
            return wcs
    return getattr(map_obj, "wcs", None)


def _extract_tsmap_metrics(tsmap_raw: Any, fits_path: Path) -> dict[str, float | None]:
    """Extract peak TS, sqrt(TS), and celestial peak ``(ra, dec)`` from map or FITS+WCS."""
    import numpy as np
    from astropy.io import fits
    from astropy.wcs import WCS

    raw_map = tsmap_raw if isinstance(tsmap_raw, Mapping) else {}
    ts_obj = raw_map.get("ts")
    sqrt_obj = raw_map.get("sqrt_ts")

    ts_data = (
        np.asarray(getattr(ts_obj, "data", ts_obj), dtype=float) if ts_obj is not None else None
    )
    sqrt_data = (
        np.asarray(getattr(sqrt_obj, "data", sqrt_obj), dtype=float)
        if sqrt_obj is not None
        else None
    )
    wcs = _extract_wcs_from_map_obj(ts_obj) if ts_obj is not None else None

    if ts_data is None or sqrt_data is None or wcs is None:
        try:
            with fits.open(fits_path) as hdul:
                if ts_data is None and len(hdul) > 0 and hdul[0].data is not None:
                    ts_data = np.asarray(hdul[0].data, dtype=float)
                if wcs is None and len(hdul) > 0:
                    candidate_wcs = WCS(hdul[0].header)
                    if candidate_wcs.has_celestial:
                        wcs = candidate_wcs
                if (
                    sqrt_data is None
                    and "SQRT_TS_MAP" in hdul
                    and hdul["SQRT_TS_MAP"].data is not None
                ):
                    sqrt_data = np.asarray(hdul["SQRT_TS_MAP"].data, dtype=float)
        except OSError:
            if ts_data is None:
                raise

    peak_ts: float | None = None
    peak_sqrt_ts: float | None = None
    peak_ra: float | None = None
    peak_dec: float | None = None

    if ts_data is not None:
        ts_data = _squeeze_leading_unit_axes(ts_data)
    if sqrt_data is not None:
        sqrt_data = _squeeze_leading_unit_axes(sqrt_data)

    if ts_data is not None and ts_data.ndim == 2 and ts_data.size > 0:
        finite_mask = np.isfinite(ts_data)
        if np.any(finite_mask):
            masked_ts = np.where(finite_mask, ts_data, -np.inf)
            iy, ix = np.unravel_index(int(np.argmax(masked_ts)), ts_data.shape)
            peak_ts = float(ts_data[iy, ix])

            if (
                sqrt_data is not None
                and sqrt_data.shape == ts_data.shape
                and is_finite_number(sqrt_data[iy, ix])
            ):
                peak_sqrt_ts = float(sqrt_data[iy, ix])
            elif peak_ts >= 0.0:
                peak_sqrt_ts = math.sqrt(peak_ts)

            if wcs is not None and getattr(wcs, "has_celestial", False):
                sky_coord = wcs.celestial.pixel_to_world(float(ix), float(iy))
                icrs = sky_coord.icrs
                ra_deg = float(icrs.ra.deg) % 360.0
                dec_deg = float(icrs.dec.deg)
                if is_finite_number(ra_deg) and is_finite_number(dec_deg):
                    peak_ra = ra_deg
                    peak_dec = dec_deg

    return {
        "peak_ts": peak_ts,
        "peak_sqrt_ts": peak_sqrt_ts,
        "peak_ra": peak_ra,
        "peak_dec": peak_dec,
    }


def _summarize_tsmap_output(
    tsmap_raw: Any,
    *,
    step_dir: Path,
    prefix: str,
    index: float,
    exclude: list[str] | None,
) -> dict[str, Any]:
    """Resolve TS map files on disk and build a JSON-safe summary entry."""
    fits_path = _resolve_tsmap_fits(step_dir, prefix, tsmap_raw)
    npy_path = fits_path.with_suffix(".npy")
    metrics = _extract_tsmap_metrics(tsmap_raw, fits_path)

    raw_map = tsmap_raw if isinstance(tsmap_raw, Mapping) else {}
    raw_name = raw_map.get("name")
    raw_loglike = raw_map.get("loglike")

    return sanitize_for_json(
        {
            "prefix": prefix,
            "name": str(raw_name).strip()
            if raw_name is not None and str(raw_name).strip()
            else fits_path.stem,
            "index": float(index),
            "exclude": list(exclude) if exclude is not None else None,
            "file": fits_path.name,
            "fits": str(fits_path),
            "npy": str(npy_path) if npy_path.is_file() else None,
            "peak_ts": metrics["peak_ts"],
            "peak_sqrt_ts": metrics["peak_sqrt_ts"],
            "peak_ra": metrics["peak_ra"],
            "peak_dec": metrics["peak_dec"],
            "loglike": float(raw_loglike) if is_finite_number(raw_loglike) else None,
        }
    )


def run_tsmap(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 05 residual and source-excluded multi-index TS map generation."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, spectrum, tsmap_cfg = config.common, config.spectrum, config.tsmap
    source_name = resolve_source_name(target, common.catalog)

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    result_path = step_dir / "tsmap.json"

    with exclusive_lock(target_dir / ".lat.lock"):
        cached = is_step_completed(result_path, overwrite=common.overwrite)
        if cached is not None and _advertised_outputs_exist(
            cached,
            expected_target_indices=tsmap_cfg.target_indices,
            expected_residual_index=tsmap_cfg.residual_index,
        ):
            return cached

        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            step_dir.mkdir(parents=True, exist_ok=True)
            stage1 = load_stage1_inputs(output_dir, target)
            diffuse = resolve_diffuse_paths(common, tsmap_cfg.evclass)

            active_ra_deg, active_dec_deg = state.active_position(include_extension=True)
            active_morphology = state.active_morphology()

            explicit_xml_path: Path | None = None
            if tsmap_cfg.input_roi_xml is not None:
                explicit_xml_path = Path(tsmap_cfg.input_roi_xml).expanduser().resolve()
                if not explicit_xml_path.is_file():
                    raise FileNotFoundError(
                        f"Explicit tsmap input_roi_xml does not exist: {explicit_xml_path}"
                    )

            reuse_roi_path: Path | None = None
            workspace_dir = step_dir
            if tsmap_cfg.input_roi_dir is not None:
                explicit_ws = Path(tsmap_cfg.input_roi_dir).expanduser().resolve()
                explicit_yaml = explicit_ws / "config.yaml"
                if not explicit_yaml.is_file():
                    raise FileNotFoundError(
                        f"Explicit tsmap input_roi_dir is missing config.yaml: {explicit_yaml}"
                    )
                reuse_roi_path = resolve_roi_load_path(explicit_ws, tsmap_cfg.input_roi_name)
                if reuse_roi_path is None:
                    raise FileNotFoundError(
                        f"Saved ROI {tsmap_cfg.input_roi_name!r} not found in {explicit_ws}."
                    )
                workspace_dir = explicit_ws
            elif common.reuse_workspaces:
                recorded_fb = state.workspaces.get("fullband")
                if workspace_matches_selection(
                    recorded_fb,
                    evclass=tsmap_cfg.evclass,
                    evtype=tsmap_cfg.evtype,
                    energy_min_mev=tsmap_cfg.energy_min_mev,
                    energy_max_mev=tsmap_cfg.energy_max_mev,
                    pixel_size_deg=common.pixel_size_deg,
                ):
                    candidate_ws = Path(str(recorded_fb["dir"]))
                    candidate_roi = resolve_roi_load_path(candidate_ws, tsmap_cfg.input_roi_name)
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
                    energy_min_mev=tsmap_cfg.energy_min_mev,
                    energy_max_mev=tsmap_cfg.energy_max_mev,
                    zmax_deg=config.base.fermi.zmax_deg,
                    gtmktime_filter=config.base.fermi.gtmktime_filter,
                    roi_width_deg=config.resolve_roi_width_deg(target),
                    evclass=tsmap_cfg.evclass,
                    galdiff_path=diffuse.galdiff,
                    isodiff_path=diffuse.isodiff,
                    evtype=tsmap_cfg.evtype,
                    added_sources=state.added_sources,
                )
                write_fermipy_config(fermipy_config, yaml_path)

            from fermipy.gtanalysis import GTAnalysis

            residual_prefix = _residual_map_prefix(tsmap_cfg.residual_index)
            target_raw_by_prefix: list[tuple[str, float, Any]] = []
            applied_spectrum: dict[str, Any] | None = None

            with isolated_pfiles_env("fermipy_tsmap"):
                gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
                if reuse_roi_path is not None and hasattr(gta, "load_roi"):
                    gta.setup(overwrite=False)
                    gta.load_roi(str(reuse_roi_path))
                    if explicit_xml_path is not None and hasattr(gta, "load_xml"):
                        gta.load_xml(xml_stem_for_load_xml(explicit_xml_path))
                    fit_result: dict[str, Any] = {
                        "reused_roi": str(reuse_roi_path),
                        "loaded_xml": str(explicit_xml_path) if explicit_xml_path else None,
                        "fit_success": True,
                        "fit_status": 0,
                        "fit_quality": common.min_fit_quality,
                    }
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
                    target_spatial_model = str(
                        active_morphology.get("spatial_model") or "PointSource"
                    )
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

                    if explicit_xml_path is not None and hasattr(gta, "load_xml"):
                        gta.load_xml(xml_stem_for_load_xml(explicit_xml_path))
                    else:
                        applied_spectrum = apply_saved_spectrum(gta, source_name, state)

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
                        context=f"TS map pre-fit for {source_name!r}",
                    )

                separate_output = step_dir.resolve() != workspace_dir.resolve()
                residual_kwargs: dict[str, Any] = {
                    "prefix": residual_prefix,
                    "model": {
                        "Index": float(tsmap_cfg.residual_index),
                        "SpatialModel": "PointSource",
                    },
                    "exclude": None,
                    "max_kernel_radius": tsmap_cfg.max_kernel_radius_deg,
                    "write_fits": True,
                    "write_npy": True,
                    "make_plots": False,
                }
                if separate_output:
                    residual_kwargs["outfile"] = str(step_dir / f"{residual_prefix}_tsmap.fits")
                residual_raw = gta.tsmap(**residual_kwargs)

                for index in tsmap_cfg.target_indices:
                    target_prefix = _target_map_prefix(index)
                    target_kwargs: dict[str, Any] = {
                        "prefix": target_prefix,
                        "model": {"Index": float(index), "SpatialModel": "PointSource"},
                        "exclude": [source_name],
                        "max_kernel_radius": tsmap_cfg.max_kernel_radius_deg,
                        "write_fits": True,
                        "write_npy": True,
                        "make_plots": False,
                    }
                    if separate_output:
                        target_kwargs["outfile"] = str(step_dir / f"{target_prefix}_tsmap.fits")
                    target_raw = gta.tsmap(**target_kwargs)
                    target_raw_by_prefix.append((target_prefix, float(index), target_raw))

            residual_entry = _summarize_tsmap_output(
                residual_raw,
                step_dir=step_dir,
                prefix=residual_prefix,
                index=float(tsmap_cfg.residual_index),
                exclude=None,
            )

            target_maps: dict[str, dict[str, Any]] = {}
            target_tsmap_outputs: dict[str, dict[str, str | None]] = {}
            for target_prefix, index, target_raw in target_raw_by_prefix:
                if target_prefix in target_maps:
                    raise ValueError(
                        f"Duplicate TS map prefix {target_prefix!r} produced by "
                        f"lat.tsmap.target_indices={tsmap_cfg.target_indices!r}."
                    )
                entry = _summarize_tsmap_output(
                    target_raw,
                    step_dir=step_dir,
                    prefix=target_prefix,
                    index=index,
                    exclude=[source_name],
                )
                target_maps[target_prefix] = entry
                target_tsmap_outputs[target_prefix] = {
                    "fits": entry["fits"],
                    "npy": entry["npy"],
                }

            outputs: dict[str, Any] = {
                "dir": str(step_dir),
                "workspace_dir": str(workspace_dir),
                "reused_roi": str(reuse_roi_path) if reuse_roi_path is not None else None,
                "loaded_xml": str(explicit_xml_path) if explicit_xml_path is not None else None,
                "config_yaml": str(yaml_path),
                "residual_tsmap_fits": residual_entry["fits"],
                "residual_tsmap_npy": residual_entry["npy"],
                "target_tsmaps": target_tsmap_outputs,
                "tsmap_json": str(result_path),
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
                    "evclass": int(tsmap_cfg.evclass),
                    "evtype": int(tsmap_cfg.evtype),
                    "energy_min_mev": float(tsmap_cfg.energy_min_mev),
                    "energy_max_mev": float(tsmap_cfg.energy_max_mev),
                    "residual_index": float(tsmap_cfg.residual_index),
                    "target_indices": [float(index) for index in tsmap_cfg.target_indices],
                    "max_kernel_radius_deg": float(tsmap_cfg.max_kernel_radius_deg),
                    "applied_spectrum": applied_spectrum,
                    "fit_result": fit_result,
                    "residual": residual_entry,
                    "target_maps": target_maps,
                    "outputs": outputs,
                }
            )
            atomic_write_json(result_path, result)

            state.tsmap = copy.deepcopy(
                {
                    "residual": result["residual"],
                    "target_maps": result["target_maps"],
                    "residual_index": result["residual_index"],
                    "target_indices": result["target_indices"],
                    "residual_tsmap_fits": residual_entry["fits"],
                    "tsmap_json": str(result_path),
                    "evclass": int(tsmap_cfg.evclass),
                    "evtype": int(tsmap_cfg.evtype),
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
