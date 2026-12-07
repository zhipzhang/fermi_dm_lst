"""Step 07 (``07_photons``): high-energy photon probabilities and zoomed counts maps."""

from __future__ import annotations

import copy
import csv
import dataclasses
import hashlib
import io
import json
import math
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.fermitools import isolated_pfiles_env, run_fermitools_app
from fermi_dm_lst.init.manifests import (
    CommandRecord,
    atomic_write_json,
    atomic_write_text,
    exclusive_lock,
    file_fingerprint,
    from_manifest_path,
    utc_now_iso,
)
from fermi_dm_lst.lat.config import (
    CONVERSION_MASK,
    EDISP_MASK,
    PSF_MASK,
    LatPhotonsConfig,
    LatWorkflowConfig,
    irfs_for_evclass,
    resolve_source_name,
)
from fermi_dm_lst.lat.runtime import angular_separation_deg, sanitize_for_json
from fermi_dm_lst.lat.state import (
    TargetState,
    fullband_workspace_dir_for,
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
    resolve_written_xml,
)

STEP_NAME = "07_photons"

_SOURCEVETO_BIT = 2048
_ULTRACLEANVETO_BIT = 1024
_CONVERSION_BITS: tuple[tuple[int, str], ...] = ((1, "FRONT"), (2, "BACK"))
_PSF_BITS: tuple[tuple[int, str], ...] = ((4, "PSF0"), (8, "PSF1"), (16, "PSF2"), (32, "PSF3"))
_EDISP_BITS: tuple[tuple[int, str], ...] = (
    (64, "EDISP0"),
    (128, "EDISP1"),
    (256, "EDISP2"),
    (512, "EDISP3"),
)

_CSV_COLUMNS: tuple[str, ...] = tuple(
    "energy_mev energy_gev ra dec time_met angsep_deg angsep_arcmin target_prob "
    "event_class_mask event_type_mask conversion_type psf_type edisp_type "
    "is_sourceveto is_ultracleanveto is_above_30gev is_above_100gev".split()
)


def _unwrap_numpy_scalar(value: Any) -> Any:
    item_method = getattr(value, "item", None)
    ndim = getattr(value, "ndim", None)
    if callable(item_method) and (ndim is None or ndim == 0):
        return item_method()
    return value


def decode_fermi_bitmask(raw_value: Any) -> int:
    """Decode a Fermi FITS ``32X`` MSB-first bit array or integer mask into an ``int`` bitmask."""
    scalar = _unwrap_numpy_scalar(raw_value)
    if isinstance(scalar, bool):
        raise ValueError(f"Fermi bitmask scalar cannot be a boolean: {raw_value!r}.")
    if isinstance(scalar, int):
        if scalar < 0:
            raise ValueError(f"Fermi bitmask integer must be >= 0, got {scalar!r}.")
        return int(scalar)

    if isinstance(raw_value, (str, bytes, bytearray, Mapping)):
        raise ValueError(
            f"Unsupported Fermi bitmask type {type(raw_value).__name__}: {raw_value!r}."
        )

    tolist_method = getattr(raw_value, "tolist", None)
    if callable(tolist_method):
        ndim = getattr(raw_value, "ndim", None)
        if ndim is not None and ndim != 1:
            raise ValueError(f"Fermi bitmask array must be 1D, got ndim={ndim}.")
        bits = tolist_method()
    elif isinstance(raw_value, Sequence):
        bits = list(raw_value)
    else:
        raise ValueError(f"Unsupported Fermi bitmask value: {raw_value!r}.")

    if not bits:
        raise ValueError("Fermi bitmask array must not be empty.")

    mask = 0
    for element in bits:
        bit_item = _unwrap_numpy_scalar(element)
        if isinstance(bit_item, bool):
            bit = 1 if bit_item else 0
        elif isinstance(bit_item, int) and bit_item in (0, 1):
            bit = int(bit_item)
        else:
            raise ValueError(f"Invalid bit element {element!r} in Fermi bitmask array.")
        mask = (mask << 1) | bit
    return mask


def _decode_single_bit_label(
    type_mask: int, family_mask: int, bit_labels: tuple[tuple[int, str], ...]
) -> str | None:
    active = type_mask & family_mask
    matches = [label for bit_val, label in bit_labels if active & bit_val]
    return matches[0] if len(matches) == 1 else None


def _sha256_fingerprint(payload: Mapping[str, Any]) -> str:
    canonical = json.dumps(sanitize_for_json(dict(payload)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _is_existing_file(raw_path: Any) -> bool:
    return isinstance(raw_path, str) and bool(raw_path.strip()) and Path(raw_path).is_file()


def _resolve_spectrum_roi_xml(
    output_dir: Path,
    target_id: str,
    state: TargetState,
    *,
    explicit_roi_xml: str | Path | None = None,
) -> Path:
    """Locate Step 04 authoritative ``roi_final.xml`` (explicit override > state > shared/step disk)."""
    if explicit_roi_xml is not None:
        explicit_path = Path(explicit_roi_xml).expanduser().resolve()
        if not explicit_path.is_file():
            raise RuntimeError(
                f"Explicitly provided lat.photons.input_roi_xml does not exist: {explicit_path}"
            )
        return explicit_path

    spectrum_state = state.spectrum if isinstance(state.spectrum, Mapping) else {}
    outputs_map = spectrum_state.get("outputs")
    workspaces_map = state.workspaces if isinstance(state.workspaces, Mapping) else {}
    fullband_ws = workspaces_map.get("fullband")
    candidates: list[Any] = [
        spectrum_state.get("roi_final_xml"),
        outputs_map.get("roi_xml") if isinstance(outputs_map, Mapping) else None,
        spectrum_state.get("roi_xml"),
        fullband_ws.get("roi_final_xml") if isinstance(fullband_ws, Mapping) else None,
    ]
    explicit_paths: list[Path] = []
    for raw in candidates:
        if isinstance(raw, str) and raw.strip():
            direct = Path(raw.strip())
            resolved = direct if direct.is_file() else from_manifest_path(raw.strip(), output_dir)
            explicit_paths.append(resolved)
            if resolved.is_file():
                return resolved

    if explicit_paths:
        raise RuntimeError(
            f"Step 04 (04_spectrum) roi_final.xml recorded in state.spectrum does not exist for "
            f"{target_id!r}: {explicit_paths[0]}"
        )

    for fallback_dir in (
        fullband_workspace_dir_for(output_dir, target_id),
        step_dir_for(output_dir, target_id, "04_spectrum"),
    ):
        fallback_xml = resolve_written_xml(fallback_dir, "roi_final")
        if fallback_xml.is_file():
            return fallback_xml

    expected = fullband_workspace_dir_for(output_dir, target_id) / "roi_final_00.xml"
    raise RuntimeError(
        f"Step 04 (04_spectrum) roi_final.xml is missing for {target_id!r}; "
        f"expected in state.spectrum or {expected}."
    )


def _cached_photons_valid(
    cached: Mapping[str, Any],
    *,
    expected_summary_fingerprint: str,
    expected_cmap_keys: Sequence[str],
) -> bool:
    if cached.get("summary_fingerprint") != expected_summary_fingerprint:
        return False
    outputs = cached.get("outputs")
    if not isinstance(outputs, Mapping):
        return False
    for key in (
        "ev_selected_fits",
        "ev_srcprob_fits",
        "high_energy_photons_json",
        "high_energy_photons_csv",
    ):
        if not _is_existing_file(outputs.get(key)):
            return False
    cmaps_out = outputs.get("cmaps")
    if not isinstance(cmaps_out, Mapping) or set(cmaps_out.keys()) != set(expected_cmap_keys):
        return False
    for cmap_key in expected_cmap_keys:
        entry = cmaps_out.get(cmap_key)
        if (
            not isinstance(entry, Mapping)
            or not _is_existing_file(entry.get("evfile"))
            or not _is_existing_file(entry.get("fits"))
        ):
            return False
    return True


def _find_column_name(
    col_names: Sequence[str], target_name: str, *, required: bool = True
) -> str | None:
    if target_name in col_names:
        return target_name
    normalized = target_name.strip().casefold()
    for candidate in col_names:
        if candidate.strip().casefold() == normalized:
            return candidate
    if required:
        raise RuntimeError(
            f"Required column {target_name!r} not found in FITS EVENTS columns: {list(col_names)}."
        )
    return None


def _read_srcprob_events(
    ev_srcprob_path: Path,
    *,
    source_name: str,
    active_ra: float,
    active_dec: float,
    photons_cfg: LatPhotonsConfig,
) -> tuple[int, list[dict[str, Any]]]:
    """Lazily read ``ev_srcprob.fits``, filter, decode Pass 8 bitmasks, and sort photons."""
    from astropy.io import fits

    with fits.open(ev_srcprob_path) as hdul:
        if "EVENTS" not in hdul:
            raise RuntimeError(f"Missing 'EVENTS' extension in {ev_srcprob_path}.")
        events_hdu = hdul["EVENTS"]
        col_names = list(events_hdu.columns.names)
        try:
            prob_col = _find_column_name(col_names, source_name, required=True)
        except RuntimeError as exc:
            raise RuntimeError(
                f"Target probability column {source_name!r} is absent from {ev_srcprob_path} "
                f"EVENTS table (available columns: {col_names})."
            ) from exc

        energy_col = _find_column_name(col_names, "ENERGY", required=True)
        ra_col = _find_column_name(col_names, "RA", required=True)
        dec_col = _find_column_name(col_names, "DEC", required=True)
        time_col = _find_column_name(col_names, "TIME", required=True)
        evclass_col = _find_column_name(col_names, "EVENT_CLASS", required=False)
        evtype_col = _find_column_name(col_names, "EVENT_TYPE", required=False)

        data = events_hdu.data
        if data is None or len(data) == 0:
            return 0, []

        n_events = len(data)
        energies = data[energy_col]
        ras = data[ra_col]
        decs = data[dec_col]
        times = data[time_col]
        probs = data[prob_col]
        evclasses = data[evclass_col] if evclass_col is not None else None
        evtypes = data[evtype_col] if evtype_col is not None else None

        filtered: list[dict[str, Any]] = []
        for idx in range(n_events):
            energy_mev = float(energies[idx])
            ra_val = float(ras[idx])
            dec_val = float(decs[idx])
            time_met = float(times[idx])
            target_prob = float(probs[idx])
            if not (
                math.isfinite(energy_mev)
                and math.isfinite(ra_val)
                and math.isfinite(dec_val)
                and math.isfinite(time_met)
                and math.isfinite(target_prob)
            ):
                continue

            if energy_mev < photons_cfg.table_energy_min_mev:
                continue
            if target_prob < photons_cfg.table_min_prob:
                continue

            angsep_deg = angular_separation_deg(active_ra, active_dec, ra_val, dec_val)
            if not math.isfinite(angsep_deg) or angsep_deg > photons_cfg.table_max_angsep_deg:
                continue

            class_mask = decode_fermi_bitmask(evclasses[idx]) if evclasses is not None else None
            type_mask = decode_fermi_bitmask(evtypes[idx]) if evtypes is not None else None

            filtered.append(
                {
                    "energy_mev": energy_mev,
                    "energy_gev": energy_mev / 1000.0,
                    "ra": ra_val,
                    "dec": dec_val,
                    "time_met": time_met,
                    "angsep_deg": angsep_deg,
                    "angsep_arcmin": angsep_deg * 60.0,
                    "target_prob": target_prob,
                    "event_class_mask": class_mask,
                    "event_type_mask": type_mask,
                    "conversion_type": (
                        _decode_single_bit_label(type_mask, CONVERSION_MASK, _CONVERSION_BITS)
                        if type_mask is not None
                        else None
                    ),
                    "psf_type": (
                        _decode_single_bit_label(type_mask, PSF_MASK, _PSF_BITS)
                        if type_mask is not None
                        else None
                    ),
                    "edisp_type": (
                        _decode_single_bit_label(type_mask, EDISP_MASK, _EDISP_BITS)
                        if type_mask is not None
                        else None
                    ),
                    "is_sourceveto": (
                        bool(class_mask & _SOURCEVETO_BIT) if class_mask is not None else None
                    ),
                    "is_ultracleanveto": (
                        bool(class_mask & _ULTRACLEANVETO_BIT) if class_mask is not None else None
                    ),
                    "is_above_30gev": energy_mev >= 30000.0,
                    "is_above_100gev": energy_mev >= 100000.0,
                }
            )

    filtered.sort(key=lambda row: (-row["energy_mev"], row["time_met"]))
    return n_events, filtered


def _read_cmap_total_counts(cmap_path: Path) -> int:
    """Lazily read total photon counts from a ``gtbin`` ``CMAP`` primary HDU."""
    import numpy as np
    from astropy.io import fits

    with fits.open(cmap_path) as hdul:
        if len(hdul) == 0 or hdul[0].data is None:
            raise RuntimeError(f"CMAP FITS file {cmap_path} has no primary image data.")
        data = np.asarray(hdul[0].data, dtype=float)
        finite = data[np.isfinite(data)]
        return int(round(float(np.sum(finite)))) if finite.size > 0 else 0


def _compute_photon_summary_stats(photons: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute summary counts and maximum-probability statistics over filtered photons."""

    def _count(min_energy_mev: float, min_prob: float = 0.0) -> int:
        return sum(
            1
            for row in photons
            if row["energy_mev"] >= min_energy_mev and row["target_prob"] >= min_prob
        )

    def _max_prob(min_energy_mev: float) -> float | None:
        probs = [row["target_prob"] for row in photons if row["energy_mev"] >= min_energy_mev]
        return max(probs) if probs else None

    return {
        "n_photons": len(photons),
        "n_ge_10gev": _count(10000.0),
        "n_ge_30gev": _count(30000.0),
        "n_ge_100gev": _count(100000.0),
        "n_ge_10gev_p50": _count(10000.0, 0.5),
        "n_ge_30gev_p50": _count(30000.0, 0.5),
        "n_ge_100gev_p50": _count(100000.0, 0.5),
        "n_ge_10gev_p90": _count(10000.0, 0.9),
        "n_ge_30gev_p90": _count(30000.0, 0.9),
        "n_ge_100gev_p90": _count(100000.0, 0.9),
        "highest_energy_mev": photons[0]["energy_mev"] if photons else None,
        "highest_energy_gev": photons[0]["energy_gev"] if photons else None,
        "highest_energy_prob": photons[0]["target_prob"] if photons else None,
        "max_prob_ge_10gev": _max_prob(10000.0),
        "max_prob_ge_30gev": _max_prob(30000.0),
        "max_prob_ge_100gev": _max_prob(100000.0),
    }


def _write_photons_csv(csv_path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=_CSV_COLUMNS, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({col: row.get(col) for col in _CSV_COLUMNS} for row in rows)
    atomic_write_text(csv_path, buffer.getvalue())


def _run_gtselect(
    *,
    infile: Path,
    outfile: Path,
    ra: float,
    dec: float,
    rad: float,
    tmin: float,
    tmax: float,
    emin: float,
    emax: float,
    zmax: float,
    evclass: int,
    evtype: int,
    chatter: int,
    log_path: Path,
    output_dir: Path,
) -> CommandRecord:
    return run_fermitools_app(
        "gtselect",
        {
            "infile": str(infile),
            "outfile": str(outfile),
            "ra": ra,
            "dec": dec,
            "rad": rad,
            "tmin": tmin,
            "tmax": tmax,
            "emin": emin,
            "emax": emax,
            "zmax": zmax,
            "evclass": evclass,
            "evtype": evtype,
            "chatter": chatter,
        },
        log_path=log_path,
        output_dir=output_dir,
        atomic_output_param="outfile",
    )


def run_photons(config: LatWorkflowConfig, target: TargetConfig) -> dict[str, Any]:
    """Execute Step 07 high-energy photon association probabilities and zoomed counts maps."""
    config.validate()
    output_dir = config.base.paths.output_dir
    common, spectrum, photons_cfg = config.common, config.spectrum, config.photons
    source_name = resolve_source_name(target, common.catalog)

    cmap_tags = [energy_threshold_tag(emin) for emin in photons_cfg.cmap_energy_min_mev_list]
    if len(set(cmap_tags)) != len(cmap_tags):
        raise ValueError("lat.photons.cmap_energy_min_mev_list produces duplicate energy tags.")
    expected_cmap_keys = [f"cmap_{tag}" for tag in cmap_tags]

    target_dir = lat_target_dir_for(output_dir, target.id)
    step_dir = step_dir_for(output_dir, target.id, STEP_NAME)
    logs_dir = step_dir / "logs"
    summary_path = step_dir / "photons_summary.json"
    photons_json_path = step_dir / "high_energy_photons.json"
    photons_csv_path = step_dir / "high_energy_photons.csv"
    ev_selected_path = step_dir / "ev_selected.fits"
    ev_srcprob_path = step_dir / "ev_srcprob.fits"

    with exclusive_lock(target_dir / ".lat.lock"):
        started_at = time.monotonic()
        state = load_target_state(output_dir, target, source_name)
        try:
            stage1 = load_stage1_inputs(output_dir, target)
            roi_final_xml = _resolve_spectrum_roi_xml(
                output_dir,
                target.id,
                state,
                explicit_roi_xml=photons_cfg.input_roi_xml,
            )
            roi_stat = file_fingerprint(roi_final_xml)

            active_ra, active_dec = state.active_position(include_extension=True)
            evclass = int(spectrum.evclass)
            evtype = int(spectrum.evtype)
            if isinstance(state.spectrum, Mapping):
                saved_evclass = state.spectrum.get("evclass")
                saved_evtype = state.spectrum.get("evtype")
                if saved_evclass is not None and int(saved_evclass) != evclass:
                    raise RuntimeError(
                        f"Step 04 (04_spectrum) state evclass ({saved_evclass}) does not match "
                        f"current lat.spectrum.evclass ({evclass}); re-run 04_spectrum first."
                    )
                if saved_evtype is not None and int(saved_evtype) != evtype:
                    raise RuntimeError(
                        f"Step 04 (04_spectrum) state evtype ({saved_evtype}) does not match "
                        f"current lat.spectrum.evtype ({evtype}); re-run 04_spectrum first."
                    )
            irfs = irfs_for_evclass(evclass)
            zmax_deg = float(config.base.fermi.zmax_deg)
            chatter = int(config.base.runtime.chatter)

            summary_fingerprint = _sha256_fingerprint(
                {
                    "source_name": source_name,
                    "active_ra": float(active_ra),
                    "active_dec": float(active_dec),
                    "evfile": str(stage1.evfile),
                    "scfile": str(stage1.scfile),
                    "tmin": float(stage1.tmin_met),
                    "tmax": float(stage1.tmax_met),
                    "roi_final_xml": str(roi_final_xml),
                    "roi_final_xml_size": roi_stat["size"],
                    "roi_final_xml_mtime_ns": roi_stat["mtime_ns"],
                    "evclass": evclass,
                    "evtype": evtype,
                    "irfs": irfs,
                    "zmax_deg": zmax_deg,
                    "photons_config": dataclasses.asdict(photons_cfg),
                }
            )
            cached = is_step_completed(summary_path, overwrite=common.overwrite)
            if cached is not None and _cached_photons_valid(
                cached,
                expected_summary_fingerprint=summary_fingerprint,
                expected_cmap_keys=expected_cmap_keys,
            ):
                return cached

            step_dir.mkdir(parents=True, exist_ok=True)
            logs_dir.mkdir(parents=True, exist_ok=True)

            npix = max(1, round(photons_cfg.cmap_width_deg / photons_cfg.cmap_pixel_size_deg))
            select_radius_deg = min(
                180.0,
                max(
                    float(photons_cfg.srcprob_radius_deg),
                    float(photons_cfg.table_max_angsep_deg),
                    0.5 * math.hypot(npix, npix) * float(photons_cfg.cmap_pixel_size_deg) + 0.5,
                ),
            )
            command_records: list[CommandRecord] = []
            cmap_entries: list[tuple[str, str, float, Path, Path]] = []

            with isolated_pfiles_env("fermitools_photons"):
                command_records.append(
                    _run_gtselect(
                        infile=stage1.evfile,
                        outfile=ev_selected_path,
                        ra=float(active_ra),
                        dec=float(active_dec),
                        rad=select_radius_deg,
                        tmin=float(stage1.tmin_met),
                        tmax=float(stage1.tmax_met),
                        emin=float(photons_cfg.srcprob_energy_min_mev),
                        emax=float(photons_cfg.srcprob_energy_max_mev),
                        zmax=zmax_deg,
                        evclass=evclass,
                        evtype=evtype,
                        chatter=chatter,
                        log_path=logs_dir / "gtselect_srcprob.log",
                        output_dir=output_dir,
                    )
                )
                command_records.append(
                    run_fermitools_app(
                        "gtdiffrsp",
                        {
                            "evfile": str(ev_selected_path),
                            "scfile": str(stage1.scfile),
                            "srcmdl": str(roi_final_xml),
                            "irfs": irfs,
                            "clobber": "yes",
                            "chatter": chatter,
                        },
                        log_path=logs_dir / "gtdiffrsp.log",
                        output_dir=output_dir,
                    )
                )
                command_records.append(
                    run_fermitools_app(
                        "gtsrcprob",
                        {
                            "evfile": str(ev_selected_path),
                            "scfile": str(stage1.scfile),
                            "outfile": str(ev_srcprob_path),
                            "srcmdl": str(roi_final_xml),
                            "irfs": irfs,
                            "chatter": chatter,
                        },
                        log_path=logs_dir / "gtsrcprob.log",
                        output_dir=output_dir,
                        atomic_output_param="outfile",
                    )
                )

                for emin_mev, tag, cmap_key in zip(
                    photons_cfg.cmap_energy_min_mev_list, cmap_tags, expected_cmap_keys, strict=True
                ):
                    ev_cmap_path = step_dir / f"ev_cmap_{tag}.fits"
                    cmap_path = step_dir / f"cmap_{tag}.fits"
                    command_records.append(
                        _run_gtselect(
                            infile=ev_srcprob_path,
                            outfile=ev_cmap_path,
                            ra=float(active_ra),
                            dec=float(active_dec),
                            rad=select_radius_deg,
                            tmin=float(stage1.tmin_met),
                            tmax=float(stage1.tmax_met),
                            emin=float(emin_mev),
                            emax=float(photons_cfg.srcprob_energy_max_mev),
                            zmax=zmax_deg,
                            evclass=evclass,
                            evtype=evtype,
                            chatter=chatter,
                            log_path=logs_dir / f"gtselect_cmap_{tag}.log",
                            output_dir=output_dir,
                        )
                    )
                    command_records.append(
                        run_fermitools_app(
                            "gtbin",
                            {
                                "algorithm": "CMAP",
                                "evfile": str(ev_cmap_path),
                                "scfile": str(stage1.scfile),
                                "outfile": str(cmap_path),
                                "nxpix": npix,
                                "nypix": npix,
                                "binsz": float(photons_cfg.cmap_pixel_size_deg),
                                "coordsys": "CEL",
                                "xref": float(active_ra),
                                "yref": float(active_dec),
                                "axisrot": 0.0,
                                "proj": "TAN",
                                "chatter": chatter,
                            },
                            log_path=logs_dir / f"gtbin_cmap_{tag}.log",
                            output_dir=output_dir,
                            atomic_output_param="outfile",
                        )
                    )
                    cmap_entries.append((cmap_key, tag, float(emin_mev), ev_cmap_path, cmap_path))

            if not ev_srcprob_path.is_file():
                raise FileNotFoundError(f"Expected gtsrcprob output missing: {ev_srcprob_path}")

            n_events_srcprob, photons = _read_srcprob_events(
                ev_srcprob_path,
                source_name=source_name,
                active_ra=float(active_ra),
                active_dec=float(active_dec),
                photons_cfg=photons_cfg,
            )
            summary_stats = _compute_photon_summary_stats(photons)

            cmap_summaries: dict[str, dict[str, Any]] = {}
            cmap_outputs: dict[str, dict[str, Any]] = {}
            for cmap_key, tag, emin_mev, ev_cmap_path, cmap_path in cmap_entries:
                if not cmap_path.is_file():
                    raise FileNotFoundError(f"Expected gtbin CMAP output missing: {cmap_path}")
                total_counts = _read_cmap_total_counts(cmap_path)
                cmap_summaries[cmap_key] = {
                    "tag": tag,
                    "energy_min_mev": emin_mev,
                    "energy_max_mev": float(photons_cfg.srcprob_energy_max_mev),
                    "npix": int(npix),
                    "pixel_size_deg": float(photons_cfg.cmap_pixel_size_deg),
                    "width_deg": float(photons_cfg.cmap_width_deg),
                    "evfile": str(ev_cmap_path),
                    "fits": str(cmap_path),
                    "total_counts": total_counts,
                }
                cmap_outputs[cmap_key] = {
                    "tag": tag,
                    "energy_min_mev": emin_mev,
                    "evfile": str(ev_cmap_path),
                    "fits": str(cmap_path),
                }

            photons_table_payload = sanitize_for_json(
                {
                    "step": STEP_NAME,
                    "target_id": target.id,
                    "source_name": source_name,
                    "updated_at": utc_now_iso(),
                    "position": {"ra": float(active_ra), "dec": float(active_dec)},
                    "evclass": evclass,
                    "evtype": evtype,
                    "irfs": irfs,
                    "table_energy_min_mev": float(photons_cfg.table_energy_min_mev),
                    "table_max_angsep_deg": float(photons_cfg.table_max_angsep_deg),
                    "table_min_prob": float(photons_cfg.table_min_prob),
                    "n_photons": len(photons),
                    "summary": summary_stats,
                    "photons": photons,
                }
            )
            atomic_write_json(photons_json_path, photons_table_payload)
            _write_photons_csv(photons_csv_path, photons)

            outputs = {
                "dir": str(step_dir),
                "ev_selected_fits": str(ev_selected_path),
                "ev_srcprob_fits": str(ev_srcprob_path),
                "high_energy_photons_json": str(photons_json_path),
                "high_energy_photons_csv": str(photons_csv_path),
                "photons_summary_json": str(summary_path),
                "cmaps": cmap_outputs,
            }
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
                    "evclass": evclass,
                    "evtype": evtype,
                    "irfs": irfs,
                    "zmax_deg": zmax_deg,
                    "roi_final_xml": str(roi_final_xml),
                    "select_radius_deg": select_radius_deg,
                    "srcprob_energy_min_mev": float(photons_cfg.srcprob_energy_min_mev),
                    "srcprob_energy_max_mev": float(photons_cfg.srcprob_energy_max_mev),
                    "srcprob_radius_deg": float(photons_cfg.srcprob_radius_deg),
                    "table_energy_min_mev": float(photons_cfg.table_energy_min_mev),
                    "table_max_angsep_deg": float(photons_cfg.table_max_angsep_deg),
                    "table_min_prob": float(photons_cfg.table_min_prob),
                    "cmap_energy_min_mev_list": [
                        float(emin) for emin in photons_cfg.cmap_energy_min_mev_list
                    ],
                    "cmap_width_deg": float(photons_cfg.cmap_width_deg),
                    "cmap_pixel_size_deg": float(photons_cfg.cmap_pixel_size_deg),
                    "cmap_npix": int(npix),
                    "n_events_srcprob": n_events_srcprob,
                    "n_photons": len(photons),
                    "summary": summary_stats,
                    "cmaps": cmap_summaries,
                    "commands": [record.to_dict() for record in command_records],
                    "outputs": outputs,
                }
            )
            atomic_write_json(summary_path, result)

            state.photons = copy.deepcopy(
                {
                    "photons_summary_json": str(summary_path),
                    "high_energy_photons_json": str(photons_json_path),
                    "high_energy_photons_csv": str(photons_csv_path),
                    "ev_srcprob_fits": str(ev_srcprob_path),
                    "roi_final_xml": str(roi_final_xml),
                    "evclass": evclass,
                    "evtype": evtype,
                    "irfs": irfs,
                    "n_events_srcprob": n_events_srcprob,
                    "n_photons": len(photons),
                    "summary": result["summary"],
                    "cmaps": result["cmaps"],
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
