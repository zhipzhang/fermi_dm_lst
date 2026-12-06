"""Per-target Fermi-LAT photon extraction (``gtselect`` -> ``gtmktime``)."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from ..config import ProjectConfig, TargetConfig, met_to_utc
from .fermitools import FermitoolsExecutionError, run_fermitools_app
from .manifests import (
    CommandRecord,
    ExtractManifest,
    LockContentionError,
    exclusive_lock,
    from_manifest_path,
    read_extract_manifest,
    to_manifest_path,
    write_extract_manifest,
)
from .weekly import StagedInputs, stage_inputs


def _read_events_count(evfile_path: Path) -> int:
    from astropy.io import fits

    return int(fits.getval(evfile_path, "NAXIS2", extname="EVENTS"))


def target_dir_for(output_dir: Path, target_id: str) -> Path:
    """Return ``<output_dir>/init/targets/<target_id>``."""
    return output_dir / "init" / "targets" / target_id


def extract_manifest_path_for(output_dir: Path, target_id: str) -> Path:
    """Return ``<output_dir>/init/targets/<target_id>/extract_manifest.json``."""
    return target_dir_for(output_dir, target_id) / "extract_manifest.json"


def _build_expected_params(config: ProjectConfig, target: TargetConfig) -> dict[str, Any]:
    resolved = config.resolve_target_extract_params(target)
    return {
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "roi_width_deg": resolved.roi_width_deg,
        "rad_deg": resolved.rad_deg,
        "emin_mev": resolved.emin_mev,
        "emax_mev": resolved.emax_mev,
        "zmax_deg": config.fermi.zmax_deg,
        "evclass": config.fermi.evclass,
        "evtype": config.fermi.evtype,
        "gtmktime_filter": config.fermi.gtmktime_filter,
        "roicut": False,
    }


def _build_time_range(staged: StagedInputs) -> dict[str, Any]:
    return {
        "tstart_met": staged.tstart_met,
        "tend_met": staged.tend_met,
        "tstart_utc": met_to_utc(staged.tstart_met),
        "tend_utc": met_to_utc(staged.tend_met),
    }


def _build_inputs_dict(staged: StagedInputs) -> dict[str, Any]:
    return {
        "spacecraft_path": to_manifest_path(staged.spacecraft_path, staged.output_dir),
        "spacecraft_source": to_manifest_path(staged.spacecraft_source, staged.output_dir),
        "spacecraft_fingerprint": dict(staged.spacecraft_fingerprint),
        "photon_list_path": to_manifest_path(staged.photon_list_path, staged.output_dir),
        "weekly_fingerprint": staged.weekly_fingerprint,
        "n_weekly_files": len(staged.weekly_files),
    }


def _target_metadata_dict(target: TargetConfig) -> dict[str, Any]:
    return {
        "id": target.id,
        "fl16y_name": target.fl16y_name,
        "fgl4_name": target.fgl4_name,
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "la_palma_zmin_deg": target.la_palma_zmin_deg,
        "role": target.role,
        "notes": target.notes,
    }


def _is_extract_reusable(
    manifest_path: Path,
    *,
    output_dir: Path,
    expected_params: dict[str, Any],
    expected_time_range: dict[str, Any],
    expected_inputs: dict[str, Any],
    overwrite: bool,
) -> ExtractManifest | None:
    if overwrite or not manifest_path.is_file():
        return None
    try:
        existing = read_extract_manifest(manifest_path)
    except (OSError, ValueError, KeyError):
        return None
    if existing.status != "completed":
        return None
    if (
        existing.params != expected_params
        or existing.time_range != expected_time_range
        or existing.inputs != expected_inputs
    ):
        return None
    evfile_rel = existing.outputs.get("evfile_path")
    if not isinstance(evfile_rel, str):
        return None
    if not from_manifest_path(evfile_rel, output_dir).is_file():
        return None
    return existing


def _extract_single_target(
    config: ProjectConfig,
    target: TargetConfig,
    staged: StagedInputs,
) -> ExtractManifest:
    """Run ``gtselect`` and ``gtmktime`` for one target and write its manifest."""
    output_dir = staged.output_dir
    target_dir = target_dir_for(output_dir, target.id)
    logs_dir = target_dir / "logs"

    manifest_path = extract_manifest_path_for(output_dir, target.id)
    expected_params = _build_expected_params(config, target)
    expected_time_range = _build_time_range(staged)
    expected_inputs = _build_inputs_dict(staged)

    gtselect_path = (target_dir / f"{target.id}_ev_sel.fits").resolve()
    ev_gti_path = (target_dir / f"{target.id}_ev_gti.fits").resolve()
    commands: list[CommandRecord] = []

    with exclusive_lock(target_dir / ".extract.lock"):
        reusable = _is_extract_reusable(
            manifest_path,
            output_dir=output_dir,
            expected_params=expected_params,
            expected_time_range=expected_time_range,
            expected_inputs=expected_inputs,
            overwrite=config.runtime.overwrite,
        )
        if reusable is not None:
            return reusable

        logs_dir.mkdir(parents=True, exist_ok=True)
        try:
            gtselect_params = {
                "infile": f"@{staged.photon_list_path}",
                "outfile": str(gtselect_path),
                "ra": target.ra_deg,
                "dec": target.dec_deg,
                "rad": expected_params["rad_deg"],
                "tmin": staged.tstart_met,
                "tmax": staged.tend_met,
                "emin": expected_params["emin_mev"],
                "emax": expected_params["emax_mev"],
                "zmax": config.fermi.zmax_deg,
                "evclass": config.fermi.evclass,
                "evtype": config.fermi.evtype,
                "chatter": config.runtime.chatter,
            }
            gtselect_record = run_fermitools_app(
                "gtselect",
                gtselect_params,
                log_path=logs_dir / "gtselect.log",
                output_dir=output_dir,
                atomic_output_param="outfile",
            )
            commands.append(gtselect_record)

            gtmktime_params = {
                "scfile": str(staged.spacecraft_path),
                "filter": config.fermi.gtmktime_filter,
                "roicut": "no",
                "evfile": str(gtselect_path),
                "outfile": str(ev_gti_path),
                "chatter": config.runtime.chatter,
            }
            gtmktime_record = run_fermitools_app(
                "gtmktime",
                gtmktime_params,
                log_path=logs_dir / "gtmktime.log",
                output_dir=output_dir,
                atomic_output_param="outfile",
            )
            commands.append(gtmktime_record)

            n_events = _read_events_count(ev_gti_path)

            kept_gtselect: str | None = None
            if config.extract.keep_gtselect_files and gtselect_path.is_file():
                kept_gtselect = to_manifest_path(gtselect_path, output_dir)
            elif gtselect_path.exists():
                gtselect_path.unlink(missing_ok=True)

            manifest = ExtractManifest(
                target=_target_metadata_dict(target),
                time_range=expected_time_range,
                params=expected_params,
                inputs=expected_inputs,
                outputs={
                    "evfile_path": to_manifest_path(ev_gti_path, output_dir),
                    "gtselect_path": kept_gtselect,
                    "n_events": n_events,
                },
                status="completed",
                commands=commands,
            )
            write_extract_manifest(manifest_path, manifest)
            return manifest
        except Exception as exc:
            if isinstance(exc, FermitoolsExecutionError):
                commands.append(exc.record)
            if not config.extract.keep_gtselect_files and gtselect_path.exists():
                gtselect_path.unlink(missing_ok=True)
            failed_manifest = ExtractManifest(
                target=_target_metadata_dict(target),
                time_range=expected_time_range,
                params=expected_params,
                inputs=expected_inputs,
                outputs={
                    "evfile_path": None,
                    "gtselect_path": (
                        to_manifest_path(gtselect_path, output_dir)
                        if config.extract.keep_gtselect_files and gtselect_path.is_file()
                        else None
                    ),
                    "n_events": None,
                },
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
                commands=commands,
            )
            write_extract_manifest(manifest_path, failed_manifest)
            return failed_manifest


def run_extract(
    config: ProjectConfig,
    *,
    target_ids: Sequence[str] | None = None,
    staged: StagedInputs | None = None,
) -> list[ExtractManifest]:
    """Extract photons and apply ``gtmktime`` (``roicut=no``) for selected targets."""
    targets = config.select_targets(target_ids)
    staged_inputs = staged if staged is not None else stage_inputs(config)

    effective_workers = min(config.runtime.n_workers, len(targets))
    results_by_id: dict[str, ExtractManifest] = {}

    if effective_workers <= 1:
        for target in targets:
            manifest = _extract_single_target(config, target, staged_inputs)
            results_by_id[target.id] = manifest
    else:
        with ProcessPoolExecutor(max_workers=effective_workers) as pool:
            future_to_target = {
                pool.submit(_extract_single_target, config, target, staged_inputs): target
                for target in targets
            }
            lock_errors: list[str] = []
            for future in as_completed(future_to_target):
                target = future_to_target[future]
                try:
                    results_by_id[target.id] = future.result()
                except LockContentionError as exc:
                    # Never overwrite another active process's manifest on lock contention.
                    lock_errors.append(f"{target.id}: {exc}")
                except Exception as exc:
                    target_dir = target_dir_for(staged_inputs.output_dir, target.id)
                    manifest_path = extract_manifest_path_for(
                        staged_inputs.output_dir, target.id
                    )
                    failed_manifest = ExtractManifest(
                        target=_target_metadata_dict(target),
                        time_range=_build_time_range(staged_inputs),
                        params=_build_expected_params(config, target),
                        inputs=_build_inputs_dict(staged_inputs),
                        outputs={
                            "evfile_path": None,
                            "gtselect_path": None,
                            "n_events": None,
                        },
                        status="failed",
                        error=f"{type(exc).__name__}: {exc}",
                        commands=[],
                    )
                    try:
                        with exclusive_lock(target_dir / ".extract.lock"):
                            write_extract_manifest(manifest_path, failed_manifest)
                    except LockContentionError as lock_exc:
                        lock_errors.append(f"{target.id}: {lock_exc}")
                    else:
                        results_by_id[target.id] = failed_manifest

            if lock_errors:
                raise LockContentionError(
                    "Extraction aborted due to active lock contention: "
                    + "; ".join(lock_errors)
                )

    ordered_results = [results_by_id[target.id] for target in targets]
    failed_ids = [m.target["id"] for m in ordered_results if m.status != "completed"]
    if failed_ids:
        raise RuntimeError(
            f"Extraction failed for target(s): {', '.join(failed_ids)}. "
            "Check each target's extract_manifest.json and logs/."
        )
    return ordered_results
