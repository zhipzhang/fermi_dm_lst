"""Shared Stage 1 input loading, output resolution, and failure recording for Stage 2 steps."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.extract import extract_manifest_path_for
from fermi_dm_lst.init.ltcube import ltcube_manifest_path_for
from fermi_dm_lst.init.manifests import (
    atomic_write_json,
    from_manifest_path,
    read_extract_manifest,
    read_ltcube_manifest,
    utc_now_iso,
)
from fermi_dm_lst.lat.runtime import is_finite_number, sanitize_for_json
from fermi_dm_lst.lat.state import TargetState, save_target_state


@dataclass(frozen=True)
class Stage1Inputs:
    """Validated Stage 1 deliverables required by Stage 2 ``fermipy`` steps."""

    evfile: Path
    scfile: Path
    ltcube: Path
    tmin_met: float
    tmax_met: float


def _require_manifest_file(raw_path: Any, output_dir: Path, label: str) -> Path:
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError(f"Stage 1 manifest is missing {label}.")
    resolved = from_manifest_path(raw_path, output_dir)
    if not resolved.is_file():
        raise FileNotFoundError(f"Stage 1 {label} does not exist: {resolved}")
    return resolved


def load_stage1_inputs(output_dir: Path, target: TargetConfig) -> Stage1Inputs:
    """Load and validate Stage 1 extract and livetime cube deliverables for ``target``."""
    extract_path = extract_manifest_path_for(output_dir, target.id)
    if not extract_path.is_file():
        raise FileNotFoundError(
            f"Stage 1 extract manifest not found for {target.id!r}: {extract_path}"
        )
    extract_manifest = read_extract_manifest(extract_path)
    if extract_manifest.status != "completed":
        raise RuntimeError(
            f"Stage 1 extract status for {target.id!r} is {extract_manifest.status!r} "
            "(expected 'completed')."
        )

    evfile = _require_manifest_file(
        extract_manifest.outputs.get("evfile_path"), output_dir, f"{target.id} evfile_path"
    )
    scfile = _require_manifest_file(
        extract_manifest.inputs.get("spacecraft_path"), output_dir, f"{target.id} spacecraft_path"
    )
    tmin_raw = extract_manifest.time_range.get("tstart_met")
    tmax_raw = extract_manifest.time_range.get("tend_met")
    if (
        not is_finite_number(tmin_raw)
        or not is_finite_number(tmax_raw)
        or float(tmin_raw) >= float(tmax_raw)
    ):
        raise ValueError(
            f"Invalid Stage 1 time_range for {target.id!r}: {extract_manifest.time_range!r}."
        )

    ltcube_path = ltcube_manifest_path_for(output_dir)
    if not ltcube_path.is_file():
        raise FileNotFoundError(f"Stage 1 ltcube manifest not found: {ltcube_path}")
    ltcube_manifest = read_ltcube_manifest(ltcube_path)
    if ltcube_manifest.full_ltcube.status != "completed":
        raise RuntimeError(
            f"Stage 1 full_ltcube status is {ltcube_manifest.full_ltcube.status!r} "
            "(expected 'completed')."
        )
    ltcube = _require_manifest_file(ltcube_manifest.full_ltcube.path, output_dir, "full_ltcube")

    return Stage1Inputs(
        evfile=evfile,
        scfile=scfile,
        ltcube=ltcube,
        tmin_met=float(tmin_raw),
        tmax_met=float(tmax_raw),
    )


def energy_threshold_tag(energy_mev: float) -> str:
    """Format an energy threshold in MeV as a compact lowercase tag (e.g. ``1gev``)."""
    if not is_finite_number(energy_mev) or float(energy_mev) <= 0.0:
        raise ValueError(f"energy_mev must be finite and > 0, got {energy_mev!r}.")
    value = float(energy_mev)
    unit, scaled = ("gev", value / 1000.0) if value >= 1000.0 else ("mev", value)
    if math.isclose(scaled, round(scaled), rel_tol=0.0, abs_tol=1e-6):
        return f"{int(round(scaled))}{unit}"
    return f"{scaled:g}{unit}".lower()


def resolve_written_file(directory: Path, stem: str, suffix: str) -> Path:
    """Resolve ``<stem><suffix>`` or component-suffixed ``<stem>_00<suffix>`` in ``directory``."""
    normalized_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    primary = directory / f"{stem}{normalized_suffix}"
    if primary.is_file():
        return primary
    component_zero = directory / f"{stem}_00{normalized_suffix}"
    if component_zero.is_file():
        return component_zero
    if directory.is_dir():
        for candidate in sorted(directory.glob(f"{stem}_[0-9]*{normalized_suffix}")):
            if candidate.is_file():
                return candidate
    return primary


def resolve_written_xml(directory: Path, stem: str) -> Path:
    """Resolve ``<stem>.xml`` or component-suffixed ``<stem>_00.xml`` written by ``fermipy``."""
    return resolve_written_file(directory, stem, ".xml")


def record_step_failure(
    result_path: Path,
    state: TargetState,
    output_dir: Path,
    step_name: str,
    target_id: str,
    source_name: str,
    exc: BaseException,
    elapsed_sec: float,
) -> dict[str, Any]:
    """Write a ``status="failed"`` result JSON and persist the failure in ``target_state.json``."""
    error_message = f"{type(exc).__name__}: {exc}"
    payload = sanitize_for_json(
        {
            "step": step_name,
            "target_id": target_id,
            "source_name": source_name,
            "status": "failed",
            "error": error_message,
            "updated_at": utc_now_iso(),
            "elapsed_sec": round(float(elapsed_sec), 3),
        }
    )
    atomic_write_json(result_path, payload)
    state.record_step(step_name, "failed", error=error_message)
    save_target_state(output_dir, state)
    return payload
