"""Shared Stage 1 input loading, output resolution, and failure recording for Stage 2 steps."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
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
from fermi_dm_lst.lat.state import (
    TargetState,
    fullband_workspace_dir_for,
    save_target_state,
    step_dir_for,
)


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


_COMPONENT_XML_SUFFIX_RE = re.compile(r"_[0-9]{2}$")


def xml_stem_for_load_xml(xml_path: str | Path) -> str:
    """Return the path prefix expected by ``GTAnalysis.load_xml()`` (strips ``_00.xml``/``.xml``).

    ``fermipy.GTBinnedAnalysis.get_model_path`` unconditionally appends ``file_suffix`` (e.g.
    ``_00``) and ``.xml`` to the supplied argument; passing ``roi_final_00.xml`` directly would
    otherwise resolve to ``roi_final_00_00.xml``.
    """
    path = Path(xml_path)
    stem = path.stem if path.suffix.lower() == ".xml" else path.name
    stem = _COMPONENT_XML_SUFFIX_RE.sub("", stem)
    return str(path.parent / stem)


def resolve_roi_load_path(workspace_dir: Path, roi_name: str) -> Path | None:
    """Locate a saved ``fermipy`` ``write_roi`` artifact (``.npy`` preferred, else ``.fits``)."""
    candidate = Path(roi_name)
    if candidate.is_absolute() and candidate.is_file():
        return candidate
    cleaned = roi_name
    for ext in (".npy", ".fits", ".xml"):
        if cleaned.lower().endswith(ext):
            cleaned = cleaned[: -len(ext)]
            break
    for ext in (".npy", ".fits"):
        resolved = workspace_dir / f"{cleaned}{ext}"
        if resolved.is_file():
            return resolved
    return None


def workspace_matches_selection(
    recorded: Mapping[str, Any] | None,
    *,
    evclass: int,
    energy_min_mev: float,
    energy_max_mev: float,
    pixel_size_deg: float,
    evtype: int | None = None,
    psf_evtypes: Sequence[int] | None = None,
) -> bool:
    """Return True when a recorded shared workspace matches the requested data-cube selection."""
    if not isinstance(recorded, Mapping):
        return False
    raw_dir = recorded.get("dir")
    if not isinstance(raw_dir, str) or not Path(raw_dir).is_dir():
        return False
    config_yaml = Path(raw_dir) / "config.yaml"
    if not config_yaml.is_file():
        return False
    try:
        if int(recorded.get("evclass")) != int(evclass):
            return False
        if not math.isclose(
            float(recorded.get("energy_min_mev")), float(energy_min_mev), rel_tol=0.0, abs_tol=1e-6
        ):
            return False
        if not math.isclose(
            float(recorded.get("energy_max_mev")), float(energy_max_mev), rel_tol=0.0, abs_tol=1e-6
        ):
            return False
        if not math.isclose(
            float(recorded.get("pixel_size_deg")), float(pixel_size_deg), rel_tol=0.0, abs_tol=1e-6
        ):
            return False
        if psf_evtypes is not None:
            rec_psf = recorded.get("psf_evtypes")
            if not isinstance(rec_psf, Sequence) or [int(x) for x in rec_psf] != [
                int(x) for x in psf_evtypes
            ]:
                return False
        elif evtype is not None:
            if int(recorded.get("evtype")) != int(evtype):
                return False
    except (TypeError, ValueError):
        return False
    return True


def resolve_authoritative_roi_xml(
    output_dir: Path,
    target_id: str,
    state: TargetState,
    *,
    explicit_roi_xml: str | Path | None = None,
    require_exists: bool = True,
) -> Path | None:
    """Resolve the authoritative Step 04 ``roi_final`` XML (explicit override > state > disk)."""
    if explicit_roi_xml is not None:
        explicit_path = Path(explicit_roi_xml).expanduser().resolve()
        if not explicit_path.is_file():
            raise FileNotFoundError(f"Explicitly provided input ROI XML does not exist: {explicit_path}")
        return explicit_path

    candidates: list[Path] = []
    for raw in (
        state.spectrum.get("roi_final_xml") if isinstance(state.spectrum, Mapping) else None,
        (
            state.workspaces.get("fullband", {}).get("roi_final_xml")
            if isinstance(state.workspaces, Mapping)
            and isinstance(state.workspaces.get("fullband"), Mapping)
            else None
        ),
    ):
        if isinstance(raw, str) and raw.strip():
            candidates.append(Path(raw.strip()))

    candidates.append(resolve_written_xml(fullband_workspace_dir_for(output_dir, target_id), "roi_final"))
    candidates.append(resolve_written_xml(step_dir_for(output_dir, target_id, "04_spectrum"), "roi_final"))

    for candidate in candidates:
        if candidate.is_file():
            return candidate

    if require_exists:
        expected = fullband_workspace_dir_for(output_dir, target_id) / "roi_final_00.xml"
        raise FileNotFoundError(
            f"Step 04 (04_spectrum) roi_final XML not found for {target_id!r}; "
            f"run 04_spectrum first or pass --roi-xml explicitly (expected {expected})."
        )
    return None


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
