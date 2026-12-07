"""Per-target persistent state and step completion helpers for Stage 2."""

from __future__ import annotations

import copy
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.init.manifests import VALID_STATUSES, atomic_write_json, utc_now_iso

LAT_SCHEMA_VERSION = 1


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return False


def _validate_lat_schema_version(raw_version: Any) -> int:
    if (
        isinstance(raw_version, bool)
        or not isinstance(raw_version, int)
        or raw_version != LAT_SCHEMA_VERSION
    ):
        raise ValueError(
            f"Unsupported TargetState schema_version: {raw_version!r} "
            f"(expected integer {LAT_SCHEMA_VERSION})."
        )
    return raw_version


def lat_target_dir_for(output_dir: Path, target_id: str) -> Path:
    """Return ``<output_dir>/lat/<target_id>``."""
    return Path(output_dir) / "lat" / target_id


def step_dir_for(output_dir: Path, target_id: str, step_name: str) -> Path:
    """Return ``<output_dir>/lat/<target_id>/<step_name>``."""
    return lat_target_dir_for(output_dir, target_id) / step_name


def fullband_workspace_dir_for(output_dir: Path, target_id: str) -> Path:
    """Return shared full-band ROI workspace ``<output_dir>/lat/<target_id>/roi_fullband``."""
    return lat_target_dir_for(output_dir, target_id) / "roi_fullband"


def psf_workspace_dir_for(output_dir: Path, target_id: str, energy_tag: str) -> Path:
    """Return shared joint-PSF ROI workspace ``<output_dir>/lat/<target_id>/roi_psf_gt<tag>``."""
    cleaned = energy_tag.strip().lower().removeprefix("gt")
    return lat_target_dir_for(output_dir, target_id) / f"roi_psf_gt{cleaned}"


def target_state_path_for(output_dir: Path, target_id: str) -> Path:
    """Return ``<output_dir>/lat/<target_id>/target_state.json``."""
    return lat_target_dir_for(output_dir, target_id) / "target_state.json"


@dataclass
class TargetState:
    """Persistent Stage 2 science state accumulated across Steps 01-07."""

    target_id: str
    source_name: str
    fl16y_name: str
    fgl4_name: str
    initial_position: dict[str, float]
    added_sources: list[dict[str, Any]] = field(default_factory=list)
    localization: dict[str, Any] = field(default_factory=dict)
    morphology: dict[str, Any] = field(default_factory=dict)
    spectrum: dict[str, Any] = field(default_factory=dict)
    tsmap: dict[str, Any] = field(default_factory=dict)
    lightcurve: dict[str, Any] = field(default_factory=dict)
    photons: dict[str, Any] = field(default_factory=dict)
    workspaces: dict[str, Any] = field(default_factory=dict)
    steps: dict[str, dict[str, Any]] = field(default_factory=dict)
    updated_at: str = field(default_factory=utc_now_iso)
    schema_version: int = LAT_SCHEMA_VERSION

    def active_position(self, *, include_extension: bool = True) -> tuple[float, float]:
        """Return the best adopted sky position ``(ra_deg, dec_deg)`` for this target."""
        if (
            include_extension
            and self.morphology.get("is_extended") is True
            and _is_finite_number(self.morphology.get("ra"))
            and _is_finite_number(self.morphology.get("dec"))
        ):
            return (float(self.morphology["ra"]), float(self.morphology["dec"]))

        loc = self.localization["primary"] if "primary" in self.localization else self.localization
        if (
            isinstance(loc, Mapping)
            and loc.get("fit_success") is True
            and loc.get("fit_inbounds") is True
            and _is_finite_number(loc.get("ra"))
            and _is_finite_number(loc.get("dec"))
        ):
            return (float(loc["ra"]), float(loc["dec"]))

        return (
            float(self.initial_position["ra_deg"]),
            float(self.initial_position["dec_deg"]),
        )

    def active_morphology(self) -> dict[str, Any]:
        """Return the active spatial model dict (extended only when confirmed)."""
        spatial_model = self.morphology.get("spatial_model")
        if (
            self.morphology.get("is_extended") is True
            and isinstance(spatial_model, str)
            and spatial_model.strip()
        ):
            model: dict[str, Any] = {
                "is_extended": True,
                "spatial_model": spatial_model.strip(),
            }
            spatial_width = self.morphology.get("spatial_width")
            if _is_finite_number(spatial_width):
                model["spatial_width"] = float(spatial_width)
            if _is_finite_number(self.morphology.get("ra")) and _is_finite_number(
                self.morphology.get("dec")
            ):
                model["ra"] = float(self.morphology["ra"])
                model["dec"] = float(self.morphology["dec"])
            return model
        return {"is_extended": False, "spatial_model": "PointSource", "spatial_width": None}

    def record_step(self, step_name: str, status: str, *, error: str | None = None) -> None:
        """Record execution status for a Stage 2 step."""
        if not isinstance(step_name, str) or not step_name.strip():
            raise ValueError("step_name must be a non-empty string.")
        if status not in VALID_STATUSES:
            raise ValueError(
                f"Invalid step status {status!r}; expected one of {sorted(VALID_STATUSES)}."
            )
        now_iso = utc_now_iso()
        self.steps[step_name] = {
            "status": status,
            "updated_at": now_iso,
            "error": error,
        }
        self.updated_at = now_iso

    def to_dict(self) -> dict[str, Any]:
        """Serialize this target state into a JSON-ready dictionary."""
        return {
            "schema_version": self.schema_version,
            "updated_at": self.updated_at,
            "target_id": self.target_id,
            "source_name": self.source_name,
            "fl16y_name": self.fl16y_name,
            "fgl4_name": self.fgl4_name,
            "initial_position": copy.deepcopy(self.initial_position),
            "added_sources": copy.deepcopy(self.added_sources),
            "localization": copy.deepcopy(self.localization),
            "morphology": copy.deepcopy(self.morphology),
            "spectrum": copy.deepcopy(self.spectrum),
            "tsmap": copy.deepcopy(self.tsmap),
            "lightcurve": copy.deepcopy(self.lightcurve),
            "photons": copy.deepcopy(self.photons),
            "workspaces": copy.deepcopy(self.workspaces),
            "steps": copy.deepcopy(self.steps),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TargetState:
        """Deserialize and validate a ``TargetState`` dictionary."""
        version = _validate_lat_schema_version(data.get("schema_version"))
        initial = data.get("initial_position")
        if (
            not isinstance(initial, Mapping)
            or not _is_finite_number(initial.get("ra_deg"))
            or not _is_finite_number(initial.get("dec_deg"))
        ):
            raise ValueError(
                "TargetState requires finite initial_position['ra_deg'] and ['dec_deg']."
            )

        raw_steps = data.get("steps", {})
        if not isinstance(raw_steps, Mapping):
            raise ValueError("TargetState 'steps' must be a mapping.")

        return cls(
            schema_version=version,
            updated_at=str(data.get("updated_at", utc_now_iso())),
            target_id=str(data["target_id"]),
            source_name=str(data["source_name"]),
            fl16y_name=str(data["fl16y_name"]),
            fgl4_name=str(data["fgl4_name"]),
            initial_position={
                "ra_deg": float(initial["ra_deg"]),
                "dec_deg": float(initial["dec_deg"]),
            },
            added_sources=copy.deepcopy(list(data.get("added_sources", []))),
            localization=copy.deepcopy(dict(data.get("localization", {}))),
            morphology=copy.deepcopy(dict(data.get("morphology", {}))),
            spectrum=copy.deepcopy(dict(data.get("spectrum", {}))),
            tsmap=copy.deepcopy(dict(data.get("tsmap", {}))),
            lightcurve=copy.deepcopy(dict(data.get("lightcurve", {}))),
            photons=copy.deepcopy(dict(data.get("photons", {}))),
            workspaces=copy.deepcopy(dict(data.get("workspaces", {}))),
            steps=copy.deepcopy(dict(raw_steps)),
        )


def read_target_state(path: Path) -> TargetState:
    """Read and validate a ``target_state.json`` file from ``path``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected JSON object in {path}.")
    return TargetState.from_dict(payload)


def load_target_state(output_dir: Path, target: TargetConfig, source_name: str) -> TargetState:
    """Load existing ``target_state.json`` or create a fresh ``TargetState`` for ``target``."""
    state_path = target_state_path_for(output_dir, target.id)
    if state_path.is_file():
        state = read_target_state(state_path)
        if state.target_id != target.id:
            raise ValueError(
                f"Target state at {state_path} belongs to {state.target_id!r}, "
                f"expected {target.id!r}."
            )
        return state
    return TargetState(
        target_id=target.id,
        source_name=source_name,
        fl16y_name=target.fl16y_name,
        fgl4_name=target.fgl4_name,
        initial_position={"ra_deg": float(target.ra_deg), "dec_deg": float(target.dec_deg)},
    )


def save_target_state(output_dir: Path, state: TargetState) -> Path:
    """Atomically write ``state`` to ``<output_dir>/lat/<target_id>/target_state.json``."""
    state.updated_at = utc_now_iso()
    state_path = target_state_path_for(output_dir, state.target_id)
    atomic_write_json(state_path, state.to_dict())
    return state_path


def is_step_completed(
    result_path: Path,
    *,
    overwrite: bool = False,
    required_files: Sequence[Path] = (),
) -> dict[str, Any] | None:
    """Return parsed JSON dict if a step result is completed and all required files exist."""
    if overwrite or not result_path.is_file():
        return None
    try:
        payload = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "completed":
        return None
    for required_path in required_files:
        if not Path(required_path).is_file():
            return None
    return payload
