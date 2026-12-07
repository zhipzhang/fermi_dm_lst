"""Stage 2 environment preflight: Stage 1 artifacts, diffuse templates, and catalog checks."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fermi_dm_lst.init.extract import extract_manifest_path_for
from fermi_dm_lst.init.ltcube import ltcube_manifest_path_for
from fermi_dm_lst.init.manifests import (
    from_manifest_path,
    read_extract_manifest,
    read_ltcube_manifest,
)
from fermi_dm_lst.lat.config import (
    LatCommonConfig,
    LatWorkflowConfig,
    irfs_for_evclass,
    resolve_source_name,
    validate_psf_evtypes,
)

_GALDIFF_FILENAME = "gll_iem_v07.fits"
_PSF_EVTYPE_TO_INDEX: dict[int, int] = {4: 0, 8: 1, 16: 2, 32: 3}


@dataclass(frozen=True)
class ResolvedDiffusePaths:
    """Resolved Galactic and isotropic diffuse template paths for a Fermi-LAT IRF."""

    galdiff: Path
    isodiff: Path
    psf_isodiffs: dict[int, Path] = field(default_factory=dict)


@dataclass
class PreflightReport:
    """Summary of Stage 2 preflight verification checks."""

    ok: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    target_status: dict[str, dict[str, Any]] = field(default_factory=dict)
    ltcube_status: dict[str, Any] = field(default_factory=dict)
    diffuse_paths: dict[str, ResolvedDiffusePaths] = field(default_factory=dict)
    catalog_checked: bool = False


def _diffuse_search_dirs() -> list[Path]:
    candidates: list[Path] = []
    if fermi_diff := os.environ.get("FERMI_DIFFUSE_DIR"):
        candidates.append(Path(fermi_diff).expanduser())
    if fermi_dir := os.environ.get("FERMI_DIR"):
        candidates.append(Path(fermi_dir).expanduser() / "refdata" / "fermi" / "galdiffuse")
    if conda_prefix := os.environ.get("CONDA_PREFIX"):
        candidates.append(
            Path(conda_prefix).expanduser()
            / "share"
            / "fermitools"
            / "refdata"
            / "fermi"
            / "galdiffuse"
        )

    unique: list[Path] = []
    seen: set[Path] = set()
    for directory in candidates:
        resolved = directory.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def _find_in_dirs(filename: str, search_dirs: Sequence[Path], label: str) -> Path:
    searched: list[Path] = []
    for directory in search_dirs:
        candidate = directory / filename
        searched.append(candidate)
        if candidate.is_file():
            return candidate
    if not searched:
        raise FileNotFoundError(
            f"Could not find {label} ({filename}): no diffuse search directories configured. "
            "Set FERMI_DIFFUSE_DIR, FERMI_DIR, or CONDA_PREFIX, or configure an explicit path."
        )
    searched_text = ", ".join(str(path) for path in searched)
    raise FileNotFoundError(f"Could not find {label} ({filename}); searched: {searched_text}.")


def resolve_diffuse_paths(
    common: LatCommonConfig,
    evclass: int,
    *,
    psf_evtypes: Sequence[int] = (),
) -> ResolvedDiffusePaths:
    """Resolve Galactic and isotropic diffuse templates for ``evclass`` and optional PSF types."""
    irfs = irfs_for_evclass(evclass)
    psf_tuple = tuple(psf_evtypes)
    if psf_tuple:
        validate_psf_evtypes(psf_tuple, "psf_evtypes")

    search_dirs = _diffuse_search_dirs()

    if common.galdiff.strip().lower() != "auto":
        galdiff_path = Path(common.galdiff).expanduser()
        if not galdiff_path.is_file():
            raise FileNotFoundError(f"Configured lat.galdiff file does not exist: {galdiff_path}")
    else:
        galdiff_path = _find_in_dirs(_GALDIFF_FILENAME, search_dirs, "Galactic diffuse template")

    iso_filename = f"iso_{irfs}_v1.txt"
    iso_setting = common.isodiff_dir.strip()
    if iso_setting.lower() != "auto":
        iso_base = Path(iso_setting).expanduser()
        if iso_base.is_dir():
            iso_search_dirs = [iso_base.resolve()]
            isodiff_path = _find_in_dirs(
                iso_filename, iso_search_dirs, "isotropic diffuse template"
            )
        elif iso_base.is_file() and not psf_tuple:
            iso_search_dirs = [iso_base.parent.resolve()]
            isodiff_path = iso_base
        else:
            raise FileNotFoundError(
                f"Configured lat.isodiff_dir directory does not exist: {iso_base}"
            )
    else:
        iso_search_dirs = search_dirs
        isodiff_path = _find_in_dirs(iso_filename, iso_search_dirs, "isotropic diffuse template")

    psf_isodiffs: dict[int, Path] = {}
    for psf_evtype in psf_tuple:
        psf_index = _PSF_EVTYPE_TO_INDEX[psf_evtype]
        psf_filename = f"iso_{irfs}_PSF{psf_index}_v1.txt"
        psf_isodiffs[psf_evtype] = _find_in_dirs(
            psf_filename, iso_search_dirs, f"PSF{psf_index} isotropic template"
        )

    return ResolvedDiffusePaths(
        galdiff=galdiff_path,
        isodiff=isodiff_path,
        psf_isodiffs=psf_isodiffs,
    )


def _check_target_extract(
    config: LatWorkflowConfig,
    target_id: str,
    errors: list[str],
) -> dict[str, Any]:
    output_dir = config.base.paths.output_dir
    manifest_path = extract_manifest_path_for(output_dir, target_id)
    if not manifest_path.is_file():
        msg = f"Target {target_id!r} extract manifest not found: {manifest_path}"
        errors.append(msg)
        return {"ok": False, "manifest_path": str(manifest_path), "error": msg}

    try:
        manifest = read_extract_manifest(manifest_path)
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Target {target_id!r} extract manifest is unreadable ({manifest_path}): {exc}"
        errors.append(msg)
        return {"ok": False, "manifest_path": str(manifest_path), "error": msg}

    target_ok = True
    if manifest.status != "completed":
        errors.append(
            f"Target {target_id!r} Stage 1 extract status is {manifest.status!r} "
            "(expected 'completed')."
        )
        target_ok = False

    evfile_path: Path | None = None
    evfile_rel = manifest.outputs.get("evfile_path")
    if not isinstance(evfile_rel, str) or not evfile_rel.strip():
        errors.append(f"Target {target_id!r} extract manifest is missing outputs.evfile_path.")
        target_ok = False
    else:
        evfile_path = from_manifest_path(evfile_rel, output_dir)
        if not evfile_path.is_file():
            errors.append(
                f"Target {target_id!r} extracted event file does not exist: {evfile_path}"
            )
            target_ok = False

    sc_rel = manifest.inputs.get("spacecraft_path")
    sc_path = (
        from_manifest_path(sc_rel, output_dir)
        if isinstance(sc_rel, str) and sc_rel.strip()
        else config.base.paths.spacecraft_file
    )
    if not sc_path.is_file() and config.base.paths.spacecraft_file.is_file():
        sc_path = config.base.paths.spacecraft_file
    if not sc_path.is_file():
        errors.append(f"Target {target_id!r} spacecraft file does not exist: {sc_path}")
        target_ok = False

    return {
        "ok": target_ok,
        "status": manifest.status,
        "manifest_path": str(manifest_path),
        "evfile": str(evfile_path) if evfile_path is not None else None,
        "spacecraft": str(sc_path),
        "n_events": manifest.outputs.get("n_events"),
    }


def _check_ltcube(
    config: LatWorkflowConfig,
    errors: list[str],
    warnings: list[str],
) -> dict[str, Any]:
    output_dir = config.base.paths.output_dir
    ltcube_manifest_path = ltcube_manifest_path_for(output_dir)
    if not ltcube_manifest_path.is_file():
        msg = f"Stage 1 ltcube manifest not found: {ltcube_manifest_path}"
        errors.append(msg)
        return {"ok": False, "manifest_path": str(ltcube_manifest_path), "error": msg}

    try:
        manifest = read_ltcube_manifest(ltcube_manifest_path)
    except (OSError, ValueError, KeyError) as exc:
        msg = f"Stage 1 ltcube manifest is unreadable ({ltcube_manifest_path}): {exc}"
        errors.append(msg)
        return {"ok": False, "manifest_path": str(ltcube_manifest_path), "error": msg}

    lt_ok = True
    if manifest.full_ltcube.status != "completed":
        errors.append(
            f"Stage 1 full_ltcube status is {manifest.full_ltcube.status!r} (expected 'completed')."
        )
        lt_ok = False

    full_ltcube_path = from_manifest_path(manifest.full_ltcube.path, output_dir)
    if not full_ltcube_path.is_file():
        errors.append(f"Merged full livetime cube does not exist: {full_ltcube_path}")
        lt_ok = False

    completed_chunks = sum(1 for chunk in manifest.chunks if chunk.status == "completed")
    total_chunks = len(manifest.chunks)
    if completed_chunks < total_chunks:
        warnings.append(
            f"Only {completed_chunks}/{total_chunks} Stage 1 ltcube chunks have status 'completed'."
        )

    return {
        "ok": lt_ok,
        "status": manifest.full_ltcube.status,
        "manifest_path": str(ltcube_manifest_path),
        "full_ltcube_path": str(full_ltcube_path),
        "completed_chunks": completed_chunks,
        "total_chunks": total_chunks,
    }


def check_lat_environment(
    config: LatWorkflowConfig,
    *,
    target_ids: Sequence[str] | None = None,
    check_catalog: bool = True,
) -> PreflightReport:
    """Verify Stage 1 deliverables, diffuse templates, and catalog source names for Stage 2."""
    targets = config.base.select_targets(target_ids)
    errors: list[str] = []
    warnings: list[str] = []

    target_status = {
        target.id: _check_target_extract(config, target.id, errors) for target in targets
    }
    ltcube_status = _check_ltcube(config, errors, warnings)

    # Collect every distinct (evclass, psf_evtypes) requirement across the 7 steps.
    psf_by_evclass: dict[int, set[int]] = {}
    step_evspecs: tuple[tuple[int, tuple[int, ...]], ...] = (
        (config.baseline.evclass, ()),
        (config.localize.evclass, config.localize.psf_evtypes),
        (config.extension.evclass, config.extension.psf_evtypes),
        (config.spectrum.evclass, ()),
        (config.tsmap.evclass, ()),
        (config.lightcurve.evclass, ()),
    )
    for evclass, psf_evtypes in step_evspecs:
        psf_by_evclass.setdefault(evclass, set()).update(psf_evtypes)

    diffuse_paths: dict[str, ResolvedDiffusePaths] = {}
    for evclass, psf_set in sorted(psf_by_evclass.items()):
        irfs = irfs_for_evclass(evclass)
        try:
            diffuse_paths[irfs] = resolve_diffuse_paths(
                config.common, evclass, psf_evtypes=tuple(sorted(psf_set))
            )
        except (FileNotFoundError, ValueError) as exc:
            errors.append(str(exc))

    catalog_checked = False
    if check_catalog:
        try:
            from fermipy.catalog import Catalog

            catalog_obj = Catalog.create(config.common.catalog)
            raw_names = catalog_obj.table["Source_Name"]
            catalog_names = {
                (
                    item.decode("utf-8", errors="replace") if isinstance(item, bytes) else str(item)
                ).strip()
                for item in raw_names
            }
            catalog_checked = True
            for target in targets:
                expected_name = resolve_source_name(target, config.common.catalog)
                in_catalog = expected_name.strip() in catalog_names
                target_status[target.id]["source_name"] = expected_name
                target_status[target.id]["in_catalog"] = in_catalog
                if not in_catalog:
                    errors.append(
                        f"Target {target.id!r} source {expected_name!r} was not found in "
                        f"catalog {config.common.catalog!r}."
                    )
                    target_status[target.id]["ok"] = False
        except Exception as exc:
            errors.append(f"Catalog verification failed for {config.common.catalog!r}: {exc}")

    return PreflightReport(
        ok=len(errors) == 0,
        warnings=warnings,
        errors=errors,
        target_status=target_status,
        ltcube_status=ltcube_status,
        diffuse_paths=diffuse_paths,
        catalog_checked=catalog_checked,
    )
