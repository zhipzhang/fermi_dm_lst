"""Pure-stdlib YAML serialization and generic fermipy configuration builder."""

from __future__ import annotations

import copy
import json
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fermi_dm_lst.init.manifests import atomic_write_text
from fermi_dm_lst.lat.config import (
    LatCommonConfig,
    fermipy_energy_edges,
    irfs_for_evclass,
    validate_psf_evtypes,
)

_PLAIN_YAML_STR_RE = re.compile(r"^[A-Za-z_/][A-Za-z0-9_./+-]*$")
_RESERVED_YAML_WORDS = frozenset(
    {"true", "false", "yes", "no", "on", "off", "y", "n", "null", "nan", "inf"}
)


def _format_yaml_string(text: str) -> str:
    if _PLAIN_YAML_STR_RE.fullmatch(text) and text.lower() not in _RESERVED_YAML_WORDS:
        return text
    return json.dumps(text)


def _inline_yaml(value: Any) -> str | None:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"YAML cannot serialize non-finite float: {value!r}.")
        return repr(value)
    if isinstance(value, (Path, str)):
        return _format_yaml_string(str(value))
    if isinstance(value, Mapping):
        return "{}" if not value else None
    if isinstance(value, (list, tuple)):
        return "[]" if not value else None
    raise TypeError(f"Unsupported YAML value type: {type(value).__name__}.")


def _emit_mapping_entries(
    mapping: Mapping[str, Any],
    first_prefix: str,
    rest_prefix: str,
    child_indent: int,
    lines: list[str],
) -> None:
    for entry_index, (raw_key, item) in enumerate(mapping.items()):
        if not isinstance(raw_key, str) or not raw_key:
            raise ValueError(f"YAML mapping keys must be non-empty strings, got {raw_key!r}.")
        entry_prefix = first_prefix if entry_index == 0 else rest_prefix
        formatted_key = _format_yaml_string(raw_key)
        inline = _inline_yaml(item)
        if inline is not None:
            lines.append(f"{entry_prefix}{formatted_key}: {inline}")
        else:
            lines.append(f"{entry_prefix}{formatted_key}:")
            _emit_yaml_lines(item, child_indent, lines)


def _emit_yaml_lines(value: Any, indent: int, lines: list[str]) -> None:
    prefix = "  " * indent
    inline = _inline_yaml(value)
    if inline is not None:
        lines.append(f"{prefix}{inline}")
    elif isinstance(value, Mapping):
        _emit_mapping_entries(value, prefix, prefix, indent + 1, lines)
    else:
        for item in value:
            item_inline = _inline_yaml(item)
            if item_inline is not None:
                lines.append(f"{prefix}- {item_inline}")
            elif isinstance(item, Mapping):
                _emit_mapping_entries(item, f"{prefix}- ", f"{prefix}  ", indent + 2, lines)
            else:
                lines.append(f"{prefix}-")
                _emit_yaml_lines(item, indent + 1, lines)


def dump_yaml(data: Any) -> str:
    """Serialize Python nested mappings, sequences, and scalars to deterministic YAML."""
    lines: list[str] = []
    _emit_yaml_lines(data, indent=0, lines=lines)
    return "\n".join(lines) + "\n"


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Return a new dict merging ``override`` recursively onto ``base`` without mutating either."""
    merged: dict[str, Any] = {key: copy.deepcopy(value) for key, value in base.items()}
    for key, value in override.items():
        if key in merged and isinstance(merged[key], Mapping) and isinstance(value, Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _require_path_text(value: str | Path | None, field_name: str) -> str:
    if value is None:
        raise ValueError(f"{field_name} is required.")
    text = str(value).strip()
    if not text:
        raise ValueError(f"{field_name} must be non-empty.")
    return text


def build_fermipy_config(
    *,
    common: LatCommonConfig,
    evfile: str | Path,
    scfile: str | Path,
    ltcube: str | Path,
    output_dir: str | Path,
    ra_deg: float,
    dec_deg: float,
    tmin: float,
    tmax: float,
    energy_min_mev: float,
    energy_max_mev: float,
    zmax_deg: float,
    gtmktime_filter: str,
    roi_width_deg: float,
    evclass: int,
    galdiff_path: str | Path,
    isodiff_path: str | Path | None = None,
    evtype: int = 3,
    psf_evtypes: Sequence[int] | None = None,
    psf_isodiff_paths: Mapping[int, str | Path] | None = None,
    pixel_size_deg: float | None = None,
    energy_bins_per_decade: int | None = None,
    added_sources: Sequence[Mapping[str, Any]] = (),
    extra_fermipy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a standard ``fermipy`` ``GTAnalysis`` configuration dictionary."""
    common.validate()
    irfs = irfs_for_evclass(evclass)
    effective_pixel_size = common.pixel_size_deg if pixel_size_deg is None else pixel_size_deg
    effective_bins_per_decade = (
        common.energy_bins_per_decade if energy_bins_per_decade is None else energy_bins_per_decade
    )
    fermipy_energy_edges(energy_min_mev, energy_max_mev, effective_bins_per_decade)

    if not math.isfinite(ra_deg) or not (0.0 <= ra_deg <= 360.0):
        raise ValueError(f"ra_deg must be in [0, 360], got {ra_deg!r}.")
    if not math.isfinite(dec_deg) or not (-90.0 <= dec_deg <= 90.0):
        raise ValueError(f"dec_deg must be in [-90, 90], got {dec_deg!r}.")
    if not math.isfinite(tmin) or not math.isfinite(tmax) or tmin >= tmax:
        raise ValueError(f"tmin ({tmin}) must be strictly less than tmax ({tmax}).")
    if not math.isfinite(zmax_deg) or not (0.0 < zmax_deg <= 180.0):
        raise ValueError(f"zmax_deg must be in (0, 180], got {zmax_deg!r}.")
    if not math.isfinite(roi_width_deg) or roi_width_deg <= 0.0:
        raise ValueError(f"roi_width_deg must be > 0, got {roi_width_deg!r}.")
    if not math.isfinite(effective_pixel_size) or effective_pixel_size <= 0.0:
        raise ValueError(f"pixel_size_deg must be > 0, got {effective_pixel_size!r}.")

    selection: dict[str, Any] = {
        "emin": float(energy_min_mev),
        "emax": float(energy_max_mev),
        "zmax": float(zmax_deg),
        "tmin": float(tmin),
        "tmax": float(tmax),
        "evclass": int(evclass),
        "filter": None if common.skip_gtmktime else _require_path_text(gtmktime_filter, "gtmktime_filter"),
        "roicut": "no",
        "ra": float(ra_deg),
        "dec": float(dec_deg),
    }
    model: dict[str, Any] = {
        "src_roiwidth": float(common.src_roiwidth_deg),
        "galdiff": _require_path_text(galdiff_path, "galdiff_path"),
        "catalogs": [_require_path_text(common.catalog, "common.catalog")],
    }
    if common.extdir.strip().lower() != "auto":
        model["extdir"] = _require_path_text(common.extdir, "common.extdir")
    if added_sources:
        model["sources"] = [copy.deepcopy(dict(source)) for source in added_sources]

    components: list[dict[str, Any]] | None = None
    if psf_evtypes is not None:
        psf_evtype_tuple = tuple(psf_evtypes)
        validate_psf_evtypes(psf_evtype_tuple, "psf_evtypes")
        if psf_isodiff_paths is None:
            raise ValueError("psf_isodiff_paths is required when psf_evtypes is provided.")
        components = []
        for psf_evtype in psf_evtype_tuple:
            if psf_evtype not in psf_isodiff_paths:
                raise ValueError(
                    f"psf_isodiff_paths is missing isotropic template for PSF evtype {psf_evtype}."
                )
            iso_path = _require_path_text(
                psf_isodiff_paths[psf_evtype], f"psf_isodiff_paths[{psf_evtype}]"
            )
            components.append(
                {"selection": {"evtype": int(psf_evtype)}, "model": {"isodiff": iso_path}}
            )
    else:
        if isinstance(evtype, bool) or not isinstance(evtype, int) or evtype <= 0:
            raise ValueError(f"evtype must be a positive integer, got {evtype!r}.")
        selection["evtype"] = int(evtype)
        model["isodiff"] = _require_path_text(isodiff_path, "isodiff_path")

    config: dict[str, Any] = {
        "data": {
            "evfile": _require_path_text(evfile, "evfile"),
            "scfile": _require_path_text(scfile, "scfile"),
            "ltcube": _require_path_text(ltcube, "ltcube"),
        },
        "binning": {
            "roiwidth": float(roi_width_deg),
            "binsz": float(effective_pixel_size),
            "binsperdec": int(effective_bins_per_decade),
            "coordsys": common.coordsys,
            "proj": common.proj,
        },
        "selection": selection,
        "model": model,
        "gtlike": {
            "irfs": irfs,
            "edisp": bool(common.edisp),
            "edisp_bins": int(common.edisp_bins),
            "edisp_disable": list(common.edisp_disable),
        },
        "optimizer": {
            "optimizer": common.optimizer,
            "min_fit_quality": int(common.min_fit_quality),
            "retries": int(common.retries),
            "verbosity": int(common.verbosity),
        },
        "fileio": {"outdir": _require_path_text(output_dir, "output_dir")},
        "logging": {"chatter": int(common.chatter)},
    }
    if components is not None:
        config["components"] = components
    if common.extra_fermipy:
        config = deep_merge(config, common.extra_fermipy)
    if extra_fermipy is not None:
        if not isinstance(extra_fermipy, Mapping):
            raise ValueError("extra_fermipy must be a mapping.")
        config = deep_merge(config, extra_fermipy)
    return config


def write_fermipy_config(config_dict: Mapping[str, Any], output_path: str | Path) -> Path:
    """Serialize ``config_dict`` as deterministic YAML and write it atomically."""
    resolved_output = Path(output_path)
    atomic_write_text(resolved_output, dump_yaml(config_dict))
    return resolved_output
