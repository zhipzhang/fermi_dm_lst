"""Stage 2 (``fermi_dm_lst.lat``) configuration schema, loading, and validation."""

from __future__ import annotations

import copy
import math
import tomllib
import types
from collections.abc import Callable, Iterable, Mapping
from dataclasses import MISSING, dataclass, field, fields, replace
from pathlib import Path
from typing import Any, TypeVar, Union, get_args, get_origin, get_type_hints

from fermi_dm_lst.config import ProjectConfig, TargetConfig, apply_cli_overrides, load_config

T = TypeVar("T")

EVCLASS_TO_IRFS: dict[int, str] = {
    128: "P8R3_SOURCE_V3",
    256: "P8R3_CLEAN_V3",
    512: "P8R3_ULTRACLEAN_V3",
    1024: "P8R3_ULTRACLEANVETO_V3",
    2048: "P8R3_SOURCEVETO_V3",
}
VALID_PSF_EVTYPES: frozenset[int] = frozenset({4, 8, 16, 32})
CONVERSION_MASK: int = 1 | 2
PSF_MASK: int = 4 | 8 | 16 | 32
EDISP_MASK: int = 64 | 128 | 256 | 512
_ALL_PASS8_EVTYPE_MASK: int = CONVERSION_MASK | PSF_MASK | EDISP_MASK
_EVTYPE_FAMILIES: tuple[tuple[str, int], ...] = (
    ("conversion", CONVERSION_MASK),
    ("PSF", PSF_MASK),
    ("EDISP", EDISP_MASK),
)


def irfs_for_evclass(evclass: int) -> str:
    """Return the canonical Pass 8 P8R3 IRF name for a Fermi-LAT ``evclass``."""
    if isinstance(evclass, bool) or not isinstance(evclass, int) or evclass not in EVCLASS_TO_IRFS:
        valid = ", ".join(str(code) for code in sorted(EVCLASS_TO_IRFS))
        raise ValueError(f"Unsupported Fermi-LAT evclass {evclass!r}; expected one of {{{valid}}}.")
    return EVCLASS_TO_IRFS[evclass]


def resolve_source_name(target: TargetConfig, catalog: str) -> str:
    """Resolve the catalog source identifier for ``target`` given ``catalog``."""
    catalog_upper = _require_non_empty_str(catalog, "catalog").upper()
    if "FL16Y" in catalog_upper:
        return target.fl16y_name
    if "4FGL" in catalog_upper:
        return target.fgl4_name
    raise ValueError(
        f"Cannot resolve source name for catalog {catalog!r}; "
        "expected 'FL16Y', '4FGL', or a catalog path containing one of them."
    )


def fermipy_energy_edges(
    energy_min_mev: float, energy_max_mev: float, bins_per_decade: int
) -> tuple[float, ...]:
    """Return fermipy's exact ``log10(E/MeV)`` bin edges and require >= 1 analysis bin."""
    _require_energy_range(energy_min_mev, energy_max_mev, "energy")
    bins = _require_int(bins_per_decade, "bins_per_decade")
    if bins < 1:
        raise ValueError(f"bins_per_decade must be >= 1, got {bins_per_decade!r}.")
    # Matches fermipy/gtanalysis.py:4511: round(binsperdec * decades) bins, linspace in log10(E).
    analysis_bin_count = round(bins * math.log10(energy_max_mev / energy_min_mev))
    if analysis_bin_count < 1:
        raise ValueError(
            f"Energy range [{energy_min_mev}, {energy_max_mev}] MeV with {bins} bins/decade "
            f"produces {analysis_bin_count} analysis bins; at least 1 bin is required."
        )
    loge_min, loge_max = math.log10(energy_min_mev), math.log10(energy_max_mev)
    step = (loge_max - loge_min) / analysis_bin_count
    return tuple([loge_min + index * step for index in range(analysis_bin_count)] + [loge_max])


def validate_psf_evtypes(
    psf_evtypes: tuple[int, ...], field_name: str, *, base_evtype: int | None = None
) -> None:
    """Validate that ``psf_evtypes`` is a non-empty unique subset of ``{4, 8, 16, 32}``."""
    if not psf_evtypes:
        raise ValueError(f"{field_name} must be a non-empty subset of {{4, 8, 16, 32}}.")
    seen: set[int] = set()
    for evtype in psf_evtypes:
        if (
            isinstance(evtype, bool)
            or not isinstance(evtype, int)
            or evtype not in VALID_PSF_EVTYPES
        ):
            raise ValueError(
                f"{field_name} contains invalid PSF evtype {evtype!r}; "
                "expected a subset of {4, 8, 16, 32}."
            )
        if evtype in seen:
            raise ValueError(f"{field_name} must not contain duplicate entries: {psf_evtypes!r}.")
        seen.add(evtype)
        if base_evtype is not None:
            validate_evtype_compatible(evtype, base_evtype, f"{field_name}[{evtype}]")


def validate_evtype_compatible(stage2_evtype: int, stage1_evtype: int, label: str) -> None:
    """Validate that ``stage2_evtype`` is a Pass 8 bitmask compatible with ``stage1_evtype``."""
    if isinstance(stage2_evtype, bool) or not isinstance(stage2_evtype, int) or stage2_evtype <= 0:
        raise ValueError(f"{label} must be a positive integer, got {stage2_evtype!r}.")
    if (stage2_evtype & ~_ALL_PASS8_EVTYPE_MASK) != 0:
        raise ValueError(
            f"{label} ({stage2_evtype}) contains unknown Pass 8 evtype bits outside "
            f"0..{_ALL_PASS8_EVTYPE_MASK}."
        )
    for family_name, family_mask in _EVTYPE_FAMILIES:
        stage1_bits = stage1_evtype & family_mask
        stage2_bits = stage2_evtype & family_mask
        if stage1_bits != 0 and stage1_bits != family_mask:
            if stage2_bits == 0 or (stage2_bits & ~stage1_bits) != 0:
                raise ValueError(
                    f"{label} (evtype={stage2_evtype}) is incompatible with Stage 1 "
                    f"fermi.evtype={stage1_evtype} in the {family_name} event-type family."
                )


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {value!r}.")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    return value


def _require_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return number


def _require_positive(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{field_name} must be > 0, got {value!r}.")


def _require_nonnegative(value: float, field_name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{field_name} must be >= 0, got {value!r}.")


def _require_energy_range(energy_min_mev: float, energy_max_mev: float, field_prefix: str) -> None:
    _require_positive(energy_min_mev, f"{field_prefix}.energy_min_mev")
    _require_positive(energy_max_mev, f"{field_prefix}.energy_max_mev")
    if energy_min_mev >= energy_max_mev:
        raise ValueError(
            f"{field_prefix} requires energy_min_mev ({energy_min_mev}) "
            f"< energy_max_mev ({energy_max_mev})."
        )


def _validate_numeric_fields(
    obj: Any, prefix: str, *, positive: tuple[str, ...] = (), nonnegative: tuple[str, ...] = ()
) -> None:
    for name in positive:
        _require_positive(getattr(obj, name), f"{prefix}.{name}")
    for name in nonnegative:
        _require_nonnegative(getattr(obj, name), f"{prefix}.{name}")


def _validate_evclass(evclass: int, base_evclass: int, field_name: str) -> None:
    irfs_for_evclass(evclass)
    if evclass < base_evclass:
        raise ValueError(
            f"{field_name} ({evclass}) cannot be looser than Stage 1 "
            f"fermi.evclass ({base_evclass})."
        )


_SIMPLE_PARSERS: dict[type[Any], Callable[[Any, str], Any]] = {
    bool: _require_bool,
    int: _require_int,
    float: _require_finite_float,
    str: _require_non_empty_str,
}


def _parse_field_value(value: Any, field_type: Any, field_path: str, field_name: str) -> Any:
    origin, args = get_origin(field_type), get_args(field_type)
    if origin in (types.UnionType, Union) and type(None) in args:
        non_none = [arg for arg in args if arg is not type(None)]
        if len(non_none) != 1:
            raise TypeError(f"Unsupported union type {field_type!r} for {field_path}.")
        if value is None:
            return None
        if field_name == "roi_width_deg" and isinstance(value, str):
            if value.strip().lower() == "inherit":
                return None
            raise ValueError(f"{field_path} must be 'inherit' or a positive number, got {value!r}.")
        return _parse_field_value(value, non_none[0], field_path, field_name)
    if field_type in _SIMPLE_PARSERS:
        return _SIMPLE_PARSERS[field_type](value, field_path)
    if origin is tuple and len(args) == 2 and args[1] is Ellipsis and args[0] in _SIMPLE_PARSERS:
        if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
            raise ValueError(f"{field_path} must be a sequence.")
        item_parser = _SIMPLE_PARSERS[args[0]]
        return tuple(item_parser(item, f"{field_path}[]") for item in value)
    if origin is dict:
        if not isinstance(value, Mapping):
            raise ValueError(f"{field_path} must be a TOML table.")
        return copy.deepcopy(dict(value))
    raise TypeError(f"Unsupported field type {field_type!r} for {field_path}.")


def _parse_dataclass_section(
    cls: type[T], raw_table: Any, section_path: str, *, ignore_keys: Iterable[str] = ()
) -> T:
    if not isinstance(raw_table, Mapping):
        raise ValueError(f"Invalid [{section_path}] table in configuration.")
    dataclass_fields = fields(cls)
    type_hints = get_type_hints(cls)
    allowed_keys = {dataclass_field.name for dataclass_field in dataclass_fields} | set(ignore_keys)
    for key in raw_table:
        if key not in allowed_keys:
            raise ValueError(f"Unknown key '{section_path}.{key}' in [{section_path}].")

    parsed_kwargs: dict[str, Any] = {}
    for dataclass_field in dataclass_fields:
        field_name = dataclass_field.name
        field_path = f"{section_path}.{field_name}"
        if field_name not in raw_table:
            if dataclass_field.default is MISSING and dataclass_field.default_factory is MISSING:
                raise ValueError(f"Missing required key '{field_path}' in [{section_path}].")
            continue
        parsed_kwargs[field_name] = _parse_field_value(
            raw_table[field_name], type_hints[field_name], field_path, field_name
        )
    return cls(**parsed_kwargs)


@dataclass(frozen=True)
class LatBaselineConfig:
    """Configuration for the Stage 2 full-band baseline ROI fit."""

    energy_min_mev: float = 100.0
    energy_max_mev: float = 1000000.0
    evclass: int = 128
    evtype: int = 3
    free_norm_radius_deg: float = 5.0
    free_norm_min_ts: float = 9.0
    free_shape_radius_deg: float = 5.0
    free_shape_min_ts: float = 25.0
    free_galdiff_norm: bool = True
    free_galdiff_index: bool = False
    free_isodiff_norm: bool = True
    find_new_sources: bool = True
    new_source_sqrt_ts_threshold: float = 5.0
    new_source_min_separation_deg: float = 0.5
    new_source_max_iter: int = 5
    exclude_target_radius_deg: float = 0.5

    def validate(self, *, base_evclass: int, base_evtype: int = 3) -> None:
        _require_energy_range(self.energy_min_mev, self.energy_max_mev, "lat.baseline")
        _validate_evclass(self.evclass, base_evclass, "lat.baseline.evclass")
        validate_evtype_compatible(self.evtype, base_evtype, "lat.baseline.evtype")
        _validate_numeric_fields(
            self,
            "lat.baseline",
            positive=("new_source_sqrt_ts_threshold",),
            nonnegative=(
                "free_norm_radius_deg",
                "free_norm_min_ts",
                "free_shape_radius_deg",
                "free_shape_min_ts",
                "new_source_min_separation_deg",
                "exclude_target_radius_deg",
            ),
        )
        if self.new_source_max_iter < 1:
            raise ValueError("lat.baseline.new_source_max_iter must be >= 1.")


@dataclass(frozen=True)
class LatLocalizeConfig:
    """Configuration for joint PSF-type target localization."""

    evclass: int = 128
    psf_evtypes: tuple[int, ...] = (4, 8, 16, 32)
    primary_energy_min_mev: float = 1000.0
    primary_energy_max_mev: float = 1000000.0
    primary_pixel_size_deg: float = 0.05
    compare_high_energy: bool = True
    high_energy_min_mev: float = 10000.0
    high_energy_max_mev: float = 1000000.0
    high_energy_pixel_size_deg: float = 0.025
    search_radius_deg: float = 0.5
    grid_steps: int = 7
    free_neighbor_radius_deg: float = 3.0
    free_neighbor_min_ts: float = 9.0
    free_background: bool = False

    def validate(self, *, base_evclass: int, base_evtype: int = 3) -> None:
        _validate_evclass(self.evclass, base_evclass, "lat.localize.evclass")
        validate_psf_evtypes(self.psf_evtypes, "lat.localize.psf_evtypes", base_evtype=base_evtype)
        _require_energy_range(
            self.primary_energy_min_mev, self.primary_energy_max_mev, "lat.localize.primary"
        )
        _require_energy_range(
            self.high_energy_min_mev, self.high_energy_max_mev, "lat.localize.high_energy"
        )
        _validate_numeric_fields(
            self,
            "lat.localize",
            positive=("primary_pixel_size_deg", "high_energy_pixel_size_deg", "search_radius_deg"),
            nonnegative=("free_neighbor_radius_deg", "free_neighbor_min_ts"),
        )
        if self.grid_steps < 1:
            raise ValueError("lat.localize.grid_steps must be >= 1.")


@dataclass(frozen=True)
class LatExtensionConfig:
    """Configuration for joint PSF-type spatial extension testing."""

    evclass: int = 128
    psf_evtypes: tuple[int, ...] = (4, 8, 16, 32)
    energy_min_mev: float = 1000.0
    energy_max_mev: float = 1000000.0
    pixel_size_deg: float = 0.05
    free_neighbor_radius_deg: float = 3.0
    free_neighbor_min_ts: float = 9.0
    spatial_models: tuple[str, ...] = ("RadialGaussian", "RadialDisk")
    width_min_deg: float = 0.01
    width_max_deg: float = 1.0
    width_nsteps: int = 21
    fit_position: bool = False
    free_background: bool = False
    ts_ext_threshold: float = 16.0
    run_full_band_check: bool = False
    input_roi_dir: str | None = None
    input_roi_name: str = "roi_localized"

    def validate(self, *, base_evclass: int, base_evtype: int = 3) -> None:
        _validate_evclass(self.evclass, base_evclass, "lat.extension.evclass")
        validate_psf_evtypes(self.psf_evtypes, "lat.extension.psf_evtypes", base_evtype=base_evtype)
        _require_energy_range(self.energy_min_mev, self.energy_max_mev, "lat.extension")
        _validate_numeric_fields(
            self,
            "lat.extension",
            positive=("pixel_size_deg",),
            nonnegative=("free_neighbor_radius_deg", "free_neighbor_min_ts", "ts_ext_threshold"),
        )
        if not self.spatial_models or any(not model.strip() for model in self.spatial_models):
            raise ValueError("lat.extension.spatial_models must contain non-empty model names.")
        if self.width_min_deg <= 0.0 or self.width_min_deg >= self.width_max_deg:
            raise ValueError(
                "lat.extension width bounds require 0 < width_min_deg < width_max_deg."
            )
        if self.width_nsteps < 2:
            raise ValueError("lat.extension.width_nsteps must be >= 2.")
        if self.input_roi_dir is not None:
            _require_non_empty_str(self.input_roi_dir, "lat.extension.input_roi_dir")
        _require_non_empty_str(self.input_roi_name, "lat.extension.input_roi_name")


@dataclass(frozen=True)
class LatSpectrumConfig:
    """Configuration for broadband spectral fitting, curvature tests, and SED extraction."""

    energy_min_mev: float = 100.0
    energy_max_mev: float = 1000000.0
    evclass: int = 128
    evtype: int = 3
    free_norm_radius_deg: float = 5.0
    free_norm_min_ts: float = 9.0
    free_shape_radius_deg: float = 5.0
    free_shape_min_ts: float = 25.0
    run_curvature_test: bool = True
    curvature_index2: float = 0.6667
    curvature_free_index2: bool = False
    sed_bins_per_decade: int = 2
    sed_bin_index: float = 2.0
    sed_use_local_index: bool = True
    sed_ul_ts_threshold: float = 4.0
    sed_loge_bins: tuple[float, ...] | None = None
    input_roi_dir: str | None = None
    input_roi_name: str = "roi_baseline"

    def validate(
        self, *, base_evclass: int, base_evtype: int = 3, energy_bins_per_decade: int
    ) -> None:
        _require_energy_range(self.energy_min_mev, self.energy_max_mev, "lat.spectrum")
        analysis_edges = fermipy_energy_edges(
            self.energy_min_mev, self.energy_max_mev, energy_bins_per_decade
        )
        analysis_bin_count = len(analysis_edges) - 1
        _validate_evclass(self.evclass, base_evclass, "lat.spectrum.evclass")
        validate_evtype_compatible(self.evtype, base_evtype, "lat.spectrum.evtype")
        _validate_numeric_fields(
            self,
            "lat.spectrum",
            nonnegative=(
                "free_norm_radius_deg",
                "free_norm_min_ts",
                "free_shape_radius_deg",
                "free_shape_min_ts",
                "sed_ul_ts_threshold",
            ),
        )
        if self.input_roi_dir is not None:
            _require_non_empty_str(self.input_roi_dir, "lat.spectrum.input_roi_dir")
        _require_non_empty_str(self.input_roi_name, "lat.spectrum.input_roi_name")
        if not math.isfinite(self.curvature_index2) or not math.isfinite(self.sed_bin_index):
            raise ValueError("lat.spectrum curvature_index2 and sed_bin_index must be finite.")
        if self.sed_bins_per_decade < 1:
            raise ValueError("lat.spectrum.sed_bins_per_decade must be >= 1.")

        if self.sed_loge_bins is None:
            if energy_bins_per_decade % self.sed_bins_per_decade != 0:
                raise ValueError(
                    f"lat.spectrum.sed_bins_per_decade ({self.sed_bins_per_decade}) must cleanly "
                    f"divide lat.energy_bins_per_decade ({energy_bins_per_decade})."
                )
            stride = energy_bins_per_decade // self.sed_bins_per_decade
            if analysis_bin_count % stride != 0:
                raise ValueError(
                    f"lat.spectrum analysis bin count ({analysis_bin_count}) is not divisible "
                    f"by SED grouping stride {stride} "
                    f"({energy_bins_per_decade} / {self.sed_bins_per_decade})."
                )
            return

        if len(self.sed_loge_bins) < 2:
            raise ValueError("lat.spectrum.sed_loge_bins must contain at least 2 bin edges.")
        for index, edge in enumerate(self.sed_loge_bins):
            if not math.isfinite(edge):
                raise ValueError("lat.spectrum.sed_loge_bins entries must be finite.")
            if index > 0 and edge <= self.sed_loge_bins[index - 1]:
                raise ValueError("lat.spectrum.sed_loge_bins must be strictly increasing.")
            if edge < analysis_edges[0] - 1e-4 or edge > analysis_edges[-1] + 1e-4:
                raise ValueError(
                    f"lat.spectrum.sed_loge_bins edge {edge} lies outside spectrum range "
                    f"[{analysis_edges[0]:.6g}, {analysis_edges[-1]:.6g}]."
                )
            if min(abs(edge - grid_edge) for grid_edge in analysis_edges) > 1e-4:
                raise ValueError(
                    f"lat.spectrum.sed_loge_bins edge {edge} is not aligned with fermipy "
                    f"energy grid edges ({energy_bins_per_decade} bins/decade)."
                )


@dataclass(frozen=True)
class LatTsmapConfig:
    """Configuration for residual and target TS map generation."""

    energy_min_mev: float = 100.0
    energy_max_mev: float = 1000000.0
    evclass: int = 128
    evtype: int = 3
    residual_index: float = 2.0
    target_indices: tuple[float, ...] = (1.6, 1.8, 2.0, 2.2, 2.4)
    max_kernel_radius_deg: float = 3.0
    input_roi_dir: str | None = None
    input_roi_name: str = "roi_final"
    input_roi_xml: str | None = None

    def validate(self, *, base_evclass: int, base_evtype: int = 3) -> None:
        _require_energy_range(self.energy_min_mev, self.energy_max_mev, "lat.tsmap")
        _validate_evclass(self.evclass, base_evclass, "lat.tsmap.evclass")
        validate_evtype_compatible(self.evtype, base_evtype, "lat.tsmap.evtype")
        if not math.isfinite(self.residual_index):
            raise ValueError("lat.tsmap.residual_index must be finite.")
        if not self.target_indices or any(not math.isfinite(val) for val in self.target_indices):
            raise ValueError("lat.tsmap.target_indices must be a non-empty list of finite numbers.")
        _validate_numeric_fields(self, "lat.tsmap", positive=("max_kernel_radius_deg",))
        if self.input_roi_dir is not None:
            _require_non_empty_str(self.input_roi_dir, "lat.tsmap.input_roi_dir")
        _require_non_empty_str(self.input_roi_name, "lat.tsmap.input_roi_name")
        if self.input_roi_xml is not None:
            _require_non_empty_str(self.input_roi_xml, "lat.tsmap.input_roi_xml")


@dataclass(frozen=True)
class LatLightcurveConfig:
    """Configuration for semi-annual light-curve extraction."""

    energy_min_mev_list: tuple[float, ...] = (100.0, 1000.0, 10000.0)
    energy_max_mev: float = 1000000.0
    evclass: int = 128
    evtype: int = 3
    pixel_size_deg: float = 0.1
    energy_bins_per_decade: int = 8
    free_neighbor_radius_deg: float = 3.0
    free_neighbor_min_ts: float = 25.0
    free_galdiff_norm: bool = False
    free_isodiff_norm: bool = False
    ul_ts_threshold: float = 9.0
    ul_confidence: float = 0.95
    systematic_error: float = 0.02
    cleanup_chunks: bool = True
    input_roi_xml: str | None = None

    def validate(self, *, base_evclass: int, base_evtype: int = 3) -> None:
        _validate_evclass(self.evclass, base_evclass, "lat.lightcurve.evclass")
        validate_evtype_compatible(self.evtype, base_evtype, "lat.lightcurve.evtype")
        if not self.energy_min_mev_list:
            raise ValueError("lat.lightcurve.energy_min_mev_list must be non-empty.")
        if self.energy_bins_per_decade < 1:
            raise ValueError("lat.lightcurve.energy_bins_per_decade must be >= 1.")
        for energy_min_mev in self.energy_min_mev_list:
            _require_energy_range(energy_min_mev, self.energy_max_mev, "lat.lightcurve")
            fermipy_energy_edges(energy_min_mev, self.energy_max_mev, self.energy_bins_per_decade)
        _validate_numeric_fields(
            self,
            "lat.lightcurve",
            positive=("pixel_size_deg",),
            nonnegative=(
                "free_neighbor_radius_deg",
                "free_neighbor_min_ts",
                "ul_ts_threshold",
                "systematic_error",
            ),
        )
        if not (0.0 < self.ul_confidence < 1.0):
            raise ValueError("lat.lightcurve.ul_confidence must be strictly in (0, 1).")
        if self.input_roi_xml is not None:
            _require_non_empty_str(self.input_roi_xml, "lat.lightcurve.input_roi_xml")


@dataclass(frozen=True)
class LatPhotonsConfig:
    """Configuration for high-energy photon probabilities and zoomed counts maps."""

    srcprob_energy_min_mev: float = 1000.0
    srcprob_energy_max_mev: float = 1000000.0
    srcprob_radius_deg: float = 3.0
    table_energy_min_mev: float = 10000.0
    table_max_angsep_deg: float = 1.0
    table_min_prob: float = 0.0
    cmap_energy_min_mev_list: tuple[float, ...] = (10000.0, 30000.0, 100000.0)
    cmap_width_deg: float = 2.0
    cmap_pixel_size_deg: float = 0.05
    input_roi_xml: str | None = None

    def validate(self, *, spectrum: LatSpectrumConfig) -> None:
        _require_energy_range(
            self.srcprob_energy_min_mev, self.srcprob_energy_max_mev, "lat.photons.srcprob"
        )
        if (
            self.srcprob_energy_min_mev < spectrum.energy_min_mev
            or self.srcprob_energy_max_mev > spectrum.energy_max_mev
        ):
            raise ValueError(
                f"lat.photons srcprob range [{self.srcprob_energy_min_mev}, "
                f"{self.srcprob_energy_max_mev}] MeV must lie within lat.spectrum range "
                f"[{spectrum.energy_min_mev}, {spectrum.energy_max_mev}] MeV."
            )
        if not (
            self.srcprob_energy_min_mev <= self.table_energy_min_mev <= self.srcprob_energy_max_mev
        ):
            raise ValueError(
                f"lat.photons.table_energy_min_mev ({self.table_energy_min_mev}) must lie within "
                f"[{self.srcprob_energy_min_mev}, {self.srcprob_energy_max_mev}] MeV."
            )
        if not (0.0 <= self.table_min_prob <= 1.0):
            raise ValueError("lat.photons.table_min_prob must be in [0, 1].")
        if not self.cmap_energy_min_mev_list:
            raise ValueError("lat.photons.cmap_energy_min_mev_list must be non-empty.")
        for energy_min_mev in self.cmap_energy_min_mev_list:
            if not (self.srcprob_energy_min_mev <= energy_min_mev < self.srcprob_energy_max_mev):
                raise ValueError(
                    f"lat.photons.cmap_energy_min_mev_list entry ({energy_min_mev}) must lie in "
                    f"[{self.srcprob_energy_min_mev}, {self.srcprob_energy_max_mev}) MeV."
                )
        _validate_numeric_fields(
            self,
            "lat.photons",
            positive=(
                "srcprob_radius_deg",
                "table_max_angsep_deg",
                "cmap_width_deg",
                "cmap_pixel_size_deg",
            ),
        )
        if self.input_roi_xml is not None:
            _require_non_empty_str(self.input_roi_xml, "lat.photons.input_roi_xml")


@dataclass(frozen=True)
class LatCommonConfig:
    """Shared Stage 2 fermipy ROI, diffuse model, and execution defaults."""

    catalog: str = "FL16Y"
    galdiff: str = "auto"
    isodiff_dir: str = "auto"
    extdir: str = "auto"
    edisp: bool = True
    edisp_bins: int = -1
    edisp_disable: tuple[str, ...] = ("isodiff",)
    roi_width_deg: float | None = None
    pixel_size_deg: float = 0.1
    energy_bins_per_decade: int = 8
    coordsys: str = "CEL"
    proj: str = "AIT"
    src_roiwidth_deg: float = 15.0
    optimizer: str = "MINUIT"
    min_fit_quality: int = 2
    retries: int = 3
    verbosity: int = 3
    chatter: int = 2
    n_workers: int = 4
    overwrite: bool = False
    make_plots: bool = True
    reuse_workspaces: bool = True
    skip_gtmktime: bool = False
    extra_fermipy: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        for name in (
            "catalog",
            "galdiff",
            "isodiff_dir",
            "extdir",
            "coordsys",
            "proj",
            "optimizer",
        ):
            _require_non_empty_str(getattr(self, name), f"lat.{name}")
        if self.roi_width_deg is not None:
            _require_positive(self.roi_width_deg, "lat.roi_width_deg")
        _validate_numeric_fields(self, "lat", positive=("pixel_size_deg", "src_roiwidth_deg"))
        if self.energy_bins_per_decade < 1 or self.n_workers < 1:
            raise ValueError("lat.energy_bins_per_decade and lat.n_workers must be >= 1.")
        if not (0 <= self.min_fit_quality <= 3):
            raise ValueError("lat.min_fit_quality must be in [0, 3].")
        if self.retries < 0 or self.verbosity < 0:
            raise ValueError("lat.retries and lat.verbosity must be >= 0.")
        if not (0 <= self.chatter <= 4):
            raise ValueError("lat.chatter must be in [0, 4].")
        if not isinstance(self.extra_fermipy, dict) or any(
            not isinstance(key, str) or not key.strip() for key in self.extra_fermipy
        ):
            raise ValueError("lat.extra_fermipy must be a mapping with non-empty string keys.")


@dataclass(frozen=True)
class LatWorkflowConfig:
    """Validated top-level configuration combining Stage 1 and Stage 2 settings."""

    base: ProjectConfig
    common: LatCommonConfig
    baseline: LatBaselineConfig
    localize: LatLocalizeConfig
    extension: LatExtensionConfig
    spectrum: LatSpectrumConfig
    tsmap: LatTsmapConfig
    lightcurve: LatLightcurveConfig
    photons: LatPhotonsConfig
    lat_config_path: Path | None = None

    def resolve_roi_width_deg(self, target: TargetConfig) -> float:
        """Return effective square ROI width in degrees for ``target``."""
        if self.common.roi_width_deg is not None:
            return self.common.roi_width_deg
        return self.base.resolve_target_extract_params(target).roi_width_deg

    def validate(self) -> None:
        self.base.validate()
        self.common.validate()
        evclass, evtype = self.base.fermi.evclass, self.base.fermi.evtype
        bins_per_decade = self.common.energy_bins_per_decade

        self.baseline.validate(base_evclass=evclass, base_evtype=evtype)
        self.localize.validate(base_evclass=evclass, base_evtype=evtype)
        self.extension.validate(base_evclass=evclass, base_evtype=evtype)
        self.spectrum.validate(
            base_evclass=evclass, base_evtype=evtype, energy_bins_per_decade=bins_per_decade
        )
        self.tsmap.validate(base_evclass=evclass, base_evtype=evtype)
        self.lightcurve.validate(base_evclass=evclass, base_evtype=evtype)
        self.photons.validate(spectrum=self.spectrum)

        common_binned_ranges: list[tuple[str, float, float]] = [
            ("lat.baseline", self.baseline.energy_min_mev, self.baseline.energy_max_mev),
            (
                "lat.localize.primary",
                self.localize.primary_energy_min_mev,
                self.localize.primary_energy_max_mev,
            ),
            ("lat.extension", self.extension.energy_min_mev, self.extension.energy_max_mev),
            ("lat.spectrum", self.spectrum.energy_min_mev, self.spectrum.energy_max_mev),
            ("lat.tsmap", self.tsmap.energy_min_mev, self.tsmap.energy_max_mev),
        ]
        if self.localize.compare_high_energy:
            common_binned_ranges.append(
                (
                    "lat.localize.high_energy",
                    self.localize.high_energy_min_mev,
                    self.localize.high_energy_max_mev,
                )
            )
        for _, energy_min_mev, energy_max_mev in common_binned_ranges:
            fermipy_energy_edges(energy_min_mev, energy_max_mev, bins_per_decade)

        target_energy_ranges = (
            common_binned_ranges
            + [
                ("lat.lightcurve", emin, self.lightcurve.energy_max_mev)
                for emin in self.lightcurve.energy_min_mev_list
            ]
            + [
                (
                    "lat.photons.srcprob",
                    self.photons.srcprob_energy_min_mev,
                    self.photons.srcprob_energy_max_mev,
                )
            ]
        )

        step_pixel_sizes: list[tuple[str, float]] = [
            ("lat", self.common.pixel_size_deg),
            ("lat.localize.primary", self.localize.primary_pixel_size_deg),
            ("lat.extension", self.extension.pixel_size_deg),
            ("lat.lightcurve", self.lightcurve.pixel_size_deg),
        ]
        if self.localize.compare_high_energy:
            step_pixel_sizes.append(
                ("lat.localize.high_energy", self.localize.high_energy_pixel_size_deg)
            )

        for target in self.base.select_targets():
            resolve_source_name(target, self.common.catalog)
            target_extract = self.base.resolve_target_extract_params(target)
            roi_width_deg = self.resolve_roi_width_deg(target)
            # Matches fermipy/gtanalysis.py:4531: round pixel grid half-diagonal + 0.5 deg margin.
            for step_label, pixel_size_deg in step_pixel_sizes:
                npix = max(1, round(roi_width_deg / pixel_size_deg))
                required_radius_deg = (math.sqrt(2.0) / 2.0) * (npix * pixel_size_deg) + 0.5
                if required_radius_deg > target_extract.rad_deg + 1e-9:
                    raise ValueError(
                        f"Target {target.id!r} {step_label} ROI half-diagonal + 0.5 deg margin "
                        f"({required_radius_deg:.4f} deg) exceeds Stage 1 extraction cone radius "
                        f"({target_extract.rad_deg:.4f} deg)."
                    )
            for step_label, energy_min_mev, energy_max_mev in target_energy_ranges:
                if (
                    energy_min_mev < target_extract.emin_mev
                    or energy_max_mev > target_extract.emax_mev
                ):
                    raise ValueError(
                        f"{step_label} energy range [{energy_min_mev}, {energy_max_mev}] MeV "
                        f"must lie within Stage 1 target {target.id!r} range "
                        f"[{target_extract.emin_mev}, {target_extract.emax_mev}] MeV."
                    )


_SECTION_CLASSES: dict[str, type[Any]] = {
    "baseline": LatBaselineConfig,
    "localize": LatLocalizeConfig,
    "extension": LatExtensionConfig,
    "spectrum": LatSpectrumConfig,
    "tsmap": LatTsmapConfig,
    "lightcurve": LatLightcurveConfig,
    "photons": LatPhotonsConfig,
}


def load_lat_config(
    path: str | Path, *, base_config_path: str | Path | None = None
) -> LatWorkflowConfig:
    """Load, parse, and validate a Stage 2 ``lat.toml`` configuration file."""
    lat_config_path = Path(path).expanduser().resolve()
    if not lat_config_path.is_file():
        raise FileNotFoundError(f"LAT configuration file not found: {lat_config_path}")

    raw = tomllib.loads(lat_config_path.read_text(encoding="utf-8"))
    unknown_top = sorted(set(raw) - {"project", "lat"})
    if unknown_top:
        raise ValueError(f"Unknown top-level key {unknown_top[0]!r} in LAT configuration.")
    if "project" in raw:
        project_raw = raw["project"]
        if not isinstance(project_raw, Mapping):
            raise ValueError("Invalid [project] table in LAT configuration.")
        unknown_project = sorted(set(project_raw) - {"base_config"})
        if unknown_project:
            raise ValueError(f"Unknown key 'project.{unknown_project[0]}' in [project].")

    if base_config_path is not None:
        resolved_base_path = Path(base_config_path).expanduser().resolve()
    else:
        project_raw = raw.get("project")
        if not isinstance(project_raw, Mapping):
            raise ValueError("Missing or invalid [project] table in LAT configuration.")
        raw_base = _require_non_empty_str(project_raw.get("base_config"), "project.base_config")
        candidate = Path(raw_base).expanduser()
        resolved_base_path = (
            candidate if candidate.is_absolute() else lat_config_path.parent / candidate
        ).resolve()

    base = load_config(resolved_base_path)
    lat_raw = raw.get("lat", {})
    common = _parse_dataclass_section(LatCommonConfig, lat_raw, "lat", ignore_keys=_SECTION_CLASSES)
    sections = {
        name: _parse_dataclass_section(cls, lat_raw.get(name, {}), f"lat.{name}")
        for name, cls in _SECTION_CLASSES.items()
    }
    workflow_config = LatWorkflowConfig(
        base=base, common=common, **sections, lat_config_path=lat_config_path
    )
    workflow_config.validate()
    return workflow_config


def apply_lat_cli_overrides(
    config: LatWorkflowConfig,
    *,
    scfile: str | Path | None = None,
    output_dir: str | Path | None = None,
    n_workers: int | None = None,
    overwrite: bool | None = None,
    make_plots: bool | None = None,
    reuse_workspaces: bool | None = None,
    chatter: int | None = None,
    galdiff: str | Path | None = None,
    isodiff_dir: str | Path | None = None,
    extdir: str | Path | None = None,
    catalog: str | None = None,
    step_key: str | None = None,
    input_roi_dir: str | Path | None = None,
    input_roi_name: str | None = None,
    input_roi_xml: str | Path | None = None,
    free_galdiff_norm: bool | None = None,
    free_isodiff_norm: bool | None = None,
    cleanup_chunks: bool | None = None,
) -> LatWorkflowConfig:
    """Return a validated copy of ``config`` with non-None CLI overrides applied."""
    updated_base = apply_cli_overrides(config.base, scfile=scfile, output_dir=output_dir)
    raw_overrides: dict[str, Any] = {
        "n_workers": n_workers,
        "overwrite": overwrite,
        "make_plots": make_plots,
        "reuse_workspaces": reuse_workspaces,
        "chatter": chatter,
        "galdiff": str(galdiff) if galdiff is not None else None,
        "isodiff_dir": str(isodiff_dir) if isodiff_dir is not None else None,
        "extdir": str(extdir) if extdir is not None else None,
        "catalog": catalog,
    }
    common_overrides = {key: value for key, value in raw_overrides.items() if value is not None}
    updated_common = (
        replace(config.common, **common_overrides) if common_overrides else config.common
    )

    section_updates: dict[str, Any] = {}
    if step_key == "extension":
        ext_ov: dict[str, Any] = {}
        if input_roi_dir is not None:
            ext_ov["input_roi_dir"] = str(input_roi_dir)
        if input_roi_name is not None:
            ext_ov["input_roi_name"] = input_roi_name
        if ext_ov:
            section_updates["extension"] = replace(config.extension, **ext_ov)
    elif step_key == "spectrum":
        spec_ov: dict[str, Any] = {}
        if input_roi_dir is not None:
            spec_ov["input_roi_dir"] = str(input_roi_dir)
        if input_roi_name is not None:
            spec_ov["input_roi_name"] = input_roi_name
        if spec_ov:
            section_updates["spectrum"] = replace(config.spectrum, **spec_ov)
    elif step_key == "tsmap":
        ts_ov: dict[str, Any] = {}
        if input_roi_dir is not None:
            ts_ov["input_roi_dir"] = str(input_roi_dir)
        if input_roi_name is not None:
            ts_ov["input_roi_name"] = input_roi_name
        if input_roi_xml is not None:
            ts_ov["input_roi_xml"] = str(input_roi_xml)
        if ts_ov:
            section_updates["tsmap"] = replace(config.tsmap, **ts_ov)
    elif step_key == "lightcurve":
        lc_ov: dict[str, Any] = {}
        if input_roi_xml is not None:
            lc_ov["input_roi_xml"] = str(input_roi_xml)
        if free_galdiff_norm is not None:
            lc_ov["free_galdiff_norm"] = free_galdiff_norm
        if free_isodiff_norm is not None:
            lc_ov["free_isodiff_norm"] = free_isodiff_norm
        if cleanup_chunks is not None:
            lc_ov["cleanup_chunks"] = cleanup_chunks
        if lc_ov:
            section_updates["lightcurve"] = replace(config.lightcurve, **lc_ov)
    elif step_key == "photons":
        if input_roi_xml is not None:
            section_updates["photons"] = replace(
                config.photons, input_roi_xml=str(input_roi_xml)
            )

    updated = replace(config, base=updated_base, common=updated_common, **section_updates)
    updated.validate()
    return updated
