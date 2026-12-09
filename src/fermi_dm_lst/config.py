"""Configuration loading, validation, and time helpers for ``fermi_dm_lst``."""

from __future__ import annotations

import math
import re
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SECONDS_PER_DAY = 86400.0

# Fermi Mission Elapsed Time (MET) starts at 2001-01-01T00:00:00 UTC (TAI - UTC = 32 s).
FERMI_MET_EPOCH_UTC = datetime(2001, 1, 1, 0, 0, 0, tzinfo=UTC)

# UTC leap seconds introduced after 2001-01-01 (each shifts MET - (UTC - epoch) by +1 s).
_POST_2001_LEAP_SECONDS_UTC: tuple[datetime, ...] = (
    datetime(2006, 1, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2009, 1, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2012, 7, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2015, 7, 1, 0, 0, 0, tzinfo=UTC),
    datetime(2017, 1, 1, 0, 0, 0, tzinfo=UTC),
)

_FILESYSTEM_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")

_TOP_LEVEL_KEYS = frozenset({"data", "init", "targets"})
_DATA_KEYS = frozenset(
    {
        "weekly_dir",
        "weekly_glob",
        "spacecraft_file",
        "copy_spacecraft",
        "tmin",
        "tmax",
        "zmax_deg",
        "gtmktime_filter",
    }
)
_INIT_KEYS = frozenset({"output_dir", "n_workers", "chatter", "extract", "ltcube"})
_EXTRACT_KEYS = frozenset(
    {
        "evclass",
        "evtype",
        "emin_mev",
        "emax_mev",
        "roi_width_deg",
        "cone_margin_deg",
    }
)
_LTCUBE_KEYS = frozenset({"chunk_days", "dcostheta", "binsz_deg", "phibins"})
_TARGET_KEYS = frozenset(
    {
        "id",
        "ra_deg",
        "dec_deg",
        "fl16y_name",
        "fgl4_name",
        "notes",
        "enabled",
        "roi_width_deg",
        "rad_deg",
        "emin_mev",
        "emax_mev",
    }
)


def utc_to_met(utc_timestamp: str) -> float:
    """Convert an ISO-8601 UTC timestamp string to canonical Fermi MET seconds."""
    text = utc_timestamp.strip()
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"Invalid ISO-8601 timestamp {utc_timestamp!r}: {exc}") from exc
    if dt.tzinfo is None:
        raise ValueError(
            f"Timestamp {utc_timestamp!r} must include a timezone (for example 'Z' or '+00:00')."
        )
    dt_utc = dt.astimezone(UTC)
    leap_offset = sum(1 for leap_dt in _POST_2001_LEAP_SECONDS_UTC if dt_utc >= leap_dt)
    met = (dt_utc - FERMI_MET_EPOCH_UTC).total_seconds() + leap_offset
    if met < 0.0:
        raise ValueError(f"Timestamp {utc_timestamp!r} precedes the Fermi MET epoch (2001-01-01).")
    return float(met)


def met_to_utc(met_seconds: float) -> str:
    """Convert canonical Fermi MET seconds to an ISO-8601 UTC string."""
    if not math.isfinite(met_seconds) or met_seconds < 0.0:
        raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {met_seconds!r}.")
    leap_offset = 0
    for idx, leap_dt in enumerate(_POST_2001_LEAP_SECONDS_UTC):
        leap_met = (leap_dt - FERMI_MET_EPOCH_UTC).total_seconds() + idx
        if met_seconds >= leap_met:
            leap_offset = idx + 1
    dt_utc = FERMI_MET_EPOCH_UTC + timedelta(seconds=met_seconds - leap_offset)
    if dt_utc.microsecond == 0:
        return dt_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
    return dt_utc.strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def parse_time_spec(value: str | int | float | None) -> float | None:
    """Parse a ``[data]`` time boundary (``"auto"``, MET seconds, or ISO-8601 UTC).

    Returns ``None`` for ``"auto"`` or ``None``, otherwise canonical Fermi MET seconds.
    """
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"Time value cannot be boolean: {value!r}.")
    if isinstance(value, (int, float)):
        met = float(value)
        if not math.isfinite(met) or met < 0.0:
            raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {value!r}.")
        return met
    if isinstance(value, str):
        text = value.strip()
        if text.lower() == "auto":
            return None
        try:
            met = float(text)
        except ValueError:
            return utc_to_met(text)
        if not math.isfinite(met) or met < 0.0:
            raise ValueError(f"Fermi MET seconds must be finite and >= 0, got {value!r}.")
        return met
    raise ValueError(f"Unsupported time specification type: {type(value).__name__}.")


def _resolve_path(raw: str | Path) -> Path:
    return Path(raw).expanduser().resolve()


def _check_unknown_keys(raw: Mapping[str, Any], allowed: frozenset[str], context: str) -> None:
    unknown = sorted(set(raw) - allowed)
    if unknown:
        raise ValueError(f"Unknown key {unknown[0]!r} in {context}.")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string.")
    return value.strip()


def _optional_str(value: Any, field_name: str) -> str:
    if value is None:
        return ""
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {value!r}.")
    return value.strip()


def _require_bool(value: Any, field_name: str) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{field_name} must be a boolean, got {value!r}.")
    return value


def _require_int(value: Any, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field_name} must be an integer, got {value!r}.")
    return value


def _require_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{field_name} must be a number, got {value!r}.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}.")
    return num


@dataclass(frozen=True)
class DataConfig:
    """Raw Fermi-LAT data locations, observation window, and shared global cuts."""

    weekly_dir: Path
    spacecraft_file: Path
    weekly_glob: str = "lat_photon_weekly_w*_p305_v001.fits"
    copy_spacecraft: bool = False
    tmin: float | None = None
    tmax: float | None = None
    zmax_deg: float = 90.0
    gtmktime_filter: str = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"

    def validate(self) -> None:
        if not self.weekly_glob.strip():
            raise ValueError("data.weekly_glob must be a non-empty glob pattern.")
        if self.tmin is not None and (not math.isfinite(self.tmin) or self.tmin < 0.0):
            raise ValueError(f"data.tmin must be >= 0 MET seconds, got {self.tmin!r}.")
        if self.tmax is not None and (not math.isfinite(self.tmax) or self.tmax < 0.0):
            raise ValueError(f"data.tmax must be >= 0 MET seconds, got {self.tmax!r}.")
        if self.tmin is not None and self.tmax is not None and self.tmin >= self.tmax:
            raise ValueError(
                f"data.tmin ({self.tmin}) must be strictly less than data.tmax ({self.tmax})."
            )
        if not math.isfinite(self.zmax_deg) or not (0.0 < self.zmax_deg <= 180.0):
            raise ValueError(f"data.zmax_deg must be in (0, 180], got {self.zmax_deg!r}.")
        if not self.gtmktime_filter.strip():
            raise ValueError("data.gtmktime_filter must be non-empty.")


@dataclass(frozen=True)
class ExtractConfig:
    """Per-target ``gtselect`` + ``gtmktime`` extraction settings."""

    evclass: int = 128
    evtype: int = 3
    emin_mev: float = 100.0
    emax_mev: float = 1000000.0
    roi_width_deg: float = 10.0
    cone_margin_deg: float = 2.0

    def validate(self) -> None:
        if self.evclass < 0 or self.evtype < 0:
            raise ValueError(
                f"init.extract.evclass and evtype must be >= 0, "
                f"got ({self.evclass!r}, {self.evtype!r})."
            )
        if (
            not math.isfinite(self.emin_mev)
            or not math.isfinite(self.emax_mev)
            or self.emin_mev <= 0.0
            or self.emin_mev >= self.emax_mev
        ):
            raise ValueError(
                f"init.extract energy bounds require 0 < emin_mev < emax_mev, "
                f"got ({self.emin_mev!r}, {self.emax_mev!r})."
            )
        if not math.isfinite(self.roi_width_deg) or self.roi_width_deg <= 0.0:
            raise ValueError(f"init.extract.roi_width_deg must be > 0, got {self.roi_width_deg!r}.")
        if not math.isfinite(self.cone_margin_deg) or self.cone_margin_deg < 0.0:
            raise ValueError(
                f"init.extract.cone_margin_deg must be >= 0, got {self.cone_margin_deg!r}."
            )


@dataclass(frozen=True)
class LtcubeConfig:
    """All-sky chunked ``gtltcube`` + ``gtltsum`` settings."""

    chunk_days: float = 182.625
    dcostheta: float = 0.025
    binsz_deg: float = 1.0
    phibins: int = 0

    def validate(self) -> None:
        if not math.isfinite(self.chunk_days) or self.chunk_days <= 0.0:
            raise ValueError(f"init.ltcube.chunk_days must be > 0, got {self.chunk_days!r}.")
        if not math.isfinite(self.dcostheta) or not (0.0 < self.dcostheta <= 1.0):
            raise ValueError(f"init.ltcube.dcostheta must be in (0, 1], got {self.dcostheta!r}.")
        if not math.isfinite(self.binsz_deg) or self.binsz_deg <= 0.0:
            raise ValueError(f"init.ltcube.binsz_deg must be > 0, got {self.binsz_deg!r}.")
        if self.phibins < 0:
            raise ValueError(f"init.ltcube.phibins must be >= 0, got {self.phibins!r}.")


@dataclass(frozen=True)
class InitConfig:
    """Stage 1 output root, execution settings, and sub-step configurations."""

    output_dir: Path = Path("./outputs")
    n_workers: int = 4
    chatter: int = 2
    extract: ExtractConfig = field(default_factory=ExtractConfig)
    ltcube: LtcubeConfig = field(default_factory=LtcubeConfig)

    def validate(self) -> None:
        if self.n_workers < 1:
            raise ValueError(f"init.n_workers must be >= 1, got {self.n_workers!r}.")
        if not (0 <= self.chatter <= 4):
            raise ValueError(f"init.chatter must be in [0, 4], got {self.chatter!r}.")
        self.extract.validate()
        self.ltcube.validate()


@dataclass(frozen=True)
class TargetConfig:
    """Science target definition and optional per-target extraction overrides."""

    id: str
    ra_deg: float
    dec_deg: float
    fl16y_name: str = ""
    fgl4_name: str = ""
    notes: str = ""
    enabled: bool = True
    roi_width_deg: float | None = None
    rad_deg: float | None = None
    emin_mev: float | None = None
    emax_mev: float | None = None

    def validate(self) -> None:
        if not self.id or self.id in {".", ".."} or not _FILESYSTEM_SAFE_ID_RE.match(self.id):
            raise ValueError(
                f"Target id {self.id!r} must be non-empty and filesystem-safe "
                "(letters, digits, '.', '_', '+', '-')."
            )
        if not math.isfinite(self.ra_deg) or not (0.0 <= self.ra_deg <= 360.0):
            raise ValueError(f"Target {self.id!r} ra_deg must be in [0, 360], got {self.ra_deg}.")
        if not math.isfinite(self.dec_deg) or not (-90.0 <= self.dec_deg <= 90.0):
            raise ValueError(
                f"Target {self.id!r} dec_deg must be in [-90, 90], got {self.dec_deg}."
            )
        if self.roi_width_deg is not None and (
            not math.isfinite(self.roi_width_deg) or self.roi_width_deg <= 0.0
        ):
            raise ValueError(
                f"Target {self.id!r} roi_width_deg must be > 0, got {self.roi_width_deg}."
            )
        if self.rad_deg is not None and (
            not math.isfinite(self.rad_deg) or not (0.0 < self.rad_deg <= 180.0)
        ):
            raise ValueError(f"Target {self.id!r} rad_deg must be in (0, 180], got {self.rad_deg}.")
        if self.emin_mev is not None and (not math.isfinite(self.emin_mev) or self.emin_mev <= 0.0):
            raise ValueError(f"Target {self.id!r} emin_mev must be > 0, got {self.emin_mev}.")
        if self.emax_mev is not None and (not math.isfinite(self.emax_mev) or self.emax_mev <= 0.0):
            raise ValueError(f"Target {self.id!r} emax_mev must be > 0, got {self.emax_mev}.")
        if (
            self.emin_mev is not None
            and self.emax_mev is not None
            and self.emin_mev >= self.emax_mev
        ):
            raise ValueError(
                f"Target {self.id!r} emin_mev ({self.emin_mev}) must be < emax_mev "
                f"({self.emax_mev})."
            )


@dataclass(frozen=True)
class TargetExtractParams:
    """Resolved per-target extraction geometry and energy bounds."""

    roi_width_deg: float
    rad_deg: float
    emin_mev: float
    emax_mev: float


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level validated project and Stage 1 configuration."""

    data: DataConfig
    init: InitConfig
    targets: tuple[TargetConfig, ...]
    config_path: Path | None = None

    @property
    def output_dir(self) -> Path:
        return self.init.output_dir

    @property
    def extract(self) -> ExtractConfig:
        return self.init.extract

    @property
    def ltcube(self) -> LtcubeConfig:
        return self.init.ltcube

    def validate(self) -> None:
        self.data.validate()
        self.init.validate()
        if not self.targets:
            raise ValueError("Configuration must define at least one [[targets]] entry.")
        seen_ids: set[str] = set()
        for target in self.targets:
            target.validate()
            if target.id in seen_ids:
                raise ValueError(f"Duplicate target id {target.id!r}.")
            seen_ids.add(target.id)
            self.resolve_target_extract_params(target)

    def resolve_target_extract_params(self, target: TargetConfig) -> TargetExtractParams:
        """Compute effective ROI width, cone radius, and energy range for one target."""
        ext = self.init.extract
        roi_width_deg = (
            target.roi_width_deg if target.roi_width_deg is not None else ext.roi_width_deg
        )
        if target.rad_deg is not None:
            rad_deg = target.rad_deg
        else:
            rad_deg = (math.sqrt(2.0) / 2.0) * roi_width_deg + ext.cone_margin_deg
        if not (0.0 < rad_deg <= 180.0):
            raise ValueError(
                f"Target {target.id!r} resolved rad_deg ({rad_deg:.4f}) must be in (0, 180]."
            )
        emin_mev = target.emin_mev if target.emin_mev is not None else ext.emin_mev
        emax_mev = target.emax_mev if target.emax_mev is not None else ext.emax_mev
        if emin_mev >= emax_mev:
            raise ValueError(
                f"Target {target.id!r} effective emin_mev ({emin_mev}) must be < emax_mev "
                f"({emax_mev})."
            )
        return TargetExtractParams(
            roi_width_deg=roi_width_deg,
            rad_deg=rad_deg,
            emin_mev=emin_mev,
            emax_mev=emax_mev,
        )

    def get_target(self, target_id: str) -> TargetConfig:
        """Return target by exact ID or raise ``ValueError``."""
        for target in self.targets:
            if target.id == target_id:
                return target
        raise ValueError(f"Unknown target id {target_id!r}.")

    def select_targets(self, target_ids: Sequence[str] | None = None) -> list[TargetConfig]:
        """Return enabled targets, optionally filtered to explicit target IDs."""
        if not target_ids:
            selected = [target for target in self.targets if target.enabled]
            if not selected:
                raise ValueError("No enabled targets found in configuration.")
            return selected

        selected: list[TargetConfig] = []
        seen: set[str] = set()
        for target_id in target_ids:
            if target_id in seen:
                continue
            target = self.get_target(target_id)
            if not target.enabled:
                raise ValueError(f"Requested target {target_id!r} is disabled (enabled=false).")
            selected.append(target)
            seen.add(target_id)
        return selected


def _section(raw: Mapping[str, Any], name: str, *, required: bool = True) -> Mapping[str, Any]:
    section = raw.get(name)
    if section is None:
        if required:
            raise ValueError(f"Missing [{name}] table in configuration.")
        return {}
    if not isinstance(section, Mapping):
        raise ValueError(f"Invalid [{name}] table in configuration.")
    return section


def load_config(path: str | Path) -> ProjectConfig:
    """Load, parse, and strictly validate a Stage 1 ``init.toml`` configuration file."""
    config_path = Path(path).expanduser().resolve()
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    _check_unknown_keys(raw, _TOP_LEVEL_KEYS, "configuration root")

    data_raw = _section(raw, "data", required=True)
    _check_unknown_keys(data_raw, _DATA_KEYS, "[data]")
    data = DataConfig(
        weekly_dir=_resolve_path(
            _require_non_empty_str(data_raw.get("weekly_dir"), "data.weekly_dir")
        ),
        weekly_glob=_require_non_empty_str(
            data_raw.get("weekly_glob", "lat_photon_weekly_w*_p305_v001.fits"),
            "data.weekly_glob",
        ),
        spacecraft_file=_resolve_path(
            _require_non_empty_str(data_raw.get("spacecraft_file"), "data.spacecraft_file")
        ),
        copy_spacecraft=_require_bool(
            data_raw.get("copy_spacecraft", False), "data.copy_spacecraft"
        ),
        tmin=parse_time_spec(data_raw.get("tmin", "auto")),
        tmax=parse_time_spec(data_raw.get("tmax", "auto")),
        zmax_deg=_require_float(data_raw.get("zmax_deg", 90.0), "data.zmax_deg"),
        gtmktime_filter=_require_non_empty_str(
            data_raw.get("gtmktime_filter", "(DATA_QUAL>0)&&(LAT_CONFIG==1)"),
            "data.gtmktime_filter",
        ),
    )

    init_raw = _section(raw, "init", required=False)
    _check_unknown_keys(init_raw, _INIT_KEYS, "[init]")

    extract_raw = _section(init_raw, "extract", required=False)
    _check_unknown_keys(extract_raw, _EXTRACT_KEYS, "[init.extract]")
    extract = ExtractConfig(
        evclass=_require_int(extract_raw.get("evclass", 128), "init.extract.evclass"),
        evtype=_require_int(extract_raw.get("evtype", 3), "init.extract.evtype"),
        emin_mev=_require_float(extract_raw.get("emin_mev", 100.0), "init.extract.emin_mev"),
        emax_mev=_require_float(extract_raw.get("emax_mev", 1000000.0), "init.extract.emax_mev"),
        roi_width_deg=_require_float(
            extract_raw.get("roi_width_deg", 10.0), "init.extract.roi_width_deg"
        ),
        cone_margin_deg=_require_float(
            extract_raw.get("cone_margin_deg", 2.0), "init.extract.cone_margin_deg"
        ),
    )

    ltcube_raw = _section(init_raw, "ltcube", required=False)
    _check_unknown_keys(ltcube_raw, _LTCUBE_KEYS, "[init.ltcube]")
    ltcube = LtcubeConfig(
        chunk_days=_require_float(ltcube_raw.get("chunk_days", 182.625), "init.ltcube.chunk_days"),
        dcostheta=_require_float(ltcube_raw.get("dcostheta", 0.025), "init.ltcube.dcostheta"),
        binsz_deg=_require_float(ltcube_raw.get("binsz_deg", 1.0), "init.ltcube.binsz_deg"),
        phibins=_require_int(ltcube_raw.get("phibins", 0), "init.ltcube.phibins"),
    )

    init_cfg = InitConfig(
        output_dir=_resolve_path(
            _require_non_empty_str(init_raw.get("output_dir", "./outputs"), "init.output_dir")
        ),
        n_workers=_require_int(init_raw.get("n_workers", 4), "init.n_workers"),
        chatter=_require_int(init_raw.get("chatter", 2), "init.chatter"),
        extract=extract,
        ltcube=ltcube,
    )

    targets_raw = raw.get("targets")
    if not isinstance(targets_raw, list):
        raise ValueError("Missing or invalid [[targets]] list in configuration.")

    targets: list[TargetConfig] = []
    for idx, item in enumerate(targets_raw):
        if not isinstance(item, Mapping):
            raise ValueError(f"targets[{idx}] must be a TOML table.")
        _check_unknown_keys(item, _TARGET_KEYS, f"targets[{idx}]")
        targets.append(
            TargetConfig(
                id=_require_non_empty_str(item.get("id"), f"targets[{idx}].id"),
                ra_deg=_require_float(item.get("ra_deg"), f"targets[{idx}].ra_deg"),
                dec_deg=_require_float(item.get("dec_deg"), f"targets[{idx}].dec_deg"),
                fl16y_name=_optional_str(item.get("fl16y_name", ""), f"targets[{idx}].fl16y_name"),
                fgl4_name=_optional_str(item.get("fgl4_name", ""), f"targets[{idx}].fgl4_name"),
                notes=_optional_str(item.get("notes", ""), f"targets[{idx}].notes"),
                enabled=_require_bool(item.get("enabled", True), f"targets[{idx}].enabled"),
                roi_width_deg=(
                    _require_float(item["roi_width_deg"], f"targets[{idx}].roi_width_deg")
                    if "roi_width_deg" in item
                    else None
                ),
                rad_deg=(
                    _require_float(item["rad_deg"], f"targets[{idx}].rad_deg")
                    if "rad_deg" in item
                    else None
                ),
                emin_mev=(
                    _require_float(item["emin_mev"], f"targets[{idx}].emin_mev")
                    if "emin_mev" in item
                    else None
                ),
                emax_mev=(
                    _require_float(item["emax_mev"], f"targets[{idx}].emax_mev")
                    if "emax_mev" in item
                    else None
                ),
            )
        )

    config = ProjectConfig(
        data=data,
        init=init_cfg,
        targets=tuple(targets),
        config_path=config_path,
    )
    config.validate()
    return config


def apply_cli_overrides(
    config: ProjectConfig,
    *,
    scfile: str | Path | None = None,
    copy_spacecraft: bool | None = None,
    n_workers: int | None = None,
    output_dir: str | Path | None = None,
) -> ProjectConfig:
    """Return a validated copy of ``config`` with non-None CLI overrides applied."""
    data = config.data
    if scfile is not None:
        data = replace(data, spacecraft_file=_resolve_path(scfile))
    if copy_spacecraft is not None:
        data = replace(data, copy_spacecraft=copy_spacecraft)

    init_cfg = config.init
    if output_dir is not None:
        init_cfg = replace(init_cfg, output_dir=_resolve_path(output_dir))
    if n_workers is not None:
        init_cfg = replace(init_cfg, n_workers=n_workers)

    updated = replace(config, data=data, init=init_cfg)
    updated.validate()
    return updated
