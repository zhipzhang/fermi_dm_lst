"""Weekly FT1 file scanning, time-span resolution, and input staging."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ..config import ProjectConfig, TimeConfig
from .manifests import atomic_write_text, file_fingerprint


@dataclass(frozen=True)
class WeeklyFileInfo:
    """Metadata extracted from a single weekly Fermi-LAT photon FITS file."""

    path: Path
    tstart_met: float
    tstop_met: float
    size: int
    mtime_ns: int


@dataclass(frozen=True)
class StagedInputs:
    """Resolved and staged Stage 1 inputs under ``<output_dir>/init``."""

    output_dir: Path
    init_dir: Path
    photon_list_path: Path
    weekly_files: tuple[WeeklyFileInfo, ...]
    weekly_tstart_met: float
    weekly_tstop_met: float
    tstart_met: float
    tend_met: float
    spacecraft_path: Path
    spacecraft_source: Path
    spacecraft_copied: bool
    weekly_fingerprint: str
    spacecraft_fingerprint: dict[str, int]
    weekly_gaps: tuple[tuple[float, float, Path, Path], ...] = ()


def _read_fits_time_bounds(fits_path: Path) -> tuple[float, float]:
    from astropy.io import fits

    header = fits.getheader(fits_path, 0)
    if "TSTART" not in header or "TSTOP" not in header:
        header = fits.getheader(fits_path, "EVENTS")
    if "TSTART" not in header or "TSTOP" not in header:
        raise ValueError(f"Weekly photon file {fits_path} is missing TSTART/TSTOP headers.")
    tstart = float(header["TSTART"])
    tstop = float(header["TSTOP"])
    if tstop <= tstart:
        raise ValueError(
            f"Weekly photon file {fits_path} has invalid time bounds: "
            f"TSTART={tstart}, TSTOP={tstop}."
        )
    return tstart, tstop


def scan_weekly_files(weekly_dir: Path, weekly_glob: str) -> list[WeeklyFileInfo]:
    """Discover weekly FITS files, deduplicate paths, sort, and reject overlaps."""
    if not weekly_dir.is_dir():
        raise FileNotFoundError(f"Weekly photon directory not found: {weekly_dir}")

    candidates = list(
        dict.fromkeys(p.resolve() for p in sorted(weekly_dir.glob(weekly_glob)) if p.is_file())
    )
    if not candidates:
        raise FileNotFoundError(
            f"No weekly photon files matching {weekly_glob!r} found in {weekly_dir}."
        )

    infos: list[WeeklyFileInfo] = []
    for path in candidates:
        tstart, tstop = _read_fits_time_bounds(path)
        st = path.stat()
        infos.append(
            WeeklyFileInfo(
                path=path,
                tstart_met=tstart,
                tstop_met=tstop,
                size=int(st.st_size),
                mtime_ns=int(st.st_mtime_ns),
            )
        )

    infos.sort(key=lambda info: (info.tstart_met, info.tstop_met, str(info.path)))
    for prev, curr in zip(infos, infos[1:], strict=False):
        if curr.tstart_met < prev.tstop_met - 1.0:
            raise ValueError(
                f"Overlapping weekly photon files detected: "
                f"{prev.path} [{prev.tstart_met:.3f}, {prev.tstop_met:.3f}] overlaps with "
                f"{curr.path} [{curr.tstart_met:.3f}, {curr.tstop_met:.3f}]."
            )
    return infos


def find_weekly_gaps(
    weekly_files: Sequence[WeeklyFileInfo],
    min_gap_sec: float = 86400.0,
) -> list[tuple[float, float, Path, Path]]:
    """Return interior gaps ``(gap_start_met, gap_end_met, prev_path, curr_path)``."""
    if len(weekly_files) < 2:
        return []
    ordered = sorted(
        weekly_files, key=lambda info: (info.tstart_met, info.tstop_met, str(info.path))
    )
    gaps: list[tuple[float, float, Path, Path]] = []
    for prev, curr in zip(ordered, ordered[1:], strict=False):
        if (curr.tstart_met - prev.tstop_met) >= min_gap_sec:
            gaps.append((prev.tstop_met, curr.tstart_met, prev.path, curr.path))
    return gaps


def compute_weekly_fingerprint(weekly_files: Sequence[WeeklyFileInfo]) -> str:
    """Compute a compact SHA-256 hex digest over ordered weekly file provenance."""
    entries = [
        [str(info.path), info.size, info.mtime_ns, info.tstart_met, info.tstop_met]
        for info in weekly_files
    ]
    payload = json.dumps(entries, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def resolve_time_window(
    time_cfg: TimeConfig,
    weekly_files: Sequence[WeeklyFileInfo],
) -> tuple[float, float]:
    """Resolve global ``(tstart_met, tend_met)`` and validate against weekly coverage."""
    if not weekly_files:
        raise ValueError("Cannot resolve time window without weekly photon files.")

    weekly_tstart = min(item.tstart_met for item in weekly_files)
    weekly_tstop = max(item.tstop_met for item in weekly_files)

    tstart_met = weekly_tstart if time_cfg.tmin is None else time_cfg.tmin
    tend_met = weekly_tstop if time_cfg.tmax is None else time_cfg.tmax

    if tstart_met >= tend_met:
        raise ValueError(
            f"Resolved tstart_met ({tstart_met}) must be < tend_met ({tend_met})."
        )
    tolerance = 1e-3
    if tstart_met < weekly_tstart - tolerance or tend_met > weekly_tstop + tolerance:
        raise ValueError(
            f"Configured time window [{tstart_met}, {tend_met}] falls outside weekly file "
            f"coverage [{weekly_tstart}, {weekly_tstop}]."
        )
    return tstart_met, tend_met


def stage_spacecraft_file(
    spacecraft_file: Path,
    init_dir: Path,
    *,
    copy_spacecraft: bool,
    overwrite: bool,
) -> tuple[Path, bool]:
    """Stage spacecraft FT2 file into ``init_dir`` when ``copy_spacecraft=True``."""
    if not spacecraft_file.is_file():
        raise FileNotFoundError(f"Spacecraft FT2 file not found: {spacecraft_file}")

    source = spacecraft_file.resolve()
    if not copy_spacecraft:
        return source, False

    init_dir.mkdir(parents=True, exist_ok=True)
    dest = (init_dir / source.name).resolve()
    src_stat = source.stat()

    if dest.is_file() and not overwrite:
        dst_stat = dest.stat()
        same_size = dst_stat.st_size == src_stat.st_size
        same_mtime = dst_stat.st_mtime_ns == src_stat.st_mtime_ns
        if same_size and same_mtime:
            return dest, True

    tmp_dest = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        shutil.copy2(source, tmp_dest)
        os.replace(tmp_dest, dest)
    except BaseException:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise

    return dest, True


def stage_inputs(config: ProjectConfig) -> StagedInputs:
    """Scan weekly files, write ``photon_list.txt``, and stage spacecraft file."""
    output_dir = config.paths.output_dir
    init_dir = output_dir / "init"
    init_dir.mkdir(parents=True, exist_ok=True)

    weekly_files = scan_weekly_files(config.paths.weekly_dir, config.paths.weekly_glob)
    weekly_gaps = tuple(find_weekly_gaps(weekly_files))
    weekly_tstart = min(item.tstart_met for item in weekly_files)
    weekly_tstop = max(item.tstop_met for item in weekly_files)
    tstart_met, tend_met = resolve_time_window(config.time, weekly_files)

    photon_list_path = (init_dir / "photon_list.txt").resolve()
    photon_list_content = "\n".join(str(item.path) for item in weekly_files) + "\n"
    atomic_write_text(photon_list_path, photon_list_content)

    spacecraft_path, copied = stage_spacecraft_file(
        config.paths.spacecraft_file,
        init_dir,
        copy_spacecraft=config.paths.copy_spacecraft,
        overwrite=config.runtime.overwrite,
    )

    return StagedInputs(
        output_dir=output_dir,
        init_dir=init_dir,
        photon_list_path=photon_list_path,
        weekly_files=tuple(weekly_files),
        weekly_tstart_met=weekly_tstart,
        weekly_tstop_met=weekly_tstop,
        tstart_met=tstart_met,
        tend_met=tend_met,
        spacecraft_path=spacecraft_path,
        spacecraft_source=config.paths.spacecraft_file.resolve(),
        spacecraft_copied=copied,
        weekly_fingerprint=compute_weekly_fingerprint(weekly_files),
        spacecraft_fingerprint=file_fingerprint(spacecraft_path),
        weekly_gaps=weekly_gaps,
    )
