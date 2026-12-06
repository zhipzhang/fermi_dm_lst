"""Global semi-annual livetime cube generation and merging (``gtltcube`` -> ``gtltsum``)."""

from __future__ import annotations

import os
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..config import SECONDS_PER_DAY, ProjectConfig, met_to_utc
from .extract import extract_manifest_path_for
from .fermitools import FermitoolsExecutionError, run_fermitools_app
from .manifests import (
    ChunkRecord,
    CommandRecord,
    ExtractManifest,
    FullLtcubeRecord,
    LtcubeManifest,
    atomic_write_text,
    exclusive_lock,
    file_fingerprint,
    from_manifest_path,
    read_extract_manifest,
    read_ltcube_manifest,
    to_manifest_path,
    write_ltcube_manifest,
)
from .weekly import StagedInputs, stage_inputs


@dataclass(frozen=True)
class PlannedChunk:
    """Deterministic time window for one livetime cube chunk."""

    chunk_id: str
    index: int
    tstart_met: float
    tend_met: float
    tstart_utc: str
    tend_utc: str
    is_full_window: bool


def ltcube_dir_for(output_dir: Path) -> Path:
    """Return ``<output_dir>/init/ltcube``."""
    return output_dir / "init" / "ltcube"


def ltcube_manifest_path_for(output_dir: Path) -> Path:
    """Return ``<output_dir>/init/ltcube/ltcube_manifest.json``."""
    return ltcube_dir_for(output_dir) / "ltcube_manifest.json"


def plan_time_chunks(
    tstart_met: float,
    tend_met: float,
    chunk_days: float,
) -> list[PlannedChunk]:
    """Partition ``[tstart_met, tend_met]`` into deterministic ``chunk_days`` intervals."""
    if tend_met <= tstart_met:
        raise ValueError(f"tend_met ({tend_met}) must be > tstart_met ({tstart_met}).")
    if chunk_days <= 0.0:
        raise ValueError(f"chunk_days must be > 0, got {chunk_days!r}.")

    chunk_sec = chunk_days * SECONDS_PER_DAY
    chunks: list[PlannedChunk] = []
    idx = 0
    while True:
        c_start = tstart_met + idx * chunk_sec
        if c_start >= tend_met - 1e-6:
            break
        raw_end = tstart_met + (idx + 1) * chunk_sec
        c_end = tend_met if raw_end >= tend_met - 1e-6 else raw_end
        is_full_window = (c_end - c_start) >= (chunk_sec - 1e-6)
        chunks.append(
            PlannedChunk(
                chunk_id=f"c{idx:03d}",
                index=idx,
                tstart_met=c_start,
                tend_met=c_end,
                tstart_utc=met_to_utc(c_start),
                tend_utc=met_to_utc(c_end),
                is_full_window=is_full_window,
            )
        )
        idx += 1
    return chunks


def _validate_gti_manifest(
    manifest: ExtractManifest,
    config: ProjectConfig,
    staged_inputs: StagedInputs,
) -> tuple[Path | None, str | None]:
    output_dir = staged_inputs.output_dir
    if manifest.status != "completed":
        return None, f"status={manifest.status!r} (expected 'completed')"

    ev_rel = manifest.outputs.get("evfile_path")
    if not isinstance(ev_rel, str):
        return None, "outputs.evfile_path is missing"
    ev_path = from_manifest_path(ev_rel, output_dir)
    if not ev_path.is_file():
        return None, f"GTI source event file does not exist on disk: {ev_path}"

    tr_start = manifest.time_range.get("tstart_met")
    tr_end = manifest.time_range.get("tend_met")
    if (
        isinstance(tr_start, bool)
        or isinstance(tr_end, bool)
        or not isinstance(tr_start, (int, float))
        or not isinstance(tr_end, (int, float))
        or abs(float(tr_start) - staged_inputs.tstart_met) > 1e-6
        or abs(float(tr_end) - staged_inputs.tend_met) > 1e-6
    ):
        return (
            None,
            f"time_range [{tr_start}, {tr_end}] does not match staged window "
            f"[{staged_inputs.tstart_met}, {staged_inputs.tend_met}]",
        )

    if manifest.params.get("gtmktime_filter") != config.fermi.gtmktime_filter:
        return (
            None,
            f"params.gtmktime_filter {manifest.params.get('gtmktime_filter')!r} != "
            f"{config.fermi.gtmktime_filter!r}",
        )
    if manifest.params.get("roicut") is not False:
        return None, f"params.roicut {manifest.params.get('roicut')!r} is not False"

    expected_sc_path = to_manifest_path(staged_inputs.spacecraft_path, output_dir)
    if manifest.inputs.get("spacecraft_path") != expected_sc_path:
        return (
            None,
            f"inputs.spacecraft_path {manifest.inputs.get('spacecraft_path')!r} != "
            f"{expected_sc_path!r}",
        )

    expected_sc_fp = file_fingerprint(staged_inputs.spacecraft_path)
    if manifest.inputs.get("spacecraft_fingerprint") != expected_sc_fp:
        return (
            None,
            f"inputs.spacecraft_fingerprint {manifest.inputs.get('spacecraft_fingerprint')!r} != "
            f"{expected_sc_fp!r}",
        )

    return ev_path, None


def select_gti_source_evfile(
    config: ProjectConfig,
    staged_inputs: StagedInputs,
    *,
    gti_target_id: str | None = None,
) -> tuple[str, Path]:
    """Locate a compatible completed ``roicut=no`` target event file providing global GTIs."""
    output_dir = staged_inputs.output_dir

    if gti_target_id is not None:
        target = config.get_target(gti_target_id)
        manifest_path = extract_manifest_path_for(output_dir, target.id)
        if not manifest_path.is_file():
            raise RuntimeError(
                f"No extract_manifest.json found for target {target.id!r} at {manifest_path}. "
                f"Re-run 'fermi-dm-lst init extract --target {target.id}'."
            )
        try:
            manifest = read_extract_manifest(manifest_path)
        except (OSError, ValueError, KeyError) as exc:
            raise RuntimeError(
                f"Extract manifest for target {target.id!r} at {manifest_path} is corrupt "
                f"({exc}). Re-run 'fermi-dm-lst init extract --target {target.id}'."
            ) from exc

        ev_path, reason = _validate_gti_manifest(manifest, config, staged_inputs)
        if ev_path is None:
            raise RuntimeError(
                f"Target {target.id!r} extract_manifest.json is incompatible with the current "
                f"ltcube run ({reason}). Re-run 'fermi-dm-lst init extract --target {target.id}'."
            )
        return target.id, ev_path

    incompatible_reasons: list[str] = []
    for target in config.targets:
        if not target.enabled:
            continue
        manifest_path = extract_manifest_path_for(output_dir, target.id)
        if not manifest_path.is_file():
            continue
        try:
            manifest = read_extract_manifest(manifest_path)
        except (OSError, ValueError, KeyError) as exc:
            incompatible_reasons.append(f"{target.id}: corrupt manifest ({exc})")
            continue
        ev_path, reason = _validate_gti_manifest(manifest, config, staged_inputs)
        if ev_path is not None:
            return target.id, ev_path
        incompatible_reasons.append(f"{target.id}: {reason}")

    if incompatible_reasons:
        details = "; ".join(incompatible_reasons)
        raise RuntimeError(
            "No compatible completed per-target extraction found to supply global GTIs "
            f"({details}). Re-run 'fermi-dm-lst init extract'."
        )
    raise RuntimeError(
        "No completed per-target extraction found to supply global GTIs. "
        "Run 'fermi-dm-lst init extract' first."
    )


def _chunk_params_dict(config: ProjectConfig) -> dict[str, Any]:
    return {
        "zmax_deg": config.fermi.zmax_deg,
        "dcostheta": config.ltcube.dcostheta,
        "binsz_deg": config.ltcube.binsz_deg,
        "phibins": config.ltcube.phibins,
        "gtmktime_filter": config.fermi.gtmktime_filter,
        "roicut": False,
    }


def _manifest_params_dict(config: ProjectConfig) -> dict[str, Any]:
    params = {"chunk_days": config.time.chunk_days}
    params.update(_chunk_params_dict(config))
    return params


def _determine_reuse_mode(
    existing_manifest: LtcubeManifest | None,
    expected_inputs: dict[str, Any],
    *,
    tstart_met: float,
    tend_met: float,
    overwrite: bool,
) -> tuple[str, float | None]:
    if overwrite or existing_manifest is None:
        return "none", None

    prev_tstart = existing_manifest.time_range.get("tstart_met")
    prev_tend = existing_manifest.time_range.get("tend_met")
    if (
        isinstance(prev_tstart, bool)
        or isinstance(prev_tend, bool)
        or not isinstance(prev_tstart, (int, float))
        or not isinstance(prev_tend, (int, float))
    ):
        return "none", None

    prev_tstart_f = float(prev_tstart)
    prev_tend_f = float(prev_tend)
    if abs(prev_tstart_f - tstart_met) > 1e-6:
        return "none", None

    if abs(prev_tend_f - tend_met) <= 1e-6:
        if existing_manifest.inputs == expected_inputs:
            return "same_range", prev_tend_f
        return "none", None

    if tend_met > prev_tend_f + 1e-6:
        prev_inputs = existing_manifest.inputs
        if (
            prev_inputs.get("spacecraft_path") == expected_inputs["spacecraft_path"]
            and prev_inputs.get("spacecraft_source") == expected_inputs["spacecraft_source"]
            and prev_inputs.get("gti_target_id") == expected_inputs["gti_target_id"]
            and prev_inputs.get("gti_evfile_path") == expected_inputs["gti_evfile_path"]
        ):
            return "forward_extend", prev_tend_f
        return "none", None

    return "none", None


def _is_chunk_reusable(
    existing: ChunkRecord | None,
    planned: PlannedChunk,
    chunk_params: dict[str, Any],
    output_dir: Path,
    *,
    reuse_mode: str,
    prev_tend_met: float | None,
) -> bool:
    if reuse_mode == "none" or existing is None:
        return False
    if existing.status != "completed":
        return False
    if (
        abs(existing.tstart_met - planned.tstart_met) > 1e-6
        or abs(existing.tend_met - planned.tend_met) > 1e-6
    ):
        return False
    if existing.params != chunk_params:
        return False
    if reuse_mode == "forward_extend":
        if not existing.is_full_window:
            return False
        if prev_tend_met is None or existing.tend_met > prev_tend_met + 1e-6:
            return False
    return from_manifest_path(existing.path, output_dir).is_file()


def _build_single_chunk(
    config: ProjectConfig,
    planned: PlannedChunk,
    gti_evfile: Path,
    spacecraft_path: Path,
    output_dir: Path,
) -> ChunkRecord:
    """Worker routine: clip GTIs in time with ``gtselect`` and run ``gtltcube``."""
    ltcube_dir = ltcube_dir_for(output_dir)
    logs_dir = ltcube_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    chunk_params = _chunk_params_dict(config)
    chunk_ltcube_path = (ltcube_dir / f"ltcube_{planned.chunk_id}.fits").resolve()
    chunk_ev_path = (ltcube_dir / f"ev_{planned.chunk_id}.fits").resolve()
    commands: list[CommandRecord] = []

    try:
        # Clip GTI table strictly in time without altering spatial or energy selections.
        # Note: gtselect rejects INDEF for emin/emax at runtime, so use wide numeric bounds.
        gtselect_params = {
            "infile": str(gti_evfile),
            "outfile": str(chunk_ev_path),
            "ra": "INDEF",
            "dec": "INDEF",
            "rad": "INDEF",
            "tmin": planned.tstart_met,
            "tmax": planned.tend_met,
            "emin": 0.0,
            "emax": 1e9,
            "zmax": 180.0,
            "evclass": "INDEF",
            "evtype": "INDEF",
            "chatter": config.runtime.chatter,
        }
        gtselect_record = run_fermitools_app(
            "gtselect",
            gtselect_params,
            log_path=logs_dir / f"gtselect_{planned.chunk_id}.log",
            output_dir=output_dir,
            atomic_output_param="outfile",
        )
        commands.append(gtselect_record)

        gtltcube_params = {
            "evfile": str(chunk_ev_path),
            "scfile": str(spacecraft_path),
            "outfile": str(chunk_ltcube_path),
            "dcostheta": config.ltcube.dcostheta,
            "binsz": config.ltcube.binsz_deg,
            "phibins": config.ltcube.phibins,
            "zmax": config.fermi.zmax_deg,
            "chatter": config.runtime.chatter,
        }
        gtltcube_record = run_fermitools_app(
            "gtltcube",
            gtltcube_params,
            log_path=logs_dir / f"gtltcube_{planned.chunk_id}.log",
            output_dir=output_dir,
            atomic_output_param="outfile",
        )
        commands.append(gtltcube_record)

        return ChunkRecord(
            chunk_id=planned.chunk_id,
            index=planned.index,
            path=to_manifest_path(chunk_ltcube_path, output_dir),
            tstart_met=planned.tstart_met,
            tend_met=planned.tend_met,
            tstart_utc=planned.tstart_utc,
            tend_utc=planned.tend_utc,
            is_full_window=planned.is_full_window,
            status="completed",
            params=chunk_params,
            commands=commands,
        )
    except Exception as exc:
        if isinstance(exc, FermitoolsExecutionError):
            commands.append(exc.record)
        return ChunkRecord(
            chunk_id=planned.chunk_id,
            index=planned.index,
            path=to_manifest_path(chunk_ltcube_path, output_dir),
            tstart_met=planned.tstart_met,
            tend_met=planned.tend_met,
            tstart_utc=planned.tstart_utc,
            tend_utc=planned.tend_utc,
            is_full_window=planned.is_full_window,
            status="failed",
            error=f"{type(exc).__name__}: {exc}",
            params=chunk_params,
            commands=commands,
        )
    finally:
        if not config.ltcube.keep_temp_ev_files and chunk_ev_path.exists():
            chunk_ev_path.unlink(missing_ok=True)


def _atomic_copy_file(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_name(f".{dest.stem}.{os.getpid()}.tmp{dest.suffix}")
    try:
        shutil.copy2(src, tmp_dest)
        os.replace(tmp_dest, dest)
    except BaseException:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)
        raise


def run_ltcube(
    config: ProjectConfig,
    *,
    gti_target_id: str | None = None,
    staged: StagedInputs | None = None,
) -> LtcubeManifest:
    """Build semi-annual all-sky livetime cubes and merge them into ``ltcube_full.fits``."""
    staged_inputs = staged if staged is not None else stage_inputs(config)
    output_dir = staged_inputs.output_dir
    ltcube_dir = ltcube_dir_for(output_dir)
    logs_dir = ltcube_dir / "logs"
    ltcube_dir.mkdir(parents=True, exist_ok=True)
    with exclusive_lock(ltcube_dir / ".ltcube.lock"):
        logs_dir.mkdir(parents=True, exist_ok=True)

        resolved_gti_id, gti_evfile = select_gti_source_evfile(
            config, staged_inputs, gti_target_id=gti_target_id
        )

        planned_chunks = plan_time_chunks(
            staged_inputs.tstart_met,
            staged_inputs.tend_met,
            config.time.chunk_days,
        )
        chunk_params = _chunk_params_dict(config)
        manifest_params = _manifest_params_dict(config)
        expected_inputs = {
            "spacecraft_path": to_manifest_path(staged_inputs.spacecraft_path, output_dir),
            "spacecraft_source": to_manifest_path(staged_inputs.spacecraft_source, output_dir),
            "spacecraft_copied": staged_inputs.spacecraft_copied,
            "spacecraft_fingerprint": file_fingerprint(staged_inputs.spacecraft_path),
            "gti_evfile_path": to_manifest_path(gti_evfile, output_dir),
            "gti_target_id": resolved_gti_id,
            "gti_evfile_fingerprint": file_fingerprint(gti_evfile),
        }

        manifest_path = ltcube_manifest_path_for(output_dir)
        existing_manifest: LtcubeManifest | None = None
        if manifest_path.is_file() and not config.runtime.overwrite:
            try:
                existing_manifest = read_ltcube_manifest(manifest_path)
            except (OSError, ValueError, KeyError) as exc:
                raise RuntimeError(
                    f"Existing ltcube manifest {manifest_path} is corrupt or unsupported "
                    f"({exc}). Re-run with '--force' to rebuild."
                ) from exc

        reuse_mode, prev_tend_met = _determine_reuse_mode(
            existing_manifest,
            expected_inputs,
            tstart_met=staged_inputs.tstart_met,
            tend_met=staged_inputs.tend_met,
            overwrite=config.runtime.overwrite,
        )

        existing_by_id: dict[str, ChunkRecord] = (
            {chunk.chunk_id: chunk for chunk in existing_manifest.chunks}
            if existing_manifest is not None
            else {}
        )

        chunk_records: list[ChunkRecord] = []
        chunks_to_run: list[PlannedChunk] = []

        for planned in planned_chunks:
            prev = existing_by_id.get(planned.chunk_id)
            if _is_chunk_reusable(
                prev,
                planned,
                chunk_params,
                output_dir,
                reuse_mode=reuse_mode,
                prev_tend_met=prev_tend_met,
            ):
                assert prev is not None
                chunk_records.append(prev)
            else:
                chunks_to_run.append(planned)
                chunk_records.append(
                    ChunkRecord(
                        chunk_id=planned.chunk_id,
                        index=planned.index,
                        path=to_manifest_path(
                            ltcube_dir / f"ltcube_{planned.chunk_id}.fits", output_dir
                        ),
                        tstart_met=planned.tstart_met,
                        tend_met=planned.tend_met,
                        tstart_utc=planned.tstart_utc,
                        tend_utc=planned.tend_utc,
                        is_full_window=planned.is_full_window,
                        status="pending",
                        params=chunk_params,
                        commands=[],
                    )
                )

        full_ltcube_path = (ltcube_dir / "ltcube_full.fits").resolve()
        full_ltcube_rel = to_manifest_path(full_ltcube_path, output_dir)

        can_reuse_full = (
            reuse_mode == "same_range"
            and not chunks_to_run
            and existing_manifest is not None
            and existing_manifest.full_ltcube.status == "completed"
            and existing_manifest.full_ltcube.n_chunks == len(planned_chunks)
            and existing_manifest.params == manifest_params
            and full_ltcube_path.is_file()
        )

        full_record = (
            existing_manifest.full_ltcube
            if can_reuse_full and existing_manifest is not None
            else FullLtcubeRecord(
                path=full_ltcube_rel,
                status="pending",
                n_chunks=len(planned_chunks),
                command=None,
            )
        )

        manifest = LtcubeManifest(
            inputs=expected_inputs,
            params=manifest_params,
            time_range={
                "tstart_met": staged_inputs.tstart_met,
                "tend_met": staged_inputs.tend_met,
                "tstart_utc": met_to_utc(staged_inputs.tstart_met),
                "tend_utc": met_to_utc(staged_inputs.tend_met),
            },
            full_ltcube=full_record,
            chunks=chunk_records,
        )
        # Single-writer manifest discipline: main process writes initial state before workers start.
        write_ltcube_manifest(manifest_path, manifest)

        if chunks_to_run:
            effective_workers = min(config.runtime.n_workers, len(chunks_to_run))
            if effective_workers <= 1:
                for planned in chunks_to_run:
                    updated_chunk = _build_single_chunk(
                        config,
                        planned,
                        gti_evfile,
                        staged_inputs.spacecraft_path,
                        output_dir,
                    )
                    manifest.chunks[updated_chunk.index] = updated_chunk
                    write_ltcube_manifest(manifest_path, manifest)
            else:
                with ProcessPoolExecutor(max_workers=effective_workers) as pool:
                    future_to_chunk = {
                        pool.submit(
                            _build_single_chunk,
                            config,
                            planned,
                            gti_evfile,
                            staged_inputs.spacecraft_path,
                            output_dir,
                        ): planned
                        for planned in chunks_to_run
                    }
                    for future in as_completed(future_to_chunk):
                        planned = future_to_chunk[future]
                        try:
                            updated_chunk = future.result()
                        except Exception as exc:
                            updated_chunk = ChunkRecord(
                                chunk_id=planned.chunk_id,
                                index=planned.index,
                                path=to_manifest_path(
                                    ltcube_dir / f"ltcube_{planned.chunk_id}.fits", output_dir
                                ),
                                tstart_met=planned.tstart_met,
                                tend_met=planned.tend_met,
                                tstart_utc=planned.tstart_utc,
                                tend_utc=planned.tend_utc,
                                is_full_window=planned.is_full_window,
                                status="failed",
                                error=f"{type(exc).__name__}: {exc}",
                                params=chunk_params,
                                commands=[],
                            )
                        manifest.chunks[updated_chunk.index] = updated_chunk
                        write_ltcube_manifest(manifest_path, manifest)

        failed_chunks = [chunk.chunk_id for chunk in manifest.chunks if chunk.status != "completed"]
        if failed_chunks:
            raise RuntimeError(
                f"Livetime cube generation failed for chunk(s): {', '.join(failed_chunks)}. "
                f"See {manifest_path} and {logs_dir}."
            )

        need_merge = (
            bool(chunks_to_run)
            or config.runtime.overwrite
            or not full_ltcube_path.is_file()
            or manifest.full_ltcube.status != "completed"
            or manifest.full_ltcube.n_chunks != len(manifest.chunks)
        )

        if need_merge:
            if len(manifest.chunks) == 1:
                try:
                    single_chunk_path = from_manifest_path(manifest.chunks[0].path, output_dir)
                    _atomic_copy_file(single_chunk_path, full_ltcube_path)
                except Exception as exc:
                    manifest.full_ltcube = FullLtcubeRecord(
                        path=full_ltcube_rel,
                        status="failed",
                        n_chunks=1,
                        command=None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    write_ltcube_manifest(manifest_path, manifest)
                    raise
                manifest.full_ltcube = FullLtcubeRecord(
                    path=full_ltcube_rel,
                    status="completed",
                    n_chunks=1,
                    command=None,
                )
                write_ltcube_manifest(manifest_path, manifest)
            else:
                chunk_list_file = (ltcube_dir / "chunk_list.txt").resolve()
                chunk_list_rel = to_manifest_path(chunk_list_file, output_dir)
                chunk_paths = [
                    str(from_manifest_path(chunk.path, output_dir)) for chunk in manifest.chunks
                ]
                try:
                    atomic_write_text(chunk_list_file, "\n".join(chunk_paths) + "\n")
                    gtltsum_params = {
                        "infile1": f"@{chunk_list_file}",
                        "infile2": "none",
                        "outfile": str(full_ltcube_path),
                        "chatter": config.runtime.chatter,
                    }
                    gtltsum_record = run_fermitools_app(
                        "gtltsum",
                        gtltsum_params,
                        log_path=logs_dir / "gtltsum.log",
                        output_dir=output_dir,
                        atomic_output_param="outfile",
                    )
                except Exception as exc:
                    failed_cmd = exc.record if isinstance(exc, FermitoolsExecutionError) else None
                    manifest.full_ltcube = FullLtcubeRecord(
                        path=full_ltcube_rel,
                        status="failed",
                        n_chunks=len(manifest.chunks),
                        command=failed_cmd,
                        chunk_list_path=chunk_list_rel if chunk_list_file.is_file() else None,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    write_ltcube_manifest(manifest_path, manifest)
                    raise

                manifest.full_ltcube = FullLtcubeRecord(
                    path=full_ltcube_rel,
                    status="completed",
                    n_chunks=len(manifest.chunks),
                    command=gtltsum_record,
                    chunk_list_path=chunk_list_rel,
                )
                write_ltcube_manifest(manifest_path, manifest)

        return manifest
