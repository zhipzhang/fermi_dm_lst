"""Layer 3: Chunked all-sky ``gtltcube`` + ``gtltsum`` tracked in ``ltcube/manifest.json``."""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, NamedTuple

from trackyou import FileSpec, Manifest, ManifestError, Tracker, run_isolated_step

from .. import __version__
from ..config import SECONDS_PER_DAY, ProjectConfig, met_to_utc
from .extract import extract_manifest_path_for
from .fermitools import gtltcube, gtltsum, gtselect
from .parallel import run_parallel
from .stage import stage_inputs


class TimeChunk(NamedTuple):
    """Deterministic time window for one livetime cube chunk."""

    chunk_id: str
    index: int
    tstart_met: float
    tend_met: float
    tstart_utc: str
    tend_utc: str
    is_full_window: bool


def ltcube_dir_for(output_dir: Path) -> Path:
    return output_dir / "init" / "ltcube"


def ltcube_manifest_path_for(output_dir: Path) -> Path:
    return ltcube_dir_for(output_dir) / "manifest.json"


def plan_chunks(tstart_met: float, tend_met: float, chunk_days: float) -> list[TimeChunk]:
    """Partition ``[tstart_met, tend_met]`` into deterministic ``chunk_days`` intervals."""
    if tend_met <= tstart_met:
        raise ValueError(f"tend_met ({tend_met}) must be > tstart_met ({tstart_met}).")
    if chunk_days <= 0.0:
        raise ValueError(f"chunk_days must be > 0, got {chunk_days!r}.")

    chunk_sec = chunk_days * SECONDS_PER_DAY
    chunks: list[TimeChunk] = []
    idx = 0
    while (c_start := tstart_met + idx * chunk_sec) < tend_met - 1e-6:
        raw_end = tstart_met + (idx + 1) * chunk_sec
        c_end = tend_met if raw_end >= tend_met - 1e-6 else raw_end
        chunks.append(
            TimeChunk(
                chunk_id=f"c{idx:03d}",
                index=idx,
                tstart_met=c_start,
                tend_met=c_end,
                tstart_utc=met_to_utc(c_start),
                tend_utc=met_to_utc(c_end),
                is_full_window=(c_end - c_start) >= (chunk_sec - 1e-6),
            )
        )
        idx += 1
    return chunks


def resolve_gti_evfile(
    config: ProjectConfig,
    stage_manifest: Manifest,
    *,
    gti_target_id: str | None = None,
) -> tuple[str, Path]:
    """Find a ready ``roicut=no`` target event file matching ``stage_manifest``."""
    output_dir = config.init.output_dir
    spacecraft = stage_manifest.resolve_path(stage_manifest.products["spacecraft"]).resolve()
    tstart = float(stage_manifest.summary["tstart_met"])
    tend = float(stage_manifest.summary["tend_met"])

    candidates = (
        [config.get_target(gti_target_id)]
        if gti_target_id is not None
        else [t for t in config.targets if t.enabled]
    )
    reasons: list[str] = []

    for target in candidates:
        mpath = extract_manifest_path_for(output_dir, target.id)
        if not mpath.is_file():
            if gti_target_id is not None:
                reasons.append(f"{target.id}: manifest not found")
            continue
        try:
            m = Manifest.load(mpath, workspace=output_dir, require_ready=True)
            step = m.steps["extract"]
            p = step.params
            if (
                abs(float(p["tstart_met"]) - tstart) > 1e-6
                or abs(float(p["tend_met"]) - tend) > 1e-6
            ):
                raise ValueError("time window mismatch")
            if p.get("gtmktime_filter") != config.data.gtmktime_filter:
                raise ValueError("gtmktime_filter mismatch")
            if p.get("roicut") is not False:
                raise ValueError("roicut is not False")
            sc_rec = step.inputs["spacecraft"]
            if sc_rec.path.resolve() != spacecraft or not sc_rec.matches_disk()[0]:
                raise ValueError("spacecraft mismatch")
            ev_path = m.resolve_path(m.products["evfile"])
            if not ev_path.is_file():
                raise ValueError("event file missing on disk")
            return target.id, ev_path
        except (ManifestError, KeyError, TypeError, ValueError) as exc:
            reasons.append(f"{target.id}: {exc}")

    detail = f" ({'; '.join(reasons)})" if reasons else ""
    raise RuntimeError(
        f"No compatible completed target extraction found for global GTIs{detail}. "
        "Run 'fermi-dm-lst init extract' first."
    )


def _run_chunk(
    chunk: TimeChunk,
    gti_evfile: Path,
    spacecraft: Path,
    ltcube_dir: Path,
    *,
    zmax_deg: float,
    dcostheta: float,
    binsz_deg: float,
    phibins: int,
    chatter: int,
) -> dict[str, Any]:
    """Clip GTIs to one chunk window with ``gtselect`` and compute its all-sky ``gtltcube``."""
    logs_dir = ltcube_dir / "logs"
    final_lt = (ltcube_dir / f"ltcube_{chunk.chunk_id}.fits").resolve()
    tmp_ev = (ltcube_dir / f".ev_{chunk.chunk_id}.{os.getpid()}.tmp.fits").resolve()
    tmp_lt = (ltcube_dir / f".ltcube_{chunk.chunk_id}.{os.getpid()}.tmp.fits").resolve()
    final_lt.parent.mkdir(parents=True, exist_ok=True)
    gtselect_log = logs_dir / f"gtselect_{chunk.chunk_id}.log"
    gtltcube_log = logs_dir / f"gtltcube_{chunk.chunk_id}.log"

    try:
        gtselect(
            gti_evfile,
            tmp_ev,
            tmin=chunk.tstart_met,
            tmax=chunk.tend_met,
            chatter=chatter,
            log_path=gtselect_log,
        )
        gtltcube(
            tmp_ev,
            spacecraft,
            tmp_lt,
            dcostheta=dcostheta,
            binsz=binsz_deg,
            phibins=phibins,
            zmax=zmax_deg,
            chatter=chatter,
            log_path=gtltcube_log,
        )
        os.replace(tmp_lt, final_lt)
        return {
            "chunk_id": chunk.chunk_id,
            "index": chunk.index,
            "tstart_met": chunk.tstart_met,
            "tend_met": chunk.tend_met,
            "tstart_utc": chunk.tstart_utc,
            "tend_utc": chunk.tend_utc,
            "is_full_window": chunk.is_full_window,
            "logs": {"gtselect": str(gtselect_log), "gtltcube": str(gtltcube_log)},
        }
    finally:
        tmp_ev.unlink(missing_ok=True)
        tmp_lt.unlink(missing_ok=True)


def _run_ltcube_chunks(
    tracker: Tracker,
    config: ProjectConfig,
    chunks: list[TimeChunk],
    chunk_paths: dict[str, Path],
    gti_evfile: Path,
    spacecraft: Path,
    ltcube_dir: Path,
    *,
    dry_run: bool,
) -> None:
    lt_cfg = config.init.ltcube
    chunk_inputs = {
        "gti_evfile": FileSpec(gti_evfile, check="size_mtime"),
        "spacecraft": FileSpec(spacecraft, check="size_mtime"),
    }
    worker_kwargs = {
        "zmax_deg": config.data.zmax_deg,
        "dcostheta": lt_cfg.dcostheta,
        "binsz_deg": lt_cfg.binsz_deg,
        "phibins": lt_cfg.phibins,
        "chatter": config.init.chatter,
    }

    pending_jobs: list[tuple[str, Any, tuple[Any, ...], dict[str, Any]]] = []
    for chunk in chunks:
        step_id = f"chunk:{chunk.chunk_id}"
        cparams = {
            "chunk_id": chunk.chunk_id,
            "tstart_met": chunk.tstart_met,
            "tend_met": chunk.tend_met,
            "zmax_deg": config.data.zmax_deg,
            "dcostheta": lt_cfg.dcostheta,
            "binsz_deg": lt_cfg.binsz_deg,
            "phibins": lt_cfg.phibins,
            "gtmktime_filter": config.data.gtmktime_filter,
            "roicut": False,
        }
        coutputs = {"ltcube": FileSpec(chunk_paths[chunk.chunk_id], check="size_mtime")}
        dec = tracker.check_step(
            step_id,
            fn=_run_chunk,
            params=cparams,
            inputs=chunk_inputs,
            outputs=coutputs,
            version="1",
            float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        )
        if dec.reusable:
            tracker.reuse_step(dec)
            continue

        tracker.start_step(step_id, clean_before_rerun=True)
        if not dry_run:
            pending_jobs.append(
                (
                    chunk.chunk_id,
                    run_isolated_step,
                    (step_id, _run_chunk),
                    {
                        "call_args": (chunk, gti_evfile, spacecraft, ltcube_dir),
                        "call_kwargs": worker_kwargs,
                        "params": cparams,
                        "inputs": chunk_inputs,
                        "outputs": coutputs,
                        "base_dir": tracker.base_dir,
                        "workspace": tracker.workspace,
                        "version": "1",
                        "reason": dec.reason,
                    },
                )
            )

    if not pending_jobs:
        return

    records, crash_errors = run_parallel(pending_jobs, workers=config.init.n_workers)
    failed: list[str] = []
    for cid, rec in records.items():
        if tracker.record_step(rec).status != "completed":
            failed.append(cid)
    for cid, exc in crash_errors.items():
        tracker.record_step_failure(f"chunk:{cid}", f"{type(exc).__name__}: {exc}")
        failed.append(cid)

    if failed:
        raise RuntimeError(
            f"Livetime cube generation failed for chunk(s): {', '.join(sorted(failed))}. "
            f"See {tracker.manifest_path} and {ltcube_dir / 'logs'}."
        )


def _merge_ltcube_chunks(
    tracker: Tracker,
    config: ProjectConfig,
    chunks: list[TimeChunk],
    chunk_paths: dict[str, Path],
    ltcube_dir: Path,
) -> Path:
    full_ltcube = (ltcube_dir / "ltcube_full.fits").resolve()
    chunk_list_file = (ltcube_dir / "chunk_list.txt").resolve()
    merge_outputs = {
        "full_ltcube": FileSpec(full_ltcube, check="size_mtime"),
        **({"chunk_list": FileSpec(chunk_list_file, check="hybrid")} if len(chunks) > 1 else {}),
    }

    with tracker.step(
        "merge_ltcube",
        params={
            "chunk_ids": [c.chunk_id for c in chunks],
            "chunk_days": config.init.ltcube.chunk_days,
        },
        inputs={
            f"chunk:{c.chunk_id}": FileSpec(chunk_paths[c.chunk_id], check="size_mtime")
            for c in chunks
        },
        outputs=merge_outputs,
        depends_on=[f"chunk:{c.chunk_id}" for c in chunks],
        version="1",
    ) as step:
        if step.should_run:
            tmp_full = step.temp_path(full_ltcube)
            if len(chunks) == 1:
                shutil.copy2(chunk_paths[chunks[0].chunk_id], tmp_full)
            else:
                tmp_list = step.temp_path(chunk_list_file)
                tmp_list.write_text(
                    "\n".join(str(chunk_paths[c.chunk_id]) for c in chunks) + "\n",
                    encoding="utf-8",
                )
                gtltsum(
                    f"@{tmp_list}",
                    tmp_full,
                    chatter=config.init.chatter,
                    log_path=ltcube_dir / "logs" / "gtltsum.log",
                    step=step,
                )
            step.set_result({"n_chunks": len(chunks)})

    return full_ltcube


def run_ltcube(
    config: ProjectConfig,
    *,
    gti_target_id: str | None = None,
    stage_manifest: Manifest | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> Manifest:
    """Build chunked all-sky livetime cubes, merge into ``ltcube_full.fits``, return Manifest."""
    staged = stage_manifest or stage_inputs(config, dry_run=dry_run, force=force)
    output_dir = config.init.output_dir
    ltcube_dir = ltcube_dir_for(output_dir)

    spacecraft = staged.resolve_path(staged.products["spacecraft"])
    tstart = float(staged.summary["tstart_met"])
    tend = float(staged.summary["tend_met"])
    gti_id, gti_evfile = resolve_gti_evfile(config, staged, gti_target_id=gti_target_id)

    chunks = plan_chunks(tstart, tend, config.init.ltcube.chunk_days)
    chunk_paths = {c.chunk_id: (ltcube_dir / f"ltcube_{c.chunk_id}.fits").resolve() for c in chunks}

    with Tracker(
        ltcube_manifest_path_for(output_dir),
        name="init:ltcube",
        workspace=output_dir,
        metadata={"stage": "init.ltcube", "gti_target_id": gti_id, "package_version": __version__},
        file_check="hybrid",
        float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        _run_ltcube_chunks(
            tracker,
            config,
            chunks,
            chunk_paths,
            gti_evfile,
            spacecraft,
            ltcube_dir,
            dry_run=dry_run,
        )
        full_ltcube = _merge_ltcube_chunks(tracker, config, chunks, chunk_paths, ltcube_dir)
        return tracker.finish(
            products={"full_ltcube": full_ltcube, "chunks": chunk_paths},
            summary={
                "n_chunks": len(chunks),
                "gti_target_id": gti_id,
                "tstart_met": tstart,
                "tend_met": tend,
            },
            prune_unseen_steps=True,
        )
