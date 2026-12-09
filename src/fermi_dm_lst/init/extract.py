"""Layer 2: Per-target ``gtselect`` -> ``gtmktime`` tracked in ``targets/<id>/manifest.json``."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path

from trackyou import FileSpec, LockContentionError, Manifest, Tracker

from .. import __version__
from ..config import ProjectConfig, TargetConfig, met_to_utc
from .fermitools import gtmktime, gtselect
from .parallel import run_parallel
from .stage import stage_inputs


def target_dir_for(output_dir: Path, target_id: str) -> Path:
    return output_dir / "init" / "targets" / target_id


def extract_manifest_path_for(output_dir: Path, target_id: str) -> Path:
    return target_dir_for(output_dir, target_id) / "manifest.json"


def extract_target(
    config: ProjectConfig,
    target: TargetConfig,
    stage_manifest: Manifest,
    *,
    dry_run: bool = False,
    force: bool = False,
) -> Manifest:
    """Run ``gtselect`` + ``gtmktime`` (``roicut=no``) for one target and return its Manifest."""
    from astropy.io import fits

    output_dir = config.init.output_dir
    target_dir = target_dir_for(output_dir, target.id)
    ev_gti = (target_dir / f"{target.id}_ev_gti.fits").resolve()
    logs_dir = target_dir / "logs"

    photon_list = stage_manifest.resolve_path(stage_manifest.products["photon_list"])
    spacecraft = stage_manifest.resolve_path(stage_manifest.products["spacecraft"])
    tstart = float(stage_manifest.summary["tstart_met"])
    tend = float(stage_manifest.summary["tend_met"])
    weekly_fp = str(stage_manifest.summary["weekly_fingerprint"])

    ext = config.init.extract
    resolved = config.resolve_target_extract_params(target)
    metadata = {
        "stage": "init.extract",
        "target_id": target.id,
        "package_version": __version__,
        **({"fl16y_name": target.fl16y_name} if target.fl16y_name else {}),
        **({"fgl4_name": target.fgl4_name} if target.fgl4_name else {}),
    }
    params = {
        "ra_deg": target.ra_deg,
        "dec_deg": target.dec_deg,
        "roi_width_deg": resolved.roi_width_deg,
        "rad_deg": resolved.rad_deg,
        "emin_mev": resolved.emin_mev,
        "emax_mev": resolved.emax_mev,
        "tstart_met": tstart,
        "tend_met": tend,
        "zmax_deg": config.data.zmax_deg,
        "evclass": ext.evclass,
        "evtype": ext.evtype,
        "gtmktime_filter": config.data.gtmktime_filter,
        "roicut": False,
        "weekly_fingerprint": weekly_fp,
    }

    with Tracker(
        extract_manifest_path_for(output_dir, target.id),
        name=f"init:extract:{target.id}",
        workspace=output_dir,
        metadata=metadata,
        file_check="hybrid",
        float_tol={"tstart_met": 1e-6, "tend_met": 1e-6},
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        with tracker.step(
            "extract",
            params=params,
            inputs={
                "photon_list": FileSpec(photon_list, check="hybrid"),
                "spacecraft": FileSpec(spacecraft, check="size_mtime"),
            },
            outputs={"evfile": FileSpec(ev_gti, check="size_mtime")},
            version="1",
        ) as step:
            if step.should_run:
                tmp_sel = target_dir / f".{target.id}_ev_sel.{os.getpid()}.tmp.fits"
                tmp_gti = step.temp_path(ev_gti)
                try:
                    gtselect(
                        f"@{photon_list}",
                        tmp_sel,
                        ra=target.ra_deg,
                        dec=target.dec_deg,
                        rad=resolved.rad_deg,
                        tmin=tstart,
                        tmax=tend,
                        emin=resolved.emin_mev,
                        emax=resolved.emax_mev,
                        zmax=config.data.zmax_deg,
                        evclass=ext.evclass,
                        evtype=ext.evtype,
                        chatter=config.init.chatter,
                        log_path=logs_dir / "gtselect.log",
                        step=step,
                    )
                    gtmktime(
                        tmp_sel,
                        spacecraft,
                        tmp_gti,
                        gtmktime_filter=config.data.gtmktime_filter,
                        chatter=config.init.chatter,
                        log_path=logs_dir / "gtmktime.log",
                        step=step,
                    )
                    n_events = int(fits.getval(tmp_gti, "NAXIS2", extname="EVENTS"))
                    step.set_result(
                        {
                            "n_events": n_events,
                            "tstart_met": tstart,
                            "tend_met": tend,
                            "tstart_utc": met_to_utc(tstart),
                            "tend_utc": met_to_utc(tend),
                        }
                    )
                finally:
                    tmp_sel.unlink(missing_ok=True)

        res = step.result if isinstance(step.result, dict) else {}
        return tracker.finish(
            products={"evfile": ev_gti, "spacecraft": spacecraft},
            summary={
                "target_id": target.id,
                "n_events": res.get("n_events"),
                "tstart_met": tstart,
                "tend_met": tend,
            },
        )


def run_extract(
    config: ProjectConfig,
    *,
    target_ids: Sequence[str] | None = None,
    stage_manifest: Manifest | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Manifest]:
    """Run ``gtselect`` + ``gtmktime`` (``roicut=no``) for all selected targets."""
    targets = config.select_targets(target_ids)
    staged = stage_manifest or stage_inputs(config, dry_run=dry_run, force=force)

    jobs = [
        (t.id, extract_target, (config, t, staged), {"dry_run": dry_run, "force": force})
        for t in targets
    ]
    manifests, errors = run_parallel(
        jobs,
        workers=1 if dry_run else config.init.n_workers,
        passthrough_errors=(LockContentionError,),
    )
    if errors:
        detail = "; ".join(f"{tid} ({type(exc).__name__}: {exc})" for tid, exc in errors.items())
        raise RuntimeError(
            f"Extraction failed for target(s): {detail}. "
            "Check each target's manifest.json and logs/."
        )
    return {t.id: manifests[t.id] for t in targets}
