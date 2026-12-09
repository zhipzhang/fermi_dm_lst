"""CLI handlers and subcommand registration for Stage 1 (``fermi-dm-lst init``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from trackyou import Manifest, ManifestError

from ..config import SECONDS_PER_DAY, ProjectConfig, apply_cli_overrides, load_config, met_to_utc
from .extract import extract_manifest_path_for, run_extract
from .ltcube import ltcube_manifest_path_for, plan_chunks, run_ltcube
from .stage import (
    find_weekly_gaps,
    init_manifest_path_for,
    resolve_time_window,
    scan_weekly_files,
    stage_inputs,
)

DEFAULT_CONFIG_PATH = "configs/init.toml"


def _load_effective_config(args: argparse.Namespace) -> ProjectConfig:
    return apply_cli_overrides(
        load_config(args.config),
        scfile=args.scfile,
        copy_spacecraft=args.copy_spacecraft,
        n_workers=args.workers,
        output_dir=args.output_dir,
    )


def _print_gaps(gaps: Sequence[dict[str, object]]) -> None:
    for g in gaps:
        start, end = float(g["start_met"]), float(g["end_met"])  # type: ignore[arg-type]
        print(
            f"[WARNING] Weekly gap of {(end - start) / SECONDS_PER_DAY:.2f} days "
            f"(MET {start:.1f} .. {end:.1f}) between {g['prev_file']} and {g['next_file']}."
        )


def _print_stage_summary(manifest: Manifest, *, dry_run: bool) -> None:
    prefix = "[DRY-RUN] " if dry_run else ""
    step = manifest.steps["stage_inputs"]
    s = manifest.summary
    plist = manifest.resolve_path(manifest.products["photon_list"])
    sc = manifest.resolve_path(manifest.products["spacecraft"])
    print(f"{prefix}[stage-inputs] status={step.status} ({s['n_weekly_files']} files -> {plist})")
    print(f"Spacecraft: {sc} (copied={s['spacecraft_copied']})")
    _print_gaps(s.get("weekly_gaps", []))


def _print_ltcube_summary(manifest: Manifest, *, dry_run: bool) -> None:
    prefix = "[DRY-RUN] " if dry_run else ""
    csteps = [rec for sid, rec in manifest.steps.items() if sid.startswith("chunk:")]
    reused = sum(1 for rec in csteps if rec.status == "reused")
    merge = manifest.steps["merge_ltcube"]
    full = manifest.resolve_path(manifest.products["full_ltcube"])
    print(
        f"{prefix}[ltcube] merge={merge.status}, "
        f"chunks={len(csteps)} (reused={reused}), full={full}"
    )


def _cmd_check(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    out = cfg.init.output_dir
    ext = cfg.init.extract

    print(f"Config: {cfg.config_path}")
    print(f"Output dir: {out}")
    print(f"Weekly dir: {cfg.data.weekly_dir} (glob={cfg.data.weekly_glob!r})")
    print(f"Spacecraft: {cfg.data.spacecraft_file} (copy={cfg.data.copy_spacecraft})")
    print(
        f"Selection: evclass={ext.evclass}, evtype={ext.evtype}, "
        f"zmax={cfg.data.zmax_deg} deg, filter={cfg.data.gtmktime_filter!r}"
    )

    missing = False
    if not cfg.data.spacecraft_file.is_file():
        print(f"[MISSING] Spacecraft file not found: {cfg.data.spacecraft_file}")
        missing = True

    try:
        weekly = scan_weekly_files(cfg.data.weekly_dir, cfg.data.weekly_glob)
        tstart, tend = resolve_time_window(cfg.data, weekly)
        chunks = plan_chunks(tstart, tend, cfg.init.ltcube.chunk_days)
        print(
            f"Weekly files: {len(weekly)}, MET [{tstart:.1f}, {tend:.1f}] "
            f"({met_to_utc(tstart)} .. {met_to_utc(tend)})"
        )
        print(f"Planned ltcube chunks: {len(chunks)} (chunk_days={cfg.init.ltcube.chunk_days})")
        _print_gaps(find_weekly_gaps(weekly))
    except FileNotFoundError as exc:
        print(f"[MISSING] {exc}")
        missing = True

    def _inspect(path: Path, label: str) -> Manifest | None:
        if not path.is_file():
            print(f"{label}: missing")
            return None
        try:
            m = Manifest.load(path, workspace=out)
            issues = m.verify_outputs()
            note = f" ({len(issues)} output issue(s))" if issues else ""
            print(f"{label}: {m.status}{note}")
            return m
        except ManifestError:
            print(f"{label}: corrupt ({path})")
            return None

    _inspect(init_manifest_path_for(out), "Stage inputs manifest")

    print("Targets:")
    for target in cfg.targets:
        r = cfg.resolve_target_extract_params(target)
        mpath = extract_manifest_path_for(out, target.id)
        if not mpath.is_file():
            status = "missing"
        else:
            try:
                m = Manifest.load(mpath, workspace=out)
                status = f"{m.status} (n_events={m.summary.get('n_events')})"
            except ManifestError:
                status = "corrupt"
        state = "enabled" if target.enabled else "disabled"
        print(
            f"  - {target.id} [{state}]: ra={target.ra_deg:.4f}, dec={target.dec_deg:.4f}, "
            f"roi={r.roi_width_deg:.2f} deg, rad={r.rad_deg:.4f} deg, "
            f"E=[{r.emin_mev:.1f}, {r.emax_mev:.1f}] MeV, extract={status}"
        )

    lt_m = _inspect(ltcube_manifest_path_for(out), "Ltcube manifest")
    if lt_m is not None:
        csteps = [rec for sid, rec in lt_m.steps.items() if sid.startswith("chunk:")]
        done = sum(1 for rec in csteps if rec.is_ready)
        merge = lt_m.steps.get("merge_ltcube")
        print(f"  merge={merge.status if merge else 'missing'}, chunks={done}/{len(csteps)} ready")

    return 1 if missing else 0


def _cmd_stage_inputs(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    manifest = stage_inputs(cfg, dry_run=args.dry_run, force=args.force)
    _print_stage_summary(manifest, dry_run=args.dry_run)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    prefix = "[DRY-RUN] " if args.dry_run else ""
    manifests = run_extract(cfg, target_ids=args.targets, dry_run=args.dry_run, force=args.force)
    for tid, m in manifests.items():
        step = m.steps["extract"]
        reason = f" ({step.reason})" if step.reason else ""
        print(
            f"{prefix}[extract] {tid}: status={step.status}{reason}, "
            f"n_events={m.summary.get('n_events')}"
        )
    return 0


def _cmd_ltcube(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    manifest = run_ltcube(
        cfg, gti_target_id=args.gti_target, dry_run=args.dry_run, force=args.force
    )
    _print_ltcube_summary(manifest, dry_run=args.dry_run)
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    cfg = _load_effective_config(args)
    prefix = "[DRY-RUN] " if args.dry_run else ""
    staged = stage_inputs(cfg, dry_run=args.dry_run, force=args.force)
    _print_stage_summary(staged, dry_run=args.dry_run)

    extract_manifests = run_extract(
        cfg, target_ids=args.targets, stage_manifest=staged, dry_run=args.dry_run, force=args.force
    )
    for tid, m in extract_manifests.items():
        step = m.steps["extract"]
        print(
            f"{prefix}[extract] {tid}: status={step.status}, n_events={m.summary.get('n_events')}"
        )

    if args.dry_run:
        try:
            lt_manifest = run_ltcube(
                cfg,
                gti_target_id=args.gti_target,
                stage_manifest=staged,
                dry_run=True,
                force=args.force,
            )
            _print_ltcube_summary(lt_manifest, dry_run=True)
        except RuntimeError:
            print(
                f"{prefix}[ltcube] pending (requires a completed extract manifest for GTI source)"
            )
        return 0

    lt_manifest = run_ltcube(
        cfg,
        gti_target_id=args.gti_target,
        stage_manifest=staged,
        dry_run=False,
        force=args.force,
    )
    _print_ltcube_summary(lt_manifest, dry_run=False)
    return 0


def register_init_subcommands(init_parser: argparse.ArgumentParser) -> None:
    """Register Stage 1 subcommands (check, stage-inputs, extract, ltcube, all)."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(DEFAULT_CONFIG_PATH),
        help=f"Config TOML (default: {DEFAULT_CONFIG_PATH}).",
    )
    common.add_argument(
        "--scfile", type=Path, default=None, help="Override [data].spacecraft_file."
    )
    copy_grp = common.add_mutually_exclusive_group()
    copy_grp.add_argument(
        "--copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=True,
        default=None,
        help="Copy FT2 into <output_dir>/init/.",
    )
    copy_grp.add_argument(
        "--no-copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=False,
        help="Reference FT2 directly without copying.",
    )
    common.add_argument(
        "-j", "--workers", type=int, default=None, help="Override [init].n_workers."
    )
    common.add_argument("--output-dir", type=Path, default=None, help="Override [init].output_dir.")
    common.add_argument("--force", action="store_true", default=False, help="Force recomputation.")
    common.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Preview run/reuse plan without writing files or running Fermitools.",
    )

    def _flatten_targets(args: argparse.Namespace) -> argparse.Namespace:
        if args.targets is not None:
            args.targets = [item for grp in args.targets for item in grp]
        return args

    sub = init_parser.add_subparsers(dest="init_command", metavar="<init-step>")
    init_parser.set_defaults(handler=lambda _a: (init_parser.print_help(), 0)[1])

    sub.add_parser(
        "check", parents=[common], help="Validate config and manifest status."
    ).set_defaults(handler=_cmd_check)
    sub.add_parser(
        "stage-inputs", parents=[common], help="Stage photon_list.txt and FT2."
    ).set_defaults(handler=_cmd_stage_inputs)

    ext_p = sub.add_parser("extract", parents=[common], help="Run gtselect + gtmktime per target.")
    ext_p.add_argument(
        "--target", dest="targets", action="append", nargs="+", default=None, metavar="ID"
    )
    ext_p.set_defaults(handler=lambda a: _cmd_extract(_flatten_targets(a)))

    lt_p = sub.add_parser("ltcube", parents=[common], help="Build chunked gtltcube and merge.")
    lt_p.add_argument("--gti-target", default=None, metavar="ID")
    lt_p.set_defaults(handler=_cmd_ltcube)

    all_p = sub.add_parser("all", parents=[common], help="Run stage-inputs, extract, and ltcube.")
    all_p.add_argument(
        "--target", dest="targets", action="append", nargs="+", default=None, metavar="ID"
    )
    all_p.add_argument("--gti-target", default=None, metavar="ID")
    all_p.set_defaults(handler=lambda a: _cmd_all(_flatten_targets(a)))
