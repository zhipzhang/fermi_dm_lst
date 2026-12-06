"""CLI handlers and subcommand registration for Stage 1 (``fermi-dm-lst init``)."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from ..config import SECONDS_PER_DAY, ProjectConfig, apply_cli_overrides, load_config, met_to_utc
from .extract import extract_manifest_path_for, run_extract
from .ltcube import ltcube_manifest_path_for, plan_time_chunks, run_ltcube
from .manifests import read_extract_manifest, read_ltcube_manifest
from .weekly import find_weekly_gaps, resolve_time_window, scan_weekly_files, stage_inputs

DEFAULT_CONFIG_PATH = "configs/config.toml"


def _load_effective_config(args: argparse.Namespace) -> ProjectConfig:
    config = load_config(args.config)
    return apply_cli_overrides(
        config,
        scfile=args.scfile,
        copy_spacecraft=args.copy_spacecraft,
        n_workers=args.workers,
        overwrite=True if args.force else None,
        output_dir=args.output_dir,
    )


def _print_weekly_gap_warnings(gaps: Sequence[tuple[float, float, Path, Path]]) -> None:
    for gap_start, gap_end, prev_path, curr_path in gaps:
        gap_days = (gap_end - gap_start) / SECONDS_PER_DAY
        print(
            f"[WARNING] Interior weekly gap of {gap_days:.2f} days "
            f"(MET {gap_start:.1f} .. {gap_end:.1f}) between "
            f"{prev_path.name} and {curr_path.name}."
        )


def _cmd_check(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    output_dir = config.paths.output_dir

    print(f"Config: {config.config_path}")
    print(f"Output dir: {output_dir}")
    print(f"Weekly dir: {config.paths.weekly_dir} (glob={config.paths.weekly_glob!r})")
    print(
        f"Spacecraft file: {config.paths.spacecraft_file} "
        f"(copy_spacecraft={config.paths.copy_spacecraft})"
    )
    print(
        f"Fermi: irfs={config.fermi.irfs}, evclass={config.fermi.evclass}, "
        f"evtype={config.fermi.evtype}, zmax={config.fermi.zmax_deg} deg, "
        f"roicut={config.fermi.roicut}, filter={config.fermi.gtmktime_filter!r}"
    )

    missing_paths = False
    if not config.paths.spacecraft_file.is_file():
        print(f"[MISSING] Spacecraft file not found: {config.paths.spacecraft_file}")
        missing_paths = True

    weekly_files = []
    try:
        weekly_files = scan_weekly_files(config.paths.weekly_dir, config.paths.weekly_glob)
        tstart_met, tend_met = resolve_time_window(config.time, weekly_files)
        chunks = plan_time_chunks(tstart_met, tend_met, config.time.chunk_days)
        print(
            f"Weekly files: {len(weekly_files)} files, "
            f"MET [{tstart_met:.1f}, {tend_met:.1f}] "
            f"({met_to_utc(tstart_met)} .. {met_to_utc(tend_met)})"
        )
        print(f"Planned ltcube chunks: {len(chunks)} (chunk_days={config.time.chunk_days})")
        _print_weekly_gap_warnings(find_weekly_gaps(weekly_files))
    except FileNotFoundError as exc:
        print(f"[MISSING] {exc}")
        missing_paths = True

    print("Targets:")
    for target in config.targets:
        resolved = config.resolve_target_extract_params(target)
        state = "enabled" if target.enabled else "disabled"
        manifest_path = extract_manifest_path_for(output_dir, target.id)
        if manifest_path.is_file():
            try:
                m = read_extract_manifest(manifest_path)
                manifest_status = f"{m.status} (n_events={m.outputs.get('n_events')})"
            except (OSError, ValueError, KeyError):
                manifest_status = "corrupt"
        else:
            manifest_status = "missing"
        print(
            f"  - {target.id} [{state}]: ra={target.ra_deg:.4f}, dec={target.dec_deg:.4f}, "
            f"roi_width={resolved.roi_width_deg:.2f} deg, rad={resolved.rad_deg:.4f} deg, "
            f"E=[{resolved.emin_mev:.1f}, {resolved.emax_mev:.1f}] MeV, "
            f"extract={manifest_status}"
        )

    ltcube_manifest_path = ltcube_manifest_path_for(output_dir)
    if ltcube_manifest_path.is_file():
        try:
            lt_manifest = read_ltcube_manifest(ltcube_manifest_path)
            done = sum(1 for c in lt_manifest.chunks if c.status == "completed")
            print(
                f"Ltcube manifest: full={lt_manifest.full_ltcube.status}, "
                f"chunks={done}/{len(lt_manifest.chunks)} completed"
            )
        except (OSError, ValueError, KeyError):
            print(f"Ltcube manifest: corrupt ({ltcube_manifest_path})")
    else:
        print("Ltcube manifest: missing")

    return 1 if missing_paths else 0


def _cmd_stage_inputs(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    staged = stage_inputs(config)
    print(f"Staged {len(staged.weekly_files)} weekly files -> {staged.photon_list_path}")
    print(
        f"Time window: MET [{staged.tstart_met:.1f}, {staged.tend_met:.1f}] "
        f"({met_to_utc(staged.tstart_met)} .. {met_to_utc(staged.tend_met)})"
    )
    print(
        f"Spacecraft: {staged.spacecraft_path} (copied={staged.spacecraft_copied})"
    )
    _print_weekly_gap_warnings(staged.weekly_gaps)
    return 0


def _cmd_extract(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    manifests = run_extract(config, target_ids=args.targets)
    for manifest in manifests:
        print(
            f"[extract] {manifest.target['id']}: status={manifest.status}, "
            f"n_events={manifest.outputs.get('n_events')}, "
            f"evfile={manifest.outputs.get('evfile_path')}"
        )
    return 0


def _cmd_ltcube(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    manifest = run_ltcube(config, gti_target_id=args.gti_target)
    print(
        f"[ltcube] status={manifest.full_ltcube.status}, "
        f"chunks={len(manifest.chunks)}, "
        f"full={manifest.full_ltcube.path}"
    )
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    staged = stage_inputs(config)
    print(f"[stage-inputs] {len(staged.weekly_files)} weekly files -> {staged.photon_list_path}")
    _print_weekly_gap_warnings(staged.weekly_gaps)
    extract_manifests = run_extract(config, target_ids=args.targets, staged=staged)
    for manifest in extract_manifests:
        print(
            f"[extract] {manifest.target['id']}: status={manifest.status}, "
            f"n_events={manifest.outputs.get('n_events')}"
        )
    lt_manifest = run_ltcube(config, gti_target_id=args.gti_target, staged=staged)
    print(
        f"[ltcube] status={lt_manifest.full_ltcube.status}, "
        f"chunks={len(lt_manifest.chunks)}, "
        f"full={lt_manifest.full_ltcube.path}"
    )
    return 0


def _build_common_parent_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(DEFAULT_CONFIG_PATH),
        help=f"Path to TOML configuration file (default: {DEFAULT_CONFIG_PATH}).",
    )
    common.add_argument(
        "--scfile",
        type=Path,
        default=None,
        help="Override [paths].spacecraft_file.",
    )
    copy_group = common.add_mutually_exclusive_group()
    copy_group.add_argument(
        "--copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=True,
        default=None,
        help="Copy spacecraft file into <output_dir>/init/.",
    )
    copy_group.add_argument(
        "--no-copy-sc",
        dest="copy_spacecraft",
        action="store_const",
        const=False,
        help="Reference spacecraft file directly without copying.",
    )
    common.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help="Override [runtime].n_workers.",
    )
    common.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force recomputation even if matching completed manifests exist.",
    )
    common.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override [paths].output_dir.",
    )
    return common


def register_init_subcommands(init_parser: argparse.ArgumentParser) -> None:
    """Register Stage 1 subcommands (check, stage-inputs, extract, ltcube, all)."""
    common = _build_common_parent_parser()
    init_sub = init_parser.add_subparsers(dest="init_command", metavar="<init-step>")

    init_parser.set_defaults(handler=lambda _args: (init_parser.print_help(), 0)[1])

    check_parser = init_sub.add_parser(
        "check",
        parents=[common],
        help="Read-only validation of config, paths, planned chunks, and manifest status.",
    )
    check_parser.set_defaults(handler=_cmd_check)

    stage_parser = init_sub.add_parser(
        "stage-inputs",
        parents=[common],
        help="Scan weekly photon files, write photon_list.txt, and stage spacecraft file.",
    )
    stage_parser.set_defaults(handler=_cmd_stage_inputs)

    extract_parser = init_sub.add_parser(
        "extract",
        parents=[common],
        help="Run gtselect + gtmktime (roicut=no) per target.",
    )
    extract_parser.add_argument(
        "--target",
        dest="targets",
        action="append",
        nargs="+",
        default=None,
        metavar="ID",
        help="Target ID(s) to extract (defaults to all enabled targets).",
    )
    extract_parser.set_defaults(
        handler=lambda a: _cmd_extract(_flatten_target_args(a))
    )

    ltcube_parser = init_sub.add_parser(
        "ltcube",
        parents=[common],
        help="Build chunked all-sky gtltcube products and merge into ltcube_full.fits.",
    )
    ltcube_parser.add_argument(
        "--gti-target",
        default=None,
        metavar="ID",
        help="Explicit target ID supplying the roicut=no GTI event file.",
    )
    ltcube_parser.set_defaults(handler=_cmd_ltcube)

    all_parser = init_sub.add_parser(
        "all",
        parents=[common],
        help="Run stage-inputs, extract, and ltcube in order.",
    )
    all_parser.add_argument(
        "--target",
        dest="targets",
        action="append",
        nargs="+",
        default=None,
        metavar="ID",
        help="Target ID(s) to extract (defaults to all enabled targets).",
    )
    all_parser.add_argument(
        "--gti-target",
        default=None,
        metavar="ID",
        help="Explicit target ID supplying the roicut=no GTI event file.",
    )
    all_parser.set_defaults(
        handler=lambda a: _cmd_all(_flatten_target_args(a))
    )


def _flatten_target_args(args: argparse.Namespace) -> argparse.Namespace:
    if args.targets is not None:
        args.targets = [item for group in args.targets for item in group]
    return args
