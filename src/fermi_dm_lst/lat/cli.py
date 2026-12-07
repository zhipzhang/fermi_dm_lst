"""CLI handlers and subcommand registration for Stage 2 (``fermi-dm-lst lat``)."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.lat.config import (
    LatWorkflowConfig,
    apply_lat_cli_overrides,
    irfs_for_evclass,
    load_lat_config,
    resolve_source_name,
)
from fermi_dm_lst.lat.plotting import generate_target_plots
from fermi_dm_lst.lat.preflight import check_lat_environment, resolve_diffuse_paths
from fermi_dm_lst.lat.render import build_fermipy_config, dump_yaml, write_fermipy_config
from fermi_dm_lst.lat.state import (
    fullband_workspace_dir_for,
    lat_target_dir_for,
    load_target_state,
    psf_workspace_dir_for,
    step_dir_for,
)
from fermi_dm_lst.lat.steps import (
    run_baseline,
    run_extension,
    run_lightcurve,
    run_localize,
    run_photons,
    run_spectrum,
    run_tsmap,
)
from fermi_dm_lst.lat.steps._common import energy_threshold_tag, load_stage1_inputs

DEFAULT_LAT_CONFIG_PATH = "configs/lat.toml"

_PSF_EVTYPE_TO_INDEX: dict[int, int] = {4: 0, 8: 1, 16: 2, 32: 3}
_RENDER_STEPS: tuple[str, ...] = ("baseline", "localize", "extension", "spectrum", "tsmap")
_PIPELINE_STEPS: tuple[tuple[str, str], ...] = (
    ("baseline", "run_baseline"),
    ("localize", "run_localize"),
    ("extension", "run_extension"),
    ("spectrum", "run_spectrum"),
    ("tsmap", "run_tsmap"),
    ("lightcurve", "run_lightcurve"),
    ("photons", "run_photons"),
)


def _flatten_target_args(args: argparse.Namespace) -> argparse.Namespace:
    raw_groups = getattr(args, "targets", None)
    if raw_groups is not None:
        flattened: list[str] = []
        for group in raw_groups:
            for item in group:
                for token in item.split(","):
                    cleaned = token.strip()
                    if not cleaned:
                        raise ValueError("Empty target id provided to -t/--target.")
                    flattened.append(cleaned)
        args.targets = flattened
    return args


def _load_effective_config(args: argparse.Namespace, *, step_key: str | None = None) -> LatWorkflowConfig:
    config = load_lat_config(args.config)
    reuse_override = False if getattr(args, "no_reuse_workspaces", False) else None
    keep_chunks = getattr(args, "keep_chunks", False)
    return apply_lat_cli_overrides(
        config,
        n_workers=args.workers,
        overwrite=True if args.force else None,
        output_dir=args.output_dir,
        reuse_workspaces=reuse_override,
        step_key=step_key,
        input_roi_dir=getattr(args, "roi_dir", None),
        input_roi_name=getattr(args, "roi_name", None),
        input_roi_xml=getattr(args, "roi_xml", None),
        free_galdiff_norm=True if getattr(args, "free_galdiff", False) else None,
        free_isodiff_norm=True if getattr(args, "free_isodiff", False) else None,
        cleanup_chunks=False if keep_chunks else None,
    )


def _resolve_targets(
    config: LatWorkflowConfig, target_ids: Sequence[str] | None
) -> list[TargetConfig]:
    return config.base.select_targets(target_ids)


def _resolve_render_inputs(
    config: LatWorkflowConfig,
    target: TargetConfig,
    *,
    evclass: int,
    psf_evtypes: Sequence[int] | None,
    allow_placeholders: bool = False,
) -> tuple[Path, Path, Path, float, float, Path, Path | None, dict[int, Path] | None]:
    output_dir = config.base.paths.output_dir
    try:
        stage1 = load_stage1_inputs(output_dir, target)
        evfile, scfile, ltcube = stage1.evfile, stage1.scfile, stage1.ltcube
        tmin, tmax = stage1.tmin_met, stage1.tmax_met
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        if not allow_placeholders:
            raise RuntimeError(
                f"Cannot render {target.id!r} without completed Stage 1 inputs ({exc}). "
                "Run 'fermi-dm-lst init all' first, or pass --allow-placeholders for a preview."
            ) from exc
        print(
            f"[WARNING] Using placeholder Stage 1 inputs for {target.id}: {exc}",
            file=sys.stderr,
        )
        evfile = output_dir / "init" / "targets" / target.id / f"{target.id}_ev_gti.fits"
        scfile = config.base.paths.spacecraft_file
        ltcube = output_dir / "init" / "ltcube" / "ltcube_full.fits"
        tmin = config.base.time.tmin if config.base.time.tmin is not None else 239557417.0
        tmax = (
            config.base.time.tmax
            if (config.base.time.tmax is not None and config.base.time.tmax > tmin)
            else tmin + 86400.0
        )

    psf_tuple = tuple(psf_evtypes) if psf_evtypes is not None else ()
    try:
        diffuse = resolve_diffuse_paths(config.common, evclass, psf_evtypes=psf_tuple)
        return (
            evfile,
            scfile,
            ltcube,
            tmin,
            tmax,
            diffuse.galdiff,
            diffuse.isodiff,
            diffuse.psf_isodiffs or None,
        )
    except (FileNotFoundError, ValueError) as exc:
        if not allow_placeholders:
            raise RuntimeError(
                f"Cannot render {target.id!r} without diffuse templates ({exc}). "
                "Activate 'fermi' env / set FERMI_DIFFUSE_DIR, or pass --allow-placeholders."
            ) from exc
        print(
            f"[WARNING] Using placeholder diffuse paths for {target.id}: {exc}",
            file=sys.stderr,
        )
        irfs = irfs_for_evclass(evclass)
        galdiff_cfg = config.common.galdiff.strip()
        galdiff = Path("gll_iem_v07.fits" if galdiff_cfg.lower() == "auto" else galdiff_cfg)
        iso_cfg = config.common.isodiff_dir.strip()
        iso_dir = Path("." if iso_cfg.lower() == "auto" else iso_cfg)
        if psf_tuple:
            psf_isos = {
                ev: iso_dir / f"iso_{irfs}_PSF{_PSF_EVTYPE_TO_INDEX[ev]}_v1.txt" for ev in psf_tuple
            }
            return evfile, scfile, ltcube, tmin, tmax, galdiff, None, psf_isos
        isodiff = iso_dir if iso_dir.is_file() else (iso_dir / f"iso_{irfs}_v1.txt")
        return evfile, scfile, ltcube, tmin, tmax, galdiff, isodiff, None


def _build_step_preview_specs(
    config: LatWorkflowConfig,
    target: TargetConfig,
    step: str,
    *,
    allow_placeholders: bool = False,
) -> list[tuple[str, dict[str, Any]]]:
    output_dir = config.base.paths.output_dir
    common = config.common
    source_name = resolve_source_name(target, common.catalog)
    state = load_target_state(output_dir, target, source_name)

    def _render_one(
        *,
        evclass: int,
        evtype: int = 3,
        psf_evtypes: tuple[int, ...] | None = None,
        emin: float,
        emax: float,
        pixel_size_deg: float | None = None,
        ra_deg: float,
        dec_deg: float,
        step_outdir: Path,
        added_sources: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        evfile, scfile, ltcube, tmin, tmax, galdiff, isodiff, psf_isos = _resolve_render_inputs(
            config,
            target,
            evclass=evclass,
            psf_evtypes=psf_evtypes,
            allow_placeholders=allow_placeholders,
        )
        return build_fermipy_config(
            common=common,
            evfile=evfile,
            scfile=scfile,
            ltcube=ltcube,
            output_dir=step_outdir,
            ra_deg=ra_deg,
            dec_deg=dec_deg,
            tmin=tmin,
            tmax=tmax,
            energy_min_mev=emin,
            energy_max_mev=emax,
            zmax_deg=config.base.fermi.zmax_deg,
            gtmktime_filter=config.base.fermi.gtmktime_filter,
            roi_width_deg=config.resolve_roi_width_deg(target),
            evclass=evclass,
            galdiff_path=galdiff,
            isodiff_path=isodiff,
            evtype=evtype,
            psf_evtypes=psf_evtypes,
            psf_isodiff_paths=psf_isos,
            pixel_size_deg=pixel_size_deg,
            added_sources=added_sources,
        )

    if step == "baseline":
        cfg = config.baseline
        outdir = (
            fullband_workspace_dir_for(output_dir, target.id)
            if common.reuse_workspaces
            else step_dir_for(output_dir, target.id, "01_baseline")
        )
        return [
            (
                "preview_baseline.yaml",
                _render_one(
                    evclass=cfg.evclass,
                    evtype=cfg.evtype,
                    emin=cfg.energy_min_mev,
                    emax=cfg.energy_max_mev,
                    ra_deg=target.ra_deg,
                    dec_deg=target.dec_deg,
                    step_outdir=outdir,
                    added_sources=(),
                ),
            )
        ]
    if step == "localize":
        cfg = config.localize
        primary_tag = energy_threshold_tag(cfg.primary_energy_min_mev)
        primary_outdir = (
            psf_workspace_dir_for(output_dir, target.id, primary_tag)
            if common.reuse_workspaces
            else step_dir_for(output_dir, target.id, "02_localize") / f"psf_gt{primary_tag}"
        )
        specs = [
            (
                "preview_localize.yaml",
                _render_one(
                    evclass=cfg.evclass,
                    psf_evtypes=cfg.psf_evtypes,
                    emin=cfg.primary_energy_min_mev,
                    emax=cfg.primary_energy_max_mev,
                    pixel_size_deg=cfg.primary_pixel_size_deg,
                    ra_deg=target.ra_deg,
                    dec_deg=target.dec_deg,
                    step_outdir=primary_outdir,
                    added_sources=state.added_sources,
                ),
            )
        ]
        if cfg.compare_high_energy:
            he_tag = energy_threshold_tag(cfg.high_energy_min_mev)
            he_outdir = (
                psf_workspace_dir_for(output_dir, target.id, he_tag)
                if common.reuse_workspaces
                else step_dir_for(output_dir, target.id, "02_localize") / f"gt{he_tag}"
            )
            specs.append(
                (
                    "preview_localize_high_energy.yaml",
                    _render_one(
                        evclass=cfg.evclass,
                        psf_evtypes=cfg.psf_evtypes,
                        emin=cfg.high_energy_min_mev,
                        emax=cfg.high_energy_max_mev,
                        pixel_size_deg=cfg.high_energy_pixel_size_deg,
                        ra_deg=target.ra_deg,
                        dec_deg=target.dec_deg,
                        step_outdir=he_outdir,
                        added_sources=state.added_sources,
                    ),
                )
            )
        return specs
    if step == "extension":
        cfg = config.extension
        ra_deg, dec_deg = state.active_position(include_extension=False)
        ext_tag = energy_threshold_tag(cfg.energy_min_mev)
        ext_outdir = (
            psf_workspace_dir_for(output_dir, target.id, ext_tag)
            if common.reuse_workspaces
            else step_dir_for(output_dir, target.id, "03_extension") / f"gt{ext_tag}"
        )
        specs = [
            (
                "preview_extension.yaml",
                _render_one(
                    evclass=cfg.evclass,
                    psf_evtypes=cfg.psf_evtypes,
                    emin=cfg.energy_min_mev,
                    emax=cfg.energy_max_mev,
                    pixel_size_deg=cfg.pixel_size_deg,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    step_outdir=ext_outdir,
                    added_sources=state.added_sources,
                ),
            )
        ]
        if cfg.run_full_band_check:
            target_extract = config.base.resolve_target_extract_params(target)
            full_emin = max(config.baseline.energy_min_mev, target_extract.emin_mev)
            full_emax = min(config.baseline.energy_max_mev, target_extract.emax_mev)
            specs.append(
                (
                    "preview_extension_full_band.yaml",
                    _render_one(
                        evclass=cfg.evclass,
                        psf_evtypes=cfg.psf_evtypes,
                        emin=full_emin,
                        emax=full_emax,
                        pixel_size_deg=cfg.pixel_size_deg,
                        ra_deg=ra_deg,
                        dec_deg=dec_deg,
                        step_outdir=step_dir_for(output_dir, target.id, "03_extension")
                        / "full_band",
                        added_sources=state.added_sources,
                    ),
                )
            )
        return specs
    if step == "spectrum":
        cfg = config.spectrum
        ra_deg, dec_deg = state.active_position(include_extension=True)
        spec_outdir = (
            fullband_workspace_dir_for(output_dir, target.id)
            if common.reuse_workspaces
            else step_dir_for(output_dir, target.id, "04_spectrum")
        )
        return [
            (
                "preview_spectrum.yaml",
                _render_one(
                    evclass=cfg.evclass,
                    evtype=cfg.evtype,
                    emin=cfg.energy_min_mev,
                    emax=cfg.energy_max_mev,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    step_outdir=spec_outdir,
                    added_sources=state.added_sources,
                ),
            )
        ]
    if step == "tsmap":
        cfg = config.tsmap
        ra_deg, dec_deg = state.active_position(include_extension=True)
        ts_outdir = (
            fullband_workspace_dir_for(output_dir, target.id)
            if common.reuse_workspaces
            else step_dir_for(output_dir, target.id, "05_tsmap")
        )
        return [
            (
                "preview_tsmap.yaml",
                _render_one(
                    evclass=cfg.evclass,
                    evtype=cfg.evtype,
                    emin=cfg.energy_min_mev,
                    emax=cfg.energy_max_mev,
                    ra_deg=ra_deg,
                    dec_deg=dec_deg,
                    step_outdir=ts_outdir,
                    added_sources=state.added_sources,
                ),
            )
        ]
    raise ValueError(f"Unsupported render step {step!r}.")


def _cmd_check(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    this_mod = sys.modules[__name__]
    report = this_mod.check_lat_environment(config, target_ids=args.targets)

    print(f"LAT config: {config.lat_config_path}")
    print(f"Base config: {config.base.config_path}")
    print(f"Output dir: {config.base.paths.output_dir}")
    print(f"Catalog checked: {report.catalog_checked}")
    print(f"Ltcube ok: {report.ltcube_status.get('ok')}")
    print("Targets:")
    for tid, info in report.target_status.items():
        print(
            f"  - {tid}: ok={info.get('ok')}, status={info.get('status')}, "
            f"in_catalog={info.get('in_catalog')}"
        )
    for warn in report.warnings:
        print(f"[WARNING] {warn}")
    for err in report.errors:
        print(f"[ERROR] {err}")
    print(f"LAT preflight: {'OK' if report.ok else 'FAILED'}")
    return 0 if report.ok else 1


def _cmd_render(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    targets = _resolve_targets(config, args.targets)
    output_dir = config.base.paths.output_dir
    for target in targets:
        try:
            specs = _build_step_preview_specs(
                config, target, args.step, allow_placeholders=bool(args.allow_placeholders)
            )
        except RuntimeError as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 1
        for filename, fermipy_cfg in specs:
            preview_path = lat_target_dir_for(output_dir, target.id) / filename
            write_fermipy_config(fermipy_cfg, preview_path)
            print(f"[render:{args.step}] {target.id} -> {preview_path}")
            if args.stdout:
                print(dump_yaml(fermipy_cfg), end="")
    return 0


def _run_step_for_targets(
    config: LatWorkflowConfig,
    targets: Sequence[TargetConfig],
    step_key: str,
    runner_attr: str,
) -> None:
    this_mod = sys.modules[__name__]
    runner = getattr(this_mod, runner_attr)
    for target in targets:
        result = runner(config, target)
        status = result.get("status") if isinstance(result, dict) else "completed"
        print(f"[{step_key}] {target.id}: status={status}")


def _make_step_handler(step_key: str, runner_attr: str):
    def _handler(args: argparse.Namespace) -> int:
        _flatten_target_args(args)
        config = _load_effective_config(args, step_key=step_key)
        targets = _resolve_targets(config, args.targets)
        _run_step_for_targets(config, targets, step_key, runner_attr)
        return 0

    return _handler


def _cmd_plot(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    targets = _resolve_targets(config, args.targets)
    this_mod = sys.modules[__name__]
    for target in targets:
        summary = this_mod.generate_target_plots(config, target)
        print(
            f"[plot] {target.id}: generated={len(summary.get('generated', {}))}, "
            f"skipped={len(summary.get('skipped', []))}, plots_dir={summary.get('plots_dir')}"
        )
    return 0


def _cmd_all(args: argparse.Namespace) -> int:
    config = _load_effective_config(args)
    targets = _resolve_targets(config, args.targets)
    this_mod = sys.modules[__name__]
    for target in targets:
        for step_key, runner_attr in _PIPELINE_STEPS:
            runner = getattr(this_mod, runner_attr)
            result = runner(config, target)
            status = result.get("status") if isinstance(result, dict) else "completed"
            print(f"[{step_key}] {target.id}: status={status}")
        if not args.skip_plots and config.common.make_plots:
            summary = this_mod.generate_target_plots(config, target)
            print(
                f"[plot] {target.id}: generated={len(summary.get('generated', {}))}, "
                f"skipped={len(summary.get('skipped', []))}"
            )
    return 0


def _build_common_parent_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        type=Path,
        default=Path(DEFAULT_LAT_CONFIG_PATH),
        help=f"Path to Stage 2 LAT TOML config (default: {DEFAULT_LAT_CONFIG_PATH}).",
    )
    common.add_argument(
        "-t",
        "--target",
        dest="targets",
        action="append",
        nargs="+",
        default=None,
        metavar="ID",
        help="Target ID(s) to process (repeatable or comma-separated; defaults to all enabled).",
    )
    common.add_argument(
        "--force",
        action="store_true",
        default=False,
        help="Force recomputation even if completed outputs exist (sets common.overwrite=True).",
    )
    common.add_argument(
        "-j",
        "--workers",
        type=int,
        default=None,
        help="Override [lat].n_workers.",
    )
    common.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Override base [paths].output_dir.",
    )
    common.add_argument(
        "--no-reuse-workspaces",
        action="store_true",
        default=False,
        help="Disable shared ROI workspace reuse (sets [lat].reuse_workspaces=false).",
    )
    return common


def register_lat_subparser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Register the ``lat`` stage parser and all Stage 2 subcommands."""
    lat_parser = subparsers.add_parser(
        "lat",
        help=(
            "Stage 2: fermipy full-mission fit, high-energy relocalization, "
            "variability, extension, and diagnostics."
        ),
    )
    common = _build_common_parent_parser()
    lat_sub = lat_parser.add_subparsers(dest="lat_command", metavar="<lat-step>")
    lat_parser.set_defaults(handler=lambda _args: (lat_parser.print_help(), 0)[1])

    check_parser = lat_sub.add_parser(
        "check",
        parents=[common],
        help="Read-only preflight check of Stage 1 inputs, diffuse templates, and catalog.",
    )
    check_parser.set_defaults(handler=lambda a: _cmd_check(_flatten_target_args(a)))

    render_parser = lat_sub.add_parser(
        "render",
        parents=[common],
        help="Render preview fermipy YAML config(s) without running GTAnalysis.",
    )
    render_parser.add_argument(
        "--step",
        choices=_RENDER_STEPS,
        default="baseline",
        help="Stage 2 step YAML to preview (default: baseline).",
    )
    render_parser.add_argument(
        "--stdout",
        action="store_true",
        default=False,
        help="Also print rendered YAML contents to stdout.",
    )
    render_parser.add_argument(
        "--allow-placeholders",
        action="store_true",
        default=False,
        help=(
            "Fall back to placeholder Stage 1 / diffuse paths with a warning when "
            "Stage 1 manifests or diffuse templates are unavailable."
        ),
    )
    render_parser.set_defaults(handler=lambda a: _cmd_render(_flatten_target_args(a)))

    step_helps = {
        "baseline": "Step 01: full-band baseline ROI fit and new-source discovery.",
        "localize": "Step 02: joint-PSF localization and optional >10 GeV check.",
        "extension": "Step 03: joint-PSF spatial extension testing.",
        "spectrum": "Step 04: broadband spectral fit, curvature test, and SED extraction.",
        "tsmap": "Step 05: residual and target-excluded multi-index TS maps.",
        "lightcurve": "Step 06: time-chunked multi-band light curves and variability tests.",
        "photons": "Step 07: high-energy photon probabilities and zoomed counts maps.",
    }
    for step_key, runner_attr in _PIPELINE_STEPS:
        step_parser = lat_sub.add_parser(
            step_key,
            parents=[common],
            help=step_helps[step_key],
        )
        if step_key in ("extension", "spectrum", "tsmap"):
            step_parser.add_argument(
                "--roi-dir",
                type=Path,
                default=None,
                help=(
                    f"Explicit shared fermipy ROI workspace directory to load for {step_key} "
                    f"(overrides [lat.{step_key}].input_roi_dir)."
                ),
            )
            step_parser.add_argument(
                "--roi-name",
                type=str,
                default=None,
                help=(
                    f"Saved ROI stem to load via gta.load_roi() "
                    f"(overrides [lat.{step_key}].input_roi_name)."
                ),
            )
        if step_key in ("tsmap", "lightcurve", "photons"):
            step_parser.add_argument(
                "--roi-xml",
                type=Path,
                default=None,
                help=(
                    f"Explicit Fermitools ROI XML model to load for {step_key} "
                    f"(overrides [lat.{step_key}].input_roi_xml; defaults to Step 04 roi_final)."
                ),
            )
        if step_key == "lightcurve":
            step_parser.add_argument(
                "--free-galdiff",
                action="store_true",
                default=False,
                help="Free galdiff Prefactor inside each light-curve time bin.",
            )
            step_parser.add_argument(
                "--free-isodiff",
                action="store_true",
                default=False,
                help="Free isodiff Normalization inside each light-curve time bin.",
            )
            step_parser.add_argument(
                "--keep-chunks",
                action="store_true",
                default=False,
                help="Retain intermediate per-chunk FITS cubes/srcmaps (sets cleanup_chunks=false).",
            )
        step_parser.set_defaults(handler=_make_step_handler(step_key, runner_attr))

    plot_parser = lat_sub.add_parser(
        "plot",
        parents=[common],
        help="Generate read-only diagnostic plots from completed Stage 2 outputs.",
    )
    plot_parser.set_defaults(handler=lambda a: _cmd_plot(_flatten_target_args(a)))

    all_parser = lat_sub.add_parser(
        "all",
        parents=[common],
        help="Run Steps 01-07 and diagnostic plots in order per target.",
    )
    all_parser.add_argument(
        "--skip-plots",
        action="store_true",
        default=False,
        help="Skip diagnostic plot generation after Step 07.",
    )
    all_parser.set_defaults(handler=lambda a: _cmd_all(_flatten_target_args(a)))

    return lat_parser


__all__ = [
    "DEFAULT_LAT_CONFIG_PATH",
    "check_lat_environment",
    "generate_target_plots",
    "register_lat_subparser",
    "run_baseline",
    "run_extension",
    "run_lightcurve",
    "run_localize",
    "run_photons",
    "run_spectrum",
    "run_tsmap",
]
