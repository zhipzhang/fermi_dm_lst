"""CLI subcommands for Stage 0 (``fermi-dm-lst catalog``)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fermi_dm_lst.catalog.config import (
    CatalogWorkflowConfig,
    apply_catalog_cli_overrides,
    load_catalog_config,
)
from fermi_dm_lst.catalog.export import render_stage1_targets_toml
from fermi_dm_lst.catalog.pipeline import (
    CatalogPipelineResult,
    run_catalog_pipeline,
    run_catalog_plots,
)
from fermi_dm_lst.catalog.select import inspect_source

DEFAULT_CATALOG_CONFIG_PATH = "configs/catalog.toml"


def _effective_config(args: argparse.Namespace) -> CatalogWorkflowConfig:
    return apply_catalog_cli_overrides(
        load_catalog_config(args.config),
        source=args.catalog_source,
        output_dir=args.output_dir,
        run_name=args.run_name,
        manifest_path=args.manifest_path,
        no_plot=bool(getattr(args, "no_plot", False)),
    )


def _print_result(result: CatalogPipelineResult) -> None:
    prefix = "[DRY-RUN] " if result.dry_run else ""
    print(f"{prefix}[fermi-dm-lst catalog] Run directory: {result.run_dir}")
    if result.manifest_path != result.run_dir / "manifest.json":
        print(f"{prefix}[fermi-dm-lst catalog] Manifest: {result.manifest_path}")
    for step_id, status in result.step_statuses.items():
        reason = result.step_reasons.get(step_id)
        print(f"  - {step_id}: {status}" + (f" ({reason})" if reason else ""))
    s = result.summary
    if "n_total" in s:
        print(
            f"  Summary: total={s['n_total']} | preselected={s.get('n_preselected')} | "
            f"Class A={s.get('n_class_a')} | Class B={s.get('n_class_b')} | "
            f"var_thr={s.get('variability_threshold')}"
        )


def _dispatch(args: argparse.Namespace) -> int:
    action = args.catalog_action
    cfg = _effective_config(args)

    if action == "run":
        _print_result(
            run_catalog_pipeline(
                cfg,
                dry_run=bool(args.dry_run),
                force=bool(args.force),
                run_plots=False if args.no_plot else None,
            )
        )
        return 0

    if action == "plot":
        _print_result(run_catalog_plots(cfg, dry_run=bool(args.dry_run), force=bool(args.force)))
        return 0

    from astropy.table import Table

    selection_fits = cfg.run_dir / "selection_full.fits"
    if not selection_fits.is_file():
        raise FileNotFoundError(
            f"Selection table not found at {selection_fits}. Run 'fermi-dm-lst catalog run' first."
        )
    table = Table.read(selection_fits, format="fits")

    if action == "inspect":
        cutflow_path = cfg.run_dir / "cutflow.json"
        var_thr = (
            float(json.loads(cutflow_path.read_text(encoding="utf-8"))["variability_threshold"])
            if cutflow_path.is_file()
            else None
        )
        reports = [
            inspect_source(table, name, cfg, variability_threshold=var_thr) for name in args.sources
        ]
        if args.as_json:
            print(json.dumps(reports[0] if len(reports) == 1 else reports, indent=2))
            return 0
        for rep in reports:
            p = rep["properties"]
            ep = f"{p['plec_epeak_gev']:.2f} GeV" if p["plec_epeak_gev"] is not None else "NaN"
            ec = f"{p['plec_ecut_gev']:.2f} GeV" if p["plec_ecut_gev"] is not None else "NaN"
            print(
                f"=== {rep['source_name']} "
                f"(dm_class={rep['dm_class']}, pass_base={rep['pass_base']}) ==="
            )
            print(
                f"  Coords: RA={p['ra_deg']:.4f}, Dec={p['dec_deg']:.4f}, "
                f"GLAT={p['glat_deg']:.2f} deg, LaPalma_zmin={p['la_palma_zmin_deg']:.1f} deg"
            )
            print(
                f"  Spec:   Signif={p['signif_avg']:.2f}, VarIdx={p['variability_index']:.2f}, "
                f"PL_Index={p['pl_index']:.3f}, PLEC_SigCurv={p['plec_sigcurv']:.2f}, "
                f"EPeak={ep}, Ec={ec}, Flags={p['flags']}"
            )
            for chk in rep["checks"]:
                mark = "PASS" if chk["passed"] else "FAIL"
                print(
                    f"  [{mark}] {chk['key']:<14s} | value={chk['value']} | "
                    f"rule: {chk['criterion']}"
                )
        return 0

    if action == "export-targets":
        toml_text = render_stage1_targets_toml(
            table,
            classes=tuple(c.upper() for c in args.classes),
            sort_by=args.sort_by,
            top_n=args.top,
            catalog_name=str(table.meta.get("CATNAME") or cfg.catalog.source),
        )
        if args.output:
            dest = Path(args.output).expanduser().resolve()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(toml_text, encoding="utf-8")
            print(f"[fermi-dm-lst catalog] Exported Stage 1 targets TOML to {dest}")
        else:
            print(toml_text, end="")
        return 0

    raise ValueError(f"Unknown catalog action: {action!r}")


def register_catalog_subparser(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> argparse.ArgumentParser:
    """Register the ``catalog`` top-level subcommand and its actions."""
    cat_parser = subparsers.add_parser(
        "catalog",
        help=(
            "Stage 0: Fermi-LAT catalog screening, Class A/B analysis, "
            "plotting, and target export."
        ),
    )
    cat_sub = cat_parser.add_subparsers(dest="catalog_action", metavar="<action>")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-c",
        "--config",
        default=DEFAULT_CATALOG_CONFIG_PATH,
        help=f"Path to Stage 0 catalog TOML config (default: {DEFAULT_CATALOG_CONFIG_PATH}).",
    )
    common.add_argument(
        "--catalog", dest="catalog_source", default=None, help="Override [catalog].source."
    )
    common.add_argument("--output-dir", default=None, help="Override [catalog].output_dir.")
    common.add_argument(
        "--run-name", default=None, help="Override [catalog].run_name ('' for flat output_dir)."
    )
    common.add_argument(
        "--manifest",
        dest="manifest_path",
        default=None,
        help="Override [catalog].manifest_path (default: <run_dir>/manifest.json).",
    )

    run_p = cat_sub.add_parser(
        "run", parents=[common], help="Run catalog load -> select -> plot pipeline."
    )
    run_p.add_argument(
        "--dry-run", action="store_true", help="Plan steps without executing or writing."
    )
    run_p.add_argument("--force", action="store_true", help="Force re-execution of all steps.")
    run_p.add_argument("--no-plot", action="store_true", help="Skip diagnostic plot generation.")
    run_p.set_defaults(handler=_dispatch)

    plot_p = cat_sub.add_parser("plot", parents=[common], help="Re-generate diagnostic plots.")
    plot_p.add_argument("--dry-run", action="store_true", help="Plan plotting without writing.")
    plot_p.add_argument("--force", action="store_true", help="Force plot regeneration.")
    plot_p.set_defaults(handler=_dispatch)

    inspect_p = cat_sub.add_parser(
        "inspect", parents=[common], help="Inspect per-cut pass/fail diagnostics."
    )
    inspect_p.add_argument(
        "--source", dest="sources", action="append", required=True, help="Source name."
    )
    inspect_p.add_argument("--json", dest="as_json", action="store_true", help="Emit JSON output.")
    inspect_p.set_defaults(handler=_dispatch)

    export_p = cat_sub.add_parser(
        "export-targets", parents=[common], help="Export candidates as Stage 1 [[targets]] TOML."
    )
    export_p.add_argument(
        "--class", dest="classes", nargs="+", choices=["A", "B", "a", "b"], default=["A", "B"]
    )
    export_p.add_argument("--sort-by", default="Signif_Avg", help="Descending sort column.")
    export_p.add_argument("--top", type=int, default=None, help="Limit output to top N candidates.")
    export_p.add_argument("-o", "--output", default=None, help="Write TOML snippet to file.")
    export_p.set_defaults(handler=_dispatch)

    cat_parser.set_defaults(handler=lambda _args: (cat_parser.print_help(), 0)[1])
    return cat_parser
