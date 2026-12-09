"""``trackyou``-tracked Stage 0 catalog screening pipeline orchestration."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fermi_dm_lst import __version__
from fermi_dm_lst.catalog.config import LA_PALMA_LATITUDE_DEG, CatalogWorkflowConfig
from fermi_dm_lst.catalog.export import (
    filter_and_sort_rows,
    write_candidates_csv,
    write_candidates_json,
)
from fermi_dm_lst.catalog.loader import (
    LoadedCatalog,
    load_and_enrich_catalog,
    resolve_catalog_fits_path,
)
from fermi_dm_lst.catalog.plotting import expected_plot_paths, generate_catalog_plots
from fermi_dm_lst.catalog.select import select_candidates


@dataclass(frozen=True)
class CatalogPipelineResult:
    """Summary returned by ``run_catalog_pipeline`` / ``run_catalog_plots``."""

    run_dir: Path
    manifest_path: Path
    dry_run: bool
    step_statuses: dict[str, str]
    step_reasons: dict[str, str | None]
    products: dict[str, Path]
    summary: dict[str, Any]


@contextmanager
def _atomic_dest(dest: Path) -> Iterator[Path]:
    """Yield a sibling temp path and atomically replace ``dest`` on success."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        yield tmp
        os.replace(tmp, dest)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _step_load_catalog(
    source: str,
    enriched_fits_path: Path,
    *,
    loader_fn: Callable[[str], LoadedCatalog] | None = None,
) -> dict[str, Any]:
    loaded = (loader_fn or load_and_enrich_catalog)(source)
    with _atomic_dest(enriched_fits_path) as tmp:
        loaded.table.write(tmp, format="fits", overwrite=True)
    return {
        "catalog_name": loaded.catalog_name,
        "n_sources": int(loaded.n_sources),
        "n_flux_history_bins": loaded.n_flux_history_bins,
        "resolved_fits_path": str(loaded.resolved_fits_path) if loaded.resolved_fits_path else None,
    }


def _step_select_candidates(
    enriched_fits_path: Path,
    config: CatalogWorkflowConfig,
    output_paths: dict[str, Path],
) -> dict[str, Any]:
    from astropy.table import Table

    result = select_candidates(Table.read(enriched_fits_path, format="fits"), config)

    with _atomic_dest(output_paths["selection_fits"]) as tmp:
        result.table.write(tmp, format="fits", overwrite=True)
    with _atomic_dest(output_paths["cutflow_json"]) as tmp:
        tmp.write_text(
            json.dumps(result.cutflow_payload(config), indent=2) + "\n", encoding="utf-8"
        )

    sort_key = config.plotting.sed_sort_by
    for key, classes in (
        ("candidates_csv", ("A", "B")),
        ("class_a_csv", ("A",)),
        ("class_b_csv", ("B",)),
    ):
        subset = filter_and_sort_rows(result.table, classes=classes, sort_by=sort_key)
        with _atomic_dest(output_paths[key]) as tmp:
            write_candidates_csv(subset, tmp)

    for key, cls_label in (("class_a_json", "A"), ("class_b_json", "B")):
        subset = filter_and_sort_rows(result.table, classes=(cls_label,), sort_by=sort_key)
        with _atomic_dest(output_paths[key]) as tmp:
            write_candidates_json(
                subset, tmp, catalog_name=result.catalog_name, dm_class_label=cls_label
            )

    return {
        "catalog_name": result.catalog_name,
        "n_total": result.n_total,
        "n_preselected": result.n_preselected,
        "n_class_a": result.n_class_a,
        "n_class_b": result.n_class_b,
        "n_unclassified": result.n_unclassified,
        "variability_threshold": round(float(result.variability_threshold), 6),
    }


def _step_plot_diagnostics(
    selection_fits_path: Path,
    cutflow_json_path: Path,
    config: CatalogWorkflowConfig,
    plots_dir: Path,
) -> dict[str, Any]:
    from astropy.table import Table

    selection_table = Table.read(selection_fits_path, format="fits")
    cutflow_payload = json.loads(cutflow_json_path.read_text(encoding="utf-8"))

    staged: list[tuple[Path, Path]] = []

    def stage_tmp(dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
        staged.append((tmp, dest))
        return tmp

    try:
        plot_paths = generate_catalog_plots(
            selection_table, cutflow_payload, config, plots_dir, temp_path_fn=stage_tmp
        )
        for tmp, dest in staged:
            os.replace(tmp, dest)
    except BaseException:
        for tmp, _ in staged:
            tmp.unlink(missing_ok=True)
        raise

    return {
        "n_plots": len(plot_paths),
        "format": config.plotting.format,
        "dpi": config.plotting.dpi,
    }


def _run_plot_step(
    tracker: Any, config: CatalogWorkflowConfig, sel_outputs: dict[str, Path]
) -> tuple[Any, dict[str, Path]]:
    plots_dir = config.run_dir / "plots"
    plot_outputs = {
        f"plot_{k}": p for k, p in expected_plot_paths(plots_dir, config.plotting.format).items()
    }
    rec = tracker.run(
        "plot_diagnostics",
        _step_plot_diagnostics,
        call_args=(sel_outputs["selection_fits"], sel_outputs["cutflow_json"], config, plots_dir),
        params={
            "plotting": config.plotting.to_params(),
            "visual_cuts": {
                "min_abs_glat_deg": config.spatial.min_abs_glat_deg,
                "min_signif_avg": config.significance.min_signif_avg,
                "class_a_max_pl_index": config.class_a.max_pl_index,
                "class_a_max_curvature_sigma": config.class_a.max_curvature_sigma,
                "class_b_min_curvature_sigma": config.class_b.min_curvature_sigma,
                "class_b_cutoff_metric": config.class_b.cutoff_metric,
                "class_b_min_cutoff_energy_gev": config.class_b.min_cutoff_energy_gev,
                "class_b_epeak_upper_sigma": config.class_b.epeak_upper_sigma,
            },
        },
        inputs={
            "selection_fits": sel_outputs["selection_fits"],
            "cutflow_json": sel_outputs["cutflow_json"],
        },
        outputs=plot_outputs,
        depends_on=["select_candidates"],
        clean_before_rerun=True,
        version="1",
    )
    return rec, plot_outputs


def run_catalog_pipeline(
    config: CatalogWorkflowConfig,
    *,
    dry_run: bool = False,
    force: bool = False,
    run_plots: bool | None = None,
    loader_fn: Callable[[str], LoadedCatalog] | None = None,
) -> CatalogPipelineResult:
    """Execute the Stage 0 catalog screening pipeline with ``trackyou`` provenance & reuse."""
    config.validate()
    from trackyou import FileSpec, Tracker

    run_dir = config.run_dir
    manifest_path = config.manifest_path
    workspace_dir = config.workspace_dir
    run_label = config.catalog.run_name.strip() or config.catalog.source
    enriched_fits = run_dir / "catalog_enriched.fits"
    sel_outputs = {
        "selection_fits": run_dir / "selection_full.fits",
        "cutflow_json": run_dir / "cutflow.json",
        "candidates_csv": run_dir / "candidates_all.csv",
        "class_a_csv": run_dir / "class_a.csv",
        "class_a_json": run_dir / "class_a.json",
        "class_b_csv": run_dir / "class_b.csv",
        "class_b_json": run_dir / "class_b.json",
    }
    do_plots = config.plotting.enabled if run_plots is None else bool(run_plots)

    load_inputs: dict[str, Any] = {}
    if loader_fn is None:
        resolved_fits = resolve_catalog_fits_path(config.catalog.source)
        if resolved_fits is not None:
            load_inputs["catalog_fits"] = FileSpec(resolved_fits, check="hybrid")

    step_statuses: dict[str, str] = {}
    step_reasons: dict[str, str | None] = {}

    with Tracker(
        manifest_path,
        name=f"catalog:{run_label}",
        workspace=workspace_dir,
        metadata={
            "stage": "catalog",
            "catalog_source": config.catalog.source,
            "run_name": run_label,
            "package_version": __version__,
        },
        file_check="hybrid",
        code_check="record",
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        load_rec = tracker.run(
            "load_catalog",
            _step_load_catalog,
            call_args=(config.catalog.source, enriched_fits),
            call_kwargs={"loader_fn": loader_fn},
            params={"source": config.catalog.source, "la_palma_lat_deg": LA_PALMA_LATITUDE_DEG},
            inputs=load_inputs,
            outputs={"enriched_fits": enriched_fits},
            version="1",
        )
        step_statuses["load_catalog"], step_reasons["load_catalog"] = (
            load_rec.status,
            load_rec.reason,
        )

        select_rec = tracker.run(
            "select_candidates",
            _step_select_candidates,
            call_args=(enriched_fits, config, sel_outputs),
            params={**config.selection_params(), "sort_by": config.plotting.sed_sort_by},
            inputs={"enriched_fits": enriched_fits},
            outputs=sel_outputs,
            depends_on=["load_catalog"],
            version="1",
        )
        step_statuses["select_candidates"], step_reasons["select_candidates"] = (
            select_rec.status,
            select_rec.reason,
        )

        products: dict[str, Path] = {"enriched_fits": enriched_fits, **sel_outputs}
        plot_rec = None
        if do_plots:
            plot_rec, plot_outputs = _run_plot_step(tracker, config, sel_outputs)
            step_statuses["plot_diagnostics"], step_reasons["plot_diagnostics"] = (
                plot_rec.status,
                plot_rec.reason,
            )
            products.update(plot_outputs)

        summary: dict[str, Any] = {
            "catalog_source": config.catalog.source,
            "run_name": run_label,
        }
        if isinstance(select_rec.result, dict):
            summary.update(select_rec.result)
        elif isinstance(load_rec.result, dict):
            summary.update(load_rec.result)
        if plot_rec is not None and isinstance(plot_rec.result, dict):
            summary["n_plots"] = plot_rec.result.get("n_plots")

        tracker.finish(products=products, summary=summary, prune_unseen_steps=False)

    return CatalogPipelineResult(
        run_dir=run_dir,
        manifest_path=manifest_path,
        dry_run=dry_run,
        step_statuses=step_statuses,
        step_reasons=step_reasons,
        products=products,
        summary=summary,
    )


def run_catalog_plots(
    config: CatalogWorkflowConfig, *, dry_run: bool = False, force: bool = False
) -> CatalogPipelineResult:
    """Re-run only the decoupled ``plot_diagnostics`` step from a completed run manifest."""
    config.validate()
    from trackyou import Manifest, Tracker

    run_dir = config.run_dir
    manifest_path = config.manifest_path
    workspace_dir = config.workspace_dir
    run_label = config.catalog.run_name.strip() or config.catalog.source
    upstream = Manifest.load(manifest_path, workspace=workspace_dir, require_ready=True)
    if "select_candidates" not in upstream.steps:
        raise RuntimeError(
            f"Manifest {manifest_path} has no completed 'select_candidates' step. "
            "Run 'fermi-dm-lst catalog run' first."
        )

    sel_outputs = {
        "selection_fits": run_dir / "selection_full.fits",
        "cutflow_json": run_dir / "cutflow.json",
    }

    with Tracker(
        manifest_path,
        name=f"catalog:{run_label}",
        workspace=workspace_dir,
        metadata={
            "stage": "catalog",
            "catalog_source": config.catalog.source,
            "run_name": run_label,
            "package_version": __version__,
        },
        file_check="hybrid",
        code_check="record",
        lock=not dry_run,
        dry_run=dry_run,
        force=force,
    ) as tracker:
        plot_rec, plot_outputs = _run_plot_step(tracker, config, sel_outputs)
        merged_products = {k: upstream.resolve_path(v) for k, v in upstream.products.items()}
        merged_products.update(plot_outputs)
        merged_summary = dict(upstream.summary)
        if isinstance(plot_rec.result, dict):
            merged_summary["n_plots"] = plot_rec.result.get("n_plots")
        tracker.finish(products=merged_products, summary=merged_summary, prune_unseen_steps=False)

    return CatalogPipelineResult(
        run_dir=run_dir,
        manifest_path=manifest_path,
        dry_run=dry_run,
        step_statuses={"plot_diagnostics": plot_rec.status},
        step_reasons={"plot_diagnostics": plot_rec.reason},
        products=plot_outputs,
        summary=merged_summary,
    )
