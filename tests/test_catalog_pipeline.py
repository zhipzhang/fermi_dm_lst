"""``trackyou`` integration contract tests for Stage 0 catalog pipeline."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from test_catalog_select import make_synthetic_catalog_table
from trackyou import Manifest, ManifestNotReadyError

from fermi_dm_lst.catalog.config import (
    CatalogPlotConfig,
    CatalogSourceConfig,
    CatalogWorkflowConfig,
    ClassACutConfig,
)
from fermi_dm_lst.catalog.loader import LoadedCatalog, enrich_catalog_table
from fermi_dm_lst.catalog.pipeline import run_catalog_pipeline, run_catalog_plots


def _make_config(tmp_path: Path, **overrides: object) -> CatalogWorkflowConfig:
    base = CatalogWorkflowConfig(
        catalog=CatalogSourceConfig(
            source="SYNTH_FL16Y",
            output_dir=tmp_path / "outputs",
            run_name="synth_run",
        ),
        plotting=CatalogPlotConfig(dpi=80),
    )
    return replace(base, **overrides) if overrides else base


def _make_counting_loader() -> tuple[list[int], object]:
    calls: list[int] = []

    def _loader(source: str) -> LoadedCatalog:
        calls.append(1)
        return enrich_catalog_table(make_synthetic_catalog_table(), catalog_name=source)

    return calls, _loader


def test_pipeline_fresh_run_and_idempotent_reuse(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls, loader = _make_counting_loader()

    # 1. Fresh run
    res1 = run_catalog_pipeline(cfg, loader_fn=loader)
    assert len(calls) == 1
    assert res1.manifest_path.is_file()
    assert res1.step_statuses == {
        "load_catalog": "completed",
        "select_candidates": "completed",
        "plot_diagnostics": "completed",
    }
    assert res1.summary["n_class_a"] == 1
    assert res1.summary["n_class_b"] == 1

    manifest = Manifest.load(res1.manifest_path, workspace=res1.run_dir, require_ready=True)
    assert manifest.status == "completed"
    assert manifest.verify_outputs() == []
    # Portable relative POSIX paths under run_dir
    for rel_path in manifest.products.values():
        assert not Path(rel_path).is_absolute()

    # 2. Idempotent rerun -> all reused, loader NOT called again
    res2 = run_catalog_pipeline(cfg, loader_fn=loader)
    assert len(calls) == 1
    assert res2.step_statuses == {
        "load_catalog": "reused",
        "select_candidates": "reused",
        "plot_diagnostics": "reused",
    }
    assert res2.summary["n_class_a"] == 1
    assert res2.summary["n_class_b"] == 1


def test_pipeline_granular_invalidation_and_output_deletion(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls, loader = _make_counting_loader()

    run_catalog_pipeline(cfg, loader_fn=loader)
    assert len(calls) == 1

    # Changing only plot dpi reuses load_catalog & select_candidates
    cfg_dpi = replace(cfg, plotting=replace(cfg.plotting, dpi=100))
    res_dpi = run_catalog_pipeline(cfg_dpi, loader_fn=loader)
    assert len(calls) == 1
    assert res_dpi.step_statuses == {
        "load_catalog": "reused",
        "select_candidates": "reused",
        "plot_diagnostics": "completed",
    }

    # Changing a selection param reuses load_catalog, reruns select + plot
    cfg_sel = replace(cfg_dpi, class_a=ClassACutConfig(max_pl_index=2.2))
    res_sel = run_catalog_pipeline(cfg_sel, loader_fn=loader)
    assert len(calls) == 1
    assert res_sel.step_statuses == {
        "load_catalog": "reused",
        "select_candidates": "completed",
        "plot_diagnostics": "completed",
    }

    # Deleting one plot file triggers plot_diagnostics rerun only
    plot_file = cfg_sel.run_dir / "plots" / "01_cutflow.png"
    plot_file.unlink()
    res_del = run_catalog_pipeline(cfg_sel, loader_fn=loader)
    assert res_del.step_statuses == {
        "load_catalog": "reused",
        "select_candidates": "reused",
        "plot_diagnostics": "completed",
    }
    assert plot_file.is_file()


def test_pipeline_dry_run_performs_zero_disk_writes(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    calls, loader = _make_counting_loader()

    # Fresh dry-run: zero writes, loader not called
    dry1 = run_catalog_pipeline(cfg, dry_run=True, loader_fn=loader)
    assert len(calls) == 0
    assert not dry1.run_dir.exists()
    assert not dry1.manifest_path.exists()
    assert dry1.step_statuses == {
        "load_catalog": "dry_run",
        "select_candidates": "dry_run",
        "plot_diagnostics": "dry_run",
    }

    # Real run, then dry-run after selection change -> cascades plan cleanly
    run_catalog_pipeline(cfg, loader_fn=loader)
    before_mtime = cfg.run_dir.joinpath("manifest.json").stat().st_mtime_ns

    cfg_changed = replace(cfg, class_a=ClassACutConfig(max_pl_index=1.95))
    dry2 = run_catalog_pipeline(cfg_changed, dry_run=True, loader_fn=loader)
    assert dry2.step_statuses == {
        "load_catalog": "reused",
        "select_candidates": "dry_run",
        "plot_diagnostics": "dry_run",
    }
    assert cfg.run_dir.joinpath("manifest.json").stat().st_mtime_ns == before_mtime


def test_pipeline_failure_marks_manifest_not_ready_and_recovers(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)

    def _boom(source: str) -> LoadedCatalog:
        raise RuntimeError("simulated catalog load crash")

    with pytest.raises(RuntimeError, match="simulated catalog load crash"):
        run_catalog_pipeline(cfg, loader_fn=_boom)

    manifest_path = cfg.run_dir / "manifest.json"
    assert manifest_path.is_file()
    with pytest.raises(ManifestNotReadyError):
        Manifest.load(manifest_path, workspace=cfg.run_dir, require_ready=True)

    # Recovery run succeeds
    _, loader = _make_counting_loader()
    res = run_catalog_pipeline(cfg, loader_fn=loader)
    assert res.step_statuses["load_catalog"] == "completed"
    manifest = Manifest.load(manifest_path, workspace=cfg.run_dir, require_ready=True)
    assert manifest.status == "completed"


def test_run_catalog_plots_standalone_preserves_upstream_steps(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    _, loader = _make_counting_loader()

    run_catalog_pipeline(cfg, run_plots=False, loader_fn=loader)
    assert not (cfg.run_dir / "plots" / "01_cutflow.png").exists()

    plot_res = run_catalog_plots(cfg)
    assert plot_res.step_statuses == {"plot_diagnostics": "completed"}
    assert (cfg.run_dir / "plots" / "01_cutflow.png").is_file()

    manifest = Manifest.load(
        cfg.run_dir / "manifest.json", workspace=cfg.run_dir, require_ready=True
    )
    assert set(manifest.steps.keys()) == {"load_catalog", "select_candidates", "plot_diagnostics"}


def test_pipeline_flat_outputs_with_top_level_manifest(tmp_path: Path) -> None:
    stage_dir = tmp_path / "_01_catalog"
    out_dir = stage_dir / "outputs"
    manifest_file = stage_dir / "manifest.json"
    cfg = CatalogWorkflowConfig(
        catalog=CatalogSourceConfig(
            source="SYNTH_FL16Y",
            output_dir=out_dir,
            run_name="",
            manifest_path=manifest_file,
        ),
        plotting=CatalogPlotConfig(dpi=72),
    )
    calls, loader = _make_counting_loader()

    res = run_catalog_pipeline(cfg, loader_fn=loader)
    assert res.run_dir == out_dir
    assert res.manifest_path == manifest_file
    assert manifest_file.is_file()
    assert (out_dir / "cutflow.json").is_file()
    assert (out_dir / "plots" / "01_cutflow.png").is_file()

    manifest = Manifest.load(manifest_file, workspace=stage_dir, require_ready=True)
    assert manifest.products["cutflow_json"] == "outputs/cutflow.json"
    assert manifest.products["plot_cutflow"] == "outputs/plots/01_cutflow.png"

    # Idempotent rerun and standalone plot both reuse top-level manifest
    res2 = run_catalog_pipeline(cfg, loader_fn=loader)
    assert len(calls) == 1
    assert all(s == "reused" for s in res2.step_statuses.values())
    plot_res = run_catalog_plots(cfg)
    assert plot_res.step_statuses == {"plot_diagnostics": "reused"}
