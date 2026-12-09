"""Tests for decoupled catalog plotting (including zero-candidate edge case) and CLI."""

from __future__ import annotations

import json
from pathlib import Path

from test_catalog_select import make_synthetic_catalog_table

from fermi_dm_lst.catalog.config import (
    CatalogPlotConfig,
    CatalogSourceConfig,
    CatalogWorkflowConfig,
    SignificanceCutConfig,
)
from fermi_dm_lst.catalog.loader import enrich_catalog_table
from fermi_dm_lst.catalog.pipeline import run_catalog_pipeline
from fermi_dm_lst.catalog.plotting import generate_catalog_plots
from fermi_dm_lst.catalog.select import select_candidates
from fermi_dm_lst.cli import build_parser, main


def test_plotting_handles_zero_candidates_gracefully(tmp_path: Path) -> None:
    loaded = enrich_catalog_table(make_synthetic_catalog_table(), catalog_name="FL16Y")
    cfg = CatalogWorkflowConfig(
        significance=SignificanceCutConfig(min_signif_avg=999.0),
        plotting=CatalogPlotConfig(dpi=72),
    )
    res = select_candidates(loaded.table, cfg)
    assert res.n_class_a == 0
    assert res.n_class_b == 0

    plots = generate_catalog_plots(res.table, res.cutflow_payload(cfg), cfg, tmp_path / "plots")
    assert len(plots) == 5
    for path in plots.values():
        assert path.is_file()
        assert path.stat().st_size > 1000


def test_cli_parser_registers_catalog_subcommands() -> None:
    parser = build_parser()
    args = parser.parse_args(["catalog", "run", "-c", "configs/catalog.toml", "--dry-run"])
    assert args.command == "catalog"
    assert args.catalog_action == "run"
    assert args.dry_run is True


def test_cli_inspect_and_export_targets_end_to_end(tmp_path: Path, capsys) -> None:
    out_dir = tmp_path / "out"
    cfg_path = tmp_path / "catalog.toml"
    cfg_path.write_text(
        f'[catalog]\nsource = "SYNTH_FL16Y"\noutput_dir = "{out_dir.as_posix()}"\n'
        'run_name = "cli_run"\n',
        encoding="utf-8",
    )

    cfg = CatalogWorkflowConfig(
        catalog=CatalogSourceConfig(source="SYNTH_FL16Y", output_dir=out_dir, run_name="cli_run"),
        plotting=CatalogPlotConfig(dpi=72),
    )

    def _loader(src: str):
        return enrich_catalog_table(make_synthetic_catalog_table(), catalog_name=src)

    run_catalog_pipeline(cfg, loader_fn=_loader)

    # CLI inspect --json
    rc = main(
        [
            "catalog",
            "inspect",
            "-c",
            str(cfg_path),
            "--source",
            "FL16Y J2219.3+3227",
            "--json",
        ]
    )
    assert rc == 0
    captured = capsys.readouterr().out
    payload = json.loads(captured)
    assert payload["dm_class"] == "A"

    # CLI export-targets to file
    toml_out = tmp_path / "targets_out.toml"
    rc2 = main(
        [
            "catalog",
            "export-targets",
            "-c",
            str(cfg_path),
            "--class",
            "A",
            "B",
            "-o",
            str(toml_out),
        ]
    )
    assert rc2 == 0
    text = toml_out.read_text(encoding="utf-8")
    assert "FL16Y_J2219.3+3227" in text
    assert "FL16Y_J1105.5-0626" in text
