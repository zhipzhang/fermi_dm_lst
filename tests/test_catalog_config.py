"""Tests for Stage 0 catalog screening configuration loading and validation."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from fermi_dm_lst.catalog.config import (
    CatalogWorkflowConfig,
    ClassACutConfig,
    ClassBCutConfig,
    SpatialCutConfig,
    apply_catalog_cli_overrides,
    load_catalog_config,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_load_example_and_active_catalog_configs() -> None:
    for rel in ("configs/catalog.example.toml", "configs/catalog.toml"):
        cfg = load_catalog_config(REPO_ROOT / rel)
        assert cfg.catalog.source == "FL16Y"
        assert cfg.spatial.min_abs_glat_deg == 10.0
        assert cfg.spatial.flags_mode == "zero"
        assert cfg.spatial.enable_zmin_cut is True
        assert cfg.spatial.max_la_palma_zmin_deg == 45.0
        assert cfg.association.max_assoc_prob == 0.2
        assert cfg.significance.min_signif_avg == 4.0
        assert cfg.class_a.max_pl_index == 2.0
        assert cfg.class_a.max_curvature_sigma == 2.0
        assert cfg.class_b.min_curvature_sigma == 2.0
        assert cfg.class_b.cutoff_metric == "epeak"
        assert cfg.class_b.min_cutoff_energy_gev == 10.0
        assert cfg.plotting.enabled is True


def test_apply_catalog_cli_overrides(tmp_path: Path) -> None:
    cfg = load_catalog_config(REPO_ROOT / "configs/catalog.example.toml")
    updated = apply_catalog_cli_overrides(
        cfg,
        source="4FGL-DR4",
        output_dir=tmp_path / "custom_out",
        run_name="dr4_test",
        no_plot=True,
    )
    assert updated.catalog.source == "4FGL-DR4"
    assert updated.catalog.output_dir == (tmp_path / "custom_out").resolve()
    assert updated.catalog.run_name == "dr4_test"
    assert updated.run_dir == (tmp_path / "custom_out" / "catalog" / "dr4_test").resolve()
    assert updated.plotting.enabled is False


def test_rejects_overlapping_class_a_and_class_b_curvature() -> None:
    cfg = CatalogWorkflowConfig(
        class_a=ClassACutConfig(max_curvature_sigma=2.5),
        class_b=ClassBCutConfig(min_curvature_sigma=2.0),
    )
    with pytest.raises(ValueError, match="overlap"):
        cfg.validate()


def test_rejects_exclude_bits_mode_without_bits() -> None:
    cfg = CatalogWorkflowConfig(
        spatial=SpatialCutConfig(flags_mode="exclude_bits", exclude_flag_bits=())
    )
    with pytest.raises(ValueError, match="exclude_flag_bits"):
        cfg.validate()


def test_rejects_unknown_toml_keys(tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    bad.write_text("[catalog]\nsource = 'FL16Y'\nnot_a_real_key = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown keys"):
        load_catalog_config(bad)


def test_rejects_invalid_cutoff_metric() -> None:
    cfg = replace(CatalogWorkflowConfig(), class_b=ClassBCutConfig(cutoff_metric="bogus"))
    with pytest.raises(ValueError, match="cutoff_metric"):
        cfg.validate()


def test_rejects_negative_epeak_upper_sigma() -> None:
    cfg = replace(CatalogWorkflowConfig(), class_b=ClassBCutConfig(epeak_upper_sigma=-0.5))
    with pytest.raises(ValueError, match="epeak_upper_sigma"):
        cfg.validate()


def test_flat_output_dir_and_custom_manifest_path(tmp_path: Path) -> None:
    cfg_path = tmp_path / "catalog.toml"
    out_dir = tmp_path / "outputs"
    manifest = tmp_path / "manifest.json"
    cfg_path.write_text(
        f'[catalog]\nsource = "FL16Y"\noutput_dir = "{out_dir.as_posix()}"\n'
        f'run_name = ""\nmanifest_path = "{manifest.as_posix()}"\n',
        encoding="utf-8",
    )
    cfg = load_catalog_config(cfg_path)
    assert cfg.run_dir == out_dir.resolve()
    assert cfg.manifest_path == manifest.resolve()
    assert cfg.workspace_dir == tmp_path.resolve()
