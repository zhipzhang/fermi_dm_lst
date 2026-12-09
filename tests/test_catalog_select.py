"""Tests for catalog enrichment, cut-flow screening, source inspection, and target export."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

from fermi_dm_lst.catalog.config import (
    AssociationCutConfig,
    CatalogWorkflowConfig,
    ClassBCutConfig,
    SignificanceCutConfig,
    SpatialCutConfig,
    VariabilityCutConfig,
)
from fermi_dm_lst.catalog.export import render_stage1_targets_toml
from fermi_dm_lst.catalog.loader import compute_plec4_ecut_gev, enrich_catalog_table
from fermi_dm_lst.catalog.select import (
    compute_variability_threshold,
    inspect_source,
    select_candidates,
)
from fermi_dm_lst.config import load_config


def make_synthetic_catalog_table(*, n_flux_bins: int = 16) -> Table:
    """Build a realistic synthetic FL16Y-like Astropy Table with bytes columns."""
    rows = [
        # 0: Clean Class A (hard, low curvature)
        dict(
            Source_Name=b"FL16Y J2219.3+3227 ",
            RAJ2000=334.836,
            DEJ2000=32.465,
            GLON=89.5,
            GLAT=-20.5,
            Extended_Source_Name=b"   ",
            Flags=0,
            CLASS1=b"   ",
            CLASS2=b"   ",
            ASSOC1=b"   ",
            ASSOC2=b"   ",
            ASSOC_4FGL=b"4FGL J2219.4+3229",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"   ",
            Variability_Index=12.5,
            Signif_Avg=8.2,
            Flux1000=4.5e-10,
            Energy_Flux100=3.1e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.82,
            Unc_PL_Index=0.11,
            Pivot_Energy=3000.0,
            PLEC_IndexS=1.82,
            PLEC_ExpfactorS=0.05,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=1.1,
            LP_SigCurv=0.9,
            PLEC_EPeak=np.nan,
        ),
        # 1: Clean Class B (curv >= 2, EPeak = 18 GeV, Ec > 10 GeV)
        dict(
            Source_Name=b"FL16Y J1105.5-0626",
            RAJ2000=166.381,
            DEJ2000=-6.439,
            GLON=260.2,
            GLAT=47.5,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"4FGL J1105.3-0626",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=15.0,
            Signif_Avg=9.4,
            Flux1000=6.2e-10,
            Energy_Flux100=5.0e-12,
            SpectrumType=b"PLSuperExpCutoff4",
            PL_Index=1.90,
            Unc_PL_Index=0.09,
            Pivot_Energy=4000.0,
            PLEC_IndexS=1.55,
            PLEC_ExpfactorS=0.18,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=3.2,
            LP_SigCurv=2.8,
            PLEC_EPeak=18000.0,
        ),
        # 2: Low Galactic latitude -> rejected
        dict(
            Source_Name=b"FL16Y J1800.0-2200",
            RAJ2000=270.0,
            DEJ2000=-22.0,
            GLON=8.0,
            GLAT=1.5,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=10.0,
            Signif_Avg=12.0,
            Flux1000=1e-9,
            Energy_Flux100=8e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.7,
            Unc_PL_Index=0.08,
            Pivot_Energy=2500.0,
            PLEC_IndexS=1.7,
            PLEC_ExpfactorS=0.02,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=0.4,
            LP_SigCurv=0.4,
            PLEC_EPeak=np.nan,
        ),
        # 3: Extended source -> rejected
        dict(
            Source_Name=b"FL16Y J0100.0+4000",
            RAJ2000=15.0,
            DEJ2000=40.0,
            GLON=125.0,
            GLAT=-22.0,
            Extended_Source_Name=b"EXT_SRC_1",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=11.0,
            Signif_Avg=10.0,
            Flux1000=7e-10,
            Energy_Flux100=5e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.8,
            Unc_PL_Index=0.1,
            Pivot_Energy=2000.0,
            PLEC_IndexS=1.8,
            PLEC_ExpfactorS=0.05,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=0.8,
            LP_SigCurv=0.8,
            PLEC_EPeak=np.nan,
        ),
        # 4: Flagged source (Flags = 4, bit 3) -> rejected by zero mode
        dict(
            Source_Name=b"FL16Y J0200.0+3000",
            RAJ2000=30.0,
            DEJ2000=30.0,
            GLON=142.0,
            GLAT=-30.0,
            Extended_Source_Name=b"",
            Flags=4,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=12.0,
            Signif_Avg=7.0,
            Flux1000=3e-10,
            Energy_Flux100=2e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.75,
            Unc_PL_Index=0.1,
            Pivot_Energy=2500.0,
            PLEC_IndexS=1.75,
            PLEC_ExpfactorS=0.04,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=0.9,
            LP_SigCurv=0.7,
            PLEC_EPeak=np.nan,
        ),
        # 5: Associated blazar -> rejected
        dict(
            Source_Name=b"FL16Y J0300.0+2500",
            RAJ2000=45.0,
            DEJ2000=25.0,
            GLON=156.0,
            GLAT=-29.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"bll",
            CLASS2=b"",
            ASSOC1=b"TXS 0300+250",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=15.0,
            Signif_Avg=25.0,
            Flux1000=2e-9,
            Energy_Flux100=1.2e-11,
            SpectrumType=b"PowerLaw",
            PL_Index=1.85,
            Unc_PL_Index=0.04,
            Pivot_Energy=3000.0,
            PLEC_IndexS=1.85,
            PLEC_ExpfactorS=0.02,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=0.5,
            LP_SigCurv=0.5,
            PLEC_EPeak=np.nan,
        ),
        # 6: UNK source -> rejected unless allow_unk_class=True
        dict(
            Source_Name=b"FL16Y J0400.0+2000",
            RAJ2000=60.0,
            DEJ2000=20.0,
            GLON=173.0,
            GLAT=-24.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"unk",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=14.0,
            Signif_Avg=6.5,
            Flux1000=3.5e-10,
            Energy_Flux100=2.5e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.88,
            Unc_PL_Index=0.12,
            Pivot_Energy=2800.0,
            PLEC_IndexS=1.88,
            PLEC_ExpfactorS=0.03,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=1.0,
            LP_SigCurv=0.8,
            PLEC_EPeak=np.nan,
        ),
        # 7: Variable source -> rejected at steady
        dict(
            Source_Name=b"FL16Y J1547.1-0441",
            RAJ2000=236.786,
            DEJ2000=-4.698,
            GLON=2.4,
            GLAT=37.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"4FGL J1547.0-0442",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=62.0,
            Signif_Avg=9.0,
            Flux1000=5e-10,
            Energy_Flux100=4e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.9,
            Unc_PL_Index=0.1,
            Pivot_Energy=2500.0,
            PLEC_IndexS=1.9,
            PLEC_ExpfactorS=0.05,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=1.2,
            LP_SigCurv=1.1,
            PLEC_EPeak=np.nan,
        ),
        # 8: Faint source (Signif_Avg <= 4) -> rejected at signif_avg
        dict(
            Source_Name=b"FL16Y J0500.0-0500",
            RAJ2000=75.0,
            DEJ2000=-5.0,
            GLON=231.0,
            GLAT=-36.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=10.0,
            Signif_Avg=3.7,
            Flux1000=1.2e-10,
            Energy_Flux100=1e-12,
            SpectrumType=b"PowerLaw",
            PL_Index=1.8,
            Unc_PL_Index=0.2,
            Pivot_Energy=2000.0,
            PLEC_IndexS=1.8,
            PLEC_ExpfactorS=0.03,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=0.7,
            LP_SigCurv=0.6,
            PLEC_EPeak=np.nan,
        ),
        # 9: GeV pulsar-like unid (curv >= 2, EPeak = 2.5 GeV < 10 GeV -> unclassified)
        dict(
            Source_Name=b"FL16Y J0600.0-1000",
            RAJ2000=90.0,
            DEJ2000=-10.0,
            GLON=246.0,
            GLAT=-26.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=13.0,
            Signif_Avg=11.0,
            Flux1000=8e-10,
            Energy_Flux100=6e-12,
            SpectrumType=b"PLSuperExpCutoff4",
            PL_Index=2.1,
            Unc_PL_Index=0.07,
            Pivot_Energy=1500.0,
            PLEC_IndexS=1.8,
            PLEC_ExpfactorS=0.55,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=4.8,
            LP_SigCurv=4.2,
            PLEC_EPeak=2500.0,
        ),
        # 10: Upward curvature (ExpfactorS < 0) -> excluded when require_positive_expfactor=True
        dict(
            Source_Name=b"FL16Y J0700.0+5000",
            RAJ2000=105.0,
            DEJ2000=50.0,
            GLON=167.0,
            GLAT=22.0,
            Extended_Source_Name=b"",
            Flags=0,
            CLASS1=b"",
            CLASS2=b"",
            ASSOC1=b"",
            ASSOC2=b"",
            ASSOC_4FGL=b"",
            TEVCAT_FLAG=b"N",
            ASSOC_TEV=b"",
            Variability_Index=14.0,
            Signif_Avg=7.5,
            Flux1000=3e-10,
            Energy_Flux100=2.2e-12,
            SpectrumType=b"PLSuperExpCutoff4",
            PL_Index=2.05,
            Unc_PL_Index=0.1,
            Pivot_Energy=3000.0,
            PLEC_IndexS=1.9,
            PLEC_ExpfactorS=-0.12,
            PLEC_Exp_Index=2.0 / 3.0,
            PLEC_SigCurv=2.6,
            LP_SigCurv=2.1,
            PLEC_EPeak=25000.0,
        ),
    ]

    n = len(rows)
    cols: dict[str, object] = {}
    for key in rows[0]:
        vals = [r[key] for r in rows]
        if isinstance(vals[0], bytes):
            cols[key] = np.array(vals, dtype="S24")
        else:
            cols[key] = np.array(vals)

    cols["Unc_PLEC_EPeak"] = np.full(n, 3000.0, dtype=float)
    cols["ASSOC_PROB_BAY"] = np.zeros(n, dtype=float)
    cols["ASSOC_PROB_LR"] = np.zeros(n, dtype=float)
    # Multi-band SED & Flux_History arrays
    cols["Flux_History"] = np.full((n, n_flux_bins), 1e-9, dtype=float)
    cols["Flux_Band"] = np.tile(
        np.array([1e-10, 8e-11, 5e-11, 3e-11, 1e-11, 4e-12, 1.5e-12, 4e-13]), (n, 1)
    )
    unc = np.zeros((n, 8, 2), dtype=float)
    unc[:, :, 0] = -0.25 * cols["Flux_Band"]
    unc[:, :, 1] = 0.25 * cols["Flux_Band"]
    unc[:, 0, 0] = np.nan  # lowest band upper limit
    cols["Unc_Flux_Band"] = unc
    cols["nuFnu_Band"] = np.tile(
        np.array([1e-13, 2e-13, 3e-13, 5e-13, 6e-13, 7e-13, 5e-13, 2e-13]), (n, 1)
    )
    cols["Sqrt_TS_Band"] = np.tile(np.array([0.5, 2.5, 4.0, 5.5, 6.0, 4.5, 3.0, 1.5]), (n, 1))
    return Table(cols)


def test_plec4_ecut_formula() -> None:
    e0 = np.array([3000.0])  # MeV
    d = np.array([0.2])
    b = np.array([2.0 / 3.0])

    ecut, valid = compute_plec4_ecut_gev(e0, d, b)
    expected_ecut = 3.0 * ((b[0] ** 2) / d[0]) ** (1.0 / b[0])
    assert bool(valid[0]) is True
    assert math.isclose(float(ecut[0]), expected_ecut, rel_tol=1e-9)


def test_auto_chi2_variability_threshold_adapts_to_catalog_bins() -> None:
    cfg = VariabilityCutConfig(mode="auto_chi2", confidence_level=0.99)
    thr_dr4 = compute_variability_threshold(cfg, n_flux_history_bins=14)
    thr_fl16y = compute_variability_threshold(cfg, n_flux_history_bins=16)
    assert math.isclose(thr_dr4, 27.6882, abs_tol=1e-3)
    assert math.isclose(thr_fl16y, 30.5779, abs_tol=1e-3)


def test_select_candidates_cutflow_and_classification() -> None:
    raw = make_synthetic_catalog_table(n_flux_bins=16)
    loaded = enrich_catalog_table(raw, catalog_name="FL16Y")
    cfg = CatalogWorkflowConfig()
    res = select_candidates(loaded.table, cfg)

    assert res.n_total == 11
    assert res.n_preselected == 4  # Class A, Class B, PSR-like, Upward-curv
    assert res.n_class_a == 1
    assert res.n_class_b == 1
    assert res.n_unclassified == 2

    names = list(res.table["Source_Name"])
    classes = list(res.table["dm_class"])
    cls_map = dict(zip(names, classes, strict=True))
    assert cls_map["FL16Y J2219.3+3227"] == "A"
    assert cls_map["FL16Y J1105.5-0626"] == "B"
    assert cls_map["FL16Y J0600.0-1000"] == "none"
    assert cls_map["FL16Y J0700.0+5000"] == "none"

    # Switching to allow_unk_class=True brings FL16Y J0400.0+2000 into Class A
    cfg_unk = replace(cfg, association=AssociationCutConfig(allow_unk_class=True))
    res_unk = select_candidates(loaded.table, cfg_unk)
    assert res_unk.n_class_a == 2

    # Switching flags_mode to exclude_bits=[1] allows Flags=4 (bit 3) into Class A
    cfg_bits = replace(
        cfg, spatial=SpatialCutConfig(flags_mode="exclude_bits", exclude_flag_bits=(1,))
    )
    res_bits = select_candidates(loaded.table, cfg_bits)
    assert res_bits.n_class_a == 2

    # Switching Class B cutoff_metric to "ecut" still selects J1105.5-0626 (Ec ~ 15.5 GeV > 10 GeV)
    cfg_ecut = replace(cfg, class_b=ClassBCutConfig(cutoff_metric="ecut"))
    res_ecut = select_candidates(loaded.table, cfg_ecut)
    assert res_ecut.n_class_b == 1

    # CLASS2 non-empty (e.g. "agn") must reject a source even when CLASS1/ASSOC1/ASSOC2 are empty
    table_c2 = loaded.table.copy()
    c2_vals = [""] * len(table_c2)
    c2_vals[0] = "agn"
    table_c2["CLASS2"] = np.array(c2_vals, dtype="U8")
    res_c2 = select_candidates(table_c2, cfg)
    assert res_c2.n_class_a == 0

    # Sub-threshold ASSOC_PROB_LR > max_assoc_prob (0.2) rejects candidate
    table_prob = loaded.table.copy()
    table_prob["ASSOC_PROB_LR"][0] = 0.796
    assert select_candidates(table_prob, cfg).n_class_a == 0
    cfg_noprob = replace(cfg, association=AssociationCutConfig(max_assoc_prob=1.0))
    assert select_candidates(table_prob, cfg_noprob).n_class_a == 1

    # La Palma zenith angle cut rejects far-southern source (Dec = -50 -> z_min = 78.8 deg > 45 deg)
    table_south = loaded.table.copy()
    table_south["la_palma_zmin_deg"][0] = 78.8
    assert select_candidates(table_south, cfg).n_class_a == 0
    cfg_noz = replace(cfg, spatial=SpatialCutConfig(enable_zmin_cut=False))
    assert select_candidates(table_south, cfg_noz).n_class_a == 1

    # Cut-flow ordering: la_palma_zmin must come AFTER signif_avg (and he_signif when enabled)
    keys_default = [s.key for s in res.cutflow]
    assert keys_default.index("la_palma_zmin") > keys_default.index("signif_avg")

    # High-energy significance cut (>= 10 GeV from Sqrt_TS_Band[:, 5:] = [4.5, 3.0, 1.5])
    # sqrt(4.5^2 + 3.0^2 + 1.5^2) = sqrt(31.5) ~= 5.612; max_band = 4.5
    cfg_he_pass = replace(
        cfg, significance=SignificanceCutConfig(he_energy_min_gev=10.0, min_he_signif=5.0)
    )
    res_he = select_candidates(loaded.table, cfg_he_pass)
    keys_he = [s.key for s in res_he.cutflow]
    assert keys_he.index("he_signif") == keys_he.index("signif_avg") + 1
    assert keys_he.index("la_palma_zmin") > keys_he.index("he_signif")
    assert res_he.n_class_a == 1

    cfg_he_fail = replace(
        cfg,
        significance=SignificanceCutConfig(
            he_energy_min_gev=10.0, he_metric="max_band", min_he_signif=5.0
        ),
    )
    assert select_candidates(loaded.table, cfg_he_fail).n_class_a == 0

    # epeak_upper_sigma recovers borderline Class B candidate (EPeak = 9.0 +/- 3.0 GeV)
    table_ep = loaded.table.copy()
    table_ep["plec_epeak_gev"][1] = 9.0
    table_ep["unc_plec_epeak_gev"][1] = 3.0
    assert select_candidates(table_ep, cfg).n_class_b == 0
    cfg_ep_tol = replace(cfg, class_b=ClassBCutConfig(epeak_upper_sigma=1.0))
    assert select_candidates(table_ep, cfg_ep_tol).n_class_b == 1
    cfg_ep_tight = replace(cfg, class_b=ClassBCutConfig(epeak_upper_sigma=0.2))
    assert select_candidates(table_ep, cfg_ep_tight).n_class_b == 0


def test_inspect_source_reports_exact_failures() -> None:
    loaded = enrich_catalog_table(make_synthetic_catalog_table(), catalog_name="FL16Y")
    cfg = CatalogWorkflowConfig()
    res = select_candidates(loaded.table, cfg)

    rep_a = inspect_source(res.table, "FL16Y J2219.3+3227", cfg)
    assert rep_a["dm_class"] == "A"
    assert rep_a["pass_base"] is True

    rep_var = inspect_source(res.table, "4FGL J1547.0-0442", cfg)  # Matched via ASSOC_4FGL
    assert rep_var["matched_column"] == "ASSOC_4FGL"
    assert rep_var["pass_base"] is False
    checks = {c["key"]: c["passed"] for c in rep_var["checks"]}
    assert checks["steady"] is False
    assert checks["unidentified"] is True

    with pytest.raises(KeyError):
        inspect_source(res.table, "FL16Y J9999.9+9999", cfg)


def test_render_stage1_targets_toml_validates_with_stage1_loader(tmp_path: Path) -> None:
    loaded = enrich_catalog_table(make_synthetic_catalog_table(), catalog_name="FL16Y")
    cfg = CatalogWorkflowConfig()
    res = select_candidates(loaded.table, cfg)

    snippet = render_stage1_targets_toml(res.table, classes=("A", "B"), catalog_name="FL16Y")
    assert "FL16Y_J2219.3+3227" in snippet
    assert "FL16Y_J1105.5-0626" in snippet

    # Combine with minimal Stage 1 header and validate via Stage 1 load_config()
    stage1_toml = (
        "[paths]\n"
        'weekly_dir = "/tmp/weekly"\n'
        'weekly_glob = "lat_*.fits"\n'
        'spacecraft_file = "/tmp/sc.fits"\n'
        'output_dir = "/tmp/out"\n'
        '[time]\ntmin = "auto"\ntmax = "auto"\nchunk_days = 182.625\n'
        '[fermi]\nirfs = "P8R3_SOURCE_V3"\nevclass = 128\nevtype = 3\n'
        "emin_mev = 100.0\nemax_mev = 1000000.0\nzmax_deg = 90.0\n"
        'gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"\nroicut = false\n'
        "[extract]\nroi_width_deg = 10.0\ncone_margin_deg = 2.0\n"
        "[ltcube]\ndcostheta = 0.025\nbinsz_deg = 1.0\nphibins = 0\n"
        "[runtime]\nn_workers = 1\nchatter = 2\noverwrite = false\n\n" + snippet
    )
    cfg_file = tmp_path / "stage1_generated.toml"
    cfg_file.write_text(stage1_toml, encoding="utf-8")
    stage1 = load_config(cfg_file)
    assert len(stage1.targets) == 2
    assert {t.id for t in stage1.targets} == {"FL16Y_J2219.3+3227", "FL16Y_J1105.5-0626"}
