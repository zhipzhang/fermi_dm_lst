"""Unit tests for Stage 2 Step 06 (``06_lightcurve``)."""

from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pytest

from fermi_dm_lst.init.manifests import (
    ChunkRecord,
    ExtractManifest,
    FullLtcubeRecord,
    LtcubeManifest,
    to_manifest_path,
    write_extract_manifest,
    write_ltcube_manifest,
)
from fermi_dm_lst.lat import (
    LatWorkflowConfig,
    compute_chi2_var,
    compute_ts_var,
    load_lat_config,
    load_target_state,
    read_target_state,
    run_lightcurve,
    save_target_state,
)
from fermi_dm_lst.lat.steps.lightcurve import LightcurveChunkJob


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")


def _write_test_configs(
    tmp_path: Path,
    *,
    energy_min_mev_list: tuple[float, ...] = (100.0, 1000.0),
    ul_ts_threshold: float = 9.0,
    ul_confidence: float = 0.95,
    systematic_error: float = 0.02,
    n_workers: int = 2,
) -> LatWorkflowConfig:
    output_dir = tmp_path / "outputs"
    sc_file = tmp_path / "sc.fits"
    sc_file.write_text("spacecraft", encoding="utf-8")

    base_cfg = tmp_path / "config.toml"
    base_cfg.write_text(
        f"""
[paths]
weekly_dir = "{tmp_path / "weekly"}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{sc_file}"
output_dir = "{output_dir}"
copy_spacecraft = true

[fermi]
irfs = "P8R3_SOURCE_V3"
evclass = 128
evtype = 3
emin_mev = 100.0
emax_mev = 1000000.0
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
roicut = false

[[targets]]
id = "T1"
fl16y_name = "FL16Y J0000.0+0000"
fgl4_name = "4FGL J0000.1+0001"
ra_deg = 10.0
dec_deg = 20.0
la_palma_zmin_deg = 10.0
role = "primary_clean"
""",
        encoding="utf-8",
    )

    emin_toml = ", ".join(str(val) for val in energy_min_mev_list)
    lat_cfg = tmp_path / "lat.toml"
    lat_cfg.write_text(
        f"""
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"
n_workers = {n_workers}

[lat.lightcurve]
energy_min_mev_list = [{emin_toml}]
ul_ts_threshold = {ul_ts_threshold}
ul_confidence = {ul_confidence}
systematic_error = {systematic_error}
""",
        encoding="utf-8",
    )
    return load_lat_config(lat_cfg)


def _populate_stage1_outputs(
    output_dir: Path,
    sc_file: Path,
    *,
    chunk_statuses: tuple[str, ...] = ("completed", "completed", "completed"),
) -> list[Path]:
    target_dir = output_dir / "init" / "targets" / "T1"
    target_dir.mkdir(parents=True, exist_ok=True)
    evfile = target_dir / "T1_ev_gti.fits"
    evfile.write_text("events", encoding="utf-8")
    write_extract_manifest(
        target_dir / "extract_manifest.json",
        ExtractManifest(
            target={"id": "T1"},
            time_range={"tstart_met": 1000.0, "tend_met": 4000.0},
            params={},
            inputs={"spacecraft_path": to_manifest_path(sc_file, output_dir)},
            outputs={"evfile_path": to_manifest_path(evfile, output_dir), "n_events": 120},
            status="completed",
        ),
    )

    ltcube_dir = output_dir / "init" / "ltcube"
    ltcube_dir.mkdir(parents=True, exist_ok=True)
    full_lt = ltcube_dir / "ltcube_full.fits"
    full_lt.write_text("full-ltcube", encoding="utf-8")

    chunk_paths: list[Path] = []
    chunk_records: list[ChunkRecord] = []
    for idx, status in enumerate(chunk_statuses):
        chunk_id = f"c{idx:03d}"
        chunk_lt = ltcube_dir / f"ltcube_{chunk_id}.fits"
        chunk_lt.write_text(f"ltcube-{chunk_id}", encoding="utf-8")
        chunk_paths.append(chunk_lt)
        chunk_records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                index=idx,
                path=to_manifest_path(chunk_lt, output_dir),
                tstart_met=1000.0 + idx * 1000.0,
                tend_met=2000.0 + idx * 1000.0,
                tstart_utc=f"2001-01-01T00:0{idx}:00Z",
                tend_utc=f"2001-01-01T00:0{idx + 1}:00Z",
                is_full_window=False,
                status=status,
                params={},
            )
        )

    write_ltcube_manifest(
        ltcube_dir / "ltcube_manifest.json",
        LtcubeManifest(
            inputs={},
            params={},
            time_range={"tstart_met": 1000.0, "tend_met": 4000.0},
            full_ltcube=FullLtcubeRecord(
                path=to_manifest_path(full_lt, output_dir),
                status="completed",
                n_chunks=len(chunk_records),
            ),
            chunks=chunk_records,
        ),
    )
    return chunk_paths


def _seed_prior_steps_state(config: LatWorkflowConfig) -> None:
    target = config.base.targets[0]
    state = load_target_state(config.base.paths.output_dir, target, target.fl16y_name)
    state.localization = {
        "primary": {"ra": 10.05, "dec": 20.04, "fit_success": True, "fit_inbounds": True}
    }
    state.morphology = {"is_extended": False, "spatial_model": "PointSource", "spatial_width": None}
    state.spectrum = {
        "source_summary": {
            "name": target.fl16y_name,
            "spectrum_type": "LogParabola",
            "spectral_pars": {
                "norm": {"value": 1.5e-12, "scale": 1.0, "min": 1e-5, "max": 1e3, "free": True},
                "alpha": {"value": 2.05, "scale": 1.0, "min": -5.0, "max": 5.0, "free": True},
                "beta": {"value": 0.12, "scale": 1.0, "min": -2.0, "max": 5.0, "free": True},
                "Eb": {"value": 1000.0, "scale": 1.0, "free": False},
            },
        }
    }
    state.record_step("04_spectrum", "completed")
    save_target_state(config.base.paths.output_dir, state)


class _FakeROI:
    def __init__(self, sources: list[dict[str, Any]]) -> None:
        self.sources = sources

    def get_source_by_name(self, name: str) -> dict[str, Any]:
        for source in self.sources:
            if source["name"] == name:
                return source
        raise KeyError(name)


def _install_fake_gtanalysis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    chunk_behaviors: dict[str, dict[str, Any]] | None = None,
    include_profile_norm: bool = True,
) -> list[Any]:
    instances: list[Any] = []
    behaviors = chunk_behaviors or {}

    class _FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.yaml_text = self.yaml_path.read_text(encoding="utf-8")
            self.chunk_id = self.yaml_path.parent.name
            self.logging = logging
            self.behavior = dict(behaviors.get(self.chunk_id, {}))
            self.call_order: list[str] = []
            self.setup_calls: list[dict[str, Any]] = []
            self.morphology_calls: list[dict[str, Any]] = []
            self.spectrum_calls: list[dict[str, Any]] = []
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.fit_calls: list[dict[str, Any]] = []
            self.profile_norm_calls: list[str] = []
            self._free_norm_phase = False

            canonical_name = str(self.behavior.get("canonical_name", "FL16Y J0000.0+0000"))
            self.roi = _FakeROI(
                [
                    {
                        "name": canonical_name,
                        "ra": 10.0,
                        "dec": 20.0,
                        "SpatialModel": "PointSource",
                        "SpatialWidth": None,
                        "SpectrumType": "PowerLaw",
                        "spectral_pars": {"norm": {"value": 1.0e-12, "scale": 1.0}},
                        "ts": self.behavior.get("ts", 25.0),
                        "npred": self.behavior.get("npred", 15.0),
                        "flux": self.behavior.get("flux_const", 1.0e-9),
                        "flux_err": self.behavior.get("flux_err", 2.0e-10),
                        "eflux": self.behavior.get("eflux_const", 2.0e-6),
                        "eflux_err": self.behavior.get("eflux_err", 4.0e-7),
                        "flux_ul95": self.behavior.get("flux_ul95", 1.8e-9),
                        "eflux_ul95": self.behavior.get("eflux_ul95", 3.6e-6),
                        **(
                            {
                                "dloglike_scan": self.behavior["dloglike_scan"],
                                "flux_scan": self.behavior["flux_scan"],
                                "eflux_scan": self.behavior["eflux_scan"],
                            }
                            if "dloglike_scan" in self.behavior
                            else {}
                        ),
                    },
                    {"name": "galdiff"},
                    {"name": "isodiff"},
                ]
            )
            instances.append(self)

        def setup(self, *, overwrite: bool = False) -> None:
            self.call_order.append("setup")
            self.setup_calls.append({"overwrite": overwrite})

        def set_source_morphology(
            self,
            name: str,
            *,
            spatial_model: str,
            spatial_pars: dict[str, Any],
            update_source: bool = True,
        ) -> None:
            self.morphology_calls.append(
                {"name": name, "spatial_model": spatial_model, "spatial_pars": dict(spatial_pars)}
            )
            src = self.roi.get_source_by_name(name)
            src["ra"] = float(spatial_pars["ra"])
            src["dec"] = float(spatial_pars["dec"])
            src["SpatialModel"] = spatial_model

        def set_source_spectrum(
            self,
            name: str,
            *,
            spectrum_type: str,
            spectrum_pars: dict[str, Any],
            update_source: bool = True,
        ) -> None:
            self.spectrum_calls.append({"name": name, "spectrum_type": spectrum_type})
            src = self.roi.get_source_by_name(name)
            src["SpectrumType"] = spectrum_type
            src["spectral_pars"] = dict(spectrum_pars)

        def free_sources(self, **kwargs: Any) -> None:
            self.free_sources_calls.append(kwargs)

        def free_source(
            self, name: str, *, free: bool = True, pars: list[str] | None = None
        ) -> None:
            self.free_source_calls.append({"name": name, "free": free, "pars": pars})
            self._free_norm_phase = bool(free)

        def fit(self, **kwargs: Any) -> dict[str, Any]:
            self.fit_calls.append(kwargs)
            if not self._free_norm_phase:
                if self.behavior.get("fail_const"):
                    raise RuntimeError(f"null fit crash in {self.chunk_id}")
                return {
                    "fit_success": True,
                    "fit_status": 0,
                    "fit_quality": 3,
                    "loglike": np.float64(self.behavior.get("loglike_const", -100.0)),
                }
            if self.behavior.get("fail_free"):
                raise RuntimeError(f"free fit crash in {self.chunk_id}")
            src = self.roi.sources[0]
            src["flux"] = self.behavior.get("flux", 1.2e-9)
            src["flux_err"] = self.behavior.get("flux_err", 2.0e-10)
            src["eflux"] = self.behavior.get("eflux", 2.4e-6)
            src["eflux_err"] = self.behavior.get("eflux_err", 4.0e-7)
            return {
                "fit_success": True,
                "fit_status": 0,
                "fit_quality": 3,
                "loglike": np.float64(self.behavior.get("loglike", -98.5)),
            }

        if include_profile_norm:

            def profile_norm(self, name: str) -> dict[str, Any]:
                self.profile_norm_calls.append(name)
                if self.behavior.get("profile_error"):
                    raise RuntimeError("profile_norm failed")
                return {
                    "dloglike": np.array([0.0, -1.0, -3.0, -6.0]),
                    "flux": np.array([1.0e-9, 1.5e-9, 2.5e-9, 4.0e-9]),
                    "eflux": np.array([2.0e-6, 3.0e-6, 5.0e-6, 8.0e-6]),
                }

    fake_fermipy = types.ModuleType("fermipy")
    fake_gtanalysis = types.ModuleType("fermipy.gtanalysis")
    fake_utils = types.ModuleType("fermipy.utils")
    fake_gtanalysis.GTAnalysis = _FakeGTAnalysis  # type: ignore[attr-defined]

    def _fake_get_parameter_limits(
        xval: Any, loglike: Any, *, cl_limit: float = 0.95, **kwargs: Any
    ) -> dict[str, float]:
        xs = [float(v) for v in xval]
        lls = [float(v) for v in loglike]
        z_score = float(NormalDist().inv_cdf(cl_limit))
        dlnl = 0.5 * z_score**2
        peak = max(lls)
        for prev_x, prev_ll, cur_x, cur_ll in zip(xs[:-1], lls[:-1], xs[1:], lls[1:], strict=True):
            prev_drop, cur_drop = peak - prev_ll, peak - cur_ll
            if cur_drop >= dlnl:
                frac = (dlnl - prev_drop) / (cur_drop - prev_drop)
                return {"ul": prev_x + frac * (cur_x - prev_x)}
        return {"ul": float("nan")}

    fake_utils.get_parameter_limits = _fake_get_parameter_limits  # type: ignore[attr-defined]
    fake_fermipy.gtanalysis = fake_gtanalysis  # type: ignore[attr-defined]
    fake_fermipy.utils = fake_utils  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_gtanalysis)
    monkeypatch.setitem(sys.modules, "fermipy.utils", fake_utils)
    return instances


def test_compute_ts_var_exact_signed_formula_damping_and_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Exact signed formula: 2 * ((1.5) + (2.5) + (-0.2)) = 7.6 (no per-bin clipping!).
    res = compute_ts_var(
        [-98.5, -97.5, -100.2],
        [-100.0, -100.0, -100.0],
        [1.0e-9, 1.0e-9, 1.0e-9],
        1.0e-9,
        systematic_error=0.0,
    )
    assert res["ts_var"] == pytest.approx(7.6)
    assert res["dof"] == 2
    assert res["n_valid"] == 3
    assert res["p_value"] == pytest.approx(math.exp(-7.6 / 2.0))
    assert res["significance_sigma"] > 1.5

    # Slightly negative numerical noise maps cleanly to p_value=1.0, sigma=0.0.
    neg = compute_ts_var(
        [-100.05, -100.1], [-100.0, -100.0], [1e-9, 1e-9], 1e-9, systematic_error=0.0
    )
    assert neg["ts_var"] == pytest.approx(-0.3)
    assert neg["p_value"] == 1.0
    assert neg["significance_sigma"] == 0.0

    # Systematic damping matches fermipy/lightcurve.py:257:
    # - missing or zero flux_err gives factor=0 when systematic_error > 0 and flux_const != 0
    # - negative flux_const still damps because flux_const is squared.
    flux_const = 1.0e-8
    err0 = 2.0e-10
    factor0 = err0**2 / (err0**2 + (0.05 * flux_const) ** 2)
    damped = compute_ts_var(
        [-95.0, -99.0, -98.0],
        [-100.0, -100.0, -100.0],
        [err0, None, 0.0],
        flux_const,
        systematic_error=0.05,
    )
    assert damped["ts_var"] == pytest.approx(2.0 * factor0 * 5.0)
    assert damped["n_valid"] == 3

    neg_const = compute_ts_var(
        [-95.0, -98.0],
        [-100.0, -100.0],
        [err0, err0],
        -flux_const,
        systematic_error=0.05,
    )
    assert neg_const["ts_var"] == pytest.approx(2.0 * factor0 * 7.0)

    # Empty and single-bin edge cases.
    empty = compute_ts_var([], [], [], None)
    assert (
        empty["ts_var"] is None
        and empty["dof"] == 0
        and empty["p_value"] is None
        and empty["n_valid"] == 0
    )

    single = compute_ts_var([-98.0], [-100.0], [1e-9], 1e-9, systematic_error=0.0)
    assert single["ts_var"] == pytest.approx(4.0)
    assert single["dof"] == 0 and single["p_value"] is None and single["significance_sigma"] is None

    # Pure-stdlib chi2 survival fallback matches scipy.stats.chi2.sf across multiple dofs.
    from scipy.stats import chi2 as scipy_chi2

    expected_p = {
        (4, 34.0): float(scipy_chi2.sf(34.0, 4)),
        (12, 18.5): float(scipy_chi2.sf(18.5, 12)),
        (35, 62.0): float(scipy_chi2.sf(62.0, 35)),
    }
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.stats", None)
    from fermi_dm_lst.lat.steps.lightcurve import _chi2_p_value_and_sigma

    for (dof_val, stat_val), ref_p in expected_p.items():
        p_val, _ = _chi2_p_value_and_sigma(stat_val, dof_val)
        assert p_val == pytest.approx(ref_p, rel=1e-9)


def test_compute_chi2_var_excludes_upper_limits() -> None:
    res = compute_chi2_var(
        [1.0e-9, 9.9e-7, 2.0e-9, 1.5e-9],
        [1.0e-10, 1.0e-10, 1.0e-10, None],
        [False, True, False, False],
        systematic_error=0.0,
    )
    assert res["n_detected_used"] == 2
    assert res["dof"] == 1
    assert res["weighted_mean_flux"] == pytest.approx(1.5e-9)
    expected_chi2 = 2.0 * ((0.5e-9 / 1.0e-10) ** 2)
    assert res["chi2_var"] == pytest.approx(expected_chi2)
    assert res["p_value"] == pytest.approx(math.erfc(math.sqrt(expected_chi2 / 2.0)))

    all_ul = compute_chi2_var([1e-9, 2e-9], [1e-10, 1e-10], [True, True])
    assert (
        all_ul["n_detected_used"] == 0 and all_ul["chi2_var"] is None and all_ul["p_value"] is None
    )


def test_run_lightcurve_flow_first_flux_const_failure_resilience_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, energy_min_mev_list=(100.0,))
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    chunk_paths = _populate_stage1_outputs(
        config.base.paths.output_dir, config.base.paths.spacecraft_file
    )
    _seed_prior_steps_state(config)

    # c000 fails, c001 succeeds first (flux_const=2.5e-9), c002 succeeds (flux_const=9.9e-9).
    instances = _install_fake_gtanalysis(
        monkeypatch,
        chunk_behaviors={
            "c000": {"fail_free": True},
            "c001": {"flux_const": 2.5e-9, "loglike_const": -100.0, "loglike": -98.0, "ts": 20.0},
            "c002": {"flux_const": 9.9e-9, "loglike_const": -100.0, "loglike": -100.2, "ts": 4.0},
        },
    )

    result = run_lightcurve(config, target, in_process=True)
    assert result["status"] == "completed"
    assert len(instances) == 3

    # Verify setup(overwrite=True), chunk ltcube paths, and exclude contents.
    for inst, expected_lt in zip(instances, chunk_paths, strict=True):
        assert inst.setup_calls == [{"overwrite": True}]
        assert f"ltcube: {expected_lt}" in inst.yaml_text
        assert len(inst.morphology_calls) == 1
        assert len(inst.spectrum_calls) == 1
        free_neighbors_call = inst.free_sources_calls[1]
        assert {"galdiff", "isodiff", target.fl16y_name}.issubset(
            set(free_neighbors_call["exclude"])
        )

    band = result["bands"]["band_100mev"]
    assert band["n_chunks_total"] == 3
    assert band["n_chunks_succeeded"] == 2
    assert band["n_chunks_failed"] == 1
    # First *successful* bin's flux_const (c001) is retained, not c002!
    assert band["flux_const"] == pytest.approx(2.5e-9)
    assert band["chi2_var"]["n_detected_used"] == 1  # c001 detected, c002 is UL (ts=4 < 9)

    band_json_path = Path(result["outputs"]["bands"]["band_100mev"]["lightcurve_json"])
    band_csv_path = Path(result["outputs"]["bands"]["band_100mev"]["lightcurve_csv"])
    band_payload = json.loads(band_json_path.read_text(encoding="utf-8"))
    assert [b["fit_success"] for b in band_payload["bins"]] == [False, True, True]
    assert "free fit crash in c000" in band_payload["bins"][0]["error"]
    assert band_payload["bins"][1]["flux_ul"] == pytest.approx(1.8e-9)
    assert band_payload["bins"][1]["flux_ul95"] == pytest.approx(1.8e-9)

    with band_csv_path.open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert [row["chunk_id"] for row in csv_rows] == ["c000", "c001", "c002"]
    assert csv_rows[2]["is_upper_limit"] == "True"

    # Delete CSV to invalidate step cache, heal c000, and verify ONLY failed c000 is re-run!
    band_csv_path.unlink()
    resumed_instances = _install_fake_gtanalysis(
        monkeypatch,
        chunk_behaviors={
            "c000": {"flux_const": 5.0e-9, "loglike_const": -100.0, "loglike": -97.0, "ts": 30.0},
        },
    )
    resumed = run_lightcurve(config, target, in_process=True)
    assert [inst.chunk_id for inst in resumed_instances] == ["c000"]
    assert resumed["bands"]["band_100mev"]["n_chunks_succeeded"] == 3
    assert resumed["bands"]["band_100mev"]["flux_const"] == pytest.approx(5.0e-9)


def test_run_lightcurve_non95_profile_limits_and_missing_scan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(
        tmp_path, energy_min_mev_list=(1000.0,), ul_confidence=0.99, ul_ts_threshold=9.0
    )
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        chunk_statuses=("completed", "completed", "completed"),
    )
    _seed_prior_steps_state(config)

    # c000: scans already present on target_source -> no redundant profile_norm() call!
    # c001: scans absent on target_source -> falls back to profile_norm().
    # c002: profile_norm fails -> leaves flux_ul=None (no fake Gaussian fallback), keeps flux_ul95!
    z_99 = NormalDist().inv_cdf(0.99)
    delta_ll = 0.5 * z_99**2
    expected_99_flux = 1.5e-9 + ((delta_ll - 1.0) / 2.0) * (2.5e-9 - 1.5e-9)

    instances = _install_fake_gtanalysis(
        monkeypatch,
        chunk_behaviors={
            "c000": {
                "ts": 2.0,
                "flux_ul95": 1.8e-9,
                "eflux_ul95": 3.6e-6,
                "dloglike_scan": np.array([0.0, -1.0, -3.0, -6.0]),
                "flux_scan": np.array([1.0e-9, 1.5e-9, 2.5e-9, 4.0e-9]),
                "eflux_scan": np.array([2.0e-6, 3.0e-6, 5.0e-6, 8.0e-6]),
            },
            "c001": {"ts": 2.0, "flux_ul95": 1.9e-9, "eflux_ul95": 3.8e-6},
            "c002": {
                "ts": 1.0,
                "flux": 0.5e-9,
                "flux_err": 0.4e-9,
                "flux_ul95": 1.7e-9,
                "eflux_ul95": 3.4e-6,
                "profile_error": True,
            },
        },
    )
    result = run_lightcurve(config, target, in_process=True)
    band_payload = json.loads(
        Path(result["outputs"]["bands"]["band_1gev"]["lightcurve_json"]).read_text(encoding="utf-8")
    )
    bin0, bin1, bin2 = band_payload["bins"]
    assert instances[0].profile_norm_calls == []
    assert len(instances[1].profile_norm_calls) == 1
    assert bin0["ul_confidence"] == pytest.approx(0.99)
    assert bin0["flux_ul"] == pytest.approx(expected_99_flux)
    assert bin0["flux_ul95"] == pytest.approx(1.8e-9)
    assert bin0["eflux_ul95"] == pytest.approx(3.6e-6)
    assert bin1["flux_ul"] == pytest.approx(expected_99_flux)
    assert bin1["flux_ul95"] == pytest.approx(1.9e-9)
    assert bin2["flux_ul"] is None and bin2["eflux_ul"] is None
    assert bin2["flux_ul95"] == pytest.approx(1.7e-9)


def test_run_lightcurve_all_failed_and_manifest_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, energy_min_mev_list=(100.0,))
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    chunk_paths = _populate_stage1_outputs(
        config.base.paths.output_dir, config.base.paths.spacecraft_file
    )
    _seed_prior_steps_state(config)

    _install_fake_gtanalysis(
        monkeypatch,
        chunk_behaviors={
            "c000": {"fail_const": True},
            "c001": {"fail_free": True},
            "c002": {"fail_free": True},
        },
    )
    with pytest.raises(RuntimeError, match="All 3 lightcurve chunks failed"):
        run_lightcurve(config, target, in_process=True)

    summary = json.loads(
        (
            config.base.paths.output_dir
            / "lat"
            / "T1"
            / "06_lightcurve"
            / "lightcurve_summary.json"
        ).read_text(encoding="utf-8")
    )
    assert summary["status"] == "failed"
    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["06_lightcurve"]["status"] == "failed"

    # Missing chunk ltcube file raises RuntimeError.
    chunk_paths[1].unlink()
    with pytest.raises(RuntimeError, match="Missing Stage 1 ltcube"):
        run_lightcurve(config, target, in_process=True)

    # Zero completed chunks raises RuntimeError.
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        chunk_statuses=("failed", "pending"),
    )
    with pytest.raises(RuntimeError, match="No completed Stage 1 livetime cube chunks"):
        run_lightcurve(config, target, in_process=True)


def test_run_lightcurve_cache_skip_invalidation_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, energy_min_mev_list=(100.0, 1000.0))
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        chunk_statuses=("completed", "completed"),
    )
    _seed_prior_steps_state(config)

    first_instances = _install_fake_gtanalysis(monkeypatch)
    first_result = run_lightcurve(config, target, in_process=True)
    assert len(first_instances) == 4  # 2 bands x 2 chunks

    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not run when lightcurve step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_lightcurve(config, target, in_process=True) == first_result

    # Deleting any band CSV invalidates step cache.
    Path(first_result["outputs"]["bands"]["band_1gev"]["lightcurve_csv"]).unlink()
    rebuilt_csv = _install_fake_gtanalysis(monkeypatch)
    run_lightcurve(config, target, in_process=True)
    assert len(rebuilt_csv) == 0  # All 4 chunks were already cached!

    # Changing ul_ts_threshold / systematic_error invalidates summary and recomputes
    # is_upper_limit + chi2_var WITHOUT refitting any chunks.
    threshold_cfg = replace(
        config,
        lightcurve=replace(config.lightcurve, ul_ts_threshold=100.0, systematic_error=0.05),
    )
    rebuilt_threshold = _install_fake_gtanalysis(monkeypatch)
    threshold_res = run_lightcurve(threshold_cfg, target, in_process=True)
    assert len(rebuilt_threshold) == 0
    assert threshold_res["bands"]["band_100mev"]["chi2_var"]["n_detected_used"] == 0
    threshold_band = json.loads(
        Path(threshold_res["outputs"]["bands"]["band_100mev"]["lightcurve_json"]).read_text(
            encoding="utf-8"
        )
    )
    assert all(bin_row["is_upper_limit"] is True for bin_row in threshold_band["bins"])

    # Changing ul_confidence invalidates both summary and chunks so ULs are recomputed.
    ul99_cfg = replace(config, lightcurve=replace(config.lightcurve, ul_confidence=0.99))
    rebuilt_ul99 = _install_fake_gtanalysis(monkeypatch)
    ul99_res = run_lightcurve(ul99_cfg, target, in_process=True)
    assert len(rebuilt_ul99) == 4
    ul99_band = json.loads(
        Path(ul99_res["outputs"]["bands"]["band_100mev"]["lightcurve_json"]).read_text(
            encoding="utf-8"
        )
    )
    assert all(bin_row["ul_confidence"] == pytest.approx(0.99) for bin_row in ul99_band["bins"])

    # Updating active position in TargetState invalidates summary and refits chunks.
    state = load_target_state(config.base.paths.output_dir, target, target.fl16y_name)
    state.localization["primary"]["ra"] = 10.25
    save_target_state(config.base.paths.output_dir, state)
    rebuilt_pos = _install_fake_gtanalysis(monkeypatch)
    run_lightcurve(ul99_cfg, target, in_process=True)
    assert len(rebuilt_pos) == 4

    # Adding a new Stage 1 chunk invalidates summary and runs only the new chunk per band.
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        chunk_statuses=("completed", "completed", "completed"),
    )
    rebuilt_new_chunk = _install_fake_gtanalysis(monkeypatch)
    extended_res = run_lightcurve(ul99_cfg, target, in_process=True)
    assert len(rebuilt_new_chunk) == 2  # Only c002 across 2 bands!
    assert extended_res["n_chunks"] == 3

    # Changing energy_min_mev_list invalidates step cache and runs only the new band.
    changed_cfg = replace(
        ul99_cfg, lightcurve=replace(ul99_cfg.lightcurve, energy_min_mev_list=(100.0, 10000.0))
    )
    rebuilt_band = _install_fake_gtanalysis(monkeypatch)
    changed_res = run_lightcurve(changed_cfg, target, in_process=True)
    assert len(rebuilt_band) == 3  # Only new band_10gev (3 chunks) ran!
    assert set(changed_res["bands"].keys()) == {"band_100mev", "band_10gev"}

    # overwrite=True forces all chunks across all bands to rerun.
    overwrite_cfg = replace(changed_cfg, common=replace(changed_cfg.common, overwrite=True))
    rebuilt_all = _install_fake_gtanalysis(monkeypatch)
    run_lightcurve(overwrite_cfg, target, in_process=True)
    assert len(rebuilt_all) == 6


def test_spawn_process_pool_lightcurve_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_site = tmp_path / "fake_site"
    fake_fermipy = fake_site / "fermipy"
    fake_fermipy.mkdir(parents=True)
    (fake_fermipy / "__init__.py").write_text("", encoding="utf-8")
    (fake_fermipy / "gtanalysis.py").write_text(
        """
class _ROI:
    def __init__(self):
        self._src = {
            "name": "FL16Y J0000.0+0000", "ra": 10.05, "dec": 20.04,
            "SpatialModel": "PointSource", "SpatialWidth": None, "SpectrumType": "LogParabola",
            "spectral_pars": {"norm": {"value": 1.5e-12}}, "ts": 16.0, "npred": 10.0,
            "flux": 1.1e-9, "flux_err": 2.0e-10, "eflux": 2.2e-6, "eflux_err": 4.0e-7,
            "flux_ul95": 1.7e-9, "eflux_ul95": 3.4e-6,
        }
    def get_source_by_name(self, name):
        if name == self._src["name"]:
            return self._src
        raise KeyError(name)

class GTAnalysis:
    def __init__(self, yaml_path, logging=None):
        self.roi = _ROI()
    def setup(self, overwrite=False): pass
    def set_source_spectrum(self, name, **kw): pass
    def free_sources(self, **kw): pass
    def free_source(self, name, **kw): pass
    def fit(self, **kw):
        return {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -99.0}
""",
        encoding="utf-8",
    )

    src_dir = Path(__file__).resolve().parents[1] / "src"
    old_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv("PYTHONPATH", f"{fake_site}:{src_dir}" + (f":{old_pp}" if old_pp else ""))
    monkeypatch.syspath_prepend(str(fake_site))

    config = _write_test_configs(tmp_path, energy_min_mev_list=(100.0,), n_workers=2)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        chunk_statuses=("completed", "completed"),
    )
    _seed_prior_steps_state(config)

    # Sanity check LightcurveChunkJob picklability directly as well.
    sample_job = LightcurveChunkJob(
        chunk_id="c000",
        chunk_index=0,
        band_tag="100mev",
        yaml_path=tmp_path / "c.yaml",
        chunk_result_path=tmp_path / "r.json",
        source_name="FL16Y J0000.0+0000",
        tstart_met=1000.0,
        tend_met=2000.0,
        tstart_utc="2001-01-01T00:00:00Z",
        tend_utc="2001-01-01T00:01:00Z",
        energy_min_mev=100.0,
        energy_max_mev=1000000.0,
        ltcube_path=tmp_path / "lt.fits",
        active_ra_deg=10.05,
        active_dec_deg=20.04,
        active_morphology={
            "is_extended": False,
            "spatial_model": "PointSource",
            "spatial_width": None,
        },
        saved_spectrum_state={},
        free_neighbor_radius_deg=3.0,
        free_neighbor_min_ts=25.0,
        ul_ts_threshold=9.0,
        ul_confidence=0.95,
        optimizer="MINUIT",
        min_fit_quality=2,
        retries=3,
        verbosity=3,
        chunk_fingerprint="abc123",
    )
    import pickle

    assert pickle.loads(pickle.dumps(sample_job)) == sample_job

    result = run_lightcurve(config, target, in_process=False)
    assert result["status"] == "completed"
    assert result["bands"]["band_100mev"]["n_chunks_succeeded"] == 2


def test_lightcurve_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.lightcurve; "
        "forbidden = {'numpy', 'scipy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
