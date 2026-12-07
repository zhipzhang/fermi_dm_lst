"""Unit tests for Stage 2 Step 02 (``02_localize``)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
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
    angular_separation_deg,
    load_lat_config,
    load_target_state,
    read_target_state,
    run_localize,
    save_target_state,
)


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")
    for psf_idx in range(4):
        (directory / f"iso_{irfs}_PSF{psf_idx}_v1.txt").write_text(
            f"iso_psf{psf_idx}", encoding="utf-8"
        )


def _write_test_configs(tmp_path: Path, *, compare_high_energy: bool = True) -> LatWorkflowConfig:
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

    lat_cfg = tmp_path / "lat.toml"
    lat_cfg.write_text(
        f"""
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"

[lat.localize]
compare_high_energy = {"true" if compare_high_energy else "false"}
search_radius_deg = 0.6
grid_steps = 9
free_neighbor_radius_deg = 3.0
free_neighbor_min_ts = 9.0
free_background = false
""",
        encoding="utf-8",
    )
    return load_lat_config(lat_cfg)


def _populate_stage1_outputs(output_dir: Path, sc_file: Path) -> None:
    target_dir = output_dir / "init" / "targets" / "T1"
    target_dir.mkdir(parents=True, exist_ok=True)
    evfile = target_dir / "T1_ev_gti.fits"
    evfile.write_text("events", encoding="utf-8")
    write_extract_manifest(
        target_dir / "extract_manifest.json",
        ExtractManifest(
            target={"id": "T1"},
            time_range={"tstart_met": 100.0, "tend_met": 200.0},
            params={},
            inputs={"spacecraft_path": to_manifest_path(sc_file, output_dir)},
            outputs={"evfile_path": to_manifest_path(evfile, output_dir), "n_events": 42},
            status="completed",
        ),
    )

    ltcube_dir = output_dir / "init" / "ltcube"
    ltcube_dir.mkdir(parents=True, exist_ok=True)
    full_lt = ltcube_dir / "ltcube_full.fits"
    full_lt.write_text("ltcube", encoding="utf-8")
    write_ltcube_manifest(
        ltcube_dir / "ltcube_manifest.json",
        LtcubeManifest(
            inputs={},
            params={},
            time_range={"tstart_met": 100.0, "tend_met": 200.0},
            full_ltcube=FullLtcubeRecord(
                path=to_manifest_path(full_lt, output_dir),
                status="completed",
                n_chunks=1,
            ),
            chunks=[
                ChunkRecord(
                    chunk_id="c000",
                    index=0,
                    path=to_manifest_path(full_lt, output_dir),
                    tstart_met=100.0,
                    tend_met=200.0,
                    tstart_utc="2001-01-01T00:01:40Z",
                    tend_utc="2001-01-01T00:03:20Z",
                    is_full_window=True,
                    status="completed",
                    params={},
                )
            ],
        ),
    )


def _seed_baseline_state(config: LatWorkflowConfig) -> list[dict[str, Any]]:
    target = config.base.targets[0]
    added_sources = [
        {
            "name": "PS J0010.0+0100",
            "ra": 12.5,
            "dec": 21.0,
            "SpectrumType": "PowerLaw",
            "SpatialModel": "PointSource",
            "Prefactor": 2.5e-12,
            "Index": 2.25,
            "Scale": 1000.0,
            "ts": 36.0,
        }
    ]
    state = load_target_state(config.base.paths.output_dir, target, target.fl16y_name)
    state.added_sources = list(added_sources)
    state.record_step("01_baseline", "completed")
    save_target_state(config.base.paths.output_dir, state)
    return added_sources


class _FakeROI:
    def __init__(self, sources: list[dict[str, Any]]) -> None:
        self.sources = sources

    def get_source_by_name(self, name: str) -> dict[str, Any]:
        for source in self.sources:
            if source["name"] == name:
                return source
        raise KeyError(name)


def _make_localize_payload(
    *,
    ra: float = 10.05,
    dec: float = 20.04,
    ra_preloc: float = 10.01,
    dec_preloc: float = 20.01,
    fit_success: Any = True,
    fit_inbounds: Any = True,
    omit_keys: tuple[str, ...] = (),
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "ra": np.float64(ra),
        "dec": np.float64(dec),
        "ra_err": np.float64(0.012),
        "dec_err": np.float64(0.011),
        "glon": np.float64(107.2),
        "glat": np.float64(-41.4),
        "glon_err": np.float64(0.012),
        "glat_err": np.float64(0.011),
        "ra_preloc": np.float64(ra_preloc),
        "dec_preloc": np.float64(dec_preloc),
        "pos_offset": np.float64(0.048),
        "pos_err": np.float64(0.015),
        "pos_r68": np.float64(0.023),
        "pos_r95": np.float64(0.037),
        "pos_r99": np.float64(0.046),
        "pos_err_semimajor": np.float64(0.018),
        "pos_err_semiminor": np.float64(0.012),
        "pos_angle": np.float64(35.0),
        "pos_ecc": np.float64(0.74),
        "loglike_init": np.float64(-5000.0),
        "loglike_base": np.float64(-4995.0),
        "loglike_loc": np.float64(-4990.5),
        "dloglike_loc": np.float64(4.5),
        "fit_success": fit_success,
        "fit_inbounds": fit_inbounds,
        "tsmap": np.zeros((5, 5)),  # Must not leak raw ndarray into JSON.
    }
    for key in omit_keys:
        payload.pop(key, None)
    return payload


def _install_fake_gtanalysis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    localize_responses: list[dict[str, Any] | Exception],
    fit_responses: list[dict[str, Any]] | None = None,
    use_component_xml: bool = False,
) -> list[Any]:
    instances: list[Any] = []
    remaining_localize = list(localize_responses)
    remaining_fit = list(
        fit_responses
        or [
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -4995.0}
            for _ in remaining_localize
        ]
    )

    class _FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.outdir = self.yaml_path.parent
            self.logging = logging
            self.setup_calls: list[dict[str, Any]] = []
            self.optimize_calls = 0
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.fit_calls: list[dict[str, Any]] = []
            self.localize_calls: list[tuple[str, dict[str, Any]]] = []
            self.written_roi: list[tuple[str, bool]] = []
            self.written_xml: list[str] = []
            self.roi = _FakeROI(
                [
                    {
                        "name": "FL16Y J0000.0+0000",
                        "ra": 10.0,
                        "dec": 20.0,
                        "ts": 85.0,
                        "npred": 120.0,
                        "flux": 1.2e-9,
                        "flux_err": 2.0e-10,
                        "eflux": 3.4e-6,
                        "eflux_err": 5.0e-7,
                        "SpectrumType": "PowerLaw",
                        "SpatialModel": "PointSource",
                        "spectral_pars": {
                            "Prefactor": {"value": 1.2e-12, "scale": 1.0},
                            "Index": {"value": -2.1, "scale": 1.0},
                            "Scale": {"value": 1000.0, "scale": 1.0},
                        },
                        "free_pars": set(),
                    },
                    {
                        "name": "galdiff",
                        "SpectrumType": "PowerLaw",
                        "free_pars": {"Prefactor", "Index"},
                    },
                    {
                        "name": "isodiff",
                        "SpectrumType": "FileFunction",
                        "free_pars": {"Normalization"},
                    },
                ]
            )
            instances.append(self)

        def setup(self, *, overwrite: bool = False) -> None:
            self.setup_calls.append({"overwrite": overwrite})

        def optimize(self) -> None:
            self.optimize_calls += 1

        def free_sources(self, **kwargs: Any) -> None:
            self.free_sources_calls.append(kwargs)
            if kwargs.get("free") is False and not kwargs.get("exclude"):
                for src in self.roi.sources:
                    src.setdefault("free_pars", set()).clear()

        def free_source(
            self, name: str, *, free: bool = True, pars: list[str] | None = None
        ) -> None:
            self.free_source_calls.append({"name": name, "free": free, "pars": pars})
            src = self.roi.get_source_by_name(name)
            free_pars = src.setdefault("free_pars", set())
            if not free:
                if pars is None:
                    free_pars.clear()
                else:
                    free_pars.difference_update(pars)
            else:
                if pars is None:
                    free_pars.update({"Prefactor", "Index", "Normalization"})
                else:
                    free_pars.update(pars)

        def fit(self, **kwargs: Any) -> dict[str, Any]:
            self.fit_calls.append(kwargs)
            return dict(remaining_fit.pop(0))

        def localize(self, name: str, **kwargs: Any) -> dict[str, Any]:
            self.localize_calls.append((name, kwargs))
            response = remaining_localize.pop(0)
            if isinstance(response, Exception):
                raise response
            if kwargs.get("update") and "ra" in response and "dec" in response:
                src = self.roi.get_source_by_name(name)
                src["ra"] = float(response["ra"])
                src["dec"] = float(response["dec"])
            return dict(response)

        def write_roi(self, prefix: str, *, make_plots: bool = True) -> None:
            self.written_roi.append((prefix, make_plots))
            (self.outdir / f"{prefix}.fits").write_text("fits", encoding="utf-8")
            suffix = "_00.xml" if use_component_xml else ".xml"
            (self.outdir / f"{prefix}{suffix}").write_text("<source_library/>", encoding="utf-8")

        def write_xml(self, prefix: str) -> None:
            self.written_xml.append(prefix)
            suffix = "_00.xml" if use_component_xml else ".xml"
            (self.outdir / f"{prefix}{suffix}").write_text("<source_library/>", encoding="utf-8")

    fake_fermipy = types.ModuleType("fermipy")
    fake_gtanalysis = types.ModuleType("fermipy.gtanalysis")
    fake_gtanalysis.GTAnalysis = _FakeGTAnalysis  # type: ignore[attr-defined]
    fake_fermipy.gtanalysis = fake_gtanalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_gtanalysis)
    return instances


def test_run_localize_happy_path_with_high_energy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, compare_high_energy=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_baseline_state(config)

    primary_payload = _make_localize_payload(
        ra=10.05,
        dec=20.04,
        ra_preloc=10.01,
        dec_preloc=20.01,
        fit_success=np.bool_(True),
        fit_inbounds=np.bool_(True),
    )
    high_energy_payload = _make_localize_payload(
        ra=10.06,
        dec=20.03,
        ra_preloc=10.05,
        dec_preloc=20.04,
        fit_success=True,
        fit_inbounds=True,
    )
    instances = _install_fake_gtanalysis(
        monkeypatch, localize_responses=[primary_payload, high_energy_payload]
    )

    result = run_localize(config, target)
    assert result["status"] == "completed"
    assert len(instances) == 2

    target_lat_dir = config.base.paths.output_dir / "lat" / "T1"
    step_dir = target_lat_dir / "02_localize"
    primary_yaml = target_lat_dir / "roi_psf_gt1gev" / "config.yaml"
    he_yaml = target_lat_dir / "roi_psf_gt10gev" / "config.yaml"
    assert primary_yaml.is_file()
    assert he_yaml.is_file()

    primary_yaml_text = primary_yaml.read_text(encoding="utf-8")
    assert "components:" in primary_yaml_text
    for psf_idx, evtype in enumerate((4, 8, 16, 32)):
        assert f"evtype: {evtype}" in primary_yaml_text
        assert f"iso_P8R3_SOURCE_V3_PSF{psf_idx}_v1.txt" in primary_yaml_text
    assert "PS J0010.0+0100" in primary_yaml_text
    assert "emin: 1000.0" in primary_yaml_text
    assert "binsz: 0.05" in primary_yaml_text

    he_yaml_text = he_yaml.read_text(encoding="utf-8")
    assert "components:" in he_yaml_text
    assert "PS J0010.0+0100" in he_yaml_text
    assert "emin: 10000.0" in he_yaml_text
    assert "binsz: 0.025" in he_yaml_text

    for gta in instances:
        assert gta.setup_calls == [{"overwrite": True}]
        assert gta.optimize_calls == 1
        assert gta.free_sources_calls[0] == {"free": False}
        assert gta.free_sources_calls[1] == {
            "free": True,
            "distance": 3.0,
            "minmax_ts": [9.0, None],
            "pars": "norm",
            "exclude": ["galdiff", "isodiff"],
        }
        assert gta.roi.get_source_by_name("galdiff")["free_pars"] == {"Prefactor"}
        assert gta.roi.get_source_by_name("isodiff")["free_pars"] == {"Normalization"}
        assert len(gta.localize_calls) == 1
        loc_name, loc_kwargs = gta.localize_calls[0]
        assert loc_name == "FL16Y J0000.0+0000"
        assert loc_kwargs == {
            "dtheta_max": 0.6,
            "nstep": 9,
            "free_background": False,
            "update": True,
            "make_plots": False,
            "write_fits": True,
            "write_npy": True,
        }
        assert gta.written_roi == [("roi_localized", False)]
        assert gta.written_xml == []

    # Top-level Stage 3 mwl-ready fields & offsets
    assert result["ra"] == pytest.approx(10.05)
    assert result["dec"] == pytest.approx(20.04)
    assert result["pos_r68"] == pytest.approx(0.023)
    assert result["pos_r95"] == pytest.approx(0.037)
    assert result["pos_r99"] == pytest.approx(0.046)
    assert result["pos_err_semimajor"] == pytest.approx(0.018)
    assert result["pos_err_semiminor"] == pytest.approx(0.012)
    assert result["pos_angle"] == pytest.approx(35.0)
    assert result["ra_preloc"] == pytest.approx(10.01)
    assert result["dec_preloc"] == pytest.approx(20.01)
    assert result["catalog"] == "FL16Y"
    assert result["primary"]["fit_success"] is True
    assert result["primary"]["fit_inbounds"] is True
    assert result["high_energy"]["fit_success"] is True
    assert result["high_energy"]["fit_inbounds"] is True
    assert result["high_energy"]["error"] is None

    expected_vs_cfg = angular_separation_deg(10.05, 20.04, 10.0, 20.0)
    expected_vs_pre = angular_separation_deg(10.05, 20.04, 10.01, 20.01)
    expected_vs_he = angular_separation_deg(10.05, 20.04, 10.06, 20.03)
    assert result["offsets"]["vs_target_config"]["deg"] == pytest.approx(expected_vs_cfg)
    assert result["offsets"]["vs_target_config"]["arcmin"] == pytest.approx(expected_vs_cfg * 60.0)
    assert result["offsets"]["vs_preloc"]["deg"] == pytest.approx(expected_vs_pre)
    assert result["offsets"]["vs_preloc"]["arcmin"] == pytest.approx(expected_vs_pre * 60.0)
    assert result["offsets"]["vs_high_energy"]["deg"] == pytest.approx(expected_vs_he)
    assert result["offsets"]["vs_high_energy"]["arcmin"] == pytest.approx(expected_vs_he * 60.0)

    loc_json = json.loads((step_dir / "localization.json").read_text(encoding="utf-8"))
    assert loc_json["status"] == "completed"
    assert loc_json["ra"] == pytest.approx(10.05)

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["01_baseline"]["status"] == "completed"
    assert state.steps["02_localize"]["status"] == "completed"
    assert len(state.added_sources) == 1
    assert state.active_position() == pytest.approx((10.05, 20.04))


def test_run_localize_nonfatal_high_energy_exception_and_out_of_bounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, compare_high_energy=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    # Case 1: high-energy raises an exception -> step still completes.
    _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[
            _make_localize_payload(ra=10.05, dec=20.04),
            RuntimeError("no >10 GeV photons near target"),
        ],
    )
    exc_result = run_localize(config, target)
    assert exc_result["status"] == "completed"
    assert exc_result["high_energy"]["fit_success"] is False
    assert exc_result["high_energy"]["fit_inbounds"] is False
    assert "RuntimeError:" in exc_result["high_energy"]["error"]
    assert exc_result["offsets"]["vs_high_energy"] is None
    assert exc_result["outputs"]["high_energy"]["roi_fits"] is None

    # Case 2: high-energy returns fit_inbounds=False -> step still completes, vs_high_energy=None.
    overwrite_config = replace(config, common=replace(config.common, overwrite=True))
    _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[
            _make_localize_payload(ra=10.05, dec=20.04),
            _make_localize_payload(ra=10.65, dec=20.65, fit_success=True, fit_inbounds=False),
        ],
    )
    oob_result = run_localize(overwrite_config, target)
    assert oob_result["status"] == "completed"
    assert oob_result["high_energy"]["fit_success"] is True
    assert oob_result["high_energy"]["fit_inbounds"] is False
    assert "fit_inbounds=False" in oob_result["high_energy"]["error"]
    assert oob_result["offsets"]["vs_high_energy"] is None

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.active_position() == pytest.approx((10.05, 20.04))


def test_run_localize_without_high_energy_comparison(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, compare_high_energy=False)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    instances = _install_fake_gtanalysis(
        monkeypatch, localize_responses=[_make_localize_payload(ra=10.04, dec=20.02)]
    )
    result = run_localize(config, target)
    assert len(instances) == 1
    assert result["high_energy"] is None
    assert result["offsets"]["vs_high_energy"] is None
    assert result["outputs"]["high_energy"] is None
    assert not (config.base.paths.output_dir / "lat" / "T1" / "02_localize" / "gt10gev").exists()


@pytest.mark.parametrize(
    "payload_kwargs",
    [
        {"fit_success": True, "fit_inbounds": False},
        {"fit_success": False, "fit_inbounds": True},
        {"fit_success": True, "omit_keys": ("fit_inbounds",)},
        {"fit_inbounds": True, "omit_keys": ("fit_success",)},
        {"fit_success": "False", "fit_inbounds": True},
        {"fit_success": True, "fit_inbounds": "True"},
        {"fit_success": 1, "fit_inbounds": True},
        {"fit_success": True, "fit_inbounds": 1},
    ],
)
def test_run_localize_strict_primary_failure_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, payload_kwargs: dict[str, Any]
) -> None:
    config = _write_test_configs(tmp_path, compare_high_energy=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    instances = _install_fake_gtanalysis(
        monkeypatch, localize_responses=[_make_localize_payload(**payload_kwargs)]
    )

    with pytest.raises(RuntimeError, match="search_radius_deg"):
        run_localize(config, target)

    # High-energy comparison must not run if primary localization failed the gate.
    assert len(instances) == 1

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "02_localize"
    loc_json = json.loads((step_dir / "localization.json").read_text(encoding="utf-8"))
    assert loc_json["status"] == "failed"
    assert "RuntimeError:" in loc_json["error"]

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["02_localize"]["status"] == "failed"
    assert state.active_position() == pytest.approx((10.0, 20.0))


def test_run_localize_cache_skip_invalidation_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, compare_high_energy=False)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    first_instances = _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[_make_localize_payload(ra=10.03, dec=20.02)],
        use_component_xml=True,
    )
    first_result = run_localize(config, target)
    assert first_result["status"] == "completed"
    assert len(first_instances) == 1

    # Second call without overwrite must return cached result without instantiating GTAnalysis.
    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not be called when step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    cached_result = run_localize(config, target)
    assert cached_result == first_result

    # Deleting roi_localized.fits, XML, or config.yaml must invalidate cache.
    for artifact_key in ("roi_fits", "roi_xml", "config_yaml"):
        Path(first_result["outputs"]["primary"][artifact_key]).unlink()
        rebuilt_instances = _install_fake_gtanalysis(
            monkeypatch,
            localize_responses=[_make_localize_payload(ra=10.07, dec=20.06)],
            use_component_xml=True,
        )
        first_result = run_localize(config, target)
        assert len(rebuilt_instances) == 1
        assert first_result["ra"] == pytest.approx(10.07)

    # Deleting a successful high-energy artifact must also invalidate cache.
    he_root = tmp_path / "he_cache"
    he_root.mkdir(parents=True, exist_ok=True)
    he_config = _write_test_configs(he_root, compare_high_energy=True)
    he_target = he_config.base.targets[0]
    _populate_stage1_outputs(he_config.base.paths.output_dir, he_config.base.paths.spacecraft_file)
    _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[
            _make_localize_payload(ra=10.03, dec=20.02),
            _make_localize_payload(ra=10.05, dec=20.04),
        ],
    )
    he_first = run_localize(he_config, he_target)
    Path(he_first["outputs"]["high_energy"]["roi_fits"]).unlink()
    he_rebuilt = _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[
            _make_localize_payload(ra=10.03, dec=20.02),
            _make_localize_payload(ra=10.06, dec=20.05),
        ],
    )
    he_second = run_localize(he_config, he_target)
    assert len(he_rebuilt) == 2
    assert he_second["high_energy"]["ra"] == pytest.approx(10.06)

    # Non-boolean truthy flags in high-energy localization must fail safe (no vs_high_energy).
    he_bad_flag_cfg = replace(he_config, common=replace(he_config.common, overwrite=True))
    _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[
            _make_localize_payload(ra=10.03, dec=20.02),
            _make_localize_payload(ra=10.05, dec=20.04, fit_success="False", fit_inbounds=1),
        ],
    )
    he_bad_res = run_localize(he_bad_flag_cfg, he_target)
    assert he_bad_res["high_energy"]["fit_success"] is False
    assert he_bad_res["high_energy"]["fit_inbounds"] is False
    assert he_bad_res["offsets"]["vs_high_energy"] is None

    # overwrite=True forces a fresh run.
    rerun_instances = _install_fake_gtanalysis(
        monkeypatch,
        localize_responses=[_make_localize_payload(ra=10.09, dec=20.08)],
        use_component_xml=True,
    )
    overwrite_config = replace(config, common=replace(config.common, overwrite=True))
    rerun_result = run_localize(overwrite_config, target)
    assert len(rerun_instances) == 1
    assert rerun_result["ra"] == pytest.approx(10.09)


def test_localize_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.localize; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
