"""Unit tests for Stage 2 Step 01 (``01_baseline``) and shared step utilities."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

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
from fermi_dm_lst.lat import LatWorkflowConfig, load_lat_config, read_target_state, run_baseline
from fermi_dm_lst.lat.steps._common import (
    energy_threshold_tag,
    load_stage1_inputs,
    resolve_written_xml,
)


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")


def _write_test_configs(tmp_path: Path) -> LatWorkflowConfig:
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
        """
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"

[lat.baseline]
free_galdiff_norm = true
free_galdiff_index = false
free_isodiff_norm = true
exclude_target_radius_deg = 0.5
free_shape_min_ts = 25.0
""",
        encoding="utf-8",
    )
    return load_lat_config(lat_cfg)


def _populate_stage1_outputs(
    output_dir: Path,
    sc_file: Path,
    *,
    extract_status: str = "completed",
    full_lt_status: str = "completed",
) -> None:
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
            status=extract_status,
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
                status=full_lt_status,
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
    fit_responses: list[dict[str, Any]],
    candidate_sources: list[dict[str, Any]] | None = None,
    use_component_xml: bool = False,
) -> list[Any]:
    instances: list[Any] = []

    class _FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.outdir = self.yaml_path.parent
            self.logging = logging
            self.setup_calls: list[dict[str, Any]] = []
            self.optimize_calls = 0
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.find_sources_calls: list[dict[str, Any]] = []
            self.deleted_sources: list[str] = []
            self.fit_calls: list[dict[str, Any]] = []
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
            self._fit_responses = list(fit_responses)
            self._candidates = list(candidate_sources or [])
            instances.append(self)

        def setup(self, *, overwrite: bool = False) -> None:
            self.setup_calls.append({"overwrite": overwrite})

        def optimize(self) -> None:
            self.optimize_calls += 1

        def free_sources(self, **kwargs: Any) -> None:
            self.free_sources_calls.append(kwargs)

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
            return dict(self._fit_responses.pop(0))

        def find_sources(self, **kwargs: Any) -> dict[str, Any]:
            self.find_sources_calls.append(kwargs)
            for candidate in self._candidates:
                self.roi.sources.append(dict(candidate))
            return {"sources": list(self._candidates)}

        def delete_source(self, name: str) -> None:
            self.deleted_sources.append(name)
            self.roi.sources = [s for s in self.roi.sources if s["name"] != name]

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


def test_common_helpers(tmp_path: Path) -> None:
    assert energy_threshold_tag(100.0) == "100mev"
    assert energy_threshold_tag(1000.0) == "1gev"
    assert energy_threshold_tag(10000.0) == "10gev"
    assert energy_threshold_tag(100000.0) == "100gev"
    assert energy_threshold_tag(1500.0) == "1.5gev"
    with pytest.raises(ValueError, match="finite and > 0"):
        energy_threshold_tag(0.0)

    xml_dir = tmp_path / "xml"
    xml_dir.mkdir()
    assert resolve_written_xml(xml_dir, "roi_baseline") == xml_dir / "roi_baseline.xml"
    comp_xml = xml_dir / "roi_baseline_00.xml"
    comp_xml.write_text("<xml/>", encoding="utf-8")
    assert resolve_written_xml(xml_dir, "roi_baseline") == comp_xml

    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    with pytest.raises(FileNotFoundError, match="extract manifest"):
        load_stage1_inputs(config.base.paths.output_dir, target)

    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        extract_status="failed",
    )
    with pytest.raises(RuntimeError, match="extract status"):
        load_stage1_inputs(config.base.paths.output_dir, target)


def test_run_baseline_full_flow_and_candidate_filtering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    near_target_candidate = {
        "name": "PS J0000.5+0005",
        "ra": 10.1,
        "dec": 20.1,
        "ts": 30.0,
        "SpectrumType": "PowerLaw",
        "SpatialModel": "PointSource",
        "spectral_pars": {
            "Prefactor": {"value": 1.0, "scale": 1e-12},
            "Index": {"value": -2.0, "scale": 1.0},
            "Scale": {"value": 1000.0, "scale": 1.0},
        },
    }
    retained_candidate = {
        "name": "PS J0010.0+0100",
        "ra": 12.5,
        "dec": 21.0,
        "ts": 36.0,
        "SpectrumType": "PowerLaw",
        "SpatialModel": "PointSource",
        "spectral_pars": {
            "Prefactor": {"value": 2.5, "scale": 1e-12},
            "Index": {"value": 2.25, "scale": -1.0},
            "Scale": {"value": 1000.0, "scale": 1.0},
        },
    }
    low_ts_candidate = {
        "name": "PS J0015.0+0200",
        "ra": 13.0,
        "dec": 22.0,
        "ts": 18.0,
        "SpectrumType": "PowerLaw",
        "SpatialModel": "PointSource",
        "spectral_pars": {
            "Prefactor": {"value": 1.5, "scale": 1e-12},
            "Index": {"value": -2.0, "scale": 1.0},
            "Scale": {"value": 1000.0, "scale": 1.0},
        },
    }
    instances = _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -1000.0},
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -980.0},
        ],
        candidate_sources=[near_target_candidate, retained_candidate, low_ts_candidate],
    )

    result = run_baseline(config, target)
    assert result["status"] == "completed"
    assert len(instances) == 1
    gta = instances[0]

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "01_baseline"
    ws_dir = config.base.paths.output_dir / "lat" / "T1" / "roi_fullband"
    yaml_path = ws_dir / "config.yaml"
    assert yaml_path.is_file()
    yaml_text = yaml_path.read_text(encoding="utf-8")
    assert "galdiff:" in yaml_text
    assert "isodiff:" in yaml_text

    assert gta.setup_calls == [{"overwrite": True}]
    assert gta.optimize_calls == 1
    assert gta.free_sources_calls[0] == {"free": False}
    for generic_free in gta.free_sources_calls[1:]:
        assert generic_free["exclude"] == ["galdiff", "isodiff"]

    galdiff_src = gta.roi.get_source_by_name("galdiff")
    assert galdiff_src["free_pars"] == {"Prefactor"}
    isodiff_src = gta.roi.get_source_by_name("isodiff")
    assert isodiff_src["free_pars"] == {"Normalization"}

    assert gta.deleted_sources == ["PS J0000.5+0005"]
    assert len(gta.fit_calls) == 2
    assert gta.written_roi == [("roi_baseline", False)]
    assert gta.written_xml == []

    # Retained candidates: high-TS freed completely, low-TS freed in norm only, positive Index.
    assert any(
        call["name"] == "PS J0010.0+0100" and call["free"] is True and call["pars"] is None
        for call in gta.free_source_calls
    )
    assert any(
        call["name"] == "PS J0015.0+0200" and call["free"] is True and call["pars"] == "norm"
        for call in gta.free_source_calls
    )
    assert len(result["added_sources"]) == 2
    added = result["added_sources"][0]
    assert added["name"] == "PS J0010.0+0100"
    assert added["Index"] == pytest.approx(2.25)
    assert added["Prefactor"] == pytest.approx(2.5e-12)
    assert added["Scale"] == pytest.approx(1000.0)
    assert added["ts"] == pytest.approx(36.0)
    assert result["added_sources"][1]["name"] == "PS J0015.0+0200"
    assert result["added_sources"][1]["Index"] == pytest.approx(2.0)
    assert len(result["excluded_near_target"]) == 1
    assert result["excluded_near_target"][0]["name"] == "PS J0000.5+0005"

    new_sources_json = json.loads((step_dir / "new_sources.json").read_text(encoding="utf-8"))
    assert len(new_sources_json["added_sources"]) == 2
    baseline_json = json.loads((step_dir / "baseline.json").read_text(encoding="utf-8"))
    assert baseline_json["status"] == "completed"
    assert baseline_json["fit_result"]["loglike"] == -980.0

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["01_baseline"]["status"] == "completed"
    assert state.added_sources == result["added_sources"]


def test_run_baseline_cache_skip_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    first_instances = _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -50.0}],
        use_component_xml=True,
    )
    first_result = run_baseline(config, target)
    assert first_result["status"] == "completed"
    assert len(first_instances) == 1

    # Second call without overwrite must return cached result without instantiating GTAnalysis.
    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not be called when step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    cached_result = run_baseline(config, target)
    assert cached_result == first_result

    # Deleting roi_baseline.fits must invalidate cache even when JSON and XML remain.
    Path(first_result["roi_fits"]).unlink()
    missing_fits_instances = _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -55.0}],
        use_component_xml=True,
    )
    rebuilt_result = run_baseline(config, target)
    assert len(missing_fits_instances) == 1
    assert rebuilt_result["fit_result"]["loglike"] == -55.0

    # overwrite=True forces a fresh run.
    rerun_instances = _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -60.0}],
    )
    overwrite_config = replace(config, common=replace(config.common, overwrite=True))
    rerun_result = run_baseline(overwrite_config, target)
    assert len(rerun_instances) == 1
    assert rerun_result["fit_result"]["loglike"] == -60.0


def test_run_baseline_failure_records_failed_json_and_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[
            {"fit_success": False, "fit_status": 1, "fit_quality": 0},
            {"fit_success": False, "fit_status": 1, "fit_quality": 0},
        ],
    )

    with pytest.raises(RuntimeError, match="Baseline initial fit"):
        run_baseline(config, target)

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "01_baseline"
    baseline_json = json.loads((step_dir / "baseline.json").read_text(encoding="utf-8"))
    assert baseline_json["status"] == "failed"
    assert "RuntimeError:" in baseline_json["error"]

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["01_baseline"]["status"] == "failed"
    assert "RuntimeError:" in str(state.steps["01_baseline"]["error"])


def test_baseline_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.baseline; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
