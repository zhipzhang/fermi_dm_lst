"""Unit tests for Stage 2 Step 04 (``04_spectrum``)."""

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
    load_lat_config,
    load_target_state,
    read_target_state,
    run_spectrum,
    save_target_state,
)


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")


def _write_test_configs(
    tmp_path: Path,
    *,
    run_curvature_test: bool = True,
    curvature_index2: float = 0.6667,
    curvature_free_index2: bool = False,
    sed_bins_per_decade: int = 2,
    sed_loge_bins: tuple[float, ...] | None = None,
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

    extra_sed = ""
    if sed_loge_bins is not None:
        formatted = ", ".join(str(edge) for edge in sed_loge_bins)
        extra_sed = f"sed_loge_bins = [{formatted}]\n"

    lat_cfg = tmp_path / "lat.toml"
    lat_cfg.write_text(
        f"""
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"

[lat.spectrum]
run_curvature_test = {"true" if run_curvature_test else "false"}
curvature_index2 = {curvature_index2}
curvature_free_index2 = {"true" if curvature_free_index2 else "false"}
sed_bins_per_decade = {sed_bins_per_decade}
sed_bin_index = 2.0
sed_use_local_index = true
sed_ul_ts_threshold = 4.0
{extra_sed}""",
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


def _seed_prior_steps_state(
    config: LatWorkflowConfig,
    *,
    loc_ra: float = 10.05,
    loc_dec: float = 20.04,
    is_extended: bool = False,
    spatial_model: str = "PointSource",
    spatial_width: float | None = None,
    ext_ra: float | None = None,
    ext_dec: float | None = None,
) -> list[dict[str, Any]]:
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
    state.localization = {
        "ra": loc_ra,
        "dec": loc_dec,
        "primary": {
            "ra": loc_ra,
            "dec": loc_dec,
            "fit_success": True,
            "fit_inbounds": True,
        },
    }
    morphology: dict[str, Any] = {
        "is_extended": is_extended,
        "spatial_model": spatial_model,
        "spatial_width": spatial_width,
    }
    if ext_ra is not None and ext_dec is not None:
        morphology["ra"] = ext_ra
        morphology["dec"] = ext_dec
    state.morphology = morphology
    state.record_step("01_baseline", "completed")
    state.record_step("02_localize", "completed")
    state.record_step("03_extension", "completed")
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


def _make_sed_payload(n_bins: int = 8) -> dict[str, Any]:
    edges = np.linspace(2.0, 6.0, n_bins + 1)
    loge_min = edges[:-1]
    loge_max = edges[1:]
    loge_ctr = 0.5 * (loge_min + loge_max)
    return {
        "name": "FL16Y J0000.0+0000",
        "SpectrumType": "PowerLaw",
        "loge_min": loge_min,
        "loge_max": loge_max,
        "loge_ctr": loge_ctr,
        "loge_ref": loge_ctr,
        "e_min": 10.0**loge_min,
        "e_max": 10.0**loge_max,
        "e_ctr": 10.0**loge_ctr,
        "e_ref": 10.0**loge_ctr,
        "ref_flux": np.full(n_bins, 1e-9),
        "ref_eflux": np.full(n_bins, 2e-6),
        "ref_dnde": np.full(n_bins, 1e-12),
        "ref_dnde_e_min": np.full(n_bins, 2e-12),
        "ref_dnde_e_max": np.full(n_bins, 5e-13),
        "ref_e2dnde": np.full(n_bins, 1e-6),
        "ref_npred": np.full(n_bins, 15.0),
        "norm": np.linspace(0.8, 1.2, n_bins),
        "norm_err": np.full(n_bins, 0.2),
        "norm_err_lo": np.full(n_bins, 0.18),
        "norm_err_hi": np.full(n_bins, 0.22),
        "norm_ul95": np.full(n_bins, 1.5),
        "norm_ul": np.full(n_bins, 1.5),
        "flux": np.full(n_bins, 1e-9),
        "flux_err": np.full(n_bins, 2e-10),
        "flux_err_lo": np.full(n_bins, 1.8e-10),
        "flux_err_hi": np.full(n_bins, 2.2e-10),
        "flux_ul95": np.full(n_bins, 1.6e-9),
        "flux_ul": np.full(n_bins, 1.6e-9),
        "eflux": np.full(n_bins, 2e-6),
        "eflux_err": np.full(n_bins, 3e-7),
        "eflux_err_lo": np.full(n_bins, 2.5e-7),
        "eflux_err_hi": np.full(n_bins, 3.5e-7),
        "eflux_ul95": np.full(n_bins, 3e-6),
        "eflux_ul": np.full(n_bins, 3e-6),
        "dnde": np.full(n_bins, 1e-12),
        "dnde_err": np.full(n_bins, 2e-13),
        "dnde_err_lo": np.full(n_bins, 1.8e-13),
        "dnde_err_hi": np.full(n_bins, 2.2e-13),
        "dnde_ul95": np.full(n_bins, 1.5e-12),
        "dnde_ul": np.full(n_bins, 1.5e-12),
        "e2dnde": np.full(n_bins, 1e-6),
        "e2dnde_err": np.full(n_bins, 2e-7),
        "e2dnde_err_lo": np.full(n_bins, 1.8e-7),
        "e2dnde_err_hi": np.full(n_bins, 2.2e-7),
        "e2dnde_ul95": np.full(n_bins, 1.5e-6),
        "e2dnde_ul": np.full(n_bins, 1.5e-6),
        "ts": np.array([25.0, 20.0, 15.0, 10.0, 6.0, 3.5, 2.0, 0.5][:n_bins]),
        "loglike": np.full(n_bins, -120.0),
        "npred": np.full(n_bins, 12.0),
        "index": np.full(n_bins, 2.1),
        "fit_quality": np.full(n_bins, 3),
        "fit_status": np.zeros(n_bins),
        "norm_scan": np.ones((n_bins, 3)),
        "dloglike_scan": np.zeros((n_bins, 3)),
        "loglike_scan": np.full((n_bins, 3), -120.0),
        "param_names": np.array(["Prefactor", "Index", "Scale"]),
        "param_values": np.array([1.2e-12, -2.1, 1000.0]),
        "param_errors": np.array([1.5e-13, 0.08, 0.0]),
        "param_covariance": np.eye(3),
        "param_correlation": np.eye(3),
    }


def _make_bowtie_payload() -> dict[str, Any]:
    loge = np.linspace(2.0, 6.0, 5)
    return {
        "energies": 10.0**loge,
        "log_energies": loge,
        "dnde": np.full(5, 1e-12),
        "dnde_lo": np.full(5, 8e-13),
        "dnde_hi": np.full(5, 1.2e-12),
        "dnde_err": np.full(5, 2e-13),
        "dnde_ferr": np.full(5, 0.2),
        "pivot_energy": np.float64(2500.0),
    }


def _install_fake_gtanalysis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fit_responses: list[dict[str, Any]] | None = None,
    curvature_response: dict[str, Any] | None = None,
    sed_response: dict[str, Any] | None = None,
    bowtie_response: dict[str, Any] | None = None,
    include_bowtie: bool = True,
    initial_ra: float = 10.0,
    initial_dec: float = 20.0,
    initial_spatial_model: str = "PointSource",
    initial_spatial_width: float | None = None,
    use_component_xml: bool = False,
) -> list[Any]:
    instances: list[Any] = []
    remaining_fit = list(
        fit_responses
        or [{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -5000.0}]
    )

    class _BaseFakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.outdir = self.yaml_path.parent
            self.logging = logging
            self.log_energies = np.linspace(2.0, 6.0, 33)
            self.call_order: list[str] = []
            self.setup_calls: list[dict[str, Any]] = []
            self.morphology_calls: list[dict[str, Any]] = []
            self.optimize_calls = 0
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.fit_calls: list[dict[str, Any]] = []
            self.curvature_calls: list[tuple[str, dict[str, Any]]] = []
            self.sed_calls: list[tuple[str, dict[str, Any]]] = []
            self.bowtie_calls: list[str] = []
            self.written_roi: list[tuple[str, bool]] = []
            self.written_xml: list[str] = []
            target_entry: dict[str, Any] = {
                "name": "FL16Y J0000.0+0000",
                "ra": initial_ra,
                "dec": initial_dec,
                "SpatialModel": initial_spatial_model,
                "SpatialWidth": initial_spatial_width,
                "ts": 150.0,
                "npred": 220.0,
                "flux": 1.8e-9,
                "flux_err": 2.0e-10,
                "eflux": 4.2e-6,
                "eflux_err": 5.0e-7,
                "SpectrumType": "PowerLaw",
                "spectral_pars": {
                    "Prefactor": {"value": 1.2e-12, "scale": 1.0, "min": 1e-5, "max": 1000.0},
                    "Index": {"value": -2.1, "scale": 1.0, "min": -5.0, "max": 5.0},
                    "Scale": {"value": 1000.0, "scale": 1.0},
                },
                "free_pars": set(),
            }
            self.roi = _FakeROI(
                [
                    target_entry,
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
            self.call_order.append("set_source_morphology")
            self.morphology_calls.append(
                {
                    "name": name,
                    "spatial_model": spatial_model,
                    "spatial_pars": dict(spatial_pars),
                    "update_source": update_source,
                }
            )
            src = self.roi.get_source_by_name(name)
            src["SpatialModel"] = spatial_model
            src["ra"] = float(spatial_pars["ra"])
            src["dec"] = float(spatial_pars["dec"])
            src["SpatialWidth"] = (
                float(spatial_pars["SpatialWidth"]) if "SpatialWidth" in spatial_pars else None
            )

        def optimize(self) -> None:
            self.call_order.append("optimize")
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
            self.call_order.append("fit")
            self.fit_calls.append(kwargs)
            response = remaining_fit.pop(0)
            if isinstance(response, Exception):
                raise response
            return dict(response)

        def curvature(self, name: str, **kwargs: Any) -> dict[str, Any]:
            self.call_order.append("curvature")
            self.curvature_calls.append((name, dict(kwargs)))
            default_curv = {
                "loglike_pl": np.float64(-5000.0),
                "loglike_lp": np.float64(-4997.5),
                "loglike_ple": np.float64(-4996.0),
                "loglike_ple_free": np.nan,
                "lp_ts_curv": np.float64(5.0),
                "ple_ts_curv": np.float64(8.0),
                "ple_free_ts_curv": np.nan,
                "ts_curv": np.float64(5.0),
                "Index2": np.float64(kwargs.get("Index2", 0.6667)),
            }
            return dict(curvature_response if curvature_response is not None else default_curv)

        def sed(self, name: str, **kwargs: Any) -> dict[str, Any]:
            self.call_order.append("sed")
            self.sed_calls.append((name, dict(kwargs)))
            outfile = str(kwargs.get("outfile") or "sed")
            stem = Path(outfile).stem
            if kwargs.get("write_fits"):
                (self.outdir / f"{stem}.fits").write_text("sed_fits", encoding="utf-8")
            if kwargs.get("write_npy"):
                (self.outdir / f"{stem}.npy").write_text("sed_npy", encoding="utf-8")
            n_bins = len(kwargs["loge_bins"]) - 1 if kwargs.get("loge_bins") else 8
            return dict(
                sed_response if sed_response is not None else _make_sed_payload(n_bins=n_bins)
            )

        def write_roi(self, name: str, *, make_plots: bool = True) -> None:
            self.call_order.append("write_roi")
            self.written_roi.append((name, make_plots))
            (self.outdir / f"{name}.fits").write_text("roi_fits", encoding="utf-8")
            (self.outdir / f"{name}.npy").write_text("roi_npy", encoding="utf-8")
            xml_name = f"{name}_00.xml" if use_component_xml else f"{name}.xml"
            (self.outdir / xml_name).write_text("<source_library/>", encoding="utf-8")

        def write_xml(self, name: str) -> None:
            self.written_xml.append(name)

    if include_bowtie:

        class _FakeGTAnalysis(_BaseFakeGTAnalysis):
            def bowtie(self, name: str) -> dict[str, Any]:
                self.call_order.append("bowtie")
                self.bowtie_calls.append(name)
                return dict(
                    bowtie_response if bowtie_response is not None else _make_bowtie_payload()
                )
    else:

        class _FakeGTAnalysis(_BaseFakeGTAnalysis):
            pass

    fake_fermipy = types.ModuleType("fermipy")
    fake_gtanalysis = types.ModuleType("fermipy.gtanalysis")
    fake_gtanalysis.GTAnalysis = _FakeGTAnalysis  # type: ignore[attr-defined]
    fake_fermipy.gtanalysis = fake_gtanalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_gtanalysis)
    return instances


def test_run_spectrum_point_source_happy_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config, loc_ra=10.05, loc_dec=20.04, is_extended=False)

    instances = _install_fake_gtanalysis(
        monkeypatch,
        initial_ra=10.0,
        initial_dec=20.0,
        initial_spatial_model="RadialDisk",
    )

    result = run_spectrum(config, target)
    assert result["status"] == "completed"
    assert len(instances) == 1
    gta = instances[0]

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "04_spectrum"
    yaml_text = (step_dir / "config.yaml").read_text(encoding="utf-8")
    assert "ra: 10.05" in yaml_text
    assert "dec: 20.04" in yaml_text
    assert "PS J0010.0+0100" in yaml_text
    assert "evclass: 128" in yaml_text
    assert "evtype: 3" in yaml_text

    assert gta.setup_calls == [{"overwrite": True}]
    assert gta.morphology_calls == [
        {
            "name": "FL16Y J0000.0+0000",
            "spatial_model": "PointSource",
            "spatial_pars": {"ra": 10.05, "dec": 20.04},
            "update_source": True,
        }
    ]
    assert gta.call_order == [
        "setup",
        "set_source_morphology",
        "optimize",
        "fit",
        "curvature",
        "sed",
        "bowtie",
        "write_roi",
    ]
    assert gta.written_roi == [("roi_final", False)]
    assert gta.written_xml == []

    assert gta.free_sources_calls[0] == {"free": False}
    assert gta.free_sources_calls[1] == {
        "free": True,
        "distance": 5.0,
        "minmax_ts": [9.0, None],
        "pars": "norm",
        "exclude": ["galdiff", "isodiff"],
    }
    assert gta.free_sources_calls[2] == {
        "free": True,
        "distance": 5.0,
        "minmax_ts": [25.0, None],
        "exclude": ["galdiff", "isodiff"],
    }
    assert gta.roi.get_source_by_name("galdiff")["free_pars"] == {"Prefactor"}
    assert gta.roi.get_source_by_name("isodiff")["free_pars"] == {"Normalization"}

    assert len(gta.curvature_calls) == 1
    assert gta.curvature_calls[0] == (
        "FL16Y J0000.0+0000",
        {"Index2": 0.6667, "free_Index2": False},
    )

    assert len(gta.sed_calls) == 1
    sed_name, sed_kwargs = gta.sed_calls[0]
    assert sed_name == "FL16Y J0000.0+0000"
    assert sed_kwargs["loge_bins"] == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    assert sed_kwargs["bin_index"] == 2.0
    assert sed_kwargs["use_local_index"] is True
    assert sed_kwargs["ul_ts_threshold"] == 4.0
    assert sed_kwargs["write_fits"] is True
    assert sed_kwargs["write_npy"] is True
    assert sed_kwargs["make_plots"] is False
    assert sed_kwargs["outfile"] == "sed"
    assert gta.bowtie_calls == ["FL16Y J0000.0+0000"]

    assert result["position"] == {"ra": 10.05, "dec": 20.04}
    assert result["morphology"] == {
        "is_extended": False,
        "spatial_model": "PointSource",
        "spatial_width": None,
    }
    assert result["sed_n_bins"] == 8
    assert result["curvature"]["lp_ts_curv"] == pytest.approx(5.0)
    assert result["curvature"]["ple_free_ts_curv"] is None

    sed_json = json.loads((step_dir / "sed.json").read_text(encoding="utf-8"))
    assert sed_json["n_bins"] == 8
    assert sed_json["ul_ts_threshold"] == 4.0
    assert sed_json["loge_bins"] == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
    assert sed_json["sed_fits"] == str(step_dir / "sed.fits")
    assert sed_json["bowtie"]["pivot_energy"] == pytest.approx(2500.0)
    assert len(sed_json["dnde"]) == 8

    mc_json = json.loads((step_dir / "model_comparison.json").read_text(encoding="utf-8"))
    assert mc_json["loglike_pl"] == pytest.approx(-5000.0)
    assert mc_json["ple_ts_curv"] == pytest.approx(8.0)
    assert mc_json["loglike_ple_free"] is None

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["04_spectrum"]["status"] == "completed"
    assert state.spectrum["source_summary"]["spectrum_type"] == "PowerLaw"
    assert state.spectrum["roi_final_xml"] == str(step_dir / "roi_final.xml")
    assert state.spectrum["roi_final_fits"] == str(step_dir / "roi_final.fits")
    assert state.spectrum["sed_json"] == str(step_dir / "sed.json")
    assert state.spectrum["sed_fits"] == str(step_dir / "sed.fits")
    assert state.spectrum["model_comparison_json"] == str(step_dir / "model_comparison.json")
    assert state.spectrum["spectrum_json"] == str(step_dir / "spectrum.json")
    assert state.spectrum["evclass"] == 128
    assert state.spectrum["evtype"] == 3


def test_run_spectrum_extended_morphology_and_component_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(
        config,
        loc_ra=10.05,
        loc_dec=20.04,
        is_extended=True,
        spatial_model="RadialGaussian",
        spatial_width=0.18,
        ext_ra=10.12,
        ext_dec=20.11,
    )

    # Case 1: initial PointSource differs -> set_source_morphology must pass SpatialWidth & ext pos.
    instances = _install_fake_gtanalysis(
        monkeypatch,
        initial_ra=10.0,
        initial_dec=20.0,
        initial_spatial_model="PointSource",
        include_bowtie=False,
        use_component_xml=True,
    )
    result = run_spectrum(config, target)
    assert result["position"] == {"ra": 10.12, "dec": 20.11}
    assert result["outputs"]["roi_xml"].endswith("roi_final_00.xml")
    assert instances[0].morphology_calls == [
        {
            "name": "FL16Y J0000.0+0000",
            "spatial_model": "RadialGaussian",
            "spatial_pars": {"ra": 10.12, "dec": 20.11, "SpatialWidth": 0.18},
            "update_source": True,
        }
    ]
    sed_json = json.loads(Path(result["outputs"]["sed_json"]).read_text(encoding="utf-8"))
    assert sed_json["bowtie"] is None

    # Case 2: position & SpatialModel already match, ONLY SpatialWidth differs -> still updated.
    width_diff_instances = _install_fake_gtanalysis(
        monkeypatch,
        initial_ra=10.12,
        initial_dec=20.11,
        initial_spatial_model="RadialGaussian",
        initial_spatial_width=0.30,
    )
    overwrite_cfg = replace(config, common=replace(config.common, overwrite=True))
    run_spectrum(overwrite_cfg, target)
    assert len(width_diff_instances[0].morphology_calls) == 1
    assert width_diff_instances[0].morphology_calls[0]["spatial_pars"]["SpatialWidth"] == 0.18

    # Case 3: position, SpatialModel, and SpatialWidth all match -> no redundant morphology call.
    exact_match_instances = _install_fake_gtanalysis(
        monkeypatch,
        initial_ra=10.12,
        initial_dec=20.11,
        initial_spatial_model="RadialGaussian",
        initial_spatial_width=0.18,
    )
    run_spectrum(overwrite_cfg, target)
    assert exact_match_instances[0].morphology_calls == []


def test_run_spectrum_without_curvature_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, run_curvature_test=False)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config)

    instances = _install_fake_gtanalysis(monkeypatch)
    result = run_spectrum(config, target)

    assert instances[0].curvature_calls == []
    assert result["curvature"] is None
    assert result["outputs"]["model_comparison_json"] is None
    step_dir = config.base.paths.output_dir / "lat" / "T1" / "04_spectrum"
    assert not (step_dir / "model_comparison.json").exists()

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.spectrum["model_comparison_json"] is None


def test_run_spectrum_cache_skip_invalidation_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, run_curvature_test=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config)

    first_instances = _install_fake_gtanalysis(monkeypatch)
    first_result = run_spectrum(config, target)
    assert len(first_instances) == 1

    # Second call without overwrite must return cached result without instantiating GTAnalysis.
    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not be called when step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_spectrum(config, target) == first_result

    # Deleting each advertised deliverable must invalidate the cache.
    for output_key in (
        "sed_fits",
        "sed_npy",
        "sed_json",
        "roi_fits",
        "roi_xml",
        "model_comparison_json",
        "config_yaml",
    ):
        Path(first_result["outputs"][output_key]).unlink()
        rebuilt = _install_fake_gtanalysis(monkeypatch)
        first_result = run_spectrum(config, target)
        assert len(rebuilt) == 1, f"Expected cache miss after deleting {output_key}"

    # Deleting model_comparison.json invalidates cache even if run_curvature_test=False.
    Path(first_result["outputs"]["model_comparison_json"]).unlink()
    no_curv_cfg = replace(config, spectrum=replace(config.spectrum, run_curvature_test=False))
    rebuilt_no_curv = _install_fake_gtanalysis(monkeypatch)
    no_curv_result = run_spectrum(no_curv_cfg, target)
    assert len(rebuilt_no_curv) == 1
    assert no_curv_result["outputs"]["model_comparison_json"] is None

    # Subsequent call with run_curvature_test=False hits cache cleanly.
    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_spectrum(no_curv_cfg, target) == no_curv_result

    # overwrite=True forces rerun even when cache is valid.
    overwrite_instances = _install_fake_gtanalysis(monkeypatch)
    overwrite_cfg = replace(no_curv_cfg, common=replace(no_curv_cfg.common, overwrite=True))
    run_spectrum(overwrite_cfg, target)
    assert len(overwrite_instances) == 1


def test_run_spectrum_fit_failure_records_failed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config)

    _install_fake_gtanalysis(
        monkeypatch,
        fit_responses=[
            {"fit_success": False, "fit_status": 2, "fit_quality": 0},
            {"fit_success": False, "fit_status": 2, "fit_quality": 0},
        ],
    )

    with pytest.raises(RuntimeError, match="Spectrum global fit"):
        run_spectrum(config, target)

    spectrum_json = json.loads(
        (config.base.paths.output_dir / "lat" / "T1" / "04_spectrum" / "spectrum.json").read_text(
            encoding="utf-8"
        )
    )
    assert spectrum_json["status"] == "failed"
    assert "RuntimeError:" in spectrum_json["error"]

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["04_spectrum"]["status"] == "failed"
    assert state.spectrum == {}


def test_spectrum_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.spectrum; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
