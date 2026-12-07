"""Regression tests for shared Stage 2 ROI workspaces, explicit inputs, and Bug #4 load_xml."""

from __future__ import annotations

import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fermi_dm_lst.cli import build_parser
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
    apply_lat_cli_overrides,
    load_lat_config,
    read_target_state,
    run_baseline,
    run_extension,
    run_lightcurve,
    run_localize,
    run_spectrum,
    run_tsmap,
)
from fermi_dm_lst.lat.steps._common import xml_stem_for_load_xml


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")
    for psf_idx in range(4):
        (directory / f"iso_{irfs}_PSF{psf_idx}_v1.txt").write_text(
            f"iso_psf{psf_idx}", encoding="utf-8"
        )


def _write_configs(tmp_path: Path) -> LatWorkflowConfig:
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
reuse_workspaces = true
skip_gtmktime = true

[lat.localize]
compare_high_energy = false

[lat.tsmap]
target_indices = [2.0]

[lat.lightcurve]
energy_min_mev_list = [100.0]
""",
        encoding="utf-8",
    )
    return load_lat_config(lat_cfg)


def _populate_stage1(output_dir: Path, sc_file: Path) -> None:
    target_dir = output_dir / "init" / "targets" / "T1"
    target_dir.mkdir(parents=True, exist_ok=True)
    evfile = target_dir / "T1_ev_gti.fits"
    evfile.write_text("events", encoding="utf-8")
    write_extract_manifest(
        target_dir / "extract_manifest.json",
        ExtractManifest(
            target={"id": "T1"},
            time_range={"tstart_met": 1000.0, "tend_met": 3000.0},
            params={},
            inputs={"spacecraft_path": to_manifest_path(sc_file, output_dir)},
            outputs={"evfile_path": to_manifest_path(evfile, output_dir), "n_events": 42},
            status="completed",
        ),
    )
    lt_dir = output_dir / "init" / "ltcube"
    lt_dir.mkdir(parents=True, exist_ok=True)
    full_lt = lt_dir / "ltcube_full.fits"
    full_lt.write_text("ltfull", encoding="utf-8")
    c0 = lt_dir / "ltcube_c000.fits"
    c0.write_text("ltc0", encoding="utf-8")
    write_ltcube_manifest(
        lt_dir / "ltcube_manifest.json",
        LtcubeManifest(
            inputs={},
            time_range={"tstart_met": 1000.0, "tend_met": 3000.0},
            params={},
            chunks=[
                ChunkRecord(
                    chunk_id="c000",
                    index=0,
                    tstart_met=1000.0,
                    tend_met=2000.0,
                    tstart_utc="2008-08-04T00:00:00Z",
                    tend_utc="2009-02-02T00:00:00Z",
                    path=to_manifest_path(c0, output_dir),
                    status="completed",
                    is_full_window=True,
                    params={},
                )
            ],
            full_ltcube=FullLtcubeRecord(
                path=to_manifest_path(full_lt, output_dir),
                n_chunks=1,
                status="completed",
            ),
        ),
    )


class _FakeROI:
    def __init__(self, target_name: str = "FL16Y J0000.0+0000") -> None:
        self._sources: dict[str, dict[str, Any]] = {
            target_name: {
                "name": target_name,
                "ra": 10.0,
                "dec": 20.0,
                "ts": 50.0,
                "npred": 100.0,
                "flux": 2.0e-10,
                "flux_err": 5.0e-11,
                "eflux": 8.0e-7,
                "eflux_err": 2.0e-7,
                "flux_ul95": 3.5e-10,
                "eflux_ul95": 1.2e-6,
                "SpectrumType": "PowerLaw",
                "SpatialModel": "PointSource",
                "SpatialWidth": None,
                "spectral_pars": {
                    "Prefactor": {"value": 1.0, "scale": 1e-15, "free": True},
                    "Index": {"value": 1.8, "scale": -1.0, "free": True},
                    "Scale": {"value": 5000.0, "scale": 1.0, "free": False},
                },
            },
            "galdiff": {"name": "galdiff", "free_pars": set(), "param_values": [1.0]},
            "isodiff": {"name": "isodiff", "free_pars": set(), "param_values": [1.0]},
        }

    @property
    def sources(self) -> list[dict[str, Any]]:
        return list(self._sources.values())

    def get_source_by_name(self, name: str) -> dict[str, Any]:
        if name not in self._sources:
            raise KeyError(name)
        return self._sources[name]

    def __getitem__(self, name: str) -> dict[str, Any]:
        return self.get_source_by_name(name)


def _install_shared_fake_gta(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    instances: list[Any] = []

    class FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.workdir = self.yaml_path.parent
            self.roi = _FakeROI()
            self.log_energies = np.linspace(2.0, 6.0, 33)
            self.setup_calls: list[dict[str, Any]] = []
            self.load_roi_calls: list[str] = []
            self.load_xml_calls: list[str] = []
            self.optimize_calls = 0
            self.fit_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.set_morphology_calls: list[dict[str, Any]] = []
            instances.append(self)

        def setup(self, overwrite: bool = False) -> None:
            self.setup_calls.append({"overwrite": overwrite})
            # Simulate bulky Fermitools intermediates written into chunk/workspace dir.
            (self.workdir / "ft1_00.fits").write_text("ft1", encoding="utf-8")
            (self.workdir / "srcmap_00.fits").write_text("srcmap", encoding="utf-8")

        def load_roi(self, infile: str) -> None:
            self.load_roi_calls.append(infile)
            # Reflect saved target position after roi_localized
            if "roi_localized" in infile:
                src = self.roi.get_source_by_name("FL16Y J0000.0+0000")
                src["ra"] = 10.02
                src["dec"] = 20.01

        def load_xml(self, xml_stem: str) -> None:
            self.load_xml_calls.append(xml_stem)
            self.roi.get_source_by_name("galdiff")["param_values"] = [1.173]
            self.roi.get_source_by_name("isodiff")["param_values"] = [1.064]

        def optimize(self) -> None:
            self.optimize_calls += 1

        def free_sources(self, **kwargs: Any) -> None:
            if kwargs.get("free") is False:
                for src in self.roi.sources:
                    src["free_pars"] = set()

        def free_source(self, name: str, free: bool = True, pars: Any = None) -> None:
            self.free_source_calls.append({"name": name, "free": free, "pars": pars})
            src = self.roi.get_source_by_name(name)
            if free:
                if pars is None:
                    src["free_pars"] = {"all"}
                elif isinstance(pars, str):
                    src["free_pars"] = {pars}
                else:
                    src["free_pars"] = set(pars)
            else:
                src["free_pars"] = set()

        def fit(self, **kwargs: Any) -> dict[str, Any]:
            self.fit_calls.append(kwargs)
            return {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -500.0}

        def find_sources(self, **kwargs: Any) -> dict[str, Any]:
            return {"sources": []}

        def set_source_morphology(
            self, name: str, spatial_model: str = "PointSource", **kwargs: Any
        ) -> None:
            self.set_morphology_calls.append({"name": name, "spatial_model": spatial_model, **kwargs})
            src = self.roi.get_source_by_name(name)
            src["SpatialModel"] = spatial_model
            sp = kwargs.get("spatial_pars") or {}
            if "ra" in sp:
                src["ra"] = float(sp["ra"])
            if "dec" in sp:
                src["dec"] = float(sp["dec"])

        def localize(self, name: str, **kwargs: Any) -> dict[str, Any]:
            src = self.roi.get_source_by_name(name)
            src["ra"] = 10.02
            src["dec"] = 20.01
            return {
                "ra": 10.02,
                "dec": 20.01,
                "ra_preloc": 10.0,
                "dec_preloc": 20.0,
                "pos_r68": 0.02,
                "pos_r95": 0.04,
                "pos_r99": 0.06,
                "fit_success": True,
                "fit_inbounds": True,
                "dloglike_loc": 1.2,
            }

        def extension(self, name: str, **kwargs: Any) -> dict[str, Any]:
            out = Path(kwargs["outfile"])
            if not out.is_absolute():
                out = self.workdir / out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".fits").write_text("ext_fits", encoding="utf-8")
            out.with_suffix(".npy").write_text("ext_npy", encoding="utf-8")
            return {
                "ts_ext": 1.5,
                "ext": 0.05,
                "ext_err": 0.02,
                "ext_ul95": 0.12,
                "fit_success": True,
            }

        def curvature(self, name: str, **kwargs: Any) -> dict[str, Any]:
            return {"loglike_pl": -500.0, "loglike_lp": -498.0, "loglike_ple": -497.5}

        def sed(self, name: str, **kwargs: Any) -> dict[str, Any]:
            out = Path(kwargs["outfile"])
            if not out.is_absolute():
                out = self.workdir / out
            out.parent.mkdir(parents=True, exist_ok=True)
            out.with_suffix(".fits").write_text("sed_fits", encoding="utf-8")
            out.with_suffix(".npy").write_text("sed_npy", encoding="utf-8")
            n_bins = len(kwargs["loge_bins"]) - 1
            return {
                "e_min": np.geomspace(100.0, 1e5, n_bins),
                "e_max": np.geomspace(1e3, 1e6, n_bins),
                "e_ref": np.geomspace(300.0, 3e5, n_bins),
                "ts": np.full(n_bins, 10.0),
                "flux": np.full(n_bins, 1e-10),
                "flux_err": np.full(n_bins, 2e-11),
                "flux_ul95": np.full(n_bins, 2e-10),
                "eflux": np.full(n_bins, 1e-7),
                "eflux_err": np.full(n_bins, 2e-8),
                "eflux_ul95": np.full(n_bins, 2e-7),
                "dnde": np.full(n_bins, 1e-13),
                "dnde_err": np.full(n_bins, 2e-14),
                "dnde_ul95": np.full(n_bins, 2e-13),
                "e2dnde": np.full(n_bins, 1e-7),
                "e2dnde_err": np.full(n_bins, 2e-8),
                "e2dnde_ul95": np.full(n_bins, 2e-7),
                "model_flux": {
                    "energies": np.geomspace(100.0, 1e6, 5),
                    "dnde": np.full(5, 1e-13),
                    "dnde_lo": np.full(5, 8e-14),
                    "dnde_hi": np.full(5, 1.2e-13),
                },
            }

        def tsmap(self, prefix: str = "", **kwargs: Any) -> dict[str, Any]:
            import os

            outfile = kwargs.get("outfile")
            if outfile is not None:
                stem = os.path.join(str(self.workdir), os.path.splitext(str(outfile))[0])
            else:
                stem = str(self.workdir / f"{prefix}_tsmap")
            fits_path = Path(stem + ".fits")
            npy_path = Path(stem + ".npy")
            fits_path.parent.mkdir(parents=True, exist_ok=True)
            fits_path.write_text("tsmap_fits", encoding="utf-8")
            npy_path.write_text("tsmap_npy", encoding="utf-8")
            return {
                "file": str(fits_path),
                "ts": np.array([[1.0, 4.0], [9.0, 2.0]]),
                "sqrt_ts": np.array([[1.0, 2.0], [3.0, 1.414]]),
            }

        def write_roi(self, stem: str, make_plots: bool = False) -> None:
            (self.workdir / f"{stem}.fits").write_text("roi_fits", encoding="utf-8")
            (self.workdir / f"{stem}.npy").write_text("roi_npy", encoding="utf-8")
            (self.workdir / f"{stem}_00.xml").write_text("<source_library/>", encoding="utf-8")

    fake_pkg = types.ModuleType("fermipy")
    fake_mod = types.ModuleType("fermipy.gtanalysis")
    fake_mod.GTAnalysis = FakeGTAnalysis  # type: ignore[attr-defined]
    fake_pkg.gtanalysis = fake_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_pkg)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_mod)
    return instances


def test_xml_stem_for_load_xml_strips_component_suffix() -> None:
    assert xml_stem_for_load_xml("/tmp/roi_fullband/roi_final_00.xml") == "/tmp/roi_fullband/roi_final"
    assert xml_stem_for_load_xml("/tmp/roi_fullband/roi_final.xml") == "/tmp/roi_fullband/roi_final"
    assert xml_stem_for_load_xml("/tmp/roi_fullband/roi_final") == "/tmp/roi_fullband/roi_final"


def test_shared_workspace_reuse_and_lightcurve_load_xml_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    instances = _install_shared_fake_gta(monkeypatch)

    # Step 01 builds shared roi_fullband/ workspace
    r1 = run_baseline(config, target)
    assert r1["status"] == "completed"
    fullband_dir = config.base.paths.output_dir / "lat" / "T1" / "roi_fullband"
    assert (fullband_dir / "roi_baseline_00.xml").is_file()
    assert instances[0].setup_calls == [{"overwrite": True}]

    # Step 02 builds shared roi_psf_gt1gev/ workspace
    r2 = run_localize(config, target)
    assert r2["status"] == "completed"
    psf_dir = config.base.paths.output_dir / "lat" / "T1" / "roi_psf_gt1gev"
    assert (psf_dir / "roi_localized_00.xml").is_file()

    # Step 03 REUSES roi_psf_gt1gev/ via setup(overwrite=False) + load_roi("roi_localized.npy")
    r3 = run_extension(config, target)
    assert r3["status"] == "completed"
    gta_ext = instances[2]
    assert gta_ext.workdir == psf_dir
    assert gta_ext.setup_calls == [{"overwrite": False}]
    assert len(gta_ext.load_roi_calls) == 1 and "roi_localized.npy" in gta_ext.load_roi_calls[0]
    assert gta_ext.optimize_calls == 0
    assert (config.base.paths.output_dir / "lat" / "T1" / "03_extension" / "gt1gev" / "ext_radialgaussian.fits").is_file()

    # Step 04 REUSES roi_fullband/ via setup(overwrite=False) + load_roi("roi_baseline.npy")
    r4 = run_spectrum(config, target)
    assert r4["status"] == "completed"
    gta_spec = instances[3]
    assert gta_spec.workdir == fullband_dir
    assert gta_spec.setup_calls == [{"overwrite": False}]
    assert len(gta_spec.load_roi_calls) == 1 and "roi_baseline.npy" in gta_spec.load_roi_calls[0]
    assert gta_spec.optimize_calls == 0
    assert (fullband_dir / "roi_final_00.xml").is_file()
    assert (config.base.paths.output_dir / "lat" / "T1" / "04_spectrum" / "sed.fits").is_file()

    # Step 05 REUSES roi_fullband/ via setup(overwrite=False) + load_roi("roi_final.npy"), zero refit!
    r5 = run_tsmap(config, target)
    assert r5["status"] == "completed"
    gta_ts = instances[4]
    assert gta_ts.workdir == fullband_dir
    assert gta_ts.setup_calls == [{"overwrite": False}]
    assert len(gta_ts.load_roi_calls) == 1 and "roi_final.npy" in gta_ts.load_roi_calls[0]
    assert gta_ts.optimize_calls == 0
    assert gta_ts.fit_calls == []
    assert (config.base.paths.output_dir / "lat" / "T1" / "05_tsmap" / "residual_idx2.0_tsmap.fits").is_file()

    # Step 06 loads roi_final via load_xml(stem), keeps diffuse frozen at loaded values, and cleans chunk FITS
    r6 = run_lightcurve(config, target, in_process=True)
    assert r6["status"] == "completed"
    gta_lc = instances[5]
    assert gta_lc.load_xml_calls == [str(fullband_dir / "roi_final")]
    assert gta_lc.roi.get_source_by_name("galdiff")["param_values"] == [1.173]
    assert gta_lc.roi.get_source_by_name("galdiff")["free_pars"] == set()
    chunk_dir = config.base.paths.output_dir / "lat" / "T1" / "06_lightcurve" / "band_100mev" / "chunks" / "c000"
    assert (chunk_dir / "chunk_result.json").is_file()
    assert not (chunk_dir / "ft1_00.fits").exists()
    assert not (chunk_dir / "srcmap_00.fits").exists()

    # Verify TargetState recorded shared workspace metadata cleanly
    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.workspaces["fullband"]["roi_final_xml"] == str(fullband_dir / "roi_final_00.xml")
    assert state.workspaces["psf_primary"]["roi_localized_xml"] == str(psf_dir / "roi_localized_00.xml")


def test_cli_explicit_external_roi_flags_and_overrides(tmp_path: Path) -> None:
    config = _write_configs(tmp_path)
    parser = build_parser()

    args_lc = parser.parse_args(
        [
            "lat",
            "lightcurve",
            "-c",
            str(config.lat_config_path),
            "--roi-xml",
            "/tmp/custom_roi_00.xml",
            "--free-galdiff",
            "--free-isodiff",
            "--keep-chunks",
            "--no-reuse-workspaces",
        ]
    )
    assert args_lc.roi_xml == Path("/tmp/custom_roi_00.xml")
    assert args_lc.free_galdiff is True
    assert args_lc.free_isodiff is True
    assert args_lc.keep_chunks is True
    assert args_lc.no_reuse_workspaces is True

    updated = apply_lat_cli_overrides(
        config,
        reuse_workspaces=False,
        step_key="lightcurve",
        input_roi_xml=args_lc.roi_xml,
        free_galdiff_norm=True,
        free_isodiff_norm=True,
        cleanup_chunks=False,
    )
    assert updated.common.reuse_workspaces is False
    assert updated.lightcurve.input_roi_xml == "/tmp/custom_roi_00.xml"
    assert updated.lightcurve.free_galdiff_norm is True
    assert updated.lightcurve.free_isodiff_norm is True
    assert updated.lightcurve.cleanup_chunks is False

    args_ts = parser.parse_args(
        [
            "lat",
            "tsmap",
            "-c",
            str(config.lat_config_path),
            "--roi-dir",
            "/tmp/my_ws",
            "--roi-name",
            "roi_custom",
            "--roi-xml",
            "/tmp/override_00.xml",
        ]
    )
    updated_ts = apply_lat_cli_overrides(
        config,
        step_key="tsmap",
        input_roi_dir=args_ts.roi_dir,
        input_roi_name=args_ts.roi_name,
        input_roi_xml=args_ts.roi_xml,
    )
    assert updated_ts.tsmap.input_roi_dir == "/tmp/my_ws"
    assert updated_ts.tsmap.input_roi_name == "roi_custom"
    assert updated_ts.tsmap.input_roi_xml == "/tmp/override_00.xml"
