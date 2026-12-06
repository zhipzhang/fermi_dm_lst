"""Unit tests for Stage 2 Step 05 (``05_tsmap``)."""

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
from astropy.io import fits
from astropy.wcs import WCS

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
    run_tsmap,
    save_target_state,
)


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")


def _write_test_configs(
    tmp_path: Path,
    *,
    residual_index: float = 2.0,
    target_indices: tuple[float, ...] = (1.6, 1.8, 2.0, 2.2, 2.4),
    max_kernel_radius_deg: float = 3.0,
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

    indices_toml = ", ".join(str(idx) for idx in target_indices)
    lat_cfg = tmp_path / "lat.toml"
    lat_cfg.write_text(
        f"""
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"

[lat.tsmap]
residual_index = {residual_index}
target_indices = [{indices_toml}]
max_kernel_radius_deg = {max_kernel_radius_deg}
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
    with_saved_spectrum: bool = True,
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

    if with_saved_spectrum:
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
    return added_sources


class _FakeROI:
    def __init__(self, sources: list[dict[str, Any]]) -> None:
        self.sources = sources

    def get_source_by_name(self, name: str) -> dict[str, Any]:
        for source in self.sources:
            if source["name"] == name:
                return source
        raise KeyError(name)


class _FakeWcsMap:
    def __init__(self, data: np.ndarray, wcs: WCS) -> None:
        self.data = data
        self.geom = types.SimpleNamespace(wcs=wcs)


def _make_tsmap_wcs(center_ra: float = 10.05, center_dec: float = 20.04) -> WCS:
    wcs = WCS(naxis=2)
    wcs.wcs.crpix = [6.0, 6.0]
    wcs.wcs.cdelt = [-0.1, 0.1]
    wcs.wcs.crval = [center_ra, center_dec]
    wcs.wcs.ctype = ["RA---AIT", "DEC--AIT"]
    return wcs


def _write_tsmap_fits(
    fits_path: Path,
    *,
    ts_data: np.ndarray,
    sqrt_ts_data: np.ndarray,
    wcs: WCS,
) -> None:
    primary = fits.PrimaryHDU(data=ts_data.astype(np.float32), header=wcs.to_header())
    sqrt_hdu = fits.ImageHDU(
        data=sqrt_ts_data.astype(np.float32), header=wcs.to_header(), name="SQRT_TS_MAP"
    )
    fits.HDUList([primary, sqrt_hdu]).writeto(fits_path, overwrite=True)


def _install_fake_gtanalysis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    fit_responses: list[dict[str, Any]] | None = None,
    initial_ra: float = 10.0,
    initial_dec: float = 20.0,
    initial_spatial_model: str = "PointSource",
    initial_spatial_width: float | None = None,
    spectrum_error: Exception | None = None,
    include_map_objects: bool = True,
    map_center_ra: float = 10.05,
    map_center_dec: float = 20.04,
) -> list[Any]:
    instances: list[Any] = []
    remaining_fit = list(
        fit_responses
        or [{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -5000.0}]
    )

    class _FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.outdir = self.yaml_path.parent
            self.logging = logging
            self.call_order: list[str] = []
            self.setup_calls: list[dict[str, Any]] = []
            self.morphology_calls: list[dict[str, Any]] = []
            self.spectrum_calls: list[dict[str, Any]] = []
            self.optimize_calls = 0
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.fit_calls: list[dict[str, Any]] = []
            self.tsmap_calls: list[dict[str, Any]] = []
            target_entry: dict[str, Any] = {
                "name": "FL16Y J0000.0+0000",
                "ra": initial_ra,
                "dec": initial_dec,
                "SpatialModel": initial_spatial_model,
                "SpatialWidth": initial_spatial_width,
                "ts": 150.0,
                "SpectrumType": "PowerLaw",
                "spectral_pars": {
                    "Prefactor": {"value": 1.2e-12, "scale": 1.0},
                    "Index": {"value": -2.1, "scale": 1.0},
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

        def set_source_spectrum(
            self,
            name: str,
            *,
            spectrum_type: str,
            spectrum_pars: dict[str, Any],
            update_source: bool = True,
        ) -> None:
            self.call_order.append("set_source_spectrum")
            if spectrum_error is not None:
                raise spectrum_error
            self.spectrum_calls.append(
                {
                    "name": name,
                    "spectrum_type": spectrum_type,
                    "spectrum_pars": dict(spectrum_pars),
                    "update_source": update_source,
                }
            )
            src = self.roi.get_source_by_name(name)
            src["SpectrumType"] = spectrum_type
            src["spectral_pars"] = dict(spectrum_pars)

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

        def tsmap(self, prefix: str = "", **kwargs: Any) -> dict[str, Any]:
            self.call_order.append(f"tsmap:{prefix}")
            self.tsmap_calls.append({"prefix": prefix, **kwargs})

            model = kwargs.get("model") or {}
            index = float(model.get("Index", 2.0))
            map_name = f"{prefix}_pointsource_powerlaw_{index:.2f}"
            fits_name = f"{map_name}_tsmap.fits"
            fits_path = self.outdir / fits_name
            npy_path = self.outdir / f"{map_name}_tsmap.npy"

            wcs = _make_tsmap_wcs(center_ra=map_center_ra, center_dec=map_center_dec)
            ts_data = np.full((11, 11), -0.5, dtype=float)
            if kwargs.get("exclude") is None:
                # Residual peak away from center: (iy=2, ix=7)
                ts_data[2, 7] = 12.25
            else:
                # Target peak at center pixel (iy=5, ix=5), scaled with index.
                ts_data[5, 5] = 100.0 + 10.0 * index
            sqrt_ts_data = np.where(ts_data >= 0.0, np.sqrt(np.maximum(ts_data, 0.0)), np.nan)

            if kwargs.get("write_fits", True):
                _write_tsmap_fits(fits_path, ts_data=ts_data, sqrt_ts_data=sqrt_ts_data, wcs=wcs)
            if kwargs.get("write_npy", True):
                np.save(npy_path, {"name": map_name, "file": fits_name})

            payload: dict[str, Any] = {
                "name": map_name,
                "file": fits_name,
                "loglike": np.float64(-5000.0 + index),
            }
            if include_map_objects:
                payload["ts"] = _FakeWcsMap(ts_data, wcs)
                payload["sqrt_ts"] = _FakeWcsMap(sqrt_ts_data, wcs)
            return payload

    fake_fermipy = types.ModuleType("fermipy")
    fake_gtanalysis = types.ModuleType("fermipy.gtanalysis")
    fake_gtanalysis.GTAnalysis = _FakeGTAnalysis  # type: ignore[attr-defined]
    fake_fermipy.gtanalysis = fake_gtanalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_gtanalysis)
    return instances


def test_run_tsmap_happy_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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

    result = run_tsmap(config, target)
    assert result["status"] == "completed"
    assert len(instances) == 1
    gta = instances[0]

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "05_tsmap"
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
    assert len(gta.spectrum_calls) == 1
    assert gta.spectrum_calls[0]["spectrum_type"] == "LogParabola"
    assert gta.spectrum_calls[0]["update_source"] is True
    assert gta.call_order == [
        "setup",
        "set_source_morphology",
        "set_source_spectrum",
        "optimize",
        "fit",
        "tsmap:residual_idx2.0",
        "tsmap:target_idx1.6",
        "tsmap:target_idx1.8",
        "tsmap:target_idx2.0",
        "tsmap:target_idx2.2",
        "tsmap:target_idx2.4",
    ]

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

    assert len(gta.tsmap_calls) == 6
    residual_call = gta.tsmap_calls[0]
    assert residual_call["prefix"] == "residual_idx2.0"
    assert residual_call["model"] == {"Index": 2.0, "SpatialModel": "PointSource"}
    assert residual_call["exclude"] is None
    assert residual_call["max_kernel_radius"] == 3.0
    assert residual_call["write_fits"] is True
    assert residual_call["write_npy"] is True
    assert residual_call["make_plots"] is False

    for idx, call in zip((1.6, 1.8, 2.0, 2.2, 2.4), gta.tsmap_calls[1:], strict=True):
        assert call["prefix"] == f"target_idx{idx:.1f}"
        assert call["model"] == {"Index": idx, "SpatialModel": "PointSource"}
        assert call["exclude"] == ["FL16Y J0000.0+0000"]
        assert call["max_kernel_radius"] == 3.0
        assert call["write_fits"] is True
        assert call["write_npy"] is True
        assert call["make_plots"] is False

    # Verify WCS peak extraction for residual (iy=2, ix=7) and target (5, 5).
    expected_wcs = _make_tsmap_wcs(center_ra=10.05, center_dec=20.04)
    res_sky = expected_wcs.pixel_to_world(7.0, 2.0).icrs
    assert result["residual"]["peak_ts"] == pytest.approx(12.25)
    assert result["residual"]["peak_sqrt_ts"] == pytest.approx(3.5)
    assert result["residual"]["peak_ra"] == pytest.approx(float(res_sky.ra.deg) % 360.0)
    assert result["residual"]["peak_dec"] == pytest.approx(float(res_sky.dec.deg))
    assert Path(result["outputs"]["residual_tsmap_fits"]).is_file()

    assert list(result["target_maps"].keys()) == [
        "target_idx1.6",
        "target_idx1.8",
        "target_idx2.0",
        "target_idx2.2",
        "target_idx2.4",
    ]
    for idx in (1.6, 1.8, 2.0, 2.2, 2.4):
        key = f"target_idx{idx:.1f}"
        entry = result["target_maps"][key]
        assert entry["peak_ts"] == pytest.approx(100.0 + 10.0 * idx)
        assert entry["peak_sqrt_ts"] == pytest.approx((100.0 + 10.0 * idx) ** 0.5)
        assert entry["peak_ra"] == pytest.approx(10.05, abs=1e-6)
        assert entry["peak_dec"] == pytest.approx(20.04, abs=1e-6)
        assert Path(result["outputs"]["target_tsmaps"][key]["fits"]).is_file()

    tsmap_json = json.loads((step_dir / "tsmap.json").read_text(encoding="utf-8"))
    assert tsmap_json == result

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["05_tsmap"]["status"] == "completed"
    assert state.tsmap["residual"]["peak_ts"] == pytest.approx(12.25)
    assert state.tsmap["target_indices"] == [1.6, 1.8, 2.0, 2.2, 2.4]
    assert state.tsmap["residual_tsmap_fits"] == result["outputs"]["residual_tsmap_fits"]
    assert state.tsmap["tsmap_json"] == str(step_dir / "tsmap.json")


def test_run_tsmap_extended_morphology_and_fits_fallback(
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
        with_saved_spectrum=False,
    )

    # Omit in-memory map objects so peak TS/sqrt_ts/RA/Dec come straight from FITS+WCS on disk.
    instances = _install_fake_gtanalysis(
        monkeypatch,
        initial_ra=10.0,
        initial_dec=20.0,
        initial_spatial_model="PointSource",
        include_map_objects=False,
        map_center_ra=10.12,
        map_center_dec=20.11,
    )
    result = run_tsmap(config, target)
    assert result["applied_spectrum"] == {"applied_spectrum": False, "spectrum_type": None}
    assert result["position"] == {"ra": 10.12, "dec": 20.11}
    assert instances[0].morphology_calls == [
        {
            "name": "FL16Y J0000.0+0000",
            "spatial_model": "RadialGaussian",
            "spatial_pars": {"ra": 10.12, "dec": 20.11, "SpatialWidth": 0.18},
            "update_source": True,
        }
    ]
    assert result["target_maps"]["target_idx2.0"]["peak_ts"] == pytest.approx(120.0)
    assert result["target_maps"]["target_idx2.0"]["peak_sqrt_ts"] == pytest.approx(
        120.0**0.5, rel=1e-5
    )
    assert result["target_maps"]["target_idx2.0"]["peak_ra"] == pytest.approx(10.12, abs=1e-5)
    assert result["target_maps"]["target_idx2.0"]["peak_dec"] == pytest.approx(20.11, abs=1e-5)


def test_run_tsmap_saved_spectrum_failure_records_failed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config, with_saved_spectrum=True)

    _install_fake_gtanalysis(
        monkeypatch,
        spectrum_error=ValueError("incompatible saved spectrum"),
    )

    with pytest.raises(RuntimeError, match="Failed to apply saved spectrum"):
        run_tsmap(config, target)

    tsmap_json = json.loads(
        (config.base.paths.output_dir / "lat" / "T1" / "05_tsmap" / "tsmap.json").read_text(
            encoding="utf-8"
        )
    )
    assert tsmap_json["status"] == "failed"
    assert "RuntimeError:" in tsmap_json["error"]

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["05_tsmap"]["status"] == "failed"
    assert state.tsmap == {}


def test_run_tsmap_cache_skip_invalidation_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_prior_steps_state(config)

    first_instances = _install_fake_gtanalysis(monkeypatch)
    first_result = run_tsmap(config, target)
    assert len(first_instances) == 1

    # Second call without overwrite must return cached result without instantiating GTAnalysis.
    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not be called when step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_tsmap(config, target) == first_result

    # Deleting config.yaml, residual FITS, or any target FITS must invalidate cache.
    for path_to_delete in (
        Path(first_result["outputs"]["config_yaml"]),
        Path(first_result["outputs"]["residual_tsmap_fits"]),
        Path(first_result["outputs"]["target_tsmaps"]["target_idx1.6"]["fits"]),
        Path(first_result["outputs"]["target_tsmaps"]["target_idx2.4"]["fits"]),
    ):
        path_to_delete.unlink()
        rebuilt = _install_fake_gtanalysis(monkeypatch)
        first_result = run_tsmap(config, target)
        assert len(rebuilt) == 1, f"Expected cache miss after deleting {path_to_delete}"

    # Changing configured target_indices must invalidate cache (subset, value, or rounding).
    for new_indices in ((1.6, 2.0, 2.4), (1.6, 1.8, 2.0, 2.2, 2.5), (1.6, 1.8, 2.0, 2.2, 2.45)):
        changed_cfg = replace(config, tsmap=replace(config.tsmap, target_indices=new_indices))
        rebuilt_idx = _install_fake_gtanalysis(monkeypatch)
        changed_result = run_tsmap(changed_cfg, target)
        assert len(rebuilt_idx) == 1, f"Expected cache miss for target_indices={new_indices}"
        assert changed_result["target_indices"] == list(new_indices)

    # Distinct closely spaced indices in the same run must never collide and must cache cleanly.
    close_cfg = replace(config, tsmap=replace(config.tsmap, target_indices=(2.0, 2.05)))
    rebuilt_close = _install_fake_gtanalysis(monkeypatch)
    close_result = run_tsmap(close_cfg, target)
    assert len(rebuilt_close) == 1
    assert set(close_result["target_maps"].keys()) == {"target_idx2.0", "target_idx2.05"}
    assert (
        close_result["outputs"]["target_tsmaps"]["target_idx2.0"]["fits"]
        != close_result["outputs"]["target_tsmaps"]["target_idx2.05"]["fits"]
    )
    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_tsmap(close_cfg, target) == close_result

    # Changing residual_index must also invalidate cache.
    res_changed_cfg = replace(changed_cfg, tsmap=replace(changed_cfg.tsmap, residual_index=2.3))
    rebuilt_res = _install_fake_gtanalysis(monkeypatch)
    res_changed_result = run_tsmap(res_changed_cfg, target)
    assert len(rebuilt_res) == 1
    assert res_changed_result["residual_index"] == 2.3

    # overwrite=True forces rerun even when cache is valid.
    overwrite_instances = _install_fake_gtanalysis(monkeypatch)
    overwrite_cfg = replace(res_changed_cfg, common=replace(res_changed_cfg.common, overwrite=True))
    run_tsmap(overwrite_cfg, target)
    assert len(overwrite_instances) == 1


def test_tsmap_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.tsmap; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
