"""Unit tests for Stage 2 Step 03 (``03_extension``)."""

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
    run_extension,
    save_target_state,
)
from fermi_dm_lst.lat.steps.extension import _select_best_morphology


def _populate_diffuse_dir(directory: Path, irfs: str = "P8R3_SOURCE_V3") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")
    for psf_idx in range(4):
        (directory / f"iso_{irfs}_PSF{psf_idx}_v1.txt").write_text(
            f"iso_psf{psf_idx}", encoding="utf-8"
        )


def _write_test_configs(
    tmp_path: Path,
    *,
    fit_position: bool = False,
    run_full_band_check: bool = False,
    ts_ext_threshold: float = 16.0,
    baseline_emax_mev: float = 1000000.0,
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

    lat_cfg = tmp_path / "lat.toml"
    lat_cfg.write_text(
        f"""
[project]
base_config = "config.toml"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"

[lat.baseline]
energy_min_mev = 100.0
energy_max_mev = {baseline_emax_mev}

[lat.extension]
fit_position = {"true" if fit_position else "false"}
run_full_band_check = {"true" if run_full_band_check else "false"}
ts_ext_threshold = {ts_ext_threshold}
free_neighbor_radius_deg = 3.0
free_neighbor_min_ts = 9.0
width_min_deg = 0.01
width_max_deg = 1.0
width_nsteps = 21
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


def _seed_localized_state(
    config: LatWorkflowConfig,
    *,
    loc_ra: float = 10.05,
    loc_dec: float = 20.04,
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
    state.record_step("01_baseline", "completed")
    state.record_step("02_localize", "completed")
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


def _make_extension_payload(
    *,
    name: str = "FL16Y J0000.0+0000",
    ext: float | None = 0.18,
    ts_ext: float | None = 22.4,
    ra: float = 10.08,
    dec: float = 20.07,
    file_path: str | None = None,
) -> dict[str, Any]:
    return {
        "name": name,
        "ext": np.float64(ext) if ext is not None else np.nan,
        "ext_err": np.float64(0.03),
        "ext_err_lo": np.float64(0.025),
        "ext_err_hi": np.float64(0.035),
        "ext_ul95": np.float64(0.24),
        "ts_ext": np.float64(ts_ext) if ts_ext is not None else np.nan,
        "loglike_ptsrc": np.float64(-5000.0),
        "loglike_ext": np.float64(-4988.8),
        "loglike_init": np.float64(-5001.0),
        "loglike_base": np.float64(-5000.0),
        "width": np.array([0.01, 0.1, 1.0]),
        "dloglike": np.array([0.0, 11.2, -4.0]),
        "loglike": np.array([-5000.0, -4988.8, -5004.0]),
        "ra": np.float64(ra),
        "dec": np.float64(dec),
        "file": file_path,
        "tsmap": np.zeros((4, 4)),  # Must not leak raw ndarray into JSON.
    }


def _install_fake_gtanalysis(
    monkeypatch: pytest.MonkeyPatch,
    *,
    extension_responses: list[dict[str, Any] | Exception],
    fit_responses: list[dict[str, Any]] | None = None,
    initial_ra: float = 10.0,
    initial_dec: float = 20.0,
    initial_spatial_model: str = "PointSource",
) -> list[Any]:
    instances: list[Any] = []
    remaining_ext = list(extension_responses)
    remaining_fit = list(
        fit_responses
        or [
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -5000.0}
            for _ in range(max(1, len(remaining_ext)))
        ]
    )

    class _FakeGTAnalysis:
        def __init__(self, yaml_path: str, logging: dict[str, Any] | None = None) -> None:
            self.yaml_path = Path(yaml_path)
            self.outdir = self.yaml_path.parent
            self.logging = logging
            self.call_order: list[str] = []
            self.setup_calls: list[dict[str, Any]] = []
            self.morphology_calls: list[dict[str, Any]] = []
            self.optimize_calls = 0
            self.free_sources_calls: list[dict[str, Any]] = []
            self.free_source_calls: list[dict[str, Any]] = []
            self.fit_calls: list[dict[str, Any]] = []
            self.extension_calls: list[tuple[str, dict[str, Any]]] = []
            self.roi = _FakeROI(
                [
                    {
                        "name": "FL16Y J0000.0+0000",
                        "ra": initial_ra,
                        "dec": initial_dec,
                        "SpatialModel": initial_spatial_model,
                        "ts": 120.0,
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

        def extension(self, name: str, **kwargs: Any) -> dict[str, Any]:
            self.call_order.append(f"extension:{kwargs.get('spatial_model')}")
            self.extension_calls.append((name, kwargs))
            response = remaining_ext.pop(0)
            if isinstance(response, Exception):
                raise response
            outfile = kwargs.get("outfile")
            stem = Path(str(outfile)).stem if outfile else f"ext_{name.lower().replace(' ', '_')}"
            if kwargs.get("write_fits"):
                (self.outdir / f"{stem}.fits").write_text("fits", encoding="utf-8")
            if kwargs.get("write_npy"):
                (self.outdir / f"{stem}.npy").write_text("npy", encoding="utf-8")
            return dict(response)

    fake_fermipy = types.ModuleType("fermipy")
    fake_gtanalysis = types.ModuleType("fermipy.gtanalysis")
    fake_gtanalysis.GTAnalysis = _FakeGTAnalysis  # type: ignore[attr-defined]
    fake_fermipy.gtanalysis = fake_gtanalysis  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.gtanalysis", fake_gtanalysis)
    return instances


def test_run_extension_happy_path_and_full_band(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(
        tmp_path,
        fit_position=False,
        run_full_band_check=True,
        baseline_emax_mev=100000.0,
    )
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    instances = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            # Primary (>1 GeV): RadialGaussian wins over RadialDisk
            _make_extension_payload(ext=0.18, ts_ext=24.5, file_path="ext_gauss_gt1gev.fits"),
            _make_extension_payload(ext=0.22, ts_ext=19.1, file_path="ext_disk_gt1gev.fits"),
            # Full-band check
            _make_extension_payload(ext=0.17, ts_ext=26.0, file_path="ext_gauss_fb.fits"),
            _make_extension_payload(ext=0.20, ts_ext=20.5, file_path="ext_disk_fb.fits"),
        ],
        fit_responses=[
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -5000.0},
            {"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -6000.0},
        ],
        initial_ra=10.0,
        initial_dec=20.0,
    )

    result = run_extension(config, target)
    assert result["status"] == "completed"
    assert len(instances) == 2

    step_dir = config.base.paths.output_dir / "lat" / "T1" / "03_extension"
    primary_yaml = step_dir / "gt1gev" / "config.yaml"
    fb_yaml = step_dir / "full_band" / "config.yaml"
    assert primary_yaml.is_file()
    assert fb_yaml.is_file()

    primary_text = primary_yaml.read_text(encoding="utf-8")
    assert "components:" in primary_text
    for psf_idx, evtype in enumerate((4, 8, 16, 32)):
        assert f"evtype: {evtype}" in primary_text
        assert f"iso_P8R3_SOURCE_V3_PSF{psf_idx}_v1.txt" in primary_text
    assert "PS J0010.0+0100" in primary_text
    assert "ra: 10.05" in primary_text
    assert "dec: 20.04" in primary_text
    assert "emin: 1000.0" in primary_text
    assert "emax: 1000000.0" in primary_text
    assert "binsz: 0.05" in primary_text

    fb_text = fb_yaml.read_text(encoding="utf-8")
    assert "emin: 100.0" in fb_text
    assert "emax: 100000.0" in fb_text
    assert "PS J0010.0+0100" in fb_text

    for gta in instances:
        assert gta.setup_calls == [{"overwrite": True}]
        assert gta.morphology_calls == [
            {
                "name": "FL16Y J0000.0+0000",
                "spatial_model": "PointSource",
                "spatial_pars": {"ra": 10.05, "dec": 20.04},
                "update_source": True,
            }
        ]
        # set_source_morphology must precede optimize().
        assert gta.call_order[:3] == ["setup", "set_source_morphology", "optimize"]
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
        assert [call[1]["spatial_model"] for call in gta.extension_calls] == [
            "RadialGaussian",
            "RadialDisk",
        ]
        for ext_name, ext_kwargs in gta.extension_calls:
            assert ext_name == "FL16Y J0000.0+0000"
            assert ext_kwargs["fit_position"] is False
            assert ext_kwargs["width_min"] == 0.01
            assert ext_kwargs["width_max"] == 1.0
            assert ext_kwargs["width_nstep"] == 21
            assert ext_kwargs["free_background"] is False
            assert ext_kwargs["update"] is False
            assert ext_kwargs["make_plots"] is False
            assert ext_kwargs["write_fits"] is True
            assert ext_kwargs["write_npy"] is True

    assert result["position"] == {"ra": 10.05, "dec": 20.04}
    assert result["fit_position"] is False
    assert result["best_position"] is None
    assert result["ts_ext_threshold"] == 16.0
    assert result["is_extended"] is True
    assert result["spatial_model"] == "RadialGaussian"
    assert result["spatial_width"] == pytest.approx(0.18)
    assert result["ts_ext"] == pytest.approx(24.5)
    assert len(result["models"]) == 2
    assert "tsmap" not in result["models"][0]
    assert result["models"][0]["width"] == [0.01, 0.1, 1.0]
    assert result["full_band"]["energy_min_mev"] == pytest.approx(100.0)
    assert result["full_band"]["energy_max_mev"] == pytest.approx(100000.0)
    assert result["full_band"]["is_extended"] is True
    assert result["full_band"]["spatial_model"] == "RadialGaussian"

    ext_json = json.loads((step_dir / "extension.json").read_text(encoding="utf-8"))
    assert ext_json["status"] == "completed"
    assert ext_json["spatial_model"] == "RadialGaussian"

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["03_extension"]["status"] == "completed"
    assert state.active_morphology() == {
        "is_extended": True,
        "spatial_model": "RadialGaussian",
        "spatial_width": pytest.approx(0.18),
    }
    assert state.active_position() == pytest.approx((10.05, 20.04))


def test_set_source_morphology_when_catalog_model_not_point_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    # Even if RA/Dec already matches localized position, a non-PointSource SpatialModel
    # must still trigger explicit set_source_morphology pinning to PointSource.
    instances = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.05, ts_ext=4.0),
            _make_extension_payload(ext=0.05, ts_ext=3.0),
        ],
        initial_ra=10.05,
        initial_dec=20.04,
        initial_spatial_model="RadialDisk",
    )
    run_extension(config, target)
    assert len(instances[0].morphology_calls) == 1
    assert instances[0].morphology_calls[0]["spatial_model"] == "PointSource"


def test_select_best_morphology_safety_gates() -> None:
    # Below threshold -> rejected
    assert _select_best_morphology(
        [{"spatial_model": "RadialGaussian", "ts_ext": 15.9, "ext": 0.2}],
        ts_ext_threshold=16.0,
    ) == (False, "PointSource", None, 15.9)

    # ts_ext >= threshold, but ext == 0.0 or None -> rejected
    assert _select_best_morphology(
        [
            {"spatial_model": "RadialGaussian", "ts_ext": 25.0, "ext": 0.0},
            {"spatial_model": "RadialDisk", "ts_ext": 22.0, "ext": None},
        ],
        ts_ext_threshold=16.0,
    ) == (False, "PointSource", None, 25.0)

    # Highest qualifying ts_ext wins; non-qualifying higher ts_ext is ignored for promotion
    assert _select_best_morphology(
        [
            {"spatial_model": "RadialGaussian", "ts_ext": 18.0, "ext": 0.12},
            {"spatial_model": "RadialDisk", "ts_ext": 30.0, "ext": 0.0},
        ],
        ts_ext_threshold=16.0,
    ) == (True, "RadialGaussian", 0.12, 18.0)

    # Non-finite ts_ext -> rejected cleanly
    assert _select_best_morphology(
        [{"spatial_model": "RadialGaussian", "ts_ext": float("nan"), "ext": 0.2}],
        ts_ext_threshold=16.0,
    ) == (False, "PointSource", None, None)


@pytest.mark.parametrize(
    ("gauss_ext", "gauss_ts", "disk_ext", "disk_ts"),
    [
        (0.20, 12.0, 0.15, 10.0),  # ts_ext below threshold
        (0.0, 25.0, 0.0, 21.0),  # zero width even with ts_ext >= 16
        (None, 28.0, None, 18.0),  # non-finite width even with ts_ext >= 16
    ],
)
def test_run_extension_safety_gates_reject_promotion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    gauss_ext: float | None,
    gauss_ts: float,
    disk_ext: float | None,
    disk_ts: float,
) -> None:
    config = _write_test_configs(tmp_path, fit_position=True, ts_ext_threshold=16.0)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=gauss_ext, ts_ext=gauss_ts, ra=10.2, dec=20.2),
            _make_extension_payload(ext=disk_ext, ts_ext=disk_ts, ra=10.3, dec=20.3),
        ],
    )
    result = run_extension(config, target)
    assert result["is_extended"] is False
    assert result["spatial_model"] == "PointSource"
    assert result["spatial_width"] is None
    assert result["ts_ext"] == pytest.approx(max(gauss_ts, disk_ts))
    assert result["best_position"] is None

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.active_morphology() == {
        "is_extended": False,
        "spatial_model": "PointSource",
        "spatial_width": None,
    }
    assert state.active_position() == pytest.approx((10.05, 20.04))


def test_run_extension_fit_position_propagates_without_feedback_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, fit_position=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.14, ts_ext=19.0, ra=10.11, dec=20.09),
            _make_extension_payload(ext=0.21, ts_ext=27.5, ra=10.12, dec=20.11),
        ],
    )
    first_result = run_extension(config, target)
    assert first_result["is_extended"] is True
    assert first_result["spatial_model"] == "RadialDisk"
    assert first_result["best_position"] == pytest.approx({"ra": 10.12, "dec": 20.11})

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.active_position() == pytest.approx((10.12, 20.11))
    assert state.active_position(include_extension=False) == pytest.approx((10.05, 20.04))
    assert state.active_morphology() == {
        "is_extended": True,
        "spatial_model": "RadialDisk",
        "spatial_width": pytest.approx(0.21),
        "ra": pytest.approx(10.12),
        "dec": pytest.approx(20.11),
    }

    # Rerunning 03_extension with overwrite=True must pin to 02_localize (10.05, 20.04),
    # NEVER feeding the previous extended centroid (10.12, 20.11) back into 03_extension.
    rerun_instances = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.15, ts_ext=20.0, ra=10.13, dec=20.10),
            _make_extension_payload(ext=0.22, ts_ext=28.0, ra=10.14, dec=20.12),
        ],
    )
    overwrite_cfg = replace(config, common=replace(config.common, overwrite=True))
    second_result = run_extension(overwrite_cfg, target)
    assert second_result["position"] == {"ra": 10.05, "dec": 20.04}
    assert rerun_instances[0].morphology_calls[0]["spatial_pars"] == {
        "ra": 10.05,
        "dec": 20.04,
    }
    primary_yaml_text = (
        config.base.paths.output_dir / "lat" / "T1" / "03_extension" / "gt1gev" / "config.yaml"
    ).read_text(encoding="utf-8")
    assert "ra: 10.05" in primary_yaml_text
    assert "dec: 20.04" in primary_yaml_text


def test_run_extension_cache_skip_invalidation_and_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path, run_full_band_check=True)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    first_instances = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.18, ts_ext=22.0),
            _make_extension_payload(ext=0.20, ts_ext=17.0),
            _make_extension_payload(ext=0.19, ts_ext=21.0),
            _make_extension_payload(ext=0.21, ts_ext=16.5),
        ],
        fit_responses=[
            {"fit_success": True, "fit_status": 0, "fit_quality": 3},
            {"fit_success": True, "fit_status": 0, "fit_quality": 3},
        ],
    )
    first_result = run_extension(config, target)
    assert len(first_instances) == 2

    # Second call without overwrite must return cached result without instantiating GTAnalysis.
    class _ExplodingGTAnalysis:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            raise AssertionError("GTAnalysis must not be called when step is cached.")

    sys.modules["fermipy.gtanalysis"].GTAnalysis = _ExplodingGTAnalysis  # type: ignore[attr-defined]
    assert run_extension(config, target) == first_result

    # Deleting a primary model FITS/NPY artifact invalidates cache.
    assert (
        first_result["outputs"]["models"]["RadialGaussian"]["fits"]
        != (first_result["outputs"]["models"]["RadialDisk"]["fits"])
    )
    assert all(
        call_kwargs["make_tsmap"] is False
        for inst in first_instances
        for _name, call_kwargs in inst.extension_calls
    )
    Path(first_result["outputs"]["full_band_models"]["RadialDisk"]["npy"]).unlink()
    rebuilt_fb_model = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.18, ts_ext=22.0),
            _make_extension_payload(ext=0.20, ts_ext=17.0),
            _make_extension_payload(ext=0.19, ts_ext=21.0),
            _make_extension_payload(ext=0.21, ts_ext=16.5),
        ],
        fit_responses=[
            {"fit_success": True, "fit_status": 0, "fit_quality": 3},
            {"fit_success": True, "fit_status": 0, "fit_quality": 3},
        ],
    )
    first_result = run_extension(config, target)
    assert len(rebuilt_fb_model) == 2

    # Deleting full_band/config.yaml invalidates cache even if run_full_band_check=False.
    Path(first_result["outputs"]["full_band_config_yaml"]).unlink()
    no_fb_cfg = replace(config, extension=replace(config.extension, run_full_band_check=False))
    rebuilt_no_fb = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.16, ts_ext=20.0),
            _make_extension_payload(ext=0.18, ts_ext=15.0),
        ],
    )
    no_fb_result = run_extension(no_fb_cfg, target)
    assert len(rebuilt_no_fb) == 1
    assert no_fb_result["outputs"]["full_band_config_yaml"] is None
    assert no_fb_result["outputs"]["full_band_models"] is None

    # Deleting a primary model FITS file invalidates cache.
    Path(no_fb_result["outputs"]["models"]["RadialGaussian"]["fits"]).unlink()
    rebuilt_model_fits = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.155, ts_ext=19.8),
            _make_extension_payload(ext=0.17, ts_ext=14.0),
        ],
    )
    no_fb_result = run_extension(no_fb_cfg, target)
    assert len(rebuilt_model_fits) == 1
    assert no_fb_result["spatial_width"] == pytest.approx(0.155)

    # Deleting primary config.yaml invalidates cache.
    Path(no_fb_result["outputs"]["config_yaml"]).unlink()
    rebuilt_primary = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.15, ts_ext=19.5),
            _make_extension_payload(ext=0.17, ts_ext=14.0),
        ],
    )
    rebuilt_result = run_extension(no_fb_cfg, target)
    assert len(rebuilt_primary) == 1
    assert rebuilt_result["spatial_width"] == pytest.approx(0.15)

    # overwrite=True forces a fresh run even when cache is valid.
    overwrite_instances = _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[
            _make_extension_payload(ext=0.25, ts_ext=31.0),
            _make_extension_payload(ext=0.22, ts_ext=18.0),
        ],
    )
    overwrite_cfg = replace(no_fb_cfg, common=replace(no_fb_cfg.common, overwrite=True))
    overwrite_result = run_extension(overwrite_cfg, target)
    assert len(overwrite_instances) == 1
    assert overwrite_result["spatial_width"] == pytest.approx(0.25)


def test_run_extension_prefit_failure_records_failed_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _write_test_configs(tmp_path)
    target = config.base.targets[0]
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)
    _seed_localized_state(config, loc_ra=10.05, loc_dec=20.04)

    _install_fake_gtanalysis(
        monkeypatch,
        extension_responses=[],
        fit_responses=[
            {"fit_success": False, "fit_status": 2, "fit_quality": 0},
            {"fit_success": False, "fit_status": 2, "fit_quality": 0},
        ],
    )

    with pytest.raises(RuntimeError, match="Extension pre-fit"):
        run_extension(config, target)

    ext_json = json.loads(
        (config.base.paths.output_dir / "lat" / "T1" / "03_extension" / "extension.json").read_text(
            encoding="utf-8"
        )
    )
    assert ext_json["status"] == "failed"
    assert "RuntimeError:" in ext_json["error"]

    state = read_target_state(config.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state.steps["03_extension"]["status"] == "failed"
    assert state.active_morphology()["is_extended"] is False
    assert state.active_position() == pytest.approx((10.05, 20.04))


def test_extension_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.extension; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
