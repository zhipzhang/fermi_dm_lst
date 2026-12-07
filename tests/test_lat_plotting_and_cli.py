"""Tests for Stage 2 diagnostic plotting (``lat.plotting``) and CLI (``lat.cli``)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits
from astropy.wcs import WCS

from fermi_dm_lst import cli
from fermi_dm_lst.lat import (
    LatWorkflowConfig,
    PreflightReport,
    generate_target_plots,
    load_lat_config,
    plot_lightcurves,
    plot_localization,
    plot_photons_cmaps,
    plot_sed,
    plot_tsmaps,
)
from fermi_dm_lst.lat import cli as lat_cli


def _write_two_target_configs(tmp_path: Path) -> tuple[Path, LatWorkflowConfig]:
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
ra_deg = 120.0
dec_deg = 30.0
la_palma_zmin_deg = 10.0
role = "primary_clean"

[[targets]]
id = "T2"
fl16y_name = "FL16Y J0100.0+1000"
fgl4_name = "4FGL J0100.1+1001"
ra_deg = 15.0
dec_deg = 10.0
la_palma_zmin_deg = 15.0
role = "secondary"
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
n_workers = 2
""",
        encoding="utf-8",
    )
    return lat_cfg, load_lat_config(lat_cfg)


def _write_ts_fits(
    path: Path, *, with_wcs: bool = True, ra: float = 120.0, dec: float = 30.0
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    ny, nx = 21, 21
    yy, xx = np.mgrid[0:ny, 0:nx]
    data = 25.0 * np.exp(-((xx - 10.0) ** 2 + (yy - 10.0) ** 2) / 8.0)
    if with_wcs:
        wcs = WCS(naxis=2)
        wcs.wcs.crpix = [11.0, 11.0]
        wcs.wcs.cdelt = [-0.1, 0.1]
        wcs.wcs.crval = [ra, dec]
        wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
        header = wcs.to_header()
    else:
        header = fits.Header()
    fits.PrimaryHDU(data=data, header=header).writeto(path, overwrite=True)


def _populate_step02(
    target_dir: Path,
    *,
    he_fit_success: bool = True,
    he_fit_inbounds: bool = True,
) -> None:
    step_dir = target_dir / "02_localize"
    step_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": "02_localize",
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "status": "completed",
        "ra": 120.02,
        "dec": 30.01,
        "pos_r68": 0.02,
        "pos_r95": 0.035,
        "pos_r99": 0.05,
        "pos_err_semimajor": 0.018,
        "pos_err_semiminor": 0.011,
        "pos_angle": 35.0,
        "ra_preloc": 120.0,
        "dec_preloc": 30.0,
        "primary": {
            "ra": 120.02,
            "dec": 30.01,
            "pos_err": 0.014,
            "pos_r68": 0.02,
            "pos_r95": 0.035,
            "pos_r99": 0.05,
            "pos_err_semimajor": 0.018,
            "pos_err_semiminor": 0.011,
            "pos_angle": 35.0,
            "ra_preloc": 120.0,
            "dec_preloc": 30.0,
            "fit_success": True,
            "fit_inbounds": True,
        },
        "high_energy": {
            "ra": 120.015,
            "dec": 30.012,
            "pos_r68": 0.01,
            "pos_r95": 0.018,
            "fit_success": he_fit_success,
            "fit_inbounds": he_fit_inbounds,
        },
    }
    (step_dir / "localization.json").write_text(json.dumps(payload), encoding="utf-8")


def _populate_step03(target_dir: Path, *, is_extended: bool = True) -> None:
    step_dir = target_dir / "03_extension"
    step_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "step": "03_extension",
        "target_id": "T1",
        "is_extended": is_extended,
        "spatial_model": "RadialGaussian" if is_extended else "PointSource",
        "spatial_width": 0.04 if is_extended else None,
        "position": {"ra": 120.02, "dec": 30.01},
        "best_position": {"ra": 120.021, "dec": 30.011} if is_extended else None,
    }
    (step_dir / "extension.json").write_text(json.dumps(payload), encoding="utf-8")


def _populate_step04(
    target_dir: Path,
    *,
    ul_confidence: float | None = 0.99,
    ul_ts_threshold: float = 0.0,
) -> None:
    step_dir = target_dir / "04_spectrum"
    step_dir.mkdir(parents=True, exist_ok=True)
    sed_payload: dict[str, Any] = {
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "spectrum_type": "LogParabola",
        "ul_ts_threshold": ul_ts_threshold,
        "e_min": [100.0, 1000.0, 10000.0, 100000.0],
        "e_max": [1000.0, 10000.0, 100000.0, 1000000.0],
        "e_ctr": [316.2, 3162.3, 31622.8, 316227.8],
        "ts": [0.0, 25.0, 12.0, 1.5],
        "e2dnde": [1.5e-6, 2.1e-6, 1.8e-6, 0.2e-6],
        "e2dnde_err": [0.0, 0.4e-6, 0.5e-6, 0.4e-6],
        "e2dnde_err_lo": [0.0, 0.35e-6, 0.45e-6, None],
        "e2dnde_err_hi": [0.0, 0.45e-6, 0.55e-6, None],
        "e2dnde_ul": [3.0e-6, 3.5e-6, 3.2e-6, 2.4e-6],
        "e2dnde_ul95": [2.5e-6, 3.0e-6, 2.8e-6, 2.0e-6],
        "bowtie": {
            "energies": [100.0, 1000.0, 10000.0, 100000.0],
            "dnde": [1.5e-10, 2.0e-12, 1.8e-14, 1.0e-16],
            "dnde_lo": [1.1e-10, 1.6e-12, 1.2e-14, 0.5e-16],
            "dnde_hi": [1.9e-10, 2.4e-12, 2.4e-14, 1.8e-16],
        },
    }
    if ul_confidence is not None:
        sed_payload["ul_confidence"] = ul_confidence
    (step_dir / "sed.json").write_text(json.dumps(sed_payload), encoding="utf-8")

    spec_payload = {
        "step": "04_spectrum",
        "target_id": "T1",
        "source_summary": {"spectrum_type": "LogParabola"},
        "curvature": {"ts_curv": 6.4, "lp_ts_curv": 6.4},
    }
    (step_dir / "spectrum.json").write_text(json.dumps(spec_payload), encoding="utf-8")


def _populate_step05(target_dir: Path, *, with_wcs: bool = True) -> None:
    step_dir = target_dir / "05_tsmap"
    res_fits = step_dir / "residual_idx2.0_tsmap.fits"
    tgt16_fits = step_dir / "target_idx1.6_tsmap.fits"
    tgt20_fits = step_dir / "target_idx2.0_tsmap.fits"
    _write_ts_fits(res_fits, with_wcs=with_wcs)
    _write_ts_fits(tgt16_fits, with_wcs=with_wcs)
    _write_ts_fits(tgt20_fits, with_wcs=with_wcs)

    payload = {
        "step": "05_tsmap",
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "status": "completed",
        "position": {"ra": 120.0, "dec": 30.0},
        "residual_index": 2.0,
        "residual": {
            "index": 2.0,
            "fits": str(res_fits),
            "file": res_fits.name,
            "peak_ts": 4.2,
        },
        "target_maps": {
            "target_idx1.6": {
                "index": 1.6,
                "fits": str(tgt16_fits),
                "file": tgt16_fits.name,
                "peak_ts": 25.0,
            },
            "target_idx2.0": {
                "index": 2.0,
                "fits": str(tgt20_fits),
                "file": tgt20_fits.name,
                "peak_ts": 24.5,
            },
        },
        "outputs": {
            "residual_tsmap_fits": str(res_fits),
            "target_tsmaps": {
                "target_idx1.6": {"fits": str(tgt16_fits)},
                "target_idx2.0": {"fits": str(tgt20_fits)},
            },
        },
    }
    (step_dir / "tsmap.json").write_text(json.dumps(payload), encoding="utf-8")


def _populate_step06(target_dir: Path, *, ul_confidence: float = 0.99) -> None:
    step_dir = target_dir / "06_lightcurve"
    bands_out: dict[str, dict[str, str]] = {}
    bands_meta: dict[str, dict[str, Any]] = {}
    for band_key, emin in (("band_100mev", 100.0), ("band_1gev", 1000.0)):
        band_dir = step_dir / band_key
        band_dir.mkdir(parents=True, exist_ok=True)
        band_json = band_dir / "lightcurve.json"
        ts_var = {
            "ts_var": 3.2,
            "dof": 1,
            "p_value": 0.073,
            "significance_sigma": 1.79,
        }
        chi2_var = {
            "chi2_var": 1.1,
            "dof": 1,
            "p_value": 0.294,
            "significance_sigma": 1.05,
        }
        band_payload = {
            "step": "06_lightcurve",
            "target_id": "T1",
            "source_name": "FL16Y J0000.0+0000",
            "band": band_key,
            "energy_min_mev": emin,
            "energy_max_mev": 1000000.0,
            "flux_const": 1.4e-9,
            "ul_confidence": ul_confidence,
            "ts_var": ts_var,
            "chi2_var": chi2_var,
            "bins": [
                {
                    "chunk_id": "chunk_000",
                    "tstart_met": 250000000.0,
                    "tend_met": 265000000.0,
                    "tmid_met": 257500000.0,
                    "is_upper_limit": False,
                    "flux": 1.5e-9,
                    "flux_err": 0.3e-9,
                    "flux_ul": 2.2e-9,
                },
                {
                    "chunk_id": "chunk_001",
                    "tstart_met": 265000000.0,
                    "tend_met": 280000000.0,
                    "tmid_met": 272500000.0,
                    "is_upper_limit": True,
                    "flux": 0.5e-9,
                    "flux_err": 0.4e-9,
                    "flux_ul": 2.0e-9,
                },
            ],
        }
        band_json.write_text(json.dumps(band_payload), encoding="utf-8")
        bands_out[band_key] = {"lightcurve_json": str(band_json)}
        bands_meta[band_key] = {
            "energy_min_mev": emin,
            "energy_max_mev": 1000000.0,
            "ts_var": ts_var,
            "chi2_var": chi2_var,
        }

    summary = {
        "step": "06_lightcurve",
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "status": "completed",
        "ul_confidence": ul_confidence,
        "bands": bands_meta,
        "outputs": {"bands": bands_out},
    }
    (step_dir / "lightcurve_summary.json").write_text(json.dumps(summary), encoding="utf-8")


def _populate_step07(target_dir: Path, *, with_wcs: bool = True) -> None:
    step_dir = target_dir / "07_photons"
    cmap10 = step_dir / "cmap_10gev.fits"
    cmap30 = step_dir / "cmap_30gev.fits"
    _write_ts_fits(cmap10, with_wcs=with_wcs)
    _write_ts_fits(cmap30, with_wcs=with_wcs)

    photons_json = step_dir / "high_energy_photons.json"
    photons_payload = {
        "step": "07_photons",
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "photons": [
            {
                "energy_mev": 15000.0,
                "energy_gev": 15.0,
                "ra": 120.01,
                "dec": 30.005,
                "time_met": 255000000.0,
                "target_prob": 0.85,
            },
            {
                "energy_mev": 45000.0,
                "energy_gev": 45.0,
                "ra": 119.99,
                "dec": 30.015,
                "time_met": 270000000.0,
                "target_prob": 0.96,
            },
        ],
    }
    photons_json.write_text(json.dumps(photons_payload), encoding="utf-8")

    summary_payload = {
        "step": "07_photons",
        "target_id": "T1",
        "source_name": "FL16Y J0000.0+0000",
        "status": "completed",
        "position": {"ra": 120.0, "dec": 30.0},
        "cmaps": {
            "cmap_10gev": {
                "tag": "10gev",
                "energy_min_mev": 10000.0,
                "fits": str(cmap10),
                "total_counts": 12,
            },
            "cmap_30gev": {
                "tag": "30gev",
                "energy_min_mev": 30000.0,
                "fits": str(cmap30),
                "total_counts": 4,
            },
        },
        "outputs": {
            "high_energy_photons_json": str(photons_json),
            "cmaps": {
                "cmap_10gev": {"tag": "10gev", "energy_min_mev": 10000.0, "fits": str(cmap10)},
                "cmap_30gev": {"tag": "30gev", "energy_min_mev": 30000.0, "fits": str(cmap30)},
            },
        },
    }
    (step_dir / "photons_summary.json").write_text(json.dumps(summary_payload), encoding="utf-8")


def _assert_nonempty_png(path: Path | None) -> Path:
    assert path is not None
    assert path.is_file()
    raw = path.read_bytes()
    assert raw.startswith(b"\x89PNG\r\n\x1a\n")
    assert len(raw) > 1000
    return path


def test_zero_external_dep_imports_in_subprocess() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.cli, fermi_dm_lst.lat, fermi_dm_lst.lat.cli, "
        "fermi_dm_lst.lat.plotting; "
        "forbidden = ('matplotlib', 'numpy', 'astropy', 'fermipy', 'scipy', 'yaml'); "
        "loaded = [m for m in forbidden if m in sys.modules]; "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_all_five_plotters_and_generate_target_plots(tmp_path: Path) -> None:
    _, cfg = _write_two_target_configs(tmp_path)
    target = cfg.base.get_target("T1")
    target_dir = cfg.base.paths.output_dir / "lat" / target.id
    plots_dir = target_dir / "plots"

    _populate_step02(target_dir, he_fit_success=True, he_fit_inbounds=True)
    _populate_step03(target_dir, is_extended=True)
    _populate_step04(target_dir, ul_confidence=0.99, ul_ts_threshold=0.0)
    _populate_step05(target_dir, with_wcs=True)
    _populate_step06(target_dir, ul_confidence=0.99)
    _populate_step07(target_dir, with_wcs=True)

    _assert_nonempty_png(plot_localization(target_dir, plots_dir))
    _assert_nonempty_png(plot_sed(target_dir, plots_dir))
    _assert_nonempty_png(plot_tsmaps(target_dir, plots_dir))
    _assert_nonempty_png(plot_lightcurves(target_dir, plots_dir))
    _assert_nonempty_png(plot_photons_cmaps(target_dir, plots_dir))

    summary = generate_target_plots(cfg, target)
    assert summary["target_id"] == "T1"
    assert summary["skipped"] == []
    assert set(summary["generated"].keys()) == {
        "localization",
        "sed",
        "tsmaps",
        "lightcurves",
        "photons_cmaps",
    }
    for out_path in summary["generated"].values():
        _assert_nonempty_png(Path(out_path))
    summary_file = Path(summary["plots_dir"]) / "plots_summary.json"
    assert summary_file.is_file()
    assert json.loads(summary_file.read_text(encoding="utf-8"))["target_id"] == "T1"


def test_plotter_edge_cases_and_partial_skipping(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, cfg = _write_two_target_configs(tmp_path)
    target = cfg.base.get_target("T1")
    target_dir = cfg.base.paths.output_dir / "lat" / target.id
    plots_dir = target_dir / "plots"

    # Missing steps are skipped cleanly.
    partial = generate_target_plots(cfg, target)
    assert partial["generated"] == {}
    assert partial["skipped"] == [
        "localization",
        "sed",
        "tsmaps",
        "lightcurves",
        "photons_cmaps",
    ]

    # Localization: >10 GeV contour must NOT be drawn when fit_inbounds=False.
    _populate_step02(target_dir, he_fit_success=True, he_fit_inbounds=False)
    import matplotlib.pyplot as plt

    captured_labels: list[str] = []
    orig_legend = plt.Axes.legend

    def _spy_legend(self: Any, *args: Any, **kwargs: Any) -> Any:
        _, labels = self.get_legend_handles_labels()
        captured_labels.extend(labels)
        return orig_legend(self, *args, **kwargs)

    monkeypatch.setattr(plt.Axes, "legend", _spy_legend)
    _assert_nonempty_png(plot_localization(target_dir, plots_dir))
    assert not any(">10 GeV loc" in lbl or ">10 GeV r" in lbl for lbl in captured_labels)

    # Real sed.json (no ul_confidence field) defaults cleanly to "95% UL".
    captured_labels.clear()
    _populate_step04(target_dir, ul_confidence=0.95, ul_ts_threshold=0.0)
    sed_path = target_dir / "04_spectrum" / "sed.json"
    sed_raw = json.loads(sed_path.read_text(encoding="utf-8"))
    sed_raw.pop("ul_confidence", None)
    sed_raw["ts"] = [0.0, 25.0, 12.0, -1.0]
    sed_path.write_text(json.dumps(sed_raw), encoding="utf-8")
    _assert_nonempty_png(plot_sed(target_dir, plots_dir))
    assert "95% UL" in captured_labels

    # Explicit ul_confidence=0.99 override renders dynamic "99% UL".
    captured_labels.clear()
    sed_raw["ul_confidence"] = 0.99
    sed_path.write_text(json.dumps(sed_raw), encoding="utf-8")
    _assert_nonempty_png(plot_sed(target_dir, plots_dir))
    assert "99% UL" in captured_labels
    assert "95% UL" not in captured_labels

    # Lightcurve: dynamic 99% UL label + missing photons file handled gracefully.
    captured_labels.clear()
    _populate_step06(target_dir, ul_confidence=0.99)
    _assert_nonempty_png(plot_lightcurves(target_dir, plots_dir))
    assert "99% UL" in captured_labels
    assert "95% UL" not in captured_labels

    # TS maps + photons cmaps with minimal non-celestial WCS FITS fallback.
    _populate_step05(target_dir, with_wcs=False)
    _populate_step07(target_dir, with_wcs=False)
    _assert_nonempty_png(plot_tsmaps(target_dir, plots_dir))
    _assert_nonempty_png(plot_photons_cmaps(target_dir, plots_dir))

    # Partial run with only loc+sed on a fresh target dir.
    t2 = cfg.base.get_target("T2")
    t2_dir = cfg.base.paths.output_dir / "lat" / t2.id
    _populate_step02(t2_dir)
    _populate_step04(t2_dir)
    t2_summary = generate_target_plots(cfg, t2)
    assert set(t2_summary["generated"].keys()) == {"localization", "sed"}
    assert t2_summary["skipped"] == ["tsmaps", "lightcurves", "photons_cmaps"]


def test_cli_help_and_check(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    lat_cfg_path, _ = _write_two_target_configs(tmp_path)

    proc = subprocess.run(
        [sys.executable, "-m", "fermi_dm_lst.cli", "lat", "--help"],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0
    assert "check" in proc.stdout
    assert "render" in proc.stdout
    assert "all" in proc.stdout

    monkeypatch.setattr(
        lat_cli,
        "check_lat_environment",
        lambda config, target_ids=None: PreflightReport(
            ok=True,
            target_status={
                t.id: {"ok": True, "status": "completed", "in_catalog": True}
                for t in config.base.select_targets(target_ids)
            },
            ltcube_status={"ok": True},
            catalog_checked=True,
        ),
    )
    assert cli.main(["lat", "check", "-c", str(lat_cfg_path), "-t", "T1"]) == 0
    assert "LAT preflight: OK" in capsys.readouterr().out

    monkeypatch.setattr(
        lat_cli,
        "check_lat_environment",
        lambda config, target_ids=None: PreflightReport(
            ok=False,
            errors=["missing ltcube"],
            ltcube_status={"ok": False},
        ),
    )
    assert cli.main(["lat", "check", "-c", str(lat_cfg_path)]) == 1
    assert "missing ltcube" in capsys.readouterr().out


def test_cli_render_steps_all_and_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    lat_cfg_path, cfg = _write_two_target_configs(tmp_path)
    custom_out = tmp_path / "custom_outputs"

    # Strict render fails (exit 1) when Stage 1 inputs or diffuse templates are absent.
    rc_missing = cli.main(
        [
            "lat",
            "render",
            "-c",
            str(lat_cfg_path),
            "--step",
            "baseline",
            "-t",
            "T1",
            "--output-dir",
            str(custom_out),
        ]
    )
    assert rc_missing == 1
    assert "Cannot render" in capsys.readouterr().err

    # Explicit --allow-placeholders emits warning and writes preview YAML.
    rc_placeholder = cli.main(
        [
            "lat",
            "render",
            "-c",
            str(lat_cfg_path),
            "--step",
            "baseline",
            "-t",
            "T1",
            "--output-dir",
            str(custom_out),
            "--allow-placeholders",
        ]
    )
    assert rc_placeholder == 0
    assert "placeholder" in capsys.readouterr().err.lower()

    # Populate Stage 1 manifests + diffuse templates and verify strict render fidelity!
    from fermi_dm_lst.init.manifests import (
        ExtractManifest,
        FullLtcubeRecord,
        LtcubeManifest,
        to_manifest_path,
        write_extract_manifest,
        write_ltcube_manifest,
    )

    t1_init = custom_out / "init" / "targets" / "T1"
    t1_init.mkdir(parents=True, exist_ok=True)
    ev_gti = t1_init / "T1_ev_gti.fits"
    ev_gti.write_text("ev", encoding="utf-8")
    write_extract_manifest(
        t1_init / "extract_manifest.json",
        ExtractManifest(
            target={"id": "T1"},
            time_range={"tstart_met": 250000000.0, "tend_met": 650000000.0},
            params={},
            inputs={
                "spacecraft_path": to_manifest_path(cfg.base.paths.spacecraft_file, custom_out)
            },
            outputs={"evfile_path": to_manifest_path(ev_gti, custom_out), "n_events": 100},
            status="completed",
        ),
    )
    lt_dir = custom_out / "init" / "ltcube"
    lt_dir.mkdir(parents=True, exist_ok=True)
    lt_full = lt_dir / "ltcube_full.fits"
    lt_full.write_text("lt", encoding="utf-8")
    write_ltcube_manifest(
        lt_dir / "ltcube_manifest.json",
        LtcubeManifest(
            inputs={},
            params={},
            time_range={"tstart_met": 250000000.0, "tend_met": 650000000.0},
            full_ltcube=FullLtcubeRecord(
                path=to_manifest_path(lt_full, custom_out), status="completed", n_chunks=1
            ),
            chunks=[],
        ),
    )
    diffuse_dir = tmp_path / "galdiffuse"
    diffuse_dir.mkdir(parents=True, exist_ok=True)
    (diffuse_dir / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (diffuse_dir / "iso_P8R3_SOURCE_V3_v1.txt").write_text("iso", encoding="utf-8")
    for psf_idx in range(4):
        (diffuse_dir / f"iso_P8R3_SOURCE_V3_PSF{psf_idx}_v1.txt").write_text(
            "psf", encoding="utf-8"
        )
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))

    for step_name in ("baseline", "localize", "extension", "spectrum", "tsmap"):
        rc = cli.main(
            [
                "lat",
                "render",
                "-c",
                str(lat_cfg_path),
                "--step",
                step_name,
                "-t",
                "T1",
                "--output-dir",
                str(custom_out),
            ]
        )
        assert rc == 0
        preview = custom_out / "lat" / "T1" / f"preview_{step_name}.yaml"
        assert preview.is_file()
        text = preview.read_text(encoding="utf-8")
        assert "tmin: 250000000.0" in text
        assert "tmax: 650000000.0" in text
        assert str(diffuse_dir / "gll_iem_v07.fits") in text
        if step_name in ("localize", "extension"):
            assert "components:" in text
            assert "iso_P8R3_SOURCE_V3_PSF0_v1.txt" in text
    # Default localize (compare_high_energy=True) also emits high-energy preview YAML!
    he_preview = custom_out / "lat" / "T1" / "preview_localize_high_energy.yaml"
    assert he_preview.is_file()
    he_text = he_preview.read_text(encoding="utf-8")
    assert "emin: 10000.0" in he_text
    assert "binsz: 0.025" in he_text
    capsys.readouterr()

    # Track calls and override propagation across individual steps, plot, and all.
    calls: list[tuple[str, str, bool, int, Path]] = []

    def _make_stub(name: str):
        def _stub(config: LatWorkflowConfig, target: Any) -> dict[str, Any]:
            calls.append(
                (
                    name,
                    target.id,
                    config.common.overwrite,
                    config.common.n_workers,
                    config.base.paths.output_dir,
                )
            )
            return {"status": "completed"}

        return _stub

    for step_name, attr in (
        ("baseline", "run_baseline"),
        ("localize", "run_localize"),
        ("extension", "run_extension"),
        ("spectrum", "run_spectrum"),
        ("tsmap", "run_tsmap"),
        ("lightcurve", "run_lightcurve"),
        ("photons", "run_photons"),
    ):
        monkeypatch.setattr(lat_cli, attr, _make_stub(step_name))

    monkeypatch.setattr(
        lat_cli,
        "generate_target_plots",
        lambda config, target: (
            calls.append(
                (
                    "plot",
                    target.id,
                    config.common.overwrite,
                    config.common.n_workers,
                    config.base.paths.output_dir,
                )
            ),
            {"generated": {}, "skipped": [], "plots_dir": str(config.base.paths.output_dir)},
        )[1],
    )

    # Test comma-separated and repeatable -t with overrides.
    assert (
        cli.main(
            [
                "lat",
                "baseline",
                "-c",
                str(lat_cfg_path),
                "-t",
                "T1,T2",
                "--force",
                "-j",
                "6",
                "--output-dir",
                str(custom_out),
            ]
        )
        == 0
    )
    assert calls == [
        ("baseline", "T1", True, 6, custom_out.resolve()),
        ("baseline", "T2", True, 6, custom_out.resolve()),
    ]

    calls.clear()
    for step_name in (
        "localize",
        "extension",
        "spectrum",
        "tsmap",
        "lightcurve",
        "photons",
        "plot",
    ):
        assert (
            cli.main(
                [
                    "lat",
                    step_name,
                    "-c",
                    str(lat_cfg_path),
                    "-t",
                    "T2",
                ]
            )
            == 0
        )
    assert [c[0] for c in calls] == [
        "localize",
        "extension",
        "spectrum",
        "tsmap",
        "lightcurve",
        "photons",
        "plot",
    ]
    assert all(c[1] == "T2" and c[2] is False and c[3] == 2 for c in calls)

    # Full `all` pipeline order + `--skip-plots`.
    calls.clear()
    assert cli.main(["lat", "all", "-c", str(lat_cfg_path), "-t", "T1", "-t", "T2"]) == 0
    expected_seq = [
        "baseline",
        "localize",
        "extension",
        "spectrum",
        "tsmap",
        "lightcurve",
        "photons",
        "plot",
    ]
    assert [(c[0], c[1]) for c in calls] == [
        (step, tid) for tid in ("T1", "T2") for step in expected_seq
    ]

    calls.clear()
    assert cli.main(["lat", "all", "-c", str(lat_cfg_path), "-t", "T1", "--skip-plots"]) == 0
    assert [(c[0], c[1]) for c in calls] == [(step, "T1") for step in expected_seq[:-1]]

    # Unknown target ID fails clearly.
    with pytest.raises(ValueError, match="Unknown target id 'NOPE'"):
        cli.main(["lat", "plot", "-c", str(lat_cfg_path), "-t", "NOPE"])
