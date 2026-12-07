"""Unit tests for Stage 2 Step 07 (``07_photons``)."""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from fermi_dm_lst.init.manifests import (
    ChunkRecord,
    CommandRecord,
    ExtractManifest,
    FullLtcubeRecord,
    LtcubeManifest,
    to_manifest_path,
    write_extract_manifest,
    write_ltcube_manifest,
)
from fermi_dm_lst.lat import (
    LatWorkflowConfig,
    decode_fermi_bitmask,
    load_lat_config,
    load_target_state,
    read_target_state,
    run_photons,
    save_target_state,
    step_dir_for,
)


def _write_test_configs(
    tmp_path: Path,
    *,
    spectrum_evclass: int = 128,
    spectrum_evtype: int = 3,
    srcprob_radius_deg: float = 3.0,
    table_energy_min_mev: float = 10000.0,
    table_max_angsep_deg: float = 1.0,
    table_min_prob: float = 0.0,
    cmap_energy_min_mev_list: tuple[float, ...] = (10000.0, 30000.0, 100000.0),
    cmap_width_deg: float = 2.0,
    cmap_pixel_size_deg: float = 0.05,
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

    cmap_list_toml = ", ".join(str(val) for val in cmap_energy_min_mev_list)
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
evclass = {spectrum_evclass}
evtype = {spectrum_evtype}

[lat.photons]
srcprob_energy_min_mev = 1000.0
srcprob_energy_max_mev = 1000000.0
srcprob_radius_deg = {srcprob_radius_deg}
table_energy_min_mev = {table_energy_min_mev}
table_max_angsep_deg = {table_max_angsep_deg}
table_min_prob = {table_min_prob}
cmap_energy_min_mev_list = [{cmap_list_toml}]
cmap_width_deg = {cmap_width_deg}
cmap_pixel_size_deg = {cmap_pixel_size_deg}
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
            time_range={"tstart_met": 1000.0, "tend_met": 2000.0},
            params={},
            inputs={"spacecraft_path": to_manifest_path(sc_file, output_dir)},
            outputs={"evfile_path": to_manifest_path(evfile, output_dir), "n_events": 25},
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
            time_range={"tstart_met": 1000.0, "tend_met": 2000.0},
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
                    tstart_met=1000.0,
                    tend_met=2000.0,
                    tstart_utc="2001-01-01T00:16:40Z",
                    tend_utc="2001-01-01T00:33:20Z",
                    is_full_window=True,
                    status="completed",
                    params={},
                )
            ],
        ),
    )


def _seed_spectrum_state(
    config: LatWorkflowConfig,
    *,
    loc_ra: float = 10.1,
    loc_dec: float = 20.2,
    write_roi_xml: bool = True,
    state_schema: str = "roi_final_xml",
) -> Path:
    output_dir = config.base.paths.output_dir
    target = config.base.targets[0]
    spectrum_dir = step_dir_for(output_dir, target.id, "04_spectrum")
    roi_xml = spectrum_dir / "roi_final.xml"
    if write_roi_xml:
        spectrum_dir.mkdir(parents=True, exist_ok=True)
        roi_xml.write_text(
            f'<source_library title="roi"><source name="{target.fl16y_name}"/></source_library>',
            encoding="utf-8",
        )

    state = load_target_state(output_dir, target, target.fl16y_name)
    state.localization = {
        "primary": {"ra": loc_ra, "dec": loc_dec, "fit_success": True, "fit_inbounds": True}
    }
    if state_schema == "roi_final_xml":
        state.spectrum = {"roi_final_xml": str(roi_xml)}
    elif state_schema == "outputs_roi_xml":
        state.spectrum = {"outputs": {"roi_xml": str(roi_xml)}}
    elif state_schema == "empty":
        state.spectrum = {}
    state.record_step("04_spectrum", "completed")
    save_target_state(output_dir, state)
    return roi_xml


def _msb_32x_from_mask(mask: int) -> np.ndarray:
    return np.array([bool((mask >> (31 - idx)) & 1) for idx in range(32)], dtype=bool)


def _write_srcprob_fits(
    path: Path,
    rows: list[dict[str, Any]],
    *,
    prob_col_name: str | None = "FL16Y J0000.0+0000",
) -> None:
    energies = np.array([row["energy_mev"] for row in rows], dtype=np.float64)
    ras = np.array([row["ra"] for row in rows], dtype=np.float64)
    decs = np.array([row["dec"] for row in rows], dtype=np.float64)
    times = np.array([row["time_met"] for row in rows], dtype=np.float64)
    evclasses = (
        np.stack([_msb_32x_from_mask(row["event_class"]) for row in rows])
        if rows
        else np.zeros((0, 32), dtype=bool)
    )
    evtypes = (
        np.stack([_msb_32x_from_mask(row["event_type"]) for row in rows])
        if rows
        else np.zeros((0, 32), dtype=bool)
    )

    columns = [
        fits.Column(name="ENERGY", format="D", array=energies),
        fits.Column(name="RA", format="D", array=ras),
        fits.Column(name="DEC", format="D", array=decs),
        fits.Column(name="TIME", format="D", array=times),
        fits.Column(name="EVENT_CLASS", format="32X", array=evclasses),
        fits.Column(name="EVENT_TYPE", format="32X", array=evtypes),
    ]
    if prob_col_name is not None:
        probs = np.array([row["prob"] for row in rows], dtype=np.float64)
        columns.append(fits.Column(name=prob_col_name, format="D", array=probs))

    hdu = fits.BinTableHDU.from_columns(columns, name="EVENTS")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)


def _write_cmap_fits(path: Path, npix: int, total_counts: int) -> None:
    image = np.zeros((npix, npix), dtype=np.int32)
    if total_counts > 0:
        image[npix // 2, npix // 2] = total_counts
    fits.PrimaryHDU(data=image).writeto(path, overwrite=True)


def _install_fake_fermitools(
    monkeypatch: pytest.MonkeyPatch,
    *,
    events_rows: list[dict[str, Any]],
    prob_col_name: str | None = "FL16Y J0000.0+0000",
    cmap_counts_by_emin: dict[float, int] | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    import fermi_dm_lst.lat.steps.photons as photons_mod

    calls: list[tuple[str, dict[str, Any]]] = []
    counts_map = cmap_counts_by_emin or {10000.0: 6, 30000.0: 3, 100000.0: 1}
    last_gtselect_emin: float | None = None

    def _fake_run_fermitools_app(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        nonlocal last_gtselect_emin
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"ran {tool_name}\n", encoding="utf-8")
        calls.append((tool_name, dict(params)))

        if tool_name == "gtselect":
            last_gtselect_emin = float(params["emin"])
            out_path = Path(str(params["outfile"]))
            out_path.write_text(f"gtselect emin={last_gtselect_emin}", encoding="utf-8")
        elif tool_name == "gtdiffrsp":
            assert Path(str(params["evfile"])).is_file()
        elif tool_name == "gtsrcprob":
            _write_srcprob_fits(
                Path(str(params["outfile"])),
                events_rows,
                prob_col_name=prob_col_name,
            )
        elif tool_name == "gtbin":
            npix = int(params["nxpix"])
            total_counts = counts_map.get(last_gtselect_emin or 0.0, 0)
            _write_cmap_fits(Path(str(params["outfile"])), npix=npix, total_counts=total_counts)
        else:
            raise AssertionError(f"Unexpected tool {tool_name!r}")

        return CommandRecord(
            tool=tool_name,
            params={k: str(v) for k, v in params.items()},
            command=f"{tool_name} ...",
            status="completed",
            returncode=0,
            started_at="2026-01-01T00:00:00Z",
            finished_at="2026-01-01T00:00:01Z",
            elapsed_sec=0.1,
            log_path=str(log_path),
        )

    monkeypatch.setattr(photons_mod, "run_fermitools_app", _fake_run_fermitools_app)
    return calls


def test_decode_fermi_bitmask_32x_and_int() -> None:
    source_arr = [False] * 32
    source_arr[24] = True
    assert decode_fermi_bitmask(source_arr) == 128

    sourceveto_arr = [0] * 32
    sourceveto_arr[24] = 1
    sourceveto_arr[20] = 1
    assert decode_fermi_bitmask(np.array(sourceveto_arr, dtype=bool)) == (128 | 2048)
    assert decode_fermi_bitmask(np.array(sourceveto_arr, dtype=np.uint8)) == (128 | 2048)

    # FRONT (bit 0 -> idx 31), PSF2 (bit 4 -> idx 27), EDISP1 (bit 7 -> idx 24)
    evtype_arr = [False] * 32
    evtype_arr[31] = True
    evtype_arr[27] = True
    evtype_arr[24] = True
    assert decode_fermi_bitmask(evtype_arr) == (1 | 16 | 128)

    # BACK (bit 1 -> idx 30), PSF3 (bit 5 -> idx 26), EDISP3 (bit 9 -> idx 22)
    evtype_back = [False] * 32
    evtype_back[30] = True
    evtype_back[26] = True
    evtype_back[22] = True
    assert decode_fermi_bitmask(np.array(evtype_back, dtype=bool)) == (2 | 32 | 512)

    assert decode_fermi_bitmask(0) == 0
    assert decode_fermi_bitmask(2176) == 2176
    assert decode_fermi_bitmask(np.int64(128)) == 128
    assert decode_fermi_bitmask(np.uint32(2048)) == 2048

    for invalid in (
        None,
        True,
        False,
        np.bool_(True),
        -1,
        1.5,
        "128",
        b"\x01",
        [],
        [2],
        [-1],
        [0.5],
        np.zeros((2, 32), dtype=bool),
        {"bit": 1},
    ):
        with pytest.raises(ValueError):
            decode_fermi_bitmask(invalid)


def test_run_photons_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = _write_test_configs(
        tmp_path,
        spectrum_evclass=2048,
        spectrum_evtype=1,
        srcprob_radius_deg=1.0,
        cmap_width_deg=4.0,
        cmap_pixel_size_deg=0.1,
    )
    _populate_stage1_outputs(cfg.base.paths.output_dir, cfg.base.paths.spacecraft_file)
    roi_xml = _seed_spectrum_state(cfg, loc_ra=10.1, loc_dec=20.2)

    events_rows = [
        # Highest energy (>100 GeV), SOURCEVETO + ULTRACLEANVETO, FRONT + PSF3 + EDISP2, p=0.95
        {
            "energy_mev": 150000.0,
            "ra": 10.12,
            "dec": 20.21,
            "time_met": 1200.0,
            "prob": 0.95,
            "event_class": 128 | 1024 | 2048,
            "event_type": 1 | 32 | 256,
        },
        # Tie-break energy == 35 GeV, later time (should sort AFTER time_met=1100.0)
        {
            "energy_mev": 35000.0,
            "ra": 10.15,
            "dec": 20.25,
            "time_met": 1500.0,
            "prob": 0.60,
            "event_class": 128,
            "event_type": 2 | 8 | 128,
        },
        # Tie-break energy == 35 GeV, earlier time (should sort BEFORE time_met=1500.0)
        {
            "energy_mev": 35000.0,
            "ra": 10.10,
            "dec": 20.20,
            "time_met": 1100.0,
            "prob": 0.92,
            "event_class": 128 | 2048,
            "event_type": 1 | 16 | 64,
        },
        # 15 GeV, p=0.40, BACK + PSF0 + EDISP0
        {
            "energy_mev": 15000.0,
            "ra": 10.20,
            "dec": 20.20,
            "time_met": 1300.0,
            "prob": 0.40,
            "event_class": 128,
            "event_type": 2 | 4 | 64,
        },
        # Filtered out: below table_energy_min_mev (9 GeV < 10 GeV)
        {
            "energy_mev": 9000.0,
            "ra": 10.10,
            "dec": 20.20,
            "time_met": 1050.0,
            "prob": 0.99,
            "event_class": 128,
            "event_type": 1 | 32 | 512,
        },
        # Filtered out: angsep > 1.0 deg
        {
            "energy_mev": 200000.0,
            "ra": 12.0,
            "dec": 20.20,
            "time_met": 1060.0,
            "prob": 0.99,
            "event_class": 128,
            "event_type": 1 | 32 | 512,
        },
        # Filtered out: NaN probability
        {
            "energy_mev": 50000.0,
            "ra": 10.10,
            "dec": 20.20,
            "time_met": 1070.0,
            "prob": float("nan"),
            "event_class": 128,
            "event_type": 1 | 32 | 512,
        },
        # Filtered out: NaN energy
        {
            "energy_mev": float("nan"),
            "ra": 10.10,
            "dec": 20.20,
            "time_met": 1080.0,
            "prob": 0.88,
            "event_class": 128,
            "event_type": 1 | 32 | 512,
        },
    ]

    # Case-insensitive & trailing-whitespace FITS column name fallback test
    calls = _install_fake_fermitools(
        monkeypatch,
        events_rows=events_rows,
        prob_col_name="fl16y j0000.0+0000  ",
        cmap_counts_by_emin={10000.0: 14, 30000.0: 7, 100000.0: 2},
    )

    result = run_photons(cfg, cfg.base.targets[0])

    assert [tool for tool, _ in calls] == [
        "gtselect",
        "gtdiffrsp",
        "gtsrcprob",
        "gtselect",
        "gtbin",
        "gtselect",
        "gtbin",
        "gtselect",
        "gtbin",
    ]

    expected_rad = 0.5 * math.sqrt(2.0) * 4.0 + 0.5
    sel0 = calls[0][1]
    assert sel0["ra"] == pytest.approx(10.1)
    assert sel0["dec"] == pytest.approx(20.2)
    assert sel0["rad"] == pytest.approx(expected_rad)
    assert sel0["evclass"] == 2048
    assert sel0["evtype"] == 1
    assert sel0["emin"] == 1000.0
    assert sel0["emax"] == 1000000.0

    diffrsp_params = calls[1][1]
    assert diffrsp_params["irfs"] == "P8R3_SOURCEVETO_V3"
    assert diffrsp_params["srcmdl"] == str(roi_xml)
    assert diffrsp_params["clobber"] == "yes"

    srcprob_params = calls[2][1]
    assert srcprob_params["irfs"] == "P8R3_SOURCEVETO_V3"
    assert srcprob_params["srcmdl"] == str(roi_xml)

    gtbin_params = calls[4][1]
    assert gtbin_params["algorithm"] == "CMAP"
    assert gtbin_params["nxpix"] == 40
    assert gtbin_params["nypix"] == 40
    assert gtbin_params["binsz"] == pytest.approx(0.1)
    assert gtbin_params["coordsys"] == "CEL"
    assert gtbin_params["xref"] == pytest.approx(10.1)
    assert gtbin_params["yref"] == pytest.approx(20.2)
    assert gtbin_params["axisrot"] == 0.0
    assert gtbin_params["proj"] == "TAN"

    assert result["status"] == "completed"
    assert result["evclass"] == 2048
    assert result["evtype"] == 1
    assert result["irfs"] == "P8R3_SOURCEVETO_V3"
    assert result["n_events_srcprob"] == len(events_rows)
    assert result["n_photons"] == 4

    summary = result["summary"]
    assert summary["n_photons"] == 4
    assert summary["n_ge_10gev"] == 4
    assert summary["n_ge_30gev"] == 3
    assert summary["n_ge_100gev"] == 1
    assert summary["n_ge_10gev_p50"] == 3
    assert summary["n_ge_30gev_p50"] == 3
    assert summary["n_ge_100gev_p50"] == 1
    assert summary["n_ge_10gev_p90"] == 2
    assert summary["n_ge_30gev_p90"] == 2
    assert summary["n_ge_100gev_p90"] == 1
    assert summary["highest_energy_mev"] == pytest.approx(150000.0)
    assert summary["highest_energy_prob"] == pytest.approx(0.95)
    assert summary["max_prob_ge_10gev"] == pytest.approx(0.95)
    assert summary["max_prob_ge_30gev"] == pytest.approx(0.95)
    assert summary["max_prob_ge_100gev"] == pytest.approx(0.95)

    assert result["cmaps"]["cmap_10gev"]["total_counts"] == 14
    assert result["cmaps"]["cmap_30gev"]["total_counts"] == 7
    assert result["cmaps"]["cmap_100gev"]["total_counts"] == 2

    photons_json = json.loads(
        Path(result["outputs"]["high_energy_photons_json"]).read_text(encoding="utf-8")
    )
    rows = photons_json["photons"]
    assert [row["energy_mev"] for row in rows] == [150000.0, 35000.0, 35000.0, 15000.0]
    assert [row["time_met"] for row in rows] == [1200.0, 1100.0, 1500.0, 1300.0]

    top = rows[0]
    assert top["energy_gev"] == pytest.approx(150.0)
    assert top["angsep_arcmin"] == pytest.approx(top["angsep_deg"] * 60.0)
    assert top["conversion_type"] == "FRONT"
    assert top["psf_type"] == "PSF3"
    assert top["edisp_type"] == "EDISP2"
    assert top["is_sourceveto"] is True
    assert top["is_ultracleanveto"] is True
    assert top["is_above_30gev"] is True
    assert top["is_above_100gev"] is True

    fourth = rows[3]
    assert fourth["conversion_type"] == "BACK"
    assert fourth["psf_type"] == "PSF0"
    assert fourth["edisp_type"] == "EDISP0"
    assert fourth["is_sourceveto"] is False
    assert fourth["is_ultracleanveto"] is False
    assert fourth["is_above_30gev"] is False
    assert fourth["is_above_100gev"] is False

    with Path(result["outputs"]["high_energy_photons_csv"]).open(encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 4
    assert float(csv_rows[0]["energy_mev"]) == pytest.approx(150000.0)
    assert csv_rows[0]["conversion_type"] == "FRONT"

    state_after = read_target_state(cfg.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state_after.steps["07_photons"]["status"] == "completed"
    assert state_after.photons["n_photons"] == 4
    assert state_after.photons["cmaps"]["cmap_10gev"]["total_counts"] == 14


def test_run_photons_cache_hit_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_test_configs(tmp_path)
    _populate_stage1_outputs(cfg.base.paths.output_dir, cfg.base.paths.spacecraft_file)
    roi_xml = _seed_spectrum_state(cfg, state_schema="outputs_roi_xml")
    events_rows = [
        {
            "energy_mev": 25000.0,
            "ra": 10.1,
            "dec": 20.2,
            "time_met": 1200.0,
            "prob": 0.85,
            "event_class": 128,
            "event_type": 1 | 16 | 128,
        }
    ]
    calls1 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    res1 = run_photons(cfg, cfg.base.targets[0])
    assert len(calls1) == 9

    # Cache hit: zero Fermitools calls.
    calls2 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    res2 = run_photons(cfg, cfg.base.targets[0])
    assert calls2 == []
    assert res2["summary_fingerprint"] == res1["summary_fingerprint"]

    # Deleting a CMAP FITS output invalidates cache.
    Path(res1["outputs"]["cmaps"]["cmap_30gev"]["fits"]).unlink()
    calls3 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    run_photons(cfg, cfg.base.targets[0])
    assert len(calls3) == 9

    # Deleting ev_selected_fits or a CMAP evfile also invalidates cache.
    Path(res1["outputs"]["ev_selected_fits"]).unlink()
    calls3b = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    run_photons(cfg, cfg.base.targets[0])
    assert len(calls3b) == 9

    Path(res1["outputs"]["cmaps"]["cmap_10gev"]["evfile"]).unlink()
    calls3c = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    run_photons(cfg, cfg.base.targets[0])
    assert len(calls3c) == 9

    # Deleting CSV invalidates cache.
    Path(res1["outputs"]["high_energy_photons_csv"]).unlink()
    calls4 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    run_photons(cfg, cfg.base.targets[0])
    assert len(calls4) == 9

    # Updating roi_final.xml invalidates cache.
    time.sleep(0.01)
    roi_xml.write_text(
        "<source_library><source name='FL16Y J0000.0+0000' updated='1'/></source_library>",
        encoding="utf-8",
    )
    calls5 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    res5 = run_photons(cfg, cfg.base.targets[0])
    assert len(calls5) == 9
    assert res5["summary_fingerprint"] != res1["summary_fingerprint"]

    # Changing config.photons invalidates cache.
    changed_cfg = replace(cfg, photons=replace(cfg.photons, table_min_prob=0.9))
    calls6 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    res6 = run_photons(changed_cfg, changed_cfg.base.targets[0])
    assert len(calls6) == 9
    assert res6["n_photons"] == 0

    # overwrite=True forces rerun even when cache is valid.
    overwrite_cfg = replace(changed_cfg, common=replace(changed_cfg.common, overwrite=True))
    calls7 = _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    run_photons(overwrite_cfg, overwrite_cfg.base.targets[0])
    assert len(calls7) == 9


def test_run_photons_errors_and_fallback_roi_xml(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_test_configs(tmp_path)
    _populate_stage1_outputs(cfg.base.paths.output_dir, cfg.base.paths.spacecraft_file)
    target = cfg.base.targets[0]

    # Missing roi_final.xml raises RuntimeError and records failed state.
    _seed_spectrum_state(cfg, write_roi_xml=False, state_schema="empty")
    with pytest.raises(RuntimeError, match="roi_final.xml"):
        run_photons(cfg, target)

    state_failed = read_target_state(cfg.base.paths.output_dir / "lat" / "T1" / "target_state.json")
    assert state_failed.steps["07_photons"]["status"] == "failed"

    # Fallback to 04_spectrum/roi_final.xml when state.spectrum is empty.
    _seed_spectrum_state(cfg, write_roi_xml=True, state_schema="empty")
    events_rows = [
        {
            "energy_mev": 20000.0,
            "ra": 10.1,
            "dec": 20.2,
            "time_met": 1200.0,
            "prob": 0.75,
            "event_class": 128,
            "event_type": 1 | 16 | 128,
        }
    ]
    _install_fake_fermitools(monkeypatch, events_rows=events_rows)
    ok_res = run_photons(cfg, target)
    assert ok_res["status"] == "completed"

    # Missing target probability column raises RuntimeError and records failure.
    _install_fake_fermitools(monkeypatch, events_rows=events_rows, prob_col_name=None)
    overwrite_cfg = replace(cfg, common=replace(cfg.common, overwrite=True))
    with pytest.raises(RuntimeError, match="Target probability column"):
        run_photons(overwrite_cfg, target)

    state_col_err = read_target_state(
        cfg.base.paths.output_dir / "lat" / "T1" / "target_state.json"
    )
    assert state_col_err.steps["07_photons"]["status"] == "failed"

    # Duplicate energy tags in cmap_energy_min_mev_list raises ValueError.
    dup_cfg = replace(
        cfg, photons=replace(cfg.photons, cmap_energy_min_mev_list=(10000.0, 10000.0))
    )
    with pytest.raises(ValueError, match="duplicate energy tags"):
        run_photons(dup_cfg, target)


def test_run_photons_edge_cases_and_spectrum_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = _write_test_configs(
        tmp_path,
        srcprob_radius_deg=2.0,
        table_max_angsep_deg=5.0,
        cmap_width_deg=2.0,
        cmap_pixel_size_deg=0.05,
    )
    _populate_stage1_outputs(cfg.base.paths.output_dir, cfg.base.paths.spacecraft_file)
    target = cfg.base.targets[0]

    # Resolve component XML (roi_final_00.xml) via fallback when state.spectrum is empty.
    spec_dir = cfg.base.paths.output_dir / "lat" / "T1" / "04_spectrum"
    spec_dir.mkdir(parents=True, exist_ok=True)
    comp_xml = spec_dir / "roi_final_00.xml"
    comp_xml.write_text("<source_library/>", encoding="utf-8")
    state = load_target_state(cfg.base.paths.output_dir, target, target.fl16y_name)
    state.localization = {"primary": {"ra": 10.1, "dec": 20.2, "fit_success": True}}
    state.spectrum = {}
    save_target_state(cfg.base.paths.output_dir, state)

    # Multi-bit event_type (both FRONT+BACK and PSF0+PSF1 set -> None labels).
    ambiguous_rows = [
        {
            "energy_mev": 20000.0,
            "ra": 10.1,
            "dec": 20.2,
            "time_met": 1200.0,
            "prob": 0.9,
            "event_class": 128,
            "event_type": 1 | 2 | 4 | 8 | 64 | 128,
        }
    ]
    calls = _install_fake_fermitools(monkeypatch, events_rows=ambiguous_rows)
    res = run_photons(cfg, target)
    assert res["roi_final_xml"] == str(comp_xml)
    assert calls[0][1]["rad"] == pytest.approx(5.0)
    photons_payload = json.loads(
        Path(res["outputs"]["high_energy_photons_json"]).read_text(encoding="utf-8")
    )
    row = photons_payload["photons"][0]
    assert row["conversion_type"] is None
    assert row["psf_type"] is None
    assert row["edisp_type"] is None

    # Empty EVENTS table succeeds cleanly with zero photons.
    _install_fake_fermitools(monkeypatch, events_rows=[])
    empty_res = run_photons(replace(cfg, common=replace(cfg.common, overwrite=True)), target)
    assert empty_res["n_events_srcprob"] == 0 and empty_res["n_photons"] == 0

    # state.spectrum evclass mismatch against config.spectrum fails fast.
    state = load_target_state(cfg.base.paths.output_dir, target, target.fl16y_name)
    state.spectrum = {"roi_final_xml": str(comp_xml), "evclass": 2048, "evtype": 3}
    save_target_state(cfg.base.paths.output_dir, state)
    with pytest.raises(RuntimeError, match="evclass"):
        run_photons(cfg, target)


def test_run_fermitools_app_skips_empty_gtbin_par_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import types

    from fermi_dm_lst.init.fermitools import run_fermitools_app

    captured_argv: list[list[str]] = []

    class _FakePars:
        def __init__(self) -> None:
            self._values: dict[str, Any] = {
                "algorithm": "CMAP",
                "evfile": "",
                "outfile": "",
                "enumbins": "",  # simulates gtbin.par empty numeric default
                "tstart": "",
            }

        def keys(self) -> list[str]:
            return list(self._values.keys())

        def __getitem__(self, key: str) -> Any:
            val = self._values[key]
            if key in ("enumbins", "tstart") and val == "":
                raise ValueError("invalid literal for int() with base 10: ''")
            return val

    class _FakeGtApp:
        def __init__(self, tool_name: str) -> None:
            self.app = tool_name
            self.pars = _FakePars()

        def __setitem__(self, key: str, value: Any) -> None:
            self.pars._values[key] = value

    fake_pkg = types.ModuleType("fermitools")
    fake_mod = types.ModuleType("fermitools.GtApp")
    fake_mod.GtApp = _FakeGtApp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermitools", fake_pkg)
    monkeypatch.setitem(sys.modules, "fermitools.GtApp", fake_mod)

    def _fake_run(argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        captured_argv.append(list(argv))
        for arg in argv[1:]:
            if arg.startswith("outfile="):
                Path(arg.split("=", 1)[1]).write_text("fits", encoding="utf-8")
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr("fermi_dm_lst.init.fermitools.subprocess.run", _fake_run)

    out_fits = tmp_path / "cmap_10gev.fits"
    run_fermitools_app(
        "gtbin",
        {"algorithm": "CMAP", "evfile": str(tmp_path / "ev.fits"), "outfile": str(out_fits)},
        log_path=tmp_path / "gtbin.log",
        output_dir=tmp_path,
        atomic_output_param="outfile",
    )
    assert out_fits.is_file()
    assert len(captured_argv) == 1
    assert not any(arg.startswith(("enumbins=", "tstart=")) for arg in captured_argv[0])


def test_photons_step_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat.steps.photons; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'scipy', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
