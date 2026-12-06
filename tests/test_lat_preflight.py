"""Unit tests for Stage 2 environment preflight and zero-dep import isolation."""

from __future__ import annotations

import subprocess
import sys
import types
from pathlib import Path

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
    LatCommonConfig,
    check_lat_environment,
    load_lat_config,
    resolve_diffuse_paths,
)


def _write_configs(tmp_path: Path, *, catalog: str = "FL16Y") -> Path:
    base_cfg = tmp_path / "config.toml"
    base_cfg.write_text(
        f"""
[paths]
weekly_dir = "{tmp_path / "weekly"}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{tmp_path / "sc.fits"}"
output_dir = "{tmp_path / "outputs"}"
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
catalog = "{catalog}"
galdiff = "auto"
isodiff_dir = "auto"
""",
        encoding="utf-8",
    )
    return lat_cfg


def _populate_diffuse_dir(
    directory: Path, *, irfs: str = "P8R3_SOURCE_V3", include_psf: bool = True
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "gll_iem_v07.fits").write_text("gal", encoding="utf-8")
    (directory / f"iso_{irfs}_v1.txt").write_text("iso", encoding="utf-8")
    if include_psf:
        for idx in range(4):
            (directory / f"iso_{irfs}_PSF{idx}_v1.txt").write_text(f"psf{idx}", encoding="utf-8")


def _populate_stage1_outputs(
    output_dir: Path,
    sc_file: Path,
    *,
    extract_status: str = "completed",
    full_lt_status: str = "completed",
    chunk_status: str = "completed",
) -> None:
    sc_file.write_text("sc", encoding="utf-8")
    target_dir = output_dir / "init" / "targets" / "T1"
    target_dir.mkdir(parents=True, exist_ok=True)
    evfile = target_dir / "T1_ev_gti.fits"
    evfile.write_text("events", encoding="utf-8")
    extract_manifest = ExtractManifest(
        target={"id": "T1"},
        time_range={"tstart_met": 100.0, "tend_met": 200.0},
        params={},
        inputs={"spacecraft_path": to_manifest_path(sc_file, output_dir)},
        outputs={"evfile_path": to_manifest_path(evfile, output_dir), "n_events": 42},
        status=extract_status,
    )
    write_extract_manifest(target_dir / "extract_manifest.json", extract_manifest)

    ltcube_dir = output_dir / "init" / "ltcube"
    ltcube_dir.mkdir(parents=True, exist_ok=True)
    full_lt = ltcube_dir / "ltcube_full.fits"
    full_lt.write_text("lt", encoding="utf-8")
    chunk_lt = ltcube_dir / "chunks" / "ltcube_c000.fits"
    chunk_lt.parent.mkdir(parents=True, exist_ok=True)
    chunk_lt.write_text("chunk", encoding="utf-8")
    lt_manifest = LtcubeManifest(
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
                path=to_manifest_path(chunk_lt, output_dir),
                tstart_met=100.0,
                tend_met=200.0,
                tstart_utc="2001-01-01T00:01:40Z",
                tend_utc="2001-01-01T00:03:20Z",
                is_full_window=True,
                status=chunk_status,
                params={},
            )
        ],
    )
    write_ltcube_manifest(ltcube_dir / "ltcube_manifest.json", lt_manifest)


def test_resolve_diffuse_paths_auto_and_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir, include_psf=True)

    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    monkeypatch.delenv("FERMI_DIR", raising=False)
    monkeypatch.delenv("CONDA_PREFIX", raising=False)

    resolved = resolve_diffuse_paths(LatCommonConfig(), 128, psf_evtypes=(4, 8, 16, 32))
    assert resolved.galdiff == (diffuse_dir / "gll_iem_v07.fits").resolve()
    assert resolved.isodiff == (diffuse_dir / "iso_P8R3_SOURCE_V3_v1.txt").resolve()
    assert resolved.psf_isodiffs == {
        4: (diffuse_dir / "iso_P8R3_SOURCE_V3_PSF0_v1.txt").resolve(),
        8: (diffuse_dir / "iso_P8R3_SOURCE_V3_PSF1_v1.txt").resolve(),
        16: (diffuse_dir / "iso_P8R3_SOURCE_V3_PSF2_v1.txt").resolve(),
        32: (diffuse_dir / "iso_P8R3_SOURCE_V3_PSF3_v1.txt").resolve(),
    }

    (diffuse_dir / "iso_P8R3_SOURCE_V3_PSF2_v1.txt").unlink()
    with pytest.raises(FileNotFoundError, match="PSF2 isotropic template.*searched"):
        resolve_diffuse_paths(LatCommonConfig(), 128, psf_evtypes=(4, 16))

    monkeypatch.delenv("FERMI_DIFFUSE_DIR", raising=False)
    with pytest.raises(FileNotFoundError, match="no diffuse search directories"):
        resolve_diffuse_paths(LatCommonConfig(), 128)


def test_check_lat_environment_complete_and_failure_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lat_cfg_path = _write_configs(tmp_path)
    config = load_lat_config(lat_cfg_path)
    diffuse_dir = tmp_path / "galdiffuse"
    _populate_diffuse_dir(diffuse_dir, include_psf=True)
    monkeypatch.setenv("FERMI_DIFFUSE_DIR", str(diffuse_dir))
    _populate_stage1_outputs(config.base.paths.output_dir, config.base.paths.spacecraft_file)

    fake_fermipy = types.ModuleType("fermipy")
    fake_catalog_mod = types.ModuleType("fermipy.catalog")

    class _FakeCatalog:
        def __init__(self, names: list[str]) -> None:
            self.table = {"Source_Name": names}

        @classmethod
        def create(cls, name: str) -> _FakeCatalog:
            assert name == "FL16Y"
            return cls(["FL16Y J0000.0+0000", "FL16Y J9999.9-9999"])

    fake_catalog_mod.Catalog = _FakeCatalog  # type: ignore[attr-defined]
    fake_fermipy.catalog = fake_catalog_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermipy", fake_fermipy)
    monkeypatch.setitem(sys.modules, "fermipy.catalog", fake_catalog_mod)

    report = check_lat_environment(config, check_catalog=True)
    assert report.ok is True
    assert report.errors == []
    assert report.warnings == []
    assert report.catalog_checked is True
    assert report.target_status["T1"]["ok"] is True
    assert report.target_status["T1"]["in_catalog"] is True
    assert report.ltcube_status["ok"] is True
    assert "P8R3_SOURCE_V3" in report.diffuse_paths

    # Missing catalog source should fail check cleanly.
    _FakeCatalog.create = classmethod(lambda cls, name: cls(["FL16Y J9999.9-9999"]))  # type: ignore[method-assign]
    bad_cat_report = check_lat_environment(config, check_catalog=True)
    assert bad_cat_report.ok is False
    assert bad_cat_report.catalog_checked is True
    assert bad_cat_report.target_status["T1"]["in_catalog"] is False
    assert any("not found in catalog" in err for err in bad_cat_report.errors)

    # Skipping catalog check + incomplete ltcube chunk warning + failed extract.
    _populate_stage1_outputs(
        config.base.paths.output_dir,
        config.base.paths.spacecraft_file,
        extract_status="failed",
        chunk_status="pending",
    )
    bad_stage1_report = check_lat_environment(config, check_catalog=False)
    assert bad_stage1_report.ok is False
    assert bad_stage1_report.catalog_checked is False
    assert len(bad_stage1_report.warnings) == 1
    assert any("extract status is 'failed'" in err for err in bad_stage1_report.errors)

    # Missing ltcube and extract manifests altogether.
    (config.base.paths.output_dir / "init" / "ltcube" / "ltcube_manifest.json").unlink()
    (config.base.paths.output_dir / "init" / "targets" / "T1" / "extract_manifest.json").unlink()
    missing_report = check_lat_environment(config, check_catalog=False)
    assert missing_report.ok is False
    assert len(missing_report.errors) == 2


def test_lat_package_imports_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat; "
        "import fermi_dm_lst.lat.config, fermi_dm_lst.lat.render, "
        "fermi_dm_lst.lat.state, fermi_dm_lst.lat.runtime, fermi_dm_lst.lat.preflight; "
        "forbidden = {'numpy', 'astropy', 'fermipy', 'fermitools', 'yaml'}; "
        "loaded = sorted(forbidden & set(sys.modules)); "
        "assert not loaded, f'Unexpected external imports: {loaded}'"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
