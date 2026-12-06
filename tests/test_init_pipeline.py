"""Unit tests for Stage 1 weekly staging, Fermitools wrapper, extract, ltcube, and CLI."""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
import time
import types
from concurrent.futures import Future
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from fermi_dm_lst import cli
from fermi_dm_lst.config import SECONDS_PER_DAY, load_config
from fermi_dm_lst.init import extract as extract_mod
from fermi_dm_lst.init import fermitools as fermitools_mod
from fermi_dm_lst.init import ltcube as ltcube_mod
from fermi_dm_lst.init.extract import extract_manifest_path_for, run_extract
from fermi_dm_lst.init.fermitools import (
    FermitoolsExecutionError,
    build_isolated_pfiles,
    isolated_pfiles_env,
    run_fermitools_app,
)
from fermi_dm_lst.init.ltcube import (
    ltcube_manifest_path_for,
    run_ltcube,
    select_gti_source_evfile,
)
from fermi_dm_lst.init.manifests import (
    CommandRecord,
    read_extract_manifest,
    read_ltcube_manifest,
    to_manifest_path,
    utc_now_iso,
)
from fermi_dm_lst.init.weekly import find_weekly_gaps, scan_weekly_files, stage_inputs


def _write_minimal_fits(path: Path, tstart: float, tstop: float, n_events: int = 5) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    primary = fits.PrimaryHDU()
    primary.header["TSTART"] = tstart
    primary.header["TSTOP"] = tstop
    col = fits.Column(name="TIME", format="D", array=np.linspace(tstart, tstop, n_events))
    events = fits.BinTableHDU.from_columns([col], name="EVENTS")
    events.header["TSTART"] = tstart
    events.header["TSTOP"] = tstop
    fits.HDUList([primary, events]).writeto(path, overwrite=True)


def _setup_workspace(
    tmp_path: Path,
    *,
    n_weeks: int = 2,
    chunk_days: float = 182.625,
    span_days: float = 400.0,
    n_workers: int = 1,
    keep_gtselect_files: bool = False,
    keep_temp_ev_files: bool = False,
) -> Path:
    weekly_dir = tmp_path / "weekly"
    t0 = 240000000.0
    total_sec = span_days * SECONDS_PER_DAY
    step = total_sec / n_weeks
    # Write in reverse naming order to verify chronological sorting by TSTART.
    for idx in range(n_weeks):
        w_start = t0 + idx * step
        w_stop = t0 + (idx + 1) * step
        name = f"lat_photon_weekly_w{100 + n_weeks - idx}_p305_v001.fits"
        _write_minimal_fits(weekly_dir / name, w_start, w_stop, n_events=3)

    sc_file = tmp_path / "lat_spacecraft_merged.fits"
    _write_minimal_fits(sc_file, t0, t0 + total_sec, n_events=2)

    cfg_path = tmp_path / "config.toml"
    cfg_path.write_text(
        f"""
[paths]
weekly_dir = "{weekly_dir}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{sc_file}"
output_dir = "{tmp_path / 'outputs'}"
copy_spacecraft = true

[time]
tmin = "auto"
tmax = "auto"
chunk_days = {chunk_days}

[fermi]
irfs = "P8R3_SOURCE_V3"
evclass = 128
evtype = 3
emin_mev = 100.0
emax_mev = 1000000.0
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
roicut = false

[extract]
roi_width_deg = 10.0
cone_margin_deg = 2.0
keep_gtselect_files = {str(keep_gtselect_files).lower()}

[ltcube]
dcostheta = 0.025
binsz_deg = 1.0
phibins = 0
keep_temp_ev_files = {str(keep_temp_ev_files).lower()}

[runtime]
n_workers = {n_workers}
chatter = 2
overwrite = false

[[targets]]
id = "TGT_ONE"
fl16y_name = "FL16Y J0001.0+0001"
fgl4_name = "4FGL J0001.0+0001"
ra_deg = 10.0
dec_deg = 20.0
la_palma_zmin_deg = 5.0
role = "primary_clean"
enabled = true

[[targets]]
id = "TGT_TWO"
fl16y_name = "FL16Y J0002.0+0002"
fgl4_name = "4FGL J0002.0+0002"
ra_deg = 30.0
dec_deg = -15.0
la_palma_zmin_deg = 40.0
role = "backup"
enabled = true
""",
        encoding="utf-8",
    )
    return cfg_path


def test_pfiles_isolation_helpers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    writable = tmp_path / "pfiles_work"
    assert build_isolated_pfiles(writable, ".:/user/pfiles;/opt/fermi/syspfiles") == (
        f"{writable};/opt/fermi/syspfiles"
    )
    assert build_isolated_pfiles(writable, ".:/opt/syspfiles") == f"{writable};/opt/syspfiles"

    monkeypatch.setenv("PFILES", "/old/user;/old/sys")
    with isolated_pfiles_env("gtselect") as child_env:
        assert child_env["PFILES"].endswith(";/old/sys")
        writable_part = Path(child_env["PFILES"].split(";", 1)[0])
        assert writable_part.is_dir()
        assert os.environ["PFILES"] == child_env["PFILES"]
    assert os.environ["PFILES"] == "/old/user;/old/sys"
    assert not writable_part.exists()


def test_run_fermitools_app_with_fake_gtapp_and_atomic_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class FakePars:
        def __init__(self) -> None:
            self._data: dict[str, Any] = {
                "infile": "",
                "outfile": "",
                "ra": "INDEF",
                "chatter": 2,
            }

        def keys(self) -> list[str]:
            return list(self._data.keys())

        def __getitem__(self, key: str) -> Any:
            return self._data[key]

        def __setitem__(self, key: str, value: Any) -> None:
            if key not in self._data:
                raise KeyError(key)
            self._data[key] = value

    class FakeGtApp:
        def __init__(self, app_name: str) -> None:
            self.app = app_name
            self.pars = FakePars()

        def __setitem__(self, key: str, value: Any) -> None:
            self.pars[key] = value

    fake_pkg = types.ModuleType("fermitools")
    fake_gtapp_mod = types.ModuleType("fermitools.GtApp")
    fake_gtapp_mod.GtApp = FakeGtApp  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermitools", fake_pkg)
    monkeypatch.setitem(sys.modules, "fermitools.GtApp", fake_gtapp_mod)
    monkeypatch.setenv("PFILES", "/user/pfiles;/sys/pfiles")

    output_dir = tmp_path / "outputs"
    final_out = output_dir / "init" / "targets" / "A" / "out.fits"
    log_path = output_dir / "init" / "targets" / "A" / "logs" / "gtselect.log"

    def fake_subproc_run(argv, env, stdin, stdout, stderr, check):
        assert ";/sys/pfiles" in env["PFILES"]
        out_arg = [item.split("=", 1)[1] for item in argv if item.startswith("outfile=")][0]
        assert ".tmp" in out_arg
        Path(out_arg).write_text("fits-bytes", encoding="utf-8")
        stdout.write("Done.\n")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr(fermitools_mod.subprocess, "run", fake_subproc_run)

    rec = run_fermitools_app(
        "gtselect",
        {"infile": f"@{output_dir / 'init' / 'photon_list.txt'}", "outfile": str(final_out)},
        log_path=log_path,
        output_dir=output_dir,
        atomic_output_param="outfile",
    )
    assert rec.status == "completed"
    assert rec.returncode == 0
    assert final_out.read_text(encoding="utf-8") == "fits-bytes"
    assert rec.params["outfile"] == "init/targets/A/out.fits"
    assert rec.params["infile"] == "@init/photon_list.txt"
    assert rec.log_path == "init/targets/A/logs/gtselect.log"
    assert "outfile=init/targets/A/out.fits" in rec.command

    # Non-zero exit raises FermitoolsExecutionError and does not overwrite final output
    def fake_subproc_fail(argv, env, stdin, stdout, stderr, check):
        out_arg = [item.split("=", 1)[1] for item in argv if item.startswith("outfile=")][0]
        Path(out_arg).write_text("corrupt", encoding="utf-8")
        stdout.write("Boom\n")
        return types.SimpleNamespace(returncode=2)

    monkeypatch.setattr(fermitools_mod.subprocess, "run", fake_subproc_fail)
    with pytest.raises(FermitoolsExecutionError) as exc_info:
        run_fermitools_app(
            "gtselect",
            {"infile": "a.fits", "outfile": str(final_out)},
            log_path=log_path,
            output_dir=output_dir,
            atomic_output_param="outfile",
        )
    assert exc_info.value.record.status == "failed"
    assert exc_info.value.record.returncode == 2
    assert final_out.read_text(encoding="utf-8") == "fits-bytes"


def test_stage_inputs_sorts_chronologically_and_skips_redundant_sc_copy(tmp_path: Path) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=3, span_days=30.0)
    cfg = load_config(cfg_path)

    staged = stage_inputs(cfg)
    assert staged.spacecraft_copied is True
    expected_sc = (cfg.paths.output_dir / "init" / "lat_spacecraft_merged.fits").resolve()
    assert staged.spacecraft_path == expected_sc
    assert staged.spacecraft_path.is_file()

    lines = staged.photon_list_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    tstarts = [w.tstart_met for w in staged.weekly_files]
    assert tstarts == sorted(tstarts)
    assert [Path(line) for line in lines] == [w.path for w in staged.weekly_files]

    # Second call preserves existing copied spacecraft file without rewriting if stat matches
    before_inode = staged.spacecraft_path.stat().st_ino
    staged_again = stage_inputs(cfg)
    assert staged_again.spacecraft_path.stat().st_ino == before_inode


def test_extract_then_ltcube_resume_invalidation_and_failures(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, chunk_days=182.625, span_days=400.0)
    cfg = load_config(cfg_path)

    # Attempting ltcube before extract fails clearly
    with pytest.raises(RuntimeError, match="init extract"):
        run_ltcube(cfg)

    calls: list[tuple[str, dict[str, Any]]] = []

    def fake_extract_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        calls.append((tool_name, dict(params)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"mock {tool_name}\n", encoding="utf-8")
        if atomic_output_param:
            out_path = Path(str(params[atomic_output_param]))
            _write_minimal_fits(
                out_path, 240000000.0, 240000000.0 + 400.0 * SECONDS_PER_DAY, n_events=17
            )
        return CommandRecord(
            tool=tool_name,
            params={
                k: to_manifest_path(v, output_dir)
                if k in {"outfile", "evfile", "scfile", "infile"}
                else v
                for k, v in params.items()
            },
            command=f"{tool_name} ...",
            status="completed",
            returncode=0,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            elapsed_sec=0.1,
            log_path=to_manifest_path(log_path, output_dir),
        )

    def fake_ltcube_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        calls.append((tool_name, dict(params)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"mock {tool_name}\n", encoding="utf-8")
        if atomic_output_param:
            out_path = Path(str(params[atomic_output_param]))
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(f"mock-{tool_name}", encoding="utf-8")
        return CommandRecord(
            tool=tool_name,
            params={
                k: to_manifest_path(v, output_dir)
                if k in {"outfile", "evfile", "scfile", "infile", "infile1"}
                else v
                for k, v in params.items()
            },
            command=f"{tool_name} ...",
            status="completed",
            returncode=0,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            elapsed_sec=0.1,
            log_path=to_manifest_path(log_path, output_dir),
        )

    monkeypatch.setattr(extract_mod, "run_fermitools_app", fake_extract_runner)
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", fake_ltcube_runner)

    # 1) Run extract first
    extract_manifests = run_extract(cfg)
    assert [m.target["id"] for m in extract_manifests] == ["TGT_ONE", "TGT_TWO"]
    for m in extract_manifests:
        assert m.status == "completed"
        assert m.outputs["n_events"] == 17
        assert m.outputs["gtselect_path"] is None
        assert m.params["roicut"] is False

    # Verify gtmktime got roicut="no"
    gtmktime_calls = [p for tool, p in calls if tool == "gtmktime"]
    assert len(gtmktime_calls) == 2
    assert all(p["roicut"] == "no" for p in gtmktime_calls)

    # Re-running extract skips everything
    calls.clear()
    run_extract(cfg)
    assert calls == []

    # 2) Run ltcube (400 days / 182.625 days -> 3 chunks: c000, c001 full; c002 partial)
    lt_manifest = run_ltcube(cfg)
    assert lt_manifest.inputs["gti_target_id"] == "TGT_ONE"
    assert lt_manifest.full_ltcube.status == "completed"
    assert lt_manifest.full_ltcube.n_chunks == 3
    assert [c.chunk_id for c in lt_manifest.chunks] == ["c000", "c001", "c002"]
    assert [c.is_full_window for c in lt_manifest.chunks] == [True, True, False]
    assert lt_manifest.full_ltcube.path == "init/ltcube/ltcube_full.fits"
    assert (cfg.paths.output_dir / "init" / "ltcube" / "ltcube_full.fits").is_file()
    # Temp chunk ev files cleaned up when keep_temp_ev_files=False
    assert not (cfg.paths.output_dir / "init" / "ltcube" / "ev_c000.fits").exists()

    # Verify gtselect time clipping used valid gtselect params
    # (numeric emin/emax, INDEF ra/dec/rad/evclass/evtype)
    lt_gtselect_calls = [p for tool, p in calls if tool == "gtselect"]
    assert len(lt_gtselect_calls) == 3
    for p in lt_gtselect_calls:
        assert p["ra"] == "INDEF"
        assert p["dec"] == "INDEF"
        assert p["rad"] == "INDEF"
        assert p["evclass"] == "INDEF"
        assert p["evtype"] == "INDEF"
        assert p["emin"] == 0.0
        assert p["emax"] == 1e9

    gtltsum_calls = [p for tool, p in calls if tool == "gtltsum"]
    assert len(gtltsum_calls) == 1
    assert gtltsum_calls[0]["infile2"] == "none"
    assert gtltsum_calls[0]["infile1"].startswith("@")

    # Re-running ltcube skips all chunks and merge
    calls.clear()
    run_ltcube(cfg)
    assert calls == []

    # Cache invalidation on dcostheta change
    raw_text = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(raw_text.replace("dcostheta = 0.025", "dcostheta = 0.05"), encoding="utf-8")
    cfg_new_dc = load_config(cfg_path)
    calls.clear()
    run_ltcube(cfg_new_dc)
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3
    assert len([t for t, _ in calls if t == "gtltsum"]) == 1

    # Partial failure records failed chunk in manifest, stops before gtltsum,
    # and resumes only the failed chunk on rerun.
    calls.clear()
    cfg_path.write_text(
        raw_text.replace("dcostheta = 0.025", "dcostheta = 0.01"),
        encoding="utf-8",
    )
    cfg_partial = load_config(cfg_path)

    def flaky_ltcube_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        if tool_name == "gtltcube" and "ltcube_c001" in str(params.get("outfile", "")):
            rec = CommandRecord(
                tool=tool_name,
                params={},
                command=f"{tool_name} ...",
                status="failed",
                returncode=1,
                started_at=utc_now_iso(),
                finished_at=utc_now_iso(),
                elapsed_sec=0.1,
                log_path=to_manifest_path(log_path, output_dir),
            )
            raise FermitoolsExecutionError("boom", rec)
        return fake_ltcube_runner(
            tool_name,
            params,
            log_path=log_path,
            output_dir=output_dir,
            atomic_output_param=atomic_output_param,
        )

    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", flaky_ltcube_runner)
    with pytest.raises(RuntimeError, match="c001"):
        run_ltcube(cfg_partial)

    partial_manifest = read_ltcube_manifest(ltcube_manifest_path_for(cfg_partial.paths.output_dir))
    statuses = {c.chunk_id: c.status for c in partial_manifest.chunks}
    assert statuses == {"c000": "completed", "c001": "failed", "c002": "completed"}
    assert partial_manifest.full_ltcube.status == "pending"

    # Resume with working runner: only c001 + gtltsum run!
    calls.clear()
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", fake_ltcube_runner)
    resumed = run_ltcube(cfg_partial)
    assert [t for t, _ in calls] == ["gtselect", "gtltcube", "gtltsum"]
    assert resumed.full_ltcube.status == "completed"


def test_ltcube_single_chunk_edge_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=1, chunk_days=182.625, span_days=100.0)
    cfg = load_config(cfg_path)

    def fake_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        assert tool_name != "gtltsum"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        if atomic_output_param:
            out_path = Path(str(params[atomic_output_param]))
            _write_minimal_fits(
                out_path, 240000000.0, 240000000.0 + 100.0 * SECONDS_PER_DAY, n_events=5
            )
        return CommandRecord(
            tool=tool_name,
            params={},
            command=f"{tool_name}",
            status="completed",
            returncode=0,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            elapsed_sec=0.05,
            log_path=to_manifest_path(log_path, output_dir),
        )

    monkeypatch.setattr(extract_mod, "run_fermitools_app", fake_runner)
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", fake_runner)

    run_extract(cfg, target_ids=["TGT_ONE"])
    m = run_ltcube(cfg)
    assert len(m.chunks) == 1
    assert m.chunks[0].is_full_window is False
    assert m.full_ltcube.status == "completed"
    assert m.full_ltcube.n_chunks == 1
    assert m.full_ltcube.command is None
    assert (cfg.paths.output_dir / "init" / "ltcube" / "ltcube_full.fits").is_file()
    extract_m = read_extract_manifest(extract_manifest_path_for(cfg.paths.output_dir, "TGT_ONE"))
    assert extract_m.status == "completed"


def test_cli_init_check_and_all(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, chunk_days=182.625, span_days=200.0)

    rc = cli.main(["init", "check", "-c", str(cfg_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Planned ltcube chunks: 2" in out
    assert "TGT_ONE [enabled]" in out
    # check is read-only: outputs/ must not be created
    assert not (tmp_path / "outputs").exists()

    def fake_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("ok\n", encoding="utf-8")
        if atomic_output_param:
            _write_minimal_fits(
                Path(str(params[atomic_output_param])),
                240000000.0,
                240000000.0 + 200.0 * SECONDS_PER_DAY,
                n_events=9,
            )
        return CommandRecord(
            tool=tool_name,
            params={},
            command=tool_name,
            status="completed",
            returncode=0,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            elapsed_sec=0.05,
            log_path=to_manifest_path(log_path, output_dir),
        )

    monkeypatch.setattr(extract_mod, "run_fermitools_app", fake_runner)
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", fake_runner)

    rc_all = cli.main(
        ["init", "all", "-c", str(cfg_path), "--no-copy-sc", "-j", "1", "--target", "TGT_ONE"]
    )
    assert rc_all == 0
    all_out = capsys.readouterr().out
    assert "[extract] TGT_ONE: status=completed" in all_out
    assert "[ltcube] status=completed, chunks=2" in all_out
    assert not (tmp_path / "outputs" / "init" / "lat_spacecraft_merged.fits").exists()


def _make_mock_runner(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    tstart: float = 240000000.0,
    tend: float = 240000000.0 + 400.0 * SECONDS_PER_DAY,
    n_events: int = 17,
):
    def runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        calls.append((tool_name, dict(params)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"mock {tool_name}\n", encoding="utf-8")
        if atomic_output_param:
            out_path = Path(str(params[atomic_output_param]))
            _write_minimal_fits(out_path, tstart, tend, n_events=n_events)
        return CommandRecord(
            tool=tool_name,
            params={
                k: to_manifest_path(v, output_dir)
                if k in {"outfile", "evfile", "scfile", "infile", "infile1"}
                else v
                for k, v in params.items()
            },
            command=f"{tool_name} ...",
            status="completed",
            returncode=0,
            started_at=utc_now_iso(),
            finished_at=utc_now_iso(),
            elapsed_sec=0.05,
            log_path=to_manifest_path(log_path, output_dir),
        )

    return runner


def test_pfiles_non_semicolon_ignores_user_dir_and_uses_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    writable = tmp_path / "work_pfiles"
    monkeypatch.setenv("FERMI_DIR", "")
    monkeypatch.setenv("CONDA_PREFIX", "")

    # User pfiles directory without 'syspfiles' is NOT treated as syspfiles.
    assert build_isolated_pfiles(writable, ".:~/pfiles:/tmp/my_pfiles") == str(writable)

    # Colon-only PFILES keeps only entries containing 'syspfiles'.
    assert (
        build_isolated_pfiles(writable, ".:~/pfiles:/opt/fermi/syspfiles")
        == f"{writable};/opt/fermi/syspfiles"
    )

    # Fallback to FERMI_DIR/syspfiles first, then CONDA_PREFIX/share/fermitools/syspfiles.
    fermi_dir = tmp_path / "fermi_root"
    (fermi_dir / "syspfiles").mkdir(parents=True)
    conda_dir = tmp_path / "conda_env"
    (conda_dir / "share" / "fermitools" / "syspfiles").mkdir(parents=True)

    assert (
        build_isolated_pfiles(
            writable,
            ".:~/pfiles",
            conda_prefix=str(conda_dir),
            fermi_dir=str(fermi_dir),
        )
        == f"{writable};{fermi_dir / 'syspfiles'}"
    )
    assert (
        build_isolated_pfiles(
            writable,
            ".:~/pfiles",
            conda_prefix=str(conda_dir),
            fermi_dir="",
        )
        == f"{writable};{conda_dir / 'share' / 'fermitools' / 'syspfiles'}"
    )


def test_weekly_symlink_dedup_overlap_rejection_and_gap_warnings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, span_days=20.0)
    weekly_dir = tmp_path / "weekly"
    real_files = sorted(weekly_dir.glob("lat_photon_weekly_w*_p305_v001.fits"))
    assert len(real_files) == 2

    # 1) Duplicate symlink matching weekly_glob is deduplicated.
    symlink_path = weekly_dir / "lat_photon_weekly_w999_p305_v001.fits"
    symlink_path.symlink_to(real_files[0])
    scanned = scan_weekly_files(weekly_dir, "lat_photon_weekly_w*_p305_v001.fits")
    assert len(scanned) == 2

    cfg = load_config(cfg_path)
    staged = stage_inputs(cfg)
    assert len(staged.photon_list_path.read_text(encoding="utf-8").splitlines()) == 2
    assert staged.weekly_gaps == ()

    # 2) Interior gap >= 86400s triggers find_weekly_gaps and [WARNING] in check & stage-inputs.
    symlink_path.unlink()
    t0 = 240000000.0
    gap_file = weekly_dir / "lat_photon_weekly_w200_p305_v001.fits"
    _write_minimal_fits(
        gap_file,
        t0 + 25.0 * SECONDS_PER_DAY,
        t0 + 32.0 * SECONDS_PER_DAY,
        n_events=3,
    )
    scanned_with_gap = scan_weekly_files(weekly_dir, "lat_photon_weekly_w*_p305_v001.fits")
    gaps = find_weekly_gaps(scanned_with_gap)
    assert len(gaps) == 1
    assert gaps[0][0] == pytest.approx(t0 + 20.0 * SECONDS_PER_DAY)
    assert gaps[0][1] == pytest.approx(t0 + 25.0 * SECONDS_PER_DAY)

    assert cli.main(["init", "check", "-c", str(cfg_path)]) == 0
    check_out = capsys.readouterr().out
    assert "[WARNING] Interior weekly gap of 5.00 days" in check_out

    assert cli.main(["init", "stage-inputs", "-c", str(cfg_path)]) == 0
    stage_out = capsys.readouterr().out
    assert "[WARNING] Interior weekly gap of 5.00 days" in stage_out

    # 3) Overlapping weekly files (> 1s) are rejected with a clear ValueError.
    overlap_file = weekly_dir / "lat_photon_weekly_w201_p305_v001.fits"
    _write_minimal_fits(
        overlap_file,
        t0 + 30.0 * SECONDS_PER_DAY,
        t0 + 37.0 * SECONDS_PER_DAY,
        n_events=3,
    )
    with pytest.raises(ValueError, match="Overlapping weekly photon files detected"):
        scan_weekly_files(weekly_dir, "lat_photon_weekly_w*_p305_v001.fits")


def test_extract_cache_invalidation_and_irfs_independence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, span_days=30.0)
    # Fix explicit [tmin, tmax] inside weekly coverage so weekly replacement keeps [tmin, tmax].
    raw_cfg = cfg_path.read_text(encoding="utf-8")
    t0 = 240000000.0
    t1 = t0 + 30.0 * SECONDS_PER_DAY
    cfg_path.write_text(
        raw_cfg.replace('tmin = "auto"\ntmax = "auto"', f"tmin = {t0}\ntmax = {t1}"),
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)

    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t1))

    run_extract(cfg, target_ids=["TGT_ONE"])
    assert [t for t, _ in calls] == ["gtselect", "gtmktime"]

    # Changing irfs must NOT invalidate photon extraction.
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("P8R3_SOURCE_V3", "P8R3_CLEAN_V3"),
        encoding="utf-8",
    )
    calls.clear()
    run_extract(load_config(cfg_path), target_ids=["TGT_ONE"])
    assert calls == []

    # Replacing weekly file content within unchanged [tmin, tmax] invalidates extract cache.
    first_week = scan_weekly_files(tmp_path / "weekly", "lat_photon_weekly_w*_p305_v001.fits")[0]
    _write_minimal_fits(first_week.path, t0, first_week.tstop_met, n_events=12)
    os.utime(first_week.path, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
    calls.clear()
    run_extract(load_config(cfg_path), target_ids=["TGT_ONE"])
    assert [t for t, _ in calls] == ["gtselect", "gtmktime"]

    # Replacing spacecraft file content invalidates extract cache.
    sc_file = tmp_path / "lat_spacecraft_merged.fits"
    _write_minimal_fits(sc_file, t0, t1, n_events=9)
    os.utime(sc_file, ns=(time.time_ns() + 2_000_000, time.time_ns() + 2_000_000))
    calls.clear()
    run_extract(load_config(cfg_path), target_ids=["TGT_ONE"])
    assert [t for t, _ in calls] == ["gtselect", "gtmktime"]


def test_gti_compatibility_validation_and_init_all_skips_stale_target(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, span_days=200.0)
    cfg = load_config(cfg_path)
    t0 = 240000000.0
    t_old_end = t0 + 200.0 * SECONDS_PER_DAY

    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(
        extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_old_end)
    )
    monkeypatch.setattr(
        ltcube_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_old_end)
    )

    run_extract(cfg)

    # 1) Extended tmax invalidates TGT_ONE; re-extracting only TGT_TWO makes TGT_TWO valid
    #    and init all --target TGT_TWO / auto-selection skips stale TGT_ONE.
    t_new_end = t0 + 250.0 * SECONDS_PER_DAY
    _write_minimal_fits(
        tmp_path / "weekly" / "lat_photon_weekly_w099_p305_v001.fits",
        t_old_end,
        t_new_end,
        n_events=4,
    )
    monkeypatch.setattr(
        extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_new_end)
    )
    monkeypatch.setattr(
        ltcube_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_new_end)
    )
    assert cli.main(["init", "all", "-c", str(cfg_path), "--target", "TGT_TWO"]) == 0

    staged = stage_inputs(cfg)
    with pytest.raises(RuntimeError, match="init extract --target TGT_ONE"):
        select_gti_source_evfile(cfg, staged, gti_target_id="TGT_ONE")

    lt_manifest = read_ltcube_manifest(ltcube_manifest_path_for(cfg.paths.output_dir))
    assert lt_manifest.inputs["gti_target_id"] == "TGT_TWO"

    # 2) Changed gtmktime_filter rejects both explicit and auto GTI selection.
    cfg_diff_filter = load_config(
        Path(
            str(
                cfg_path.with_name("diff_filter.toml").write_text(
                    cfg_path.read_text(encoding="utf-8").replace(
                        "(DATA_QUAL>0)&&(LAT_CONFIG==1)", "(DATA_QUAL>0)"
                    ),
                    encoding="utf-8",
                )
                and cfg_path.with_name("diff_filter.toml")
            )
        )
    )
    with pytest.raises(RuntimeError, match="gtmktime_filter"):
        select_gti_source_evfile(cfg_diff_filter, staged, gti_target_id="TGT_TWO")
    with pytest.raises(RuntimeError, match="init extract"):
        select_gti_source_evfile(cfg_diff_filter, staged)

    # 3) Changed spacecraft content invalidates TGT_TWO GTI compatibility.
    sc_file = tmp_path / "lat_spacecraft_merged.fits"
    _write_minimal_fits(sc_file, t0, t_new_end, n_events=8)
    os.utime(sc_file, ns=(time.time_ns() + 3_000_000, time.time_ns() + 3_000_000))
    staged_new_sc = stage_inputs(cfg)
    with pytest.raises(RuntimeError, match="spacecraft_fingerprint"):
        select_gti_source_evfile(cfg, staged_new_sc, gti_target_id="TGT_TWO")
    with pytest.raises(RuntimeError, match="init extract"):
        select_gti_source_evfile(cfg, staged_new_sc)


def test_ltcube_invalidation_and_forward_extension_reuse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, chunk_days=182.625, span_days=400.0)
    cfg = load_config(cfg_path)
    t0 = 240000000.0
    t_400 = t0 + 400.0 * SECONDS_PER_DAY

    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr(extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_400))
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_400))

    run_extract(cfg)
    m1 = run_ltcube(cfg)
    assert [c.chunk_id for c in m1.chunks] == ["c000", "c001", "c002"]
    assert [c.is_full_window for c in m1.chunks] == [True, True, False]
    assert m1.full_ltcube.chunk_list_path == "init/ltcube/chunk_list.txt"
    chunk_list_file = cfg.paths.output_dir / "init" / "ltcube" / "chunk_list.txt"
    assert chunk_list_file.is_file()
    assert len(chunk_list_file.read_text(encoding="utf-8").splitlines()) == 3

    # 1) Replacing spacecraft content in same time range invalidates all chunks & merge.
    sc_file = tmp_path / "lat_spacecraft_merged.fits"
    _write_minimal_fits(sc_file, t0, t_400, n_events=11)
    os.utime(sc_file, ns=(time.time_ns() + 1_000_000, time.time_ns() + 1_000_000))
    run_extract(cfg)
    calls.clear()
    run_ltcube(cfg)
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3
    assert len([t for t, _ in calls if t == "gtltsum"]) == 1

    # 2) Replacing GTI evfile content in same time range invalidates all chunks & merge.
    gti_one = cfg.paths.output_dir / "init" / "targets" / "TGT_ONE" / "TGT_ONE_ev_gti.fits"
    _write_minimal_fits(gti_one, t0, t_400, n_events=23)
    os.utime(gti_one, ns=(time.time_ns() + 2_000_000, time.time_ns() + 2_000_000))
    calls.clear()
    run_ltcube(cfg)
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3
    assert len([t for t, _ in calls if t == "gtltsum"]) == 1

    # 3) Switching --gti-target invalidates all chunks & merge.
    calls.clear()
    m_tgt2 = run_ltcube(cfg, gti_target_id="TGT_TWO")
    assert m_tgt2.inputs["gti_target_id"] == "TGT_TWO"
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3
    assert len([t for t, _ in calls if t == "gtltsum"]) == 1

    # 4) Changing zmax_deg invalidates all chunks & merge.
    raw_cfg = cfg_path.read_text(encoding="utf-8")
    cfg_path.write_text(raw_cfg.replace("zmax_deg = 90.0", "zmax_deg = 100.0"), encoding="utf-8")
    calls.clear()
    run_ltcube(load_config(cfg_path), gti_target_id="TGT_TWO")
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3
    assert len([t for t, _ in calls if t == "gtltsum"]) == 1

    # 5) Changing chunk_days invalidates chunks & merge.
    cfg_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("chunk_days = 182.625", "chunk_days = 150.0"),
        encoding="utf-8",
    )
    calls.clear()
    m_150 = run_ltcube(load_config(cfg_path), gti_target_id="TGT_TWO")
    assert len(m_150.chunks) == 3
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3

    # Restore chunk_days=182.625 baseline before forward extension test.
    cfg_path.write_text(raw_cfg, encoding="utf-8")
    cfg = load_config(cfg_path)
    run_ltcube(cfg, gti_target_id="TGT_ONE")

    # 6) Forward mission extension (400d -> 560d): c000 & c001 full chunks are REUSED;
    #    only c002 (previously partial) and c003 (new) build, and gtltsum re-merges.
    t_560 = t0 + 560.0 * SECONDS_PER_DAY
    extra_week = tmp_path / "weekly" / "lat_photon_weekly_w099_p305_v001.fits"
    _write_minimal_fits(extra_week, t_400, t_560, n_events=6)
    _write_minimal_fits(sc_file, t0, t_560, n_events=14)
    os.utime(sc_file, ns=(time.time_ns() + 3_000_000, time.time_ns() + 3_000_000))

    monkeypatch.setattr(extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_560))
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_560))
    run_extract(cfg, target_ids=["TGT_ONE"])
    calls.clear()
    m_ext = run_ltcube(cfg, gti_target_id="TGT_ONE")
    rebuilt_ltcubes = [
        Path(str(p["outfile"])).name for tool, p in calls if tool == "gtltcube"
    ]
    assert rebuilt_ltcubes == ["ltcube_c002.fits", "ltcube_c003.fits"]
    assert [t for t, _ in calls].count("gtltsum") == 1
    assert len(m_ext.chunks) == 4
    assert [c.is_full_window for c in m_ext.chunks] == [True, True, True, False]
    assert len(chunk_list_file.read_text(encoding="utf-8").splitlines()) == 4

    # 7) Shrinking tend invalidates reuse and rebuilds all chunks.
    extra_week.unlink()
    _write_minimal_fits(sc_file, t0, t_400, n_events=15)
    os.utime(sc_file, ns=(time.time_ns() + 4_000_000, time.time_ns() + 4_000_000))
    monkeypatch.setattr(extract_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_400))
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", _make_mock_runner(calls, tend=t_400))
    run_extract(cfg, target_ids=["TGT_ONE"])
    calls.clear()
    run_ltcube(cfg, gti_target_id="TGT_ONE")
    assert len([t for t, _ in calls if t == "gtltcube"]) == 3

    # 8) Corrupt ltcube_manifest.json with overwrite=False raises clear RuntimeError (--force).
    ltcube_manifest_path_for(cfg.paths.output_dir).write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="--force"):
        run_ltcube(cfg, gti_target_id="TGT_ONE")


def test_non_fermitools_exceptions_record_failed_status_and_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, chunk_days=182.625, span_days=400.0)
    cfg = load_config(cfg_path)
    t0 = 240000000.0
    t_400 = t0 + 400.0 * SECONDS_PER_DAY

    # 1) Generic exception during extract after gtselect preserves gtselect command & sets error.
    calls: list[tuple[str, dict[str, Any]]] = []
    base_runner = _make_mock_runner(calls, tend=t_400)

    def extract_crash_on_events_count(evfile_path: Path) -> int:
        raise OSError("corrupt FITS header")

    monkeypatch.setattr(extract_mod, "run_fermitools_app", base_runner)
    monkeypatch.setattr(extract_mod, "_read_events_count", extract_crash_on_events_count)

    with pytest.raises(RuntimeError, match="Extraction failed"):
        run_extract(cfg, target_ids=["TGT_ONE"])

    em = read_extract_manifest(extract_manifest_path_for(cfg.paths.output_dir, "TGT_ONE"))
    assert em.status == "failed"
    assert em.error == "OSError: corrupt FITS header"
    assert [cmd.tool for cmd in em.commands] == ["gtselect", "gtmktime"]

    # Fix extract so we can test chunk and merge failures.
    monkeypatch.setattr(extract_mod, "_read_events_count", lambda _p: 10)
    run_extract(cfg, target_ids=["TGT_ONE"])

    # 2) Generic exception in chunk worker records status="failed" and error on ChunkRecord.
    def chunk_crash_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        if tool_name == "gtltcube" and "ltcube_c001" in str(params.get("outfile", "")):
            raise OSError("disk full")
        return base_runner(
            tool_name,
            params,
            log_path=log_path,
            output_dir=output_dir,
            atomic_output_param=atomic_output_param,
        )

    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", chunk_crash_runner)
    with pytest.raises(RuntimeError, match="c001"):
        run_ltcube(cfg)

    lm_chunk_fail = read_ltcube_manifest(ltcube_manifest_path_for(cfg.paths.output_dir))
    c001 = [c for c in lm_chunk_fail.chunks if c.chunk_id == "c001"][0]
    assert c001.status == "failed"
    assert c001.error == "OSError: disk full"
    assert [cmd.tool for cmd in c001.commands] == ["gtselect"]

    # 3) Generic exception in gtltsum merge records status="failed" and error on full_ltcube.
    def merge_crash_runner(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        output_dir: Path,
        atomic_output_param: str | None = None,
    ) -> CommandRecord:
        if tool_name == "gtltsum":
            raise OSError("merge IO failure")
        return base_runner(
            tool_name,
            params,
            log_path=log_path,
            output_dir=output_dir,
            atomic_output_param=atomic_output_param,
        )

    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", merge_crash_runner)
    with pytest.raises(OSError, match="merge IO failure"):
        run_ltcube(cfg)

    lm_merge_fail = read_ltcube_manifest(ltcube_manifest_path_for(cfg.paths.output_dir))
    assert lm_merge_fail.full_ltcube.status == "failed"
    assert lm_merge_fail.full_ltcube.error == "OSError: merge IO failure"
    assert lm_merge_fail.full_ltcube.chunk_list_path == "init/ltcube/chunk_list.txt"


def test_multiworker_process_pool_and_worker_crash_recording(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(
        tmp_path, n_weeks=2, chunk_days=182.625, span_days=400.0, n_workers=2
    )
    cfg = load_config(cfg_path)
    t0 = 240000000.0
    t_400 = t0 + 400.0 * SECONDS_PER_DAY

    # Build a real picklable/spawnable fake fermitools package + CLI stubs on PATH.
    fake_pkg_dir = tmp_path / "fake_site" / "fermitools"
    fake_pkg_dir.mkdir(parents=True)
    (fake_pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (fake_pkg_dir / "GtApp.py").write_text(
        textwrap.dedent(
            """\
            class _Pars(dict):
                pass


            class GtApp:
                def __init__(self, app_name: str) -> None:
                    self.app = app_name
                    self.pars = _Pars()

                def __setitem__(self, key: str, value) -> None:
                    self.pars[key] = value
            """
        ),
        encoding="utf-8",
    )

    fake_bin_dir = tmp_path / "fake_bin"
    fake_bin_dir.mkdir(parents=True)
    for tool_name in ("gtselect", "gtmktime", "gtltcube", "gtltsum"):
        tool_script = fake_bin_dir / tool_name
        tool_script.write_text(
            textwrap.dedent(
                f"""\
                #!{sys.executable}
                import sys
                import numpy as np
                from astropy.io import fits

                args = dict(item.split("=", 1) for item in sys.argv[1:] if "=" in item)
                out_path = args["outfile"]
                primary = fits.PrimaryHDU()
                primary.header["TSTART"] = {t0}
                primary.header["TSTOP"] = {t_400}
                col = fits.Column(name="TIME", format="D", array=np.linspace({t0}, {t_400}, 7))
                events = fits.BinTableHDU.from_columns([col], name="EVENTS")
                fits.HDUList([primary, events]).writeto(out_path, overwrite=True)
                print("ok {tool_name}")
                """
            ),
            encoding="utf-8",
        )
        tool_script.chmod(0o755)

    syspfiles_dir = tmp_path / "syspfiles"
    syspfiles_dir.mkdir()
    monkeypatch.setenv("PFILES", f"{tmp_path / 'user_pfiles'};{syspfiles_dir}")
    monkeypatch.syspath_prepend(str(tmp_path / "fake_site"))
    old_pp = os.environ.get("PYTHONPATH", "")
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{tmp_path / 'fake_site'}:{Path(__file__).resolve().parents[1] / 'src'}"
        + (f":{old_pp}" if old_pp else ""),
    )
    monkeypatch.setenv("PATH", f"{fake_bin_dir}:{os.environ.get('PATH', '')}")

    # Real ProcessPoolExecutor (n_workers=2) across extract and ltcube.
    extracted = run_extract(cfg)
    assert [m.status for m in extracted] == ["completed", "completed"]
    lt_manifest = run_ltcube(cfg)
    assert lt_manifest.full_ltcube.status == "completed"
    assert [c.status for c in lt_manifest.chunks] == ["completed", "completed", "completed"]

    # Verify parent as_completed crash handling records status="failed" & error in manifests.
    class CrashPool:
        def __init__(self, max_workers: int) -> None:
            pass

        def __enter__(self) -> CrashPool:
            return self

        def __exit__(self, *args: object) -> None:
            return None

        def submit(self, fn: Any, *args: Any, **kwargs: Any) -> Future[Any]:
            fut: Future[Any] = Future()
            fut.set_exception(RuntimeError("worker segfault"))
            return fut

    raw_cfg = cfg_path.read_text(encoding="utf-8")
    cfg_force = load_config(
        Path(
            str(
                cfg_path.with_name("force.toml").write_text(
                    raw_cfg.replace("overwrite = false", "overwrite = true"),
                    encoding="utf-8",
                )
                and cfg_path.with_name("force.toml")
            )
        )
    )

    monkeypatch.setattr(extract_mod, "ProcessPoolExecutor", CrashPool)
    with pytest.raises(RuntimeError, match="Extraction failed"):
        run_extract(cfg_force)
    em_crash = read_extract_manifest(extract_manifest_path_for(cfg.paths.output_dir, "TGT_ONE"))
    assert em_crash.status == "failed"
    assert em_crash.error == "RuntimeError: worker segfault"

    # Restore valid extract manifests before testing ltcube worker crash handler.
    monkeypatch.undo()
    monkeypatch.setenv("PFILES", f"{tmp_path / 'user_pfiles'};{syspfiles_dir}")
    monkeypatch.syspath_prepend(str(tmp_path / "fake_site"))
    monkeypatch.setenv(
        "PYTHONPATH",
        f"{tmp_path / 'fake_site'}:{Path(__file__).resolve().parents[1] / 'src'}"
        + (f":{old_pp}" if old_pp else ""),
    )
    monkeypatch.setenv("PATH", f"{fake_bin_dir}:{os.environ.get('PATH', '')}")
    run_extract(cfg_force)

    monkeypatch.setattr(ltcube_mod, "ProcessPoolExecutor", CrashPool)
    with pytest.raises(RuntimeError, match="Livetime cube generation failed"):
        run_ltcube(cfg_force)
    lm_crash = read_ltcube_manifest(ltcube_manifest_path_for(cfg.paths.output_dir))
    assert lm_crash.chunks[0].status == "failed"
    assert lm_crash.chunks[0].error == "RuntimeError: worker segfault"


def test_interprocess_flock_contention(tmp_path: Path) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=1, span_days=20.0)
    cfg = load_config(cfg_path)
    staged = stage_inputs(cfg)

    extract_lock = cfg.paths.output_dir / "init" / "targets" / "TGT_ONE" / ".extract.lock"
    ltcube_lock = cfg.paths.output_dir / "init" / "ltcube" / ".ltcube.lock"

    holder_code = (
        "import fcntl, sys, time; "
        "from pathlib import Path; "
        "p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
        "f = p.open('a+'); "
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
        "print('locked', flush=True); "
        "time.sleep(30)"
    )

    for lock_path, action in (
        (extract_lock, lambda: run_extract(cfg, target_ids=["TGT_ONE"], staged=staged)),
        (ltcube_lock, lambda: run_ltcube(cfg, staged=staged)),
    ):
        proc = subprocess.Popen(
            [sys.executable, "-c", holder_code, str(lock_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "locked"
            with pytest.raises(RuntimeError, match="already running"):
                action()
        finally:
            proc.terminate()
            proc.wait(timeout=5)


def test_multi_worker_lock_contention_preserves_existing_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=1, span_days=20.0)
    cfg_one = load_config(cfg_path)
    calls: list[tuple[str, dict[str, object]]] = []
    runner = _make_mock_runner(calls)
    monkeypatch.setattr(extract_mod, "run_fermitools_app", runner)
    run_extract(cfg_one)

    # Confirm both completed manifests exist before testing contention.
    m1_path = extract_manifest_path_for(cfg_one.paths.output_dir, "TGT_ONE")
    m2_path = extract_manifest_path_for(cfg_one.paths.output_dir, "TGT_TWO")
    m1_before = m1_path.read_text(encoding="utf-8")
    m2_before = m2_path.read_text(encoding="utf-8")

    # Configure n_workers=2 and hold both target locks in separate processes.
    cfg_two_path = cfg_path.with_name("two_workers.toml")
    cfg_two_path.write_text(
        cfg_path.read_text(encoding="utf-8").replace("n_workers = 1", "n_workers = 2"),
        encoding="utf-8",
    )
    cfg_two = load_config(cfg_two_path)
    staged = stage_inputs(cfg_two)

    holder_code = (
        "import fcntl, sys, time; "
        "from pathlib import Path; "
        "p = Path(sys.argv[1]); p.parent.mkdir(parents=True, exist_ok=True); "
        "f = p.open('a+'); "
        "fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); "
        "print('locked', flush=True); "
        "time.sleep(30)"
    )
    lock1 = cfg_two.paths.output_dir / "init" / "targets" / "TGT_ONE" / ".extract.lock"
    lock2 = cfg_two.paths.output_dir / "init" / "targets" / "TGT_TWO" / ".extract.lock"

    procs = [
        subprocess.Popen(
            [sys.executable, "-c", holder_code, str(lp)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for lp in (lock1, lock2)
    ]
    try:
        for proc in procs:
            assert proc.stdout is not None
            assert proc.stdout.readline().strip() == "locked"

        with pytest.raises(RuntimeError, match="lock contention"):
            run_extract(cfg_two, staged=staged)
    finally:
        for proc in procs:
            proc.terminate()
            proc.wait(timeout=5)

    # Existing completed manifests must remain untouched.
    assert m1_path.read_text(encoding="utf-8") == m1_before
    assert m2_path.read_text(encoding="utf-8") == m2_before


def test_chunk_list_write_error_records_merge_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg_path = _setup_workspace(tmp_path, n_weeks=2, span_days=20.0, chunk_days=15.0)
    cfg = load_config(cfg_path)
    calls: list[tuple[str, dict[str, object]]] = []
    runner = _make_mock_runner(calls)
    monkeypatch.setattr(extract_mod, "run_fermitools_app", runner)
    monkeypatch.setattr(ltcube_mod, "run_fermitools_app", runner)
    run_extract(cfg)

    def fail_chunk_list_write(path: Path, content: str) -> None:
        raise OSError("disk full writing chunk_list.txt")

    monkeypatch.setattr(ltcube_mod, "atomic_write_text", fail_chunk_list_write)

    with pytest.raises(OSError, match="disk full"):
        run_ltcube(cfg)

    manifest = read_ltcube_manifest(ltcube_manifest_path_for(cfg.paths.output_dir))
    assert manifest.full_ltcube.status == "failed"
    assert manifest.full_ltcube.chunk_list_path is None
    assert manifest.full_ltcube.error == "OSError: disk full writing chunk_list.txt"
