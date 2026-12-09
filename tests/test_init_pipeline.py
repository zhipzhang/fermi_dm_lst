"""Unit and integration tests for Stage 1 (``fermi_dm_lst.init``) with ``trackyou``."""

from __future__ import annotations

import os
import sys
import types
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from trackyou import Manifest, ManifestNotReadyError

from fermi_dm_lst import cli
from fermi_dm_lst.config import SECONDS_PER_DAY, load_config
from fermi_dm_lst.init import (
    build_isolated_pfiles,
    extract_manifest_path_for,
    find_weekly_gaps,
    init_manifest_path_for,
    isolated_pfiles_env,
    ltcube_manifest_path_for,
    plan_chunks,
    resolve_gti_evfile,
    run_extract,
    run_gt,
    run_ltcube,
    scan_weekly_files,
    stage_inputs,
)


def _write_fake_weekly_fits(path: Path, tstart: float, tstop: float, n_events: int = 10) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"TSTART={tstart}\nTSTOP={tstop}\nNAXIS2={n_events}\n", encoding="utf-8")


def _install_fake_fits_readers(monkeypatch: pytest.MonkeyPatch) -> None:
    import astropy.io.fits as fits

    def _getheader(fits_path: Path, ext: Any = 0) -> dict[str, float]:
        kv: dict[str, float] = {}
        for line in Path(fits_path).read_text(encoding="utf-8").splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = float(v.strip())
        return kv

    def _getval(ev_path: Path, keyword: str, extname: str | None = None) -> int:
        for line in Path(ev_path).read_text(encoding="utf-8").splitlines():
            if line.startswith(f"{keyword}="):
                return int(line.split("=", 1)[1].strip())
        return 42

    monkeypatch.setattr(fits, "getheader", _getheader)
    monkeypatch.setattr(fits, "getval", _getval)


def _setup_workspace(
    tmp_path: Path,
    *,
    n_weeks: int = 3,
    week_days: float = 10.0,
    chunk_days: float = 15.0,
    copy_spacecraft: bool = False,
    n_workers: int = 1,
) -> Path:
    weekly_dir = tmp_path / "weekly"
    t0 = 240000000.0
    step = week_days * SECONDS_PER_DAY
    for idx in range(n_weeks):
        _write_fake_weekly_fits(
            weekly_dir / f"lat_photon_weekly_w{idx:03d}_p305_v001.fits",
            t0 + idx * step,
            t0 + (idx + 1) * step,
        )
    sc_file = tmp_path / "lat_spacecraft_merged.fits"
    sc_file.write_bytes(b"SPACECRAFT_FT2_PAYLOAD_V1")

    cfg_path = tmp_path / "init.toml"
    cfg_path.write_text(
        f"""
[data]
weekly_dir = "{weekly_dir.as_posix()}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{sc_file.as_posix()}"
copy_spacecraft = {"true" if copy_spacecraft else "false"}
tmin = "auto"
tmax = "auto"
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"

[init]
output_dir = "{(tmp_path / "outputs").as_posix()}"
n_workers = {n_workers}
chatter = 2

[init.extract]
evclass = 128
evtype = 3
emin_mev = 100.0
emax_mev = 1000000.0
roi_width_deg = 10.0
cone_margin_deg = 2.0

[init.ltcube]
chunk_days = {chunk_days}
dcostheta = 0.025
binsz_deg = 1.0
phibins = 0

[[targets]]
id = "T1"
ra_deg = 120.0
dec_deg = 30.0
fl16y_name = "FL16Y J0800.0+3000"
fgl4_name = "4FGL J0800.0+3000"
enabled = true
""",
        encoding="utf-8",
    )
    return cfg_path


def _make_fake_run_gt(
    calls: list[tuple[str, dict[str, Any]]],
    *,
    fail_on: set[tuple[str, str]] | None = None,
):
    fail_targets = fail_on or set()

    def _fake_run_gt(
        tool_name: str,
        params: dict[str, Any],
        *,
        log_path: Path,
        step: Any = None,
    ) -> None:
        calls.append((tool_name, dict(params)))
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(f"ran {tool_name}\n", encoding="utf-8")

        out_str = str(params.get("outfile", ""))
        argv = [tool_name] + [f"{k}={v}" for k, v in params.items()]
        should_fail = any(
            tool_name == bad_tool and (not substr or substr in log_path.name or substr in out_str)
            for bad_tool, substr in fail_targets
        )
        if step is not None:
            step.record_command(
                program=tool_name,
                argv=argv,
                shell=f"{tool_name} ...",
                returncode=2 if should_fail else 0,
                log_file=log_path,
                elapsed_seconds=0.05,
            )
        if should_fail:
            raise RuntimeError(f"{tool_name} failed with returncode=2 (see {log_path}).")

        if out_str:
            out_path = Path(out_str)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(f"TOOL={tool_name}\nNAXIS2=777\n", encoding="utf-8")

    return _fake_run_gt


# ---------------------------------------------------------------------------
# Fermitools PFILES isolation & GtApp runner
# ---------------------------------------------------------------------------


def test_build_isolated_pfiles_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    syspfiles = tmp_path / "share" / "fermitools" / "syspfiles"
    syspfiles.mkdir(parents=True)
    writable = tmp_path / "pfiles_tmp"
    writable.mkdir()

    val = build_isolated_pfiles(writable, base_pfiles="", conda_prefix=str(tmp_path), fermi_dir="")
    assert val == f"{writable};{syspfiles}"

    monkeypatch.setenv("PFILES", f"/old/write;{syspfiles}")
    with isolated_pfiles_env("gtselect") as child_env:
        assert child_env["PFILES"].endswith(f";{syspfiles}")
        assert not child_env["PFILES"].startswith("/old/write")
    assert os.environ["PFILES"] == f"/old/write;{syspfiles}"


def test_run_gt_executes_and_raises_on_nonzero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _FakePars(dict):
        def __getitem__(self, key: str) -> Any:
            val = super().__getitem__(key)
            if val is None:
                raise ValueError("empty par")
            return val

    class _FakeGtApp:
        def __init__(self, tool: str) -> None:
            self.app = tool
            self.pars = _FakePars({"infile": "", "outfile": "", "empty_default": None})

        def __setitem__(self, key: str, value: Any) -> None:
            self.pars[key] = value

    fake_mod = types.ModuleType("fermitools.GtApp")
    fake_mod.GtApp = _FakeGtApp  # type: ignore[attr-defined]
    fake_pkg = types.ModuleType("fermitools")
    fake_pkg.GtApp = fake_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fermitools", fake_pkg)
    monkeypatch.setitem(sys.modules, "fermitools.GtApp", fake_mod)

    def _subproc_ok(argv, **kwargs):
        out_arg = next(a.split("=", 1)[1] for a in argv if a.startswith("outfile="))
        Path(out_arg).write_text("OK", encoding="utf-8")
        return types.SimpleNamespace(returncode=0)

    monkeypatch.setattr("fermi_dm_lst.init.fermitools.subprocess.run", _subproc_ok)
    dest = tmp_path / "out.fits"
    run_gt("gtselect", {"infile": "in.fits", "outfile": str(dest)}, log_path=tmp_path / "ok.log")
    assert dest.read_text(encoding="utf-8") == "OK"

    monkeypatch.setattr(
        "fermi_dm_lst.init.fermitools.subprocess.run",
        lambda argv, **kwargs: types.SimpleNamespace(returncode=3),
    )
    with pytest.raises(RuntimeError, match="returncode=3"):
        run_gt("gtselect", {"infile": "in.fits", "outfile": str(dest)}, log_path=tmp_path / "f.log")


# ---------------------------------------------------------------------------
# Weekly scanning, gap detection, and chunk planning
# ---------------------------------------------------------------------------


def test_weekly_scan_overlap_and_gaps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_fits_readers(monkeypatch)
    wdir = tmp_path / "weekly"
    _write_fake_weekly_fits(
        wdir / "w002.fits",
        240000000.0 + 3 * SECONDS_PER_DAY,
        240000000.0 + 4 * SECONDS_PER_DAY,
    )
    _write_fake_weekly_fits(wdir / "w001.fits", 240000000.0, 240000000.0 + 1 * SECONDS_PER_DAY)

    files = scan_weekly_files(wdir, "w*.fits")
    assert [f.path.name for f in files] == ["w001.fits", "w002.fits"]
    gaps = find_weekly_gaps(files)
    assert len(gaps) == 1
    assert float(gaps[0]["end_met"]) - float(gaps[0]["start_met"]) == pytest.approx(  # type: ignore[arg-type]
        2 * SECONDS_PER_DAY
    )

    _write_fake_weekly_fits(
        wdir / "w003.fits",
        240000000.0 + 0.5 * SECONDS_PER_DAY,
        240000000.0 + 1.5 * SECONDS_PER_DAY,
    )
    with pytest.raises(ValueError, match="Overlapping"):
        scan_weekly_files(wdir, "w*.fits")


def test_plan_chunks_deterministic() -> None:
    t0 = 240000000.0
    chunks = plan_chunks(t0, t0 + 25.0 * SECONDS_PER_DAY, chunk_days=10.0)
    assert [c.chunk_id for c in chunks] == ["c000", "c001", "c002"]
    assert [c.is_full_window for c in chunks] == [True, True, False]
    assert chunks[-1].tend_met == pytest.approx(t0 + 25.0 * SECONDS_PER_DAY)


# ---------------------------------------------------------------------------
# Layer 1, 2, 3 trackyou verification: Fresh, Reuse, Invalidate, Dry-run, Fail
# ---------------------------------------------------------------------------


def test_layer1_stage_inputs_copy_spacecraft_reuse_invalidate_and_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_fits_readers(monkeypatch)
    cfg = load_config(_setup_workspace(tmp_path, copy_spacecraft=True))
    mpath = init_manifest_path_for(cfg.init.output_dir)

    # 1. Dry-run writes nothing
    dry = stage_inputs(cfg, dry_run=True)
    assert dry.steps["stage_inputs"].status == "dry_run"
    assert not mpath.exists()

    # 2. Fresh run stages photon_list.txt + copies spacecraft FT2
    m1 = stage_inputs(cfg)
    assert m1.status == "completed"
    assert m1.products["photon_list"] == "photon_list.txt"
    assert m1.products["spacecraft"] == "lat_spacecraft_merged.fits"
    plist = m1.resolve_path(m1.products["photon_list"])
    copied_sc = m1.resolve_path(m1.products["spacecraft"])
    assert plist.is_file() and copied_sc.is_file()
    assert m1.verify_outputs() == []

    # 3. Idempotent rerun reuses without rewriting photon_list.txt
    mtime_before = plist.stat().st_mtime_ns
    m2 = stage_inputs(cfg)
    assert m2.steps["stage_inputs"].status == "reused"
    assert plist.stat().st_mtime_ns == mtime_before

    # 4. Deleting output invalidates and reruns
    plist.unlink()
    m3 = stage_inputs(cfg)
    assert m3.steps["stage_inputs"].status == "completed"
    assert "missing" in (m3.steps["stage_inputs"].reason or "")


def test_layer2_extract_fresh_reuse_invalidate_dry_run_and_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_fits_readers(monkeypatch)
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(calls))

    cfg = load_config(_setup_workspace(tmp_path))
    mpath = extract_manifest_path_for(cfg.init.output_dir, "T1")

    # 1. Dry-run executes nothing and writes no manifest
    dry = run_extract(cfg, dry_run=True)
    assert dry["T1"].steps["extract"].status == "dry_run"
    assert calls == []
    assert not mpath.exists()

    # 2. Fresh run runs gtselect + gtmktime, deletes temp sel file, records both commands
    res = run_extract(cfg)
    assert res["T1"].status == "completed"
    assert res["T1"].summary["n_events"] == 777
    assert [c[0] for c in calls] == ["gtselect", "gtmktime"]

    loaded = Manifest.load(mpath, workspace=cfg.init.output_dir, require_ready=True)
    assert loaded.products["evfile"] == "T1_ev_gti.fits"
    assert [cmd.program for cmd in loaded.steps["extract"].commands] == ["gtselect", "gtmktime"]
    assert loaded.verify_outputs() == []
    assert not list(mpath.parent.glob("*.tmp.fits"))

    # 3. Idempotent rerun skips Fermitools and restores n_events
    res2 = run_extract(cfg)
    assert res2["T1"].steps["extract"].status == "reused"
    assert res2["T1"].summary["n_events"] == 777
    assert len(calls) == 2

    # 4. Parameter change invalidates
    cfg_zmax = replace(cfg, data=replace(cfg.data, zmax_deg=100.0))
    res3 = run_extract(cfg_zmax)
    assert res3["T1"].steps["extract"].status == "completed"
    assert "zmax_deg" in (res3["T1"].steps["extract"].reason or "")
    assert len(calls) == 4

    # 5. Failure marks manifest failed and recovers on retry
    monkeypatch.setattr(
        "fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(calls, fail_on={("gtmktime", "")})
    )
    with pytest.raises(RuntimeError, match="T1"):
        run_extract(cfg_zmax, force=True)

    with pytest.raises(ManifestNotReadyError):
        Manifest.load(mpath, workspace=cfg.init.output_dir, require_ready=True)

    failed = Manifest.load(mpath, workspace=cfg.init.output_dir, require_ready=False)
    assert failed.status == "failed"
    assert [cmd.program for cmd in failed.steps["extract"].commands] == ["gtselect", "gtmktime"]

    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(calls))
    recovered = run_extract(cfg_zmax)
    assert recovered["T1"].status == "completed"


def test_layer3_ltcube_fresh_reuse_prune_dry_run_and_partial_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _install_fake_fits_readers(monkeypatch)
    ext_calls: list[tuple[str, dict[str, Any]]] = []
    lt_calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(ext_calls))

    cfg = load_config(_setup_workspace(tmp_path, n_weeks=3, week_days=10.0, chunk_days=15.0))
    staged = stage_inputs(cfg)
    run_extract(cfg, stage_manifest=staged)
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(lt_calls))
    lt_mpath = ltcube_manifest_path_for(cfg.init.output_dir)

    # 1. Dry-run cascades from chunks to merge_ltcube with zero writes
    dry_lt = run_ltcube(cfg, stage_manifest=staged, dry_run=True)
    assert dry_lt.steps["chunk:c000"].status == "dry_run"
    assert dry_lt.steps["chunk:c001"].status == "dry_run"
    assert dry_lt.steps["merge_ltcube"].status == "dry_run"
    assert lt_calls == []
    assert not lt_mpath.exists()

    # 2. Partial failure: c000 succeeds, c001 fails -> manifest marked failed
    monkeypatch.setattr(
        "fermi_dm_lst.init.fermitools.run_gt",
        _make_fake_run_gt(lt_calls, fail_on={("gtltcube", "c001")}),
    )
    with pytest.raises(RuntimeError, match="c001"):
        run_ltcube(cfg, stage_manifest=staged)
    with pytest.raises(ManifestNotReadyError):
        Manifest.load(lt_mpath, workspace=cfg.init.output_dir, require_ready=True)

    # 3. Retry reuses c000 and only runs c001 + gtltsum
    lt_calls.clear()
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(lt_calls))
    lt_m = run_ltcube(cfg, stage_manifest=staged)
    assert lt_m.steps["chunk:c000"].status == "reused"
    assert lt_m.steps["chunk:c001"].status == "completed"
    assert lt_m.steps["merge_ltcube"].status == "completed"
    assert [c[0] for c in lt_calls] == ["gtselect", "gtltcube", "gtltsum"]
    assert lt_m.products["full_ltcube"] == "ltcube_full.fits"
    assert lt_m.verify_outputs() == []

    # 4. Idempotent rerun skips every chunk and merge
    lt_calls.clear()
    lt_m2 = run_ltcube(cfg, stage_manifest=staged)
    assert lt_m2.steps["chunk:c000"].status == "reused"
    assert lt_m2.steps["chunk:c001"].status == "reused"
    assert lt_m2.steps["merge_ltcube"].status == "reused"
    assert lt_calls == []

    # 5. Changing chunk_days -> 1 chunk (copy instead of gtltsum) and prunes stale c001
    cfg_single = replace(
        cfg, init=replace(cfg.init, ltcube=replace(cfg.init.ltcube, chunk_days=40.0))
    )
    lt_m3 = run_ltcube(cfg_single, stage_manifest=staged)
    assert lt_m3.summary["n_chunks"] == 1
    assert [c[0] for c in lt_calls] == ["gtselect", "gtltcube"]
    pruned = Manifest.load(lt_mpath, workspace=cfg.init.output_dir, require_ready=True)
    assert set(pruned.steps.keys()) == {"chunk:c000", "merge_ltcube"}


def test_resolve_gti_evfile_validation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_fits_readers(monkeypatch)
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(calls))

    cfg = load_config(_setup_workspace(tmp_path))
    staged = stage_inputs(cfg)

    with pytest.raises(RuntimeError, match="No compatible completed target extraction"):
        resolve_gti_evfile(cfg, staged)

    run_extract(cfg, stage_manifest=staged)
    tid, evfile = resolve_gti_evfile(cfg, staged)
    assert tid == "T1" and evfile.is_file()

    cfg_bad = replace(cfg, data=replace(cfg.data, gtmktime_filter="DATA_QUAL>0"))
    with pytest.raises(RuntimeError, match="gtmktime_filter"):
        resolve_gti_evfile(cfg_bad, staged)


def test_cli_init_all_dry_run_run_and_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    _install_fake_fits_readers(monkeypatch)
    calls: list[tuple[str, dict[str, Any]]] = []
    monkeypatch.setattr("fermi_dm_lst.init.fermitools.run_gt", _make_fake_run_gt(calls))

    cfg_path = _setup_workspace(tmp_path, n_weeks=2, week_days=10.0, chunk_days=10.0)

    assert cli.main(["init", "all", "-c", str(cfg_path), "--dry-run"]) == 0
    assert calls == []
    assert "[DRY-RUN]" in capsys.readouterr().out

    assert cli.main(["init", "all", "-c", str(cfg_path)]) == 0
    assert len(calls) > 0

    assert cli.main(["init", "check", "-c", str(cfg_path)]) == 0
    out = capsys.readouterr().out
    assert "Stage inputs manifest: completed" in out
    assert "extract=completed (n_events=777)" in out
    assert "chunks=2/2 ready" in out
