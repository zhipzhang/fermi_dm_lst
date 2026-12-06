"""Unit tests for Stage 1 JSON manifests, portable paths, and atomic writes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fermi_dm_lst.init.manifests import (
    SCHEMA_VERSION,
    ChunkRecord,
    CommandRecord,
    ExtractManifest,
    FullLtcubeRecord,
    LtcubeManifest,
    atomic_write_json,
    exclusive_lock,
    file_fingerprint,
    from_manifest_path,
    read_extract_manifest,
    read_ltcube_manifest,
    to_manifest_path,
    write_extract_manifest,
    write_ltcube_manifest,
)


def test_manifest_path_portability(tmp_path: Path) -> None:
    output_dir = (tmp_path / "outputs").resolve()
    inside = output_dir / "init" / "ltcube" / "ltcube_c000.fits"
    outside = (tmp_path / "external" / "sc.fits").resolve()

    assert to_manifest_path(inside, output_dir) == "init/ltcube/ltcube_c000.fits"
    assert to_manifest_path(f"@{output_dir / 'init' / 'photon_list.txt'}", output_dir) == (
        "@init/photon_list.txt"
    )
    assert to_manifest_path(outside, output_dir) == outside.as_posix()

    assert from_manifest_path("init/ltcube/ltcube_c000.fits", output_dir) == inside.resolve()
    assert from_manifest_path("@init/photon_list.txt", output_dir) == (
        output_dir / "init" / "photon_list.txt"
    ).resolve()
    assert from_manifest_path(outside.as_posix(), output_dir) == outside
    assert from_manifest_path(f"@{outside.as_posix()}", output_dir) == outside


def test_atomic_write_json_leaves_no_temp_file(tmp_path: Path) -> None:
    target = tmp_path / "nested" / "manifest.json"
    atomic_write_json(target, {"a": 1, "b": "ok"})
    assert target.is_file()
    assert json.loads(target.read_text(encoding="utf-8")) == {"a": 1, "b": "ok"}
    siblings = [p.name for p in target.parent.iterdir()]
    assert siblings == ["manifest.json"]


def test_extract_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "extract_manifest.json"
    cmd = CommandRecord(
        tool="gtselect",
        params={"infile": "@init/photon_list.txt", "outfile": "init/targets/A/A_ev_sel.fits"},
        command="gtselect infile=@init/photon_list.txt outfile=init/targets/A/A_ev_sel.fits",
        status="completed",
        returncode=0,
        started_at="2026-01-01T00:00:00Z",
        finished_at="2026-01-01T00:00:05Z",
        elapsed_sec=5.0,
        log_path="init/targets/A/logs/gtselect.log",
    )
    manifest = ExtractManifest(
        target={"id": "A", "ra_deg": 10.0, "dec_deg": 20.0},
        time_range={
            "tstart_met": 240000000.0,
            "tend_met": 250000000.0,
            "tstart_utc": "2008-08-09T18:40:00Z",
            "tend_utc": "2008-12-03T12:26:40Z",
        },
        params={"rad_deg": 9.07, "roicut": False},
        inputs={"spacecraft_path": "init/lat_spacecraft_merged.fits"},
        outputs={
            "evfile_path": "init/targets/A/A_ev_gti.fits",
            "gtselect_path": None,
            "n_events": 42,
        },
        status="completed",
        commands=[cmd],
    )
    write_extract_manifest(path, manifest)
    loaded = read_extract_manifest(path)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.stage == "init.extract"
    assert loaded.status == "completed"
    assert loaded.outputs["n_events"] == 42
    assert loaded.commands[0].tool == "gtselect"


def test_ltcube_manifest_roundtrip(tmp_path: Path) -> None:
    path = tmp_path / "ltcube_manifest.json"
    chunk = ChunkRecord(
        chunk_id="c000",
        index=0,
        path="init/ltcube/ltcube_c000.fits",
        tstart_met=240000000.0,
        tend_met=255778800.0,
        tstart_utc="2008-08-09T18:40:00Z",
        tend_utc="2009-02-08T09:40:00Z",
        is_full_window=True,
        status="completed",
        params={"dcostheta": 0.025, "binsz_deg": 1.0, "phibins": 0, "zmax_deg": 90.0},
        commands=[],
    )
    manifest = LtcubeManifest(
        inputs={
            "spacecraft_path": "init/lat_spacecraft_merged.fits",
            "spacecraft_source": "init/lat_spacecraft_merged.fits",
            "spacecraft_copied": True,
            "gti_evfile_path": "init/targets/A/A_ev_gti.fits",
            "gti_target_id": "A",
        },
        params={"chunk_days": 182.625, "dcostheta": 0.025},
        time_range={"tstart_met": 240000000.0, "tend_met": 255778800.0},
        full_ltcube=FullLtcubeRecord(
            path="init/ltcube/ltcube_full.fits",
            status="completed",
            n_chunks=1,
            command=None,
        ),
        chunks=[chunk],
    )
    write_ltcube_manifest(path, manifest)
    loaded = read_ltcube_manifest(path)
    assert loaded.schema_version == SCHEMA_VERSION
    assert loaded.stage == "init.ltcube"
    assert loaded.full_ltcube.n_chunks == 1
    assert loaded.chunks[0].chunk_id == "c000"


def test_manifest_schema_version_and_stage_validation(tmp_path: Path) -> None:
    extract_path = tmp_path / "extract_manifest.json"
    base_extract = ExtractManifest(
        target={"id": "A"},
        time_range={"tstart_met": 1.0, "tend_met": 2.0},
        params={},
        inputs={},
        outputs={},
        status="completed",
    ).to_dict()

    bad_ver = dict(base_extract, schema_version=99)
    extract_path.write_text(json.dumps(bad_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        read_extract_manifest(extract_path)

    missing_ver = dict(base_extract)
    missing_ver.pop("schema_version")
    extract_path.write_text(json.dumps(missing_ver), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        read_extract_manifest(extract_path)

    bad_stage = dict(base_extract, stage="init.ltcube")
    extract_path.write_text(json.dumps(bad_stage), encoding="utf-8")
    with pytest.raises(ValueError, match="stage"):
        read_extract_manifest(extract_path)

    ltcube_path = tmp_path / "ltcube_manifest.json"
    base_ltcube = LtcubeManifest(
        inputs={},
        params={},
        time_range={},
        full_ltcube=FullLtcubeRecord(
            path="init/ltcube/ltcube_full.fits", status="pending", n_chunks=0
        ),
        chunks=[],
    ).to_dict()

    ltcube_path.write_text(json.dumps(dict(base_ltcube, schema_version=2)), encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        read_ltcube_manifest(ltcube_path)

    ltcube_path.write_text(json.dumps(dict(base_ltcube, stage="init.extract")), encoding="utf-8")
    with pytest.raises(ValueError, match="stage"):
        read_ltcube_manifest(ltcube_path)

    for bad_version in (1.5, "1", True, [1], {"v": 1}, None):
        extract_path.write_text(
            json.dumps(dict(base_extract, schema_version=bad_version)), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="schema_version"):
            read_extract_manifest(extract_path)

        ltcube_path.write_text(
            json.dumps(dict(base_ltcube, schema_version=bad_version)), encoding="utf-8"
        )
        with pytest.raises(ValueError, match="schema_version"):
            read_ltcube_manifest(ltcube_path)


def test_file_fingerprint_and_exclusive_lock_reentrant_fail(tmp_path: Path) -> None:
    sample = tmp_path / "data.bin"
    sample.write_bytes(b"abc")
    fp = file_fingerprint(sample)
    assert fp["size"] == 3
    assert isinstance(fp["mtime_ns"], int)

    lock_file = tmp_path / ".test.lock"
    with exclusive_lock(lock_file):
        with pytest.raises(RuntimeError, match="already running"):
            with exclusive_lock(lock_file):
                pass
