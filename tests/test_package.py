"""Smoke tests for the fermi_dm_lst package scaffold and core import boundaries."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

import fermi_dm_lst
from fermi_dm_lst import cli

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_version_defined() -> None:
    assert isinstance(fermi_dm_lst.__version__, str)
    assert fermi_dm_lst.__version__


def test_core_modules_import_without_external_deps() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst, fermi_dm_lst.config, fermi_dm_lst.cli, fermi_dm_lst.init; "
        "assert 'astropy' not in sys.modules; "
        "assert 'fermitools' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_cli_stages_help_and_placeholders(capsys) -> None:
    rc = cli.main(["init"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "check" in captured.out
    assert "extract" in captured.out
    assert "ltcube" in captured.out

    for stage in ("lat", "mwl", "lst"):
        rc = cli.main([stage])
        assert rc == 0
        captured = capsys.readouterr()
        assert stage in captured.out


def test_init_example_template_valid_toml() -> None:
    cfg_path = REPO_ROOT / "configs" / "init.example.toml"
    assert cfg_path.is_file()
    assert not (REPO_ROOT / "configs" / "config.example.toml").exists()
    assert not (REPO_ROOT / "configs" / "pipeline.example.toml").exists()
    assert not (REPO_ROOT / "configs" / "targets.toml").exists()

    cfg = tomllib.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["data"]["zmax_deg"] == 90.0
    assert cfg["data"]["copy_spacecraft"] is False
    assert cfg["init"]["extract"]["evclass"] == 128
    assert cfg["init"]["ltcube"]["chunk_days"] == 182.625

    targets = cfg["targets"]
    assert len(targets) == 5
    for target in targets:
        assert 0.0 <= target["ra_deg"] <= 360.0
        assert -90.0 <= target["dec_deg"] <= 90.0
        assert target["fl16y_name"].startswith("FL16Y ")
        assert target["enabled"] is True
