"""Unit tests for Stage 1 configuration loading, validation, time helpers, and overrides."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from fermi_dm_lst.config import (
    apply_cli_overrides,
    load_config,
    met_to_utc,
    parse_time_spec,
    utc_to_met,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_config(tmp_path: Path, extra: str = "") -> Path:
    cfg = tmp_path / "init.toml"
    cfg.write_text(
        f"""
[data]
weekly_dir = "{(tmp_path / "weekly").as_posix()}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{(tmp_path / "sc.fits").as_posix()}"
copy_spacecraft = true
tmin = "auto"
tmax = "auto"
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"

[init]
output_dir = "{(tmp_path / "outputs").as_posix()}"
n_workers = 4
chatter = 2

[init.extract]
evclass = 128
evtype = 3
emin_mev = 100.0
emax_mev = 1000000.0
roi_width_deg = 10.0
cone_margin_deg = 2.0

[init.ltcube]
chunk_days = 182.625
dcostheta = 0.025
binsz_deg = 1.0
phibins = 0

[[targets]]
id = "SRC_A"
ra_deg = 10.0
dec_deg = 20.0
fl16y_name = "FL16Y J0000.0+0000"
fgl4_name = "4FGL J0000.0+0000"
enabled = true

[[targets]]
id = "SRC_B"
ra_deg = 15.0
dec_deg = -10.0
enabled = false
roi_width_deg = 12.0
rad_deg = 11.5
emin_mev = 300.0
emax_mev = 500000.0
{extra}
""",
        encoding="utf-8",
    )
    return cfg


def test_load_example_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "init.example.toml")
    assert len(cfg.targets) == 5
    assert cfg.data.tmin is None
    assert cfg.data.tmax is None
    assert cfg.data.zmax_deg == pytest.approx(90.0)
    assert cfg.data.copy_spacecraft is False
    assert cfg.init.ltcube.chunk_days == pytest.approx(182.625)

    first = cfg.targets[0]
    params = cfg.resolve_target_extract_params(first)
    expected_rad = (math.sqrt(2.0) / 2.0) * 10.0 + 2.0
    assert params.roi_width_deg == pytest.approx(10.0)
    assert params.rad_deg == pytest.approx(expected_rad)
    assert params.emin_mev == pytest.approx(100.0)
    assert params.emax_mev == pytest.approx(1000000.0)


def test_minimal_target_only_requires_id_ra_dec(tmp_path: Path) -> None:
    cfg_path = tmp_path / "minimal.toml"
    cfg_path.write_text(
        f"""
[data]
weekly_dir = "{(tmp_path / "weekly").as_posix()}"
spacecraft_file = "{(tmp_path / "sc.fits").as_posix()}"

[[targets]]
id = "MINIMAL_SRC"
ra_deg = 180.0
dec_deg = 45.0
""",
        encoding="utf-8",
    )
    cfg = load_config(cfg_path)
    assert len(cfg.targets) == 1
    t = cfg.targets[0]
    assert t.id == "MINIMAL_SRC"
    assert t.fl16y_name == ""
    assert t.fgl4_name == ""
    assert t.enabled is True
    assert cfg.init.extract.evclass == 128
    assert cfg.init.ltcube.chunk_days == pytest.approx(182.625)


def test_time_conversion_helpers() -> None:
    # Fermi science ops start 2008-08-04T15:43:36Z -> MET 239557417.0 (1 leap sec since 2001)
    met = utc_to_met("2008-08-04T15:43:36Z")
    assert met == pytest.approx(239557417.0)
    assert met_to_utc(met) == "2008-08-04T15:43:36Z"

    roundtrip = met_to_utc(utc_to_met("2024-01-15T12:00:00Z"))
    assert roundtrip == "2024-01-15T12:00:00Z"

    assert parse_time_spec("auto") is None
    assert parse_time_spec(250000000) == pytest.approx(250000000.0)
    assert parse_time_spec("2008-08-04T15:43:36Z") == pytest.approx(239557417.0)

    with pytest.raises(ValueError, match="timezone"):
        utc_to_met("2008-08-04T15:43:36")
    with pytest.raises(ValueError, match="boolean"):
        parse_time_spec(True)  # type: ignore[arg-type]


def test_target_overrides_and_selection(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    enabled = cfg.select_targets()
    assert [t.id for t in enabled] == ["SRC_A"]

    src_b = cfg.get_target("SRC_B")
    resolved_b = cfg.resolve_target_extract_params(src_b)
    assert resolved_b.roi_width_deg == pytest.approx(12.0)
    assert resolved_b.rad_deg == pytest.approx(11.5)
    assert resolved_b.emin_mev == pytest.approx(300.0)
    assert resolved_b.emax_mev == pytest.approx(500000.0)

    with pytest.raises(ValueError, match="disabled"):
        cfg.select_targets(["SRC_B"])
    with pytest.raises(ValueError, match="Unknown target"):
        cfg.select_targets(["NOPE"])


def test_validation_rejects_bad_configs_and_unknown_keys(tmp_path: Path) -> None:
    bad_ra = tmp_path / "bad_ra.toml"
    bad_ra.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace("ra_deg = 10.0", "ra_deg = 361.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ra_deg"):
        load_config(bad_ra)

    bad_id = tmp_path / "bad_id.toml"
    bad_id.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace('id = "SRC_A"', 'id = "../escape"'),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="filesystem-safe"):
        load_config(bad_id)

    bad_key = tmp_path / "bad_key.toml"
    bad_key.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace("zmax_deg = 90.0", "zmax_deg = 90.0\nroicut = false"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown key 'roicut'"):
        load_config(bad_key)

    dup_id = _write_config(
        tmp_path,
        extra="""
[[targets]]
id = "SRC_A"
ra_deg = 11.0
dec_deg = 21.0
""",
    )
    with pytest.raises(ValueError, match="Duplicate target id"):
        load_config(dup_id)


def test_apply_cli_overrides(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    new_sc = tmp_path / "override_sc.fits"
    new_out = tmp_path / "override_out"
    updated = apply_cli_overrides(
        cfg,
        scfile=new_sc,
        copy_spacecraft=False,
        n_workers=8,
        output_dir=new_out,
    )
    assert updated.data.spacecraft_file == new_sc.resolve()
    assert updated.data.copy_spacecraft is False
    assert updated.init.n_workers == 8
    assert updated.init.output_dir == new_out.resolve()
    assert cfg.init.n_workers == 4
