"""Unit tests for configuration loading, validation, time helpers, and overrides."""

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


def _write_config(tmp_path: Path, extra: str = "", *, roicut: str = "false") -> Path:
    cfg = tmp_path / "config.toml"
    cfg.write_text(
        f"""
[paths]
weekly_dir = "{tmp_path / 'weekly'}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{tmp_path / 'sc.fits'}"
output_dir = "{tmp_path / 'outputs'}"
copy_spacecraft = true

[time]
tmin = "auto"
tmax = "auto"
chunk_days = 182.625

[fermi]
irfs = "P8R3_SOURCE_V3"
evclass = 128
evtype = 3
emin_mev = 100.0
emax_mev = 1000000.0
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
roicut = {roicut}

[extract]
roi_width_deg = 10.0
cone_margin_deg = 2.0
keep_gtselect_files = false

[ltcube]
dcostheta = 0.025
binsz_deg = 1.0
phibins = 0
keep_temp_ev_files = false

[runtime]
n_workers = 4
chatter = 2
overwrite = false

[[targets]]
id = "SRC_A"
fl16y_name = "FL16Y J0000.0+0000"
fgl4_name = "4FGL J0000.0+0000"
ra_deg = 10.0
dec_deg = 20.0
la_palma_zmin_deg = 10.0
role = "primary_clean"
enabled = true

[[targets]]
id = "SRC_B"
fl16y_name = "FL16Y J0100.0-1000"
fgl4_name = "4FGL J0100.0-1000"
ra_deg = 15.0
dec_deg = -10.0
la_palma_zmin_deg = 39.0
role = "backup"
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
    cfg = load_config(REPO_ROOT / "configs" / "config.example.toml")
    assert len(cfg.targets) == 5
    assert cfg.fermi.roicut is False
    assert cfg.time.tmin is None
    assert cfg.time.tmax is None
    assert cfg.time.chunk_days == pytest.approx(182.625)

    first = cfg.targets[0]
    params = cfg.resolve_target_extract_params(first)
    expected_rad = (math.sqrt(2.0) / 2.0) * 10.0 + 2.0
    assert params.roi_width_deg == pytest.approx(10.0)
    assert params.rad_deg == pytest.approx(expected_rad)
    assert params.emin_mev == pytest.approx(100.0)
    assert params.emax_mev == pytest.approx(1000000.0)


def test_time_conversion_helpers() -> None:
    # Fermi science ops start 2008-08-04T15:43:36Z -> MET 239557417.0 (1 leap sec since 2001)
    met = utc_to_met("2008-08-04T15:43:36Z")
    assert met == pytest.approx(239557417.0)
    assert met_to_utc(met) == "2008-08-04T15:43:36Z"

    # Post-2017 timestamp (5 leap seconds since 2001)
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


def test_validation_rejects_bad_configs(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="roicut"):
        load_config(_write_config(tmp_path, roicut="true"))

    bad_ra = tmp_path / "bad_ra.toml"
    bad_ra.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace("ra_deg = 10.0", "ra_deg = 361.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ra_deg"):
        load_config(bad_ra)

    bad_dec = tmp_path / "bad_dec.toml"
    bad_dec.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace("dec_deg = 20.0", "dec_deg = -95.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="dec_deg"):
        load_config(bad_dec)

    dup_id = _write_config(
        tmp_path,
        extra="""
[[targets]]
id = "SRC_A"
fl16y_name = "FL16Y J0200.0+0000"
fgl4_name = "4FGL J0200.0+0000"
ra_deg = 30.0
dec_deg = 10.0
la_palma_zmin_deg = 20.0
role = "dup"
""",
    )
    with pytest.raises(ValueError, match="Duplicate target id"):
        load_config(dup_id)

    bad_time = tmp_path / "bad_time.toml"
    bad_time.write_text(
        _write_config(tmp_path)
        .read_text(encoding="utf-8")
        .replace('tmin = "auto"\ntmax = "auto"', "tmin = 500.0\ntmax = 400.0"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="tmin"):
        load_config(bad_time)


def test_apply_cli_overrides_is_non_mutating(tmp_path: Path) -> None:
    cfg = load_config(_write_config(tmp_path))
    alt_sc = tmp_path / "alt_sc.fits"
    alt_out = tmp_path / "alt_out"

    updated = apply_cli_overrides(
        cfg,
        scfile=alt_sc,
        copy_spacecraft=False,
        n_workers=2,
        overwrite=True,
        output_dir=alt_out,
    )

    assert updated is not cfg
    assert cfg.paths.copy_spacecraft is True
    assert cfg.runtime.n_workers == 4
    assert cfg.runtime.overwrite is False

    assert updated.paths.spacecraft_file == alt_sc.resolve()
    assert updated.paths.copy_spacecraft is False
    assert updated.paths.output_dir == alt_out.resolve()
    assert updated.runtime.n_workers == 2
    assert updated.runtime.overwrite is True
