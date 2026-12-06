"""Unit tests for Stage 2 persistent TargetState and step completion helpers."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from fermi_dm_lst.config import TargetConfig
from fermi_dm_lst.lat import (
    LAT_SCHEMA_VERSION,
    TargetState,
    is_step_completed,
    lat_target_dir_for,
    load_target_state,
    read_target_state,
    save_target_state,
    step_dir_for,
    target_state_path_for,
)


def _sample_target() -> TargetConfig:
    return TargetConfig(
        id="SUBHALO_1",
        fl16y_name="FL16Y J1234.5+5678",
        fgl4_name="4FGL J1234.6+5679",
        ra_deg=188.625,
        dec_deg=56.789,
        la_palma_zmin_deg=28.0,
        role="primary_clean",
    )


def test_target_state_roundtrip_and_persistence(tmp_path: Path) -> None:
    target = _sample_target()
    state = load_target_state(tmp_path, target, target.fl16y_name)
    assert state.target_id == "SUBHALO_1"
    assert state.schema_version == LAT_SCHEMA_VERSION
    assert state.active_position() == pytest.approx((188.625, 56.789))

    state.added_sources.append({"name": "PS J1235.0+5680", "ra": 188.75, "dec": 56.8})
    state.localization = {
        "primary": {
            "ra": 188.64,
            "dec": 56.80,
            "fit_success": True,
            "fit_inbounds": True,
        }
    }
    state.record_step("01_baseline", "completed")

    saved_path = save_target_state(tmp_path, state)
    assert saved_path == target_state_path_for(tmp_path, "SUBHALO_1")
    assert lat_target_dir_for(tmp_path, "SUBHALO_1") == tmp_path / "lat" / "SUBHALO_1"
    assert step_dir_for(tmp_path, "SUBHALO_1", "02_localize") == (
        tmp_path / "lat" / "SUBHALO_1" / "02_localize"
    )
    assert not list(saved_path.parent.glob(".*.tmp"))

    loaded = load_target_state(tmp_path, target, target.fl16y_name)
    assert loaded.target_id == state.target_id
    assert loaded.added_sources == state.added_sources
    assert loaded.localization == state.localization
    assert loaded.steps["01_baseline"]["status"] == "completed"
    assert loaded.steps["01_baseline"]["error"] is None

    re_read = read_target_state(saved_path)
    assert re_read.to_dict() == loaded.to_dict()


def test_target_state_schema_version_and_step_validation(tmp_path: Path) -> None:
    target = _sample_target()
    state = load_target_state(tmp_path, target, target.fl16y_name)

    with pytest.raises(ValueError, match="Invalid step status"):
        state.record_step("01_baseline", "running")

    payload = state.to_dict()
    for bad_version in (None, True, 0, 2, "1"):
        bad_payload = dict(payload)
        bad_payload["schema_version"] = bad_version
        with pytest.raises(ValueError, match="schema_version"):
            TargetState.from_dict(bad_payload)


def test_active_position_rules() -> None:
    base = TargetState(
        target_id="T1",
        source_name="FL16Y J0000.0+0000",
        fl16y_name="FL16Y J0000.0+0000",
        fgl4_name="4FGL J0000.0+0000",
        initial_position={"ra_deg": 10.0, "dec_deg": 20.0},
    )
    assert base.active_position() == (10.0, 20.0)

    # Missing fit_inbounds or fit_success must NEVER be treated as True.
    base.localization = {"primary": {"ra": 10.1, "dec": 20.1, "fit_success": True}}
    assert base.active_position() == (10.0, 20.0)

    base.localization = {"primary": {"ra": 10.1, "dec": 20.1, "fit_inbounds": True}}
    assert base.active_position() == (10.0, 20.0)

    base.localization = {
        "primary": {"ra": 10.1, "dec": 20.1, "fit_success": True, "fit_inbounds": False}
    }
    assert base.active_position() == (10.0, 20.0)

    base.localization = {
        "primary": {"ra": 10.1, "dec": 20.1, "fit_success": False, "fit_inbounds": True}
    }
    assert base.active_position() == (10.0, 20.0)

    # Valid flat localization works as well as primary.
    base.localization = {"ra": 10.2, "dec": 20.2, "fit_success": True, "fit_inbounds": True}
    assert base.active_position() == (10.2, 20.2)

    # Valid primary localization wins when extension is absent or excluded.
    base.localization = {
        "primary": {"ra": 10.3, "dec": 20.3, "fit_success": True, "fit_inbounds": True}
    }
    assert base.active_position() == (10.3, 20.3)

    # Extended morphology overrides localization unless include_extension=False.
    base.morphology = {
        "is_extended": True,
        "spatial_model": "RadialGaussian",
        "ra": 10.4,
        "dec": 20.4,
    }
    assert base.active_position(include_extension=True) == (10.4, 20.4)
    assert base.active_position(include_extension=False) == (10.3, 20.3)

    # Non-finite or boolean coordinates are rejected cleanly.
    base.morphology = {
        "is_extended": True,
        "spatial_model": "RadialGaussian",
        "ra": float("nan"),
        "dec": 20.4,
    }
    assert base.active_position() == (10.3, 20.3)


def test_active_morphology_rules() -> None:
    state = TargetState(
        target_id="T1",
        source_name="FL16Y J0000.0+0000",
        fl16y_name="FL16Y J0000.0+0000",
        fgl4_name="4FGL J0000.0+0000",
        initial_position={"ra_deg": 10.0, "dec_deg": 20.0},
    )
    assert state.active_morphology() == {
        "is_extended": False,
        "spatial_model": "PointSource",
        "spatial_width": None,
    }

    state.morphology = {"is_extended": True, "spatial_model": "   "}
    assert state.active_morphology()["spatial_model"] == "PointSource"
    assert state.active_morphology()["is_extended"] is False

    state.morphology = {
        "is_extended": False,
        "spatial_model": "RadialGaussian",
        "spatial_width": 0.25,
    }
    assert state.active_morphology()["spatial_model"] == "PointSource"

    state.morphology = {
        "is_extended": True,
        "spatial_model": "RadialDisk",
        "spatial_width": 0.35,
        "ra": 10.1,
        "dec": 20.2,
    }
    assert state.active_morphology() == {
        "is_extended": True,
        "spatial_model": "RadialDisk",
        "spatial_width": 0.35,
        "ra": 10.1,
        "dec": 20.2,
    }


def test_is_step_completed_checks_status_overwrite_and_files(tmp_path: Path) -> None:
    result_path = tmp_path / "result.json"
    required_file = tmp_path / "model.fits"

    assert is_step_completed(result_path) is None

    result_path.write_text("{not valid json", encoding="utf-8")
    assert is_step_completed(result_path) is None

    result_path.write_text(json.dumps({"status": "failed"}), encoding="utf-8")
    assert is_step_completed(result_path) is None

    result_path.write_text(json.dumps({"status": "completed", "ts": 42.0}), encoding="utf-8")
    assert is_step_completed(result_path, required_files=[required_file]) is None

    required_file.write_text("dummy", encoding="utf-8")
    parsed = is_step_completed(result_path, required_files=[required_file])
    assert parsed == {"status": "completed", "ts": 42.0}

    assert is_step_completed(result_path, overwrite=True, required_files=[required_file]) is None
