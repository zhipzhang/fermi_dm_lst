"""Unit tests for Stage 2 pure-stdlib runtime utilities."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from fermi_dm_lst.lat import (
    TargetState,
    angular_separation_deg,
    apply_saved_spectrum,
    compute_aligned_loge_bins,
    extract_source_summary,
    fermipy_energy_edges,
    fit_roi,
    fit_succeeded,
    free_if_present,
    get_roi_source,
    is_finite_number,
    sanitize_for_json,
    source_field,
)


class _DummyScalar:
    def __init__(self, value: Any) -> None:
        self._value = value

    def item(self) -> Any:
        return self._value


class _DummyArray:
    def __init__(self, payload: Any) -> None:
        self._payload = payload

    def tolist(self) -> Any:
        return self._payload


class _DummyDeg:
    def __init__(self, deg: Any) -> None:
        self.deg = deg


class _DummySkyCoord:
    def __init__(self, ra_deg: Any, dec_deg: Any) -> None:
        self.ra = _DummyDeg(ra_deg)
        self.dec = _DummyDeg(dec_deg)


class _DummyQuantity:
    def __init__(self, value: Any, unit: str = "deg") -> None:
        self.value = value
        self.unit = unit


def test_is_finite_number_and_sanitize_for_json(tmp_path: Path) -> None:
    assert is_finite_number(0)
    assert is_finite_number(3.14)
    assert is_finite_number(_DummyScalar(2.5))
    assert not is_finite_number(True)
    assert not is_finite_number(False)
    assert not is_finite_number(_DummyScalar(True))
    assert not is_finite_number(float("nan"))
    assert not is_finite_number(float("inf"))
    assert not is_finite_number(_DummyScalar(float("nan")))
    assert not is_finite_number("1.0")
    assert not is_finite_number(None)

    payload = {
        "scalar": _DummyScalar(1.25),
        "array": _DummyArray([1.0, float("nan"), _DummyScalar(2)]),
        "path": tmp_path / "file.fits",
        "coord": _DummySkyCoord(120.5, -15.25),
        "qty": _DummyQuantity(_DummyArray([1.0, float("inf")])),
        "inf": float("-inf"),
        "bytes_val": b"FL16Y J0000+0000",
    }
    cleaned = sanitize_for_json(payload)
    assert cleaned == {
        "scalar": 1.25,
        "array": [1.0, None, 2],
        "path": str(tmp_path / "file.fits"),
        "coord": {"ra_deg": 120.5, "dec_deg": -15.25},
        "qty": [1.0, None],
        "inf": None,
        "bytes_val": "FL16Y J0000+0000",
    }
    json.dumps(cleaned, allow_nan=False)


def test_angular_separation_deg() -> None:
    assert angular_separation_deg(123.4, -45.6, 123.4, -45.6) == pytest.approx(0.0, abs=1e-12)
    assert angular_separation_deg(0.0, 0.0, 90.0, 0.0) == pytest.approx(90.0, abs=1e-9)
    assert angular_separation_deg(10.0, 20.0, 190.0, -20.0) == pytest.approx(180.0, abs=1e-9)
    # 1 arcsecond step at dec=0 across RA=0/360 boundary.
    one_arcsec_deg = 1.0 / 3600.0
    sep = angular_separation_deg(359.9999, 0.0, one_arcsec_deg - 0.0001, 0.0)
    assert sep == pytest.approx(one_arcsec_deg, rel=1e-6)


def test_fit_succeeded_strict_checks() -> None:
    assert not fit_succeeded(None)
    assert not fit_succeeded({})
    assert not fit_succeeded({"loglike": -100.0})
    # Partially missing diagnostic keys must be rejected.
    assert not fit_succeeded({"fit_success": True})
    assert not fit_succeeded({"fit_status": 0})
    assert not fit_succeeded({"fit_quality": 3})
    assert not fit_succeeded({"fit_success": True, "fit_status": 0})
    assert not fit_succeeded({"fit_success": True, "fit_quality": 3})
    assert not fit_succeeded({"fit_status": 0, "fit_quality": 3})
    # Non-boolean fit_success values must be rejected.
    assert not fit_succeeded({"fit_success": "false", "fit_status": 0, "fit_quality": 3})
    assert not fit_succeeded({"fit_success": 1, "fit_status": 0, "fit_quality": 3})
    assert not fit_succeeded({"fit_success": False, "fit_status": 0, "fit_quality": 3})
    assert not fit_succeeded({"fit_success": True, "fit_status": 1, "fit_quality": 3})
    assert not fit_succeeded({"fit_success": True, "fit_status": False, "fit_quality": 3})
    assert not fit_succeeded(
        {"fit_success": True, "fit_status": 0, "fit_quality": 1}, min_fit_quality=2
    )
    assert not fit_succeeded({"fit_success": True, "fit_status": 0, "fit_quality": None})
    assert fit_succeeded(
        {"fit_success": True, "fit_status": 0, "fit_quality": 2}, min_fit_quality=2
    )
    assert fit_succeeded({"fit_success": True, "fit_status": 0, "fit_quality": 3})
    assert fit_succeeded(
        {"fit_success": np.bool_(True), "fit_status": np.int64(0), "fit_quality": 3}
    )

    # Optimizer-aware NEWMINUIT status mask (bits 128, 16, 8, 4 = 156 allowed).
    for ok_status in (0, 4, 8, 16, 128, 156):
        assert fit_succeeded(
            {"fit_success": True, "fit_status": ok_status, "fit_quality": 3},
            optimizer="NEWMINUIT",
        )
    for bad_status in (1, 2, 5, 32, 64, -4):
        assert not fit_succeeded(
            {"fit_success": True, "fit_status": bad_status, "fit_quality": 3},
            optimizer="NEWMINUIT",
        )
    # MINUIT still requires exact zero status.
    assert not fit_succeeded(
        {"fit_success": True, "fit_status": 4, "fit_quality": 3},
        optimizer="MINUIT",
    )


class _FakeGtaForFit:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def fit(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        resp = self._responses.pop(0)
        if isinstance(resp, Exception):
            raise resp
        return resp


def test_fit_roi_primary_and_fallback() -> None:
    gta_ok = _FakeGtaForFit(
        [{"fit_success": True, "fit_status": 0, "fit_quality": 3, "loglike": -50.0}]
    )
    res = fit_roi(gta_ok, optimizer="MINUIT", min_fit_quality=2, retries=3)
    assert res["loglike"] == -50.0
    assert res["optimizer_used"] == "MINUIT"
    assert [c["optimizer"] for c in gta_ok.calls] == ["MINUIT"]

    # Fallback from MINUIT -> NEWMINUIT accepting masked NEWMINUIT status=4.
    gta_fb1 = _FakeGtaForFit(
        [
            {"fit_success": False, "fit_status": 1, "fit_quality": 0},
            {"fit_success": True, "fit_status": 4, "fit_quality": 3},
        ]
    )
    res_fb1 = fit_roi(gta_fb1, optimizer="MINUIT")
    assert res_fb1["fit_quality"] == 3
    assert res_fb1["optimizer_used"] == "NEWMINUIT"
    assert [c["optimizer"] for c in gta_fb1.calls] == ["MINUIT", "NEWMINUIT"]

    # Fallback from NEWMINUIT -> MINUIT on RuntimeError.
    gta_fb2 = _FakeGtaForFit(
        [RuntimeError("HESSE failed"), {"fit_success": True, "fit_status": 0, "fit_quality": 2}]
    )
    res_fb2 = fit_roi(gta_fb2, optimizer="NEWMINUIT")
    assert res_fb2["fit_quality"] == 2
    assert [c["optimizer"] for c in gta_fb2.calls] == ["NEWMINUIT", "MINUIT"]

    # Raises RuntimeError with per-attempt diagnostics when both attempts fail.
    gta_fail = _FakeGtaForFit([None, {"fit_success": False, "fit_status": 4, "fit_quality": 1}])
    with pytest.raises(
        RuntimeError,
        match="Step01 fit failed to converge.*MINUIT: result=None.*NEWMINUIT:.*fit_quality=1",
    ):
        fit_roi(gta_fail, optimizer="MINUIT", context="Step01 fit")

    # Failed MINUIT dict followed by NEWMINUIT returning None must NOT misattribute diagnostics.
    gta_misattr = _FakeGtaForFit([{"fit_success": False, "fit_status": 1, "fit_quality": 0}, None])
    with pytest.raises(
        RuntimeError,
        match="MINUIT: fit_success=False, fit_status=1, fit_quality=0; NEWMINUIT: result=None",
    ):
        fit_roi(gta_misattr, optimizer="MINUIT")
    soft_none = fit_roi(
        _FakeGtaForFit([{"fit_success": False, "fit_status": 1, "fit_quality": 0}, None]),
        optimizer="MINUIT",
        raise_on_failure=False,
    )
    assert soft_none["optimizer_used"] == "NEWMINUIT"
    assert soft_none["fit_status"] is None

    gta_err = _FakeGtaForFit([RuntimeError("boom1"), RuntimeError("boom2")])
    with pytest.raises(RuntimeError, match="boom2") as exc_info:
        fit_roi(gta_err, optimizer="MINUIT")
    assert isinstance(exc_info.value.__cause__, RuntimeError)

    soft = fit_roi(_FakeGtaForFit([RuntimeError("soft"), None]), raise_on_failure=False)
    assert soft["fit_success"] is False
    assert soft["optimizer_used"] == "NEWMINUIT"


@dataclass
class _MockSource:
    name: str
    data: dict[str, Any]


class _MockRoi:
    def __init__(self, sources: dict[str, _MockSource]) -> None:
        self._sources = sources

    def get_source_by_name(self, name: str) -> _MockSource:
        for src in self._sources.values():
            if src.name.lower() == name.lower():
                return src
        raise Exception(f"No source matching {name}")


class _MockGta:
    def __init__(self, sources: dict[str, _MockSource], *, has_setter: bool = True) -> None:
        self.roi = _MockRoi(sources)
        self.freed_calls: list[tuple[str, bool, list[str] | None]] = []
        self.spectrum_calls: list[tuple[str, str, dict[str, Any], bool]] = []
        if has_setter:
            self.set_source_spectrum = self._set_source_spectrum

    def free_source(self, name: str, free: bool = True, pars: list[str] | None = None) -> None:
        self.freed_calls.append((name, free, pars))

    def _set_source_spectrum(
        self,
        name: str,
        *,
        spectrum_type: str,
        spectrum_pars: dict[str, Any],
        update_source: bool = True,
    ) -> None:
        self.spectrum_calls.append((name, spectrum_type, spectrum_pars, update_source))


def test_roi_lookup_free_and_extract_summary() -> None:
    src = _MockSource(
        name="FL16Y J1000.0+2000",
        data={
            "name": "FL16Y J1000.0+2000",
            "ra": _DummyScalar(150.0),
            "dec": 20.0,
            "ts": float("nan"),
            "npred": 120.5,
            "flux": 1.2e-9,
            "flux_err": 2.3e-10,
            "eflux": 3.4e-6,
            "eflux_err": 4.5e-7,
            "SpectrumType": "PowerLaw",
            "spectral_pars": {
                "Prefactor": {"value": 1e-11, "scale": 1e-11, "error": float("nan"), "free": True}
            },
            "SpatialModel": "PointSource",
            "SpatialWidth": None,
        },
    )
    gta = _MockGta({"FL16Y J1000.0+2000": src})

    found = get_roi_source(gta, "fl16y j1000.0+2000")
    assert found is src
    assert source_field(found, "npred") == 120.5
    assert source_field(found, "missing", "fallback") == "fallback"
    with pytest.raises(KeyError, match="not found"):
        get_roi_source(gta, "unknown")

    assert free_if_present(gta, "fl16y j1000.0+2000", free=True, pars=["Prefactor"]) is True
    assert free_if_present(gta, "missing_src", free=False) is False
    assert gta.freed_calls == [("FL16Y J1000.0+2000", True, ["Prefactor"])]

    summary = extract_source_summary(gta, "FL16Y J1000.0+2000")
    assert summary["name"] == "FL16Y J1000.0+2000"
    assert summary["ra"] == 150.0
    assert summary["ts"] is None
    assert summary["spectrum_type"] == "PowerLaw"
    assert summary["spatial_model"] == "PointSource"
    assert summary["spectral_pars"]["Prefactor"]["error"] is None


def test_apply_saved_spectrum_behavior() -> None:
    src = _MockSource(name="FL16Y J1000.0+2000", data={"name": "FL16Y J1000.0+2000"})
    state = TargetState(
        target_id="T1",
        source_name="FL16Y J1000.0+2000",
        fl16y_name="FL16Y J1000.0+2000",
        fgl4_name="4FGL J1000.0+2000",
        initial_position={"ra_deg": 150.0, "dec_deg": 20.0},
    )

    gta = _MockGta({"FL16Y J1000.0+2000": src})
    assert apply_saved_spectrum(gta, "FL16Y J1000.0+2000", state) == {
        "applied_spectrum": False,
        "spectrum_type": None,
    }

    state.spectrum = {
        "source_summary": {
            "spectrum_type": "LogParabola",
            "spectral_pars": {
                "norm": {
                    "name": "norm",
                    "value": 1.2,
                    "scale": 1e-11,
                    "min": 1e-4,
                    "max": 1e4,
                    "error": float("nan"),
                    "free": 1,
                },
                "beta": {"value": 0.15, "scale": 1.0, "error": None, "free": False},
            },
        }
    }
    res = apply_saved_spectrum(gta, "fl16y j1000.0+2000", state)
    assert res == {"applied_spectrum": True, "spectrum_type": "LogParabola"}
    assert len(gta.spectrum_calls) == 1
    call_name, call_type, call_pars, update_source = gta.spectrum_calls[0]
    assert call_name == "FL16Y J1000.0+2000"
    assert call_type == "LogParabola"
    assert update_source is True
    assert call_pars == {
        "norm": {"value": 1.2, "scale": 1e-11, "min": 1e-4, "max": 1e4, "free": True},
        "beta": {"value": 0.15, "scale": 1.0, "free": False},
    }

    gta_no_setter = _MockGta({"FL16Y J1000.0+2000": src}, has_setter=False)
    with pytest.raises(RuntimeError, match="no 'set_source_spectrum'"):
        apply_saved_spectrum(gta_no_setter, "FL16Y J1000.0+2000", state)

    def _raising_setter(*args: Any, **kwargs: Any) -> None:
        raise ValueError("bad spectrum model")

    gta.set_source_spectrum = _raising_setter  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="Failed to apply saved spectrum") as exc_info:
        apply_saved_spectrum(gta, "FL16Y J1000.0+2000", state)
    assert isinstance(exc_info.value.__cause__, ValueError)


def test_compute_aligned_loge_bins_exact_non_decade_and_errors() -> None:
    decade_edges = fermipy_energy_edges(100.0, 1_000_000.0, 8)
    sed_edges = compute_aligned_loge_bins(decade_edges, sed_bins_per_decade=2)
    assert sed_edges == pytest.approx([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])

    # Non-decade range [300, 100_000] MeV (8 bpd) -> 20 analysis bins, stride 4 -> 5 SED bins.
    non_decade_edges = fermipy_energy_edges(300.0, 100_000.0, 8)
    non_decade_sed = compute_aligned_loge_bins(non_decade_edges, sed_bins_per_decade=2)
    assert len(non_decade_sed) == 6
    assert non_decade_sed[0] == pytest.approx(math.log10(300.0))
    assert non_decade_sed[-1] == pytest.approx(5.0)

    # Explicit edges snap within 1e-4 dex to exact grid values.
    snapped = compute_aligned_loge_bins(
        decade_edges,
        sed_bins_per_decade=2,
        explicit_loge_bins=[2.00004, 3.49996, 6.0],
    )
    assert snapped == [decade_edges[0], decade_edges[12], decade_edges[-1]]

    # Misaligned explicit edge (> 1e-4 dex) rejected.
    with pytest.raises(ValueError, match="misaligned"):
        compute_aligned_loge_bins(
            decade_edges, sed_bins_per_decade=2, explicit_loge_bins=[2.0, 2.05, 6.0]
        )

    # Indivisible analysis bin count rejected.
    odd_edges = fermipy_energy_edges(200.0, 100_000.0, 8)  # 22 bins
    with pytest.raises(ValueError, match="not divisible"):
        compute_aligned_loge_bins(odd_edges, sed_bins_per_decade=2)

    # SED binning finer than analysis grid rejected.
    with pytest.raises(ValueError, match="finer than"):
        compute_aligned_loge_bins(decade_edges, sed_bins_per_decade=24)
