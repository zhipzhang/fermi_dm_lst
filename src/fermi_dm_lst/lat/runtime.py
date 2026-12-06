"""Pure-stdlib runtime helpers for fermipy likelihood fitting, ROI inspection, and JSON safety."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from fermi_dm_lst.lat.state import TargetState


def is_finite_number(value: Any) -> bool:
    """Return True if ``value`` is a non-boolean finite real number (including numpy scalars)."""
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    item_method = getattr(value, "item", None)
    if callable(item_method):
        try:
            scalar = item_method()
        except (TypeError, ValueError):
            return False
        if isinstance(scalar, bool):
            return False
        if isinstance(scalar, (int, float)):
            return math.isfinite(float(scalar))
    return False


def sanitize_for_json(obj: Any) -> Any:
    """Recursively convert numpy values, Paths, SkyCoords, and non-finite floats for JSON."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(key): sanitize_for_json(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple, set, frozenset)):
        return [sanitize_for_json(item) for item in obj]

    # Astropy SkyCoord (duck-typed so astropy is never imported at top level).
    ra_attr = getattr(obj, "ra", None)
    dec_attr = getattr(obj, "dec", None)
    if (
        ra_attr is not None
        and dec_attr is not None
        and hasattr(ra_attr, "deg")
        and hasattr(dec_attr, "deg")
    ):
        return {
            "ra_deg": sanitize_for_json(ra_attr.deg),
            "dec_deg": sanitize_for_json(dec_attr.deg),
        }

    # Astropy Quantity (subclass of ndarray whose .tolist() raises NotImplementedError).
    if hasattr(obj, "unit") and hasattr(obj, "value"):
        return sanitize_for_json(obj.value)

    tolist_method = getattr(obj, "tolist", None)
    if callable(tolist_method):
        converted = tolist_method()
        if converted is not obj:
            return sanitize_for_json(converted)

    item_method = getattr(obj, "item", None)
    if callable(item_method):
        try:
            converted = item_method()
        except (TypeError, ValueError):
            converted = obj
        if converted is not obj:
            return sanitize_for_json(converted)

    return str(obj)


def angular_separation_deg(
    ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float
) -> float:
    """Compute great-circle angular separation in degrees using the spherical Vincenty formula."""
    ra1_rad = math.radians(float(ra1_deg))
    dec1_rad = math.radians(float(dec1_deg))
    ra2_rad = math.radians(float(ra2_deg))
    dec2_rad = math.radians(float(dec2_deg))

    delta_ra = ra2_rad - ra1_rad
    sin_dec1, cos_dec1 = math.sin(dec1_rad), math.cos(dec1_rad)
    sin_dec2, cos_dec2 = math.sin(dec2_rad), math.cos(dec2_rad)
    sin_dra, cos_dra = math.sin(delta_ra), math.cos(delta_ra)

    numerator = math.hypot(
        cos_dec2 * sin_dra,
        cos_dec1 * sin_dec2 - sin_dec1 * cos_dec2 * cos_dra,
    )
    denominator = sin_dec1 * sin_dec2 + cos_dec1 * cos_dec2 * cos_dra
    return math.degrees(math.atan2(numerator, denominator))


# Matches fermipy/gtanalysis.py: NewMinuit status bits 128, 16, 8, 4 are non-fatal.
_NEWMINUIT_ALLOWED_STATUS_MASK = 128 | 16 | 8 | 4


def _strict_bool(value: Any) -> bool | None:
    """Return a strict Python ``bool`` (supporting numpy ``bool_``), else ``None``."""
    if isinstance(value, bool):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
        except Exception:
            return None
        if isinstance(scalar, bool):
            return scalar
    return None


def _strict_int(value: Any) -> int | None:
    """Return a strict integer (rejecting booleans/non-integer floats), else ``None``."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if hasattr(value, "item") and callable(value.item):
        try:
            scalar = value.item()
        except Exception:
            return None
        if not isinstance(scalar, bool) and isinstance(scalar, int):
            return scalar
    return None


def fit_succeeded(
    fit_result: Any,
    *,
    min_fit_quality: int = 2,
    optimizer: str = "MINUIT",
) -> bool:
    """Return True only when ``fit_result`` has complete, converged ``fermipy`` diagnostics."""
    if not isinstance(fit_result, Mapping):
        return False
    required_keys = ("fit_success", "fit_status", "fit_quality")
    if any(key not in fit_result for key in required_keys):
        return False

    if _strict_bool(fit_result["fit_success"]) is not True:
        return False

    fit_status = _strict_int(fit_result["fit_status"])
    if fit_status is None:
        return False
    if optimizer.strip().upper() == "NEWMINUIT":
        if fit_status < 0 or (fit_status & ~_NEWMINUIT_ALLOWED_STATUS_MASK) != 0:
            return False
    elif fit_status != 0:
        return False

    fit_quality = fit_result["fit_quality"]
    if not is_finite_number(fit_quality) or float(fit_quality) < min_fit_quality:
        return False
    return True


def fit_roi(
    gta: Any,
    *,
    optimizer: str = "MINUIT",
    min_fit_quality: int = 2,
    retries: int = 3,
    raise_on_failure: bool = True,
    context: str = "Likelihood fit",
) -> dict[str, Any]:
    """Run ``gta.fit`` with one automatic optimizer fallback (``MINUIT`` <-> ``NEWMINUIT``)."""
    fallback_optimizer = "NEWMINUIT" if optimizer.strip().upper() == "MINUIT" else "MINUIT"
    attempts = (optimizer, fallback_optimizer)
    attempt_records: list[tuple[str, Mapping[str, Any] | None, Exception | None]] = []

    for attempt_optimizer in attempts:
        try:
            result = gta.fit(
                optimizer=attempt_optimizer,
                min_fit_quality=min_fit_quality,
                retries=retries,
            )
        except RuntimeError as exc:
            attempt_records.append((attempt_optimizer, None, exc))
            continue

        result_mapping = result if isinstance(result, Mapping) else None
        attempt_records.append((attempt_optimizer, result_mapping, None))
        if fit_succeeded(
            result_mapping,
            min_fit_quality=min_fit_quality,
            optimizer=attempt_optimizer,
        ):
            output = dict(result_mapping)
            output.setdefault("optimizer_used", attempt_optimizer)
            return output

    last_optimizer, last_result, last_error = attempt_records[-1]
    if raise_on_failure:
        summary_parts: list[str] = []
        for opt_name, res_map, err in attempt_records:
            if err is not None:
                summary_parts.append(f"{opt_name}: error={err}")
            elif res_map is None:
                summary_parts.append(f"{opt_name}: result=None")
            else:
                summary_parts.append(
                    f"{opt_name}: fit_success={res_map.get('fit_success')!r}, "
                    f"fit_status={res_map.get('fit_status')!r}, "
                    f"fit_quality={res_map.get('fit_quality')!r}"
                )
        raise RuntimeError(
            f"{context} failed to converge ({'; '.join(summary_parts)})."
        ) from last_error

    if last_result is not None:
        output = dict(last_result)
        output.setdefault("optimizer_used", last_optimizer)
        return output
    return {
        "fit_success": False,
        "fit_status": None,
        "fit_quality": None,
        "optimizer_used": last_optimizer,
        "error": str(last_error) if last_error is not None else "fit returned None",
    }


def get_roi_source(gta: Any, source_name: str) -> Any:
    """Return the ROI source object matching ``source_name`` or raise ``KeyError``."""
    roi = getattr(gta, "roi", None)
    if roi is None:
        raise KeyError(f"GTA object has no 'roi' attribute while looking up {source_name!r}.")
    getter = getattr(roi, "get_source_by_name", None)
    if callable(getter):
        try:
            return getter(source_name)
        except Exception as exc:
            raise KeyError(f"Source {source_name!r} not found in ROI: {exc}") from exc
    if isinstance(roi, Mapping) or hasattr(roi, "__getitem__"):
        try:
            return roi[source_name]
        except (KeyError, IndexError, TypeError) as exc:
            raise KeyError(f"Source {source_name!r} not found in ROI.") from exc
    raise KeyError(f"Unsupported ROI object {type(roi).__name__} for source {source_name!r}.")


def source_field(source: Any, key: str, default: Any = None) -> Any:
    """Read a field from a fermipy ``Source`` object or dictionary uniformly."""
    if isinstance(source, Mapping):
        return source.get(key, default)
    data = getattr(source, "data", None)
    if isinstance(data, Mapping) and key in data:
        return data[key]
    if hasattr(source, "__getitem__"):
        try:
            return source[key]
        except (KeyError, IndexError, TypeError):
            pass
    return getattr(source, key, default)


def free_if_present(
    gta: Any,
    name: str,
    *,
    free: bool = True,
    pars: Sequence[str] | None = None,
) -> bool:
    """Free or fix parameters of ``name`` via ``gta.free_source`` if present in the ROI."""
    try:
        source = get_roi_source(gta, name)
    except KeyError:
        return False
    canonical_name = str(source_field(source, "name") or name)
    gta.free_source(
        canonical_name,
        free=free,
        pars=list(pars) if pars is not None else None,
    )
    return True


def extract_source_summary(gta: Any, source_name: str) -> dict[str, Any]:
    """Extract a JSON-safe summary dictionary for ``source_name`` from ``gta.roi``."""
    source = get_roi_source(gta, source_name)
    spectrum_type = source_field(source, "SpectrumType")
    if spectrum_type is None:
        spectrum_type = source_field(source, "spectrum_type")
    spatial_model = source_field(source, "SpatialModel")
    if spatial_model is None:
        spatial_model = source_field(source, "spatial_model")
    spatial_width = source_field(source, "SpatialWidth")
    if spatial_width is None:
        spatial_width = source_field(source, "spatial_width")

    summary = {
        "name": source_field(source, "name") or source_name,
        "ra": source_field(source, "ra"),
        "dec": source_field(source, "dec"),
        "ts": source_field(source, "ts"),
        "npred": source_field(source, "npred"),
        "flux": source_field(source, "flux"),
        "flux_err": source_field(source, "flux_err"),
        "eflux": source_field(source, "eflux"),
        "eflux_err": source_field(source, "eflux_err"),
        "spectrum_type": spectrum_type,
        "spectral_pars": source_field(source, "spectral_pars"),
        "spatial_model": spatial_model,
        "spatial_width": spatial_width,
    }
    return sanitize_for_json(summary)


def _clean_spectral_pars(
    raw_pars: Mapping[str, Any], source_name: str
) -> dict[str, dict[str, Any]]:
    cleaned: dict[str, dict[str, Any]] = {}
    for par_name, par_spec in raw_pars.items():
        if not isinstance(par_spec, Mapping):
            continue
        if not is_finite_number(par_spec.get("value")):
            raise RuntimeError(
                f"Saved spectral parameter {par_name!r} for {source_name!r} has non-finite value "
                f"{par_spec.get('value')!r}."
            )
        entry: dict[str, Any] = {"value": float(par_spec["value"])}
        for key in ("scale", "min", "max"):
            if key in par_spec and is_finite_number(par_spec[key]):
                entry[key] = float(par_spec[key])
        if "free" in par_spec and par_spec["free"] is not None:
            entry["free"] = bool(par_spec["free"])
        cleaned[str(par_name)] = entry
    return cleaned


def apply_saved_spectrum(gta: Any, source_name: str, state: TargetState) -> dict[str, Any]:
    """Apply saved Step 04 spectral parameters from ``state.spectrum`` onto ``gta``."""
    summary = state.spectrum.get("source_summary")
    source_info = summary if isinstance(summary, Mapping) else state.spectrum
    if not isinstance(source_info, Mapping):
        return {"applied_spectrum": False, "spectrum_type": None}

    spectrum_type = source_info.get("spectrum_type")
    raw_pars = source_info.get("spectral_pars")
    if (
        not isinstance(spectrum_type, str)
        or not spectrum_type.strip()
        or not isinstance(raw_pars, Mapping)
        or not raw_pars
    ):
        return {"applied_spectrum": False, "spectrum_type": None}

    cleaned_pars = _clean_spectral_pars(raw_pars, source_name)
    if not cleaned_pars:
        return {"applied_spectrum": False, "spectrum_type": None}

    source = get_roi_source(gta, source_name)
    canonical_name = str(source_field(source, "name") or source_name)
    setter = getattr(gta, "set_source_spectrum", None)
    if not callable(setter):
        raise RuntimeError(
            f"Cannot apply saved spectrum ({spectrum_type}) to {canonical_name!r}: "
            "GTAnalysis object has no 'set_source_spectrum' method."
        )
    resolved_type = spectrum_type.strip()
    try:
        setter(
            canonical_name,
            spectrum_type=resolved_type,
            spectrum_pars=cleaned_pars,
            update_source=True,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to apply saved spectrum ({resolved_type}) to {canonical_name!r}: {exc}"
        ) from exc
    return {"applied_spectrum": True, "spectrum_type": resolved_type}


def compute_aligned_loge_bins(
    log_energies: Sequence[float],
    *,
    sed_bins_per_decade: int,
    explicit_loge_bins: Sequence[float] | None = None,
) -> list[float]:
    """Compute SED ``log10(E/MeV)`` bin edges aligned to ``gta.log_energies``."""
    edges = [float(edge) for edge in log_energies]
    if len(edges) < 2:
        raise ValueError("log_energies must contain at least 2 bin edges.")
    for index, edge in enumerate(edges):
        if not math.isfinite(edge):
            raise ValueError(f"log_energies contains non-finite edge {edge!r}.")
        if index > 0 and edge <= edges[index - 1]:
            raise ValueError("log_energies must be strictly increasing.")

    if explicit_loge_bins is not None:
        raw_explicit = [float(edge) for edge in explicit_loge_bins]
        if len(raw_explicit) < 2:
            raise ValueError("explicit_loge_bins must contain at least 2 bin edges.")
        snapped: list[float] = []
        for index, edge in enumerate(raw_explicit):
            if not math.isfinite(edge):
                raise ValueError(f"explicit_loge_bins contains non-finite edge {edge!r}.")
            if index > 0 and edge <= raw_explicit[index - 1]:
                raise ValueError("explicit_loge_bins must be strictly increasing.")
            nearest = min(edges, key=lambda grid_edge: abs(grid_edge - edge))
            diff = abs(nearest - edge)
            if diff > 1e-4:
                raise ValueError(
                    f"Explicit SED logE bin edge {edge} is misaligned with analysis grid "
                    f"(nearest={nearest:.6f}, diff={diff:.2e} > 1e-4)."
                )
            if snapped and nearest <= snapped[-1]:
                raise ValueError(
                    f"Explicit SED logE bin edge {edge} collapses onto previous grid edge "
                    f"{snapped[-1]}."
                )
            snapped.append(nearest)
        return snapped

    if (
        isinstance(sed_bins_per_decade, bool)
        or not isinstance(sed_bins_per_decade, int)
        or sed_bins_per_decade < 1
    ):
        raise ValueError(
            f"sed_bins_per_decade must be an integer >= 1, got {sed_bins_per_decade!r}."
        )

    n_analysis_bins = len(edges) - 1
    span_decades = edges[-1] - edges[0]
    stride = round(n_analysis_bins / (sed_bins_per_decade * span_decades))
    if stride < 1:
        raise ValueError(
            f"Requested sed_bins_per_decade ({sed_bins_per_decade}) is finer than the "
            f"analysis grid ({n_analysis_bins} bins over {span_decades:.3f} decades)."
        )
    if n_analysis_bins % stride != 0:
        raise ValueError(
            f"Analysis bin count ({n_analysis_bins}) is not divisible by SED grouping "
            f"stride {stride}; pass explicit sed_loge_bins to align SED bins."
        )
    return edges[::stride]
