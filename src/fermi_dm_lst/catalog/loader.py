"""Catalog loading via ``fermipy.catalog`` and derived physical feature enrichment."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fermi_dm_lst.catalog.config import LA_PALMA_LATITUDE_DEG

DEFAULT_8BAND_EDGES_GEV: tuple[tuple[float, float], ...] = (
    (0.05, 0.1),
    (0.1, 0.3),
    (0.3, 1.0),
    (1.0, 3.0),
    (3.0, 10.0),
    (10.0, 30.0),
    (30.0, 100.0),
    (100.0, 1000.0),
)
DEFAULT_7BAND_EDGES_GEV: tuple[tuple[float, float], ...] = (
    (0.05, 0.1),
    (0.1, 0.3),
    (0.3, 1.0),
    (1.0, 3.0),
    (3.0, 10.0),
    (10.0, 30.0),
    (30.0, 300.0),
)

_BUILTIN_FITS_FILENAMES: dict[str, str] = {
    "FL16Y": "gll_psc_v41.fit",
    "4FGL-DR4": "gll_psc_v35.fit",
    "4FGL-DR3": "gll_psc_v31.fit",
    "4FGL-DR2": "gll_psc_v27.fit",
    "4FGL": "gll_psc_v22.fit",
    "FL8Y": "gll_psc_8year_v5.fit",
    "3FGL": "gll_psc_v16.fit",
    "2FHL": "gll_psch_v08.fit",
}

_STRING_COLS = (
    "Source_Name",
    "CLASS1",
    "CLASS2",
    "ASSOC1",
    "ASSOC2",
    "Extended_Source_Name",
    "TEVCAT_FLAG",
    "ASSOC_TEV",
    "ASSOC_4FGL",
    "ASSOC_FGL",
    "SpectrumType",
)


@dataclass(frozen=True)
class LoadedCatalog:
    """Normalized and enriched Fermi-LAT source catalog."""

    catalog_name: str
    resolved_fits_path: Path | None
    n_sources: int
    n_flux_history_bins: int | None
    energy_bounds_gev: tuple[tuple[float, float], ...]
    table: Any


def col_as_float(table: Any, name: str, default: float = float("nan")) -> Any:
    """Extract a column as a 1D float numpy array (filled with ``default`` if missing/masked)."""
    import numpy as np

    if name not in table.colnames:
        return np.full(len(table), default, dtype=float)
    raw = table[name]
    return np.asarray(raw.filled(default) if hasattr(raw, "filled") else raw, dtype=float)


def decode_string_column(values: Any) -> list[str]:
    """Decode bytes/str/masked catalog column values into stripped UTF-8 strings."""
    out: list[str] = []
    for item in values:
        if item is None or (hasattr(item, "mask") and bool(getattr(item, "mask", False))):
            out.append("")
        elif isinstance(item, (bytes, bytearray)):
            out.append(item.decode("utf-8", errors="replace").strip())
        elif hasattr(item, "dtype") and getattr(item.dtype, "kind", "") == "S":
            out.append(item.tobytes().decode("utf-8", errors="replace").strip())
        else:
            text = str(item).strip()
            out.append("" if text in {"--", "None"} else text)
    return out


def resolve_catalog_fits_path(source: str) -> Path | None:
    """Resolve ``source`` to an on-disk FITS path when possible."""
    candidate = Path(source).expanduser()
    if candidate.is_file():
        return candidate.resolve()
    default_name = _BUILTIN_FITS_FILENAMES.get(source.strip().upper())
    if default_name is None:
        return None
    try:
        import fermipy.catalog as fc

        resolved = fc._resolve_default_catalog_file(None, default_name)
    except Exception:
        return None
    path = Path(resolved).expanduser() if resolved else None
    return path.resolve() if path and path.is_file() else None


def read_energy_bounds_gev(
    fits_path: Path | None, *, n_bands: int | None = None
) -> tuple[tuple[float, float], ...]:
    """Extract unique sorted ``(emin_gev, emax_gev)`` tuples from a catalog FITS file."""
    if fits_path is not None and fits_path.is_file():
        try:
            from astropy.io import fits

            with fits.open(fits_path) as hdul:
                hdu_map = {hdu.name.upper(): hdu.name for hdu in hdul}
                if "ENERGYBOUNDS" in hdu_map:
                    pairs = {
                        (float(r["LowerEnergy"]) / 1000.0, float(r["UpperEnergy"]) / 1000.0)
                        for r in hdul[hdu_map["ENERGYBOUNDS"]].data
                        if math.isfinite(float(r["LowerEnergy"]))
                        and float(r["UpperEnergy"]) > float(r["LowerEnergy"]) > 0.0
                    }
                    ordered = tuple(sorted(pairs))
                    if ordered and (n_bands is None or len(ordered) == n_bands):
                        return ordered
        except Exception:
            pass
    return DEFAULT_7BAND_EDGES_GEV if n_bands == 7 else DEFAULT_8BAND_EDGES_GEV


def compute_plec4_ecut_gev(
    pivot_energy_mev: Any, expfactor_s: Any, exp_index: Any
) -> tuple[Any, Any]:
    """Compute equivalent exponential cutoff energy ``E_c = E_0 * (b^2 / d)^(1/b)`` in GeV."""
    import numpy as np

    e0 = np.asarray(pivot_energy_mev, dtype=float)
    d = np.asarray(expfactor_s, dtype=float)
    b = np.asarray(exp_index, dtype=float)

    valid = np.isfinite(e0) & np.isfinite(d) & np.isfinite(b) & (e0 > 0) & (d > 0) & (b > 0)
    ecut = np.full(e0.shape, np.nan, dtype=float)
    if np.any(valid):
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            log_ec = np.log(e0[valid] / 1000.0) + np.log((b[valid] ** 2) / d[valid]) / b[valid]
            ecut[valid] = np.where(log_ec < 700.0, np.exp(np.minimum(log_ec, 700.0)), np.nan)
        valid = valid & np.isfinite(ecut)
    return ecut, valid


def enrich_catalog_table(
    raw_table: Any,
    *,
    catalog_name: str,
    resolved_fits_path: Path | None = None,
    energy_bounds_gev: tuple[tuple[float, float], ...] | None = None,
    la_palma_lat_deg: float = LA_PALMA_LATITUDE_DEG,
) -> LoadedCatalog:
    """Normalize string columns and append derived physical columns to an Astropy ``Table``."""
    import numpy as np
    from astropy import units as u
    from astropy.coordinates import SkyCoord
    from astropy.table import Table

    table = Table(raw_table, copy=True)
    for col in _STRING_COLS:
        if col in table.colnames:
            decoded = decode_string_column(table[col])
            table[col] = np.array(decoded, dtype=f"U{max((len(s) for s in decoded), default=1)}")

    ra = col_as_float(table, "RAJ2000")
    dec = col_as_float(table, "DEJ2000")
    table["abs_glat_deg"] = np.abs(col_as_float(table, "GLAT"))
    table["la_palma_zmin_deg"] = np.abs(dec - float(la_palma_lat_deg))

    if len(table) >= 2:
        coords = SkyCoord(ra=ra * u.deg, dec=dec * u.deg, frame="icrs")
        _, sep2d, _ = coords.match_to_catalog_sky(coords, nthneighbor=2)
        table["nearest_neighbor_deg"] = np.asarray(sep2d.deg, dtype=float)
    else:
        table["nearest_neighbor_deg"] = np.full(len(table), 180.0, dtype=float)

    # Native PLEC_EPeak & Unc_PLEC_EPeak [MeV -> GeV] + derived PLEC4 E_c [GeV]
    raw_epeak = col_as_float(table, "PLEC_EPeak")
    table["plec_epeak_gev"] = np.where(
        np.isfinite(raw_epeak) & (raw_epeak > 0.0), raw_epeak / 1000.0, np.nan
    )
    raw_unc_epeak = col_as_float(table, "Unc_PLEC_EPeak")
    table["unc_plec_epeak_gev"] = np.where(
        np.isfinite(raw_unc_epeak) & (raw_unc_epeak > 0.0), raw_unc_epeak / 1000.0, np.nan
    )
    table["plec_ecut_gev"], table["plec_ecut_valid"] = compute_plec4_ecut_gev(
        col_as_float(table, "Pivot_Energy"),
        col_as_float(table, "PLEC_ExpfactorS"),
        col_as_float(table, "PLEC_Exp_Index"),
    )

    # Coarse reference population tags for diagnostic plots
    c1 = decode_string_column(table["CLASS1"]) if "CLASS1" in table.colnames else [""] * len(table)
    a1 = decode_string_column(table["ASSOC1"]) if "ASSOC1" in table.colnames else [""] * len(table)
    groups = [
        "unid"
        if (c.lower() == "" and a == "")
        else "unk"
        if c.lower() == "unk"
        else "psr_msp"
        if c.lower() in {"psr", "msp"}
        else "blazar"
        if c.lower() in {"bll", "fsrq", "bcu"}
        else "other_assoc"
        for c, a in zip(c1, a1, strict=True)
    ]
    table["population_group"] = np.array(groups, dtype="U16")

    n_flux_bins = (
        int(np.asarray(table["Flux_History"]).shape[1])
        if "Flux_History" in table.colnames
        and len(table) > 0
        and np.asarray(table["Flux_History"]).ndim >= 2
        else None
    )
    n_bands = (
        int(np.asarray(table["nuFnu_Band"]).shape[1])
        if "nuFnu_Band" in table.colnames
        and len(table) > 0
        and np.asarray(table["nuFnu_Band"]).ndim >= 2
        else None
    )
    ebounds = (
        energy_bounds_gev
        if energy_bounds_gev is not None
        else read_energy_bounds_gev(resolved_fits_path, n_bands=n_bands)
    )

    table.meta["CATNAME"] = str(catalog_name)
    if n_flux_bins is not None:
        table.meta["NFLXBIN"] = n_flux_bins
    table.meta["EBOUNDS"] = json.dumps([[lo, hi] for lo, hi in ebounds])

    return LoadedCatalog(
        catalog_name=catalog_name,
        resolved_fits_path=resolved_fits_path,
        n_sources=len(table),
        n_flux_history_bins=n_flux_bins,
        energy_bounds_gev=ebounds,
        table=table,
    )


def load_and_enrich_catalog(
    source: str, *, la_palma_lat_deg: float = LA_PALMA_LATITUDE_DEG
) -> LoadedCatalog:
    """Load a catalog via ``fermipy.catalog.Catalog.create`` and enrich with derived columns."""
    try:
        from fermipy.catalog import Catalog
    except ImportError as exc:
        raise RuntimeError(
            "fermipy is required to load Fermi-LAT catalogs via Catalog.create(). "
            "Run inside the 'fermi' conda environment."
        ) from exc

    return enrich_catalog_table(
        Catalog.create(source).table,
        catalog_name=source,
        resolved_fits_path=resolve_catalog_fits_path(source),
        la_palma_lat_deg=la_palma_lat_deg,
    )


def parse_energy_bounds_from_meta(table: Any) -> tuple[tuple[float, float], ...]:
    """Read energy band edges from enriched table metadata (falling back to 4FGL defaults)."""
    raw = table.meta.get("EBOUNDS")
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list) and parsed:
                return tuple((float(lo), float(hi)) for lo, hi in parsed)
        except Exception:
            pass
    if "nuFnu_Band" in table.colnames and len(table) > 0:
        import numpy as np

        if (
            np.asarray(table["nuFnu_Band"]).ndim >= 2
            and np.asarray(table["nuFnu_Band"]).shape[1] == 7
        ):
            return DEFAULT_7BAND_EDGES_GEV
    return DEFAULT_8BAND_EDGES_GEV
