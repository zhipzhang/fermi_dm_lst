"""Unit tests for Stage 2 LAT configuration loading, validation, and overrides."""

from __future__ import annotations

import math
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from fermi_dm_lst.lat import (
    LatWorkflowConfig,
    apply_lat_cli_overrides,
    fermipy_energy_edges,
    irfs_for_evclass,
    load_lat_config,
    resolve_source_name,
    validate_evtype_compatible,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_stage1_config(
    tmp_path: Path,
    *,
    evclass: int = 128,
    evtype: int = 3,
    roi_width_deg: float = 10.0,
    cone_margin_deg: float = 2.0,
    emin_mev: float = 100.0,
    emax_mev: float = 1000000.0,
    target_extra: str = "",
) -> Path:
    base_path = tmp_path / "config.toml"
    base_path.write_text(
        f"""
[paths]
weekly_dir = "{tmp_path / "weekly"}"
weekly_glob = "lat_photon_weekly_w*_p305_v001.fits"
spacecraft_file = "{tmp_path / "sc.fits"}"
output_dir = "{tmp_path / "outputs"}"
copy_spacecraft = true

[time]
tmin = "auto"
tmax = "auto"
chunk_days = 182.625

[fermi]
irfs = "P8R3_SOURCE_V3"
evclass = {evclass}
evtype = {evtype}
emin_mev = {emin_mev}
emax_mev = {emax_mev}
zmax_deg = 90.0
gtmktime_filter = "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
roicut = false

[extract]
roi_width_deg = {roi_width_deg}
cone_margin_deg = {cone_margin_deg}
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
id = "TARGET_ONE"
fl16y_name = "FL16Y J0000.0+0000"
fgl4_name = "4FGL J0000.1+0001"
ra_deg = 10.0
dec_deg = 20.0
la_palma_zmin_deg = 10.0
role = "primary_clean"
enabled = true
{target_extra}
""",
        encoding="utf-8",
    )
    return base_path


def _write_lat_config(
    tmp_path: Path,
    *,
    base_config: str = "config.toml",
    roi_width_deg: str = '"inherit"',
    extra_toml: str = "",
) -> Path:
    lat_path = tmp_path / "lat.toml"
    lat_path.write_text(
        f"""
[project]
base_config = "{base_config}"

[lat]
catalog = "FL16Y"
galdiff = "auto"
isodiff_dir = "auto"
roi_width_deg = {roi_width_deg}
pixel_size_deg = 0.1
energy_bins_per_decade = 8

{extra_toml}
""",
        encoding="utf-8",
    )
    return lat_path


def test_active_and_example_lat_configs_match_and_load() -> None:
    active_path = REPO_ROOT / "configs" / "lat.toml"
    example_path = REPO_ROOT / "configs" / "lat.example.toml"

    assert active_path.is_file()
    assert example_path.is_file()
    assert active_path.read_text(encoding="utf-8") == example_path.read_text(encoding="utf-8")

    workflow = load_lat_config(active_path)
    assert workflow.common.catalog == "FL16Y"
    assert workflow.common.roi_width_deg is None
    assert workflow.common.extdir == "auto"
    assert workflow.common.coordsys == "CEL"
    assert workflow.common.proj == "AIT"
    assert workflow.common.src_roiwidth_deg == pytest.approx(15.0)
    assert workflow.common.retries == 3
    assert workflow.common.verbosity == 3
    assert workflow.common.chatter == 2
    assert workflow.common.extra_fermipy == {}

    assert workflow.baseline.new_source_max_iter == 5
    assert workflow.localize.psf_evtypes == (4, 8, 16, 32)
    assert workflow.extension.spatial_models == ("RadialGaussian", "RadialDisk")
    assert workflow.spectrum.sed_loge_bins is None
    assert workflow.tsmap.target_indices == (1.6, 1.8, 2.0, 2.2, 2.4)
    assert workflow.lightcurve.energy_min_mev_list == (100.0, 1000.0, 10000.0)
    assert workflow.photons.cmap_energy_min_mev_list == (10000.0, 30000.0, 100000.0)


def test_lat_modules_import_without_external_dependencies() -> None:
    code = (
        "import sys; "
        "import fermi_dm_lst.lat, fermi_dm_lst.lat.config, fermi_dm_lst.lat.render; "
        "forbidden = {'astropy', 'numpy', 'yaml', 'fermipy', 'fermitools', 'gammapy'}; "
        "loaded = forbidden & set(sys.modules); "
        "assert not loaded, f'Unexpected external modules: {loaded}'"
    )
    process = subprocess.run(
        [sys.executable, "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    assert process.returncode == 0, process.stderr


def test_irfs_for_evclass_and_resolve_source_name(tmp_path: Path) -> None:
    assert irfs_for_evclass(128) == "P8R3_SOURCE_V3"
    assert irfs_for_evclass(256) == "P8R3_CLEAN_V3"
    assert irfs_for_evclass(512) == "P8R3_ULTRACLEAN_V3"
    assert irfs_for_evclass(1024) == "P8R3_ULTRACLEANVETO_V3"
    assert irfs_for_evclass(2048) == "P8R3_SOURCEVETO_V3"

    with pytest.raises(ValueError, match="evclass"):
        irfs_for_evclass(64)
    with pytest.raises(ValueError, match="evclass"):
        irfs_for_evclass(True)  # type: ignore[arg-type]

    _write_stage1_config(tmp_path)
    workflow = load_lat_config(_write_lat_config(tmp_path))
    target = workflow.base.targets[0]

    assert resolve_source_name(target, "FL16Y") == "FL16Y J0000.0+0000"
    assert resolve_source_name(target, "4FGL") == "4FGL J0000.1+0001"
    assert resolve_source_name(target, "/data/catalogs/gll_psc_4FGL_v32.fit") == (
        "4FGL J0000.1+0001"
    )
    with pytest.raises(ValueError, match="Cannot resolve source name"):
        resolve_source_name(target, "3FGL")


def test_evclass_validation_rejects_invalid_or_looser_than_stage1(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path, evclass=256)
    lat_path = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.baseline]
evclass = 128
""",
    )
    with pytest.raises(ValueError, match="looser than Stage 1"):
        load_lat_config(lat_path)

    _write_stage1_config(tmp_path, evclass=128)
    valid_tighter = load_lat_config(
        _write_lat_config(
            tmp_path,
            extra_toml="""
[lat.baseline]
evclass = 256
[lat.localize]
evclass = 512
""",
        )
    )
    assert valid_tighter.baseline.evclass == 256
    assert valid_tighter.localize.evclass == 512

    bad_code_path = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.tsmap]
evclass = 999
""",
    )
    with pytest.raises(ValueError, match="Unsupported Fermi-LAT evclass"):
        load_lat_config(bad_code_path)


def test_psf_evtypes_validation(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path)

    for bad_psf_evtypes in ("[]", "[4, 4, 8]", "[3, 4]", "[4, 64]"):
        lat_path = _write_lat_config(
            tmp_path,
            extra_toml=f"""
[lat.localize]
psf_evtypes = {bad_psf_evtypes}
""",
        )
        with pytest.raises(ValueError, match="psf_evtypes"):
            load_lat_config(lat_path)


def test_evtype_per_family_compatibility_validation(tmp_path: Path) -> None:
    # Standard Stage 1 evtype=3 (FRONT|BACK) supports evtype=1, evtype=3, and PSF0..3.
    validate_evtype_compatible(3, 3, "baseline")
    validate_evtype_compatible(1, 3, "baseline")
    for psf_evtype in (4, 8, 16, 32):
        validate_evtype_compatible(psf_evtype, 3, f"psf[{psf_evtype}]")

    _write_stage1_config(tmp_path, evtype=3)
    stage1_front_back = load_lat_config(
        _write_lat_config(
            tmp_path,
            extra_toml="""
[lat.baseline]
evtype = 1
""",
        )
    )
    assert stage1_front_back.baseline.evtype == 1
    assert stage1_front_back.localize.psf_evtypes == (4, 8, 16, 32)

    # Stage 1 evtype=1 (FRONT only) rejects evtype=3, evtype=2, and PSF quartiles.
    validate_evtype_compatible(1, 1, "baseline")
    with pytest.raises(ValueError, match="conversion event-type family"):
        validate_evtype_compatible(3, 1, "baseline")
    with pytest.raises(ValueError, match="conversion event-type family"):
        validate_evtype_compatible(2, 1, "baseline")
    with pytest.raises(ValueError, match="conversion event-type family"):
        validate_evtype_compatible(4, 1, "localize.psf_evtypes[4]")

    _write_stage1_config(tmp_path, evtype=1)
    with pytest.raises(ValueError, match="conversion event-type family"):
        load_lat_config(_write_lat_config(tmp_path))

    # Stage 1 evtype=4 (PSF0 only) allows PSF0-only Stage 2 steps, rejects PSF0..3 and evtype=3.
    validate_evtype_compatible(4, 4, "localize.psf_evtypes[4]")
    with pytest.raises(ValueError, match="PSF event-type family"):
        validate_evtype_compatible(8, 4, "localize.psf_evtypes[8]")
    with pytest.raises(ValueError, match="PSF event-type family"):
        validate_evtype_compatible(3, 4, "baseline")

    _write_stage1_config(tmp_path, evtype=4)
    psf0_bad_localize = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.baseline]
evtype = 4
[lat.localize]
psf_evtypes = [4, 8, 16, 32]
[lat.extension]
psf_evtypes = [4]
[lat.spectrum]
evtype = 4
[lat.tsmap]
evtype = 4
[lat.lightcurve]
evtype = 4
""",
    )
    with pytest.raises(ValueError, match="PSF event-type family"):
        load_lat_config(psf0_bad_localize)

    psf0_valid = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.baseline]
evtype = 4
[lat.localize]
psf_evtypes = [4]
[lat.extension]
psf_evtypes = [4]
[lat.spectrum]
evtype = 4
[lat.tsmap]
evtype = 4
[lat.lightcurve]
evtype = 4
""",
    )
    loaded_psf0 = load_lat_config(psf0_valid)
    assert loaded_psf0.localize.psf_evtypes == (4,)


def test_roi_half_diagonal_plus_margin_must_fit_within_stage1_cone_radius(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path, roi_width_deg=10.0, cone_margin_deg=2.0)

    oversized_roi = _write_lat_config(tmp_path, roi_width_deg="14.0")
    with pytest.raises(ValueError, match="half-diagonal"):
        load_lat_config(oversized_roi)

    # Exact half-diagonal for 10 deg is ~7.071 deg, so rad_deg=7.1 would pass without +0.5 deg
    # margin, but must fail with fermipy's automatic +0.5 deg margin (requires ~7.571 deg).
    _write_stage1_config(
        tmp_path,
        roi_width_deg=10.0,
        cone_margin_deg=0.0,
        target_extra="rad_deg = 7.1",
    )
    missing_margin = _write_lat_config(tmp_path)
    with pytest.raises(ValueError, match="0.5 deg margin"):
        load_lat_config(missing_margin)

    _write_stage1_config(
        tmp_path,
        roi_width_deg=10.0,
        cone_margin_deg=0.0,
        target_extra="rad_deg = 7.6",
    )
    with_margin = _write_lat_config(tmp_path)
    assert load_lat_config(with_margin).resolve_roi_width_deg(
        load_lat_config(with_margin).base.targets[0]
    ) == pytest.approx(10.0)

    # Rounded pixel grid: round(10.0 / 0.21) = 48 -> 10.08 deg -> required ~7.628 deg > 7.6 deg.
    rounded_overshoot = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.localize]
compare_high_energy = true
high_energy_pixel_size_deg = 0.21
""",
    )
    with pytest.raises(ValueError, match="lat.localize.high_energy"):
        load_lat_config(rounded_overshoot)


def test_step_energy_ranges_must_lie_within_stage1_target_bounds(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path, emin_mev=300.0, emax_mev=500000.0)

    bounded_sections = {
        "lat.baseline": "energy_min_mev = 300.0\nenergy_max_mev = 500000.0",
        "lat.localize": "primary_energy_max_mev = 500000.0\nhigh_energy_max_mev = 500000.0",
        "lat.extension": "energy_max_mev = 500000.0",
        "lat.spectrum": (
            "energy_min_mev = 300.0\nenergy_max_mev = 500000.0\nsed_bins_per_decade = 4"
        ),
        "lat.tsmap": "energy_min_mev = 300.0\nenergy_max_mev = 500000.0",
        "lat.lightcurve": (
            "energy_min_mev_list = [300.0, 1000.0, 10000.0]\nenergy_max_mev = 500000.0"
        ),
        "lat.photons": "srcprob_energy_max_mev = 500000.0",
    }

    for step_label, bad_body in (
        ("lat.baseline", "energy_min_mev = 100.0\nenergy_max_mev = 500000.0"),
        (
            "lat.spectrum",
            "energy_min_mev = 100.0\nenergy_max_mev = 500000.0\nsed_bins_per_decade = 4",
        ),
        ("lat.tsmap", "energy_min_mev = 100.0\nenergy_max_mev = 500000.0"),
        ("lat.lightcurve", "energy_min_mev_list = [100.0, 1000.0]\nenergy_max_mev = 500000.0"),
    ):
        sections = dict(bounded_sections)
        sections[step_label] = bad_body
        toml_body = "\n".join(f"[{name}]\n{body}" for name, body in sections.items())
        lat_path = _write_lat_config(tmp_path, extra_toml=toml_body)
        with pytest.raises(ValueError, match="Stage 1 target"):
            load_lat_config(lat_path)

    _write_stage1_config(tmp_path, emin_mev=100.0, emax_mev=500000.0)
    high_max_path = _write_lat_config(tmp_path)
    with pytest.raises(ValueError, match="Stage 1 target"):
        load_lat_config(high_max_path)

    disabled_high_energy_path = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.baseline]
energy_max_mev = 500000.0
[lat.localize]
primary_energy_max_mev = 500000.0
compare_high_energy = false
[lat.extension]
energy_max_mev = 500000.0
[lat.spectrum]
energy_max_mev = 500000.0
sed_bins_per_decade = 4
[lat.tsmap]
energy_max_mev = 500000.0
[lat.lightcurve]
energy_max_mev = 500000.0
[lat.photons]
srcprob_energy_max_mev = 500000.0
""",
    )
    workflow = load_lat_config(disabled_high_energy_path)
    assert workflow.localize.compare_high_energy is False


def test_fermipy_energy_edges_non_decade_and_zero_bin_rejection(tmp_path: Path) -> None:
    edges = fermipy_energy_edges(100.0, 500.0, 8)
    assert len(edges) == 7
    assert edges[0] == pytest.approx(2.0)
    assert edges[-1] == pytest.approx(math.log10(500.0))
    expected_step = (math.log10(500.0) - 2.0) / 6.0
    for idx, edge in enumerate(edges):
        assert edge == pytest.approx(2.0 + idx * expected_step)

    with pytest.raises(ValueError, match="at least 1 bin"):
        fermipy_energy_edges(100.0, 101.0, 8)

    _write_stage1_config(tmp_path)
    # 100-500 MeV at 8 bins/dec -> 6 analysis bins.
    # sed_bins_per_decade = 2 -> stride = 4, 6 % 4 != 0 -> rejected.
    bad_remainder = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.spectrum]
energy_min_mev = 100.0
energy_max_mev = 500.0
sed_bins_per_decade = 2
[lat.photons]
srcprob_energy_min_mev = 100.0
srcprob_energy_max_mev = 500.0
table_energy_min_mev = 200.0
cmap_energy_min_mev_list = [200.0]
""",
    )
    with pytest.raises(ValueError, match="not divisible"):
        load_lat_config(bad_remainder)

    # sed_loge_bins=[2.0, 2.25, edges[-1]] must be rejected because 2.25 is not on linspace grid.
    unaligned_non_decade = _write_lat_config(
        tmp_path,
        extra_toml=f"""
[lat.spectrum]
energy_min_mev = 100.0
energy_max_mev = 500.0
sed_loge_bins = [2.0, 2.25, {edges[-1]:.12f}]
[lat.photons]
srcprob_energy_min_mev = 100.0
srcprob_energy_max_mev = 500.0
table_energy_min_mev = 200.0
cmap_energy_min_mev_list = [200.0]
""",
    )
    with pytest.raises(ValueError, match="not aligned"):
        load_lat_config(unaligned_non_decade)

    # Exact linspace edges and sed_bins_per_decade=4 (stride=2, 6%2==0) succeed.
    valid_non_decade = _write_lat_config(
        tmp_path,
        extra_toml=f"""
[lat.spectrum]
energy_min_mev = 100.0
energy_max_mev = 500.0
sed_bins_per_decade = 4
sed_loge_bins = [{edges[0]:.12f}, {edges[2]:.12f}, {edges[4]:.12f}, {edges[6]:.12f}]
[lat.photons]
srcprob_energy_min_mev = 100.0
srcprob_energy_max_mev = 500.0
table_energy_min_mev = 200.0
cmap_energy_min_mev_list = [200.0]
""",
    )
    assert len(load_lat_config(valid_non_decade).spectrum.sed_loge_bins or ()) == 4

    # Narrow 100-101 MeV range produces 0 bins and is rejected in every analysis step.
    for extra_toml in (
        "[lat.baseline]\nenergy_min_mev = 100.0\nenergy_max_mev = 101.0",
        "[lat.localize]\nprimary_energy_min_mev = 100.0\nprimary_energy_max_mev = 101.0",
        "[lat.localize]\nhigh_energy_min_mev = 100.0\nhigh_energy_max_mev = 101.0",
        "[lat.extension]\nenergy_min_mev = 100.0\nenergy_max_mev = 101.0",
        "[lat.tsmap]\nenergy_min_mev = 100.0\nenergy_max_mev = 101.0",
        "[lat.lightcurve]\nenergy_min_mev_list = [100.0]\nenergy_max_mev = 101.0",
        "[lat.spectrum]\nenergy_min_mev = 100.0\nenergy_max_mev = 101.0\n"
        "[lat.photons]\nsrcprob_energy_min_mev = 100.0\nsrcprob_energy_max_mev = 101.0\n"
        "table_energy_min_mev = 100.5\ncmap_energy_min_mev_list = [100.0]",
    ):
        with pytest.raises(ValueError, match="at least 1 bin"):
            load_lat_config(_write_lat_config(tmp_path, extra_toml=extra_toml))


def test_unknown_toml_keys_rejected_with_full_path(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path)

    typo_path = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.baseline]
enegy_min_mev = 100.0
""",
    )
    with pytest.raises(ValueError, match=r"Unknown key 'lat\.baseline\.enegy_min_mev'"):
        load_lat_config(typo_path)

    lat_typo = tmp_path / "lat_typo.toml"
    lat_typo.write_text(
        """
[project]
base_config = "config.toml"

[lat]
enegy_bins_per_decade = 8
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Unknown key 'lat\.enegy_bins_per_decade'"):
        load_lat_config(lat_typo)

    project_typo = tmp_path / "project_typo.toml"
    project_typo.write_text(
        """
[project]
base_config = "config.toml"
extra_field = true
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Unknown key 'project\.extra_field'"):
        load_lat_config(project_typo)

    top_typo = tmp_path / "top_typo.toml"
    top_typo.write_text(
        """
[project]
base_config = "config.toml"

[unknown_section]
foo = 1
""",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unknown top-level key 'unknown_section'"):
        load_lat_config(top_typo)


def test_spectrum_sed_binning_and_loge_bins_validation(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path)

    bad_divisor = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.spectrum]
sed_bins_per_decade = 3
""",
    )
    with pytest.raises(ValueError, match="cleanly divide"):
        load_lat_config(bad_divisor)

    valid_explicit = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.spectrum]
sed_loge_bins = [2.0, 2.5, 3.0, 4.0, 5.0, 6.0]
""",
    )
    workflow = load_lat_config(valid_explicit)
    assert workflow.spectrum.sed_loge_bins == (2.0, 2.5, 3.0, 4.0, 5.0, 6.0)

    for bad_edges, match_pattern in (
        ("[2.0]", "at least 2"),
        ("[2.0, 3.0, 3.0, 4.0]", "strictly increasing"),
        ("[1.5, 2.0, 3.0]", "outside spectrum range"),
        ("[2.0, 2.3, 3.0]", "not aligned"),
    ):
        bad_path = _write_lat_config(
            tmp_path,
            extra_toml=f"""
[lat.spectrum]
sed_loge_bins = {bad_edges}
""",
        )
        with pytest.raises(ValueError, match=match_pattern):
            load_lat_config(bad_path)


def test_photons_energy_bound_validation(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path)

    srcprob_outside_spectrum = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.spectrum]
energy_min_mev = 1000.0
energy_max_mev = 100000.0

[lat.photons]
srcprob_energy_min_mev = 500.0
srcprob_energy_max_mev = 100000.0
table_energy_min_mev = 10000.0
cmap_energy_min_mev_list = [10000.0, 30000.0]
""",
    )
    with pytest.raises(ValueError, match="lat.spectrum range"):
        load_lat_config(srcprob_outside_spectrum)

    table_above_srcprob = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.photons]
srcprob_energy_min_mev = 1000.0
srcprob_energy_max_mev = 100000.0
table_energy_min_mev = 200000.0
cmap_energy_min_mev_list = [10000.0]
""",
    )
    with pytest.raises(ValueError, match="table_energy_min_mev"):
        load_lat_config(table_above_srcprob)

    table_at_upper_bound = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.photons]
srcprob_energy_min_mev = 1000.0
srcprob_energy_max_mev = 100000.0
table_energy_min_mev = 100000.0
cmap_energy_min_mev_list = [10000.0, 30000.0]
""",
    )
    workflow_upper = load_lat_config(table_at_upper_bound)
    assert workflow_upper.photons.table_energy_min_mev == pytest.approx(100000.0)

    cmap_at_upper_bound = _write_lat_config(
        tmp_path,
        extra_toml="""
[lat.photons]
srcprob_energy_min_mev = 1000.0
srcprob_energy_max_mev = 100000.0
table_energy_min_mev = 10000.0
cmap_energy_min_mev_list = [10000.0, 100000.0]
""",
    )
    with pytest.raises(ValueError, match="cmap_energy_min_mev_list"):
        load_lat_config(cmap_at_upper_bound)


def test_apply_lat_cli_overrides_is_non_mutating_and_validated(tmp_path: Path) -> None:
    _write_stage1_config(tmp_path)
    original: LatWorkflowConfig = load_lat_config(_write_lat_config(tmp_path))

    alt_scfile = tmp_path / "alt_sc.fits"
    alt_output_dir = tmp_path / "alt_outputs"

    updated = apply_lat_cli_overrides(
        original,
        scfile=alt_scfile,
        output_dir=alt_output_dir,
        n_workers=8,
        overwrite=True,
        make_plots=False,
        chatter=3,
        galdiff="/opt/fermi/gll_iem_v07.fits",
        isodiff_dir="/opt/fermi/isotropic",
        extdir="/opt/fermi/Extended_14years",
        catalog="4FGL",
    )

    assert updated is not original
    assert original.common.n_workers == 4
    assert original.common.overwrite is False
    assert original.common.make_plots is True
    assert original.common.catalog == "FL16Y"

    assert updated.base.paths.spacecraft_file == alt_scfile.resolve()
    assert updated.base.paths.output_dir == alt_output_dir.resolve()
    assert updated.common.n_workers == 8
    assert updated.common.overwrite is True
    assert updated.common.make_plots is False
    assert updated.common.chatter == 3
    assert updated.common.galdiff == "/opt/fermi/gll_iem_v07.fits"
    assert updated.common.isodiff_dir == "/opt/fermi/isotropic"
    assert updated.common.extdir == "/opt/fermi/Extended_14years"
    assert updated.common.catalog == "4FGL"

    with pytest.raises(ValueError, match="n_workers"):
        apply_lat_cli_overrides(original, n_workers=0)

    broken = replace(original, common=replace(original.common, roi_width_deg=-5.0))
    with pytest.raises(ValueError, match="roi_width_deg"):
        broken.validate()
