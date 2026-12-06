"""Unit tests for Stage 2 YAML serialization and fermipy config rendering."""

from __future__ import annotations

from pathlib import Path

import pytest

from fermi_dm_lst.lat import (
    LatCommonConfig,
    build_fermipy_config,
    deep_merge,
    dump_yaml,
    write_fermipy_config,
)


def test_dump_yaml_scalars_collections_and_determinism() -> None:
    yaml_module = pytest.importorskip("yaml")

    payload = {
        "empty_str": "",
        "bool_true": True,
        "bool_false": False,
        "quoted_bool": "true",
        "quoted_num": "123",
        "quoted_dash": "-flag",
        "quoted_colon": "a: b",
        "quoted_filter": "(DATA_QUAL>0)&&(LAT_CONFIG==1)",
        "quoted_source": "4FGL J2219.4+3229",
        "multiline": "line1\nline2",
        "nothing": None,
        "integer": 42,
        "number": 0.05,
        "path_value": Path("/data/fermi/ft1.fits"),
        "empty_list": [],
        "empty_dict": {},
        "scalar_list": ["isodiff", "true", "item #1"],
        "components": [
            {"selection": {"evtype": 4}, "model": {"isodiff": "/iso/psf0.txt"}},
            {"selection": {"evtype": 8}, "model": {"isodiff": "/iso/psf1.txt"}},
        ],
    }

    rendered_first = dump_yaml(payload)
    rendered_second = dump_yaml(payload)
    assert rendered_first == rendered_second
    assert rendered_first.endswith("\n")

    parsed = yaml_module.safe_load(rendered_first)
    assert parsed["empty_str"] == ""
    assert parsed["bool_true"] is True
    assert parsed["bool_false"] is False
    assert parsed["quoted_bool"] == "true"
    assert parsed["quoted_num"] == "123"
    assert parsed["quoted_dash"] == "-flag"
    assert parsed["quoted_colon"] == "a: b"
    assert parsed["quoted_filter"] == "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
    assert parsed["quoted_source"] == "4FGL J2219.4+3229"
    assert parsed["multiline"] == "line1\nline2"
    assert parsed["nothing"] is None
    assert parsed["integer"] == 42
    assert parsed["number"] == pytest.approx(0.05)
    assert parsed["path_value"] == "/data/fermi/ft1.fits"
    assert parsed["empty_list"] == []
    assert parsed["empty_dict"] == {}
    assert parsed["scalar_list"] == ["isodiff", "true", "item #1"]
    assert parsed["components"] == payload["components"]


def test_dump_yaml_rejects_non_finite_floats() -> None:
    with pytest.raises(ValueError, match="non-finite"):
        dump_yaml({"value": float("nan")})
    with pytest.raises(ValueError, match="non-finite"):
        dump_yaml({"value": float("inf")})


def test_deep_merge_is_recursive_and_non_mutating() -> None:
    base = {
        "binning": {"roiwidth": 10.0, "binsz": 0.1},
        "gtlike": {"edisp": True, "edisp_disable": ["isodiff"]},
    }
    override = {
        "binning": {"binsz": 0.05, "proj": "CAR"},
        "gtlike": {"edisp_disable": []},
        "extra": {"flag": True},
    }

    merged = deep_merge(base, override)
    assert merged == {
        "binning": {"roiwidth": 10.0, "binsz": 0.05, "proj": "CAR"},
        "gtlike": {"edisp": True, "edisp_disable": []},
        "extra": {"flag": True},
    }

    merged["binning"]["roiwidth"] = 99.0
    merged["gtlike"]["edisp_disable"].append("galdiff")
    assert base["binning"]["roiwidth"] == 10.0
    assert base["gtlike"]["edisp_disable"] == ["isodiff"]
    assert override["gtlike"]["edisp_disable"] == []


def test_build_fermipy_config_single_component_with_added_sources_and_extra(tmp_path: Path) -> None:
    common = LatCommonConfig(
        catalog="FL16Y",
        extdir="/diffuse/Extended_14years",
        extra_fermipy={"optimizer": {"retries": 4}, "plotting": {"format": "pdf"}},
    )
    config = build_fermipy_config(
        common=common,
        evfile=tmp_path / "ft1.fits",
        scfile=tmp_path / "ft2.fits",
        ltcube=tmp_path / "ltcube.fits",
        output_dir=tmp_path / "work",
        ra_deg=334.8363,
        dec_deg=32.4651,
        tmin=239557417.0,
        tmax=750000000.0,
        energy_min_mev=100.0,
        energy_max_mev=1000000.0,
        zmax_deg=90.0,
        gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
        roi_width_deg=10.0,
        evclass=128,
        evtype=3,
        galdiff_path="/diffuse/gll_iem_v07.fits",
        isodiff_path="/diffuse/iso_P8R3_SOURCE_V3_v1.txt",
        added_sources=[
            {
                "name": "PS J2220.0+3230",
                "ra": 335.0,
                "dec": 32.5,
                "SpectrumType": "PowerLaw",
            }
        ],
        extra_fermipy={"optimizer": {"retries": 5}, "plotting": {"format": "png"}},
    )

    assert "components" not in config
    assert config["data"]["evfile"] == str(tmp_path / "ft1.fits")
    assert config["binning"] == {
        "roiwidth": 10.0,
        "binsz": 0.1,
        "binsperdec": 8,
        "coordsys": "CEL",
        "proj": "AIT",
    }
    assert config["selection"]["evclass"] == 128
    assert config["selection"]["evtype"] == 3
    assert config["selection"]["roicut"] == "no"
    assert config["model"]["galdiff"] == "/diffuse/gll_iem_v07.fits"
    assert config["model"]["isodiff"] == "/diffuse/iso_P8R3_SOURCE_V3_v1.txt"
    assert config["model"]["extdir"] == "/diffuse/Extended_14years"
    assert config["model"]["catalogs"] == ["FL16Y"]
    assert len(config["model"]["sources"]) == 1
    assert config["gtlike"]["irfs"] == "P8R3_SOURCE_V3"
    assert config["optimizer"]["retries"] == 5
    assert config["optimizer"]["min_fit_quality"] == 2
    assert config["plotting"] == {"format": "png"}
    assert config["fileio"]["outdir"] == str(tmp_path / "work")
    assert config["logging"]["chatter"] == 2


def test_build_fermipy_config_joint_psf_components_and_validation(tmp_path: Path) -> None:
    psf_isodiff_paths = {
        4: "/diffuse/iso_P8R3_SOURCE_V3_PSF0_v1.txt",
        8: "/diffuse/iso_P8R3_SOURCE_V3_PSF1_v1.txt",
        16: "/diffuse/iso_P8R3_SOURCE_V3_PSF2_v1.txt",
        32: "/diffuse/iso_P8R3_SOURCE_V3_PSF3_v1.txt",
    }
    config = build_fermipy_config(
        common=LatCommonConfig(catalog="4FGL", extdir="auto"),
        evfile=tmp_path / "ft1.fits",
        scfile=tmp_path / "ft2.fits",
        ltcube=tmp_path / "ltcube.fits",
        output_dir=tmp_path / "work_psf",
        ra_deg=166.3809,
        dec_deg=-6.4386,
        tmin=239557417.0,
        tmax=750000000.0,
        energy_min_mev=1000.0,
        energy_max_mev=1000000.0,
        zmax_deg=90.0,
        gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
        roi_width_deg=10.0,
        pixel_size_deg=0.05,
        evclass=256,
        galdiff_path="/diffuse/gll_iem_v07.fits",
        psf_evtypes=(4, 8, 16, 32),
        psf_isodiff_paths=psf_isodiff_paths,
    )

    assert "evtype" not in config["selection"]
    assert "isodiff" not in config["model"]
    assert "extdir" not in config["model"]
    assert "sources" not in config["model"]
    assert config["binning"]["binsz"] == pytest.approx(0.05)
    assert config["gtlike"]["irfs"] == "P8R3_CLEAN_V3"
    assert config["components"] == [
        {"selection": {"evtype": 4}, "model": {"isodiff": psf_isodiff_paths[4]}},
        {"selection": {"evtype": 8}, "model": {"isodiff": psf_isodiff_paths[8]}},
        {"selection": {"evtype": 16}, "model": {"isodiff": psf_isodiff_paths[16]}},
        {"selection": {"evtype": 32}, "model": {"isodiff": psf_isodiff_paths[32]}},
    ]

    with pytest.raises(ValueError, match="missing isotropic template"):
        build_fermipy_config(
            common=LatCommonConfig(),
            evfile=tmp_path / "ft1.fits",
            scfile=tmp_path / "ft2.fits",
            ltcube=tmp_path / "ltcube.fits",
            output_dir=tmp_path / "work_psf",
            ra_deg=166.3809,
            dec_deg=-6.4386,
            tmin=239557417.0,
            tmax=750000000.0,
            energy_min_mev=1000.0,
            energy_max_mev=1000000.0,
            zmax_deg=90.0,
            gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
            roi_width_deg=10.0,
            pixel_size_deg=0.05,
            evclass=128,
            galdiff_path="/diffuse/gll_iem_v07.fits",
            psf_evtypes=(4, 8),
            psf_isodiff_paths={4: "/diffuse/iso_psf0.txt"},
        )

    with pytest.raises(ValueError, match="isodiff_path"):
        build_fermipy_config(
            common=LatCommonConfig(),
            evfile=tmp_path / "ft1.fits",
            scfile=tmp_path / "ft2.fits",
            ltcube=tmp_path / "ltcube.fits",
            output_dir=tmp_path / "work",
            ra_deg=10.0,
            dec_deg=20.0,
            tmin=239557417.0,
            tmax=750000000.0,
            energy_min_mev=100.0,
            energy_max_mev=1000000.0,
            zmax_deg=90.0,
            gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
            roi_width_deg=10.0,
            evclass=128,
            galdiff_path="/diffuse/gll_iem_v07.fits",
            isodiff_path=None,
        )

    with pytest.raises(ValueError, match="at least 1 bin"):
        build_fermipy_config(
            common=LatCommonConfig(),
            evfile=tmp_path / "ft1.fits",
            scfile=tmp_path / "ft2.fits",
            ltcube=tmp_path / "ltcube.fits",
            output_dir=tmp_path / "work",
            ra_deg=10.0,
            dec_deg=20.0,
            tmin=239557417.0,
            tmax=750000000.0,
            energy_min_mev=100.0,
            energy_max_mev=101.0,
            zmax_deg=90.0,
            gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
            roi_width_deg=10.0,
            energy_bins_per_decade=8,
            evclass=128,
            galdiff_path="/diffuse/gll_iem_v07.fits",
            isodiff_path="/diffuse/iso.txt",
        )


def test_write_fermipy_config_writes_atomically_and_parses_cleanly(tmp_path: Path) -> None:
    yaml_module = pytest.importorskip("yaml")

    config = build_fermipy_config(
        common=LatCommonConfig(),
        evfile=tmp_path / "ft1.fits",
        scfile=tmp_path / "ft2.fits",
        ltcube=tmp_path / "ltcube.fits",
        output_dir=tmp_path / "work",
        ra_deg=10.0,
        dec_deg=20.0,
        tmin=239557417.0,
        tmax=750000000.0,
        energy_min_mev=100.0,
        energy_max_mev=1000000.0,
        zmax_deg=90.0,
        gtmktime_filter="(DATA_QUAL>0)&&(LAT_CONFIG==1)",
        roi_width_deg=10.0,
        evclass=128,
        galdiff_path="/diffuse/gll_iem_v07.fits",
        isodiff_path="/diffuse/iso.txt",
    )

    output_path = tmp_path / "nested" / "fermipy_config.yaml"
    written = write_fermipy_config(config, output_path)
    assert written == output_path
    assert output_path.is_file()
    assert not list(output_path.parent.glob(".*.tmp"))

    roundtripped = yaml_module.safe_load(output_path.read_text(encoding="utf-8"))
    assert roundtripped == config
