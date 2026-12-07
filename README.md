# fermi-dm-lst

A *Fermi*-LAT dark matter (DM) subhalo candidate reanalysis and **LST-1 / 4-LST (CTAO-North)** observation simulation toolkit.

## Design Principles

- **Phased development**: Build a rock-solid data preparation foundation first (`init`: input staging, per-target photon extraction, and global chunked livetime cube generation/merging), then design and implement downstream analysis and simulation stages incrementally.
- **Dual-environment decoupling**: Core configuration, data structures, manifest I/O, and CLI rely exclusively on the Python 3.11+ standard library. The package can be editable-installed cleanly into both the `fermi` (`fermipy` / `fermitools`) and `lst_env` (`gammapy`) conda environments without touching pinned scientific dependencies, communicating across stages via portable JSON and FITS files.
- **Documentation as code**: Maintained with Sphinx (`furo` theme) and published automatically to GitHub Pages.

## Project Layout

```text
fermi_dm_lst/
├── .github/workflows/
│   └── docs.yml                # Sphinx build & GitHub Pages deployment
├── configs/
│   ├── config.toml             # Active Stage 1 configuration (paths, Stage 1 params, 5 targets)
│   ├── config.example.toml     # Stage 1 reference configuration template
│   ├── lat.toml                # Active Stage 2 LAT likelihood & diagnostic configuration
│   └── lat.example.toml        # Stage 2 reference configuration template
├── docs/                       # Sphinx documentation source and Makefile
├── src/fermi_dm_lst/
│   ├── config.py               # Validated TOML config loader, MET/UTC helpers, CLI overrides
│   ├── cli.py                  # Top-level CLI entry point (`fermi-dm-lst`)
│   ├── init/                   # Stage 1: weekly scanning, per-target extract, global ltcube
│   ├── lat/                    # Stage 2: fermipy likelihood, relocalization, extension, SED, TS maps, light curves, photons & plots
│   ├── mwl/                    # Stage 3 (planned): multi-wavelength cross-matching & sky overlays
│   └── lst/                    # Stage 4 (planned): gammapy LST-1 / 4-LST simulations
└── tests/                      # Unit and regression tests
```

## Quick Start

Install in editable mode inside your target conda environment (e.g., `fermi` or `lst_env`) without modifying conda-managed packages:

```bash
pip install --no-build-isolation --no-deps -e .
```

Edit `configs/config.toml` to point `weekly_dir` and `spacecraft_file` to your local *Fermi*-LAT Pass 8 data (or override them via CLI flags such as `--scfile` and `--output-dir`).

Common Stage 1 (`init`) commands:

```bash
fermi-dm-lst init check -c configs/config.toml
fermi-dm-lst init stage-inputs -c configs/config.toml
fermi-dm-lst init extract -c configs/config.toml
fermi-dm-lst init ltcube -c configs/config.toml
fermi-dm-lst init all -c configs/config.toml -j 4
```

Common Stage 2 (`lat`) commands (after Stage 1 completes, edit `configs/lat.toml` if needed):

```bash
fermi-dm-lst lat check -c configs/lat.toml
fermi-dm-lst lat render -c configs/lat.toml --step baseline
fermi-dm-lst lat all -c configs/lat.toml -j 4
fermi-dm-lst lat plot -c configs/lat.toml
```

Run tests and build the Sphinx documentation locally:

```bash
pytest
make -C docs clean html
```
