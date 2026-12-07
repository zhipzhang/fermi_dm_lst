Architecture & Environment Decoupling
=====================================

Package Layout
--------------

``fermi_dm_lst`` uses a standard ``src/`` layout organized into four stage subpackages:

- ``fermi_dm_lst.init``: Data preparation layer (configuration validation, weekly photon staging, per-target extraction, and chunked global all-sky ``ltcube`` generation/merging).
- ``fermi_dm_lst.lat``: *Fermi*-LAT ``fermipy`` full-mission likelihood fitting, joint-PSF relocalization and extension, broadband SEDs, TS maps, and chunked light curves.
- ``fermi_dm_lst.mwl``: Multi-wavelength catalog querying, cross-matching, and sky-map overlays.
- ``fermi_dm_lst.lst``: ``gammapy`` LST-1 / 4-LST observation simulations and sensitivity evaluation.

Dual-Environment Strategy
-------------------------

Because ``fermipy`` / ``fermitools`` (in the ``fermi`` conda environment) and ``gammapy`` (in ``lst_env``) often have conflicting dependency pins, the package follows four decoupling rules:

1. **Zero external core dependencies**: Top-level imports, configuration parsing, manifest I/O, YAML rendering, and CLI modules rely strictly on the Python 3.11+ standard library (``tomllib``, ``argparse``, ``dataclasses``, ``fcntl``).
2. **Lazy scientific imports**: Heavy dependencies such as ``fermitools`` (``GtApp``), ``astropy``, ``numpy``, ``scipy``, ``fermipy`` (``GTAnalysis``), and ``gammapy`` are imported lazily inside the functions that require them.
3. **File-based stage boundaries**: Stage 1 exports ``init/`` FITS + JSON manifests for Stage 2; Stage 2 exports standard JSON, XML, and FITS deliverables (``localization.json``, ``extension.json``, ``roi_fullband/roi_final_00.xml``, ``sed.json``, ``sed.fits``) consumed independently by Stage 3 (``mwl``) and Stage 4 (``lst`` in ``lst_env``).
4. **Non-invasive editable installs**: Install into each conda environment with ``pip install --no-build-isolation --no-deps -e .`` so existing conda scientific stacks remain untouched.

Shared ROI Workspaces & Single Source of Truth
----------------------------------------------

Inside Stage 2 (``fermi_dm_lst.lat``), expensive Fermitools data cubes (``ft1_00.fits``, ``ccube_00.fits``, ``bexpmap_00.fits``, ``srcmap_00.fits``) are separated from lightweight per-step result directories and shared across all steps with identical event selections (controlled by ``[lat].reuse_workspaces = true``):

- **Shared full-band workspace (``roi_fullband/``)**: Built once by ``01_baseline`` (``100 MeV - 1 TeV``, ``evtype = 3``) with ``roi_baseline.{fits,npy,_00.xml}``. ``04_spectrum`` reuses this workspace via ``setup(overwrite=False)`` + ``load_roi("roi_baseline")``, updates only the target morphology/position, refits, and writes the authoritative ``roi_final.{fits,npy,_00.xml}``. ``05_tsmap`` reloads ``roi_final`` directly with zero duplicate cube generation or refitting.
- **Shared joint-PSF workspace (``roi_psf_gt1gev/``)**: Built once by ``02_localize`` (``> 1 GeV``, ``PSF0-3``) with ``roi_localized.{fits,npy,_00..03.xml}``, and reused directly by ``03_extension`` via ``setup(overwrite=False)`` + ``load_roi("roi_localized")``.
- **Authoritative model consumption & explicit external injection**: Steps ``05_tsmap``, ``06_lightcurve``, and ``07_photons`` all consume the complete Step 04 ``roi_final`` model (including fitted ``galdiff``, ``isodiff``, and all background sources—preventing diffuse-freezing bias in ``06_lightcurve``). Every downstream step also accepts explicit external inputs via CLI flags (``--roi-dir``, ``--roi-name``, ``--roi-xml``, ``--free-galdiff``, ``--free-isodiff``, ``--keep-chunks``) or ``lat.toml`` for independent systematic checks.

Exposed ``GTAnalysis`` Design Principle
---------------------------------------

Stage 2 (``fermi_dm_lst.lat``) intentionally avoids hiding ``fermipy`` behind opaque class hierarchies. Instead, it follows the **Exposed ``GTAnalysis`` Design Principle**:

1. **Linear, visible scientific calls**: Every core ``GTAnalysis`` call (``setup(overwrite=True)``, ``optimize()``, ``free_sources()``, ``free_source()``, ``find_sources()``, ``delete_source()``, ``localize()``, ``extension()``, ``set_source_morphology()``, ``curvature()``, ``sed()``, ``bowtie()``, ``tsmap()``, and ``write_roi()``) stays linear and explicitly visible inside its step module (``baseline.py``, ``localize.py``, ``extension.py``, ``spectrum.py``, ``tsmap.py``, ``lightcurve.py``). A physicist can audit the exact statistical assumptions of each step directly from the step file without chasing nested wrappers.
2. **Wrap only generic plumbing**: Shared helpers are limited strictly to infrastructure that is identical across steps and carries no step-specific physics assumptions:

   - ``fermi_dm_lst.lat.render``: pure-stdlib YAML serialization and generic ``fermipy`` config construction.
   - ``fermi_dm_lst.lat.runtime``: ``MINUIT`` / ``NEWMINUIT`` optimizer fallback (``fit_roi``), ROI inspection, saved-spectrum restoration (``apply_saved_spectrum``), SED bin alignment, and JSON sanitization.
   - ``fermi_dm_lst.lat.state``: atomic ``target_state.json`` persistence and step cache checks.
   - ``fermi_dm_lst.lat.steps._common``: Stage 1 manifest loading and step failure recording.
   - ``fermi_dm_lst.init.fermitools.isolated_pfiles_env``: per-invocation temporary ``PFILES`` isolation.

3. **Full descriptive physical names**: Configuration parameters and dataclass fields use explicit physical names with units (e.g., ``energy_min_mev``, ``free_norm_radius_deg``, ``ts_ext_threshold``, ``max_kernel_radius_deg``, ``systematic_error``) rather than cryptic abbreviations.
4. **Zero external top-level imports**: All ``fermi_dm_lst.lat`` modules can be imported, validated, and unit-tested using pure Python 3.11+ stdlib without ``fermipy`` or ``fermitools`` installed in the active environment.
