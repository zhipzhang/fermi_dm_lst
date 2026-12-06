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
3. **File-based stage boundaries**: Stage 1 exports ``init/`` FITS + JSON manifests for Stage 2; Stage 2 exports standard JSON, XML, and FITS deliverables (``localization.json``, ``extension.json``, ``roi_final.xml``, ``sed.json``, ``sed.fits``) consumed independently by Stage 3 (``mwl``) and Stage 4 (``lst`` in ``lst_env``).
4. **Non-invasive editable installs**: Install into each conda environment with ``pip install --no-build-isolation --no-deps -e .`` so existing conda scientific stacks remain untouched.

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
