Architecture & Environment Decoupling
=====================================

Package Layout
--------------

``fermi_dm_lst`` uses a standard ``src/`` layout organized into four stage subpackages:

- ``fermi_dm_lst.init``: Data preparation layer (configuration validation, weekly photon staging, per-target extraction, and chunked global all-sky ``ltcube`` generation/merging).
- ``fermi_dm_lst.lat``: *Fermi*-LAT ``fermipy`` full-mission likelihood fitting, high-energy diagnostics, variability, and spatial extension tests.
- ``fermi_dm_lst.mwl``: Multi-wavelength catalog querying, cross-matching, and sky-map overlays.
- ``fermi_dm_lst.lst``: ``gammapy`` LST-1 / 4-LST observation simulations and sensitivity evaluation.

Dual-Environment Strategy
-------------------------

Because ``fermipy`` / ``fermitools`` (in the ``fermi`` conda environment) and ``gammapy`` (in ``lst_env``) often have conflicting dependency pins, the package follows four decoupling rules:

1. **Zero external core dependencies**: Top-level imports, configuration parsing, manifest I/O, and CLI modules rely strictly on the Python 3.11+ standard library (``tomllib``, ``argparse``, ``dataclasses``, ``fcntl``).
2. **Lazy scientific imports**: Heavy dependencies such as ``fermitools`` (``GtApp``), ``astropy``, ``fermipy``, and ``gammapy`` are imported lazily inside the functions that require them.
3. **File-based stage boundaries**: Stage 2 (``lat``) exports standard JSON and FITS deliverables (SEDs, model parameters, uncertainties), which Stage 4 (``lst``) consumes independently in ``lst_env``.
4. **Non-invasive editable installs**: Install into each conda environment with ``pip install --no-build-isolation --no-deps -e .`` so existing conda scientific stacks remain untouched.
