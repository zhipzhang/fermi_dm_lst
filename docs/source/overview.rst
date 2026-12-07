Scientific Overview & Roadmap
=============================

Research Goal
-------------

Screen and deeply reanalyze unidentified high-Galactic-latitude *Fermi*-LAT :math:`\gamma`-ray sources (4FGL-DR4 / 16-year catalog FL16Y) as Galactic dark matter (DM) subhalo candidates, and evaluate their suitability for **LST-1 / 4-LST (La Palma, CTAO-North)** observation proposals.

Key Preliminary Findings
------------------------

1. **Energy window**: The LST energy threshold is around ``20-30 GeV``; only hard-spectrum candidates extending past ``30-100 GeV`` (corresponding to heavier DM masses, :math:`m_\chi \gtrsim 150\text{--}200\ \mathrm{GeV}`) are well suited for LST follow-up.
2. **Centroid drift and X-ray blind spots**: Several northern candidates classified as multi-wavelength clean in prior catalogs have zero Swift-XRT exposure and lie outside the public eRASS1 footprint. Moreover, centroid shifts between 4FGL (14 yr) and FL16Y (16 yr) move some positions closer to nearby radio/X-ray counterparts. An independent 18-year Pass 8 ``fermipy`` reanalysis combined with high-energy single-photon relocalization is therefore required.

Initial 5 Targets
-----------------

.. list-table:: Initial 5 research targets (defined in ``configs/config.toml``)
   :header-rows: 1
   :widths: 22 18 12 48

   * - FL16Y / 4FGL Name
     - RA / Dec (deg)
     - :math:`\theta_{z,\min}`
     - Role & Key Scientific Question
   * - ``FL16Y J2219.3+3227`` (``4FGL J2219.4+3229``)
     - 334.8363, +32.4651
     - 3.7°
     - Primary clean target (100% blank across 15 MWL catalogs + SIMBAD); test whether the ``>30 GeV`` emission strengthens over 18 years.
   * - ``FL16Y J1105.5-0626`` (``4FGL J1105.3-0626``)
     - 166.3809, -6.4386
     - 35.2°
     - Primary high-energy DM target; test whether ``>10 GeV`` photons associate with the central ``9Y-MST`` source (``0.84'``) or the SE ``VLASS+eRASS1`` counterpart (``2.44'``).
   * - ``FL16Y J1655.6+0316`` (``4FGL J1655.6+0317``)
     - 253.9142, +3.2824
     - 25.5°
     - Steady high-significance backup; test whether high-energy localization stays clear of the southern ``2.39'`` extended radio AGN and inspect 2020-21 variability.
   * - ``FL16Y J2124.1+1532`` (``4FGL J2124.2+1531``)
     - 321.0349, +15.5357
     - 13.2°
     - CZ25 3.1 TeV reference source; test whether ``>10/>100 GeV`` photons shift toward the ``3.53'`` ``2RXS/VLASS`` HBL candidate or remain significantly offset.
   * - ``FL16Y J1547.1-0441`` (``4FGL J1547.0-0442``)
     - 236.7862, -4.6979
     - 33.5°
     - Flaring blazar control (2022 ``6.8σ`` flare); split flaring vs. quiescent localization and SED to test lock-on to the ``2.08'`` ``19 mJy`` compact radio source.

Phased Development Plan
-----------------------

- **Stage 0**: Repository initialization, Python package layout, TOML configuration template, and Sphinx documentation scaffold.
- **Stage 1 (`init`, Implemented)**: Scan weekly Pass 8 photon files and stage inputs (deduplicating symlink paths, rejecting time overlaps, and warning on interior mission gaps), run parallel per-target extraction and global GTI selection (``gtselect`` / ``gtmktime`` with ``roicut=no``), build chunked global all-sky livetime cubes and merge them (``gtltcube`` / ``gtltsum``), and maintain incremental manifests (``extract_manifest.json`` and ``ltcube_manifest.json``). Content-aware fingerprints (file size, nanosecond mtime, and ordered weekly digest) automatically invalidate stale caches when inputs or parameters change for the same time window, while forward ``tmax`` extensions safely reuse completed full-window historical chunks and rebuild only the trailing partial chunk, new chunks, and merged ``ltcube_full.fits``. Non-blocking POSIX ``flock`` locks (``.extract.lock`` / ``.ltcube.lock``) guard against concurrent writes. See :doc:`stage1_init`.
- **Stage 2 (`lat`, Implemented)**: Full-mission ``fermipy`` ``GTAnalysis`` likelihood analysis driven by ``configs/lat.toml``, persistent per-target ``target_state.json`` checkpoints, and the ``fermi-dm-lst lat`` CLI (``check``, ``render``, individual step subcommands, ``plot``, and ``all``): Step 01 (``01_baseline``) broadband ROI fit and uncataloged background source discovery (``find_sources`` with a ``0.5°`` target exclusion radius); Step 02 (``02_localize``) joint ``PSF0-3`` relocalization above ``1 GeV`` with optional ``> 10 GeV`` comparison; Step 03 (``03_extension``) joint ``PSF0-3`` ``RadialGaussian`` / ``RadialDisk`` extension tests (``TS_ext >= 16.0``); Step 04 (``04_spectrum``) authoritative ``100 MeV - 1 TeV`` fit, curvature tests, ``bowtie``, SED, and ``roi_final.xml`` export; Step 05 (``05_tsmap``) residual and multi-index target-excluded TS maps; Step 06 (``06_lightcurve``) semi-annual light curves reusing Stage 1 ``ltcube_cXXX.fits`` chunks with 2FGL ``TS_var`` and ``chi2_var`` variability indices; Step 07 (``07_photons``) ``gtdiffrsp`` + ``gtsrcprob`` high-energy photon association probabilities, JSON/CSV photon tables, and zoomed ``gtbin`` ``CMAP`` counts maps; and read-only diagnostic plotting (``plotting.py``) producing five summary PNG figures under ``plots/``. See :doc:`stage2_lat`.
- **Stage 3 (`mwl`, Planned)**: Automated multi-wavelength catalog cross-matching (VizieR / SIMBAD) and sky-map overlays combining relocalized error ellipses with high-energy photon positions.
- **Stage 4 (`lst`, Planned)**: 20-50 h LST-1 / 4-LST (prod5 IRF) observation simulations with ``gammapy`` and La Palma visibility assessment.
