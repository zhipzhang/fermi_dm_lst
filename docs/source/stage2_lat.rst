Stage 2 (``lat``): *Fermi*-LAT Likelihood Analysis & Diagnostics
================================================================

Stage 2 (``fermi_dm_lst.lat``) performs full-mission Pass 8 binned likelihood modeling, joint-PSF relocalization and spatial extension testing, broadband spectral characterization, TS mapping, chunked multi-band light curves, high-energy photon association analysis, and read-only diagnostic plotting using ``fermipy`` (``GTAnalysis``) and Fermitools.

Every Stage 2 run is executed via the ``fermi-dm-lst lat`` CLI subcommands:

.. code-block:: bash

   fermi-dm-lst lat check      -c configs/lat.toml
   fermi-dm-lst lat render     -c configs/lat.toml --step baseline [--allow-placeholders]
   fermi-dm-lst lat baseline   -c configs/lat.toml
   fermi-dm-lst lat localize   -c configs/lat.toml
   fermi-dm-lst lat extension  -c configs/lat.toml [--roi-dir PATH] [--roi-name roi_localized]
   fermi-dm-lst lat spectrum   -c configs/lat.toml [--roi-dir PATH] [--roi-name roi_baseline]
   fermi-dm-lst lat tsmap      -c configs/lat.toml [--roi-dir PATH] [--roi-name roi_final] [--roi-xml PATH]
   fermi-dm-lst lat lightcurve -c configs/lat.toml [--roi-xml PATH] [--free-galdiff] [--free-isodiff] [--keep-chunks]
   fermi-dm-lst lat photons    -c configs/lat.toml [--roi-xml PATH]
   fermi-dm-lst lat plot       -c configs/lat.toml
   fermi-dm-lst lat all        -c configs/lat.toml [--skip-plots]

Common CLI flags across all subcommands are ``-t`` / ``--target`` (repeatable or comma-separated target IDs; defaults to all enabled targets), ``--force`` (bypass step caches), ``-j`` / ``--workers`` (override ``[lat].n_workers``), ``--output-dir`` (override base ``[paths].output_dir``), and ``--no-reuse-workspaces`` (disable shared workspace reuse). Downstream steps also accept explicit external model inputs: ``--roi-dir`` / ``--roi-name`` (on ``extension``, ``spectrum``, ``tsmap``), ``--roi-xml`` (on ``tsmap``, ``lightcurve``, ``photons``), and ``--free-galdiff`` / ``--free-isodiff`` / ``--keep-chunks`` (on ``lightcurve``). ``render`` accepts ``--step`` (``baseline``, ``localize``, ``extension``, ``spectrum``, ``tsmap``), ``--stdout``, and ``--allow-placeholders``; ``all`` accepts ``--skip-plots`` to skip figure generation after Step 07.

Pipeline Overview, Directory Layout & State Flow
------------------------------------------------

Shared Workspace Layout
^^^^^^^^^^^^^^^^^^^^^^^

Each target separates **shared Fermitools ROI workspaces** (expensive counts/exposure/source maps computed once per distinct event selection) from **lightweight per-step deliverable directories** under ``<output_dir>/lat/<target_id>/``:

.. code-block:: text

   <output_dir>/lat/<target_id>/
   ├── target_state.json                  # Persistent state + shared workspace pointers
   ├── roi_fullband/                      # Shared 100 MeV - 1 TeV (evtype=3) workspace (Steps 01 -> 04 -> 05)
   │   ├── config.yaml
   │   ├── ft1_00.fits, ccube_00.fits, bexpmap_00.fits, srcmap_00.fits
   │   ├── roi_baseline.{fits,npy,_00.xml}# Written by Step 01 (baseline + find_sources)
   │   └── roi_final.{fits,npy,_00.xml}   # Written by Step 04 -> authoritative ROI model for Steps 05, 06, 07
   ├── roi_psf_gt1gev/                    # Shared >1 GeV PSF0-3 workspace (Steps 02 -> 03)
   │   └── roi_localized.{fits,npy,_00..03.xml}
   ├── roi_psf_gt10gev/                   # Optional >10 GeV PSF0-3 check workspace (Step 02)
   ├── 01_baseline/                       # baseline.json, new_sources.json
   ├── 02_localize/                       # localization.json
   ├── 03_extension/                      # extension.json, gt1gev/ext_*.{fits,npy}
   ├── 04_spectrum/                       # spectrum.json, sed.{json,fits,npy}, model_comparison.json
   ├── 05_tsmap/                          # tsmap.json, residual_*_tsmap.{fits,npy}, target_*_tsmap.{fits,npy}
   ├── 06_lightcurve/                     # lightcurve_summary.json, band_<tag>/lightcurve.{json,csv}
   ├── 07_photons/                        # photons_summary.json, high_energy_photons.{json,csv}, cmap_*.fits
   └── plots/                             # Read-only diagnostic PNGs + plots_summary.json

Scientific Loop
^^^^^^^^^^^^^^^

Stage 2 decomposes the *Fermi*-LAT analysis of each target into seven sequential, checkpointed steps:

1. **``01_baseline`` — Build shared ``roi_fullband/`` & discover uncataloged field sources**:
   Runs ``setup(overwrite=True)`` once in ``roi_fullband/`` over ``100 MeV - 1 TeV`` around the catalog position, runs ``gta.find_sources`` (``> 5σ``) while protecting a ``0.5°`` guard zone around the target, and writes ``roi_baseline.{fits,npy,_00.xml}``.
2. **``02_localize`` & ``03_extension`` — Shared joint-PSF geometry refinement (``roi_psf_gt1gev/``)**:
   ``02_localize`` builds the 4-component ``PSF0-3`` (``evtype = [4, 8, 16, 32]``) workspace above ``1 GeV``, relocalizes the target (plus optional ``> 10 GeV`` check in ``roi_psf_gt10gev/``), and writes ``roi_localized.{fits,npy,_00..03.xml}``. ``03_extension`` directly reuses ``roi_psf_gt1gev/`` via ``setup(overwrite=False)`` + ``load_roi("roi_localized")`` to profile ``RadialGaussian`` and ``RadialDisk`` without rebuilding PSF cubes.
3. **``04_spectrum`` — Authoritative broadband ROI model & SED (reusing ``roi_fullband/``)**:
   Reloads ``roi_fullband/roi_baseline`` via ``setup(overwrite=False)`` + ``load_roi("roi_baseline")``, updates only the target's refined position/morphology (recomputing a single source map HDU), performs the global fit + curvature test + binned SED, and writes the authoritative ``roi_fullband/roi_final.{fits,npy,_00.xml}``.
4. **``05_tsmap``, ``06_lightcurve``, & ``07_photons`` — Diagnostics consuming ``roi_final``**:
   - ``05_tsmap`` reloads ``roi_fullband/roi_final`` directly (zero redundant cube building or refitting) and writes residual and target-excluded TS maps into ``05_tsmap/``;
   - ``06_lightcurve`` builds each semi-annual chunk matched to Stage 1 ``ltcube_cXXX.fits`` and calls ``gta.load_xml(roi_final)`` so ``galdiff``, ``isodiff``, and all background sources remain fixed at their full-mission Step 04 best-fit values (never reset to catalog default ``1.0``), optionally pruning bulky per-chunk FITS cubes once ``chunk_result.json`` succeeds;
   - ``07_photons`` feeds ``roi_final_00.xml`` directly into ``gtdiffrsp`` / ``gtsrcprob`` to export high-energy photon tables and zoomed ``gtbin`` ``CMAP`` images.

How ``target_state.json`` & Shared Workspaces Connect Steps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each target maintains ``<output_dir>/lat/<target_id>/target_state.json`` (``TargetState``, ``schema_version = 1``) protected by a per-target exclusive POSIX ``flock`` (``.lat.lock``):

- **Shared workspace registry (``state.workspaces``)**:
  Records the exact directory, event selection (``evclass``, ``evtype``/``psf_evtypes``, ``energy_min_mev``, ``energy_max_mev``, ``pixel_size_deg``), and saved ROI artifact paths (``roi_baseline``, ``roi_localized``, ``roi_final``) for ``workspaces["fullband"]`` and ``workspaces["psf_primary"]``. Downstream steps verify selection compatibility before reusing a workspace (or accept explicit external overrides via ``--roi-dir`` / ``--roi-name`` / ``--roi-xml``). Setting ``[lat].reuse_workspaces = false`` (or ``--no-reuse-workspaces``) restores isolated per-step directories for debugging.
- **How ``active_position`` and ``active_morphology`` evolve**:

  - ``02_localize`` writes ``state.localization``. ``TargetState.active_position()`` adopts the ``02_localize`` primary centroid **only** when both ``fit_success`` and ``fit_inbounds`` are ``True``; otherwise it falls back to ``initial_position``.
  - ``03_extension`` calls ``state.active_position(include_extension=False)`` so a previous extension fit never feeds back into a re-run of ``03_extension``. It writes ``state.morphology`` (setting ``is_extended = True`` only when ``ts_ext >= ts_ext_threshold`` and ``ext > 0``).
  - ``04_spectrum``, ``05_tsmap``, ``06_lightcurve``, and ``07_photons`` call ``state.active_position(include_extension=True)`` and ``state.active_morphology()``.
- **Authoritative model handoff (``roi_final``)**:
  ``04_spectrum`` writes ``roi_fullband/roi_final.{fits,npy,_00.xml}`` and records its paths in both ``state.spectrum`` and ``state.workspaces["fullband"]``. Steps ``05_tsmap``, ``06_lightcurve``, and ``07_photons`` all resolve this single authoritative model by default (and allow overriding via ``--roi-xml`` or ``input_roi_xml``).

Part 1 — Configuration Reference (``configs/lat.toml``)
-------------------------------------------------------

``configs/lat.toml`` (templated by ``configs/lat.example.toml``) is parsed by :func:`~fermi_dm_lst.lat.config.load_lat_config` and validated jointly against the Stage 1 configuration referenced by ``[project].base_config``.

Validation Invariants
^^^^^^^^^^^^^^^^^^^^^

Before running any step, :meth:`~fermi_dm_lst.lat.config.LatWorkflowConfig.validate` enforces four physical consistency checks against Stage 1:

1. **Event class tightening**: Each step's ``evclass`` must map to a valid Pass 8 IRF (``128 -> P8R3_SOURCE_V3``, ``256 -> P8R3_CLEAN_V3``, ``512 -> P8R3_ULTRACLEAN_V3``, ``1024 -> P8R3_ULTRACLEANVETO_V3``, ``2048 -> P8R3_SOURCEVETO_V3``) and satisfy ``step.evclass >= base.fermi.evclass``.
2. **Pass 8 bitmask compatibility**: Pass 8 ``evtype`` bits follow a 32-bit-style orthogonal family layout: conversion (``1 | 2``), PSF (``4 | 8 | 16 | 32``), and EDISP (``64 | 128 | 256 | 512``). When Stage 1 restricts a family (e.g., ``evtype = 3`` restricts conversion to ``FRONT+BACK`` while leaving PSF bits open), Stage 2 ``evtype`` and ``psf_evtypes`` must remain a subset of the allowed Stage 1 bits.
3. **Energy bounds & bin-grid alignment**: All step energy windows must lie within the Stage 1 target ``[emin_mev, emax_mev]``, produce at least one ``fermipy`` energy bin, and ensure ``lat.spectrum.sed_bins_per_decade`` cleanly divides ``lat.energy_bins_per_decade`` and the total analysis bin count.
4. **ROI cone containment**: For every target and step pixel scale, the square grid half-diagonal plus ``fermipy``'s ``0.5°`` internal margin (``(sqrt(2)/2) * (round(roi_width / pixel_size) * pixel_size) + 0.5``) must not exceed the Stage 1 extraction cone ``rad_deg``.

``[project]`` & ``[lat]`` — Global Workflow & Diffuse Defaults
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[project]`` and ``[lat]`` common parameters (``LatCommonConfig``)
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``project.base_config``
     - ``"config.toml"``
     - Path (relative to ``lat.toml`` or absolute) to the Stage 1 configuration supplying paths, targets, time bounds, and base ``[fermi]`` cuts.
   * - ``catalog``
     - ``"FL16Y"``
     - Reference *Fermi*-LAT catalog passed to ``fermipy`` (``"FL16Y"`` or ``"4FGL"``). Maps each target via ``fl16y_name`` or ``fgl4_name``. Use ``"FL16Y"`` (16-year preliminary catalog) to reduce unmodeled nearby field residuals relative to 4FGL-DR4 (14-year); switch to ``"4FGL"`` for 14-year catalog cross-checks.
   * - ``galdiff``
     - ``"auto"``
     - Galactic interstellar emission model FITS path. ``"auto"`` resolves ``gll_iem_v07.fits`` from ``FERMI_DIFFUSE_DIR``, ``FERMI_DIR/refdata/fermi/galdiffuse``, or ``CONDA_PREFIX/share/fermitools/refdata/fermi/galdiffuse``.
   * - ``isodiff_dir``
     - ``"auto"``
     - Directory containing isotropic diffuse templates (``iso_<IRFS>_v1.txt`` and ``iso_<IRFS>_PSF{0..3}_v1.txt``). ``"auto"`` searches the standard Fermitools diffuse directories above.
   * - ``extdir``
     - ``"auto"``
     - Extended-source template archive directory; ``"auto"`` delegates to ``fermipy``'s bundled templates.
   * - ``edisp``
     - ``true``
     - Enable energy dispersion correction in ``gtlike`` (essential for steep/curved spectra near ``100 MeV``).
   * - ``edisp_bins``
     - ``-1``
     - Number of extra energy dispersion padding bins (``-1`` uses ``fermipy`` automatic padding; ``-2``/``-3`` if probing narrow line features near boundaries).
   * - ``edisp_disable``
     - ``["isodiff"]``
     - Components exempt from energy dispersion (standard FSSC/``fermipy`` setting because ``isodiff`` is already empirically derived in reconstructed energy).
   * - ``roi_width_deg``
     - ``"inherit"``
     - Square ROI side length in degrees. ``"inherit"`` uses the Stage 1 per-target or ``[extract].roi_width_deg`` (``10.0°``).
   * - ``pixel_size_deg``
     - ``0.1``
     - Default spatial pixel size in degrees for broadband steps (``01_baseline``, ``04_spectrum``, ``05_tsmap``).
   * - ``energy_bins_per_decade``
     - ``8``
     - Logarithmic energy binning density for ``fermipy`` counts cubes (``8`` bins/decade balances spectral resolution and per-bin statistics).
   * - ``coordsys`` / ``proj``
     - ``"CEL"`` / ``"AIT"``
     - Celestial coordinate system and Aitoff projection for ``fermipy`` WCS maps (optional dataclass defaults; overridable in ``[lat]``).
   * - ``src_roiwidth_deg``
     - ``15.0``
     - Source-inclusion box width (deg) used by ``fermipy`` to include catalog sources outside the ``10°`` counts ROI whose PSF wings leak inward.
   * - ``optimizer``
     - ``"MINUIT"``
     - Primary ``gtlike`` optimizer (``fit_roi`` automatically falls back once between ``MINUIT`` and ``NEWMINUIT`` on failure).
   * - ``min_fit_quality``
     - ``2``
     - Minimum Minuit covariance matrix quality (``2`` = full/accurate Hesse matrix, ``3`` = accurate without forced posdef fix).
   * - ``retries`` / ``verbosity`` / ``chatter``
     - ``3`` / ``3`` / ``2``
     - ``fermipy`` optimizer retries, Python logging verbosity, and Fermitools chatter level.
   * - ``n_workers``
     - ``4``
     - Worker pool size for Step 06 chunked light curves.
   * - ``overwrite`` / ``make_plots``
     - ``false`` / ``true``
     - Global step cache bypass flag and plotting preference.
   * - ``reuse_workspaces``
     - ``true``
     - Share Fermitools data cubes across compatible steps (``roi_fullband/`` for ``01 -> 04 -> 05``; ``roi_psf_gt1gev/`` for ``02 -> 03``). Override via ``--no-reuse-workspaces``.
   * - ``skip_gtmktime``
     - ``false``
     - Emit ``selection.filter: null`` in ``fermipy`` configs to skip redundant per-component ``gtmktime`` passes when Stage 1 ``ev_gti.fits`` already applies the exact GTI filter (saves substantial runtime in ``06_lightcurve``).
   * - ``extra_fermipy``
     - ``{}``
     - Optional free-form mapping recursively merged onto generated ``fermipy`` ``config.yaml`` dictionaries.

``[lat.baseline]`` — Full-Band ROI Fit & Source Discovery
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.baseline]`` parameters
   :header-rows: 1
   :widths: 28 14 58

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``energy_min_mev`` / ``energy_max_mev``
     - ``100.0`` / ``1000000.0``
     - Broadband energy range (MeV) capturing full photon statistics for background source modeling.
   * - ``evclass`` / ``evtype``
     - ``128`` / ``3``
     - ``SOURCE`` class, ``FRONT+BACK`` events.
   * - ``free_norm_radius_deg`` / ``free_norm_min_ts``
     - ``5.0`` / ``9.0``
     - Free normalizations of catalog sources within ``5.0°`` having ``TS >= 9.0`` (:math:`3\sigma`).
   * - ``free_shape_radius_deg`` / ``free_shape_min_ts``
     - ``5.0`` / ``25.0``
     - Free full spectral shape of bright sources within ``5.0°`` having ``TS >= 25.0`` (:math:`5\sigma`).
   * - ``free_galdiff_norm`` / ``free_galdiff_index`` / ``free_isodiff_norm``
     - ``true`` / ``false`` / ``true``
     - Free diffuse normalizations; keep Galactic diffuse spectral tilt fixed at high Galactic latitudes to avoid degeneracy with faint sources.
   * - ``find_new_sources``
     - ``true``
     - Run ``gta.find_sources`` to add uncataloged background sources missing from FL16Y/4FGL.
   * - ``new_source_sqrt_ts_threshold``
     - ``5.0``
     - Detection threshold (:math:`\sqrt{\mathrm{TS}} \ge 5.0`, i.e., ``TS >= 25``) for new background candidates.
   * - ``new_source_min_separation_deg``
     - ``0.5``
     - Minimum angular separation between distinct ``find_sources`` peaks.
   * - ``new_source_max_iter``
     - ``5``
     - Maximum iterative passes of ``gta.find_sources`` (optional dataclass default ``5``).
   * - ``exclude_target_radius_deg``
     - ``0.5``
     - Guard radius around the target: any ``find_sources`` candidate within ``0.5°`` is deleted rather than absorbed into ``added_sources`` so real target emission (e.g., high-energy offset or extension) is never split into a fake neighbor.

``[lat.localize]`` — Joint-PSF Target Relocalization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.localize]`` parameters
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``evclass`` / ``psf_evtypes``
     - ``128`` / ``[4, 8, 16, 32]``
     - Joint 4-component likelihood over ``PSF0`` (``4``), ``PSF1`` (``8``), ``PSF2`` (``16``), and ``PSF3`` (``32``) quartiles, weighting sharpest-PSF photons properly instead of diluting them into an averaged PSF.
   * - ``primary_energy_min_mev`` / ``_max_mev`` / ``_pixel_size_deg``
     - ``1000.0`` / ``1000000.0`` / ``0.05``
     - Primary ``> 1 GeV`` relocalization window and fine ``0.05°`` pixel scale; cutting below ``1 GeV`` removes broad low-energy PSF tails and Galactic diffuse confusion.
   * - ``compare_high_energy`` / ``high_energy_min_mev`` / ``_max_mev`` / ``_pixel_size_deg``
     - ``true`` / ``10000.0`` / ``1000000.0`` / ``0.025``
     - Independent ``> 10 GeV`` localization at ``0.025°/pix`` to test centroid migration toward nearby radio/X-ray counterparts (e.g., ``FL16Y J1105.5-0626``, ``FL16Y J2124.1+1532``).
   * - ``search_radius_deg`` / ``grid_steps``
     - ``0.5`` / ``7``
     - Coarse scan half-width (``dtheta_max``) and ``7 x 7`` grid resolution passed to ``gta.localize`` before local parabolic minimization. Increase ``search_radius_deg`` if a source shifted further than ``0.5°``.
   * - ``free_neighbor_radius_deg`` / ``free_neighbor_min_ts`` / ``free_background``
     - ``3.0`` / ``9.0`` / ``false``
     - Neighbors within ``3.0°`` (``TS >= 9.0``) have normalizations freed during the pre-fit, while ``free_background = false`` keeps background fixed during the 2D position scan for stability.

``[lat.extension]`` — Joint-PSF Spatial Extension
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.extension]`` parameters
   :header-rows: 1
   :widths: 28 24 48

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``evclass`` / ``psf_evtypes``
     - ``128`` / ``[4, 8, 16, 32]``
     - Same joint ``PSF0-3`` 4-component likelihood as Step 02 to maximize angular resolution on sub-degree DM subhalo profiles.
   * - ``energy_min_mev`` / ``energy_max_mev`` / ``pixel_size_deg``
     - ``1000.0`` / ``1000000.0`` / ``0.05``
     - Primary ``> 1 GeV`` extension band and ``0.05°`` grid matching ``02_localize``.
   * - ``free_neighbor_radius_deg`` / ``free_neighbor_min_ts``
     - ``3.0`` / ``9.0``
     - Nearby neighbor normalization freeing for the extension pre-fit.
   * - ``spatial_models``
     - ``["RadialGaussian", "RadialDisk"]``
     - Extended templates tested independently against ``PointSource`` (``R_68`` / disk radius).
   * - ``width_min_deg`` / ``width_max_deg`` / ``width_nsteps``
     - ``0.01`` / ``1.0`` / ``21``
     - Logarithmic width profile scan grid from ``0.01°`` to ``1.0°`` in 21 steps.
   * - ``fit_position`` / ``free_background``
     - ``false`` / ``false``
     - Keep centroid fixed at the Step 02 position and background fixed during width profiling (set ``fit_position = true`` only when testing whether an extended halo has a shifted center).
   * - ``ts_ext_threshold``
     - ``16.0``
     - Standard *Fermi*-LAT detection gate (:math:`\mathrm{TS}_{\mathrm{ext}} \ge 16`, :math:`\sim 4\sigma`) required to promote a target from ``PointSource`` to an extended morphology in ``target_state.json``.
   * - ``run_full_band_check``
     - ``false``
     - Optional diagnostic repeat of the extension test over the full ``100 MeV - 1 TeV`` band.
   * - ``input_roi_dir`` / ``input_roi_name``
     - ``None`` / ``"roi_localized"``
     - Optional explicit shared PSF workspace directory and saved ROI stem loaded via ``gta.load_roi()`` (overridable via ``--roi-dir`` / ``--roi-name``; defaults to ``roi_psf_gt1gev/roi_localized`` when ``reuse_workspaces = true``).

``[lat.spectrum]`` — Broadband Spectrum, Curvature & SED
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.spectrum]`` parameters
   :header-rows: 1
   :widths: 28 18 54

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``energy_min_mev`` / ``energy_max_mev`` / ``evclass`` / ``evtype``
     - ``100.0`` / ``1000000.0`` / ``128`` / ``3``
     - Full broadband ``SOURCE`` + ``FRONT+BACK`` fit matching Stage 1 extraction.
   * - ``free_norm_radius_deg`` / ``free_norm_min_ts`` / ``free_shape_radius_deg`` / ``free_shape_min_ts``
     - ``5.0`` / ``9.0`` / ``5.0`` / ``25.0``
     - Freeing hierarchy for surrounding sources during the authoritative global spectral fit.
   * - ``run_curvature_test`` / ``curvature_index2`` / ``curvature_free_index2``
     - ``true`` / ``0.6667`` / ``false``
     - Run ``gta.curvature`` comparing ``PowerLaw`` against ``LogParabola`` and ``PLSuperExpCutoff`` (with fixed exponential cutoff index ``b = 0.6667`` unless ``curvature_free_index2 = true``) to flag DM-like spectral curvature vs. power-law blazars.
   * - ``sed_bins_per_decade`` / ``sed_loge_bins``
     - ``2`` / ``None``
     - ``2`` SED bins/decade (8 bins over ``100 MeV - 1 TeV``), cleanly dividing ``lat.energy_bins_per_decade = 8`` (stride 4). Optional ``sed_loge_bins`` accepts custom ``log10(E/MeV)`` edges snapped within ``1e-4`` to ``gta.log_energies``.
   * - ``sed_bin_index`` / ``sed_use_local_index`` / ``sed_ul_ts_threshold``
     - ``2.0`` / ``true`` / ``4.0``
     - Local power-law spectral slope inside each SED bin (inherited from the global model when ``sed_use_local_index = true``), and ``TS < 4.0`` (:math:`2\sigma`) threshold for reporting 95% upper limits in ``sed.json`` / ``sed.fits``.
   * - ``input_roi_dir`` / ``input_roi_name``
     - ``None`` / ``"roi_baseline"``
     - Optional explicit full-band workspace directory and saved ROI stem loaded via ``gta.load_roi()`` (overridable via ``--roi-dir`` / ``--roi-name``; defaults to ``roi_fullband/roi_baseline`` when ``reuse_workspaces = true``).

``[lat.tsmap]`` — Residual & Target-Excluded TS Maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.tsmap]`` parameters
   :header-rows: 1
   :widths: 28 24 48

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``energy_min_mev`` / ``energy_max_mev`` / ``evclass`` / ``evtype``
     - ``100.0`` / ``1000000.0`` / ``128`` / ``3``
     - Broadband configuration matching Step 04.
   * - ``residual_index``
     - ``2.0``
     - Test point-source photon index for the full-ROI residual TS map (with all sources included).
   * - ``target_indices``
     - ``[1.6, 1.8, 2.0, 2.2, 2.4]``
     - Fixed test spectral indices evaluated with the target excluded (``exclude=[source_name]``) to visualize spatial significance across hard (``1.6``) and soft (``2.4``) hypotheses.
   * - ``max_kernel_radius_deg``
     - ``3.0``
     - Maximum PSF convolution radius (deg) used by ``gta.tsmap`` for fast spatial likelihood evaluation.
   * - ``input_roi_dir`` / ``input_roi_name`` / ``input_roi_xml``
     - ``None`` / ``"roi_final"`` / ``None``
     - Optional explicit shared workspace directory, saved ROI stem, or Fermitools XML override (overridable via ``--roi-dir`` / ``--roi-name`` / ``--roi-xml``; defaults to reloading ``roi_fullband/roi_final`` directly with zero refitting).

``[lat.lightcurve]`` — Semi-Annual Light Curves & Variability
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.lightcurve]`` parameters
   :header-rows: 1
   :widths: 28 22 50

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``energy_min_mev_list`` / ``energy_max_mev``
     - ``[100.0, 1000.0, 10000.0]`` / ``1000000.0``
     - Energy thresholds producing three light-curve bands (``band_100mev``, ``band_1gev``, ``band_10gev``) up to ``1 TeV``, isolating high-energy flaring vs. steady DM behavior.
   * - ``evclass`` / ``evtype`` / ``pixel_size_deg`` / ``energy_bins_per_decade``
     - ``128`` / ``3`` / ``0.1`` / ``8``
     - Counts-cube settings per time chunk.
   * - ``free_neighbor_radius_deg`` / ``free_neighbor_min_ts``
     - ``3.0`` / ``25.0``
     - Only bright nearby neighbors (``TS >= 25.0`` within ``3.0°``) have normalizations freed inside short 6-month chunks.
   * - ``free_galdiff_norm`` / ``free_isodiff_norm``
     - ``false`` / ``false``
     - Keep Galactic and isotropic diffuse backgrounds frozen at their loaded Step 04 ``roi_final`` best-fit values by default (set ``true`` or pass ``--free-galdiff`` / ``--free-isodiff`` to refit per bin).
   * - ``ul_ts_threshold`` / ``ul_confidence``
     - ``9.0`` / ``0.95``
     - Per-bin upper-limit threshold (``TS < 9.0``, :math:`3\sigma`) and profile-likelihood confidence level (``0.95``).
   * - ``systematic_error``
     - ``0.02``
     - Fractional systematic effective-area uncertainty (:math:`f_{\text{sys}} = 2\%`) folded into both ``TS_var`` and ``chi2_var`` following 2FGL.
   * - ``cleanup_chunks`` / ``input_roi_xml``
     - ``true`` / ``None``
     - Remove bulky per-chunk FITS cubes/srcmaps once ``chunk_result.json`` succeeds (retain with ``--keep-chunks``); ``input_roi_xml`` (or ``--roi-xml``) overrides the Step 04 ``roi_final_00.xml`` loaded into every time bin via ``gta.load_xml()``.

``[lat.photons]`` — High-Energy Photon Probabilities & Counts Maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[lat.photons]`` parameters
   :header-rows: 1
   :widths: 28 22 50

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``srcprob_energy_min_mev`` / ``_max_mev`` / ``srcprob_radius_deg``
     - ``1000.0`` / ``1000000.0`` / ``3.0``
     - Energy window and radius around the active position passed to ``gtselect`` / ``gtdiffrsp`` / ``gtsrcprob`` to compute photon association probabilities :math:`P_{\mathrm{src}}`. Must lie within ``[lat.spectrum]``.
   * - ``table_energy_min_mev`` / ``table_max_angsep_deg`` / ``table_min_prob``
     - ``10000.0`` / ``1.0`` / ``0.0``
     - Selection criteria for the exported high-energy photon table (``> 10 GeV``, within ``1.0°``).
   * - ``cmap_energy_min_mev_list`` / ``cmap_width_deg`` / ``cmap_pixel_size_deg``
     - ``[10000.0, 30000.0, 100000.0]`` / ``2.0`` / ``0.05``
     - Thresholds (``> 10``, ``> 30``, ``> 100 GeV``) and geometry for zoomed ``gtbin`` ``CMAP`` counts maps overlaid in Stage 3 (``mwl``).
   * - ``input_roi_xml``
     - ``None``
     - Optional explicit Fermitools ROI XML override (or CLI ``--roi-xml``); defaults to Step 04 ``roi_fullband/roi_final_00.xml``.

Active ``lat.toml``
^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../../configs/lat.toml
   :language: toml

Part 2 — Step-by-Step Principles & Core Code
--------------------------------------------

Every Stage 2 step runs inside an isolated temporary ``PFILES`` context (``isolated_pfiles_env``) so concurrent Fermitools runs never collide on parameter files. With ``reuse_workspaces = true`` (the default), ``01_baseline`` builds ``roi_fullband/`` once (reused via ``setup(overwrite=False)`` + ``load_roi()`` by ``04_spectrum`` and ``05_tsmap``), and ``02_localize`` builds ``roi_psf_gt1gev/`` once (reused via ``setup(overwrite=False)`` + ``load_roi()`` by ``03_extension``).

Step 01 (``01_baseline``): Full-Band Baseline ROI & New-Source Search
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Establish an uncontaminated ``FL16Y`` (or ``4FGL``) ROI background model over ``100 MeV - 1 TeV`` inside the shared ``roi_fullband/`` workspace and discover uncataloged field sources (``sqrt(TS) >= 5.0``) missing from the reference catalog. Any candidate peak within ``exclude_target_radius_deg = 0.5°`` of the target is explicitly deleted via ``gta.delete_source`` so residual emission from an offset or extended target is never split off into a spurious companion before Steps 02–03.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.baseline.run_baseline
   # Runs inside shared roi_fullband/ workspace (when reuse_workspaces=True)
   gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
   gta.setup(overwrite=True)
   gta.optimize()
   gta.free_sources(free=False)
   free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
   free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
   gta.free_sources(free=True, distance=5.0, minmax_ts=[9.0, None], pars="norm", exclude=["galdiff", "isodiff"])
   gta.free_sources(free=True, distance=5.0, minmax_ts=[25.0, None], exclude=["galdiff", "isodiff"])
   gta.free_source(source_name, free=True)
   fit_result = fit_roi(gta, optimizer=common.optimizer, min_fit_quality=2, retries=3)

   existing_names = set(_roi_source_names(gta))
   gta.find_sources(
       model={"Index": 2.0, "SpatialModel": "PointSource"},
       sqrt_ts_threshold=5.0,
       min_separation=0.5,
       max_iter=5,
   )
   for cand in [n for n in _roi_source_names(gta) if n not in existing_names]:
       if angular_separation_deg(target_ra, target_dec, cand_ra, cand_dec) <= 0.5:
           gta.delete_source(cand)      # protect target core from splitting
       else:
           gta.free_source(cand, free=True, pars=(None if cand_ts >= 25.0 else "norm"))
   fit_result = fit_roi(gta, optimizer=common.optimizer, min_fit_quality=2, retries=3)
   gta.write_roi("roi_baseline", make_plots=False)

**Key Output Artifacts**:
``01_baseline/baseline.json``, ``01_baseline/new_sources.json``, shared ``roi_fullband/roi_baseline.{fits,npy,_00.xml}``, ``roi_fullband/config.yaml``, and ``state.added_sources`` / ``state.workspaces["fullband"]`` in ``target_state.json``.

Step 02 (``02_localize``): Joint-PSF Target Localization & ``>10 GeV`` Check
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Relocalize the target inside the shared ``roi_psf_gt1gev/`` workspace using a 4-component joint likelihood over Pass 8 ``PSF0-3`` quartiles (``evtype = [4, 8, 16, 32]``), each paired with its dedicated isotropic template (``iso_P8R3_SOURCE_V3_PSF{0..3}_v1.txt``). Restricting the primary fit to ``1 GeV - 1 TeV`` at ``0.05°/pix`` minimizes broad low-energy PSF wings and Galactic diffuse systematics. Immediately before ``gta.localize()``, the target is re-registered via ``set_source_morphology(..., use_pylike=True)`` to work around a ``Fermitools 2.5.1`` + ``fermipy 1.4.2`` bug where FITS-loaded sparse ``SourceMap`` objects ignore ``setSourceMapImage()`` during the 7×7 grid scan. When ``compare_high_energy = true``, an independent ``> 10 GeV`` fit at ``0.025°/pix`` runs in ``roi_psf_gt10gev/``.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.localize._run_single_localize
   # config.yaml in roi_psf_gt1gev/ defines 4 components: evtype in [4, 8, 16, 32]
   gta = GTAnalysis(str(yaml_path), logging={"verbosity": common.verbosity})
   gta.setup(overwrite=True)
   gta.optimize()
   gta.free_sources(free=False)
   free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
   free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
   gta.free_sources(free=True, distance=3.0, minmax_ts=[9.0, None], pars="norm", exclude=["galdiff", "isodiff"])
   gta.free_source(source_name, free=True)
   prefit_result = fit_roi(gta, optimizer=common.optimizer, min_fit_quality=2, retries=3)

   # Re-register target in memory (use_pylike=True) before 7x7 scan (Fermitools 2.5.1 workaround)
   gta.set_source_morphology(
       canonical_name, spatial_model="PointSource",
       spatial_pars={"ra": cur_ra, "dec": cur_dec}, use_pylike=True,
   )
   localize_raw = gta.localize(
       source_name,
       dtheta_max=0.5,
       nstep=7,
       free_background=False,
       update=True,
       make_plots=False,
       write_fits=True,
       write_npy=True,
   )
   gta.write_roi("roi_localized", make_plots=False)

**Key Output Artifacts**:
``02_localize/localization.json`` (primary & high-energy positions, ``pos_r68``/``pos_r95``/``pos_r99``, error ellipse ``pos_err_semimajor``/``semiminor``/``pos_angle``, and offsets ``vs_target_config`` / ``vs_preloc`` / ``vs_high_energy``), shared ``roi_psf_gt1gev/roi_localized.{fits,npy,_00..03.xml}``, optional ``roi_psf_gt10gev/roi_localized.{fits,npy,_00..03.xml}``, and ``state.localization`` / ``state.workspaces["psf_primary"]`` in ``target_state.json``.

Step 03 (``03_extension``): Joint-PSF Spatial Extension Testing
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Test whether the target exhibits resolved angular extension—a classic signature of nearby Galactic DM subhalos—against the point-source null hypothesis by directly reusing the ``roi_psf_gt1gev/`` workspace from Step 02 (via ``setup(overwrite=False)`` + ``load_roi("roi_localized")``, eliminating redundant 4-PSF cube generation and pre-fitting). The step profiles ``RadialGaussian`` and ``RadialDisk`` across 21 widths (``0.01° - 1.0°``) with ``update=False`` and confirms extension only when :math:`\mathrm{TS}_{\mathrm{ext}} \ge 16.0` (``~4σ``) and ``ext > 0``. External workspaces can be injected via ``--roi-dir`` / ``--roi-name``.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.extension._run_extension_band
   # Default shared-workspace fast path (reusing roi_psf_gt1gev/roi_localized.npy from Step 02):
   gta = GTAnalysis(str(workspace_yaml_path), logging={"verbosity": common.verbosity})
   gta.setup(overwrite=False)
   gta.load_roi(str(reuse_roi_path))

   for spatial_model in ("RadialGaussian", "RadialDisk"):
       ext_raw = gta.extension(
           source_name,
           spatial_model=spatial_model,
           fit_position=False,
           width_min=0.01, width_max=1.0, width_nstep=21,
           free_background=False,
           update=False,
           write_fits=True, write_npy=True, make_plots=False, make_tsmap=False,
           outfile=str(primary_out_dir / f"ext_{spatial_model.lower()}"),
       )

**Key Output Artifacts**:
``03_extension/extension.json``, ``03_extension/gt1gev/ext_radialgaussian.{fits,npy}``, ``03_extension/gt1gev/ext_radialdisk.{fits,npy}``, optional ``full_band/`` outputs, and ``state.morphology`` in ``target_state.json``.

Step 04 (``04_spectrum``): Broadband Spectrum, Curvature & SED
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Produce the authoritative ``100 MeV - 1 TeV`` ROI model (``roi_final``), spectral curvature tests, uncertainty ``bowtie``, and binned SED for all downstream diagnostics (Steps 05–07) and Stage 4 LST simulations. With ``reuse_workspaces = true``, Step 04 reloads ``roi_fullband/roi_baseline`` via ``setup(overwrite=False)`` + ``load_roi("roi_baseline")``, updates only the target's refined position/morphology via ``set_source_morphology(..., update_source=True)`` (recomputing a single source map HDU while keeping all background source maps intact), runs the broadband fit, extracts the SED into ``04_spectrum/``, and writes ``roi_fullband/roi_final.{fits,npy,_00.xml}``.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.spectrum.run_spectrum
   # Default shared-workspace fast path (reusing roi_fullband/roi_baseline.npy from Step 01):
   gta = GTAnalysis(str(workspace_yaml_path), logging={"verbosity": common.verbosity})
   gta.setup(overwrite=False)
   gta.load_roi(str(reuse_roi_path))
   # Update target position/morphology only (recomputes target HDU in srcmap_00.fits):
   gta.set_source_morphology(canonical_name, spatial_model=target_spatial_model, spatial_pars=spatial_pars, update_source=True)
   gta.free_sources(free=False)
   free_if_present(gta, "galdiff", free=True, pars=["Prefactor"])
   free_if_present(gta, "isodiff", free=True, pars=["Normalization"])
   gta.free_sources(free=True, distance=5.0, minmax_ts=[9.0, None], pars="norm", exclude=["galdiff", "isodiff"])
   gta.free_sources(free=True, distance=5.0, minmax_ts=[25.0, None], exclude=["galdiff", "isodiff"])
   gta.free_source(source_name, free=True)
   fit_result = fit_roi(gta, optimizer=common.optimizer, min_fit_quality=2, retries=3)

   curvature_raw = gta.curvature(source_name, Index2=0.6667, free_Index2=False)
   loge_bins = compute_aligned_loge_bins(gta.log_energies, sed_bins_per_decade=2)
   sed_raw = gta.sed(
       source_name, loge_bins=loge_bins, bin_index=2.0,
       use_local_index=True, ul_ts_threshold=4.0,
       write_fits=True, write_npy=True, make_plots=False, outfile=str(step_dir / "sed"),
   )
   bowtie_output = sed_raw.get("model_flux") or gta.bowtie(source_name)
   gta.write_roi("roi_final", make_plots=False)

**Key Output Artifacts**:
``04_spectrum/spectrum.json``, ``04_spectrum/sed.{json,fits,npy}``, ``04_spectrum/model_comparison.json``, shared ``roi_fullband/roi_final.{fits,npy,_00.xml}``, and ``state.spectrum`` / ``state.workspaces["fullband"]`` in ``target_state.json``.

Step 05 (``05_tsmap``): Residual & Multi-Index Target TS Maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Verify ROI completeness via a full-model residual TS map (``exclude=None``) and visualize the target's spatial significance across five fixed test spectral indices (``1.6, 1.8, 2.0, 2.2, 2.4``) with the target excluded (``exclude=[source_name]``). By default, Step 05 reloads ``roi_fullband/roi_final`` directly via ``setup(overwrite=False)`` + ``load_roi("roi_final")``—requiring zero duplicate cube generation and zero refitting, and guaranteeing exact model identity with Step 04. External workspaces or XML models may be injected via ``--roi-dir`` / ``--roi-name`` / ``--roi-xml``.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.tsmap.run_tsmap
   # Default shared-workspace fast path (reusing roi_fullband/roi_final.npy from Step 04):
   gta = GTAnalysis(str(workspace_yaml_path), logging={"verbosity": common.verbosity})
   gta.setup(overwrite=False)
   gta.load_roi(str(reuse_roi_path))

   residual_raw = gta.tsmap(
       prefix="residual_idx2.0",
       model={"Index": 2.0, "SpatialModel": "PointSource"},
       exclude=None, max_kernel_radius=3.0, write_fits=True, write_npy=True, make_plots=False,
       outfile=str(step_dir / "residual_idx2.0_tsmap.fits"),
   )
   for index in (1.6, 1.8, 2.0, 2.2, 2.4):
       target_raw = gta.tsmap(
           prefix=f"target_idx{repr(float(index))}",
           model={"Index": float(index), "SpatialModel": "PointSource"},
           exclude=[source_name], max_kernel_radius=3.0, write_fits=True, write_npy=True, make_plots=False,
           outfile=str(step_dir / f"target_idx{repr(float(index))}_tsmap.fits"),
       )

**Key Output Artifacts**:
``05_tsmap/tsmap.json``, ``05_tsmap/residual_idx2.0_tsmap.{fits,npy}``, ``05_tsmap/target_idx*_tsmap.{fits,npy}``, and ``state.tsmap`` in ``target_state.json``.

Step 06 (``06_lightcurve``): Chunked Light Curves & Variability Tests
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Detect blazar-like flaring (such as the ``FL16Y J1547.1-0441`` control) vs. steady DM subhalo emission across ``> 100 MeV``, ``> 1 GeV``, and ``> 10 GeV`` bands. Rather than rebuilding livetime cubes inside ``fermipy``, each time bin reuses the exact semi-annual ``ltcube_cXXX.fits`` precomputed in Stage 1 and is evaluated in parallel (``spawn`` multiprocessing). After ``gta.setup(overwrite=True)``, each chunk immediately calls ``gta.load_xml(xml_stem_for_load_xml(roi_final_xml))`` (defaulting to Step 04's ``roi_fullband/roi_final_00.xml``, overridable via ``--roi-xml``) so ``galdiff``, ``isodiff``, all background sources, and the target spectrum are synchronized to the authoritative 18.3-year fit before freezing diffuse backgrounds (overridable via ``--free-galdiff`` / ``--free-isodiff``). Without ``load_xml``, freezing diffuse components leaves ``galdiff`` and ``isodiff`` stuck at catalog default ``1.0``, which can bias low-energy ``> 100 MeV`` chunk fluxes and inflate ``TS_var`` whenever the true ROI diffuse normalizations depart from unity. Once ``chunk_result.json`` succeeds, bulky per-chunk FITS cubes/srcmaps are pruned automatically when ``cleanup_chunks = true`` (retain via ``--keep-chunks``).

Upper limits are derived via ``_compute_confidence_upper_limits``: ``flux_ul95`` and ``eflux_ul95`` are always preserved, while non-95% ``ul_confidence`` levels are evaluated via ``fermipy.utils.get_parameter_limits`` on ``flux_scan`` / ``eflux_scan`` / ``dloglike_scan`` (falling back to ``gta.profile_norm(source_name)`` only when scans are absent). Two-level SHA-256 fingerprinting separates ``chunk_fingerprint`` from ``summary_fingerprint``: ``ul_ts_threshold`` and ``systematic_error`` are excluded from ``chunk_fingerprint`` (and ``shared_model_inputs``) so threshold or systematic tweaks re-aggregate ``lightcurve.json`` / ``lightcurve.csv`` and ``lightcurve_summary.json`` immediately without refitting chunks, while updates to ``roi_final_00.xml`` automatically invalidate stale chunk caches.

Two complementary variability indices are reported per band:

- **2FGL signed likelihood-ratio index (``TS_var``)** (2FGL Eq. 4 / ``fermipy`` convention): sums over **all** valid chunks (including non-detections):

  .. math::

     \mathrm{TS}_{\mathrm{var}} = \sum_{i=1}^{N_{\mathrm{valid}}} 2 \, \frac{\sigma_i^2}{\sigma_i^2 + (f_{\mathrm{sys}} F_{\mathrm{const}})^2} \left(\ln \mathcal{L}_i - \ln \mathcal{L}_{i,\mathrm{const}}\right)

- **Pearson chi-square index (``chi2_var``)**: tests scatter around the inverse-variance weighted mean flux over **detected bins only** (``TS >= ul_ts_threshold``), with weights :math:`w_i = [\sigma_i^2 + (f_{\mathrm{sys}} F_i)^2]^{-1}`.

.. code-block:: python

   # Core GTAnalysis workflow from fermi_dm_lst.lat.steps.lightcurve._run_single_chunk
   # Executed per (band, chunk) using Stage 1's ltcube_cXXX.fits and [chunk.tstart_met, chunk.tend_met]
   gta = GTAnalysis(str(chunk_yaml_path), logging={"verbosity": verbosity})
   gta.setup(overwrite=True)
   # Synchronize full Step 04 ROI model (galdiff, isodiff, background sources, and target):
   gta.load_xml(xml_stem_for_load_xml(roi_final_xml))
   gta.free_sources(free=False)
   # Optional diffuse freeing (--free-galdiff / --free-isodiff); frozen at Step 04 values by default
   gta.free_sources(free=True, distance=3.0, minmax_ts=[25.0, None], pars="norm",
                    exclude=["galdiff", "isodiff", source_name, canonical_name])

   # 1. Constant-flux null fit (target fixed at global Step 04 normalization):
   gta.free_source(source_name, free=False)
   const_fit = fit_roi(gta, optimizer=optimizer, min_fit_quality=min_fit_quality, retries=retries)
   loglike_const = const_fit["loglike"]

   # 2. Free-norm bin fit (string alias pars="norm" frees PowerLaw Prefactor and LogParabola norm!):
   gta.free_source(source_name, free=True, pars="norm")
   free_fit = fit_roi(gta, optimizer=optimizer, min_fit_quality=min_fit_quality, retries=retries)
   flux_ul, eflux_ul, flux_ul95, eflux_ul95 = _compute_confidence_upper_limits(
       gta, source_name=source_name, target_source=updated_source, ul_confidence=ul_confidence
   )
   # Aggregate across chunks -> compute_ts_var(...) & compute_chi2_var(...)

**Key Output Artifacts**:
``06_lightcurve/lightcurve_summary.json``, per-band ``band_<tag>/lightcurve.json`` and ``lightcurve.csv``, per-chunk ``band_<tag>/chunks/<chunk_id>/chunk_result.json`` (with intermediate FITS pruned when ``cleanup_chunks = true``), and ``state.lightcurve`` in ``target_state.json``.

Step 07 (``07_photons``): High-Energy Photon Probabilities & Counts Maps
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

**Scientific Goal & Physics Choices**:
Configured in ``[lat.photons]`` (:class:`~fermi_dm_lst.lat.config.LatPhotonsConfig`), Step 07 traces individual ``> 10 GeV`` / ``> 30 GeV`` / ``> 100 GeV`` photons relative to candidate multi-wavelength counterparts using direct Fermitools event-level tools. Before running, ``_resolve_spectrum_roi_xml`` locates Step 04's authoritative ``roi_final_00.xml`` (or ``roi_final.xml``) via ``state.spectrum`` (with disk fallback) and verifies that ``state.spectrum``'s ``evclass`` / ``evtype`` match the active ``lat.spectrum`` selection. The ``gtselect`` cone radius is automatically sized to cover the probability extraction cone, the photon table cut, and the full zoomed ``CMAP`` diagonal:

.. math::

   R_{\text{select}} = \min\!\left(180^\circ,\ \max\!\left(R_{\text{srcprob}},\ R_{\text{table}},\ \tfrac{1}{2}\sqrt{N_{\text{pix}}^2 + N_{\text{pix}}^2}\,\Delta_{\text{pix}} + 0.5^\circ\right)\right)

After ``gtdiffrsp`` and ``gtsrcprob``, Step 07 decodes Pass 8 ``EVENT_CLASS`` / ``EVENT_TYPE`` bitmasks (including ``32X`` MSB-first FITS bit arrays), exports filtered photon tables sorted by descending energy, and bins tangent-projection (``TAN``) ``CMAP`` images for each energy threshold.

.. code-block:: python

   # Core Fermitools & FITS workflow from fermi_dm_lst.lat.steps.photons.run_photons
   npix = max(1, round(photons_cfg.cmap_width_deg / photons_cfg.cmap_pixel_size_deg))
   select_radius_deg = min(
       180.0,
       max(
           float(photons_cfg.srcprob_radius_deg),
           float(photons_cfg.table_max_angsep_deg),
           0.5 * math.hypot(npix, npix) * float(photons_cfg.cmap_pixel_size_deg) + 0.5,
       ),
   )

   gtselect(
       infile=stage1.evfile, outfile=ev_selected_path,
       ra=active_ra, dec=active_dec, rad=select_radius_deg,
       tmin=stage1.tmin_met, tmax=stage1.tmax_met,
       emin=photons_cfg.srcprob_energy_min_mev, emax=photons_cfg.srcprob_energy_max_mev,
       zmax=zmax_deg, evclass=evclass, evtype=evtype,
   )
   gtdiffrsp(evfile=ev_selected_path, scfile=stage1.scfile, srcmdl=roi_final_xml, irfs=irfs, clobber="yes")
   gtsrcprob(
       evfile=ev_selected_path, scfile=stage1.scfile,
       srcmdl=roi_final_xml, outfile=ev_srcprob_path, irfs=irfs,
   )
   for emin_mev, tag in zip(photons_cfg.cmap_energy_min_mev_list, cmap_tags):
       gtselect(infile=ev_srcprob_path, outfile=f"ev_cmap_{tag}.fits", emin=emin_mev, ...)
       gtbin(
           algorithm="CMAP", evfile=f"ev_cmap_{tag}.fits", scfile=stage1.scfile,
           outfile=f"cmap_{tag}.fits", nxpix=npix, nypix=npix,
           binsz=photons_cfg.cmap_pixel_size_deg,
           coordsys="CEL", proj="TAN", xref=active_ra, yref=active_dec, axisrot=0.0,
       )

**Key Output Artifacts**:
``07_photons/photons_summary.json``, ``high_energy_photons.json``, ``high_energy_photons.csv``, ``ev_selected.fits``, ``ev_srcprob.fits``, ``ev_cmap_<tag>.fits``, zoomed ``cmap_<tag>.fits`` (e.g., ``cmap_10gev.fits``, ``cmap_30gev.fits``, ``cmap_100gev.fits``), ``logs/*.log``, and ``state.photons`` in ``target_state.json``.

Diagnostic Plotting (``plotting.py``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

:func:`~fermi_dm_lst.lat.plotting.generate_target_plots` (invoked by ``fermi-dm-lst lat plot`` or at the end of ``fermi-dm-lst lat all`` unless ``--skip-plots`` or ``make_plots = false``) generates five read-only diagnostic PNG figures under ``<output_dir>/lat/<target_id>/plots/`` using ``matplotlib``'s headless ``Agg`` backend, skipping gracefully whenever an upstream step's outputs are absent:

- **``localization.png``** (:func:`~fermi_dm_lst.lat.plotting.plot_localization`): Primary ``> 1 GeV`` ``r68``/``r95``/``r99`` contours (elliptical when error-ellipse parameters exist), catalog/pre-localization position, optional ``> 10 GeV`` localization, optional confirmed ``03_extension`` boundary, and optional ``07_photons`` ``> 10 GeV`` photon scatter colored by ``target_prob``.
- **``sed.png``** (:func:`~fermi_dm_lst.lat.plotting.plot_sed`): Detected ``E^2 dN/dE`` SED flux points, dynamic-confidence-level upper limits (falling back to ``e2dnde_ul95``), and the Step 04 model ``bowtie`` confidence band annotated with ``spectrum_type`` and ``TS_curv``.
- **``tsmaps.png``** (:func:`~fermi_dm_lst.lat.plotting.plot_tsmaps`): Multi-panel WCS grid combining the full-ROI residual TS map and target-excluded TS maps across ``target_indices``, marked with the active target position.
- **``lightcurves.png``** (:func:`~fermi_dm_lst.lat.plotting.plot_lightcurves`): Stacked multi-band flux histories with constant-flux lines, detected bins, dynamic-CL upper-limit arrows, ``TS_var`` / ``chi2_var`` stat boxes, and optional ``07_photons`` arrival-time markers (``10-30 GeV`` and ``>= 30 GeV``).
- **``photons_cmaps.png``** (:func:`~fermi_dm_lst.lat.plotting.plot_photons_cmaps`): Side-by-side zoomed WCS ``gtbin`` ``CMAP`` panels overlaid with ``>= threshold`` photons colored and sized by ``target_prob``.
- **``plots_summary.json``**: Manifest recording ``generated`` figure paths and any ``skipped`` plotters.

Downstream Handoff Contracts
----------------------------

To preserve strict dual-environment decoupling (``fermi`` conda env for Stage 2 vs. ``lst_env`` for Stage 4), Stage 2 exports self-contained JSON, XML, and FITS contracts:

.. list-table:: Stage 2 deliverables consumed by Stage 3 (``mwl``) and Stage 4 (``lst``)
   :header-rows: 1
   :widths: 16 32 52

   * - Consumer
     - Deliverable File
     - Contract Contents
   * - **Stage 3 (``mwl``)**
     - ``02_localize/localization.json``
     - Primary ``> 1 GeV`` and optional ``> 10 GeV`` sky coordinates (``ra``, ``dec``), containment radii (``pos_r68``, ``pos_r95``, ``pos_r99``), error-ellipse geometry (``pos_err_semimajor``, ``pos_err_semiminor``, ``pos_angle``), and catalog/high-energy ``offsets`` in degrees and arcminutes.
   * - **Stage 3 (``mwl``)**
     - ``03_extension/extension.json``
     - Best spatial model decision (``is_extended``, ``spatial_model``, ``spatial_width``, ``ts_ext``, ``ts_ext_threshold``), 95% upper limits (``ext_ul95``), optional ``best_position``, and per-model scan arrays.
   * - **Stage 3 (``mwl``)**
     - ``07_photons/high_energy_photons.json``
     - High-energy (``>= 10 GeV``) photon list within ``1.0°`` (and companion ``high_energy_photons.csv`` / ``photons_summary.json``) with arrival coordinates, energies, angular separations, decoded Pass 8 event flags, target association probabilities :math:`P_{\mathrm{src}}`, and paths to zoomed ``TAN``-projected ``cmap_<tag>.fits`` maps.
   * - **Stage 4 (``lst``)**
     - ``roi_fullband/roi_final_00.xml``
     - Authoritative broadband ``gtlike`` XML model (located in shared ``roi_fullband/`` when ``reuse_workspaces = true``, or ``04_spectrum/`` otherwise) containing the target's final spatial and spectral parameterization plus all fitted ROI background sources and diffuse models.
   * - **Stage 4 (``lst``)**
     - ``04_spectrum/sed.json``
     - JSON SED payload containing ``spectrum_type``, ``spectral_pars``, ``loge_bins``, per-bin ``flux`` / ``eflux`` / ``dnde`` / ``e2dnde`` with asymmetric errors, 95% upper limits (``*_ul95``), likelihood scans (``norm_scan``, ``dloglike_scan``), and the ``bowtie`` confidence band.
   * - **Stage 4 (``lst``)**
     - ``04_spectrum/sed.fits``
     - Standard ``fermipy`` FITS SED table corresponding to ``sed.json`` for direct ``gammapy.estimators.FluxPoints.read(...)`` ingestion in ``lst_env``.
