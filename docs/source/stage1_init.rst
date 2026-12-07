Stage 1 (``init``): Data Preparation & Livetime Cubes
======================================================

Stage 1 (``fermi_dm_lst.init``) turns raw weekly *Fermi*-LAT Pass 8 photon files (FT1) and the merged spacecraft pointing file (FT2) into validated, per-target GTI-filtered event files and a reusable global all-sky livetime cube (``ltcube_full.fits``) plus deterministic semi-annual chunk livetime cubes (``ltcube_cXXX.fits``) for Stage 2 light curves.

Every Stage 1 run is executed via the ``fermi-dm-lst init`` CLI subcommands:

.. code-block:: bash

   fermi-dm-lst init check        -c configs/config.toml
   fermi-dm-lst init stage-inputs -c configs/config.toml
   fermi-dm-lst init extract      -c configs/config.toml
   fermi-dm-lst init ltcube       -c configs/config.toml
   fermi-dm-lst init all          -c configs/config.toml

Common CLI overrides (``--scfile``, ``--copy-sc`` / ``--no-copy-sc``, ``-j`` / ``--workers``, ``--force``, ``--output-dir``) override the corresponding fields in ``configs/config.toml`` after validation.

Part 1 — Configuration Reference (``configs/config.toml``)
----------------------------------------------------------

``configs/config.toml`` (templated by ``configs/config.example.toml``) is parsed and validated by :mod:`fermi_dm_lst.config`. It is organized into six global tables plus an array of ``[[targets]]`` tables.

``[paths]`` — Input Data & Output Layout
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[paths]`` parameters
   :header-rows: 1
   :widths: 22 18 60

   * - Parameter
     - Default / Example
     - Meaning, Physical Rationale & When to Tune
   * - ``weekly_dir``
     - *(required)*
     - Directory holding weekly *Fermi*-LAT Pass 8 photon FITS files (FT1). Resolved to an absolute path at load time.
   * - ``weekly_glob``
     - ``"lat_photon_weekly_w*_p305_v001.fits"``
     - Glob pattern matched inside ``weekly_dir`` to discover weekly photon files. Adjust only if using a different Pass 8 release tag or custom naming scheme.
   * - ``spacecraft_file``
     - *(required)*
     - Path to the merged spacecraft pointing/history FITS file (FT2). Must cover the full ``[tmin, tmax]`` interval.
   * - ``output_dir``
     - ``"./outputs"``
     - Root output directory for all stages. Stage 1 writes under ``<output_dir>/init/``; Stage 2 reads manifests from here and writes under ``<output_dir>/lat/``.
   * - ``copy_spacecraft``
     - ``true``
     - When ``true``, atomically copies ``spacecraft_file`` into ``<output_dir>/init/`` (reusing an existing copy if size and nanosecond mtime match, unless ``--force`` / ``overwrite=true``). Recommended on shared clusters or when reading FT2 from slow/remote storage; set to ``false`` (or pass ``--no-copy-sc``) if disk space is tight and FT2 is already on fast local storage.

``[time]`` — Canonical Mission Time Window & Chunking
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Fermi Mission Elapsed Time (MET, seconds since ``2001-01-01T00:00:00Z``, accounting for the five post-2001 UTC leap seconds through 2017) is the canonical computational timestamp across the pipeline.

.. list-table:: ``[time]`` parameters
   :header-rows: 1
   :widths: 20 18 62

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``tmin``
     - ``"auto"``
     - Start of the observation window. Accepts ``"auto"`` (minimum ``TSTART`` across discovered weekly files), numeric MET seconds, or a timezone-aware ISO-8601 UTC string (e.g., ``"2008-08-04T15:43:36Z"``). Tune to restrict analysis to a specific epoch (e.g., flaring vs. quiescent state).
   * - ``tmax``
     - ``"auto"``
     - End of the observation window. Accepts ``"auto"`` (maximum ``TSTOP`` across discovered weekly files), numeric MET seconds, or ISO-8601 UTC. Both ``tmin`` and ``tmax`` are validated to lie within the weekly file coverage (within ``1 ms`` tolerance).
   * - ``chunk_days``
     - ``182.625``
     - Time-chunk width in days (:math:`365.25 / 2`, semi-annual) used to partition ``[tmin, tmax]`` into deterministic intervals ``c000, c001, ...`` for parallel ``gtltcube`` execution and Stage 2 Step 06 light curves. Keep ``182.625`` for ~18-year campaigns (~36 chunks, matching the 6-month cadence suited to faint high-latitude sources); shorten only for bright flaring controls or finer light-curve cadence.

``[fermi]`` — Shared Pass 8 Selection & Livetime Cuts
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[fermi]`` parameters
   :header-rows: 1
   :widths: 20 26 54

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``irfs``
     - ``"P8R3_SOURCE_V3"``
     - Reference IRF name recorded in config (excluded from Stage 1 ``extract_manifest.json`` cache keys so changing downstream IRFs alone does not force re-extraction).
   * - ``evclass``
     - ``128``
     - Pass 8 event class bitmask. ``128`` selects ``SOURCE`` class events, the standard compromise between effective area and residual charged-particle background for extragalactic/high-latitude point-source and halo searches. Stage 2 steps may apply tighter cuts (``evclass >= 128``) but never looser ones.
   * - ``evtype``
     - ``3``
     - Pass 8 event type bitmask. ``3`` (``1 | 2``) selects ``FRONT + BACK`` conversion types while leaving the ``PSF`` (``4 | 8 | 16 | 32``) and ``EDISP`` (``64 | 128 | 256 | 512``) partitions unrestricted so Stage 2 can perform joint-PSF likelihood fits (``[4, 8, 16, 32]``) on the same extracted FT1 files.
   * - ``emin_mev``
     - ``100.0``
     - Global minimum photon energy in MeV. Stage 1 extracts ``100 MeV - 1 TeV`` so all Stage 2 broadband (``100 MeV``), relocalization/extension (``1 GeV``), and high-energy (``10 GeV``) steps share one extraction.
   * - ``emax_mev``
     - ``1000000.0``
     - Global maximum photon energy in MeV (``1 TeV``).
   * - ``zmax_deg``
     - ``90.0``
     - Maximum Earth zenith angle in degrees. Suppresses bright Earth-limb :math:`\gamma`-ray contamination, especially critical below ``1 GeV``. Must match the ``zmax`` passed to both ``gtselect`` and ``gtltcube``.
   * - ``gtmktime_filter``
     - ``"(DATA_QUAL>0)&&(LAT_CONFIG==1)"``
     - Spacecraft GTI boolean filter passed to ``gtmktime``. Selects science-nominal LAT intervals with good data quality.
   * - ``roicut``
     - ``false``
     - **Strictly enforced to ``false``** (``roicut=no`` in ``gtmktime``). Because ``gtltcube`` integrates all-sky livetime on the spacecraft history and depends only on the global GTI table (not on any target's ROI cone), enabling ``roicut=yes`` would tie the GTIs to one target's zenith angle and invalidate the shared all-sky ``ltcube_full.fits``.

``[extract]`` — Per-Target Cone Geometry
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[extract]`` parameters
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``roi_width_deg``
     - ``10.0``
     - Default square ROI width in degrees used by downstream ``fermipy`` binned likelihood grids.
   * - ``cone_margin_deg``
     - ``2.0``
     - Extra angular margin (deg) added beyond the square ROI half-diagonal when computing the circular ``gtselect`` cone radius:
       :math:`R_{\text{cone}} = \frac{\sqrt{2}}{2} W_{\text{ROI}} + \Delta_{\text{margin}}`.
       For the defaults (``10.0`` and ``2.0``), :math:`R_{\text{cone}} = 9.0711^\circ`, comfortably covering the ``fermipy`` diagonal plus its internal ``0.5°`` margin.
   * - ``keep_gtselect_files``
     - ``false``
     - Whether to keep the intermediate ``<target_id>_ev_sel.fits`` file produced by ``gtselect`` after ``gtmktime`` completes. Keep ``false`` in production to halve Stage 1 event storage; set ``true`` only when debugging GTI filtering.

``[ltcube]`` — All-Sky Livetime Cube Binning
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[ltcube]`` parameters
   :header-rows: 1
   :widths: 22 14 64

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``dcostheta``
     - ``0.025``
     - Step size in :math:`\cos\theta` (off-axis inclination angle in the LAT frame) for ``gtltcube``. ``0.025`` is the Fermi Science Support Center (FSSC) standard resolution.
   * - ``binsz_deg``
     - ``1.0``
     - HEALPix/spatial pixel size in degrees for ``gtltcube`` all-sky exposure integration. ``1.0°`` matches standard Pass 8 IRF variation scales.
   * - ``phibins``
     - ``0``
     - Number of azimuth bins in LAT instrument coordinates. ``0`` disables azimuthal binning (standard for ``P8R3_SOURCE_V3``).
   * - ``keep_temp_ev_files``
     - ``false``
     - Whether to retain per-chunk time-clipped GTI event files (``ev_cXXX.fits``) after each ``gtltcube`` chunk finishes.

``[runtime]`` — Concurrency & Rebuild Controls
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. list-table:: ``[runtime]`` parameters
   :header-rows: 1
   :widths: 18 14 68

   * - Parameter
     - Default
     - Meaning, Physical Rationale & When to Tune
   * - ``n_workers``
     - ``4``
     - Maximum number of parallel worker processes (``ProcessPoolExecutor``) for per-target extraction and per-chunk ``gtltcube`` generation. Tune to available CPU cores and disk I/O bandwidth.
   * - ``chatter``
     - ``2``
     - Fermitools logging verbosity (integer in ``[0, 4]``).
   * - ``overwrite``
     - ``false``
     - Force recomputation even when valid completed manifests exist (also togglable per-run via ``--force``).

``[[targets]]`` — Target Catalog & Per-Target Overrides
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Each ``[[targets]]`` entry defines a science or control source. Required keys are ``id`` (filesystem-safe identifier), ``fl16y_name``, ``fgl4_name``, ``ra_deg``, ``dec_deg``, ``la_palma_zmin_deg`` (minimum zenith angle from La Palma for Stage 4 LST visibility), and ``role``. Optional keys are ``notes`` (``""``), ``enabled`` (``true``), and per-target extraction overrides ``roi_width_deg``, ``rad_deg``, ``emin_mev``, and ``emax_mev`` (which replace the global ``[extract]`` / ``[fermi]`` defaults when set).

Active ``config.toml``
^^^^^^^^^^^^^^^^^^^^^^

.. literalinclude:: ../../configs/config.toml
   :language: toml

Incremental Caching & Concurrency Guarantees
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Stage 1 maintains two schema-versioned (``schema_version = 1``) atomic JSON manifests:

- **Per-target extraction cache (``<output_dir>/init/targets/<target_id>/extract_manifest.json``)**:
  Records resolved extraction parameters (excluding downstream-only ``irfs``), resolved ``time_range`` (``tstart_met``, ``tend_met``), ``spacecraft_fingerprint`` (``size``, ``mtime_ns``), and ``weekly_fingerprint`` (SHA-256 digest of ordered weekly paths, sizes, nanosecond mtimes, and ``TSTART``/``TSTOP``). Any input or parameter change automatically invalidates the cached extraction on the next run.
- **Global livetime cube cache (``<output_dir>/init/ltcube/ltcube_manifest.json``)**:
  Validates that the selected GTI source extraction matches the current ``[tstart_met, tend_met]``, ``gtmktime_filter``, ``roicut=false``, and ``spacecraft_fingerprint``. Three reuse modes are supported:

  - ``same_range``: exact match of time window and inputs; reuses all completed chunks and ``ltcube_full.fits``.
  - ``forward_extend``: ``tstart_met`` is unchanged, ``tend_met`` increases, and ``spacecraft_path``, ``spacecraft_source``, ``gti_target_id``, and ``gti_evfile_path`` are unchanged. All completed ``is_full_window = true`` historical chunks are reused untouched; only the trailing partial chunk, newly added chunks, ``chunk_list.txt``, and merged ``ltcube_full.fits`` are rebuilt.
  - ``none``: ``tstart_met`` changed, ``tend_met`` shrank, ``overwrite=true``, or spacecraft/GTI inputs changed; rebuilds all chunks and ``ltcube_full.fits``.
- **Exclusive locking & isolated ``PFILES``**:
  Each target extraction acquires a non-blocking POSIX ``flock`` on ``.extract.lock``, and ``run_ltcube`` acquires ``.ltcube.lock`` (raising ``LockContentionError`` immediately on conflict rather than corrupting manifests). Every Fermitools invocation runs via :func:`~fermi_dm_lst.init.fermitools.run_fermitools_app` inside an isolated temporary ``PFILES`` directory and writes outputs via sibling temp files followed by ``os.replace``.

Part 2 — Methodology & Core Code
--------------------------------

1. Weekly File Staging & Integrity Validation
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

``stage_inputs`` scans ``weekly_dir`` using ``weekly_glob``, resolves symlinks to deduplicate files, reads ``TSTART``/``TSTOP`` from FITS primary or ``EVENTS`` headers, sorts chronologically, rejects overlapping weekly files (``curr.tstart_met < prev.tstop_met - 1.0``), and warns on interior gaps :math:`\ge 1\,\mathrm{day}` (``86400 s``). It then resolves ``[tmin, tmax]`` against weekly coverage, atomically writes ``init/photon_list.txt``, and stages the FT2 spacecraft file.

.. code-block:: python

   # Core logic from fermi_dm_lst.init.weekly.stage_inputs
   weekly_files = scan_weekly_files(weekly_dir, weekly_glob)  # resolve, sort, reject overlaps
   weekly_gaps = find_weekly_gaps(weekly_files, min_gap_sec=86400.0)
   tstart_met, tend_met = resolve_time_window(time_cfg, weekly_files)

   photon_list_path = init_dir / "photon_list.txt"
   atomic_write_text(photon_list_path, "\n".join(str(f.path) for f in weekly_files) + "\n")
   spacecraft_path, copied = stage_spacecraft_file(
       spacecraft_file, init_dir, copy_spacecraft=copy_spacecraft, overwrite=overwrite
   )

2. Per-Target Extraction (``gtselect`` :math:`\rightarrow` ``gtmktime``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

For each enabled target in parallel (up to ``runtime.n_workers``), Stage 1 runs ``gtselect`` over ``@photon_list.txt`` within the resolved cone radius ``rad_deg``, time window, energy bounds, zenith angle cut, and event class/type, followed by ``gtmktime`` with ``roicut=no``. Keeping ``roicut=no`` ensures the ``GTI`` extension of ``<target_id>_ev_gti.fits`` depends only on global spacecraft quality cuts, making it safe to share across the all-sky livetime cube.

.. code-block:: python

   # Core Fermitools workflow from fermi_dm_lst.init.extract._extract_single_target
   gtselect(
       infile=f"@{photon_list_path}",
       outfile=gtselect_path,          # <target_id>_ev_sel.fits (temp unless keep_gtselect_files=True)
       ra=target.ra_deg,
       dec=target.dec_deg,
       rad=rad_deg,                    # (sqrt(2)/2) * roi_width_deg + cone_margin_deg
       tmin=tstart_met,
       tmax=tend_met,
       emin=emin_mev,
       emax=emax_mev,
       zmax=zmax_deg,                  # 90.0 deg
       evclass=evclass,                # 128 (P8R3_SOURCE_V3)
       evtype=evtype,                  # 3 (FRONT+BACK, keeps PSF0-3 bits intact)
   )

   gtmktime(
       scfile=spacecraft_path,
       filter=gtmktime_filter,         # "(DATA_QUAL>0)&&(LAT_CONFIG==1)"
       roicut="no",                    # REQUIRED for shared all-sky ltcube
       evfile=gtselect_path,
       outfile=ev_gti_path,            # <target_id>_ev_gti.fits
   )

3. Chunked All-Sky Livetime Cubes (``gtltcube`` :math:`\rightarrow` ``gtltsum``)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Computing ``gtltcube`` over an 18-year Fermi mission in a single process takes several hours and must be restarted from scratch if new weekly data arrive. Stage 1 avoids both bottlenecks by partitioning ``[tstart_met, tend_met]`` into fixed ``chunk_days`` (``182.625 d``) intervals ``c000, c001, ...``:

1. ``select_gti_source_evfile`` verifies an existing completed ``roicut=no`` target extraction matching the current window, ``gtmktime_filter``, and spacecraft fingerprint.
2. Each chunk worker runs ``gtselect`` with spatial/energy/event cuts disabled (``ra=INDEF, dec=INDEF, rad=INDEF, emin=0.0, emax=1e9, zmax=180.0, evclass=INDEF, evtype=INDEF`` — using wide numeric energy bounds because ``gtselect`` rejects ``INDEF`` for ``emin``/``emax`` at runtime) strictly to clip the GTI table to ``[c_start, c_end]``.
3. The worker then runs ``gtltcube`` on the clipped chunk event file and merged spacecraft file.
4. Once all chunks complete, the main process writes ``init/ltcube/chunk_list.txt`` and merges all chunks into ``init/ltcube/ltcube_full.fits`` via ``gtltsum`` (or atomically copies the single chunk if ``len(chunks) == 1``).

.. code-block:: python

   # Core Fermitools workflow from fermi_dm_lst.init.ltcube
   # Per-chunk worker (run in parallel across c000, c001, ...):
   gtselect(
       infile=gti_evfile,
       outfile=chunk_ev_path,          # ev_cXXX.fits (deleted unless keep_temp_ev_files=True)
       ra="INDEF", dec="INDEF", rad="INDEF",
       tmin=chunk.tstart_met, tmax=chunk.tend_met,
       emin=0.0, emax=1e9, zmax=180.0,
       evclass="INDEF", evtype="INDEF",
   )
   gtltcube(
       evfile=chunk_ev_path,
       scfile=spacecraft_path,
       outfile=chunk_ltcube_path,      # ltcube_cXXX.fits
       dcostheta=0.025,
       binsz=1.0,
       phibins=0,
       zmax=zmax_deg,                  # 90.0 deg
   )

   # Main process merge after all chunks succeed:
   atomic_write_text(chunk_list_file, "\n".join(chunk_paths) + "\n")
   gtltsum(infile1=f"@{chunk_list_file}", infile2="none", outfile=full_ltcube_path)

Output Deliverables
-------------------

.. code-block:: text

   <output_dir>/init/
   ├── photon_list.txt
   ├── lat_spacecraft_merged.fits          # when copy_spacecraft = true
   ├── targets/
   │   └── <target_id>/
   │       ├── <target_id>_ev_gti.fits     # input FT1 for Stage 2
   │       ├── extract_manifest.json       # provenance, params, status, n_events
   │       └── logs/
   │           ├── gtselect.log
   │           └── gtmktime.log
   └── ltcube/
       ├── ltcube_full.fits                # merged all-sky ltcube for Stage 2 Steps 01-05
       ├── ltcube_c000.fits ...            # semi-annual chunks reused by Stage 2 Step 06
       ├── chunk_list.txt
       ├── ltcube_manifest.json            # chunk inventory + forward-extension metadata
       └── logs/
           ├── gtselect_c000.log ...
           ├── gtltcube_c000.log ...
           └── gtltsum.log
