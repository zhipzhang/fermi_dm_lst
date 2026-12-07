Configuration
=============

``fermi_dm_lst`` separates project configuration into two paired TOML files under ``configs/`` so Stage 1 data preparation and Stage 2 likelihood analysis evolve cleanly without duplicating target definitions or path metadata:

1. **Stage 1 configuration (``configs/config.toml``, templated by ``configs/config.example.toml``)**:
   Defines local weekly FT1 and FT2 paths (``[paths]``), canonical Fermi MET time bounds and semi-annual chunking (``[time]``), shared Pass 8 cuts and ``roicut = false`` (``[fermi]``), cone extraction geometry (``[extract]``), all-sky livetime cube binning (``[ltcube]``), concurrency settings (``[runtime]``), and all research targets (``[[targets]]``).
   See :doc:`stage1_init` for the full parameter reference, caching rules, and embedded ``configs/config.toml``.

2. **Stage 2 configuration (``configs/lat.toml``, templated by ``configs/lat.example.toml``)**:
   Links to Stage 1 via ``[project].base_config = "config.toml"``, configures shared ``fermipy`` defaults (``[lat]``), and defines step-specific controls for ``[lat.baseline]``, ``[lat.localize]``, ``[lat.extension]``, ``[lat.spectrum]``, ``[lat.tsmap]``, ``[lat.lightcurve]``, and ``[lat.photons]``.
   See :doc:`stage2_lat` for the full parameter reference, cross-stage validation invariants, and embedded ``configs/lat.toml``.

Configuration Precedence & CLI Overrides
----------------------------------------

- **Stage 1 (``fermi-dm-lst init``)**: Values in ``configs/config.toml`` are overridden at runtime by CLI flags (``--scfile``, ``--copy-sc`` / ``--no-copy-sc``, ``-j`` / ``--workers``, ``--force``, ``--output-dir``) via :func:`~fermi_dm_lst.config.apply_cli_overrides`. Per-target overrides in ``[[targets]]`` (``roi_width_deg``, ``rad_deg``, ``emin_mev``, ``emax_mev``) supersede global ``[extract]`` / ``[fermi]`` defaults for that target.
- **Stage 2 (``fermi_dm_lst.lat``)**: :func:`~fermi_dm_lst.lat.config.load_lat_config` loads ``[project].base_config`` first, parses ``lat.toml``, applies optional overrides via :func:`~fermi_dm_lst.lat.config.apply_lat_cli_overrides` (including ``--force``, ``-j`` / ``--workers``, ``--output-dir``, ``--no-reuse-workspaces``, and step-level external model inputs ``--roi-dir``, ``--roi-name``, ``--roi-xml``, ``--free-galdiff``, ``--free-isodiff``, and ``--keep-chunks``), and enforces Pass 8 ``evclass`` / ``evtype`` compatibility, energy-grid alignment, and ROI cone containment before any ``GTAnalysis`` run begins.
