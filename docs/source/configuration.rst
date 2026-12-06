Configuration
=============

The pipeline uses a single merged TOML configuration file (``configs/config.toml``, with ``configs/config.example.toml`` provided as a reference template) to define local data paths, observation time bounds, global *Fermi*-LAT selection cuts, chunking granularity, runtime concurrency, and target definitions:

- ``[paths]``: Local ``weekly/`` photon directory and glob pattern (``weekly_glob``), merged spacecraft FT2 file (``spacecraft_file``), root output directory (``output_dir``), and whether to stage a copy of the spacecraft file into ``<output_dir>/init/`` (``copy_spacecraft``).
- ``[time]``: Start and end times (``"auto"``, numeric Fermi MET seconds, or ISO-8601 UTC strings, with MET seconds used as the canonical computational timestamp) and livetime cube chunk width in days (``chunk_days = 182.625``).
- ``[fermi]``: Response functions (``irfs = "P8R3_SOURCE_V3"``), ``evclass``, ``evtype``, energy range, zenith angle cut (``zmax_deg``), global GTI expression (``gtmktime_filter``), and ``roicut = false`` (strictly enforced for shared all-sky livetime cubes).
- ``[extract]`` and ``[ltcube]``: Square ROI width, cone margin, intermediate file retention flags, and ``gtltcube`` binning parameters (``dcostheta``, ``binsz_deg``, ``phibins``).
- ``[runtime]``: Worker process count (``n_workers``), Fermitools verbosity (``chatter``), and force-rebuild toggle (``overwrite`` / ``--force``).
- ``[[targets]]``: Research target definitions and optional per-target overrides (``roi_width_deg``, ``rad_deg``, ``emin_mev``, ``emax_mev``).

Stage 1 Incremental Caching & Concurrency Guarantees
----------------------------------------------------

- **Extraction cache (``extract_manifest.json``)**: Records effective extraction parameters (excluding downstream-only ``irfs``), time range, spacecraft fingerprint, and ordered weekly file digest. Any parameter or input content change within the same time window automatically invalidates and re-runs extraction.
- **Global ``ltcube`` cache & forward extension (``ltcube_manifest.json``)**: Validates that the chosen GTI source extraction matches the current time window, ``gtmktime_filter``, ``roicut=false``, and spacecraft fingerprint before planning chunks. Replacing the spacecraft file, GTI file, or ``--gti-target`` within an unchanged time window invalidates all chunks and ``ltcube_full.fits``. When ``tmax`` extends forward with new weekly files (same ``tstart``, spacecraft source, and ``--gti-target``), completed full-window historical chunks (``is_full_window=true``) are safely reused while only the trailing partial chunk, new chunks, and merged ``ltcube_full.fits`` are rebuilt (retaining ``init/ltcube/chunk_list.txt``).
- **Exclusive process locking**: Each target extraction directory (``.extract.lock``) and ``init/ltcube/.ltcube.lock`` acquire a non-blocking POSIX ``flock`` lock so concurrent CLI invocations fail fast without corrupting manifests.

``config.toml``
---------------

.. literalinclude:: ../../configs/config.toml
   :language: toml
