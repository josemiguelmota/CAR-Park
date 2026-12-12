"""Protocol scripts (frozen 2026-12-20): data-driven values for CAR-Park parameters.

Each submodule computes one group of protocol values from development-period data only (spec rule
4, ``periods.yaml:development_end``). They are *pure* functions over per-section 5-minute grid
steps and metadata, and a thin ``main()`` that loads the series through the single-access reader
(:class:`carpark.data.CausalReader`, D-015) and writes one JSON to
``CAR-Park/results/protocol/<group>.json`` with a D-023 manifest.

When the development data is too short to fix a value, the script runs with what it has and tags
every output with ``provisional: true`` so the orchestrator never promotes a provisional number to
the registered protocol by accident. The 19-dic rerun with two weeks of data will clear the flag.
"""
