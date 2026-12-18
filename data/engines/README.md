# Engine map configurations

These JSON files use the `prayag.engine_model/1` schema documented in
`docs/design/throttle-and-landing.md`.

> **Status:** synthetic placeholder configurations. The 250 N, ~300 N and
> 2.5 kN map values are not qualified Prayag Aerospace hot-fire data. They
> provide loadable examples for the Phase-1 workflow and feasibility checks.

Fitted maps derived from the synthetic hot-fire CSVs are stored separately
under `../hotfire/fitted/`. When real hot-fire data becomes available, run
`scripts/fit_engine_model.py` and replace the appropriate configuration while
retaining source SHA-256 provenance.