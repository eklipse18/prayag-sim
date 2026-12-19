# Phase 1 throttle-core validation report

**Date:** 2026-12-18
**Branch:** `prayag/throttle-core`
**Baseline:** RocketPy `v1.14.0`, commit `d703905101a7019ef54cc455af28d2dcff6b5dc2`
**Environment:** Python 3.12.16, Ruff 0.17.8. The dev venv is kept on Python
3.12: upstream RocketPy v1.14 supports Python <= 3.14, and on Python 3.15
`dill` cannot pickle code objects (`co_lnotab` was removed), which breaks
unrelated serialization and Monte-Carlo-parallel tests. A 2026-12-19 attempt to
run the suite on 3.15.2 left those 29 environment failures and no throttle-core
failures; the venv was therefore restored to 3.12.16, the interpreter used for
the golden fixtures.

> **Data caveat:** real Prayag hot-fire data and qualified vehicle mass-property
> configurations are not available in this repository. All engine maps,
> hot-fire CSVs and vehicle configurations used below are synthetic
> placeholders and are explicitly labelled as such. The software workflow,
> tests, reports and Gate G1 plant criteria are complete; hardware-qualified
> engine performance remains pending measured hot-fire data.

## 1. Summary

Phase 1 implements the scripted restartable/throttleable plant requested for
Weeks 1–3:

- `EngineModel` with fitted throttle maps, ambient correction and fixed delays;
- `ThrottleProfile` with exact prefix-sum propellant accounting and exhaustion
  truncation;
- `ThrottleableMotor` with lumped propellant mass, CoM and inertia models;
- live RocketPy mass-property dispatch for throttleable motors;
- `Flight(throttle_profile=...)` integration for rail, 3-DOF and standard
  6-DOF paths;
- drag gating, engine-on/off/restart/coast/exhaustion handling and new outputs;
- hover-feasibility checks for the 250 N, ~300 N and 2.5 kN placeholder
  configurations;
- adapted/verified legacy print and basic flight-plot paths for throttleable
  flights, including energy, center-of-pressure and stability plots;
- WP2 hover acceptance: a fixed weight-matched throttle holds altitude and
  vertical speed over 10 s in both 3-DOF and 6-DOF
  (`test_hover_weight_matched_throttle_holds_altitude_3dof_and_6dof`);
- golden legacy regression fixtures generated from the pristine v1.14.0 commit.

Legacy motors remain on their original code paths. The full existing test suite
passes with the new code present.

## 2. Test and lint results

### Full test suite

Command:

```bash
.venv/bin/python -m pytest tests -q --disable-warnings
```

Result:

```text
2914 passed, 62 skipped, 471 warnings in 144.21s (0:02:24)
```

The warnings are the existing RocketPy suite's numerical/matplotlib/optional
dependency warnings; no new failure or error was reported.

### Golden legacy regression

`tests/fixtures/regression/golden_legacy_v1_14_0.json` was generated from the
pristine v1.14.0 baseline commit for:

1. a legacy `PointMassMotor` 3-DOF flight;
2. a legacy `SolidMotor` 6-DOF finned flight;
3. a legacy `HybridMotor` 6-DOF Defiance-style flight with parachutes.

`tests/regression/test_legacy_golden.py` compares final time, summary scalars
and sampled position/velocity arrays with `rtol=1e-12`, `atol=1e-12`. The test
passes, indicating no measurable legacy output drift from the Phase-1 changes.

### Lint and format

Commands:

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Both pass for the repository, including the new modules, scripts, tests and
documentation.

A project-specific CI workflow was added at
`.github/workflows/prayag-throttle-core.yml`. It runs Ruff lint/format on the
throttle-core paths and the focused unit, integration and legacy regression
suite. The existing upstream test and linter workflows remain in place.

## 3. Engine fit and validation

The synthetic hot-fire workflow was exercised end-to-end:

```bash
python scripts/make_synthetic_hotfire.py
python scripts/fit_engine_model.py ...
python scripts/validate_engine_model.py ...
```

Per-engine steady-state sweep results:

| Engine | Max RMS residual | Max RMS residual (% reading) | Mass-flow source | Gate (3% threshold) |
|---|---:|---:|---|---|
| 250 N validated placeholder | 0.2452 N | 0.490% | measured from tank slope | PASS |
| 300 N throttleable placeholder | 0.2910 N | 1.490% | estimated from nominal Isp | PASS |
| 2.5 kN Prayag placeholder | 1.9940 N | 0.589% | measured `mdot_kg_s` channel | PASS |

Detailed reports and plots:

- `data/hotfire/fitted/engine_250N_validated_fit_report.{md,json}`
- `data/hotfire/fitted/engine_300N_throttleable_fit_report.{md,json}`
- `data/hotfire/fitted/engine_2500N_prayag_fit_report.{md,json}`
- `data/hotfire/fitted/*_thrust_vs_throttle.png`
- `data/hotfire/fitted/*_mdot_isp_vs_throttle.png`
- `data/hotfire/fitted/*_measured_vs_fitted_trace.png`

Independent step-test validation also passes. The 55%-class restart and
100%/50%/20% steps reproduce the fitted ambient thrust within less than 0.03%
mean error in the reported steady windows. The synthetic first-order response
is recovered with estimated time constants near 0.060 s for on-engine steps;
ignition/shutdown delay estimates are close to the configured 0.08/0.05 s and
0.10/0.06 s values. Shutdown transitions are marked `n/a (clamped)` for a single
tau because ambient correction clamps net thrust to zero before a clean
exponential tail remains. These diagnostics are recorded for Phase 2 actuator
modelling only; Phase 1 flight thrust still uses fixed delays.

Validation reports:

- `data/hotfire/fitted/engine_250N_validated_validation.{md,json}`
- `data/hotfire/fitted/engine_300N_throttleable_validation.{md,json}`
- `data/hotfire/fitted/engine_2500N_prayag_validation.{md,json}`

## 4. End-to-end scripted flight demo

Command:

```bash
python scripts/demo_throttle_core.py
```

The demo loads the placeholder 300 N hop vehicle configuration, which references
the fitted 300 N map, and flies the schedule:

1. 100% ascent burn;
2. coast;
3. restart at 55%;
4. shutdown;
5. simulation end in the air.

Results:

| Mode | Final time (s) | Max altitude AGL (m) | Final AGL (m) | Ends in air | Max thrust error (N) | Propellant closure |
|---|---:|---:|---:|---|---:|---:|
| 3 DOF | 5.500 | 111.03 | 111.03 | yes | 0.000e+00 | 0.000000% |
| 6 DOF | 5.500 | 111.03 | 111.03 | yes | 2.842e-14 | 0.000000% |

Thrust comparison is exact at raw solver nodes, including inserted profile
boundary nodes. Vehicle mass and propellant mass also match the live RocketPy
helpers at those nodes. Reported propellant closure is below the required 0.1%
of usable propellant (numerically zero for the analytic profile bookkeeping).

3-DOF sizing benchmark from the same demo run:

```text
5 runs: median 0.0092 s, max 0.0096 s (target < 0.2 s)
```

Demo outputs:

- `data/hotfire/fitted/demo_throttle_core_summary.{json,md}`
- `data/hotfire/fitted/demo_throttle_core_trajectory.png`

## 5. Hover feasibility

Command:

```bash
python scripts/check_feasibility.py
```

The 250 N, 300 N and 2.5 kN configurations load cleanly from JSON and are
checked at sea-level ambient pressure:

| Vehicle | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Result |
|---|---:|---:|---:|---:|---|
| 250 N validated placeholder | 10.00 | 98.07 | 50.00 | 250.00 | feasible |
| 100 m hop placeholder | 8.00 | 78.45 | 19.47 | 300.00 | feasible |
| 40 km sounding placeholder | 95.00 | 931.63 | 337.88 | 2500.00 | feasible |

The required 2.5 kN / 20% floor light-landing-mass case is also reported:

| Case | Landing mass (kg) | Weight (N) | T_min (N) | Result |
|---|---:|---:|---:|---|
| 2.5 kN placeholder at 25 kg | 25.00 | 245.17 | 337.88 | FLAGGED: `T_min >= m g` |

This demonstrates the hoverslam/ballast warning path. Report:
`data/hotfire/fitted/feasibility_report.{md,json}`.

## 6. Gate G1 status

| Gate G1 criterion | Status | Evidence |
|---|---|---|
| Pinned v1.14.0 fork/commit and CI | PASS | Baseline commit recorded above; `.github/workflows/prayag-throttle-core.yml`; Ruff and full suite green |
| Golden legacy regression corpus | PASS | `tests/fixtures/regression/`; `tests/regression/test_legacy_golden.py`; 1e-12 comparison passes |
| Engine model fitted to available hot-fire data | PASS WITH DATA CAVEAT | Full fit/validation pipeline and reports committed; only synthetic placeholder hot-fire data is available |
| Profile/motor/live-property unit tests and propellant closure | PASS | Full suite; closure < 0.1% in integration tests and demo |
| 3-DOF and 6-DOF burn/coast/restart completes in air | PASS | Demo table above; same code path and profile |
| WP2 hover acceptance (weight-matched throttle holds 10 s) | PASS | `test_hover_weight_matched_throttle_holds_altitude_3dof_and_6dof`: \|Δz\| ≤ 0.2 m and \|vz\| ≤ 0.05 m/s over 10 s in both modes |
| Exhaustion truncation and unpowered continuation | PASS | `test_propellant_exhaustion_mid_burn_truncates_thrust_and_continues_unpowered` |
| 2.5 kN / 20% floor feasibility reported | PASS | `feasibility_report.md`, including flagged 25 kg case |
| Demo, design note and validation report | PASS | `scripts/demo_throttle_core.py`; `docs/design/throttle-and-landing.md`; this report |
| Phase 2 go/no-go | GO for plant development; HOLD for hardware qualification | Phase 2 can start against the scripted plant. Do not treat placeholder engine/vehicle data as qualified until real hot-fire and vehicle inputs replace them. |

## 7. Known limitations and missing inputs

- Real hot-fire CSVs, measured mass flow, chamber/feed pressures, ambient data,
  nozzle geometry, throttle calibration, min stable throttle, restart
  constraints and residual propellant are still required from propulsion.
- Real vehicle dry mass/inertia/CoM, propellant load, residual, tank geometry,
  propellant CoM and propellant inertia are still required from vehicle
  configuration. The current values are synthetic placeholders.
- The propellant CoM is fixed and propellant inertia scales linearly with
  remaining mass; tank drain CoM shift, slosh and pressurisation are out of
  scope.
- Engine start/stop uses fixed delays only. Actuator lag, slew limits and
  first-order thrust transients are deferred to Phase 2.
- Throttleable motor/profile serialization is out of scope for Phase 1. Saving
  and reloading a throttleable flight with `resimulate=False` is not a
  supported Phase-1 workflow.
- Basic legacy flight plots were smoke-tested and the energy,
  center-of-pressure and stability plots were adapted to live throttleable
  mass properties. Rocket-level mass/thrust plots that require a throttle
  profile are outside the Phase-1 minimal plotting scope. Map, animation and
  other optional-plot paths are not exhaustively validated for throttleable
  flights; new Phase-1 plotting is limited to the fit/validation reports and
  demo trajectory summary.
- The full test suite emits the upstream RocketPy warning count (471 in this
  run); these are pre-existing warnings, not Phase-1 failures.

## 8. Recommended Phase-2 entry conditions

1. Start from the `_propulsion_at(t, z)` seam and replace scripted profile
   lookup with achieved controller commands.
2. Add actuator limits/slew/lag and use the step-response diagnostics only as
   modelling methodology, not as hardware data.
3. Replace placeholder engine and vehicle configurations as soon as qualified
   data arrives; rerun fit, validation, feasibility, demo and regression.
4. Add TVC/gimbal moments at the marked body-`+z` thrust application site.
5. Extend time-node handling and post-processing for sampled controllers and
   touchdown events.