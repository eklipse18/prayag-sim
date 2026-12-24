# WP5 validation report — landing gear, touchdown and landing metrics

**Date:** 2026-12-24
**Branch:** `prayag/throttle-core` (base `3fc8d71`, WP4 TVC/RCS)
**Baseline:** RocketPy `v1.14.0`, commit `d703905101a7019ef54cc455af28d2dcff6b5dc2`
**Environment:** Python 3.12.16, Ruff 0.17.8 (dev venv kept on 3.12; see
`docs/validation/phase1-validation.md` for the Python 3.15 `dill` caveat).

> **Data caveat:** unchanged from Phase 1 — no real Prayag hot-fire data,
> qualified vehicle mass properties or landing-gear geometry exist yet. WP5 is
> software-only; all test vehicles and gear layouts are synthetic placeholders.
> No synthetic engine maps, hot-fire CSVs or vehicle configs were modified.

## 1. Summary

WP5 adds the v1 powered-landing layer:

- `rocketpy/rocket/landing_gear.py`: `LandingGear` foot-point geometry and
  optional gear mass/CoM/inertia;
- `rocketpy/simulation/landing.py`: `LandingPad`, `LandingCriteria`,
  `TouchdownEvent`, `LandingResult`, foot/airframe contact geometry,
  support-polygon stability, landing metric evaluation and the cutoff-aware
  propulsion wrapper;
- `rocketpy/simulation/flight.py`: dense-output first-contact detection
  (feet and conservative airframe capsule), arming only in free flight with
  all feet above the surface, instantaneous engine cut-off at contact,
  optional frozen "landed" phase and legacy solid-motor cutoff guards;
- `rocketpy/rocket/rocket.py`: `Rocket.add_landing_gear` mass/CoM/inertia
  composition and derived-property refresh;
- `rocketpy/plots/landing_plots.py` and
  `rocketpy/prints/landing_prints.py`: `final_approach`, `throttle`, `gimbal`,
  `support_polygon`, landing summary/report.

The default behaviour stops at exact contact; `continue_after_touchdown=True`
runs a frozen zero-derivative phase to `max_time` with no further controller
ticks or triggers. Legacy flights without landing gear take the untouched
legacy impact path and leave `flight.landing is None`.

## 2. Test and lint results

### Full test suite

```bash
.venv/bin/python -m pytest tests -q --disable-warnings
```

Result:

```text
3157 passed, 62 skipped, 518 warnings in 151.15s (0:02:31)
```

Zero failures or errors. The WP4 baseline had 3083 passed / 62 skipped; WP5
adds 74 tests (36 + 18 + 20). The golden legacy regression
(`tests/regression/test_legacy_golden.py`) and all WP1–WP4 suites remain green,
confirming bit-identity of legacy/scripted paths.

### New WP5 tests (74 collected)

| File | Collected | Coverage |
|---|---:|---|
| `tests/unit/rocket/test_landing_gear.py` | 36 | generated/explicit leg layouts, validation, foot altitudes/velocities, inertia and CoM composition, `add_landing_gear` ordering and both coordinate orientations |
| `tests/unit/simulation/test_landing.py` | 18 | pad/criteria validation, rotation/convex hull/support-polygon margin, tilt, capsule extent, root finding, `LandingResult` semantics, cutoff wrapper boundaries/exhaustion |
| `tests/integration/simulation/test_touchdown.py` | 20 | analytic free-fall (3/6 DOF), constant-velocity descent, tilted lowest-leg contact, pad height/elevation/miss distance, engine cut-off (scripted, controller, legacy), dry tanks, static tip-over boundary, body impact/tie, arming, rail launch, parachute descent, no-touchdown, exhaustion, validation errors, plots/prints smoke, no-gear legacy impact |

### Focused WP test run

```bash
.venv/bin/python -m pytest \
  tests/unit/motors/test_engine_model.py \
  tests/unit/motors/test_throttleable_motor.py \
  tests/unit/motors/test_throttle_profile.py \
  tests/unit/motors/test_tank.py tests/unit/motors/test_tank_geometry.py \
  tests/unit/control/test_tvc.py tests/unit/control/test_rcs.py \
  tests/unit/rocket/test_landing_gear.py tests/unit/simulation/test_landing.py \
  tests/integration/simulation/test_throttle_core.py \
  tests/integration/simulation/test_tvc_rcs.py \
  tests/integration/simulation/test_touchdown.py \
  tests/integration/simulation/test_feasibility_configs.py -q
```

Result: `247 passed`.

### Golden legacy regression

```bash
.venv/bin/python -m pytest tests/regression -q
```

Result: `1 passed` (legacy golden outputs match v1.14.0).

### Doctests

```bash
.venv/bin/python -m pytest rocketpy --doctest-modules -q
```

Result: `47 passed, 1 skipped`.

### Lint and format

```bash
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

Both clean (`385 files already formatted`). The CI workflow
`.github/workflows/prayag-throttle-core.yml` was extended with the WP5
modules and tests in its PR path triggers, lint/format targets and test job.

## 3. Physics and behaviour verification

### Analytic touchdown benchmarks (acceptance)

- **Dragless free fall from 10 m (3-DOF and 6-DOF):** touchdown time matches
  `sqrt(2*10/g) = 1.428086981... s` and vertical speed matches
  `-sqrt(2*g*10) = -14.004749... m/s` to the test tolerances (`1e-7 s`,
  `1e-6 m/s`). All four legs report zero clearance, first contact leg is 0,
  and resulting sink rate matches the analytic value. The 3-DOF and 6-DOF
  results agree to solver tolerance.
- **Constant-velocity descent (zero gravity, `vz = -2 m/s`, 10 m):** touchdown
  time is `5.0 s` and sink rate is `2.0 m/s` to `1e-9`.
- **Tilted body:** a 10°-tilted three-leg vehicle contacts the lowest leg
  first, with the other two feet still well above the surface; tilt metric is
  10°, support-polygon margin is positive and `success=True`.
- **Pad height and elevation:** with `environment.elevation=100 m`, a 1.5 m
  raised pad shifts contact time from the 3 m ground clearance to the 1.5 m
  pad-height fall, matching `sqrt(2*1.5/g)` to `1e-7 s` and shifting the
  contact altitude and capsule body altitude by exactly 1.5 m.
- **Miss distance:** landing 2.5 m from the pad reports `miss_distance=2.5`
  to `1e-10`; with a 0.5 m limit the miss criterion fails (margin `-2.0`) and
  `success=False`.

### Static tip-over boundary

The support-polygon margin is the signed distance from the CoM projection to
the convex-hull boundary, positive inside and negative outside. Hand-calculated
cases (a right triangle with the CoM at the origin gives margin `0.0`; a
shifted triangle gives `-0.1`) match the evaluated margin to `1e-12`. A
zero/negative margin sets `stable=False`, `tip_over=True`, `success=False`
even when all landing criteria pass; only strictly positive margin is stable.

### Body impact and arming

- `body_impact` occurs when the derived airframe capsule touches first.
  Setting the leg length to the exact body/foot tie conservatively classifies
  `body_impact`; shorter legs hit the body before the feet with residual foot
  clearance, and longer legs touch down on the legs with positive body
  clearance. `body_impact` leaves `touchdown_time/state/position/velocity` as
  `None`, sets `body_impact_time/state`, has no `first_contact_leg`, and is
  never successful.
- A vehicle starting exactly on the pad with an upward velocity (`4 m/s`) does
  not trigger at `t=0`; it arms once all feet are strictly above the surface
  and lands at the analytic return time `2*v0/g = 0.81577... s` to `1e-7 s`.
  A vehicle resting on the pad never arms and produces `no_touchdown`.
- During integration of the upward-velocity case it was found that when
  apogee and ground contact fall in the same solver step, the apogee handler
  previously returned early and skipped landing detection. The gear path now
  continues to the landing check in that step; the legacy no-gear path was
  left unchanged.
- A rail-launched flight (DOP853, `time_overshoot=False`) leaves the rail,
  arms in free flight and touches down; a parachute-triggered descent also
  triggers touchdown and reduces sink speed versus free fall.

### Engine cut-off at contact

- **Scripted throttleable profile with shutdown delay:** touchdown occurs
  while the engine is on, `engine_on_at_touchdown=True`, and remaining
  propellant equals initial mass minus the integrated pre-contact mass flow
  to `1e-12`. At `t >= touchdown` net thrust, throttle, engine-on and mass
  flow are exactly zero, propellant/vehicle mass are frozen, and the state is
  frozen through `max_time`. At one ULP before contact, thrust is `200 N`,
  throttle `0.2`, mass flow `0.1 kg/s`, proving the right-continuous cut-off.
- **Controller-driven flight:** no controller ticks occur at/after contact
  (`max(tick) < touchdown`), the controller is finalized at contact, the
  propulsion source boundary/on-segment ends at touchdown, and the same
  right-continuous zero/frozen outputs hold through the landed phase.
- **Legacy solid motor firing through contact:** with a 20 N burn crossing the
  contact instant, the touchdown metric records engine-on and remaining
  propellant, net thrust is `20 N` one ULP before contact and `0 N` at and
  after contact (a pre-contact solution sample is inserted for the legacy
  linear interpolation), and the frozen state holds to `max_time`. The
  stop-at-contact variant ends at the touchdown time with zero thrust there.
- **Exhaustion:** exhaustion before contact is reported normally
  (`propellant_exhausted=True`, exhaustion time preserved); exhaustion
  scheduled after contact never happens because cut-off freezes propellant and
  leaves `propellant_exhausted=False` / `exhaustion_time=None`.

### Dry tanks and criteria

A dry-tank landing still evaluates full geometry (foot heights, support
polygon, tilt, miss distance, first leg) and criteria. With default criteria a
1 m fall (sink rate ~4.43 m/s) fails the sink-rate check and reports
`success=False` despite `stable=True`; with wide criteria the same dry landing
can succeed. Landing away from the pad fails the miss check and reports
`success=False`.

### Conservation and legacy compatibility

- `add_landing_gear` composes gear mass/CoM/inertia into the rocket dry
  properties after motor addition and yields identical mass properties, CoM
  and inertia whether gear is added before or after the motor and in either
  `tail_to_nose` or `nose_to_tail` orientation; matching orientation flights
  give identical landing time, position and support-polygon margin to `1e-10`.
- Legacy flights without landing gear preserve `flight.landing is None`,
  `flight.touchdown_event is None` and the existing impact state/velocity
  results; the golden regression is unchanged. Existing WP1–WP4 tests remain
  green.

### Plots and prints

Smoke tests for touchdown (including controller-driven flights), body impact
and no-touchdown flights confirm `final_approach`, `throttle`, `gimbal` and
`support_polygon` plot files are written when prerequisites exist and raise
clear errors when not (`support_polygon` without contact, `gimbal` without a
controller), and `prints.landing.all()` reports outcome, success, support
polygon margin, criteria table and `N/A` fields for absent values.

## 4. Known limitations (documented, by design)

- Landing surface is an infinite horizontal plane at
  `environment.elevation + pad.height`; finite pad edges and terrain are
  deferred.
- Legs are rigid and contact is instantaneous: no compression, bounce,
  friction, leg loads or reuse-damage metrics.
- Tip-over is a static geometric support-polygon check; no post-contact
  toppling/sliding dynamics.
- Airframe crash geometry is a conservative capsule derived from nozzle/aft
  to nose tip swept by the rocket radius; appendages/fins are not modelled
  individually.
- Landing configuration is not part of `to_dict`/`from_dict` serialization.
- Real landing-gear dimensions, mass properties, leg compliance and qualified
  landing criteria await vehicle-team data.
