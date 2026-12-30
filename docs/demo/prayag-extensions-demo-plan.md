# Prayag RocketPy extension demo — plan

**Date:** 2026-12-24  
**Branch:** `prayag/throttle-core` (base commit `661cb8e`)  
**Script:** `scripts/demo_prayag_extensions.py`  
**Output directory:** `data/demo/`  
**Companion report:** [`prayag-extensions-demo-report.md`](prayag-extensions-demo-report.md)

> **Synthetic-data warning.** Every engine map, hot-fire CSV, vehicle mass
> property, landing-gear dimension, environment and scenario parameter used in
> this demo is a **synthetic placeholder**. Nothing here is qualified Prayag
> hardware data, and this demo must not be presented as hardware validation.
> No synthetic engine maps, vehicle configurations or hot-fire data were
> modified to produce the demo.

## 1. Purpose

This demo demonstrates, in one reproducible run, the end-to-end extension chain
added on `prayag/throttle-core`:

```text
fitted throttleable engine
  -> live mass properties while propellant is consumed
  -> scripted and closed-loop control with rate/lag-limited actuators
  -> TVC gimbal and clipped RCS body-torque authority
  -> landing gear / touchdown detection / engine cut-off
  -> landing metrics, static stability and pass/fail criteria
  -> verification of legacy bit-identity and WP1–WP5 tests
```

It is intended for internal review and stakeholder demonstration of the
software capabilities. It is **not** a complete autonomous launch-to-landing
mission demonstration: the powered landing scene starts in 6-DOF free flight at
10 m minimum foot clearance above the pad and uses only vertical-speed-feedback
throttle guidance. There is no active launch guidance, lateral guidance,
navigation, sensor model, state estimator or flight-qualified GNC in the loop.

## 2. Scope and non-goals

### In scope

- Verify the fitted placeholder 300 N throttleable engine map at 20 %, 50 % and
  100 % throttle, including sea-level net thrust, mass flow, vacuum Isp and
  configured-landing-weight thrust-to-weight ratio.
- Verify throttle/hover feasibility flags for the three placeholder vehicle
  configurations, including a flagged 2.5 kN / 25 kg light-mass case.
- Re-run the existing scripted two-burn propulsion demo in 3-DOF and 6-DOF.
- Demonstrate per-flight sampled control with bounded/lagged actuators,
  throttle saturation, engine ignition/shutdown delay transitions, gimbal
  command tracking and RCS torque clipping.
- Demonstrate an engine-off RCS attitude-hold recovery against a no-RCS
  baseline.
- Demonstrate a powered 6-DOF descent onto a raised pad with synthetic
  four-leg landing gear, touchdown detection, instantaneous engine cut-off,
  frozen post-contact phase, landing metrics, support-polygon stability and
  landing criteria.
- Exercise negative, boundary and analytic cases: drag-free 10 m unpowered
  drop, 2.5 m pad miss distance, 10° tilt, shortened-leg body impact and a
  support-polygon boundary tip-over; plus a static landing-gear mass-property
  composition check.
- Record verification evidence (focused tests, full pytest suite, golden legacy
  regression, doctests and Ruff) alongside the generated artifacts.

### Out of scope

- Real Prayag hardware validation or qualification.
- Full autonomous launch-to-landing flight, GNC design or sensor/state
  estimation.
- Aerodynamic/terrain/wind modelling beyond the placeholder 300 N vehicle and
  fixed demo environment.
- Compliant leg dynamics, bounce, leg compression or post-touchdown sliding.
- RCS plume/valve dynamics; the RCS is a quasi-static clipped torque model.
- Leg structural mass in flight for the powered-landing scene (the flight gear
  is massless; mass properties are checked separately in a static composition
  case).
- Updating synthetic data, committing `uv.lock`, or pushing the branch.

## 3. Fixed synthetic inputs and scenario setup

### Primary engine and vehicle

| Item | Value |
|---|---|
| Vehicle config | `data/vehicles/vehicle_300N_hop_100m.json` |
| Fitted engine config | `data/hotfire/fitted/engine_300N_throttleable_map.json` |
| Vehicle placeholder | 100 m hop demonstrator |
| Engine placeholder | 300 N throttleable engine, 20 % floor |
| Throttle range | 0.20–1.00 |
| Ignition / shutdown delay | 0.08 s / 0.05 s |
| Rocket dry mass | 5.0 kg |
| Motor dry mass | 2.5 kg |
| Initial propellant / residual | 2.0 kg / 0.3 kg (1.7 kg usable) |
| Configured `landing_mass_kg` | 8.0 kg |
| Live inert + residual mass | 7.8 kg (5.0 + 2.5 + 0.3) |
| Initial total mass (no gear) | 9.5 kg |

The configured `landing_mass_kg` of 8.0 kg is used by the feasibility check.
The live vehicle mass after propellant consumption is 7.8 kg when only
residual propellant remains, because the config's `landing_mass_kg` and the
mass build-up are not identical. Both values are reported in the demo output.

### Environment, pad and landing gear

| Item | Value |
|---|---|
| Site latitude / longitude | 17.3° / 78.5° |
| Environment elevation | 500.0 m |
| Gravity | 9.80665 m/s² |
| Pad position / height | (0, 0) m / 0.5 m above ground |
| Pad surface | 500.5 m absolute |
| Gear | 4 legs, `leg_length=0.70 m`, `foot_radius=0.20 m`, mount `(0, 0, 0.5)` m |
| Flight gear mass | 0.0 kg (massless; separate static 0.8 kg composition check) |
| Default `LandingCriteria` | sink ≤ 2.0 m/s, lateral ≤ 0.5 m/s, tilt ≤ 8.0°, miss ≤ 0.5 m |

### Measured / scored scenes

1. **Engine map and feasibility** — read-only evaluation of the synthetic
   configurations and the 2.5 kN / 25 kg override check.
2. **Scripted two-burn propulsion** — invokes
   `scripts/demo_throttle_core.py --output-dir data/demo/scripted` to fly
   100 % burn → coast → 55 % restart → shutdown, ending in the air in 3-DOF and
   6-DOF, with thrust/mass consistency and propellant closure checks.
3. **Closed-loop control, TVC and RCS** — 6-DOF controller flight at 50 Hz for
   1.2 s:
   - throttle command schedule includes an out-of-range 1.25 demand (saturates
     to 1.0), 0.35, 0.70 and 0.20, with actuator limits `(0.2, 1.0)`,
     `tau=0.08 s`, `max_rate=2.5 /s`;
   - gimbal X sinusoidal at 1 Hz plus gimbal Y step, actuator limits
     ±0.12 rad, `tau=0.04 s`, `max_rate=0.8 rad/s`;
   - RCS torque commands `(1.0, -0.7, 0.6) N m` during 0.25–0.55 s against
     `max_torque=(0.5, 0.5, 0.5) N m` and 0.05 N m deadband;
   - separate engine-off coast attitude-hold case from 0.5385 rad/s initial
     tip rate, with and without RCS (`max_torque=5.0 N m`, zero deadband).
4. **Nominal powered landing** — 6-DOF DOP853 (`rtol=1e-9`, `atol=1e-11`,
   `max_time_step=0.02 s`), 50 Hz controller, vertical-speed feedback
   `throttle = 0.38 + 0.15 * (-1.2 - vz)`; starts at 10 m minimum foot
   clearance with `vz=-1.2 m/s`, engine on, `continue_after_touchdown=True`,
   `max_time=12 s`.
5. **Landing variants and gear mass check** — five negative/boundary flights
   plus one static mass-property comparison.

## 4. Pass/fail checks

The script exits non-zero if any scene check fails. Checks are stored in the
JSON artifacts under `checks` and `all_checks_passed`.

| Scene | Key checks |
|---|---|
| Feasibility | 3 configured cases feasible; 2.5 kN / 25 kg flagged infeasible |
| Scripted propulsion | 3-DOF and 6-DOF present; ends in air; closure < 0.1 %; thrust error < 1e-4 N; benchmark < 0.2 s |
| Control/TVC/RCS | ticks on 50 Hz grid; ignition/shutdown transitions observed; throttle saturation and RCS clipping observed; active gimbal/RCS excites attitude; axial baseline stays upright; RCS hold cuts final rate to < 50 % of no-RCS and final tilt < 10° |
| Nominal landing | outcome `touchdown`, `success=True`, all criteria pass, stable polygon; engine on at contact then zero thrust/throttle/mdot at and after contact; positive net thrust one ULP before contact; frozen altitude and propellant; zero controller ticks after contact; touchdown event matches result event |
| Variants | 10 m free fall matches analytic time/speed; 2.5 m miss fails only miss criterion; 10° tilt contacts lowest leg first and fails tilt; short-leg body impact has no touchdown/contact leg; boundary CoM margin is zero and unstable; 0.8 kg gear increases mass/CoM/inertia composition as expected |

The result JSONs, print summary, plots, raw Markdown summary and `manifest.json`
(with git commit, Python/NumPy versions, config hashes and synthetic-data flag)
are written under `data/demo/`.

## 5. Planned artifacts

| Artifact | Purpose |
|---|---|
| `data/demo/engine_feasibility.json` | Engine map points and feasibility cases |
| `data/demo/scripted/` | Existing two-burn demo JSON, Markdown and trajectory plot |
| `data/demo/control_tvc_rcs.json`, `control_tvc_rcs.png` | Control/actuator/TVC/RCS results and figure |
| `data/demo/landing_nominal.json` | Nominal landing result, cutoff table and checks |
| `data/demo/landing_final_approach.png` | Altitude and velocity history |
| `data/demo/landing_throttle.png` | Achieved/commanded throttle and contact marker |
| `data/demo/landing_support_polygon.png` | Foot support polygon and CoM projection |
| `data/demo/landing_nominal_print.txt` | Captured `LandingPrints.landing_summary()` text |
| `data/demo/landing_variants.json` | Negative/boundary flights and gear mass check |
| `data/demo/verification.json` | Saved verification summary supplied to manifest |
| `data/demo/demo_summary.md` | Raw-results Markdown summary |
| `data/demo/manifest.json` | Run metadata, input hashes, artifact index and checks |

## 6. Reproduction procedure

Run from `prayag-sim/` with the Python 3.12 virtual environment (Python 3.15 is
not supported for this project's full test suite because `dill` fails):

```bash
.venv/bin/python scripts/demo_prayag_extensions.py \
  --output-dir data/demo \
  --verification-json data/demo/verification.json
```

The verification file is optional; omit it to regenerate the raw summary
without verification text. Re-running the script overwrites generated demo
artifacts in the chosen output directory.

Verification commands:

```bash
.venv/bin/python -m pytest \
  tests/unit/motors/test_engine_model.py \
  tests/unit/motors/test_throttleable_motor.py \
  tests/unit/motors/test_throttle_profile.py \
  tests/unit/motors/test_tank.py \
  tests/unit/motors/test_tank_geometry.py \
  tests/unit/control/test_tvc.py \
  tests/unit/control/test_rcs.py \
  tests/unit/rocket/test_landing_gear.py \
  tests/unit/simulation/test_landing.py \
  tests/integration/simulation/test_throttle_core.py \
  tests/integration/simulation/test_tvc_rcs.py \
  tests/integration/simulation/test_touchdown.py \
  tests/integration/simulation/test_feasibility_configs.py -q --disable-warnings
.venv/bin/python -m pytest tests -q --disable-warnings
.venv/bin/python -m pytest tests/regression -q --disable-warnings
.venv/bin/python -m pytest rocketpy --doctest-modules -q --disable-warnings
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

## 7. Review checklist

- [ ] All five scene statuses report `PASS` in the console and raw summary.
- [ ] `manifest.json` records HEAD `661cb8e` (or the current branch HEAD), the
      synthetic-data flag, config hashes and artifact paths.
- [ ] Report figures and tables match the generated JSON values.
- [ ] Synthetic labels are present on every input and result hand-off.
- [ ] Focused/full tests, golden regression, doctests and Ruff are green.
- [ ] `uv.lock` remains untracked; nothing is pushed.
