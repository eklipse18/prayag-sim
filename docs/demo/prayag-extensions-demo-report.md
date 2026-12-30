# Prayag RocketPy extension demo — results report

**Date:** 24 December 2026  
**Branch / commit:** `prayag/throttle-core` / `661cb8e` (not pushed)  
**Environment:** Python 3.12.16, NumPy 2.5.5, RocketPy v1.14 fork + WP1–WP5  
**Run manifest:** [`data/demo/manifest.json`](../../data/demo/manifest.json)  
**Plan:** [`prayag-extensions-demo-plan.md`](prayag-extensions-demo-plan.md)

> **Synthetic placeholders only.** All engine maps, hot-fire data, vehicle
> mass/geometry, landing-gear dimensions and scenario inputs used here are
> synthetic, unqualified placeholders. This demo exercises software behaviour;
> it is **not** Prayag hardware validation. No synthetic data files were
> modified for this run.

## At a glance

| Item | Result |
|---|---|
| Demo status | **PASS** — 5 of 5 scenes, every embedded check `True` |
| Primary plant | 300 N hop demonstrator + fitted 300 N throttleable map (synthetic) |
| Scripted two-burn flight | 3-DOF and 6-DOF, 111.033 m max AGL, closure 3.3e-15 % |
| Closed-loop/TVC/RCS | 50 Hz, 60 ticks, throttle saturation and RCS clipping observed; RCS hold cuts final rate from 0.5385 to 0.00055 rad/s |
| Nominal powered landing | Touchdown at 9.3987 s; sink 1.0038 m/s, tilt 0.00°, miss 0.0068 m; `success=True` |
| Landing variants | Free-fall, off-pad, 10° tilt, body impact and tip-over boundary all fail as intended; 0.8 kg gear mass check passes |
| Verification | 247 focused tests; 3157 passed / 62 skipped full suite; golden 1 passed; doctests 47 passed / 1 skipped; Ruff clean |
| Raw results | [`data/demo/demo_summary.md`](../../data/demo/demo_summary.md) |

## 1. Purpose and scope

This report summarises the end-to-end demonstration of the WP1–WP5 extension
chain on `prayag/throttle-core`: fitted throttleable engine → live mass
properties → scripted and sampled control → TVC/RCS → touchdown, cut-off and
landing metrics → verification.

The demonstration is deliberately bounded:

- It is a synthetic-plant software demo, not a hardware or flight-qualified
  validation.
- The powered landing is a terminal 6-DOF approach starting 10 m above the pad
  with vertical-speed throttle feedback. It is **not** a complete autonomous
  launch-to-landing mission; there is no launch guidance, lateral guidance,
  navigation, sensor model or state estimator.
- Legacy solid-motor and scripted paths remain guarded by the golden
  regression and full test suite.

## 2. What the demo exercises

| Work package | Capability demonstrated | Run evidence |
|---|---|---|
| WP1 | Fitted throttleable engine map, ambient correction, feasibility and hover-window flags | 20/50/100 % map points; three feasible configurations; 2.5 kN / 25 kg flagged |
| WP2 | Scripted `ThrottleProfile`, `ThrottleableMotor`, live mass properties, drag gating and propellant bookkeeping | 3-DOF/6-DOF two-burn flights match thrust to 2.8e-14 N and close propellant to 3.3e-15 % |
| WP3 | Per-flight sampled controller, bounded/slew/lagged actuators and achieved-command logging | 50 Hz controller with 60 on-grid ticks, 14 throttle-saturation ticks and engine ignition/shutdown transitions at 0.080/0.810 s |
| WP4 | Gimbal TVC forces/moments and clipped, deadbanded RCS body torque | Gimbal command 0.0699 rad tracked to 0.0679 rad; 1.0 N m RCS command clipped to 0.5 N m; RCS hold arrests coast-rate |
| WP5 | Landing gear, pad/elevation, touchdown/body-impact detection, engine cut-off, frozen landed phase, metrics, stability and criteria | Nominal touchdown `success=True`; five variant cases cover free-fall, off-pad, tilt, body impact and static tip-over boundary |
| Legacy safety | Legacy motors, scripted profiles and air-brake controller remain untouched | Golden legacy regression 1 passed; full suite green; no data changes |

## 3. Demo setup

| Item | Value |
|---|---|
| Vehicle / engine | `data/vehicles/vehicle_300N_hop_100m.json`; `data/hotfire/fitted/engine_300N_throttleable_map.json` |
| Vehicle mass build-up | Rocket 5.0 kg + motor 2.5 kg + propellant 2.0 kg = 9.5 kg initial; residual 0.3 kg; usable 1.7 kg |
| Configured landing mass | 8.0 kg in config (feasibility check); live inert + residual is 7.8 kg |
| Environment | 500 m elevation, 17.3°/78.5°, gravity 9.80665 m/s² |
| Pad | (0, 0), height 0.5 m above ground, surface altitude 500.5 m |
| Landing gear | 4 legs, 0.70 m length, 0.20 m foot radius, body mount (0, 0, 0.5) m; massless in flight |
| Criteria | Sink ≤ 2.0 m/s, lateral ≤ 0.5 m/s, tilt ≤ 8.0°, miss ≤ 0.5 m |
| Nominal descent | 10 m initial foot clearance, `vz=-1.2 m/s`; 50 Hz controller `throttle = 0.38 + 0.15(-1.2 - vz)`; DOP853, `max_time=12 s`, `continue_after_touchdown=True` |

Input hashes in the manifest: vehicle config
`c66229989476a4da526d3a069b9e1bdcdff31c978a1e0651cf744f42fd0fa2a2`;
engine config
`6a680d532aca924bb26614935dad0b38d489a896b7775d4c68e124901e930905`.

## 4. Results

### 4.1 Engine map and feasibility

Placeholder 300 N map at 101 325 Pa reference pressure (T/W uses the configured
8.0 kg landing mass):

| Throttle | Vacuum thrust (N) | Sea-level net thrust (N) | Mass flow (kg/s) | Isp vac (s) | T/W at 8 kg |
|---:|---:|---:|---:|---:|---:|
| 0.20 | 70.19 | 19.52 | 0.03112 | 230.0 | 0.25 |
| 0.50 | 199.98 | 149.32 | 0.08866 | 230.0 | 1.90 |
| 1.00 | 350.68 | 300.02 | 0.15547 | 230.0 | 3.82 |

Ignition and shutdown delays are 0.08 s and 0.05 s.

| Feasibility case | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible |
|---|---:|---:|---:|---:|---|
| Validated 250 N placeholder | 10.00 | 98.07 | 50.04 | 249.98 | yes |
| 300 N hop placeholder | 8.00 | 78.45 | 19.52 | 300.02 | yes |
| 2.5 kN sounding placeholder | 95.00 | 931.63 | 338.43 | 2500.38 | yes |
| 2.5 kN at 25 kg override | 25.00 | 245.17 | 338.43 | 2500.38 | **no — flagged** |

The 2.5 kN / 25 kg case is correctly flagged: minimum-throttle thrust
(338.43 N) exceeds landing weight (245.17 N); its minimum hoverable mass is
about 34.5 kg, so steady descent at 25 kg would need ballast or a hoverslam.
For the hop vehicle, `landing_mass_kg=8.0` is used in the check while the live
inert + residual mass is 7.8 kg; both are recorded in
[`engine_feasibility.json`](../../data/demo/engine_feasibility.json).

### 4.2 Scripted two-burn propulsion (existing Phase 1 demo)

`scripts/demo_throttle_core.py` ran into `data/demo/scripted/`: 100 % burn
from 0.08–1.55 s, coast, 55 % restart from 3.08–4.05 s, shutdown, end at
5.5 s in the air.

| Mode | Max AGL (m) | Final AGL (m) | Final v_z (m/s) | Max thrust error (N) | Propellant closure (%) |
|---|---:|---:|---:|---:|---:|
| 3 DOF | 111.033 | 111.033 | 11.4904 | 0.000e+00 | 3.27e-15 |
| 6 DOF | 111.033 | 111.033 | 11.4904 | 2.84e-14 | 3.27e-15 |

The 3-DOF sizing benchmark passed: 5 runs, median 0.0096 s, max 0.0098 s
(target < 0.2 s). Artifacts:
[`trajectory plot`](../../data/demo/scripted/demo_throttle_core_trajectory.png),
[`summary JSON`](../../data/demo/scripted/demo_throttle_core_summary.json),
[`summary Markdown`](../../data/demo/scripted/demo_throttle_core_summary.md).

### 4.3 Closed-loop control, TVC and RCS

The 1.2 s 6-DOF controller flight excites every command channel with 50 Hz
controller ticks and rate/lag-limited actuators.

| Metric | Value |
|---|---:|
| Controller rate / committed ticks / last tick | 50 Hz / 60 / 1.18 s |
| Max tick-grid residual | 1.42e-16 s |
| Engine effective-on transition (ignition then shutdown delay) | 0.08004 s; 0.81006 s |
| Max commanded / achieved throttle | 1.250 / 0.688 |
| Throttle saturation ticks | 14 |
| Max commanded / achieved gimbal (rad) | 0.0699 / 0.0679 |
| Max achieved / applied RCS torque (N m) | 1.000 / 0.500 |
| RCS clip ticks | 34 |
| Active-flight max / final angular rate (rad/s) | 2.478 / 2.325 |
| Axial baseline max angular rate (rad/s) | 0.000 |

The active flight is a **command/response excitation test, not an attitude-
controlled flight**: its open-loop throttle/gimbal/RCS schedule intentionally
tilts the body (89.4° by 1.2 s). The separate engine-off coast test isolates
attitude authority:

| Coast attitude case | Final angular rate (rad/s) | Final tilt (deg) |
|---|---:|---:|
| With RCS attitude hold | 0.00055 | 0.007 |
| Without RCS | 0.53852 | 57.282 |

Both start at 0.5385 rad/s and 0° tilt. Commands saturate and clip as
configured, the axial baseline stays exactly upright, and RCS hold reduces
final rate to 0.1 % of the uncontrolled case.

![Control, TVC and RCS response](../../data/demo/control_tvc_rcs.png)

Artifacts: [`control_tvc_rcs.json`](../../data/demo/control_tvc_rcs.json),
[`control_tvc_rcs.png`](../../data/demo/control_tvc_rcs.png).

### 4.4 Nominal powered landing

The vehicle descends from 10 m minimum foot clearance and touches down
successfully under the vertical-speed feedback controller:

| Metric | Value |
|---|---:|
| Outcome / success | `touchdown` / `True` |
| Touchdown time | 9.398655 s |
| Touchdown position (x, y, z) | (0.006754, -0.000001, 500.997919) m |
| Sink rate / lateral speed | 1.003840 m/s / 0.001395 m/s |
| Tilt / miss distance | 0.00000° / 0.006754 m |
| Support-polygon margin | 0.141421 m |
| Stable / tip-over | `True` / `False` |
| First contact leg / contact legs | 0 / [0, 1, 2, 3] |
| Foot impact speeds | 1.003841 m/s on all four legs |
| Engine on at touchdown | `True` |
| Propellant remaining | 1.425700 kg (vehicle mass 8.925700 kg) |
| Final simulated time / post-contact controller ticks | 12.0 s / 0 |

All four default criteria pass with positive margin:

| Criterion | Limit | Metric | Margin | Pass |
|---|---:|---:|---:|---|
| Sink rate | 2.000 m/s | 1.0038 m/s | 0.9962 m/s | yes |
| Lateral speed | 0.500 m/s | 0.0014 m/s | 0.4986 m/s | yes |
| Tilt | 8.000° | 0.0000° | 8.0000° | yes |
| Miss distance | 0.500 m | 0.0068 m | 0.4932 m | yes |

Engine cut-off and frozen landed phase (thrust wrapper sampled at one ULP
before contact, at contact and at final time):

| Time point | Time (s) | Net thrust (N) | Engine on | Throttle | Mdot (kg/s) | Propellant (kg) | z (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| One ULP before contact | 9.398655034074883 | 87.6184 | 1 | 0.3506 | 0.06001 | 1.425700 | 500.997919 |
| At contact | 9.398655034074885 | 0.0000 | 0 | 0.0000 | 0.00000 | 1.425700 | 500.997919 |
| Final time | 12.000000 | 0.0000 | 0 | 0.0000 | 0.00000 | 1.425700 | 500.997919 |

The result records `engine_on_at_touchdown=True` (the engine is still firing
when the feet reach the surface); the propulsion wrapper then cuts thrust,
throttle, mass flow and engine-on state to zero from contact onward. The
one-ULP-before-contact sample remains burning, altitude and propellant stay
frozen through 12 s, no controller ticks occur after contact, and
`flight.touchdown_event is landing.event`. Artifacts:
[`landing_nominal.json`](../../data/demo/landing_nominal.json),
[`landing_nominal_print.txt`](../../data/demo/landing_nominal_print.txt).

![Final approach](../../data/demo/landing_final_approach.png)

![Throttle history and contact cut-off](../../data/demo/landing_throttle.png)

![Support polygon and CoM projection](../../data/demo/landing_support_polygon.png)

### 4.5 Negative, boundary and mass-property cases

| Case | Outcome | First leg | Sink (m/s) | Tilt (deg) | Miss (m) | Margin (m) | Stable | Criteria | Success |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| Drag-free drop from 10 m | touchdown | 0 | 14.00 | 0.00 | 0.00 | 0.141 | True | False | False |
| Off-pad by 2.5 m | touchdown | 0 | 1.04 | 0.00 | 2.50 | 0.141 | True | False | False |
| 10° tilt, three legs | touchdown | 0 | 6.26 | 10.00 | 0.00 | 0.110 | True | False | False |
| Short legs, body impact | `body_impact` | None | 6.10 | 0.00 | 0.00 | 0.141 | True | False | False |
| Static tip-over boundary | touchdown | 0 | 1.98 | 0.00 | 0.00 | 0.000 | False | True | False |

- **Analytic drop:** touchdown time 1.428086981 s and speed 14.004749 m/s match
  `sqrt(2h/g)` and `sqrt(2gh)` to 2.2e-15 s and 2.3e-14 m/s; only the sink
  criterion fails.
- **Off-pad:** misses by 2.5000 m; only the miss criterion fails.
- **10° tilt:** lowest leg (0) contacts first at the surface while the other
  two feet are 0.1042 m above it; tilt metric is exactly 10°, failing tilt
  (and sink).
- **Body impact:** legs shortened from the 0.55 m body/foot tie length to
  0.45 m; body impact occurs at 0.6225 s with all feet still 0.100 m above the
  surface. No touchdown time/position/contact leg is populated.
- **Static boundary:** CoM projection lies exactly on the support-polygon
  edge (margin 0.0), so `stable=False`, `tip_over=True` and `success=False`
  even though every numeric landing criterion passes.

Landing-gear mass-property composition (static check, no flight):

| Quantity | Massless gear | 0.8 kg gear |
|---|---:|---:|
| Rocket dry mass (kg) | 7.500000 | 8.300000 |
| Dry CoM body z (m) | 0.250000 | 0.206627 |
| Dry I11 (kg m²) | 0.387500 | 0.549886 |
| Dry I33 (kg m²) | 0.090000 | 0.122000 |
| Initial total mass (kg) | 9.500000 | 10.300000 |
| Initial CoM body z (m) | 0.313158 | 0.273301 |

All gear-mass composition checks pass. Artifact:
[`landing_variants.json`](../../data/demo/landing_variants.json).

## 5. Verification

Run on the same day against the unchanged `prayag/throttle-core` HEAD
`661cb8e`:

| Check | Result |
|---|---|
| Focused WP1–WP5 test set | 247 passed in 5.72 s |
| Full pytest suite | 3157 passed, 62 skipped in 135.60 s |
| Legacy golden regression | 1 passed (v1.14.0 golden outputs unchanged) |
| Doctests | 47 passed, 1 skipped |
| Ruff check / format | clean; 391 files already formatted |

The focused set covers engine model/motor/profile/tank, TVC/RCS, landing gear,
landing simulation, throttle-core, TVC/RCS integration, touchdown and
feasibility configurations. The 62 skipped full-suite tests are the same
pre-existing optional/environment skips as the WP5 baseline. Verification
metadata is stored in
[`verification.json`](../../data/demo/verification.json) and repeated inside
[`manifest.json`](../../data/demo/manifest.json). `uv.lock` remains untracked.

## 6. Interpretation and limitations

- **All results are synthetic-plant software evidence.** They show the
  software chain behaves consistently and hits its intended mechanics; they do
  not validate Prayag engine performance, vehicle mass properties or gear
  geometry.
- **The landing scene is terminal approach, not an autonomous mission.** It
  starts 10 m above the pad with known state and vertical-speed throttle
  feedback only; no lateral guidance, navigation or sensor errors are present.
- **The configured landing mass and live mass differ.** Feasibility uses
  `landing_mass_kg=8.0`; live inert + residual is 7.8 kg. The landing run
  drains propellant from 2.0 kg to 1.4257 kg remaining at contact, so mass is
  8.9257 kg at touchdown.
- **Contact is first-touch kinematics, not compliant dynamics.** The 6-DOF
  landing cut-off wrapper stops propulsion at contact and freezes the landed
  phase; leg compliance, bounce, sliding and tip-over dynamics after contact
  are out of scope.
- **Static stability only.** The support-polygon check flags boundary and
  unstable contacts, but no dynamic tip-over trajectory is integrated.
- **RCS is quasi-static torque authority.** It has clipping and deadband but
  no valve delay, plume interaction or servo dynamics.
- **Leg mass is zero in the flight scene.** Gear mass/CoM/inertia composition
  is verified separately with a static 0.8 kg check.
- **Not pushed and not committed** as part of this demo task; the branch is
  still at `661cb8e` with demo files left for review.

## 7. Next steps

1. Replace placeholder engine maps, mass properties and gear geometry with
   qualified hot-fire and vehicle data, then rerun the demo and test suite.
2. Add a closed-loop lateral/attitude landing guidance scenario and sensor
   error injection if a mission-level demonstration is needed.
3. Extend the contact model with leg compliance/bounce and dynamic tip-over
   only after gear structural data is available.
4. Coordinate the `landing_mass_kg` config field with live inert + residual
   mass when real mass budgets arrive.
5. Add the demo script run to CI or a scheduled verification job if generated
   artifacts should be continuously refreshed.

## Appendix A — Artifact catalogue

Base directory: `data/demo/`.

| Artifact | Description |
|---|---|
| [`manifest.json`](../../data/demo/manifest.json) | Run metadata, commit, Python/NumPy versions, input hashes, artifact index, verification |
| [`demo_summary.md`](../../data/demo/demo_summary.md) | Raw results summary generated by the demo script |
| [`engine_feasibility.json`](../../data/demo/engine_feasibility.json) | Engine map points, vehicle masses and feasibility results |
| [`scripted/demo_throttle_core_summary.json`](../../data/demo/scripted/demo_throttle_core_summary.json) | Two-burn scripted demo metrics |
| [`scripted/demo_throttle_core_trajectory.png`](../../data/demo/scripted/demo_throttle_core_trajectory.png) | Scripted trajectory, thrust and propellant plot |
| [`control_tvc_rcs.json`](../../data/demo/control_tvc_rcs.json) | Control/actuator/TVC/RCS metrics and checks |
| [`control_tvc_rcs.png`](../../data/demo/control_tvc_rcs.png) | Command vs achieved throttle/gimbal/RCS and coast hold |
| [`landing_nominal.json`](../../data/demo/landing_nominal.json) | Nominal landing, criteria, cutoff samples and checks |
| [`landing_final_approach.png`](../../data/demo/landing_final_approach.png) | Altitude above surface and velocity history |
| [`landing_throttle.png`](../../data/demo/landing_throttle.png) | Achieved/commanded throttle with contact marker |
| [`landing_support_polygon.png`](../../data/demo/landing_support_polygon.png) | Support polygon, feet, CoM projection and pad centre |
| [`landing_nominal_print.txt`](../../data/demo/landing_nominal_print.txt) | Captured landing summary print |
| [`landing_variants.json`](../../data/demo/landing_variants.json) | Five negative/boundary cases and gear mass check |
| [`verification.json`](../../data/demo/verification.json) | Verification results and commands used |

Reproduce with:

```bash
.venv/bin/python scripts/demo_prayag_extensions.py \
  --output-dir data/demo \
  --verification-json data/demo/verification.json
```
