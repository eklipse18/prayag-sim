# Throttle core and powered landing: Phase 1 design

**Project:** Prayag Aerospace reusable launch vehicle simulation software
**Phase:** 1 — scripted restartable/throttleable plant
**Baseline:** RocketPy `v1.14.0`, commit `d703905101a7019ef54cc455af28d2dcff6b5dc2`
**Branch:** `prayag/throttle-core`

> **Data status:** no real Prayag hot-fire data or qualified vehicle mass-property
> configurations are available in this repository yet. The supplied engine maps,
> hot-fire CSVs and vehicle configurations under `data/engines/`,
> `data/hotfire/` and `data/vehicles/` are clearly marked synthetic placeholders.
> They exercise the complete data contract and workflow; they are not qualified
> performance data. Replace them by repeating the documented fit pipeline with
> measured hot-fire files and vehicle/propulsion inputs.

## 1. Scope and non-goals

Phase 1 turns RocketPy into a simulator for **one restartable, throttleable
engine driven by a known schedule**. It provides physically consistent live
thrust, mass flow, propellant mass, centre of mass and inertia, correct
engine-on/off/restart/coast/exhaustion behaviour, and bit-compatible legacy
RocketPy motor behaviour.

Not included in Phase 1:

- sampled controllers, actuators, slew limits, thrust lag and closed-loop control;
- TVC/gimbal, RCS, landing gear, touchdown, tip-over and landing metrics;
- GNC, mission scenarios and Monte Carlo studies;
- multi-motor rockets, clusters and separate descent motors;
- tank pressurisation, slosh, tank drain CoM motion and pump/feed dynamics;
- start/stop transients beyond fixed ignition and shutdown delays;
- serialization (`to_dict`/`from_dict`) of the new motor or throttle profile;
- plots beyond the fit/validation reports and trajectory summary.

## 2. Public workflow

```python
from rocketpy import (
    Environment,
    EngineModel,
    Flight,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
)

engine = EngineModel.from_json("data/hotfire/fitted/engine_300N_throttleable_map.json")
motor = ThrottleableMotor(
    engine=engine,
    dry_mass=2.5,
    dry_inertia=(0.05, 0.05, 0.01),
    nozzle_radius=0.0126,
    center_of_dry_mass_position=0.15,
    propellant_initial_mass=2.0,
    propellant_residual_mass=0.3,
    propellant_center_of_mass_position=0.55,
    propellant_inertia=(0.08, 0.08, 0.02),
)
rocket = Rocket(...)
rocket.add_motor(motor, position=0.0)

profile = ThrottleProfile.from_commands(
    [
        (0.0, True, 1.0),  # 100 % ascent burn
        (1.5, False, 0.0),  # cut-off
        (3.0, True, 0.55),  # 55 % landing/restart burn
        (4.0, False, 0.0),  # cut-off
    ],
    engine=engine,
    usable_propellant=motor.usable_propellant,
)

flight = Flight(
    rocket=rocket,
    environment=environment,
    rail_length=1.0,
    inclination=90.0,
    heading=0.0,
    simulation_mode="3 DOF",  # or "6 DOF"
    throttle_profile=profile,
)
```

`Flight(throttle_profile=...)` is required for a `ThrottleableMotor` and is
rejected for legacy motors. `equations_of_motion="solid_propulsion"` is
rejected for throttleable motors. Supported Phase-1 paths are 3-DOF, standard
6-DOF (`u_dot_generalized`) and both rail phases. Legacy `u_dot` and parachute
equations remain unchanged and unsupported for the new motor.

## 3. Engine model

`rocketpy/motors/engine_model.py` stores a piecewise-linear steady-state map
over throttle command `u`:

- `F_vac(u)`: vacuum thrust, N;
- `mdot(u)`: propellant mass flow, kg/s;
- `Isp_vac(u) = F_vac(u) / (g0 mdot(u))`, derived, s;
- `A_e`: nozzle exit area, m²;
- `u_min`, `u_max`: allowed command bounds;
- fixed `ignition_delay_s` and `shutdown_delay_s`;
- test reference pressure for provenance.

Flight thrust is ambient corrected at the commanded throttle:

```text
F(u, p_amb) = max(F_vac(u) - p_amb A_e, 0)
```

The clamp is defensive and flags the operating point through the zero-thrust
drag gate; flow separation is not modelled. Throttle requests outside
`[u_min, u_max]` or outside the fitted points raise `ValueError`; there is no
silent extrapolation.

### Engine map JSON contract

The map schema is `prayag.engine_model/1`:

| Field | Meaning |
|---|---|
| `name` | Engine name |
| `throttle_points` | Ascending throttle commands, fractions of rated command |
| `vacuum_thrust_N` | Vacuum thrust at each point |
| `mass_flow_rate_kg_s` | Mass flow at each point |
| `exit_area_m2` | Nozzle exit area for ambient correction |
| `min_throttle`, `max_throttle` | Allowed command bounds |
| `ignition_delay_s`, `shutdown_delay_s` | Fixed timing delays |
| `reference_pressure_Pa` | Test-site ambient pressure for provenance |
| `metadata` | Fit method, source CSV path/SHA-256, data status and provenance |

`EngineModel.to_json`, `from_json`, `to_dict` and `from_dict` implement this
contract. The fitted map files are in `data/hotfire/fitted/`.

### Hot-fire CSV contract

Required channels:

| Channel | Unit | Meaning |
|---|---|---|
| `time_s` | s | strictly increasing test time |
| `command_on` | bool | valve/ignition command |
| `throttle_cmd` | fraction | commanded throttle while on |
| `thrust_N` | N | measured ambient net thrust |

Optional channels:

| Channel | Unit | Use |
|---|---|---|
| `mdot_kg_s` | kg/s | measured mass flow; fit flags `measured` |
| `propellant_mass_kg` | kg | tank mass; slope gives `measured_from_tank_slope` |
| `ambient_pressure_Pa` | Pa | otherwise used as test reference pressure |
| `chamber_pressure_Pa`, `tank_pressure_Pa` | Pa | provenance/diagnostics only |

If neither mass-flow channel exists, fitting requires an `Isp_vac(u)` map and
flags mass flow as `estimated_from_isp`. The fit script uses the last portion
of each constant-throttle dwell (default: last 50%) as the steady window,
averages repeated dwells, writes per-point residuals and source SHA-256, and
fails the residual gate when RMS residual exceeds 3% of reading by default.

Reproduce the placeholder workflow with:

```bash
python scripts/make_synthetic_hotfire.py
python scripts/fit_engine_model.py --help
python scripts/validate_engine_model.py --help
```

## 4. Throttle profile

`rocketpy/motors/throttle_profile.py` realizes `(time, on, throttle)` commands
into constant-throttle engine-on segments:

- before the first command, the engine is off;
- an ignition command becomes effective after `ignition_delay_s`;
- throttle changes while on are immediate;
- a shutdown command becomes effective after `shutdown_delay_s`;
- no propellant is consumed during delays;
- the final state is held unless an explicit off command is supplied;
- command times must be strictly increasing;
- off commands must have zero throttle;
- effective transitions cannot overlap or go backwards.

For every on-segment `k`, mass flow is constant and prefix sums give exact
analytic propellant accounting:

```text
P_(k+1) = P_k + mdot(u_k) (t_(k+1) - t_k)
propellant_used(t) = P_k + mdot(u_k) (t - t_k)
```

If a segment would exceed usable propellant, the profile truncates it at the
exact crossing time, records `propellant_exhausted` and `exhaustion_time`, and
keeps the engine off afterwards. Queries use binary search and are `O(log N)`;
no `Function` objects are rebuilt during integration.

Boundary state is right-continuous: at an effective transition time, queries
return the new state. Flight adds these boundaries as time nodes so no adaptive
step straddles a thrust/mass-flow discontinuity. Profile outputs use an
additional one-ULP pre-boundary sample for `throttle`, `engine_on` and
`mass_flow_rate`; this preserves step discontinuities in output splines. Mass
and propellant outputs use the solution time grid.

## 5. Throttleable motor and lumped propellant model

`rocketpy/motors/throttleable_motor.py` owns:

- engine model;
- motor dry mass/inertia and dry CoM position;
- total loaded propellant mass `propellant_initial_mass`;
- unusable residual `propellant_residual_mass`;
- usable propellant `propellant_initial_mass - propellant_residual_mass`;
- fixed propellant CoM in motor coordinates;
- initial propellant inertia about the propellant CoM.

The Phase-1 lumped model assumptions are:

1. propellant CoM remains fixed at `propellant_center_of_mass_position`;
2. propellant inertia scales linearly with remaining propellant mass fraction:
   `I_prop(t) = I_prop0 m_prop(t) / m_prop(0)`;
3. motor/vehicle CoM is the weighted average of dry and remaining propellant;
4. total mass is rocket dry mass + motor dry mass + remaining propellant;
5. inside a constant-throttle segment, `mdot` is constant, so
   `dm_prop/dt = -mdot`, `d²m_prop/dt² = 0`, and CoM/inertia derivatives are
   closed form.

These are configuration inputs and are the main fidelity gap until tank-level
modelling is added. Residual propellant is included in `propellant_mass_at`
and therefore in final mass properties.

## 6. Live vehicle properties

`Rocket` gains profile-aware helpers while legacy `Function` paths remain
untouched:

- `is_throttleable`;
- `total_mass_at(t, profile)`;
- `total_mass_flow_rate_at(t, profile)`;
- `total_mass_second_derivative_at(t, profile)`;
- `center_of_mass_at(t, profile)`;
- `com_to_cdm_at`, `com_to_cdm_dot_at`, `com_to_cdm_ddot_at`;
- `get_inertia_tensor_at_time(t, profile)`;
- `get_inertia_tensor_derivative_at_time(t, profile)`;
- `propellant_mass_at(t, profile)`.

For legacy motors these helpers dispatch to the original precomputed functions,
so outputs remain unchanged. The golden regression corpus in
`tests/fixtures/regression/golden_legacy_v1_14_0.json` was generated from the
pristine v1.14.0 commit and is checked by `tests/regression/test_legacy_golden.py`.

## 7. Flight integration

Phase-1 RHS evaluation uses the single seam:

```python
net_thrust, mass_flow_rate, ambient_pressure = flight._propulsion_at(t, z)
```

It is currently implemented from the immutable `ThrottleProfile`. Phase 2 can
replace this source with achieved controller commands without changing the
mass/thrust equations. The thrust application site remains along body `+z`;
gimbal vector application and moments are deliberately left for Phase 2.

For throttleable flights, `Flight`:

- validates that the profile belongs to the rocket motor;
- inserts profile boundaries and exhaustion time as time nodes;
- uses live thrust/mass flow in `udot_rail1`, `udot_rail2`,
  `u_dot_generalized_3dof` and `u_dot_generalized`;
- selects power-on drag only when instantaneous net thrust is positive;
- selects power-off drag during coast, delayed ignition gaps and zero-thrust
  clamped-on operation;
- records `propellant_exhausted` and `exhaustion_time`;
- continues unpowered after exhaustion;
- exposes `throttle`, `engine_on`, `propellant_mass`, `mass_flow_rate`,
  `vehicle_mass` and live `net_thrust` outputs.

Legacy flights continue using the original motor burn-window logic and output
construction. Basic legacy print and flight-plot paths are kept functional for
throttleable flights; the energy, center-of-pressure and stability plots use
the live mass properties or the effective last-powered time. Rocket-level
mass/thrust plots that require a throttle profile are outside the Phase-1
minimal plotting scope; use the flight outputs and fit/demo plots instead. Map,
animation and other optional plot paths are not exhaustively validated in
Phase 1.

## 8. Feasibility check

`rocketpy/motors/feasibility.py` evaluates:

```text
T_min = F(u_min, p_amb)
T_max = F(u_max, p_amb)
W = m_landing g
feasible iff T_min <= W <= T_max
```

When `T_min >= W`, the result explicitly flags that the vehicle cannot throttle
below its own weight for steady descent and requires hoverslam or ballast. The
placeholder report is generated by:

```bash
python scripts/check_feasibility.py
```

It loads the 250 N, 300 N and 2.5 kN engine/vehicle configurations and includes
the required 2.5 kN / 20% floor light-landing-mass case.

## 9. Validation and reports

- Engine fit reports, residuals and plots: `data/hotfire/fitted/*fit_report*`.
- Engine model validation: `data/hotfire/fitted/*validation*`.
- Hover feasibility: `data/hotfire/fitted/feasibility_report.*`.
- Demo output: `data/hotfire/fitted/demo_throttle_core_summary.*` and
  `demo_throttle_core_trajectory.png`.
- End-to-end demo: `scripts/demo_throttle_core.py`.
- Phase 1 validation summary: `docs/validation/phase1-validation.md`.

The demo verifies 3-DOF and 6-DOF scripted flights with a 100% burn, coast and
55% restart, ending in the air, with exact-at-solver-node thrust comparison and
propellant closure below 0.1%.

## 10. Phase-2 hand-off

Phase 2 should start from this plant and replace only the command source:

1. keep `_propulsion_at(t, z)` as the propulsion lookup seam;
2. supply achieved zero-order-held controller commands at control ticks;
3. add actuator limits/slew/lag and optional first-order thrust response;
4. use the recorded synthetic step-response diagnostics for actuator
   identification, but do not treat them as hardware data;
5. add gimbal/TVC moments at the body-`+z` thrust application site;
6. add landing gear/touchdown events and landing metrics;
7. replace placeholder mass properties and engine maps with qualified data.

The time-node and post-processing approach demonstrated here is directly
extensible to sampled controllers. The regression corpus and CI workflow guard
legacy behaviour during those changes.