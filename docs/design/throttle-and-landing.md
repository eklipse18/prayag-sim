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
- Full WP1–WP5 extension demo (synthetic placeholders): `scripts/demo_prayag_extensions.py` → `data/demo/`; plan and report in `docs/demo/`.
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

## 11. WP3: per-flight sampled control (implemented)

WP3 replaces the immutable scripted `ThrottleProfile` as an *option* with a
per-flight, time-addressable control state fed by a sampled guidance function
through bounded, rate-limited and lagged actuators. The scripted path, legacy
motors and the legacy air-brake `_Controller` path are untouched and remain
bit-identical (golden regression guards them).

### 11.1 Public API

```python
from rocketpy import Actuator, Controller

controller = Controller(
    guidance_function,  # 6/7/8-arg sampled function
    sampling_rate,  # Hz, finite and positive
    actuators,  # {"throttle": Actuator(...), ...}; templates cloned per flight
    initial_observed_variables=None,
    name="Controller",
)
rocket.add_controller(controller)  # stored in rocket._flight_controllers
flight = Flight(rocket=..., throttle_profile=None)  # exactly one command source
```

Guidance signature (same 6/7/8-argument convenience shim as `_Controller`):

```text
(time, sampling_rate, state_vector, state_history, observed_variables,
 controls, [sensors, [environment]])
```

`controls` is the per-flight `FlightControls` object. Guidance writes
`controls.ignition`, `controls.throttle`, `controls.gimbal_x`,
`controls.gimbal_y` and optional `controls.rcs_torque`, and may read achieved
state (`controls.achieved_throttle`, ...) and remaining propellant
(`controls.propellant_mass_at(t)`) for feedback. A non-`None` return value is
appended to `observed_variables`.

`Flight` accepts exactly one command source for a `ThrottleableMotor`:
`throttle_profile` (scripted) **or** one attached `Controller`. Both, neither,
more than one controller, a controller on a legacy motor, or
`time_overshoot=True` on a controller flight raise `ValueError` at
construction.

### 11.2 Definition vs per-flight runtime

`Controller` is a stateless definition. Each `Flight` calls
`definition._bind(engine, usable_propellant)`, which creates fresh
`Actuator` instances (templates are cloned), a fresh `FlightControls` and a
fresh `observed_variables` list (deep-copied from
`initial_observed_variables`). The definition is never mutated, so repeated
flights and fresh rockets sharing one controller cannot leak control state.

### 11.3 Actuator model

`Actuator(limits=(min, max), max_rate=None, tau=0.0, quantization=None,
initial_value=None, name="Actuator")` advances once per control tick by
`step(command, dt)`. The order of operations is fixed:

1. saturate the commanded target to `limits`;
2. quantize the target to the nearest multiple of `quantization`
   (half-away-from-zero), then saturate again;
3. exact zero-order-hold first-order lag
   `x <- x + (target - x) * (1 - exp(-dt / tau))`; `tau = 0` snaps to target;
4. hard slew-rate clamp on the output, `|x_new - x_old| <= max_rate * dt`
   (final, so the physical bound can never be exceeded);
5. final saturation to `limits`.

`dt = 0` produces no movement unless `tau = 0` (snap). The first commit of a
flight uses `dt = 0`, so a lagged actuator starts from its initial value and
the lag is meaningful from ignition. Invalid configurations (non-finite
values, `tau < 0`, `max_rate <= 0`, `quantization <= 0`, `min > max`) raise
`ValueError`. Defaults: throttle limits are the engine's
`[min_throttle, max_throttle]` (validated to lie inside the engine map);
ignition is `[0, 1]` with the engine effectively on when the achieved value is
`>= 0.5`; gimbal channels are unbounded until WP4 adds real authority.

### 11.4 FlightControls timeline and tick commit

`FlightControls` owns all mutable control state for one flight and implements
the same time-addressable source protocol as `ThrottleProfile` (`engine`,
`throttle_at`, `on_at`, `mass_flow_at`, `thrust_at`, `vacuum_thrust_at`,
`isp_vacuum_at`, `propellant_mass_at`, `propellant_used_at`, `boundaries`,
`on_segments`, `last_on_time`, `propellant_exhausted`, `exhaustion_time`), so
the Phase-1 plant consumes it unchanged. The effective propulsion timeline is
stored as piecewise-constant segments with exact prefix propellant sums and is
queried by bisect: RHS evaluation is a pure read-only lookup, safe under
`post_processing=True` and for arbitrary post-flight queries.

Each tick (`commit(time)`):

1. advances the actuator bank by the tick interval (`dt`), producing achieved
   `ignition`/`throttle`/gimbal/RCS values;
2. detects exhaustion that landed exactly on the tick (from the previous
   look-ahead horizon) and latches it;
3. completes any pending delayed transition due at this tick (ignition uses
   the throttle latched at the commanding tick);
4. resolves the desired on/off state against the engine-delay state machine
   and appends the effective segment for this tick;
5. looks ahead one control period, materializing mid-tick transitions and
   exhaustion into the timeline and returning them as event times;
6. records one log row (time, commanded and achieved channels, effective on,
   applied throttle, mass flow, propellant used).

Achieved values are zero-order-held until the next tick. Guidance runs before
`commit`, so within a tick guidance sees the previous tick's achieved state.

### 11.5 Engine-delay state machine

Let `S` be the effective on/off state, `D` the desired state and `pending` a
scheduled future transition. At each tick:

- `D == S`, no pending: stay; while on, the achieved throttle applies from
  the tick (throttle changes while on take effect immediately, including
  during a pending shutdown).
- `D != S`, no pending: schedule the transition at `tick + delay`
  (`ignition_delay_s` for on, `shutdown_delay_s` for off). The ignition
  throttle is latched at the commanding tick.
- `D == pending.target`: keep the pending transition (repeated commands do
  not restart the delay).
- `D != pending.target`: the new command supersedes the pending transition.
  If `D == S` it is simply cancelled; otherwise a fresh transition is
  scheduled from this tick. No configuration raises a mid-flight error.

Zero-delay transitions apply immediately at the commanding tick.

### 11.6 Mid-tick events and solver integration

`commit` exposes discontinuity times (delayed ignition/shutdown, exhaustion)
that fall strictly inside the next control period. `Flight` inserts empty
solver-stop `TimeNode`s at those sorted, deduplicated times after the current
tick, refreshes the current node bound (including the LSODA integrator bound)
and restarts the solver, so no ODE step ever crosses a propulsion
discontinuity. Events coinciding with ticks or phase bounds are deduplicated
against existing nodes. Ticks lie on the absolute grid `i / sampling_rate`
(including phase boundaries within 1e-9), across rail, 3-DOF and 6-DOF
phases; the legacy `_controllers` list is not used. A tick at the final node
time is not executed (matching legacy controller behaviour).

### 11.7 Outputs and logging

For controller flights `Flight` exposes (in addition to the Phase-1
throttleable outputs, where `throttle` is the **achieved/applied** throttle):

- `flight.controls` — the per-flight `FlightControls`;
- `flight.control_log` / `flight.controls.to_arrays()` — per-tick table with
  columns `time`, `commanded_*`, `achieved_*`, `engine_on`,
  `throttle_applied`, `mass_flow_rate`, `propellant_used`;
- `flight.controls_at(t)`, `flight.commanded_throttle`, `flight.gimbal_x`,
  `flight.gimbal_y`, `flight.commanded_gimbal_x`,
  `flight.commanded_gimbal_y`;
- `flight.controller_observed_variables`.

`flight.throttle_profile` stays `None` for controller flights;
`flight.propulsion_source` is the active source for both paths. Propellant
exhaustion state is synchronized from the controls at `finalize(t_final)`,
which trims speculative look-ahead segments beyond the simulated end and
reverts exhaustion scheduled after it. Output sampling adds segment
boundaries (and one-ULP pre-boundary samples) for the propulsion Functions,
and pre-tick samples only where discrete commanded/achieved control values
change, limiting Function node growth at high sampling rates.

Gimbal and RCS commands are plumbed, actuated (where configured), logged and
exposed as outputs. In WP3 they produce **no forces or moments**; the physics
is added in WP4 (see §12). Serialization (`to_dict`/`from_dict`) is unchanged;
controller state is not persisted.

## 12. WP4: thrust vector control and RCS (implemented)

WP4 gives the WP3 gimbal and RCS command channels real physics: gimbal
deflections rotate the thrust vector at a configurable pivot and add the
resulting moment in 6-DOF (and rotate the thrust force in 3-DOF), and a
minimal RCS model applies clipped, deadbanded body torques in 6-DOF when the
vehicle explicitly configures one. The scripted `ThrottleProfile` path, legacy
motors and the WP3 control machinery stay bit-identical: a centered gimbal or
zero thrust short-circuits to the exact WP3 expressions.

### 12.1 Gimbal convention and thrust rotation

The body frame follows RocketPy's convention (`+z` nominal thrust/nose,
right-handed rotations). A pair of gimbal angles `(delta_x, delta_y)` in
radians defines the exact unit thrust direction

```text
d(delta_x, delta_y) = (sin dx * cos dy,  sin dy,  cos dx * cos dy),  |d| = 1
F_body              = net_thrust * d
```

so the thrust magnitude is preserved exactly (the force is *rotated*, never
rescaled). Positive `delta_x` tilts the thrust toward body `+x` (a right-handed
rotation about body `+y`); positive `delta_y` tilts it toward body `+y`. For
small angles `d ≈ (delta_x, delta_y, 1 - (delta_x² + delta_y²)/2)`. The
helpers live in `rocketpy/control/tvc.py` (`thrust_direction`,
`gimbal_moment_body`).

`Flight._thrust_vector_at(t, net_thrust)` applies this in the equations of
motion. It short-circuits to the axial `Vector([0, 0, net_thrust])` when no
controller is attached, when `net_thrust == 0`, or when both gimbal angles are
exactly zero — guaranteeing bit-identical WP3 behavior and zero overhead for
the common case.

### 12.2 Gimbal pivot configuration

`ThrottleableMotor(gimbal_pivot_position=...)` sets the pivot in motor-frame
body-axis coordinates; `None` (default) places it at `nozzle_position`.
`Rocket.add_motor` maps it to `rocket.gimbal_pivot_position` and
`evaluate_gimbal_pivot_to_cdm()` mirrors `evaluate_nozzle_to_cdm()`:

```text
gimbal_pivot_to_cdm = -(gimbal_pivot_position - center_of_dry_mass_position) * csys
```

Engines without a modeled gimbal keep zero-limit gimbal actuators, so the same
path degrades cleanly (no authority).

### 12.3 TVC moment (6-DOF) and force (3-DOF)

In `u_dot_generalized` the rotated thrust replaces the axial `Vector([0, 0,
net_thrust])` inside the force term `T04`, and the moment about the center of
mass is added to `M1`/`M2`:

```text
r_pivot - r_cm = (0, 0, com_to_cdm - gimbal_pivot_to_cdm)   (live com_to_cdm)
M_gimbal       = (r_pivot - r_cm) x F_body
               = (-(com_to_cdm - gimbal_pivot_to_cdm) * F_y,
                  (com_to_cdm - gimbal_pivot_to_cdm) * F_x,
                  0)
```

The live `com_to_cdm` from the propulsion source is used, so the moment arm
evolves with propellant burn. The existing `thrust_eccentricity_x/y` moments
remain untouched and additive (thrust-line offset vs. pivot rotation are
distinct effects). In `u_dot_generalized_3dof` the gimbal rotates the thrust
**force** only — there are no attitude dynamics or moments in 3-DOF.

Rail phases (`udot_rail1`/`udot_rail2`) are unchanged: the rail buttons
constrain attitude, so TVC is inert during the rail. The variable-mass
momentum-flux terms (`r_NOZ`-based `T03`/`T04` corrections) are deliberately
**not** rotated with the gimbal — a documented simplification valid because
`total_mass_ddot ≈ 0` inside constant-throttle segments and gimbal angles are
small; the `delta = 0` bit-identity test and the small-angle linearity test
bound the error.

### 12.4 RCS body-torque model

`rocketpy/control/rcs.py` provides `RCS(max_torque, deadband=0.0, name)`, a
quasi-static authority model: `max_torque` (positive scalar or 3-tuple, N·m
per body axis) and `deadband` (non-negative scalar or 3-tuple). `apply()`
clips each axis to `±max_torque` and then zeroes commands with
`|clipped| <= deadband` (clip-then-deadband order; a deadband wider than the
limit yields zero torque). There is no plume, valve or servo dynamics; the
WP3 `rcs_x/y/z` actuators provide rate/limit shaping upstream and `apply()`
receives the *achieved* actuator output.

`Rocket.add_rcs(rcs)` stores `rocket.rcs` (default `None`). Applied torques
only affect **6-DOF flights of controller-driven rockets that explicitly
configure an RCS**; the applied triple is added to `M1`/`M2`/`M3`. Without
`add_rcs`, `controls.rcs_torque` commands remain logged-only (WP3 behavior).
RCS is never applied in rail phases or 3-DOF.

### 12.5 Command source in the RHS

Gimbal and RCS angles are read from the per-flight `FlightControls` through
zero-order-held, bisect-based lookups — `achieved_gimbal_at(t)` and
`achieved_rcs_torque_at(t)` — which are pure read-only queries, safe under
`post_processing=True` and for arbitrary post-flight queries, exactly like the
propulsion timeline. The drag gate keeps using the scalar `net_thrust > 0`
(thrust magnitude is rotation-invariant).

### 12.6 Scope and limitations

- Serialization (`to_dict`/`from_dict`) is unchanged; gimbal/RCS configuration
  is not persisted.
- Single restartable engine; multi-engine TVC is deferred.
- No gimbal friction, backlash or servo dynamics beyond the WP3 actuator.
- TVC is inert in rail phases; RCS applies in 6-DOF only.
- Real pivot locations, gimbal authority limits and RCS torque budgets await
  hardware/vehicle data; current values are placeholders.

## 13. WP5: landing gear, touchdown event and landing metrics (implemented)

WP5 adds a v1 landing model: geometric landing gear, first-contact detection
against a flat landing surface, conservative airframe-impact detection, engine
cut-off at contact, static tip-over stability, touchdown metrics/criteria and
landing plots/prints. Compliant-leg dynamics (compression, bounce, friction)
and dynamic tip-over remain deferred.

### 13.1 Public configuration and results

- `rocketpy.rocket.LandingGear(n_legs, leg_length, foot_radius,
  mount_position=..., leg_tip_positions_body=..., leg_mass=0.0,
  leg_center_of_mass_position=None, leg_inertia=None, name=...)` defines the
  foot points in the body frame (either an equispaced generated layout or
  explicit `(x, y, z)` points) and optional gear mass/CoM/inertia.
- `Rocket.add_landing_gear(gear)` attaches the gear, composes its mass/CoM/
  inertia with the rocket dry mass and refreshes derived dry properties. It is
  order-independent with respect to `add_motor` and handles both
  `tail_to_nose` and `nose_to_tail` coordinate orientations.
- `Flight` accepts `landing_criteria=LandingCriteria(...)`,
  `landing_pad=LandingPad(x=0.0, y=0.0, height=0.0)` and
  `continue_after_touchdown=False`. These options require a rocket with
  `LandingGear` attached. Results are on `flight.landing` (`LandingResult`) and
  `flight.touchdown_event` (same object as `flight.landing.event`).
- `LandingCriteria` defaults: `max_sink_rate=2.0` m/s,
  `max_lateral_speed=0.5` m/s, `max_tilt_deg=8.0` deg,
  `max_miss_distance=0.5` m. Margins are `limit - metric`; each criterion
  passes when `margin >= 0`.
- `LandingResult` carries `outcome` (`"touchdown"`, `"body_impact"` or
  `"no_touchdown"`), `touchdown_time/state/position/velocity`, `sink_rate`,
  `lateral_speed`, `tilt_deg`, `miss_distance`, `foot_heights`,
  `first_contact_leg`, `contact_leg_indices`, `support_polygon_margin`,
  `foot_impact_velocities`, `engine_on_at_touchdown` (alias
  `engine_on_at_contact`), `propellant_remaining`, `body_impact_time/state`,
  per-criterion margins/results, `stable`, `tip_over`, `criteria_passed` and
  `success`. `success` is true only for a leg touchdown on a strictly stable
  support polygon with all criteria passing.

### 13.2 Landing surface and geometry

The landing surface is an infinite horizontal plane at
`environment.elevation + landing_pad.height` (default pad height 0). The pad
centre defaults to `(0, 0)`; `miss_distance` is the horizontal distance from
the contact position to the pad centre. Finite pad edges and terrain are
deferred.

Each leg foot is a point at `leg_tip_positions_body` offset by the live
body-frame CoM and rotated by the attitude quaternion; the `foot_radius` of
a generated layout positions the feet radially around the mount. Contact
clearances use the live CoM (propellant burn shifts CoM/inertia), so both
coordinate orientations work identically.

The support polygon is the 2-D convex hull of the projected contacting foot
positions around the CoM vertical projection. Static stability requires the
CoM projection to lie strictly inside (signed polygon margin > 0); the
boundary (margin = 0) is classified as unstable/tip-over. `tilt_deg` is the
angle between body `+z` and inertial vertical.

Crashes are caught with a conservative airframe capsule derived from the
known axial extent (motor nozzle/aft reference to nose tip when present, else
the structural reference) swept by `rocket.radius`. The earliest foot or body
contact in a solver step wins; a body/foot tie conservatively classifies as
`body_impact`. `body_impact` does not populate `touchdown_*` fields and has no
`first_contact_leg`; body-contact diagnostics and metrics are still recorded
but `success` is always false.

### 13.3 Event arming and root finding

Touchdown is detected only in free-flight phases (including parachute
descent), not on the rail. Flights are armed only once in free flight with all
feet strictly above the landing surface, so a vehicle starting on its pad or
with upward velocity from a pad does not trigger at t = 0; it must leave the
surface and return. Foot and body clearance functions are evaluated on the
solver's dense output and the earliest crossing is refined with Brent's
method. Landing detection is still checked in a solver step that also detects
apogee, so an apogee and ground crossing inside one step cannot be missed.

### 13.4 Engine cut-off and landed phase

Contact cuts the engine instantaneously, overriding ignition/shutdown delays.
For throttleable motors the propulsion source is wrapped in a cutoff-aware
source: at and after the contact time, thrust, mass flow, throttle and
engine-on are zero, and propellant mass, CoM and inertia are frozen; before
contact the realized profile is unchanged. A one-ULP pre-cutoff sample keeps
Function outputs right-continuous at the contact instant. The landing metric
reports the pre-cutoff engine state and remaining propellant at contact.
Exhaustion before contact behaves normally; exhaustion scheduled after contact
never occurs because the cut-off wins. Legacy solid motors are guarded in the
same way in the force/mass-gradient paths, with a pre-contact solution sample
so `net_thrust` is zero at and after contact.

By default the simulation stops exactly at contact (`t_final = touchdown
time`). With `continue_after_touchdown=True`, the flight continues through
`max_time` in a frozen, zero-derivative "landed" phase (constant state, engine
off, propellant frozen). No controller ticks, sensor triggers, parachute
triggers or boundary/overshoot events run after contact, and the controller is
finalized at the contact time. A geometric cluster of dense logging nodes
right after contact prevents cubic-spline ringing across the velocity
discontinuity.

### 13.5 Plots and prints

`flight.plots.landing` (`LandingPlots`) provides `final_approach`,
`throttle`, `gimbal`, `support_polygon` and `all`; `flight.prints.landing`
(`LandingPrints`) provides `landing_summary` and `all`. Plots raise clear
errors when prerequisites are absent (for example `support_polygon` without a
contact, `gimbal` without a controller, `throttle` without a throttleable
motor). Existing legacy flights without landing gear keep the untouched legacy
impact path and leave `flight.landing = None`.

### 13.6 Scope and limitations

- Flat, infinite landing plane; no terrain variation or finite pad edges.
- Rigid legs / instantaneous contact; no leg compression, bounce, friction,
  leg loads or reuse-damage metrics.
- Static geometric tip-over only; no dynamic tip-over or sliding/toppling
  simulation after contact.
- Airframe crash model is a conservative capsule approximation, not a
  detailed body/fin/appendage contact model.
- Landing configuration is not added to serialization (`to_dict`/
  `from_dict`); controller state remains unpersisted.
- Real vehicle landing-gear geometry and mass properties were unavailable;
  tests use synthetic configurations clearly marked as placeholders.