# WP4 validation report — thrust vector control and RCS

**Date:** 2026-12-20
**Branch:** `prayag/throttle-core` (base `e8e772d`, WP3 sampled control)
**Baseline:** RocketPy `v1.14.0`, commit `d703905101a7019ef54cc455af28d2dcff6b5dc2`
**Environment:** Python 3.12.16, Ruff 0.17.8 (dev venv kept on 3.12; see
`docs/validation/phase1-validation.md` for the Python 3.15 `dill` caveat).

> **Data caveat:** unchanged from Phase 1 — no real Prayag hot-fire data or
> qualified vehicle configurations exist yet. WP4 is software-only; gimbal
> pivot locations, deflection authority and RCS torque budgets are software
> placeholders pending hardware/vehicle data. No synthetic engine maps,
> hot-fire CSVs or vehicle configs were touched by this work package.

## 1. Summary

WP4 gives the WP3 gimbal and RCS command channels real physics:

- `rocketpy/control/tvc.py`: exact two-angle gimbal rotation
  `d = (sin δx·cos δy, sin δy, cos δx·cos δy)` preserving thrust magnitude,
  plus `gimbal_moment_body` for the `(r_pivot − r_cm) × F` moment;
- `rocketpy/control/rcs.py`: `RCS(max_torque, deadband)` clip-then-deadband
  body-torque authority model (no plume/valve/servo dynamics);
- `ThrottleableMotor(gimbal_pivot_position=...)` (default = nozzle exit) and
  the rocket-level `gimbal_pivot_position` / `gimbal_pivot_to_cdm` mapping;
- `Rocket.add_rcs(rcs)` storing `rocket.rcs` (default `None`);
- 6-DOF: rotated thrust force in the force term, gimbal moment in `M1/M2`,
  gated RCS torques in `M1/M2/M3`; 3-DOF: rotated thrust force only;
- rail phases and the legacy `u_dot` path untouched (the legacy path can never
  see gimbal/RCS commands: `ThrottleableMotor` rejects `solid_propulsion` and
  controllers require `ThrottleableMotor`);
- `delta = 0` and zero-thrust short-circuits keep the scripted/legacy paths
  bit-identical (golden regression green).

Gimbal physics apply unconditionally whenever `net_thrust > 0` for a
controller-driven flight. RCS torques apply only in 6-DOF for controller-driven
flights whose rocket explicitly configures an RCS; without `add_rcs`,
`controls.rcs_torque` stays logged-only (WP3 behavior).

## 2. Test and lint results

### Full test suite

```bash
.venv/bin/python -m pytest tests -q --disable-warnings
```

Result:

```text
3083 passed, 62 skipped, 498 warnings in 141.63s (0:02:21)
```

Zero failures or errors. The golden legacy regression
(`tests/regression/test_legacy_golden.py`) and the Phase-1 throttle-core suite
remain green, confirming the scripted path is bit-identical.

### New WP4 tests (66 collected)

| File | Collected | Coverage |
|---|---:|---|
| `tests/unit/control/test_tvc.py` | 37 | unit direction, magnitude preservation, sign convention, small-angle linearization, moment vs independent cross product, input validation |
| `tests/unit/control/test_rcs.py` | 19 | scalar/tuple broadcast, per-axis clipping, deadband, clip-then-deadband order, command/config validation, `add_rcs` storage/chaining/type rejection |
| `tests/integration/simulation/test_tvc_rcs.py` | 10 | static gimbal moment, pivot-offset scaling, 3-DOF force rotation, centered-gimbal bit-identity, rail inertness, zero-authority when engine off, RCS clipping in flight, RCS coast attitude hold, sinusoidal linearity |

One WP3 test was intentionally split: `test_gimbal_and_rcs_commands_are_logged_without_affecting_forces`
became `test_gimbal_commands_rotate_thrust_and_are_logged` (gimbal now produces
forces) plus `test_rcs_commands_are_not_applied_without_add_rcs` (RCS stays
logged-only for an unconfigured rocket). The closed-loop vertical-speed smoke
test no longer commands gimbal/RCS (they now have authority); it isolates
throttle feedback as intended.

### Focused regression

```bash
.venv/bin/python -m pytest tests/unit/control \
    tests/unit/rocket/test_rocket_controller.py \
    tests/integration/simulation/test_flight_controls.py \
    tests/integration/simulation/test_tvc_rcs.py \
    tests/integration/simulation/test_throttle_core.py tests/regression -q
```

Result: `188 passed` (before the final doublet test was added; the full-suite
run above is authoritative).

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

Both pass for the repository, including the new modules and tests. The CI
workflow `.github/workflows/prayag-throttle-core.yml` was extended with the
WP4 paths (`rocketpy/control/**` and `tests/unit/control/**` already covered
`tvc.py`/`rcs.py` and their unit tests; `tests/integration/simulation/test_tvc_rcs.py`
was added to the PR triggers, lint/format targets and the test job).

## 3. Physics verification

### Static gimbal moment (acceptance: moment = r × F to numerical precision)

Two otherwise-identical 6-DOF flights differ only in commanded gimbal.
Evaluating the 6-DOF right-hand side at a shared state and time isolates the
gimbal contribution:

```text
I_CM @ (w_dot_gimbal - w_dot_axial) = M_gimbal + (dF ^ r_cm)
```

Rearranged, this recovers `M_gimbal` for comparison against the analytic
`(r_pivot − r_cm) × F`. The recovered moment matches the analytic value to
**1e-9 N·m (absolute)** on all three body axes. Moving the gimbal pivot by a
known offset changes the recovered moment by the predicted
`gimbal_moment_body(dz_base − dz_shifted, F)` to **1e-9 N·m**. In 3-DOF the
rotated thrust force difference matches `net_thrust·(d − ẑ)` to **1e-9 N**.

### Bit-identity guards

- A centered gimbal command (`δ = 0`) through a whole flight is
  **bit-identical** (`np.array_equal`) to a flight with no gimbal channel.
- A gimbal deflected only during the rail phase is **bit-identical** to a
  no-deflection reference (rail equations never read the gimbal).
- A deflected gimbal with the engine off is **bit-identical** to a centered
  gimbal with the engine off (zero thrust has no direction to rotate).

### Sinusoidal / doublet linearized response (acceptance)

Small-amplitude sinusoidal gimbal `δy = A·sin(2πft)` (A = 0.01/0.02 rad,
f = 2 Hz, zero drag, no surfaces) drives the roll rate `ω1`:

- No-gimbal baseline: `max|ω1| = 0` exactly.
- Superposition / linearity: doubling the amplitude doubles the response —
  peak ratio **1.99993** (0.0035% from 2.0), RMS ratio **2.0046** (0.23% from
  2.0). This is the hallmark of the linearized rigid-body model at small
  angles.
- A loose comparison against the closed-form linearized reference
  `ω1(t) = (−dz·F·A/(I·2πf))·(1 − cos 2πft)` (launch-value pivot arm, thrust
  and roll inertia) agrees within the test's 40% RMS tolerance; the residual
  is burn-induced drift of `dz`, `F` and `I`, which the exact static-moment
  test (§3, 1e-9) covers separately.

### RCS coast attitude hold (acceptance)

Engine-off coast from z = 1000 m with an initial spin disturbance
`ω = (0.4, −0.3, 0.2)` rad/s and a body-frame PD law writing
`controls.rcs_torque`, RCS authority `max_torque = 5 N·m`:

| Quantity | RCS enabled | RCS disabled |
|---|---:|---:|
| initial \|ω\| [rad/s] | 0.539 | 0.539 |
| final \|ω\| [rad/s] | **0.086** | 0.539 (spin conserved) |
| max \|ω\| [rad/s] | 0.539 (no runaway) | 0.539 |
| final tilt from vertical [deg] | **1.75** | 57.29 (drifts/tumbles) |
| max tilt [deg] | 9.22 | 57.29 |

The RCS law damps the disturbance by ~84% and holds the attitude near vertical
throughout the coast, while the uncontrolled coast conserves the spin and
drifts past 57°. An over-limit RCS command `(10, −10, 10)` N·m with
`max_torque = (1, 2, 3)` is applied as the clipped pure moment `(1, −2, 3)`
N·m (verified to 1e-9 through the `I_CM @ Δω̇` reconstruction, RCS adding no
force).

## 4. Runtime overhead

6-DOF, 2 s, 50 Hz control, DOP853, best-of-6 on an idle dev machine. Solver
step count is identical across the compared runs (224 rows / 224 function
evaluations), so the differences below are per-right-hand-side cost, not extra
solver steps:

| Configuration | Wall clock | Overhead |
|---|---:|---:|
| No RCS, δ = 0 (baseline) | 176.1 ms | — |
| δ = 0.05 (full TVC rotation + moment) | 179.1 ms | +0.5% vs centered baseline |
| RCS configured, zero torque (lookup + clip only) | 183.3 ms | +4.1% |
| RCS configured, nonzero torque | 188.7 ms | +7.1% |

The TVC path is essentially free: the `δ = 0` / zero-thrust short-circuit
avoids all trigonometry and moment work for the common case, and the active
path adds one bisect lookup plus a 3-component moment per RHS call (+0.5%).
The RCS path costs ~4% for the per-call `achieved_rcs_torque_at` bisect
lookups and `RCS.apply` clip/deadband even at zero torque; this is the price
of applying torques every RHS evaluation and is acceptable for v1 (a
zero-torque short-circuit could remove it later if 6-DOF RCS runs become
hot). Profile/lookup does not dominate.

## 5. Known limitations (documented, by design)

- The variable-mass momentum-flux terms (`r_NOZ`-based `T03`/`T04`
  corrections) are not rotated with the gimbal — a documented simplification
  valid because `total_mass_ddot ≈ 0` inside constant-throttle segments and
  gimbal angles are small; bounded by the `δ = 0` bit-identity and the
  small-angle linearity tests.
- TVC is inert in rail phases; RCS applies in 6-DOF only (no attitude dynamics
  in 3-DOF, rail buttons constrain attitude).
- The RCS model is quasi-static: no plume/valve/servo dynamics, no plume-vehicle
  interaction. The WP3 `rcs_x/y/z` actuators provide rate/limit shaping
  upstream.
- Gimbal physics apply unconditionally when thrust > 0 for a controller-driven
  flight; engines without a modeled gimbal should keep zero-limit gimbal
  actuators so the path degrades cleanly.
- Serialization (`to_dict`/`from_dict`) is unchanged; gimbal/RCS configuration
  is not persisted. Single restartable engine only; multi-engine TVC deferred.
- Real pivot locations, deflection authority and RCS torque budgets await
  hardware/vehicle data.