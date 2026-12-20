# WP3 validation report — command ownership, actuators, sampled control

**Date:** 2026-12-20
**Branch:** `prayag/throttle-core` (base `2e2adb3`, WP2 hover acceptance)
**Baseline:** RocketPy `v1.14.0`, commit `d703905101a7019ef54cc455af28d2dcff6b5dc2`
**Environment:** Python 3.12.16, Ruff 0.17.8 (dev venv kept on 3.12; see
`docs/validation/phase1-validation.md` for the Python 3.15 `dill` caveat).

> **Data caveat:** unchanged from Phase 1 — no real Prayag hot-fire data or
> qualified vehicle configurations exist yet. WP3 is software-only; no
> synthetic engine maps, hot-fire CSVs or vehicle configs were touched or
> consumed by this work package.

## 1. Summary

WP3 adds a per-flight sampled control path next to the Phase-1 scripted
`ThrottleProfile` path:

- `Actuator` with limits, slew rate, exact ZOH first-order lag and optional
  quantization (fixed order: saturate → quantize → lag → rate clamp →
  saturate);
- `FlightControls` implementing the Phase-1 time-addressable source protocol
  (piecewise-constant effective timeline with exact prefix propellant sums,
  engine-delay state machine, mid-tick event exposure, per-tick log);
- public stateless `Controller` definition bound per flight through
  `Rocket.add_controller` (fresh actuators, fresh controls, fresh observed
  variables per flight; definition never mutated);
- `Flight` integration: absolute tick grid `i / sampling_rate` across rail /
  3-DOF / 6-DOF phases, solver-stop nodes at exact mid-tick delay/exhaustion
  events, `time_overshoot=False` requirement, command/achieved outputs,
  `control_log`, `controls_at(t)`, exhaustion synchronization at `finalize`;
- gimbal/RCS commands plumbed, actuated and logged only (no forces until
  WP4); serialization (`to_dict`/`from_dict`) unchanged.

Legacy motors, the scripted `ThrottleProfile` path and the legacy air-brake
`_Controller` path are untouched. The golden legacy regression fixtures pass
unchanged, and the full existing suite passes with the new code present.

## 2. Test and lint results

### Full test suite

Command:

```bash
.venv/bin/python -m pytest tests -q --disable-warnings
```

Result:

```text
3014 passed, 62 skipped, 487 warnings in 124.61s (0:02:04)
```

Collected-test accounting against the WP2 base commit `2e2adb3`
(2976 collected): the suite now collects 3076 tests, an increase of exactly
100, all from the new WP3 test files. A normalized test-ID diff confirms no
pre-existing test was removed or renamed.

### New WP3 tests (100 collected)

| File | Collected | Coverage |
|---|---:|---|
| `tests/unit/control/test_actuator.py` | 35 | saturation, rate bound, lag vs analytic `target + (x0-target)·exp(-t/tau)`, quantization, order of operations, `dt=0`, reset, invalid configs |
| `tests/unit/control/test_flight_controls.py` | 45 | source protocol, tick hold/right-continuity, first-tick lag semantics, exact propellant prefix/closure, exhaustion at non-tick times, delay state-machine matrix (supersede, cancel, latched ignition throttle), multiple events per interval, boundary-coincident events, `finalize` chronology, log/arrays, invalid configs |
| `tests/unit/rocket/test_rocket_controller.py` | 5 | `add_controller` storage/type validation, legacy `_controllers` untouched, deepcopy isolation, fresh binding per flight, definition never mutated |
| `tests/integration/simulation/test_flight_controls.py` | 15 | open-loop replay vs scripted profile (incl. rail phases), actuator lag/rate/saturation in flight, mid-tick delay events + latch, mid-tick exhaustion, absolute tick grid (3-DOF/6-DOF + rail), closed-loop vertical-speed feedback, multi-event solver stops, tick-coincident delays, output sampling, gimbal/RCS logged-only parity, post-processing consistency, repeatability/isolation, convergence, validation/output availability |

### Focused regression

```bash
.venv/bin/python -m pytest tests/integration/simulation/test_flight_controls.py \
    tests/integration/simulation/test_throttle_core.py tests/unit/control \
    tests/unit/rocket/test_rocket_controller.py tests/regression -q
```

Result: `119 passed` — includes the Phase-1 throttle-core suite and the
golden legacy regression (`tests/regression/test_legacy_golden.py`),
confirming the scripted path remains bit-identical.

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

Both pass for the repository, including the new modules, tests and
documentation.

## 3. Runtime overhead (100 Hz sampling)

3-DOF flights, 5 s horizon, rail phase, placeholder engine, best-of-5 wall
clock on the dev machine. The overhead comparison replays the *same* command
schedule through the controller as through the scripted profile, so solver
settings and trajectory are matched:

| Flight | Wall clock | Solution rows | Overhead vs scripted |
|---|---:|---:|---:|
| Scripted `ThrottleProfile` (baseline) | 13.6 ms | 269 | — |
| Controller replay 10 Hz / 0.05 s step | 11.7 ms | 290 | −14% (noise) |
| Controller replay 100 Hz / 0.01 s step | 63.9 ms | 1994 | +369% |

The 100 Hz cost is dominated by solver-stop nodes on the tick grid (1994 vs
269 rows, ≈ 24 µs per additional node), not by control logic: each tick is an
integration stop by design so achieved commands and propulsion discontinuities
are never crossed inside a step. For sizing runs (100 m hop, 40 km scenario)
10–50 Hz is comfortably cheap; 100 Hz remains sub-100 ms for a 5 s 3-DOF
flight. Guidance/actuator work per tick is O(1) (bisect lookups), so profile
lookup does not dominate.

Note: at these absolute durations (tens of milliseconds) the 10 Hz timing is
within run-to-run noise of the baseline; the meaningful signal is the node
count and the 100 Hz scaling.

## 4. Convergence

### Solver convergence (fixed 10 Hz control, halve `max_time_step`)

Closed-loop vertical-speed feedback, 5 s, DOP853, `rtol=1e-6`:

| Quantity | 0.05 s step | 0.025 s step | Δ |
|---|---:|---:|---:|
| z(5 s) [m] | 24.618044 | 24.618560 | +5.2e-04 |
| vz(5 s) [m/s] | 5.655109 | 5.654926 | −1.8e-04 |
| propellant(5 s) [kg] | 4.250636 | 4.250677 | +4.1e-05 |

Halving the max step changes the result by < 1 mm in altitude — the sampled
control path is solver-converged well below any physical tolerance.

### Control-rate refinement (fixed 0.01 s solver step)

| Quantity | 10 Hz | 100 Hz | Δ |
|---|---:|---:|---:|
| z(5 s) [m] | 24.593080 | 24.813002 | +2.2e-01 |
| vz(5 s) [m/s] | 5.654742 | 5.654445 | −3.0e-04 |
| propellant(5 s) [kg] | 4.250260 | 4.246722 | −3.5e-03 |

The altitude difference reflects the *tighter closed loop* (feedback sampled
10× more often tracks the speed target more closely), not numerical error:
vertical speed agrees to 3e-4 m/s and propellant to 0.08%. This is the
expected behaviour of rate refinement on a feedback law, and it bounds the
control-discretization sensitivity of the landing-relevant quantities.

### Integration-test acceptance scenario

`test_convergence_halving_max_step_and_doubling_rate` (vertical-speed hold,
3 s, DOP853 `rtol=1e-8`) doubles the rate and halves the step simultaneously;
asserted tolerances 1.0 m / 0.01 m/s / 0.005 kg. Measured deltas:

| Quantity | Δ (measured) | Tolerance |
|---|---:|---:|
| z(3 s) [m] | +0.086 | 1.0 |
| vz(3 s) [m/s] | −0.0013 | 0.01 |
| propellant(3 s) [kg] | −0.0018 | 0.005 |

All pass with margin.

## 5. Repeatability and isolation

`test_repeatability_fresh_binding_and_intervening_flight_isolation` flies the
same rocket twice, a fresh rocket sharing the same controller definition, and
a fourth flight after an intervening flight with different commands and a
different controller. Solutions, `t_final`, all `control_log` columns and
observed-variable sequences are bit-identical across flights; observed-
variable lists are fresh per flight; the shared definition, actuator templates
and `initial_observed_variables` are never mutated.

Monte Carlo integration with `ThrottleableMotor` + `Controller` is *not*
supported yet: `StochasticRocket.create_object` does not copy
`_flight_controllers`, and serialization is explicitly out of WP3 scope. The
repeatability requirement is met via the same-rocket-twice / fresh-clone
checks above; MC support is deferred to WP7 (verification/Monte Carlo).

## 6. Known limitations (documented, by design)

- Gimbal and RCS commands are logged and queryable but produce no forces or
  moments until WP4 adds the physics.
- `Flight.to_dict`/`from_dict` do not persist controller state; controller
  flights are not serializable yet.
- A control tick exactly at the final node time is not executed (matches
  legacy controller behaviour); `FlightControls.finalize` trims speculative
  look-ahead segments beyond `t_final` and reverts exhaustion scheduled after
  it.
- Continuous-time controllers, multi-engine setups and sensor noise are out
  of scope for WP3.
- Real actuator parameters (rate/lag/quantization) await hardware specs;
  current defaults are placeholders.