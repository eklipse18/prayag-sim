"""Per-flight throttleable control state, actuators, and command log.

``FlightControls`` owns all mutable control state for one flight.  It plays two
roles:

* controller-facing command surface: guidance writes ``ignition``,
  ``throttle``, ``gimbal_x``, ``gimbal_y`` and optional ``rcs_torque``; the
  actuator bank is advanced once per control tick by :meth:`commit`;
* engine-facing time-addressable command source: it implements the same query
  interface as :class:`~rocketpy.motors.throttle_profile.ThrottleProfile`
  (``engine``, ``throttle_at``, ``on_at``, ``mass_flow_at``, ``thrust_at``,
  ``propellant_mass_at``, ``propellant_used_at``, ``boundaries``,
  ``last_on_time``, ``propellant_exhausted``, ``exhaustion_time``).

The effective propulsion timeline is stored as piecewise-constant segments
(ignition/shutdown delays included) with exact prefix propellant sums.  All
RHS queries are pure lookups by time; no control state is mutated while the
ODE solver evaluates derivatives.

Engine-delay state machine (single restartable engine)
------------------------------------------------------

At each tick the actuator bank produces achieved ``ignition`` (engine desired
on when ``>= 0.5``) and achieved ``throttle``.  Let ``S`` be the effective
on/off state at the tick, ``D`` the desired on/off state, and ``pending`` a
future scheduled transition (target state plus effective time).

* ``D == S`` and no pending transition: stay off/on; while on, the achieved
  throttle applies from the tick ("throttle changes while on take effect at
  the tick").
* ``D != S`` and no pending transition: schedule a transition to ``D`` at
  ``tick + delay`` (``ignition_delay_s`` for on, ``shutdown_delay_s`` for
  off).  For an ignition transition the achieved throttle at the commanding
  tick is latched and used when the engine lights; for a shutdown transition
  the engine keeps firing at the latest achieved throttle until the delay
  expires, then turns off.
* ``D == pending.target``: keep the pending transition (the delay is not
  restarted by repeated commands).
* ``D != pending.target``: the new command supersedes the pending transition.
  If ``D == S`` it simply cancels it (the engine stays in its current state);
  otherwise a fresh transition to ``D`` is scheduled from this tick.  No
  configuration raises a mid-flight error.

A transition or exhaustion event that falls strictly inside the next tick
interval is appended to the timeline immediately and exposed to ``Flight`` so
it can stop the ODE solver at the exact event time.  Events landing on a
future tick are left pending until that tick resolves them.
"""

from __future__ import annotations

import bisect
import math

import numpy as np

from .actuator import Actuator

_TIME_TOL = 1e-9
REQUIRED_ACTUATOR_CHANNELS = ("ignition", "throttle", "gimbal_x", "gimbal_y")
OPTIONAL_ACTUATOR_CHANNELS = ("rcs_x", "rcs_y", "rcs_z")
ACTUATOR_CHANNELS = REQUIRED_ACTUATOR_CHANNELS + OPTIONAL_ACTUATOR_CHANNELS

_LOG_COLUMNS = (
    "time",
    "commanded_ignition",
    "commanded_throttle",
    "commanded_gimbal_x",
    "commanded_gimbal_y",
    "commanded_rcs_x",
    "commanded_rcs_y",
    "commanded_rcs_z",
    "achieved_ignition",
    "achieved_throttle",
    "achieved_gimbal_x",
    "achieved_gimbal_y",
    "achieved_rcs_x",
    "achieved_rcs_y",
    "achieved_rcs_z",
    "engine_on",
    "throttle_applied",
    "mass_flow_rate",
    "propellant_used",
)


def _as_finite(value, name):
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number, got {value!r}.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    return number


class FlightControls:
    """Mutable per-flight control inputs and effective propulsion timeline.

    Parameters
    ----------
    engine : EngineModel
        Engine model providing throttle bounds, thrust/mass-flow maps and
        ignition/shutdown delays.
    usable_propellant : float
        Usable propellant mass in kg.  Residual propellant is excluded and is
        added by the motor's propellant-mass helpers.
    actuators : mapping of str to Actuator, optional
        Actuator configuration for ``ignition``, ``throttle``, ``gimbal_x``
        and ``gimbal_y`` (and optionally ``rcs_x``, ``rcs_y``, ``rcs_z``).
        Missing channels use defaults; passed actuator instances are cloned so
        they can be reused as templates.
    sampling_rate : float, optional
        Controller sampling rate in Hz.  :meth:`commit` requires it so the
        look-ahead interval for mid-tick events is known.
    name : str, optional
        Human-readable name.
    """

    def __init__(
        self,
        engine,
        usable_propellant,
        actuators=None,
        sampling_rate=None,
        name="FlightControls",
    ):
        if engine is None:
            raise TypeError("engine is required.")
        for attr in (
            "min_throttle",
            "max_throttle",
            "mass_flow_rate",
            "thrust",
            "vacuum_thrust",
            "ignition_delay_s",
            "shutdown_delay_s",
        ):
            if not hasattr(engine, attr):
                raise TypeError("engine must be an EngineModel-like object.")
        self.engine = engine
        usable = _as_finite(usable_propellant, "usable_propellant")
        if usable < 0:
            raise ValueError("usable_propellant must be non-negative.")
        self.usable_propellant = usable
        self.name = str(name)

        if sampling_rate is not None:
            sampling_rate = _as_finite(sampling_rate, "sampling_rate")
            if sampling_rate <= 0:
                raise ValueError("sampling_rate must be positive.")
            self.sampling_rate = sampling_rate
            self.period = 1.0 / sampling_rate
        else:
            self.sampling_rate = None
            self.period = None

        self._actuators = self._resolve_actuators(actuators)

        # Zero-order-held command targets written by guidance.
        self._commands = {
            "ignition": 0.0,
            "throttle": float(engine.min_throttle),
            "gimbal_x": 0.0,
            "gimbal_y": 0.0,
            "rcs_x": 0.0,
            "rcs_y": 0.0,
            "rcs_z": 0.0,
        }
        self._initial_commands = dict(self._commands)

        # Effective propulsion timeline (piecewise-constant segments).
        self._seg_times = []
        self._seg_states = []
        self._seg_mdots = []
        self._seg_used = []

        # Future delayed transition that has not yet been materialized.
        self._pending = None
        self._last_tick = None

        self.propellant_exhausted = False
        self.exhaustion_time = None

        # Events scheduled during the most recent commit() call.
        self.last_commit_events = ()

        self._log = {column: [] for column in _LOG_COLUMNS}

    # ------------------------------------------------------------------
    # Actuator setup
    # ------------------------------------------------------------------
    def _default_actuators(self):
        engine = self.engine
        return {
            "ignition": Actuator(
                limits=(0.0, 1.0),
                initial_value=0.0,
                name="Ignition",
            ),
            "throttle": Actuator(
                limits=(engine.min_throttle, engine.max_throttle),
                initial_value=engine.min_throttle,
                name="Throttle",
            ),
            "gimbal_x": Actuator(limits=None, initial_value=0.0, name="Gimbal X"),
            "gimbal_y": Actuator(limits=None, initial_value=0.0, name="Gimbal Y"),
            "rcs_x": Actuator(limits=None, initial_value=0.0, name="RCS X"),
            "rcs_y": Actuator(limits=None, initial_value=0.0, name="RCS Y"),
            "rcs_z": Actuator(limits=None, initial_value=0.0, name="RCS Z"),
        }

    def _resolve_actuators(self, actuators):
        result = self._default_actuators()
        if actuators is not None:
            if not hasattr(actuators, "items"):
                raise ValueError(
                    "actuators must be a mapping of channel name to Actuator."
                )
            for channel, template in actuators.items():
                if channel not in ACTUATOR_CHANNELS:
                    raise ValueError(
                        f"Unknown actuator channel {channel!r}; expected one of "
                        f"{ACTUATOR_CHANNELS}."
                    )
                if not isinstance(template, Actuator):
                    raise ValueError(
                        f"Actuator for channel {channel!r} must be an Actuator "
                        "instance."
                    )
                result[channel] = template.copy()

        engine = self.engine
        tol = 1e-12
        throttle = result["throttle"]
        if throttle.limits is None:
            raise ValueError("The throttle actuator must define finite limits.")
        if (
            throttle.limits[0] < engine.min_throttle - tol
            or throttle.limits[1] > engine.max_throttle + tol
        ):
            raise ValueError(
                "Throttle actuator limits must lie within the engine throttle "
                f"range [{engine.min_throttle:g}, {engine.max_throttle:g}], got "
                f"{throttle.limits}."
            )
        ignition = result["ignition"]
        if ignition.limits is None:
            raise ValueError("The ignition actuator must define finite limits.")
        if ignition.limits[0] < -tol or ignition.limits[1] > 1.0 + tol:
            raise ValueError(
                "Ignition actuator limits must lie within [0, 1], got "
                f"{ignition.limits}."
            )
        return result

    # ------------------------------------------------------------------
    # Controller-facing command surface
    # ------------------------------------------------------------------
    def _set_channel(self, channel, value):
        self._commands[channel] = _as_finite(value, channel)

    @property
    def ignition(self):
        """Commanded ignition channel (0 off, 1 on)."""
        return self._commands["ignition"]

    @ignition.setter
    def ignition(self, value):
        self._set_channel("ignition", value)

    @property
    def throttle(self):
        """Commanded throttle fraction."""
        return self._commands["throttle"]

    @throttle.setter
    def throttle(self, value):
        self._set_channel("throttle", value)

    @property
    def gimbal_x(self):
        """Commanded gimbal-x deflection."""
        return self._commands["gimbal_x"]

    @gimbal_x.setter
    def gimbal_x(self, value):
        self._set_channel("gimbal_x", value)

    @property
    def gimbal_y(self):
        """Commanded gimbal-y deflection."""
        return self._commands["gimbal_y"]

    @gimbal_y.setter
    def gimbal_y(self, value):
        self._set_channel("gimbal_y", value)

    @property
    def rcs_torque(self):
        """Commanded body-axis RCS torque triple (logged only in this phase)."""
        return (
            self._commands["rcs_x"],
            self._commands["rcs_y"],
            self._commands["rcs_z"],
        )

    @rcs_torque.setter
    def rcs_torque(self, value):
        if isinstance(value, (str, bytes)):
            raise ValueError("rcs_torque must be a length-3 sequence.")
        try:
            x, y, z = value
        except (TypeError, ValueError) as error:
            raise ValueError("rcs_torque must be a length-3 sequence.") from error
        self._set_channel("rcs_x", x)
        self._set_channel("rcs_y", y)
        self._set_channel("rcs_z", z)

    def set_command(
        self,
        ignition=None,
        throttle=None,
        gimbal_x=None,
        gimbal_y=None,
        rcs_torque=None,
    ):
        """Set one or more command channels in a single call."""
        if ignition is not None:
            self.ignition = ignition
        if throttle is not None:
            self.throttle = throttle
        if gimbal_x is not None:
            self.gimbal_x = gimbal_x
        if gimbal_y is not None:
            self.gimbal_y = gimbal_y
        if rcs_torque is not None:
            self.rcs_torque = rcs_torque

    @property
    def achieved_ignition(self):
        """Achieved ignition channel after the last tick."""
        return self._actuators["ignition"].value

    @property
    def achieved_throttle(self):
        """Achieved throttle channel after the last tick."""
        return self._actuators["throttle"].value

    @property
    def achieved_gimbal_x(self):
        """Achieved gimbal-x channel after the last tick."""
        return self._actuators["gimbal_x"].value

    @property
    def achieved_gimbal_y(self):
        """Achieved gimbal-y channel after the last tick."""
        return self._actuators["gimbal_y"].value

    @property
    def achieved_rcs_torque(self):
        """Achieved RCS torque triple after the last tick."""
        return (
            self._actuators["rcs_x"].value,
            self._actuators["rcs_y"].value,
            self._actuators["rcs_z"].value,
        )

    def _achieved_channel_at(self, channel, t):
        """Zero-order-held achieved value of one channel at time ``t``.

        Reads the tick log by bisect; before the first committed tick the
        actuator's initial value is returned.  Pure read-only, safe for RHS
        evaluation and post-flight queries.
        """
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        index = self._log_index_at(time)
        if index < 0:
            return self._actuators[channel].initial_value
        return self._log[f"achieved_{channel}"][index]

    def achieved_gimbal_at(self, t):
        """Achieved gimbal pair ``(x, y)`` in radians at time ``t``.

        Zero-order-held from the control tick log (WP4 TVC lookup).
        """
        return (
            self._achieved_channel_at("gimbal_x", t),
            self._achieved_channel_at("gimbal_y", t),
        )

    def achieved_rcs_torque_at(self, t):
        """Achieved RCS torque triple in N·m at time ``t``.

        Zero-order-held from the control tick log (WP4 RCS lookup).
        """
        return (
            self._achieved_channel_at("rcs_x", t),
            self._achieved_channel_at("rcs_y", t),
            self._achieved_channel_at("rcs_z", t),
        )

    @property
    def engine_on(self):
        """Whether the engine is effectively firing at the last tick."""
        if self._last_tick is None:
            return False
        return self.on_at(self._last_tick)

    @property
    def propellant_used(self):
        """Usable propellant consumed up to the last tick, in kg."""
        if self._last_tick is None:
            return 0.0
        return self.propellant_used_at(self._last_tick)

    @property
    def propellant_mass(self):
        """Remaining usable propellant after the last tick, in kg."""
        return max(self.usable_propellant - self.propellant_used, 0.0)

    @property
    def time(self):
        """Time of the last committed control tick (``None`` before any)."""
        return self._last_tick

    # ------------------------------------------------------------------
    # Timeline helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _time_eps(time):
        return max(1e-12, abs(float(time)) * 1e-12)

    @staticmethod
    def _mass_tol(usable):
        return max(1e-12, usable * 1e-12)

    def _segment_index_at(self, time):
        time = float(time)
        if not self._seg_times:
            return -1
        return bisect.bisect_right(self._seg_times, time) - 1

    def _timeline_throttle(self, time):
        index = self._segment_index_at(time)
        if index < 0:
            return 0.0
        return float(self._seg_states[index])

    def _mdot(self, throttle):
        if throttle <= 0:
            return 0.0
        return float(self.engine.mass_flow_rate(throttle))

    def _append_segment(self, time, state, used_override=None):
        """Append (or replace at the same start time) a timeline segment."""
        time = float(time)
        state = float(state)
        if not math.isfinite(time):
            raise ValueError(f"Segment time must be finite, got {time!r}.")
        if not math.isfinite(state) or state < 0:
            raise ValueError(
                f"Segment throttle must be finite and >= 0, got {state!r}."
            )
        if state > 0:
            # Validate against engine map bounds (raises for out-of-range).
            self.engine._validate_throttle(state)

        if self._seg_times:
            last_time = self._seg_times[-1]
            eps = self._time_eps(last_time)
            if time <= last_time + eps:
                if time < last_time - eps:
                    raise ValueError(
                        "Timeline segments must be time-ordered; got "
                        f"{time} after {last_time}."
                    )
                if state != self._seg_states[-1]:
                    self._seg_states[-1] = state
                    self._seg_mdots[-1] = self._mdot(state)
                if used_override is not None:
                    self._seg_used[-1] = float(used_override)
                return
            used = (
                self._used_for_time(time)
                if used_override is None
                else float(used_override)
            )
            if state == self._seg_states[-1]:
                return
        else:
            used = 0.0 if used_override is None else float(used_override)
            if state <= 0 and used_override is None:
                return

        self._seg_times.append(time)
        self._seg_states.append(state)
        self._seg_mdots.append(self._mdot(state))
        self._seg_used.append(float(used))

    def _used_for_time(self, t):
        if not self._seg_times:
            return 0.0
        time = float(t)
        if time < 0:
            return 0.0
        index = bisect.bisect_right(self._seg_times, time) - 1
        if index < 0:
            return 0.0
        elapsed = max(time - self._seg_times[index], 0.0)
        used = self._seg_used[index] + self._seg_mdots[index] * elapsed
        return float(min(max(used, 0.0), self.usable_propellant))

    def _exhaustion_time_from(self, start, used_at_start, throttle):
        """Analytic exhaustion time for constant ``throttle`` from ``start``."""
        if throttle <= 0:
            return None
        mdot = self._mdot(throttle)
        if mdot <= 0:
            return None
        remaining = self.usable_propellant - float(used_at_start)
        if remaining <= self._mass_tol(self.usable_propellant):
            return float(start)
        return float(start) + remaining / mdot

    def _mark_exhausted(self, time, tick, horizon, new_events):
        """Truncate the timeline at ``time`` and latch exhaustion."""
        time = float(time)
        self._pending = None
        self.propellant_exhausted = True
        self.exhaustion_time = time
        self._append_segment(time, 0.0, used_override=self.usable_propellant)
        if time > tick + _TIME_TOL and time < horizon - _TIME_TOL:
            new_events.append(time)

    # ------------------------------------------------------------------
    # Tick commit
    # ------------------------------------------------------------------
    def commit(self, time):
        """Commit the current commands at control tick ``time``.

        Advances the actuator bank by the elapsed tick interval, resolves
        delayed ignition/shutdown transitions and propellant exhaustion,
        appends the effective timeline segment(s), logs one row, and returns
        newly scheduled future event times that fall strictly inside the next
        control period.
        """
        if self.sampling_rate is None or self.period is None:
            raise ValueError("commit() requires FlightControls.sampling_rate.")
        tick = float(time)
        if not math.isfinite(tick):
            raise ValueError(f"Control tick time must be finite, got {time!r}.")
        if tick < -_TIME_TOL:
            raise ValueError(f"Control tick time must be non-negative, got {tick}.")
        if self._last_tick is not None:
            if tick < self._last_tick - _TIME_TOL:
                raise ValueError(
                    f"Control ticks must be non-decreasing; got {tick} after "
                    f"{self._last_tick}."
                )
            if abs(tick - self._last_tick) <= _TIME_TOL:
                return ()
        dt = 0.0 if self._last_tick is None else max(0.0, tick - self._last_tick)
        horizon = tick + self.period
        new_events = []

        # 1. Advance the actuator bank to this tick.
        achieved = {
            channel: self._actuators[channel].step(self._commands[channel], dt)
            for channel in ACTUATOR_CHANNELS
        }
        desired_on = achieved["ignition"] >= 0.5
        achieved_throttle = float(achieved["throttle"])

        # 2. Effective state at the tick from the existing timeline.
        effective_throttle = self._timeline_throttle(tick)
        effective_on = effective_throttle > 0
        just_turned_on = False
        mass_tol = self._mass_tol(self.usable_propellant)

        # Detect exhaustion that happened exactly at/before this tick and was
        # left unmarked because it landed on the previous look-ahead horizon.
        if not self.propellant_exhausted and effective_on:
            used_tick = self._used_for_time(tick)
            if self.usable_propellant - used_tick <= mass_tol:
                index = self._segment_index_at(tick)
                seg_start = self._seg_times[index]
                seg_used = self._seg_used[index]
                mdot = self._seg_mdots[index]
                if mdot > 0:
                    if seg_used >= self.usable_propellant - mass_tol:
                        exhaustion = seg_start
                    else:
                        exhaustion = (
                            seg_start + (self.usable_propellant - seg_used) / mdot
                        )
                    exhaustion = min(exhaustion, tick)
                else:
                    exhaustion = tick
                self._mark_exhausted(exhaustion, tick, horizon, [])
                effective_throttle = 0.0
                effective_on = False

        # 3. Complete a pending transition due at this tick.
        if self._pending is not None:
            pending = self._pending
            if pending["effective_time"] <= tick + _TIME_TOL:
                self._pending = None
                if self.propellant_exhausted:
                    effective_on = False
                    effective_throttle = 0.0
                elif pending["on"]:
                    effective_on = True
                    effective_throttle = float(pending["throttle"])
                    just_turned_on = True
                else:
                    effective_on = False
                    effective_throttle = 0.0

        # 4. Resolve desired state against the engine state machine.
        if self.propellant_exhausted:
            self._pending = None
            effective_on = False
            effective_throttle = 0.0
            just_turned_on = False
            segment_throttle = 0.0
        else:
            pending = self._pending
            if pending is not None and desired_on != pending["on"]:
                # New command supersedes the pending transition.
                self._pending = None
                if desired_on != effective_on:
                    self._start_transition(tick, desired_on, achieved_throttle)
            elif pending is None and desired_on != effective_on:
                self._start_transition(tick, desired_on, achieved_throttle)

            # Apply a zero-delay transition immediately.
            if self._pending is not None:
                pending = self._pending
                if pending["effective_time"] <= tick + _TIME_TOL:
                    self._pending = None
                    if pending["on"]:
                        effective_on = True
                        effective_throttle = float(pending["throttle"])
                        just_turned_on = True
                    else:
                        effective_on = False
                        effective_throttle = 0.0
                        just_turned_on = False

            if effective_on:
                if just_turned_on:
                    segment_throttle = float(effective_throttle)
                else:
                    segment_throttle = achieved_throttle
            else:
                segment_throttle = 0.0
                just_turned_on = False

            # Zero usable propellant remaining on an attempted ignition:
            # latch exhaustion at the tick and stay off.
            if segment_throttle > 0:
                used_tick = self._used_for_time(tick)
                if self.usable_propellant - used_tick <= mass_tol:
                    self._mark_exhausted(tick, tick, horizon, [])
                    segment_throttle = 0.0
                    effective_on = False
                    effective_throttle = 0.0
                    just_turned_on = False

        self._append_segment(tick, segment_throttle)

        # 5. Look ahead by one control period: expose mid-tick transitions,
        #    account propellant and truncate at exhaustion.
        if not self.propellant_exhausted:
            pending = self._pending
            event_inside = None
            if pending is not None:
                due = float(pending["effective_time"])
                if tick + _TIME_TOL < due < horizon - _TIME_TOL:
                    event_inside = due

            state = segment_throttle
            interval_start = tick
            if event_inside is not None:
                start_exhaustion = None
                if state > 0:
                    start_exhaustion = self._exhaustion_time_from(
                        interval_start,
                        self._used_for_time(interval_start),
                        state,
                    )
                if (
                    start_exhaustion is not None
                    and start_exhaustion <= event_inside + self._time_eps(event_inside)
                ):
                    if start_exhaustion > event_inside:
                        start_exhaustion = event_inside
                    self._mark_exhausted(start_exhaustion, tick, horizon, new_events)
                else:
                    pending = self._pending
                    self._pending = None
                    new_state = float(pending["throttle"]) if pending["on"] else 0.0
                    self._append_segment(event_inside, new_state)
                    new_events.append(event_inside)
                    interval_start = event_inside
                    state = new_state

            if not self.propellant_exhausted and state > 0:
                exhaustion = self._exhaustion_time_from(
                    interval_start,
                    self._used_for_time(interval_start),
                    state,
                )
                if exhaustion is not None and exhaustion < horizon - self._time_eps(
                    horizon
                ):
                    if exhaustion < interval_start:
                        exhaustion = interval_start
                    self._mark_exhausted(exhaustion, tick, horizon, new_events)

        # 6. Record the log row and finish the tick.
        self._record_log_row(tick, achieved)
        self._last_tick = tick
        self.last_commit_events = tuple(sorted(set(new_events)))
        return self.last_commit_events

    def _start_transition(self, tick, desired_on, achieved_throttle):
        engine = self.engine
        delay = (
            float(engine.ignition_delay_s)
            if desired_on
            else float(engine.shutdown_delay_s)
        )
        if delay < 0 or not math.isfinite(delay):
            raise ValueError("Engine delays must be finite and non-negative.")
        if delay == 0.0:
            self._pending = {
                "on": bool(desired_on),
                "effective_time": float(tick),
                "throttle": float(achieved_throttle) if desired_on else 0.0,
            }
            return
        self._pending = {
            "on": bool(desired_on),
            "effective_time": float(tick) + delay,
            "throttle": float(achieved_throttle) if desired_on else 0.0,
        }

    def take_new_events(self):
        """Return and clear the event times scheduled by the latest commit."""
        events = self.last_commit_events
        self.last_commit_events = ()
        return events

    def _record_log_row(self, tick, achieved):
        log = self._log
        engine_on = 1.0 if self.on_at(tick) else 0.0
        log["time"].append(tick)
        log["commanded_ignition"].append(self._commands["ignition"])
        log["commanded_throttle"].append(self._commands["throttle"])
        log["commanded_gimbal_x"].append(self._commands["gimbal_x"])
        log["commanded_gimbal_y"].append(self._commands["gimbal_y"])
        log["commanded_rcs_x"].append(self._commands["rcs_x"])
        log["commanded_rcs_y"].append(self._commands["rcs_y"])
        log["commanded_rcs_z"].append(self._commands["rcs_z"])
        log["achieved_ignition"].append(achieved["ignition"])
        log["achieved_throttle"].append(achieved["throttle"])
        log["achieved_gimbal_x"].append(achieved["gimbal_x"])
        log["achieved_gimbal_y"].append(achieved["gimbal_y"])
        log["achieved_rcs_x"].append(achieved["rcs_x"])
        log["achieved_rcs_y"].append(achieved["rcs_y"])
        log["achieved_rcs_z"].append(achieved["rcs_z"])
        log["engine_on"].append(engine_on)
        log["throttle_applied"].append(self.throttle_at(tick))
        log["mass_flow_rate"].append(self.mass_flow_at(tick))
        log["propellant_used"].append(self.propellant_used_at(tick))

    # ------------------------------------------------------------------
    # Engine-facing time-addressable source protocol
    # ------------------------------------------------------------------
    def _index_at(self, t):
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        if time < 0 or not self._seg_times:
            return None
        index = bisect.bisect_right(self._seg_times, time) - 1
        return index if index >= 0 else None

    def on_at(self, t):
        """Whether the engine is firing at time ``t``."""
        index = self._index_at(t)
        return bool(index is not None and self._seg_states[index] > 0)

    def throttle_at(self, t):
        """Applied throttle fraction at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None:
            return 0.0
        return float(self._seg_states[index])

    def mass_flow_at(self, t):
        """Propellant mass flow rate in kg/s at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None:
            return 0.0
        return float(self._seg_mdots[index])

    def propellant_used_at(self, t):
        """Usable propellant consumed by time ``t``, in kg."""
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        return self._used_for_time(time)

    def propellant_mass_at(self, t):
        """Usable propellant remaining at time ``t``, in kg."""
        return float(max(self.usable_propellant - self.propellant_used_at(t), 0.0))

    def vacuum_thrust_at(self, t):
        """Vacuum thrust in N at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None or self._seg_states[index] <= 0:
            return 0.0
        return float(self.engine.vacuum_thrust(self._seg_states[index]))

    def thrust_at(self, t, ambient_pressure=0.0):
        """Ambient-corrected net thrust in N at time ``t``."""
        index = self._index_at(t)
        if index is None or self._seg_states[index] <= 0:
            return 0.0
        return float(self.engine.thrust(self._seg_states[index], ambient_pressure))

    def isp_vacuum_at(self, t):
        """Vacuum specific impulse in s at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None or self._seg_states[index] <= 0:
            return 0.0
        return float(self.engine.isp_vacuum(self._seg_states[index]))

    @property
    def boundaries(self):
        """Sorted realized effective transition times (> 0)."""
        return tuple(float(t) for t in self._seg_times if t > 0)

    @property
    def on_segments(self):
        """List of effective ``(start, end, throttle, mdot)`` on-segments."""
        segments = []
        for index, state in enumerate(self._seg_states):
            if state <= 0:
                continue
            start = float(self._seg_times[index])
            if index + 1 < len(self._seg_times):
                end = float(self._seg_times[index + 1])
            else:
                end = math.inf
            segments.append((start, end, float(state), float(self._seg_mdots[index])))
        return segments

    @property
    def last_on_time(self):
        """Time of the last effective cut-off or exhaustion, if any."""
        if not self._seg_times:
            return 0.0
        if self._seg_states[-1] > 0:
            return math.inf
        return float(self._seg_times[-1])

    def finalize(self, t_final):
        """Discard speculative timeline/events after the simulated final time.

        ``commit`` looks ahead by one control period when materializing
        mid-tick transitions and exhaustion.  If the flight ended earlier,
        trim the unused tail and synchronize exhaustion state with ``t_final``.
        """
        final_time = float(t_final)
        if not math.isfinite(final_time):
            raise ValueError("t_final must be finite.")
        eps = self._time_eps(final_time)

        # Trim speculative segments past the final simulated time.
        keep = [
            index
            for index, start in enumerate(self._seg_times)
            if start <= final_time + eps
        ]
        if len(keep) < len(self._seg_times):
            self._seg_times = [self._seg_times[i] for i in keep]
            self._seg_states = [self._seg_states[i] for i in keep]
            self._seg_mdots = [self._seg_mdots[i] for i in keep]
            self._seg_used = [self._seg_used[i] for i in keep]

        # An exhaustion scheduled beyond final time did not happen during the
        # simulated flight.
        if (
            self.propellant_exhausted
            and self.exhaustion_time is not None
            and self.exhaustion_time > final_time + eps
        ):
            self.propellant_exhausted = False
            self.exhaustion_time = None

        pending = self._pending
        self._pending = None
        pending_time = None
        if pending is not None:
            due = float(pending["effective_time"])
            if due <= final_time + eps:
                pending_time = min(due, final_time)

        if self.propellant_exhausted:
            self.last_commit_events = ()
            return

        if pending_time is not None:
            new_state = float(pending["throttle"]) if pending["on"] else 0.0
            if not self._seg_times:
                if new_state > 0:
                    self._append_segment(pending_time, new_state)
                    exhaustion = self._exhaustion_time_from(
                        pending_time,
                        self._used_for_time(pending_time),
                        new_state,
                    )
                    if exhaustion is not None and exhaustion <= final_time + eps:
                        self._mark_exhausted(
                            min(exhaustion, final_time), final_time, final_time, []
                        )
                self.last_commit_events = ()
                return

            last_index = len(self._seg_times) - 1
            last_state = self._seg_states[last_index]
            last_start = self._seg_times[last_index]
            # The current segment only lasts until the pending transition;
            # it cannot exhaust after the transition has shut it down.
            if last_state > 0 and last_start <= pending_time + eps:
                exhaustion = self._exhaustion_time_from(
                    last_start, self._seg_used[last_index], last_state
                )
                if exhaustion is not None and exhaustion <= pending_time + eps:
                    self._mark_exhausted(
                        min(exhaustion, pending_time), final_time, final_time, []
                    )
                    self.last_commit_events = ()
                    return
            self._append_segment(pending_time, new_state)
            if new_state > 0:
                exhaustion = self._exhaustion_time_from(
                    pending_time,
                    self._used_for_time(pending_time),
                    new_state,
                )
                if exhaustion is not None and exhaustion <= final_time + eps:
                    self._mark_exhausted(
                        min(exhaustion, final_time), final_time, final_time, []
                    )
        elif self._seg_times:
            # A pending transition due beyond t_final never happens; the
            # current segment lasts through t_final.
            last_index = len(self._seg_times) - 1
            last_state = self._seg_states[last_index]
            last_start = self._seg_times[last_index]
            if last_state > 0 and last_start <= final_time + eps:
                exhaustion = self._exhaustion_time_from(
                    last_start, self._seg_used[last_index], last_state
                )
                if exhaustion is not None and exhaustion <= final_time + eps:
                    self._mark_exhausted(
                        min(exhaustion, final_time), final_time, final_time, []
                    )

        self.last_commit_events = ()

    # ------------------------------------------------------------------
    # Logging and post-flight lookup
    # ------------------------------------------------------------------
    @property
    def control_log(self):
        """Dictionary of per-tick control log columns as numpy arrays."""
        return {
            name: np.asarray(values, dtype=float) for name, values in self._log.items()
        }

    def to_arrays(self):
        """Return the control log table as a dict of numpy arrays."""
        return self.control_log

    @property
    def tick_times(self):
        """Committed control tick times as a numpy array."""
        return np.asarray(self._log["time"], dtype=float)

    def _log_index_at(self, t):
        times = self._log["time"]
        if not times:
            return -1
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        return bisect.bisect_right(times, time) - 1

    def _default_commanded(self):
        return {
            "ignition": self._initial_commands["ignition"],
            "throttle": self._initial_commands["throttle"],
            "gimbal_x": self._initial_commands["gimbal_x"],
            "gimbal_y": self._initial_commands["gimbal_y"],
            "rcs_torque": (
                self._initial_commands["rcs_x"],
                self._initial_commands["rcs_y"],
                self._initial_commands["rcs_z"],
            ),
        }

    def _initial_achieved(self):
        return {
            "ignition": self._actuators["ignition"].initial_value,
            "throttle": self._actuators["throttle"].initial_value,
            "gimbal_x": self._actuators["gimbal_x"].initial_value,
            "gimbal_y": self._actuators["gimbal_y"].initial_value,
            "rcs_torque": (
                self._actuators["rcs_x"].initial_value,
                self._actuators["rcs_y"].initial_value,
                self._actuators["rcs_z"].initial_value,
            ),
        }

    def state_at(self, t):
        """Commanded, achieved and effective control state at time ``t``."""
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        index = self._log_index_at(time)
        if index < 0:
            commanded = self._default_commanded()
            achieved = self._initial_achieved()
        else:
            log = self._log
            commanded = {
                "ignition": log["commanded_ignition"][index],
                "throttle": log["commanded_throttle"][index],
                "gimbal_x": log["commanded_gimbal_x"][index],
                "gimbal_y": log["commanded_gimbal_y"][index],
                "rcs_torque": (
                    log["commanded_rcs_x"][index],
                    log["commanded_rcs_y"][index],
                    log["commanded_rcs_z"][index],
                ),
            }
            achieved = {
                "ignition": log["achieved_ignition"][index],
                "throttle": log["achieved_throttle"][index],
                "gimbal_x": log["achieved_gimbal_x"][index],
                "gimbal_y": log["achieved_gimbal_y"][index],
                "rcs_torque": (
                    log["achieved_rcs_x"][index],
                    log["achieved_rcs_y"][index],
                    log["achieved_rcs_z"][index],
                ),
            }
        return {
            "time": time,
            "commanded": commanded,
            "achieved": achieved,
            "engine_on": self.on_at(time),
            "throttle_applied": self.throttle_at(time),
            "mass_flow_rate": self.mass_flow_at(time),
            "propellant_used": self.propellant_used_at(time),
            "propellant_mass": self.propellant_mass_at(time),
            "commanded_throttle": commanded["throttle"],
            "achieved_throttle": achieved["throttle"],
            "commanded_gimbal_x": commanded["gimbal_x"],
            "commanded_gimbal_y": commanded["gimbal_y"],
            "achieved_gimbal_x": achieved["gimbal_x"],
            "achieved_gimbal_y": achieved["gimbal_y"],
        }

    def command_at(self, t):
        """Commanded control channels at time ``t``."""
        return self.state_at(t)["commanded"]

    def achieved_at(self, t):
        """Achieved actuator channels at time ``t``."""
        return self.state_at(t)["achieved"]

    def __repr__(self):
        return (
            f"<FlightControls engine={self.engine.name!r}, "
            f"ticks={len(self._log['time'])}, "
            f"segments={len(self._seg_times)}, "
            f"exhausted={self.propellant_exhausted}>"
        )
