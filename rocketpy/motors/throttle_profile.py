"""Time-addressable scripted throttle and ignition profiles.

A profile is built from a list of commands ``(time, on, throttle)``.  Each
command takes effect after the engine's fixed ignition or shutdown delay.  The
result is stored as a small number of constant-throttle engine-on segments.
Within each segment the mass flow is constant, so propellant consumption at
any time can be evaluated analytically from prefix sums.

The profile is immutable after construction.  Flight integration only queries
it; no RocketPy motor object is mutated during a simulation.
"""

from __future__ import annotations

import math

import numpy as np

from .engine_model import EngineModel


class ThrottleProfile:
    """Immutable realized engine schedule with exact propellant accounting.

    Parameters
    ----------
    engine : EngineModel
        Engine whose delays, throttle bounds, thrust and mass flow maps are
        used.
    commands : sequence of (float, bool, float)
        Strictly time-ordered commands.  ``on=False`` shuts the engine down
        (``throttle`` must be zero); ``on=True`` ignites or changes throttle.
    usable_propellant : float
        Usable propellant mass in kg.  If the schedule would burn more than
        this, the profile is truncated at the exact exhaustion time and the
        engine stays off afterwards.
    """

    def __init__(self, engine, commands, usable_propellant):
        if not isinstance(engine, EngineModel):
            raise TypeError("engine must be an EngineModel instance.")
        self.engine = engine
        usable = float(usable_propellant)
        if not np.isfinite(usable) or usable < 0:
            raise ValueError("usable_propellant must be finite and non-negative.")
        self.usable_propellant = usable
        self.commands = tuple(commands)
        self._realize()

    @classmethod
    def from_commands(cls, schedule, engine, usable_propellant):
        """Build a profile from ``(time, on, throttle)`` commands."""
        if isinstance(schedule, (str, bytes)):
            raise TypeError("schedule must be a sequence of commands.")
        commands = []
        for index, item in enumerate(schedule):
            try:
                t_cmd, on, throttle = item
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"Command {index} must be a (time, on, throttle) triple."
                ) from error
            commands.append((float(t_cmd), bool(on), float(throttle)))
        return cls(engine, commands, usable_propellant)

    def _validate_commands(self):
        """Validate command ordering, throttle bounds and delay overlap."""
        if not self.commands:
            return
        previous_time = None
        for index, (t_cmd, on, throttle) in enumerate(self.commands):
            if not math.isfinite(t_cmd):
                raise ValueError(f"Command {index} time must be finite.")
            if t_cmd < 0:
                raise ValueError(f"Command {index} time must be non-negative.")
            if previous_time is not None and t_cmd <= previous_time:
                raise ValueError(
                    "Command times must be strictly increasing; "
                    f"command {index} at {t_cmd} follows {previous_time}."
                )
            if not math.isfinite(throttle):
                raise ValueError(f"Command {index} throttle must be finite.")
            if on:
                # Uses EngineModel validation for a clear range error.
                self.engine._validate_throttle(throttle)
            elif abs(throttle) > 1e-12:
                raise ValueError(
                    f"Command {index} is off but has non-zero throttle {throttle}."
                )
            previous_time = t_cmd

    def _realize(self):
        """Convert commands to effective constant-throttle segments."""
        self._validate_commands()
        engine = self.engine
        # Effective state changes: (time, throttle), starting with off at t=0.
        changes = [(0.0, 0.0)]
        last_effective_time = 0.0
        commanded_on = False
        commanded_throttle = 0.0

        def add_change(time, throttle):
            if time < last_effective_time - 1e-12:
                raise ValueError(
                    "A command takes effect before the previous delayed "
                    f"transition ({time} < {last_effective_time})."
                )
            if time < 0:
                raise ValueError("Effective transition time must be non-negative.")
            if abs(changes[-1][0] - time) <= 1e-12:
                changes[-1] = (time, float(throttle))
            elif abs(changes[-1][1] - float(throttle)) > 1e-12:
                changes.append((time, float(throttle)))
            # If state is unchanged, no boundary is needed.

        for index, (t_cmd, on, throttle) in enumerate(self.commands):
            if on:
                if not commanded_on:
                    effective = t_cmd + engine.ignition_delay_s
                    if t_cmd < last_effective_time - 1e-12:
                        raise ValueError(
                            f"Ignition command {index} at {t_cmd} overlaps the "
                            "previous delayed engine transition."
                        )
                    add_change(effective, throttle)
                    commanded_on = True
                    commanded_throttle = throttle
                    last_effective_time = effective
                else:
                    if t_cmd < last_effective_time - 1e-12:
                        raise ValueError(
                            f"Throttle command {index} at {t_cmd} overlaps the "
                            "delayed ignition transition."
                        )
                    if abs(throttle - commanded_throttle) > 1e-12:
                        add_change(t_cmd, throttle)
                        last_effective_time = t_cmd
                    commanded_throttle = throttle
            else:
                if not commanded_on:
                    raise ValueError(
                        f"Shutdown command {index} at {t_cmd} received while "
                        "the engine is already off."
                    )
                if t_cmd < last_effective_time - 1e-12:
                    raise ValueError(
                        f"Shutdown command {index} at {t_cmd} overlaps the "
                        "previous delayed engine transition."
                    )
                effective = t_cmd + engine.shutdown_delay_s
                add_change(effective, 0.0)
                commanded_on = False
                commanded_throttle = 0.0
                last_effective_time = effective

        # Merge any change that ended up at the same time as its predecessor.
        merged = []
        for time, throttle in changes:
            if merged and abs(merged[-1][0] - time) <= 1e-12:
                merged[-1] = (time, throttle)
            elif not merged or abs(merged[-1][1] - throttle) > 1e-12:
                merged.append((time, throttle))
        if not merged:
            merged = [(0.0, 0.0)]
        if merged[0][0] > 0:
            merged.insert(0, (0.0, 0.0))
        elif merged[0][0] != 0.0:
            # First transition cannot be negative; force origin state.
            raise ValueError("First effective engine state must start at t=0.")

        usable = self.usable_propellant
        used = 0.0
        exhaustion_time = None
        exhausted = False
        tolerance = max(1e-12, usable * 1e-12)
        times = []
        states = []
        mdots = []
        prefix = []

        def push(time, state, mdot, used_value):
            if times and abs(times[-1] - time) <= tolerance:
                states[-1] = float(state)
                mdots[-1] = float(mdot)
                prefix[-1] = float(used_value)
            else:
                times.append(float(time))
                states.append(float(state))
                mdots.append(float(mdot))
                prefix.append(float(used_value))

        for i, (t_start, state) in enumerate(merged):
            if i + 1 < len(merged):
                t_next = merged[i + 1][0]
                duration = t_next - t_start
            else:
                t_next = None
                duration = math.inf

            if state <= 0:
                push(t_start, 0.0, 0.0, used)
                continue

            mdot = engine.mass_flow_rate(state)
            remaining = usable - used
            if remaining <= tolerance:
                exhausted = True
                if exhaustion_time is None:
                    exhaustion_time = t_start
                push(t_start, 0.0, 0.0, used)
                break

            push(t_start, state, mdot, used)
            max_duration = remaining / mdot
            if math.isinf(duration) or max_duration < duration - tolerance:
                exhaustion_time = t_start + max_duration
                exhausted = True
                used = usable
                if exhaustion_time > t_start + tolerance:
                    push(exhaustion_time, 0.0, 0.0, used)
                else:
                    # Degenerate zero-length burn: stay off from the start.
                    states[-1] = 0.0
                    mdots[-1] = 0.0
                    prefix[-1] = used
                break

            used += mdot * duration
            if remaining - mdot * duration <= tolerance:
                # Propellant is consumed exactly at the end of this interval.
                used = usable
                exhausted = True
                exhaustion_time = t_next
                push(t_next, 0.0, 0.0, used)
                break

        # Ensure strictly increasing times after merging (e.g. exhaustion at 0).
        clean_times = [times[0]]
        clean_states = [states[0]]
        clean_mdots = [mdots[0]]
        clean_prefix = [prefix[0]]
        for idx in range(1, len(times)):
            if times[idx] <= clean_times[-1] + tolerance:
                clean_states[-1] = states[idx]
                clean_mdots[-1] = mdots[idx]
                clean_prefix[-1] = prefix[idx]
            else:
                clean_times.append(times[idx])
                clean_states.append(states[idx])
                clean_mdots.append(mdots[idx])
                clean_prefix.append(prefix[idx])

        self._times = np.asarray(clean_times, dtype=float)
        self._states = np.asarray(clean_states, dtype=float)
        self._mdots = np.asarray(clean_mdots, dtype=float)
        self._prefix = np.asarray(clean_prefix, dtype=float)
        self.propellant_exhausted = bool(exhausted)
        self.exhaustion_time = (
            None if exhaustion_time is None else float(exhaustion_time)
        )

    def _index_at(self, t):
        """Return the segment index active at time ``t``."""
        time = float(t)
        if not math.isfinite(time):
            raise ValueError(f"Query time must be finite, got {t!r}.")
        if time < 0:
            return None
        index = int(np.searchsorted(self._times, time, side="right")) - 1
        if index < 0:
            return None
        return index

    def on_at(self, t):
        """Whether the engine is firing at time ``t``."""
        index = self._index_at(t)
        return bool(index is not None and self._states[index] > 0)

    def throttle_at(self, t):
        """Commanded throttle fraction active at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None:
            return 0.0
        return float(self._states[index])

    def mass_flow_at(self, t):
        """Propellant mass flow rate in kg/s at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None:
            return 0.0
        return float(self._mdots[index])

    def propellant_used_at(self, t):
        """Usable propellant consumed by time ``t``, in kg."""
        index = self._index_at(t)
        if index is None:
            return 0.0
        elapsed = max(float(t) - self._times[index], 0.0)
        used = self._prefix[index] + self._mdots[index] * elapsed
        return float(min(max(used, 0.0), self.usable_propellant))

    def propellant_mass_at(self, t):
        """Usable propellant remaining at time ``t``, in kg."""
        return float(max(self.usable_propellant - self.propellant_used_at(t), 0.0))

    def vacuum_thrust_at(self, t):
        """Vacuum thrust in N at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None or self._states[index] <= 0:
            return 0.0
        return float(self.engine.vacuum_thrust(self._states[index]))

    def thrust_at(self, t, ambient_pressure=0.0):
        """Ambient-corrected net thrust in N at time ``t``."""
        index = self._index_at(t)
        if index is None or self._states[index] <= 0:
            return 0.0
        return float(self.engine.thrust(self._states[index], ambient_pressure))

    def isp_vacuum_at(self, t):
        """Vacuum specific impulse in s at time ``t`` (0 when off)."""
        index = self._index_at(t)
        if index is None or self._states[index] <= 0:
            return 0.0
        return float(self.engine.isp_vacuum(self._states[index]))

    @property
    def boundaries(self):
        """Sorted finite effective transition times.

        Includes ignition, throttle changes, cut-off and exhaustion.  Flight
        adds these as time nodes so no integration step spans a jump.
        """
        return tuple(float(t) for t in self._times if t > 0)

    @property
    def on_segments(self):
        """List of effective ``(start, end, throttle, mdot)`` on-segments.

        ``end`` is ``math.inf`` if the engine stays on for the rest of the
        profile.  Exhaustion truncation is already included.
        """
        segments = []
        for i in range(len(self._times)):
            if self._states[i] <= 0:
                continue
            start = float(self._times[i])
            if i + 1 < len(self._times):
                end = float(self._times[i + 1])
            else:
                end = math.inf
            segments.append((start, end, float(self._states[i]), float(self._mdots[i])))
        return segments

    @property
    def last_on_time(self):
        """Time of the last effective cut-off or exhaustion, if any."""
        if self._states[-1] > 0:
            return math.inf
        return float(self._times[-1])

    def __repr__(self):
        return (
            f"<ThrottleProfile engine={self.engine.name!r}, "
            f"segments={len(self.on_segments)}, "
            f"exhausted={self.propellant_exhausted}>"
        )
