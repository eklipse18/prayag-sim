"""Minimal reaction control system (RCS) body-torque model.

WP4 adds the smallest defensible RCS model: a commanded body-axis torque
triple that is clipped to the available authority and passed through an
optional deadband.  There is no plume, valve or servo dynamics; the upstream
:mod:`rocketpy.control.actuator` bank already provides rate/limit shaping,
and :meth:`RCS.apply` receives the *achieved* actuator output.

The model is applied only in 6-DOF flights of controller-driven rockets that
explicitly attach it with :meth:`rocketpy.rocket.rocket.Rocket.add_rcs`.
Without ``add_rcs``, ``controls.rcs_torque`` commands remain logged-only
(WP3 behavior).  Torques are never applied in rail phases or 3-DOF flights,
which have no attitude dynamics.
"""

from __future__ import annotations

import math


def _as_triple(value, name):
    """Normalize a scalar or length-3 sequence to a float triple."""
    if isinstance(value, (str, bytes)):
        raise ValueError(f"{name} must be a number or a length-3 sequence.")
    try:
        x, y, z = value
    except (TypeError, ValueError):
        try:
            scalar = float(value)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} must be a number or a length-3 sequence, got {value!r}."
            ) from error
        x = y = z = scalar
    result = []
    for component, item in zip(("first", "second", "third"), (x, y, z)):
        try:
            number = float(item)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{name} {component} component must be a finite number, got {item!r}."
            ) from error
        if not math.isfinite(number):
            raise ValueError(
                f"{name} {component} component must be a finite number, got {item!r}."
            )
        result.append(number)
    return tuple(result)


class RCS:
    """Clipped, deadbanded body-axis torque authority for one vehicle.

    Parameters
    ----------
    max_torque : float or sequence of float
        Available torque authority per body axis in N·m.  A scalar applies
        the same limit to all three axes.  Every component must be positive.
    deadband : float or sequence of float, optional
        Torque magnitude at or below which the applied torque is zero, in
        N·m.  A scalar applies the same deadband to all three axes.  Every
        component must be non-negative.  Default is ``0.0``.
    name : str, optional
        Human-readable name.

    Notes
    -----
    :meth:`apply` clips first and then zeroes commands inside the deadband,
    so a deadband wider than the limit yields zero torque.  This is a
    quasi-static model: no plume interaction, valve delay or servo dynamics
    are represented (documented simplification, pending hardware data).
    """

    def __init__(self, max_torque, deadband=0.0, name="RCS"):
        limits = _as_triple(max_torque, "max_torque")
        for limit in limits:
            if limit <= 0:
                raise ValueError(
                    f"max_torque components must be positive, got {limits}."
                )
        self.max_torque = limits

        band = _as_triple(deadband, "deadband")
        for component in band:
            if component < 0:
                raise ValueError(
                    f"deadband components must be non-negative, got {band}."
                )
        self.deadband = band
        self.name = str(name)

    def apply(self, commanded_torque):
        """Clip and deadband a commanded body-axis torque triple.

        Parameters
        ----------
        commanded_torque : sequence of float
            Commanded ``(M_x, M_y, M_z)`` body-frame torques in N·m (the
            achieved RCS actuator output).

        Returns
        -------
        tuple of float
            Applied ``(M_x, M_y, M_z)`` body-frame torques in N·m.
        """
        if isinstance(commanded_torque, (str, bytes)):
            raise ValueError("commanded_torque must be a length-3 sequence.")
        try:
            raw = tuple(commanded_torque)
        except TypeError as error:
            raise ValueError("commanded_torque must be a length-3 sequence.") from error
        if len(raw) != 3:
            raise ValueError(f"commanded_torque must have length 3, got {len(raw)}.")
        applied = []
        for command, limit, band in zip(raw, self.max_torque, self.deadband):
            try:
                value = float(command)
            except (TypeError, ValueError) as error:
                raise ValueError(
                    f"commanded_torque components must be finite numbers, "
                    f"got {command!r}."
                ) from error
            if not math.isfinite(value):
                raise ValueError(
                    f"commanded_torque components must be finite numbers, "
                    f"got {command!r}."
                )
            value = min(max(value, -limit), limit)
            if abs(value) <= band:
                value = 0.0
            applied.append(value)
        return tuple(applied)

    def __repr__(self):
        return (
            f"<RCS(name={self.name!r}, max_torque={self.max_torque}, "
            f"deadband={self.deadband})>"
        )
