"""Throttleable single-engine motor model.

``ThrottleableMotor`` wraps an :class:`EngineModel` with dry vehicle hardware
and a lumped propellant mass model.  It deliberately exposes time-dependent
mass properties through explicit helpers rather than RocketPy's legacy
precomputed ``Function`` attributes, because thrust, mass flow and mass
properties now depend on the flight's
:class:`~rocketpy.motors.throttle_profile.ThrottleProfile`.
"""

from __future__ import annotations

import math

import numpy as np

from ..tools import parallel_axis_theorem_from_com
from .engine_model import EngineModel


def _inertia_tuple(inertia, name):
    """Return a 6-tuple ``(I11, I22, I33, I12, I13, I23)``."""
    values = tuple(inertia)
    if len(values) == 3:
        values = (*values, 0.0, 0.0, 0.0)
    if len(values) != 6:
        raise ValueError(f"{name} must have 3 or 6 components, got {len(values)}.")
    values = tuple(float(v) for v in values)
    if not all(math.isfinite(v) for v in values):
        raise ValueError(f"{name} must contain finite values.")
    return values


class ThrottleableMotor:
    """Single restartable throttleable engine with lumped propellant.

    Parameters
    ----------
    engine : EngineModel
        Throttle map, ambient-pressure correction and delay model.
    dry_mass : float
        Motor dry mass in kg.
    dry_inertia : sequence of float
        Motor dry inertia tensor about its dry center of mass, in kg·m².
        Either ``(I11, I22, I33)`` or
        ``(I11, I22, I33, I12, I13, I23)``.
    nozzle_radius : float
        Nozzle exit radius in m (stored for compatibility; exit area comes
        from the engine model).
    center_of_dry_mass_position : float, optional
        Position of the motor dry center of mass in motor coordinates, m.
    propellant_initial_mass : float, optional
        Total loaded propellant mass at launch (usable + residual), in kg.
        If omitted, ``usable_propellant + propellant_residual_mass`` is used.
    propellant_residual_mass : float, optional
        Unusable residual propellant mass left when the engine exhausts.
    propellant_center_of_mass_position : float, optional
        Fixed position of the lumped propellant center of mass in motor
        coordinates, m.  Defaults to ``center_of_dry_mass_position``.
    propellant_inertia : sequence of float, optional
        Propellant inertia tensor about its own center of mass at the initial
        fill, kg·m².  It is scaled linearly with remaining propellant mass.
    usable_propellant : float, optional
        Convenience alternative to ``propellant_initial_mass``; total loaded
        mass becomes ``usable_propellant + propellant_residual_mass``.
    nozzle_position : float, optional
        Nozzle exit position in motor coordinates, m.  Default 0.
    gimbal_pivot_position : float, optional
        Gimbal pivot position in motor coordinates, m.  This is the point
        about which thrust vector control rotates the thrust vector; the
        TVC moment about the center of mass is ``(r_pivot - r_cm) × F``.
        ``None`` (default) places the pivot at ``nozzle_position``.
        Engines without a modeled gimbal should keep the gimbal actuator
        limits at zero so the same path degrades cleanly.
    coordinate_system_orientation : str, optional
        ``"nozzle_to_combustion_chamber"`` or
        ``"combustion_chamber_to_nozzle"``.
    name : str, optional
        Motor name.
    """

    def __init__(
        self,
        engine,
        dry_mass,
        dry_inertia,
        nozzle_radius,
        center_of_dry_mass_position=0.0,
        propellant_initial_mass=None,
        propellant_residual_mass=0.0,
        propellant_center_of_mass_position=None,
        propellant_inertia=(0.0, 0.0, 0.0),
        usable_propellant=None,
        nozzle_position=0.0,
        gimbal_pivot_position=None,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
        name="Throttleable Motor",
    ):
        if not isinstance(engine, EngineModel):
            raise TypeError("engine must be an EngineModel instance.")
        self.engine = engine
        self.name = str(name)

        if coordinate_system_orientation == "nozzle_to_combustion_chamber":
            self._csys = 1
        elif coordinate_system_orientation == "combustion_chamber_to_nozzle":
            self._csys = -1
        else:
            raise ValueError(
                "Invalid coordinate_system_orientation. Options are "
                "'nozzle_to_combustion_chamber' and "
                "'combustion_chamber_to_nozzle'."
            )
        self.coordinate_system_orientation = coordinate_system_orientation

        dry_mass = float(dry_mass)
        if not math.isfinite(dry_mass) or dry_mass < 0:
            raise ValueError("dry_mass must be finite and non-negative.")
        self.dry_mass = dry_mass
        dry_inertia = _inertia_tuple(dry_inertia, "dry_inertia")
        (
            self.dry_I_11,
            self.dry_I_22,
            self.dry_I_33,
            self.dry_I_12,
            self.dry_I_13,
            self.dry_I_23,
        ) = dry_inertia

        nozzle_radius = float(nozzle_radius)
        if not math.isfinite(nozzle_radius) or nozzle_radius <= 0:
            raise ValueError("nozzle_radius must be positive.")
        self.nozzle_radius = nozzle_radius
        self.nozzle_area = math.pi * nozzle_radius**2
        self.nozzle_position = float(nozzle_position)
        if gimbal_pivot_position is None:
            self.gimbal_pivot_position = self.nozzle_position
        else:
            pivot = float(gimbal_pivot_position)
            if not math.isfinite(pivot):
                raise ValueError("gimbal_pivot_position must be finite.")
            self.gimbal_pivot_position = pivot
        self.center_of_dry_mass_position = float(center_of_dry_mass_position)

        residual = float(propellant_residual_mass)
        if not math.isfinite(residual) or residual < 0:
            raise ValueError("propellant_residual_mass must be non-negative.")
        if propellant_initial_mass is None:
            if usable_propellant is None:
                raise ValueError(
                    "Provide propellant_initial_mass or usable_propellant."
                )
            initial = float(usable_propellant) + residual
        else:
            initial = float(propellant_initial_mass)
            if usable_propellant is not None:
                expected = float(usable_propellant) + residual
                if not math.isclose(initial, expected, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(
                        "propellant_initial_mass must equal "
                        "usable_propellant + propellant_residual_mass."
                    )
        if not math.isfinite(initial) or initial <= 0:
            raise ValueError("propellant_initial_mass must be positive.")
        if residual > initial + 1e-12:
            raise ValueError(
                "propellant_residual_mass cannot exceed propellant_initial_mass."
            )
        self.propellant_initial_mass = initial
        self.propellant_residual_mass = residual

        prop_cm = (
            self.center_of_dry_mass_position
            if propellant_center_of_mass_position is None
            else float(propellant_center_of_mass_position)
        )
        if not math.isfinite(prop_cm):
            raise ValueError("propellant_center_of_mass_position must be finite.")
        self.propellant_center_of_mass_position = prop_cm
        self.center_of_propellant_mass = prop_cm  # legacy-friendly alias

        prop_inertia = _inertia_tuple(propellant_inertia, "propellant_inertia")
        (
            self.propellant_I_11,
            self.propellant_I_22,
            self.propellant_I_33,
            self.propellant_I_12,
            self.propellant_I_13,
            self.propellant_I_23,
        ) = prop_inertia

    @property
    def usable_propellant(self):
        """Usable propellant mass in kg at launch."""
        return self.propellant_initial_mass - self.propellant_residual_mass

    @property
    def mass(self):
        """Initial total motor mass in kg (dry + all propellant)."""
        return self.dry_mass + self.propellant_initial_mass

    def _validate_profile(self, profile):
        """Check that ``profile`` belongs to this motor's engine."""
        if profile is None:
            raise ValueError("A ThrottleProfile is required for this motor.")
        if getattr(profile, "engine", None) is not self.engine:
            raise ValueError(
                "ThrottleProfile was built for a different EngineModel than this motor."
            )
        return profile

    def _validate_propellant_mass(self, propellant_mass):
        """Clamp/validate remaining propellant mass."""
        mass = float(propellant_mass)
        if not math.isfinite(mass):
            raise ValueError("propellant mass must be finite.")
        tolerance = max(1e-12, self.propellant_initial_mass * 1e-12)
        if mass < self.propellant_residual_mass - tolerance:
            mass = self.propellant_residual_mass
        if mass > self.propellant_initial_mass + tolerance:
            raise ValueError(
                "Remaining propellant mass exceeds initial propellant mass."
            )
        return min(
            max(mass, self.propellant_residual_mass), self.propellant_initial_mass
        )

    # ------------------------------------------------------------------
    # Profile-aware engine state
    # ------------------------------------------------------------------
    def propellant_mass_at(self, t, profile):
        """Remaining total propellant mass (usable + residual) at time ``t``."""
        self._validate_profile(profile)
        return self.propellant_residual_mass + profile.propellant_mass_at(t)

    def usable_propellant_at(self, t, profile):
        """Remaining usable propellant mass at time ``t``."""
        self._validate_profile(profile)
        return profile.propellant_mass_at(t)

    def mass_flow_at(self, t, profile):
        """Propellant mass flow rate in kg/s at time ``t`` (positive)."""
        self._validate_profile(profile)
        return profile.mass_flow_at(t)

    def on_at(self, t, profile):
        """Whether the engine is firing at time ``t``."""
        self._validate_profile(profile)
        return profile.on_at(t)

    def throttle_at(self, t, profile):
        """Commanded throttle fraction at time ``t``."""
        self._validate_profile(profile)
        return profile.throttle_at(t)

    def thrust_at(self, t, ambient_pressure, profile):
        """Ambient-corrected net thrust in N at time ``t``."""
        self._validate_profile(profile)
        return profile.thrust_at(t, ambient_pressure)

    def engine_thrust_at(self, t, ambient_pressure, profile):
        """Alias for :meth:`thrust_at`."""
        return self.thrust_at(t, ambient_pressure, profile)

    # ------------------------------------------------------------------
    # Lumped mass property functions of remaining propellant mass
    # ------------------------------------------------------------------
    def total_mass_for_propellant_mass(self, propellant_mass):
        """Motor total mass (dry + remaining propellant), kg."""
        mass = self._validate_propellant_mass(propellant_mass)
        return self.dry_mass + mass

    def center_of_mass_for_propellant_mass(self, propellant_mass):
        """Motor center of mass in motor coordinates for a fill level."""
        mass = self._validate_propellant_mass(propellant_mass)
        total = self.dry_mass + mass
        if total <= 0:
            return float(self.center_of_dry_mass_position)
        return (
            self.dry_mass * self.center_of_dry_mass_position
            + mass * self.propellant_center_of_mass_position
        ) / total

    def propellant_inertia_for_mass(self, propellant_mass):
        """Propellant inertia tensor about its own CoM at a fill level.

        Inertia scales linearly with remaining propellant mass fraction.
        Returns the 6-tuple ``(I11, I22, I33, I12, I13, I23)``.
        """
        mass = self._validate_propellant_mass(propellant_mass)
        scale = mass / self.propellant_initial_mass
        return (
            self.propellant_I_11 * scale,
            self.propellant_I_22 * scale,
            self.propellant_I_33 * scale,
            self.propellant_I_12 * scale,
            self.propellant_I_13 * scale,
            self.propellant_I_23 * scale,
        )

    def propellant_inertia_derivative_for_mass_flow(self, mass_flow):
        """Time derivative of the propellant inertia tensor.

        ``mass_flow`` is the positive propellant burn rate in kg/s.  Returns
        the 6-tuple derivative in kg·m²/s.
        """
        scale = -float(mass_flow) / self.propellant_initial_mass
        return (
            self.propellant_I_11 * scale,
            self.propellant_I_22 * scale,
            self.propellant_I_33 * scale,
            self.propellant_I_12 * scale,
            self.propellant_I_13 * scale,
            self.propellant_I_23 * scale,
        )

    def inertia_about_motor_cm_for_propellant_mass(self, propellant_mass):
        """Motor inertia tensor about its instantaneous CoM.

        Returns the 6-tuple in kg·m².  Useful for standalone motor checks;
        Rocket combines this with the airframe using its own helper.
        """
        mass = self._validate_propellant_mass(propellant_mass)
        total = self.dry_mass + mass
        if total <= 0:
            return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        cm = self.center_of_mass_for_propellant_mass(mass)
        dry_to_cm = self.center_of_dry_mass_position - cm
        prop_to_cm = self.propellant_center_of_mass_position - cm
        (
            p_i11,
            p_i22,
            p_i33,
            p_i12,
            p_i13,
            p_i23,
        ) = self.propellant_inertia_for_mass(mass)
        return (
            parallel_axis_theorem_from_com(self.dry_I_11, self.dry_mass, dry_to_cm)
            + parallel_axis_theorem_from_com(p_i11, mass, prop_to_cm),
            parallel_axis_theorem_from_com(self.dry_I_22, self.dry_mass, dry_to_cm)
            + parallel_axis_theorem_from_com(p_i22, mass, prop_to_cm),
            self.dry_I_33 + p_i33,
            self.dry_I_12 + p_i12,
            self.dry_I_13 + p_i13,
            self.dry_I_23 + p_i23,
        )

    def __repr__(self):
        return (
            f"<ThrottleableMotor name={self.name!r}, engine={self.engine.name!r}, "
            f"dry_mass={self.dry_mass:g} kg, "
            f"propellant={self.propellant_initial_mass:g} kg>"
        )
