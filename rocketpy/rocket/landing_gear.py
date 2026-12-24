"""Landing gear geometry and mass properties.

A :class:`LandingGear` describes the leg-tip contact points of a vehicle in
the rocket body frame and (optionally) the mass properties of the gear
assembly.  It is a pure configuration object: no simulation state lives here.
The flight-side touchdown event, landing criteria and landing result live in
:mod:`rocketpy.simulation.landing`.

Body frame conventions
----------------------
Foot points are given in the flight body frame: ``+x`` and ``+y`` are lateral,
``+z`` points along the nominal thrust/nose direction.  Coordinates are
relative to the same structural reference origin used by the other rocket
component positions, but expressed in body axes (not the user coordinate
system, which can be flipped by ``coordinate_system_orientation``).
"""

from __future__ import annotations

import math
from numbers import Integral, Real

import numpy as np

from ..mathutils.vector_matrix import Matrix, Vector

_TOL = 1e-9


def _as_finite_vector(value, length, name):
    """Validate and return a finite vector of the requested length."""
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of {length} numbers.")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a sequence of {length} numbers.") from error
    if array.shape != (length,):
        raise ValueError(f"{name} must have exactly {length} components.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    return array


def _validate_inertia(value, name):
    """Validate a length-3 or length-6 inertia specification.

    Returns the symmetric 2-tensor components in RocketPy order
    ``(I11, I22, I33, I12, I13, I23)`` where off-diagonal entries carry the
    standard inertia-tensor sign (``-integral(r_i r_j dm)``).
    """
    if isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must be a length-3 or length-6 sequence.")
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError) as error:
        raise TypeError(f"{name} must be a length-3 or length-6 sequence.") from error
    if array.ndim != 1 or array.shape[0] not in (3, 6):
        raise ValueError(f"{name} must be a length-3 or length-6 sequence.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values.")
    if np.any(array[:3] < 0):
        raise ValueError(f"{name} diagonal moments must be non-negative.")
    if len(array) == 3:
        array = np.concatenate([array, np.zeros(3)])
    return tuple(float(component) for component in array)


def _point_mass_inertia(positions, masses, center):
    """Inertia tensor of point masses about ``center`` (body frame)."""
    i11 = i22 = i33 = i12 = i13 = i23 = 0.0
    for position, mass in zip(positions, masses):
        dx, dy, dz = position - center
        i11 += mass * (dy * dy + dz * dz)
        i22 += mass * (dx * dx + dz * dz)
        i33 += mass * (dx * dx + dy * dy)
        i12 -= mass * dx * dy
        i13 -= mass * dx * dz
        i23 -= mass * dy * dz
    return (i11, i22, i33, i12, i13, i23)


def _is_non_collinear(points, tolerance=1e-12):
    """Return True if the xy projections contain a non-degenerate triangle."""
    rotational_tol = 1e-12
    area_tol = max(tolerance, 1e-24)
    for i in range(len(points)):
        for j in range(i + 1, len(points)):
            for k in range(j + 1, len(points)):
                first = points[j, :2] - points[i, :2]
                second = points[k, :2] - points[i, :2]
                cross = abs(first[0] * second[1] - first[1] * second[0])
                scale = max(
                    float(np.dot(first, first)) * float(np.dot(second, second)),
                    area_tol,
                )
                if cross > rotational_tol * scale and cross > area_tol:
                    return True
    return False


def _rotation_from(rotation):
    """Return a body-to-inertial ``Matrix`` from a quaternion or matrix input."""
    if isinstance(rotation, Matrix):
        return rotation
    if isinstance(rotation, (str, bytes)):
        raise TypeError("rotation must be a Matrix or a 4-element quaternion.")
    quaternion = _as_finite_vector(rotation, 4, "rotation quaternion")
    if float(np.dot(quaternion, quaternion)) <= 0.0:
        raise ValueError("rotation quaternion must be non-zero.")
    return Matrix.transformation(quaternion)


class LandingGear:
    """Landing gear configuration: foot points and optional mass properties.

    Parameters
    ----------
    n_legs : int, optional
        Number of legs when generating an equispaced layout.  Must be at
        least 3.  If ``leg_tip_positions_body`` is given, ``n_legs`` is
        optional and must match its length when supplied.
    leg_length : float, optional
        Vertical drop from ``mount_position`` to the foot plane for a
        generated layout.  Must be positive.
    foot_radius : float, optional
        Radial distance of the generated foot points from the rocket axis.
        Must be positive.
    mount_position : sequence of 3 floats, optional
        Body-frame point about which the generated legs are arranged.
        Default is the structural reference origin ``(0, 0, 0)``.
    leg_tip_positions_body : sequence of (x, y, z), optional
        Explicit body-frame foot points.  At least 3 non-collinear (in the
        horizontal footprint) points are required.  Overrides the generator.
        The order defines the stable leg indices used in landing results.
    leg_mass : float, optional
        Total gear assembly mass in kg.  Default 0.
    leg_center_of_mass_position : sequence of 3 floats, optional
        Gear center of mass in the body frame.  Default: the mass-weighted
        mean of the foot points (equal point masses at each foot).  The
        transverse (x, y) component must be zero within tolerance because
        RocketPy's mass model only supports an axial center of mass.
    leg_inertia : length-3 or length-6 sequence, optional
        Inertia tensor of the gear about its own center of mass in the body
        frame, in RocketPy order ``(I11, I22, I33, I12, I13, I23)``.  A
        length-3 input sets the products of inertia to zero.  Default: the
        tensor of equal point masses at the foot points.
    name : str, optional
        Human-readable name.

    Attributes
    ----------
    leg_tip_positions_body : numpy.ndarray
        ``(n_legs, 3)`` body-frame foot points.
    mass : float
        Gear mass in kg.
    center_of_mass_position : tuple of 3 floats
        Gear center of mass in the body frame.
    inertia : tuple of 6 floats
        Gear inertia tensor about its center of mass in the body frame.
    """

    def __init__(
        self,
        n_legs=None,
        leg_length=None,
        foot_radius=None,
        mount_position=(0.0, 0.0, 0.0),
        leg_tip_positions_body=None,
        leg_mass=0.0,
        leg_center_of_mass_position=None,
        leg_inertia=None,
        name="Landing Gear",
    ):
        mount = _as_finite_vector(mount_position, 3, "mount_position")
        if leg_tip_positions_body is not None:
            if isinstance(leg_tip_positions_body, (str, bytes)):
                raise TypeError("leg_tip_positions_body must be a sequence of points.")
            try:
                positions = np.asarray(leg_tip_positions_body, dtype=float)
            except (TypeError, ValueError) as error:
                raise TypeError(
                    "leg_tip_positions_body must be a sequence of (x, y, z) points."
                ) from error
            if positions.ndim != 2 or positions.shape[1] != 3 or positions.shape[0] < 3:
                raise ValueError(
                    "leg_tip_positions_body must be an (n, 3) array with n >= 3."
                )
            if not np.all(np.isfinite(positions)):
                raise ValueError("leg_tip_positions_body must contain finite values.")
            if n_legs is not None:
                if isinstance(n_legs, bool) or not isinstance(n_legs, Integral):
                    raise TypeError("n_legs must be an integer.")
                if int(n_legs) != positions.shape[0]:
                    raise ValueError(
                        "n_legs must match the number of explicit leg tip positions."
                    )
            self.n_legs = int(positions.shape[0])
        else:
            if isinstance(n_legs, bool) or not isinstance(n_legs, Integral):
                raise TypeError("n_legs must be an integer when generating a layout.")
            self.n_legs = int(n_legs)
            if self.n_legs < 3:
                raise ValueError("Landing gear requires at least 3 legs.")
            self._validate_positive(leg_length, "leg_length")
            self._validate_positive(foot_radius, "foot_radius")
            angles = 2.0 * math.pi * np.arange(self.n_legs) / self.n_legs
            positions = np.column_stack(
                [
                    mount[0] + foot_radius * np.cos(angles),
                    mount[1] + foot_radius * np.sin(angles),
                    np.full(self.n_legs, mount[2] - leg_length),
                ]
            )
        if not _is_non_collinear(positions):
            raise ValueError(
                "Leg tip positions must have a non-degenerate horizontal footprint "
                "(at least three non-collinear x-y points)."
            )

        self.leg_tip_positions_body = positions.copy()
        self.mount_position = tuple(float(component) for component in mount)
        self.leg_length = None if leg_length is None else float(leg_length)
        self.foot_radius = None if foot_radius is None else float(foot_radius)
        self._validate_positive(leg_length, "leg_length", allow_none=True)
        self._validate_positive(foot_radius, "foot_radius", allow_none=True)

        self.mass = self._validate_mass(leg_mass)
        if leg_center_of_mass_position is None:
            center = (
                np.mean(self.leg_tip_positions_body, axis=0)
                if self.mass > 0.0
                else np.zeros(3)
            )
        else:
            center = _as_finite_vector(
                leg_center_of_mass_position, 3, "leg_center_of_mass_position"
            )
        if self.mass > 0.0 and math.hypot(float(center[0]), float(center[1])) > _TOL:
            raise ValueError(
                "Landing gear mass must be symmetric about the body axis: "
                "RocketPy's center of mass has no lateral offset."
            )
        self.center_of_mass_position = tuple(float(component) for component in center)

        if leg_inertia is None:
            if self.mass > 0.0:
                masses = np.full(self.n_legs, self.mass / self.n_legs)
                tensor = _point_mass_inertia(
                    self.leg_tip_positions_body, masses, np.asarray(center)
                )
            else:
                tensor = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        else:
            tensor = _validate_inertia(leg_inertia, "leg_inertia")
        self.inertia = tensor
        if not isinstance(name, str) or not name:
            raise ValueError("LandingGear name must be a non-empty string.")
        self.name = name

    @staticmethod
    def _validate_positive(value, name, allow_none=False):
        if value is None:
            if allow_none:
                return
            raise ValueError(f"{name} is required for a generated layout.")
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real number.")
        value = float(value)
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"{name} must be finite and positive.")
        return value

    @staticmethod
    def _validate_mass(value):
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("leg_mass must be a real number.")
        value = float(value)
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("leg_mass must be finite and non-negative.")
        return value

    def __repr__(self):
        return (
            f"<LandingGear(name={self.name!r}, n_legs={self.n_legs}, "
            f"mass={self.mass:.3f} kg)>"
        )

    def foot_positions_relative_to_com(self, com_z_body=0.0):
        """Return foot points relative to the body-frame CoM offset.

        Parameters
        ----------
        com_z_body : float, optional
            Body-frame z coordinate of the live center of mass relative to the
            structural reference origin, in meters.  Default 0.
        """
        com_z = float(com_z_body)
        if not math.isfinite(com_z):
            raise ValueError("com_z_body must be finite.")
        positions = self.leg_tip_positions_body.copy()
        positions[:, 2] -= com_z
        return positions

    def foot_altitudes(self, state, rotation, com_z_body=0.0):
        """Inertial altitude of every foot for a flight state and attitude.

        Parameters
        ----------
        state : sequence
            Flight state whose index 2 is the inertial z coordinate of the
            center of mass.
        rotation : Matrix or 4-element quaternion
            Body-to-inertial rotation (or quaternion representing it).
        com_z_body : float, optional
            Live body-frame center-of-mass offset in meters.

        Returns
        -------
        numpy.ndarray
            Foot altitudes for each leg, in the leg order supplied at
            construction.
        """
        if isinstance(state, (str, bytes)):
            raise TypeError("state must be a sequence with z at index 2.")
        try:
            z = float(state[2])
        except (TypeError, ValueError, IndexError) as error:
            raise ValueError("state must provide the inertial z at index 2.") from error
        if not math.isfinite(z):
            raise ValueError("state z must be finite.")
        inertia = _rotation_from(rotation)
        offsets = self.foot_positions_relative_to_com(com_z_body)
        rotated = np.array(
            [np.asarray(inertia @ Vector(offset), dtype=float) for offset in offsets],
            dtype=float,
        )
        return z + rotated[:, 2]

    def lowest_point_altitude(self, state, rotation, com_z_body=0.0):
        """Lowest foot-tip inertial altitude for a flight state and attitude."""
        return float(np.min(self.foot_altitudes(state, rotation, com_z_body)))

    def mass_properties_in_user_frame(self, csys):
        """Return gear mass properties converted to Rocket's user frame.

        RocketPy's body frame applies ``csys`` to both the x and z axes
        relative to the user frame (the same convention used for
        aerodynamic surfaces).  For body-symmetric mass (x = y = 0) the
        center of mass only changes its z sign when ``csys == -1``.

        Parameters
        ----------
        csys : int
            Rocket coordinate-system sign (``+1`` tail-to-nose, ``-1``
            nose-to-tail).

        Returns
        -------
        tuple
            ``(mass, center_user, inertia_user)`` where ``center_user`` is a
            3-tuple and ``inertia_user`` is a 6-tuple in RocketPy order.
        """
        if csys not in (-1, 1):
            raise ValueError("csys must be +1 or -1.")
        cx, cy, cz = self.center_of_mass_position
        center_user = (cx * csys, cy, cz * csys)
        i11, i22, i33, i12, i13, i23 = self.inertia
        inertia_user = (i11, i22, i33, i12 * csys, i13, i23 * csys)
        return self.mass, center_user, inertia_user
