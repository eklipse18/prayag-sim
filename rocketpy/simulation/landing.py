"""Landing geometry, touchdown metrics and landing criteria.

This module contains the pure geometry and evaluation helpers used by the
flight-side touchdown event.  The state vector convention matches
:class:`rocketpy.simulation.flight.Flight`::

    [x, y, z, vx, vy, vz, e0, e1, e2, e3, w1, w2, w3]

where ``z`` is the inertial altitude of the center of mass and
``[e0, e1, e2, e3]`` is the body-to-inertial quaternion.
"""

from __future__ import annotations

import math
from numbers import Real

import numpy as np
from scipy.optimize import brentq

from ..mathutils.vector_matrix import Matrix, Vector
from ..rocket.aero_surface import NoseCone

_TOL = 1e-12


def _finite_real(value, name, *, non_negative=True):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite.")
    if non_negative and value < 0.0:
        raise ValueError(f"{name} must be non-negative.")
    return value


class LandingPad:
    """Flat horizontal landing pad reference.

    The landing surface is the plane at ``environment.elevation + height``;
    ``x`` and ``y`` define the pad centre used for the miss-distance metric.

    Parameters
    ----------
    x : float, optional
        Pad centre x coordinate in the launch inertial frame.  Default 0.
    y : float, optional
        Pad centre y coordinate in the launch inertial frame.  Default 0.
    height : float, optional
        Pad surface height above the environment elevation, in metres.
        Must be finite and non-negative.  Default 0.
    """

    def __init__(self, x=0.0, y=0.0, height=0.0):
        self.x = _finite_real(x, "pad x", non_negative=False)
        self.y = _finite_real(y, "pad y", non_negative=False)
        self.height = _finite_real(height, "pad height", non_negative=True)

    def __repr__(self):
        return f"<LandingPad(x={self.x:.3f}, y={self.y:.3f}, height={self.height:.3f})>"


class LandingCriteria:
    """Tunable touchdown success criteria.

    Each metric must be less than or equal to its limit.  Margins are
    reported as ``limit - metric`` (positive means the criterion passed).
    """

    def __init__(
        self,
        max_sink_rate=2.0,
        max_lateral_speed=0.5,
        max_tilt_deg=8.0,
        max_miss_distance=0.5,
    ):
        self.max_sink_rate = _finite_real(max_sink_rate, "max_sink_rate")
        self.max_lateral_speed = _finite_real(max_lateral_speed, "max_lateral_speed")
        self.max_tilt_deg = _finite_real(max_tilt_deg, "max_tilt_deg")
        if self.max_tilt_deg > 180.0:
            raise ValueError("max_tilt_deg must be between 0 and 180 degrees.")
        self.max_miss_distance = _finite_real(max_miss_distance, "max_miss_distance")

    def __repr__(self):
        return (
            f"<LandingCriteria(max_sink_rate={self.max_sink_rate}, "
            f"max_lateral_speed={self.max_lateral_speed}, "
            f"max_tilt_deg={self.max_tilt_deg}, "
            f"max_miss_distance={self.max_miss_distance})>"
        )

    def margins(self, result):
        """Return per-criterion margins for ``result`` (None if unavailable)."""
        values = {
            "sink_rate": (result.sink_rate, self.max_sink_rate),
            "lateral_speed": (result.lateral_speed, self.max_lateral_speed),
            "tilt_deg": (result.tilt_deg, self.max_tilt_deg),
            "miss_distance": (result.miss_distance, self.max_miss_distance),
        }
        margins = {}
        for name, (metric, limit) in values.items():
            margins[name] = None if metric is None else float(limit - metric)
        return margins

    def check(self, result):
        """Return ``{criterion: bool}`` for ``result``."""
        margins = self.margins(result)
        return {
            name: (margin is not None and margin >= 0.0)
            for name, margin in margins.items()
        }


class TouchdownEvent:
    """Record of a detected ground-contact event."""

    def __init__(
        self,
        time,
        state,
        kind="touchdown",
        first_contact_leg=None,
        foot_heights=None,
        contact_leg_indices=(),
        body_altitude=None,
    ):
        self.time = float(time)
        self.state = np.asarray(state, dtype=float).copy()
        self.kind = kind
        self.first_contact_leg = first_contact_leg
        self.foot_heights = (
            None
            if foot_heights is None
            else np.asarray(foot_heights, dtype=float).copy()
        )
        self.contact_leg_indices = tuple(contact_leg_indices)
        self.body_altitude = body_altitude

    def __repr__(self):
        return (
            f"<TouchdownEvent(kind={self.kind!r}, time={self.time:.6f}, "
            f"first_contact_leg={self.first_contact_leg})>"
        )


class LandingResult:
    """Touchdown geometry, metrics, criteria and success flag.

    ``success`` is True only when a leg touchdown occurred, the vehicle is
    statically stable on its projected support polygon, and every configured
    landing criterion passed.  Crashes and flights with no touchdown are
    always unsuccessful.
    """

    def __init__(
        self,
        criteria=None,
        *,
        outcome="no_touchdown",
        touchdown_time=None,
        touchdown_state=None,
        touchdown_position=None,
        touchdown_velocity=None,
        sink_rate=None,
        lateral_speed=None,
        tilt_deg=None,
        miss_distance=None,
        foot_heights=None,
        first_contact_leg=None,
        contact_leg_indices=(),
        support_polygon_margin=None,
        foot_impact_velocities=None,
        engine_on_at_touchdown=None,
        propellant_remaining=None,
        pad=None,
        body_impact_time=None,
        body_impact_state=None,
        event=None,
    ):
        if outcome not in {"touchdown", "body_impact", "no_touchdown"}:
            raise ValueError(
                "outcome must be 'touchdown', 'body_impact' or 'no_touchdown'."
            )
        self.outcome = outcome
        self.criteria = LandingCriteria() if criteria is None else criteria
        if not isinstance(self.criteria, LandingCriteria):
            raise TypeError("criteria must be a LandingCriteria instance.")
        if pad is not None and not isinstance(pad, LandingPad):
            raise TypeError("pad must be a LandingPad instance.")
        self.pad = LandingPad() if pad is None else pad

        self.touchdown_time = None if touchdown_time is None else float(touchdown_time)
        self.touchdown_state = (
            None
            if touchdown_state is None
            else np.asarray(touchdown_state, dtype=float).copy()
        )
        self.touchdown_position = (
            None
            if touchdown_position is None
            else tuple(float(v) for v in touchdown_position)
        )
        self.touchdown_velocity = (
            None
            if touchdown_velocity is None
            else tuple(float(v) for v in touchdown_velocity)
        )
        self.sink_rate = None if sink_rate is None else float(sink_rate)
        self.lateral_speed = None if lateral_speed is None else float(lateral_speed)
        self.tilt_deg = None if tilt_deg is None else float(tilt_deg)
        self.miss_distance = None if miss_distance is None else float(miss_distance)
        self.foot_heights = (
            None
            if foot_heights is None
            else np.asarray(foot_heights, dtype=float).copy()
        )
        self.first_contact_leg = first_contact_leg
        self.contact_leg_indices = tuple(contact_leg_indices)
        self.support_polygon_margin = (
            None if support_polygon_margin is None else float(support_polygon_margin)
        )
        self.foot_impact_velocities = (
            None
            if foot_impact_velocities is None
            else np.asarray(foot_impact_velocities, dtype=float).copy()
        )
        self.engine_on_at_touchdown = engine_on_at_touchdown
        self.propellant_remaining = (
            None if propellant_remaining is None else float(propellant_remaining)
        )
        self.body_impact_time = (
            None if body_impact_time is None else float(body_impact_time)
        )
        self.body_impact_state = (
            None
            if body_impact_state is None
            else np.asarray(body_impact_state, dtype=float).copy()
        )
        if event is not None and not isinstance(event, TouchdownEvent):
            raise TypeError("event must be a TouchdownEvent instance or None.")
        self.event = event

        self.criteria_margins = self.criteria.margins(self)
        self.criteria_results = self.criteria.check(self)
        self.criteria_passed = all(self.criteria_results.values())
        if self.support_polygon_margin is None or self.outcome == "no_touchdown":
            self.tip_over = None
            self.stable = False
        else:
            # Boundary (margin == 0) is not considered statically stable.
            self.stable = self.support_polygon_margin > 0.0
            self.tip_over = not self.stable
        self.success = bool(
            self.outcome == "touchdown"
            and self.touchdown_time is not None
            and self.stable
            and self.criteria_passed
        )

    @property
    def engine_on_at_contact(self):
        """Alias for :attr:`engine_on_at_touchdown` at any contact event."""
        return self.engine_on_at_touchdown

    def __repr__(self):
        return (
            f"<LandingResult(outcome={self.outcome!r}, success={self.success}, "
            f"touchdown_time={self.touchdown_time}, sink_rate={self.sink_rate}, "
            f"tilt_deg={self.tilt_deg}, miss_distance={self.miss_distance})>"
        )

    def summary(self):
        """Return a plain dictionary of the main landing fields."""
        return {
            "outcome": self.outcome,
            "success": self.success,
            "touchdown_time": self.touchdown_time,
            "sink_rate": self.sink_rate,
            "lateral_speed": self.lateral_speed,
            "tilt_deg": self.tilt_deg,
            "miss_distance": self.miss_distance,
            "support_polygon_margin": self.support_polygon_margin,
            "tip_over": self.tip_over,
            "first_contact_leg": self.first_contact_leg,
            "engine_on_at_touchdown": self.engine_on_at_touchdown,
            "propellant_remaining": self.propellant_remaining,
        }


def rotation_matrix(rotation):
    """Return a body-to-inertial :class:`Matrix` from a quaternion or Matrix."""
    if isinstance(rotation, Matrix):
        return rotation
    if isinstance(rotation, (str, bytes)):
        raise TypeError("rotation must be a Matrix or a 4-element quaternion.")
    quaternion = np.asarray(rotation, dtype=float)
    if quaternion.shape != (4,):
        raise ValueError("rotation quaternion must have exactly 4 components.")
    if not np.all(np.isfinite(quaternion)):
        raise ValueError("rotation quaternion must be finite.")
    if float(np.dot(quaternion, quaternion)) <= 0.0:
        raise ValueError("rotation quaternion must be non-zero.")
    return Matrix.transformation(quaternion)


def convex_hull_2d(points):
    """Monotone-chain convex hull of 2D points, returned counter-clockwise."""
    array = np.asarray(points, dtype=float)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError("points must be an (n, 2) array.")
    if array.shape[0] == 0 or not np.all(np.isfinite(array)):
        raise ValueError("points must contain finite 2D coordinates.")
    unique = sorted({(float(x), float(y)) for x, y in array})

    def cross(origin, first, second):
        return (first[0] - origin[0]) * (second[1] - origin[1]) - (
            first[1] - origin[1]
        ) * (second[0] - origin[0])

    if len(unique) <= 2:
        return np.asarray(unique, dtype=float)
    lower = []
    for point in unique:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], point) <= _TOL:
            lower.pop()
        lower.append(point)
    upper = []
    for point in reversed(unique):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], point) <= _TOL:
            upper.pop()
        upper.append(point)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=float)


def support_polygon_margin(projected_points):
    """Signed distance from the origin to the support polygon boundary.

    Parameters
    ----------
    projected_points : (n, 2) array
        Horizontal foot points relative to the CoM horizontal projection.

    Returns
    -------
    float
        Positive when the CoM projection lies strictly inside the convex hull
        of the foot points, zero on the boundary, negative outside.  A
        degenerate (less than three non-collinear) footprint is unstable and
        returns ``-inf``.
    """
    hull = convex_hull_2d(projected_points)
    if len(hull) < 3:
        return float("-inf")
    area_twice = 0.0
    for index in range(len(hull)):
        first = hull[index]
        second = hull[(index + 1) % len(hull)]
        area_twice += first[0] * second[1] - second[0] * first[1]
    if abs(area_twice) <= 1e-15:
        return float("-inf")
    if area_twice < 0.0:
        hull = hull[::-1]
    margin = float("inf")
    for index in range(len(hull)):
        first = hull[index]
        second = hull[(index + 1) % len(hull)]
        dx = second[0] - first[0]
        dy = second[1] - first[1]
        length = math.hypot(dx, dy)
        if length == 0.0:
            continue
        # Signed distance from the origin to the edge's supporting line.
        signed = (dy * first[0] - dx * first[1]) / length
        margin = min(margin, signed)
    return float(margin)


def tilt_angle_deg(rotation):
    """Angle between the body +z axis and the inertial vertical, in degrees."""
    matrix = rotation_matrix(rotation)
    body_axis = matrix @ Vector([0.0, 0.0, 1.0])
    ux, uy, uz = float(body_axis.x), float(body_axis.y), float(body_axis.z)
    horizontal = math.hypot(ux, uy)
    angle = math.atan2(horizontal, uz)
    return math.degrees(angle)


def foot_geometry(gear, state, rotation, com_z_body=0.0):
    """Return inertially rotated foot offsets and altitudes relative to CoM.

    Parameters
    ----------
    gear : LandingGear
        Gear geometry.
    state : sequence
        Flight state with inertial CoM altitude at index 2.
    rotation : Matrix or quaternion
        Body-to-inertial rotation.
    com_z_body : float, optional
        Live body-frame CoM offset in metres.

    Returns
    -------
    tuple of numpy.ndarray
        ``(rotated_offsets, altitudes)`` where ``rotated_offsets`` is (n, 3)
        in inertial axes relative to the CoM and ``altitudes`` is (n,).
    """
    matrix = rotation_matrix(rotation)
    body_offsets = gear.foot_positions_relative_to_com(com_z_body)
    rotated_rows = []
    for offset in body_offsets:
        vector = matrix @ Vector([float(offset[0]), float(offset[1]), float(offset[2])])
        rotated_rows.append([float(vector.x), float(vector.y), float(vector.z)])
    rotated = np.asarray(rotated_rows, dtype=float)
    z = float(state[2])
    if not math.isfinite(z):
        raise ValueError("state z must be finite.")
    return rotated, z + rotated[:, 2]


def airframe_axial_extent_body(rocket):
    """Derive a conservative axial airframe extent in the body frame.

    The extent spans from the most aft known structural point (motor nozzle
    exit, or the rocket reference origin if no motor position is available)
    to the most forward known point (nose-cone tip when present, else the
    furthest aerodynamic-surface reference position), using the same
    body-frame coordinate convention as RocketPy's forces.

    Returns
    -------
    tuple of float
        ``(aft_z_body, fore_z_body)`` relative to the rocket structural
        reference origin.
    """
    csys = rocket._csys  # pylint: disable=protected-access
    aft_candidates = [0.0]
    fore_candidates = [0.0]
    nozzle_position = getattr(rocket, "nozzle_position", None)
    if nozzle_position is not None:
        aft_candidates.append(float(nozzle_position) * csys)
        fore_candidates.append(float(nozzle_position) * csys)
    surfaces = getattr(rocket, "aerodynamic_surfaces", None)
    if surfaces is not None:
        for component in surfaces:
            surface = component.component
            position = component.position
            try:
                axial = float(position.z) * csys
            except (AttributeError, TypeError, ValueError):
                axial = 0.0
            if isinstance(surface, NoseCone):
                fore_candidates.append(axial)
            else:
                aft_candidates.append(axial)
                fore_candidates.append(axial)
    aft = min(aft_candidates)
    fore = max(fore_candidates)
    if fore < aft:
        aft, fore = fore, aft
    return float(aft), float(fore)


def capsule_lowest_altitude(
    state, rotation, radius, aft_z_body, fore_z_body, com_z_body=0.0
):
    """Lowest inertial altitude of an airframe capsule along body z.

    The airframe is approximated by a line segment from ``aft_z_body`` to
    ``fore_z_body`` (relative to the structural reference origin) swept with
    a sphere of radius ``radius``.  The returned height is conservative.
    """
    if isinstance(radius, bool) or not isinstance(radius, Real):
        raise TypeError("radius must be a real number.")
    radius = float(radius)
    if not math.isfinite(radius) or radius < 0.0:
        raise ValueError("radius must be finite and non-negative.")
    matrix = rotation_matrix(rotation)
    aft_offset = Vector([0.0, 0.0, float(aft_z_body) - float(com_z_body)])
    fore_offset = Vector([0.0, 0.0, float(fore_z_body) - float(com_z_body)])
    aft_world = matrix @ aft_offset
    fore_world = matrix @ fore_offset
    return float(state[2]) + min(float(aft_world.z), float(fore_world.z)) - radius


def find_first_root(function, t_low, t_high, *, xtol=1e-12, rtol=1e-12, maxiter=200):
    """Find a root of a bracketed scalar function on ``[t_low, t_high]``.

    Accepts an exact endpoint zero and uses Brent's method otherwise.
    """
    t_low = float(t_low)
    t_high = float(t_high)
    if not (math.isfinite(t_low) and math.isfinite(t_high)):
        raise ValueError("root bracket bounds must be finite.")
    if t_high < t_low:
        raise ValueError("t_high must not be less than t_low.")
    f_low = float(function(t_low))
    f_high = float(function(t_high))
    if not (math.isfinite(f_low) and math.isfinite(f_high)):
        raise ValueError("root function returned a non-finite value.")
    if f_low == 0.0:
        return t_low
    if f_high == 0.0:
        return t_high
    if f_low * f_high > 0.0:
        raise ValueError("root is not bracketed on the supplied interval.")
    return float(brentq(function, t_low, t_high, xtol=xtol, rtol=rtol, maxiter=maxiter))


def _com_z_body(rocket, profile, time):
    """Live body-frame z coordinate of the vehicle center of mass.

    RocketPy's user coordinate frame can be flipped along the symmetry axis
    by ``coordinate_system_orientation``.  The flight body frame always has
    ``+z`` along the nose/thrust direction, so the user-frame CoM coordinate
    is multiplied by ``rocket._csys``.
    """
    csys = float(getattr(rocket, "_csys", 1))
    if getattr(rocket, "is_throttleable", False):
        center_user = rocket.center_of_mass_at(float(time), profile)
    else:
        center = getattr(rocket, "center_of_mass", None)
        if center is None:
            center_user = getattr(rocket, "center_of_dry_mass_position", 0.0)
        elif hasattr(center, "get_value_opt"):
            center_user = center.get_value_opt(float(time))
        elif callable(center):
            center_user = center(float(time))
        else:
            center_user = center
    value = csys * float(center_user)
    if not math.isfinite(value):
        raise ValueError("Rocket center of mass is not finite.")
    return value


def evaluate_landing(
    *,
    outcome,
    criteria,
    gear,
    rocket,
    profile,
    pad,
    time,
    state,
    ground=None,
    engine_on_at_touchdown=None,
    propellant_remaining=None,
    contact_tolerance=1e-6,
    body_altitude=None,
):
    """Build a :class:`LandingResult` from a contact flight state.

    The live body-frame center of mass is evaluated from ``rocket`` and the
    active propulsion source ``profile`` (``ThrottleableMotor``) or legacy
    precomputed center of mass.  ``ground`` is the landing surface altitude;
    when omitted it is ``environment.elevation + pad.height`` for rocket
    objects carrying an environment, or ``pad.height`` otherwise.
    """
    criteria = LandingCriteria() if criteria is None else criteria
    pad = LandingPad() if pad is None else pad
    if not isinstance(criteria, LandingCriteria):
        raise TypeError("criteria must be a LandingCriteria instance.")
    if not isinstance(pad, LandingPad):
        raise TypeError("pad must be a LandingPad instance.")
    if state is None or time is None:
        return LandingResult(
            criteria,
            outcome=outcome,
            pad=pad,
            engine_on_at_touchdown=engine_on_at_touchdown,
            propellant_remaining=propellant_remaining,
        )
    state = np.asarray(state, dtype=float)
    if state.shape != (13,):
        raise ValueError("state must be a 13-element flight state.")
    if outcome not in {"touchdown", "body_impact"}:
        raise ValueError(
            "outcome must be 'touchdown' or 'body_impact' when a contact state "
            "is supplied."
        )
    if ground is None:
        environment = getattr(rocket, "env", None)
        ground = (
            float(environment.elevation) + pad.height
            if environment is not None
            else pad.height
        )
    ground = float(ground)
    if not math.isfinite(ground):
        raise ValueError("ground altitude must be finite.")
    is_touchdown = outcome == "touchdown"
    quaternion = state[6:10]
    matrix = rotation_matrix(quaternion)
    com_z_body = _com_z_body(rocket, profile, time)
    body_offsets = gear.foot_positions_relative_to_com(com_z_body)
    rotated_offsets, altitudes = foot_geometry(gear, state, matrix, com_z_body)
    foot_clearances = altitudes - ground
    min_index = int(np.argmin(foot_clearances))
    if is_touchdown:
        contact_set = {
            int(index)
            for index in np.flatnonzero(np.abs(foot_clearances) <= contact_tolerance)
        }
        contact_set.add(min_index)
        contact_indices = tuple(sorted(contact_set))
    else:
        contact_indices = ()
    margin = support_polygon_margin(rotated_offsets[:, :2])
    tilt = tilt_angle_deg(matrix)
    vx, vy, vz = (float(state[3]), float(state[4]), float(state[5]))
    sink_rate = -vz
    lateral_speed = math.hypot(vx, vy)
    miss = math.hypot(float(state[0]) - pad.x, float(state[1]) - pad.y)
    omega = Vector([float(state[10]), float(state[11]), float(state[12])])
    foot_velocities = []
    for body_offset in body_offsets:
        world_velocity = matrix @ (
            omega
            ^ Vector(
                [float(body_offset[0]), float(body_offset[1]), float(body_offset[2])]
            )
        )
        foot_velocities.append(
            abs(
                Vector(
                    [
                        vx + float(world_velocity.x),
                        vy + float(world_velocity.y),
                        vz + float(world_velocity.z),
                    ]
                )
            )
        )
    event = TouchdownEvent(
        time,
        state,
        kind=outcome,
        first_contact_leg=min_index if is_touchdown else None,
        foot_heights=foot_clearances,
        contact_leg_indices=contact_indices,
        body_altitude=body_altitude,
    )
    return LandingResult(
        criteria,
        outcome=outcome,
        touchdown_time=time if is_touchdown else None,
        touchdown_state=state if is_touchdown else None,
        touchdown_position=(
            tuple(float(value) for value in state[0:3]) if is_touchdown else None
        ),
        touchdown_velocity=(
            tuple(float(value) for value in state[3:6]) if is_touchdown else None
        ),
        sink_rate=sink_rate,
        lateral_speed=lateral_speed,
        tilt_deg=tilt,
        miss_distance=miss,
        foot_heights=foot_clearances,
        first_contact_leg=min_index if is_touchdown else None,
        contact_leg_indices=contact_indices,
        support_polygon_margin=margin,
        foot_impact_velocities=foot_velocities,
        engine_on_at_touchdown=engine_on_at_touchdown,
        propellant_remaining=propellant_remaining,
        pad=pad,
        body_impact_time=time if outcome == "body_impact" else None,
        body_impact_state=state if outcome == "body_impact" else None,
        event=event,
    )


class _CutoffPropulsionSource:
    """Wrap a propulsion command source to cut the engine at contact.

    The cut-off is right-continuous: queries strictly before ``cutoff_time``
    are delegated unchanged, while at and after ``cutoff_time`` the engine is
    off, thrust and mass flow are exactly zero, and propellant mass is frozen
    at its pre-cutoff value.  Landing metrics still record the pre-cutoff
    (left-limit) engine state at the contact instant.  This models an
    instantaneous cut-off that overrides any delayed shutdown command and
    keeps the frozen post-touchdown phase mass-consistent.
    """

    def __init__(self, source, cutoff_time):
        cutoff = float(cutoff_time)
        if not math.isfinite(cutoff):
            raise ValueError("cutoff_time must be finite.")
        self._source = source
        self.cutoff_time = cutoff
        self.engine = source.engine
        self.usable_propellant = source.usable_propellant
        self._frozen_propellant = float(source.propellant_mass_at(cutoff))
        self._frozen_used = float(source.propellant_used_at(cutoff))
        self._cut_on = bool(source.on_at(cutoff))

    def __getattr__(self, name):
        return getattr(self._source, name)

    @property
    def propellant_exhausted(self):
        """Whether the source ran out of usable propellant by the cutoff."""
        source_time = getattr(self._source, "exhaustion_time", None)
        if source_time is not None and float(source_time) > self.cutoff_time:
            return False
        return bool(getattr(self._source, "propellant_exhausted", False))

    @property
    def exhaustion_time(self):
        """Source exhaustion time if it happened at or before the cutoff."""
        source_time = getattr(self._source, "exhaustion_time", None)
        if source_time is None or float(source_time) > self.cutoff_time:
            return None
        return float(source_time)

    def _after(self, t):
        return float(t) >= self.cutoff_time

    def on_at(self, t):
        if self._after(t):
            return False
        return self._source.on_at(t)

    def throttle_at(self, t):
        if self._after(t):
            return 0.0
        return self._source.throttle_at(t)

    def mass_flow_at(self, t):
        if self._after(t):
            return 0.0
        return self._source.mass_flow_at(t)

    def thrust_at(self, t, ambient_pressure=0.0):
        if self._after(t):
            return 0.0
        return self._source.thrust_at(t, ambient_pressure)

    def vacuum_thrust_at(self, t):
        if self._after(t):
            return 0.0
        return self._source.vacuum_thrust_at(t)

    def isp_vacuum_at(self, t):
        if self._after(t):
            return 0.0
        return self._source.isp_vacuum_at(t)

    def propellant_used_at(self, t):
        if self._after(t):
            return self._frozen_used
        return self._source.propellant_used_at(t)

    def propellant_mass_at(self, t):
        if self._after(t):
            return self._frozen_propellant
        return self._source.propellant_mass_at(t)

    @property
    def boundaries(self):
        values = {
            float(boundary)
            for boundary in self._source.boundaries
            if float(boundary) < self.cutoff_time
        }
        if self.cutoff_time > 0.0:
            values.add(self.cutoff_time)
        return tuple(sorted(values))

    @property
    def on_segments(self):
        segments = []
        for start, end, throttle, mdot in self._source.on_segments:
            start = float(start)
            end = float(end)
            if start >= self.cutoff_time:
                continue
            segments.append(
                (start, min(end, self.cutoff_time), float(throttle), float(mdot))
            )
        return segments

    @property
    def last_on_time(self):
        if self._cut_on:
            return self.cutoff_time
        segments = self.on_segments
        if segments:
            return max(segment[1] for segment in segments)
        return float(min(self._source.last_on_time, self.cutoff_time))

    def __repr__(self):
        return (
            f"<CutoffPropulsionSource(cutoff={self.cutoff_time:.6f}, "
            f"cut_on={self._cut_on})>"
        )
