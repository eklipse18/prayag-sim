"""Thrust vector control (TVC) geometry helpers.

Pure math for WP4 gimbal physics: mapping a pair of gimbal angles to a
body-frame thrust direction and computing the moment that thrust produces
about the center of mass when it is applied at a gimbal pivot.

Conventions
-----------

The body frame follows RocketPy's convention: ``+z`` is the nominal thrust
direction (nose), ``+x``/``+y`` are the lateral body axes, and rotations are
right-handed about each body axis.

The gimbal angles ``(delta_x, delta_y)`` in radians define the exact unit
thrust direction

.. math::

    d = (\\sin\\delta_x \\cos\\delta_y,\\
         \\sin\\delta_y,\\
         \\cos\\delta_x \\cos\\delta_y)

so that ``|d| = 1`` and the thrust magnitude is preserved exactly (the force
is *rotated*, never rescaled).  Positive ``delta_x`` tilts the thrust vector
toward body ``+x`` (a right-handed rotation about body ``+y``); positive
``delta_y`` tilts it toward body ``+y``.  For small angles,
``d ≈ (delta_x, delta_y, 1 - (delta_x² + delta_y²)/2)``.
"""

from __future__ import annotations

import math


def thrust_direction(delta_x, delta_y):
    """Body-frame unit thrust direction for a pair of gimbal angles.

    Parameters
    ----------
    delta_x : float
        Gimbal-x deflection in radians; positive tilts the thrust vector
        toward body ``+x``.
    delta_y : float
        Gimbal-y deflection in radians; positive tilts the thrust vector
        toward body ``+y``.

    Returns
    -------
    tuple of float
        Unit direction ``(d_x, d_y, d_z)`` with ``d_x² + d_y² + d_z² = 1``.
    """
    delta_x = float(delta_x)
    delta_y = float(delta_y)
    if not math.isfinite(delta_x) or not math.isfinite(delta_y):
        raise ValueError("Gimbal angles must be finite numbers.")
    cos_x = math.cos(delta_x)
    sin_x = math.sin(delta_x)
    cos_y = math.cos(delta_y)
    sin_y = math.sin(delta_y)
    return (sin_x * cos_y, sin_y, cos_x * cos_y)


def gimbal_moment_body(dz, force):
    """Moment about the center of mass from thrust applied at a pivot.

    The pivot is displaced by ``dz`` meters along the body ``+z`` axis from
    the center of mass (``dz = z_pivot - z_cm``).  The moment is the
    cross product ``r × F`` with ``r = (0, 0, dz)``:

    .. math::

        M = (0, 0, dz) \\times (F_x, F_y, F_z)
          = (-dz \\cdot F_y,\\; dz \\cdot F_x,\\; 0)

    Parameters
    ----------
    dz : float
        Pivot-to-center-of-mass offset along body ``+z``, in meters.
    force : sequence of float
        Body-frame force ``(F_x, F_y, F_z)`` in newtons.

    Returns
    -------
    tuple of float
        Body-frame moment ``(M1, M2, M3)`` in N·m about the center of mass.
    """
    dz = float(dz)
    if not math.isfinite(dz):
        raise ValueError("Pivot offset dz must be a finite number.")
    try:
        force_x, force_y, force_z = force
    except (TypeError, ValueError) as error:
        raise ValueError("force must be a length-3 sequence.") from error
    force_x = float(force_x)
    force_y = float(force_y)
    force_z = float(force_z)
    if not (
        math.isfinite(force_x) and math.isfinite(force_y) and math.isfinite(force_z)
    ):
        raise ValueError("force components must be finite numbers.")
    return (-dz * force_y, dz * force_x, 0.0)
