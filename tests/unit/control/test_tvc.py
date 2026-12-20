"""Unit tests for the WP4 thrust-vector-control geometry helpers."""

import math

import numpy as np
import pytest

from rocketpy.control import gimbal_moment_body, thrust_direction


def test_centered_gimbal_is_axial():
    assert thrust_direction(0.0, 0.0) == (0.0, 0.0, 1.0)


@pytest.mark.parametrize("delta_x", [-0.4, -0.1, 0.0, 0.1, 0.4])
@pytest.mark.parametrize("delta_y", [-0.3, -0.05, 0.0, 0.05, 0.3])
def test_direction_is_unit_length(delta_x, delta_y):
    direction = thrust_direction(delta_x, delta_y)
    norm = math.sqrt(sum(component**2 for component in direction))
    assert norm == pytest.approx(1.0, abs=1e-12)


def test_sign_convention():
    # Positive delta_x tilts the thrust toward body +x (with delta_y = 0).
    direction = thrust_direction(0.2, 0.0)
    assert direction[0] == pytest.approx(math.sin(0.2))
    assert direction[1] == pytest.approx(0.0, abs=1e-15)
    assert direction[2] == pytest.approx(math.cos(0.2))
    # Positive delta_y tilts the thrust toward body +y (with delta_x = 0).
    direction = thrust_direction(0.0, 0.15)
    assert direction[0] == pytest.approx(0.0, abs=1e-15)
    assert direction[1] == pytest.approx(math.sin(0.15))
    assert direction[2] == pytest.approx(math.cos(0.15))
    # Both deflected: exact composition, magnitude preserved.
    direction = thrust_direction(0.1, -0.05)
    assert direction[0] == pytest.approx(math.sin(0.1) * math.cos(-0.05))
    assert direction[1] == pytest.approx(math.sin(-0.05))
    assert direction[2] == pytest.approx(math.cos(0.1) * math.cos(-0.05))


def test_small_angle_linearization():
    # Small angles keep the O(delta^3) truncation error well under 2e-5.
    for delta_x, delta_y in ((0.02, -0.01), (-0.01, 0.03), (0.0, 0.0)):
        direction = thrust_direction(delta_x, delta_y)
        expected = (
            delta_x,
            delta_y,
            1.0 - 0.5 * (delta_x**2 + delta_y**2),
        )
        assert direction[0] == pytest.approx(expected[0], abs=2e-5)
        assert direction[1] == pytest.approx(expected[1], abs=2e-5)
        assert direction[2] == pytest.approx(expected[2], abs=2e-5)


def test_gimbal_moment_matches_independent_cross_product():
    for dz in (-0.5, -0.1, 0.0, 0.25, 1.0):
        for force in ((10.0, 20.0, 30.0), (0.0, -5.0, 100.0), (-2.0, 3.0, 0.0)):
            moment = gimbal_moment_body(dz, force)
            reference = np.cross([0.0, 0.0, dz], list(force))
            assert moment[0] == pytest.approx(reference[0], abs=1e-12)
            assert moment[1] == pytest.approx(reference[1], abs=1e-12)
            assert moment[2] == pytest.approx(reference[2], abs=1e-12)
            # The moment is always perpendicular to the body z axis offset.
            assert moment[2] == pytest.approx(0.0, abs=1e-15)


def test_gimbal_moment_sign_for_tail_pivot():
    # A tail pivot (dz < 0) with thrust tilted toward +x (F_x > 0) produces a
    # negative M2 moment; this is the convention pinned by the static test.
    moment = gimbal_moment_body(-0.3, (10.0, 0.0, 100.0))
    assert moment == pytest.approx((0.0, -3.0, 0.0))


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, "abc", None])
def test_thrust_direction_rejects_non_finite(bad):
    with pytest.raises((ValueError, TypeError)):
        thrust_direction(bad, 0.0)
    with pytest.raises((ValueError, TypeError)):
        thrust_direction(0.0, bad)


def test_thrust_direction_accepts_numeric_strings():
    # Consistent with the rest of the codebase, numeric strings convert.
    assert thrust_direction("0.1", 0.0) == pytest.approx(thrust_direction(0.1, 0.0))


def test_gimbal_moment_validates_inputs():
    with pytest.raises((ValueError, TypeError)):
        gimbal_moment_body(math.nan, (1.0, 2.0, 3.0))
    with pytest.raises((ValueError, TypeError)):
        gimbal_moment_body(0.1, (1.0, math.inf, 3.0))
    with pytest.raises(ValueError):
        gimbal_moment_body(0.1, (1.0, 2.0))
    with pytest.raises(ValueError):
        gimbal_moment_body(0.1, "abc")
