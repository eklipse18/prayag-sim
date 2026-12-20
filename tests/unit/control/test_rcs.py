"""Unit tests for the WP4 minimal RCS body-torque model."""

import math

import pytest

from rocketpy import RCS
from rocketpy.rocket import Rocket


def make_rocket():
    return Rocket(
        radius=0.06,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.5,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
    )


def test_scalar_limits_broadcast_to_three_axes():
    rcs = RCS(max_torque=2.5, deadband=0.1)
    assert rcs.max_torque == (2.5, 2.5, 2.5)
    assert rcs.deadband == (0.1, 0.1, 0.1)
    assert rcs.name == "RCS"


def test_tuple_config_is_preserved():
    rcs = RCS(max_torque=(1.0, 2.0, 3.0), deadband=(0.0, 0.5, 0.0))
    assert rcs.max_torque == (1.0, 2.0, 3.0)
    assert rcs.deadband == (0.0, 0.5, 0.0)


def test_apply_clips_each_axis():
    rcs = RCS(max_torque=(1.0, 2.0, 3.0))
    assert rcs.apply((0.5, -1.0, 2.5)) == (0.5, -1.0, 2.5)
    assert rcs.apply((5.0, -5.0, 5.0)) == (1.0, -2.0, 3.0)


def test_apply_deadband_zeroes_small_commands():
    rcs = RCS(max_torque=10.0, deadband=0.5)
    assert rcs.apply((0.4, -0.5, 0.0)) == (0.0, 0.0, 0.0)
    assert rcs.apply((0.6, 0.0, 0.5)) == pytest.approx((0.6, 0.0, 0.0))


def test_apply_clips_before_deadband():
    # Command beyond the limit is clipped first; a deadband wider than the
    # limit then zeroes the clipped value.
    rcs = RCS(max_torque=1.0, deadband=2.0)
    assert rcs.apply((10.0, -10.0, 0.5)) == (0.0, 0.0, 0.0)


def test_apply_rejects_bad_command():
    rcs = RCS(max_torque=1.0)
    with pytest.raises(ValueError):
        rcs.apply((1.0, 2.0))
    with pytest.raises(ValueError):
        rcs.apply((1.0, 2.0, 3.0, 4.0))
    with pytest.raises(ValueError):
        rcs.apply((1.0, math.nan, 3.0))
    with pytest.raises(ValueError):
        rcs.apply("abc")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_torque": 0.0},
        {"max_torque": -1.0},
        {"max_torque": (1.0, 0.0, 1.0)},
        {"max_torque": math.nan},
        {"max_torque": (1.0, math.inf, 1.0)},
        {"max_torque": "abc"},
        {"max_torque": (1.0, 2.0)},
        {"deadband": -0.1},
        {"deadband": (0.0, -0.5, 0.0)},
        {"deadband": math.nan},
    ],
)
def test_invalid_configuration_raises(kwargs):
    params = {"max_torque": 1.0}
    params.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        RCS(**params)


def test_add_rcs_stores_and_chains():
    rocket = make_rocket()
    assert rocket.rcs is None
    rcs = RCS(max_torque=5.0)
    assert rocket.add_rcs(rcs) is rocket
    assert rocket.rcs is rcs


def test_add_rcs_rejects_non_rcs():
    rocket = make_rocket()
    with pytest.raises(TypeError):
        rocket.add_rcs("nope")
    with pytest.raises(TypeError):
        rocket.add_rcs(None)
    assert rocket.rcs is None


def test_repr_mentions_limits():
    rcs = RCS(max_torque=(1.0, 2.0, 3.0), deadband=0.1, name="Hop RCS")
    text = repr(rcs)
    assert "Hop RCS" in text
    assert "1.0" in text
