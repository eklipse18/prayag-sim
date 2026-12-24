"""Unit tests for landing gear geometry and mass properties (WP5)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from rocketpy import EngineModel, LandingGear, Rocket, ThrottleableMotor
from rocketpy.mathutils.vector_matrix import Matrix, Vector


def make_engine():
    return EngineModel(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.0,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.0,
        shutdown_delay_s=0.0,
    )


def make_motor():
    return ThrottleableMotor(
        engine=make_engine(),
        dry_mass=8.0,
        dry_inertia=(0.1, 0.1, 0.05),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.4, 0.4, 0.1),
    )


def make_rocket(**overrides):
    params = dict(
        radius=0.06,
        mass=10.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.0,
        power_on_drag=0.0,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    params.update(overrides)
    return Rocket(**params)


def make_gear(**overrides):
    params = dict(
        n_legs=4,
        leg_length=0.7,
        foot_radius=0.4,
        mount_position=(0.0, 0.0, 0.2),
    )
    params.update(overrides)
    return LandingGear(**params)


def quaternion_rotate(quaternion, vector):
    """Reference body-to-inertial quaternion rotation for test comparison."""
    q = np.asarray(quaternion, dtype=float)
    q = q / np.linalg.norm(q)
    w, x, y, z = q
    v = np.asarray(vector, dtype=float)
    rotation = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )
    return rotation @ v


# ---------------------------------------------------------------------------
# Construction and validation
# ---------------------------------------------------------------------------


def test_generated_layout_properties_and_equispacing():
    gear = LandingGear(
        n_legs=4,
        leg_length=0.8,
        foot_radius=0.5,
        mount_position=(0.1, -0.2, 0.3),
    )
    assert gear.n_legs == 4
    assert gear.leg_length == pytest.approx(0.8)
    assert gear.foot_radius == pytest.approx(0.5)
    assert gear.mount_position == pytest.approx((0.1, -0.2, 0.3))
    feet = gear.leg_tip_positions_body
    assert feet.shape == (4, 3)
    assert np.allclose(feet[:, 2], 0.3 - 0.8)
    for angle, (x, y, z) in zip([0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi], feet):
        assert x == pytest.approx(0.1 + 0.5 * math.cos(angle))
        assert y == pytest.approx(-0.2 + 0.5 * math.sin(angle))
        assert z == pytest.approx(-0.5)
    assert np.allclose(np.mean(feet[:, :2], axis=0), [0.1, -0.2])
    assert gear.mass == 0.0
    assert gear.center_of_mass_position == pytest.approx((0.0, 0.0, 0.0))
    assert gear.inertia == pytest.approx((0.0, 0.0, 0.0, 0.0, 0.0, 0.0))


def test_explicit_leg_tip_positions_override_generator():
    points = [(0.5, 0.0, -0.4), (0.0, 0.5, -0.4), (-0.5, 0.0, -0.4)]
    gear = LandingGear(leg_tip_positions_body=points)
    assert gear.n_legs == 3
    assert np.allclose(gear.leg_tip_positions_body, points)
    # n_legs is optional but must match when supplied.
    gear_matching = LandingGear(n_legs=3, leg_tip_positions_body=points)
    assert gear_matching.n_legs == 3
    with pytest.raises(ValueError, match="n_legs must match"):
        LandingGear(n_legs=4, leg_tip_positions_body=points)


@pytest.mark.parametrize("n_legs", [0, 1, 2, -1])
def test_generator_requires_at_least_three_legs(n_legs):
    with pytest.raises(ValueError, match="at least 3 legs"):
        LandingGear(n_legs=n_legs, leg_length=0.5, foot_radius=0.3)


@pytest.mark.parametrize(
    "kwargs, error, match",
    [
        (dict(n_legs=3), ValueError, "leg_length is required"),
        (dict(leg_length=0.5, foot_radius=0.3), TypeError, "n_legs"),
        (dict(n_legs=3.0, leg_length=0.5, foot_radius=0.3), TypeError, "n_legs"),
        (dict(n_legs=True, leg_length=0.5, foot_radius=0.3), TypeError, "n_legs"),
        (dict(n_legs=3, leg_length=0.0, foot_radius=0.3), ValueError, "leg_length"),
        (dict(n_legs=3, leg_length=-0.5, foot_radius=0.3), ValueError, "leg_length"),
        (
            dict(n_legs=3, leg_length=float("inf"), foot_radius=0.3),
            ValueError,
            "leg_length",
        ),
        (dict(n_legs=3, leg_length=0.5, foot_radius=0.0), ValueError, "foot_radius"),
        (dict(n_legs=3, leg_length=0.5, foot_radius=-0.3), ValueError, "foot_radius"),
        (dict(n_legs=3, leg_length="0.5", foot_radius=0.3), TypeError, "leg_length"),
    ],
)
def test_generator_parameter_validation(kwargs, error, match):
    with pytest.raises(error, match=match):
        LandingGear(**kwargs)


@pytest.mark.parametrize(
    "points, error, match",
    [
        ([(0, 0, 0), (1, 0, 0)], ValueError, "n >= 3"),
        ([("a", 0, 0)] * 3, TypeError, "sequence of \\(x, y, z\\)"),
        ([(0, 0, 0), (1, 0, float("nan")), (0, 1, 0)], ValueError, "finite"),
        ([(0, 0, 0), (1, 0, 0), (2, 0, 0)], ValueError, "non-degenerate"),
        ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0)], ValueError, "non-degenerate"),
    ],
)
def test_explicit_positions_validation(points, error, match):
    with pytest.raises(error, match=match):
        LandingGear(leg_tip_positions_body=points)


def test_mount_position_validation():
    with pytest.raises(ValueError, match="exactly 3 components"):
        LandingGear(n_legs=3, leg_length=0.5, foot_radius=0.3, mount_position=(0, 0))
    with pytest.raises(TypeError, match="sequence of 3 numbers"):
        LandingGear(n_legs=3, leg_length=0.5, foot_radius=0.3, mount_position="abc")
    with pytest.raises(ValueError, match="finite"):
        LandingGear(
            n_legs=3,
            leg_length=0.5,
            foot_radius=0.3,
            mount_position=(0, float("inf"), 0),
        )


def test_leg_mass_center_and_inertia_defaults():
    points = [(0.4, 0.0, -0.3), (0.0, 0.4, -0.3), (-0.4, 0.0, -0.3), (0.0, -0.4, -0.3)]
    gear = LandingGear(leg_tip_positions_body=points, leg_mass=2.0)
    assert gear.mass == pytest.approx(2.0)
    assert gear.center_of_mass_position == pytest.approx((0.0, 0.0, -0.3))
    # Four equal point masses at radius 0.4 around the z axis.
    assert gear.inertia == pytest.approx((0.16, 0.16, 0.32, 0.0, 0.0, 0.0), abs=1e-12)


def test_leg_mass_properties_validation():
    points = [
        (0.4, 0.0, -0.3),
        (0.0, 0.4, -0.3),
        (-0.4, 0.0, -0.3),
        (0.0, -0.4, -0.3),
    ]
    with pytest.raises(TypeError, match="leg_mass"):
        LandingGear(leg_tip_positions_body=points, leg_mass="heavy")
    with pytest.raises(ValueError, match="leg_mass"):
        LandingGear(leg_tip_positions_body=points, leg_mass=-1.0)
    with pytest.raises(ValueError, match="symmetric about the body axis"):
        LandingGear(
            leg_tip_positions_body=points,
            leg_mass=1.0,
            leg_center_of_mass_position=(0.1, 0.0, -0.3),
        )
    with pytest.raises(ValueError, match="length-3 or length-6"):
        LandingGear(
            leg_tip_positions_body=points,
            leg_mass=1.0,
            leg_inertia=(1.0, 1.0),
        )
    with pytest.raises(ValueError, match="non-negative"):
        LandingGear(
            leg_tip_positions_body=points,
            leg_mass=1.0,
            leg_inertia=(-1.0, 1.0, 1.0),
        )


def test_explicit_diagonal_inertia_is_expanded_and_name_validated():
    points = [
        (0.4, 0.0, -0.3),
        (0.0, 0.4, -0.3),
        (-0.4, 0.0, -0.3),
        (0.0, -0.4, -0.3),
    ]
    gear = LandingGear(
        leg_tip_positions_body=points,
        leg_mass=1.0,
        leg_inertia=(0.1, 0.2, 0.3),
        name="Main Gear",
    )
    assert gear.inertia == pytest.approx((0.1, 0.2, 0.3, 0.0, 0.0, 0.0))
    assert gear.name == "Main Gear"
    with pytest.raises(ValueError, match="name"):
        LandingGear(leg_tip_positions_body=points, name="")


# ---------------------------------------------------------------------------
# Geometry and rotation
# ---------------------------------------------------------------------------


def test_foot_positions_relative_to_com_and_altitudes():
    gear = LandingGear(
        n_legs=4,
        leg_length=0.7,
        foot_radius=0.4,
        mount_position=(0.0, 0.0, 0.2),
    )
    relative = gear.foot_positions_relative_to_com(com_z_body=0.3)
    # Foot z = mount_z - leg_length = -0.5; relative to CoM it is -0.8.
    assert np.allclose(relative[:, 2], -0.5 - 0.3)
    altitudes = gear.foot_altitudes(
        [0.0, 5.0, 6.0], [1.0, 0.0, 0.0, 0.0], com_z_body=0.3
    )
    assert np.allclose(altitudes, 6.0 - 0.8)
    assert gear.lowest_point_altitude(
        [0.0, 5.0, 6.0], [1.0, 0.0, 0.0, 0.0], com_z_body=0.3
    ) == pytest.approx(5.2)
    with pytest.raises(ValueError, match="com_z_body"):
        gear.foot_positions_relative_to_com(float("nan"))
    with pytest.raises(ValueError, match="z at index 2"):
        gear.foot_altitudes([0.0, 0.0], [1.0, 0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="non-zero"):
        gear.foot_altitudes([0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0])


def test_foot_altitudes_quaternion_rotation_matches_reference():
    points = [
        (0.4, 0.1, -0.5),
        (-0.2, 0.5, -0.5),
        (-0.3, -0.3, -0.5),
        (0.1, -0.4, -0.5),
    ]
    gear = LandingGear(leg_tip_positions_body=points)
    com_z = 0.25
    state = [10.0, 20.0, 100.0, 0.0, 0.0, 0.0]
    for quaternion in [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.5, 0.5, 0.5, 0.5],
        [0.8, -0.3, 0.4, 0.2],
    ]:
        expected = np.array(
            [
                100.0
                + quaternion_rotate(
                    quaternion,
                    [x, y, z - com_z],
                )[2]
                for x, y, z in points
            ]
        )
        actual = gear.foot_altitudes(state, quaternion, com_z_body=com_z)
        assert np.allclose(actual, expected, atol=1e-12)
        assert gear.lowest_point_altitude(
            state, quaternion, com_z_body=com_z
        ) == pytest.approx(float(expected.min()))
        # Matrix input and quaternion input must agree.
        matrix = Matrix.transformation(quaternion)
        assert np.allclose(
            gear.foot_altitudes(state, matrix, com_z_body=com_z),
            actual,
            atol=1e-12,
        )


def test_foot_altitude_of_tilted_equilateral_gear_matches_hand_calculation():
    # Legs at angles 0, 120, 240 degrees with feet at z = -0.6.  A 10 degree
    # pitch about body y tilts the +x leg upward and raises the x=-0.5 leg
    # downward relative to the centre of mass.
    radius = 0.5
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    points = [(radius * math.cos(a), radius * math.sin(a), -0.6) for a in angles]
    gear = LandingGear(leg_tip_positions_body=points)
    theta = math.radians(10.0)
    quaternion = [math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0]
    altitudes = gear.foot_altitudes([0.0, 0.0, 5.0], quaternion)
    # Rotation about +y maps body x to (cos, 0, -sin): z' = -x sin + z cos.
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)
    expected = np.array(
        [
            5.0 - 0.6 * cos_t - radius * sin_t,
            5.0 - 0.6 * cos_t + 0.5 * radius * sin_t,
            5.0 - 0.6 * cos_t + 0.5 * radius * sin_t,
        ]
    )
    assert np.allclose(altitudes, expected, atol=1e-12)
    assert int(np.argmin(altitudes)) == 0


# ---------------------------------------------------------------------------
# User-frame conversion and Rocket.add_landing_gear
# ---------------------------------------------------------------------------


def test_mass_properties_in_user_frame_conversion():
    points = [(0.4, 0.0, -0.3), (0.0, 0.4, -0.3), (-0.4, 0.0, -0.3), (0.0, -0.4, -0.3)]
    gear = LandingGear(
        leg_tip_positions_body=points,
        leg_mass=2.0,
        leg_center_of_mass_position=(0.0, 0.0, -0.3),
        leg_inertia=(0.1, 0.12, 0.2, 0.01, 0.02, -0.03),
    )
    mass, center, inertia = gear.mass_properties_in_user_frame(1)
    assert mass == 2.0
    assert center == pytest.approx((0.0, 0.0, -0.3))
    assert inertia == pytest.approx((0.1, 0.12, 0.2, 0.01, 0.02, -0.03))
    mass, center, inertia = gear.mass_properties_in_user_frame(-1)
    assert mass == 2.0
    assert center == pytest.approx((0.0, 0.0, 0.3))
    assert inertia == pytest.approx((0.1, 0.12, 0.2, -0.01, 0.02, 0.03))
    with pytest.raises(ValueError, match="csys"):
        gear.mass_properties_in_user_frame(0)


@pytest.mark.parametrize(
    "orientation, csys", [("tail_to_nose", 1), ("nose_to_tail", -1)]
)
def test_add_landing_gear_composes_dry_mass_com_and_inertia(orientation, csys):
    rocket = make_rocket(coordinate_system_orientation=orientation)
    rocket.add_motor(make_motor(), position=0.0)
    points = [(0.4, 0.0, -0.3), (0.0, 0.4, -0.3), (-0.4, 0.0, -0.3), (0.0, -0.4, -0.3)]
    gear = LandingGear(
        leg_tip_positions_body=points,
        leg_mass=2.0,
        leg_center_of_mass_position=(0.0, 0.0, -0.3),
    )

    # Rocket body and gear positions are given in the rocket user frame.
    # Motor positions are converted from motor to rocket user frame by csys.
    body_mass = 10.0
    body_center = 0.5
    motor_mass = 8.0
    motor_center = 0.2 * csys
    gear_center_user = -0.3 * csys
    new_body_center = (body_mass * body_center + 2.0 * gear_center_user) / 12.0
    gear_inertia = (0.16, 0.16, 0.32, 0.0, 0.0, 0.0)
    body_i11 = 1.0 + body_mass * (body_center - new_body_center) ** 2
    gear_dz = gear_center_user - new_body_center
    gear_i11 = gear_inertia[0] + 2.0 * gear_dz**2
    i11_without = body_i11 + gear_i11
    i33_without = 0.2 + gear_inertia[2]
    dry_center = (12.0 * new_body_center + motor_mass * motor_center) / 20.0
    expected_dry_i11 = (
        i11_without
        + 12.0 * (new_body_center - dry_center) ** 2
        + 0.1
        + motor_mass * (motor_center - dry_center) ** 2
    )
    expected_dry_i33 = i33_without + 0.05

    result = rocket.add_landing_gear(gear)
    assert result is rocket
    assert rocket.landing_gear is gear
    assert rocket.mass == pytest.approx(12.0)
    assert rocket.center_of_mass_without_motor == pytest.approx(new_body_center)
    assert rocket.I_11_without_motor == pytest.approx(i11_without)
    assert rocket.I_33_without_motor == pytest.approx(i33_without)
    assert rocket.dry_mass == pytest.approx(20.0)
    assert rocket.center_of_dry_mass_position == pytest.approx(dry_center)
    assert rocket.dry_I_11 == pytest.approx(expected_dry_i11)
    assert rocket.dry_I_22 == pytest.approx(expected_dry_i11)
    assert rocket.dry_I_33 == pytest.approx(expected_dry_i33)
    assert rocket.dry_I_12 == pytest.approx(0.0)
    assert rocket.dry_I_13 == pytest.approx(0.0)
    assert rocket.dry_I_23 == pytest.approx(0.0)
    assert rocket.structural_mass_ratio == pytest.approx(20.0 / 25.0)
    # Throttleable motor live properties remain usable after the update.
    from rocketpy import ThrottleProfile

    profile = ThrottleProfile(rocket.motor.engine, [], rocket.motor.usable_propellant)
    assert rocket.total_mass_at(0.0, profile) == pytest.approx(25.0)
    assert rocket.center_of_mass_at(0.0, profile) == pytest.approx(
        (12.0 * new_body_center + 8.0 * motor_center + 5.0 * 0.8 * csys) / 25.0
    )


def test_add_landing_gear_order_independence_and_errors():
    points = [(0.4, 0.0, -0.3), (0.0, 0.4, -0.3), (-0.4, 0.0, -0.3)]
    gear = LandingGear(
        leg_tip_positions_body=points,
        leg_mass=1.5,
        leg_center_of_mass_position=(0.0, 0.0, -0.3),
        leg_inertia=(0.05, 0.06, 0.08),
    )
    for orientation in ("tail_to_nose", "nose_to_tail"):
        before = make_rocket(coordinate_system_orientation=orientation)
        before.add_landing_gear(gear)
        before.add_motor(make_motor(), position=0.0)
        after = make_rocket(coordinate_system_orientation=orientation)
        after.add_motor(make_motor(), position=0.0)
        after.add_landing_gear(gear)
        for attribute in (
            "mass",
            "center_of_mass_without_motor",
            "dry_mass",
            "center_of_dry_mass_position",
            "dry_I_11",
            "dry_I_22",
            "dry_I_33",
            "dry_I_12",
            "dry_I_13",
            "dry_I_23",
            "I_11_without_motor",
            "I_22_without_motor",
            "I_33_without_motor",
            "I_12_without_motor",
            "I_13_without_motor",
            "I_23_without_motor",
        ):
            assert getattr(before, attribute) == pytest.approx(
                getattr(after, attribute), abs=1e-12
            ), (orientation, attribute)
        from rocketpy import ThrottleProfile

        profile_before = ThrottleProfile(
            before.motor.engine, [], before.motor.usable_propellant
        )
        profile_after = ThrottleProfile(
            after.motor.engine, [], after.motor.usable_propellant
        )
        assert np.allclose(
            before.get_inertia_tensor_at_time(0.0, profile_before),
            after.get_inertia_tensor_at_time(0.0, profile_after),
            atol=1e-12,
        )

    rocket = make_rocket()
    rocket.add_motor(make_motor(), position=0.0)
    with pytest.raises(TypeError, match="LandingGear"):
        rocket.add_landing_gear("not gear")
    rocket.add_landing_gear(gear)
    with pytest.raises(ValueError, match="already has a LandingGear"):
        rocket.add_landing_gear(gear)


def test_zero_mass_gear_does_not_change_mass_properties():
    rocket = make_rocket()
    rocket.add_motor(make_motor(), position=0.0)
    before = (
        rocket.dry_mass,
        rocket.center_of_dry_mass_position,
        rocket.dry_I_11,
        rocket.dry_I_33,
    )
    rocket.add_landing_gear(make_gear())
    after = (
        rocket.dry_mass,
        rocket.center_of_dry_mass_position,
        rocket.dry_I_11,
        rocket.dry_I_33,
    )
    assert before == pytest.approx(after)
    assert rocket.landing_gear is not None


def test_gear_repr_contains_summary_values():
    gear = make_gear(leg_mass=1.25, name="Hop Gear")
    text = repr(gear)
    assert "Hop Gear" in text
    assert "n_legs=4" in text
    assert "1.250" in text


def test_foot_positions_do_not_alias_internal_array():
    points = np.array([[0.4, 0.0, -0.3], [0.0, 0.4, -0.3], [-0.4, 0.0, -0.3]])
    gear = LandingGear(leg_tip_positions_body=points)
    points[0, 0] = 99.0
    assert gear.leg_tip_positions_body[0, 0] == pytest.approx(0.4)
    relative = gear.foot_positions_relative_to_com(0.1)
    relative[0, 0] = 99.0
    assert gear.leg_tip_positions_body[0, 0] == pytest.approx(0.4)


def test_vector_matrix_import_is_used_for_rotation_matrix_type():
    # Guard against accidental removal of the RocketPy Matrix import used by
    # the public geometry API.
    assert Matrix.transformation([1.0, 0.0, 0.0, 0.0]) @ Vector(
        [1.0, 2.0, 3.0]
    ) == Vector([1.0, 2.0, 3.0])
