import numpy as np
import pytest
from rocketpy import Rocket
from rocketpy.motors.engine_model import EngineModel
from rocketpy.motors.throttle_profile import ThrottleProfile
from rocketpy.motors.throttleable_motor import ThrottleableMotor


def make_setup():
    engine = EngineModel(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.0,
        shutdown_delay_s=0.0,
    )
    motor = ThrottleableMotor(
        engine=engine,
        dry_mass=10.0,
        dry_inertia=(0.3, 0.3, 0.1, 0.01, -0.02, 0.005),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.6, 0.5, 0.2, 0.02, 0.01, -0.01),
    )
    rocket = Rocket(
        radius=0.06,
        mass=20.0,
        inertia=(2.0, 2.0, 0.3),
        power_off_drag=0.6,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (2.0, False, 0.0), (3.0, True, 0.5)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    return engine, motor, rocket, profile


def expected_values(t, profile):
    dry_mass = 30.0
    prop_cm = 0.8
    prop_residual = 0.5
    prop_total = prop_residual + profile.propellant_mass_at(t)
    total = dry_mass + prop_total
    dry_cdm = (20.0 * 0.5 + 10.0 * 0.2) / dry_mass
    cm = (20.0 * 0.5 + 10.0 * 0.2 + prop_cm * prop_total) / total
    com_to_cdm = -((prop_cm - dry_cdm) * 1.0) * prop_total / total
    dry_i = np.array([2.2 + 0.7, 2.2 + 0.7, 0.4, 0.01, -0.02, 0.005])
    scale = prop_total / 5.0
    prop_i = np.array([0.6, 0.5, 0.2, 0.02, 0.01, -0.01]) * scale
    shift = prop_total * (prop_cm - dry_cdm) ** 2
    inertia = dry_i + prop_i
    inertia[0] += shift
    inertia[1] += shift
    return dry_mass, prop_total, total, cm, com_to_cdm, inertia, dry_cdm, prop_i


def test_rocket_live_total_mass_and_center_of_mass_match_hand_calculation():
    _, motor, rocket, profile = make_setup()
    assert rocket.is_throttleable
    for t in [0.0, 0.5, 1.5, 2.5, 3.5]:
        _, prop_total, total, cm, com_to_cdm, *_ = expected_values(t, profile)
        assert rocket.propellant_mass_at(t, profile) == pytest.approx(prop_total)
        assert rocket.total_mass_at(t, profile) == pytest.approx(total)
        assert rocket.center_of_mass_at(t, profile) == pytest.approx(cm)
        assert rocket.com_to_cdm_at(t, profile) == pytest.approx(com_to_cdm)
    # Initial queries without a profile use loaded propellant.
    assert rocket.total_mass_at(0.0) == pytest.approx(35.0)
    assert rocket.propellant_mass_at(0.0) == pytest.approx(5.0)
    assert rocket.com_to_cdm_at(0.0) == pytest.approx(-0.4 * 5.0 / 35.0)
    with pytest.raises(ValueError, match="required"):
        rocket.total_mass_at(0.1)
    assert rocket.structural_mass_ratio == pytest.approx(30.0 / 35.0)


def test_rocket_live_inertia_tensors_and_derivatives_match_hand_calculation():
    _, _, rocket, profile = make_setup()
    for t in [0.0, 0.5, 1.5, 2.5, 3.5]:
        _, _, total, _, _, inertia, dry_cdm, prop_i = expected_values(t, profile)
        matrix = np.array(rocket.get_inertia_tensor_at_time(t, profile))
        expected = np.array(
            [
                [inertia[0], inertia[3], inertia[4]],
                [inertia[3], inertia[1], inertia[5]],
                [inertia[4], inertia[5], inertia[2]],
            ]
        )
        assert np.allclose(matrix, expected)

        flow = profile.mass_flow_at(t)
        derivative = np.array(rocket.get_inertia_tensor_derivative_at_time(t, profile))
        dprop = np.array([0.6, 0.5, 0.2, 0.02, 0.01, -0.01]) * (-flow / 5.0)
        shift_dot = -flow * (0.8 - dry_cdm) ** 2
        dext = dprop
        dext[0] += shift_dot
        dext[1] += shift_dot
        expected_d = np.array(
            [
                [dext[0], dext[3], dext[4]],
                [dext[3], dext[1], dext[5]],
                [dext[4], dext[5], dext[2]],
            ]
        )
        assert np.allclose(derivative, expected_d)
        assert np.allclose(matrix, np.asarray(matrix).T)

        # Total mass first derivative is negative of propellant flow.
        assert rocket.total_mass_flow_rate_at(t, profile) == pytest.approx(-flow)
        assert rocket.total_mass_second_derivative_at(t, profile) == 0.0


def test_rocket_live_com_derivatives_match_finite_differences_and_analytic():
    _, _, rocket, profile = make_setup()
    for t in [0.5, 1.5, 3.5]:
        h = 1e-4
        fd_dot = (
            rocket.com_to_cdm_at(t + h, profile) - rocket.com_to_cdm_at(t - h, profile)
        ) / (2 * h)
        fd_ddot = (
            rocket.com_to_cdm_at(t + h, profile)
            - 2 * rocket.com_to_cdm_at(t, profile)
            + rocket.com_to_cdm_at(t - h, profile)
        ) / h**2
        assert rocket.com_to_cdm_dot_at(t, profile) == pytest.approx(
            fd_dot, rel=1e-5, abs=1e-7
        )
        assert rocket.com_to_cdm_ddot_at(t, profile) == pytest.approx(
            fd_ddot, rel=1e-4, abs=1e-6
        )
        _, _, total, _, _, _, _, _ = expected_values(t, profile)
        flow = profile.mass_flow_at(t)
        assert rocket.com_to_cdm_dot_at(t, profile) == pytest.approx(
            0.4 * 30.0 * flow / total**2
        )
        assert rocket.com_to_cdm_ddot_at(t, profile) == pytest.approx(
            2.0 * 0.4 * 30.0 * flow**2 / total**3
        )


def test_rocket_live_inertia_derivative_matches_finite_differences():
    _, _, rocket, profile = make_setup()
    for t in [0.5, 1.5, 3.5]:
        h = 1e-5
        fd = (
            np.array(rocket.get_inertia_tensor_at_time(t + h, profile))
            - np.array(rocket.get_inertia_tensor_at_time(t - h, profile))
        ) / (2 * h)
        analytic = np.array(rocket.get_inertia_tensor_derivative_at_time(t, profile))
        assert np.allclose(analytic, fd, rtol=1e-6, atol=1e-9)


def test_rocket_live_rejects_wrong_profile_and_nose_to_tail_sign():
    engine, motor, rocket, profile = make_setup()
    other_engine = EngineModel(
        throttle_points=[0.2, 1.0],
        vacuum_thrust=[200.0, 1000.0],
        mass_flow_rate=[0.1, 0.5],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
    )
    other_profile = ThrottleProfile.from_commands(
        [], other_engine, usable_propellant=1.0
    )
    with pytest.raises(ValueError, match="different EngineModel"):
        rocket.total_mass_at(0.5, other_profile)

    engine2 = EngineModel(
        throttle_points=[0.2, 1.0],
        vacuum_thrust=[200.0, 1000.0],
        mass_flow_rate=[0.1, 0.5],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
    )
    motor2 = ThrottleableMotor(
        engine=engine2,
        dry_mass=10.0,
        dry_inertia=(0.3, 0.3, 0.1),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.6, 0.5, 0.2),
    )
    rocket2 = Rocket(
        radius=0.06,
        mass=20.0,
        inertia=(2.0, 2.0, 0.3),
        power_off_drag=0.6,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket2.add_motor(motor2, position=0.0)
    profile2 = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.0, False, 0.0)], engine2, usable_propellant=4.5
    )
    assert rocket2.center_of_mass_at(0.0, profile2) == pytest.approx(
        rocket.center_of_mass_at(0.0, profile)
    )
    # The mirrored orientation flips the coordinate sign of the offset.
    rocket2.coordinate_system_orientation = "nose_to_tail"
    rocket2._csys = -1
    rocket2.center_of_propellant_position = (
        motor2.propellant_center_of_mass_position * -1.0
    )
    rocket2.motor_center_of_dry_mass_position = (
        motor2.center_of_dry_mass_position * -1.0
    )
    rocket2.evaluate_center_of_dry_mass()
    expected_q = (
        rocket2.center_of_propellant_position - rocket2.center_of_dry_mass_position
    ) * rocket2._csys
    expected = -expected_q * 5.0 / 35.0
    assert rocket2.com_to_cdm_at(0.0, profile2) == pytest.approx(expected)


def test_legacy_rocket_path_is_unchanged(generic_motor):
    rocket = Rocket(
        radius=0.075,
        mass=20.0,
        inertia=(2.0, 2.0, 0.3),
        power_off_drag=0.6,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
    )
    rocket.add_motor(generic_motor, position=0.0)
    assert not rocket.is_throttleable
    assert rocket.total_mass_at(1.0) == rocket.total_mass.get_value_opt(1.0)
    assert rocket.propellant_mass_at(
        1.0
    ) == generic_motor.propellant_mass.get_value_opt(1.0)
    assert rocket.center_of_mass_at(1.0) == rocket.center_of_mass.get_value_opt(1.0)
    assert rocket.com_to_cdm_at(1.0) == rocket.com_to_cdm_function.get_value_opt(1.0)
    assert rocket.com_to_cdm_dot_at(1.0) == pytest.approx(
        rocket.com_to_cdm_function.differentiate_complex_step(1.0)
    )
    assert np.array_equal(
        np.array(rocket.get_inertia_tensor_at_time(1.0)),
        np.array(
            [
                [
                    rocket.I_11.get_value_opt(1.0),
                    rocket.I_12.get_value_opt(1.0),
                    rocket.I_13.get_value_opt(1.0),
                ],
                [
                    rocket.I_12.get_value_opt(1.0),
                    rocket.I_22.get_value_opt(1.0),
                    rocket.I_23.get_value_opt(1.0),
                ],
                [
                    rocket.I_13.get_value_opt(1.0),
                    rocket.I_23.get_value_opt(1.0),
                    rocket.I_33.get_value_opt(1.0),
                ],
            ]
        ),
    )
