import math

import numpy as np
import pytest

from rocketpy.motors.engine_model import EngineModel
from rocketpy.motors.throttle_profile import ThrottleProfile
from rocketpy.motors.throttleable_motor import ThrottleableMotor


def make_engine(**overrides):
    params = dict(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.1,
        shutdown_delay_s=0.05,
        name="UnitEngine",
    )
    params.update(overrides)
    return EngineModel(**params)


def make_motor(**overrides):
    params = dict(
        engine=make_engine(),
        dry_mass=10.0,
        dry_inertia=(0.3, 0.3, 0.1, 0.01, -0.02, 0.005),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.6, 0.5, 0.2, 0.02, 0.01, -0.01),
        name="UnitMotor",
    )
    params.update(overrides)
    return ThrottleableMotor(**params)


def test_motor_basic_properties_and_usable_propellant():
    motor = make_motor()
    assert motor.dry_mass == 10.0
    assert motor.propellant_initial_mass == 5.0
    assert motor.propellant_residual_mass == 0.5
    assert motor.usable_propellant == pytest.approx(4.5)
    assert motor.mass == pytest.approx(15.0)
    assert motor.nozzle_area == pytest.approx(math.pi * 0.03**2)
    assert motor.coordinate_system_orientation == "nozzle_to_combustion_chamber"
    assert motor._csys == 1
    assert "ThrottleableMotor" in repr(motor)


def test_motor_usable_propellant_constructor_and_orientation():
    motor = make_motor(
        propellant_initial_mass=None,
        usable_propellant=4.5,
        coordinate_system_orientation="combustion_chamber_to_nozzle",
    )
    assert motor.propellant_initial_mass == pytest.approx(5.0)
    assert motor.usable_propellant == pytest.approx(4.5)
    assert motor._csys == -1

    with pytest.raises(ValueError, match="must equal"):
        make_motor(usable_propellant=4.0)


@pytest.mark.parametrize(
    "overrides,error",
    [
        ({"engine": object()}, TypeError),
        ({"dry_mass": -1.0}, ValueError),
        ({"dry_inertia": (1.0, 2.0)}, ValueError),
        ({"nozzle_radius": 0.0}, ValueError),
        ({"propellant_residual_mass": -0.1}, ValueError),
        ({"propellant_residual_mass": 6.0}, ValueError),
        ({"propellant_initial_mass": None}, ValueError),
        ({"propellant_center_of_mass_position": float("nan")}, ValueError),
        ({"coordinate_system_orientation": "sideways"}, ValueError),
        ({"propellant_inertia": (1.0, 2.0, 3.0, 4.0)}, ValueError),
    ],
)
def test_motor_validation_errors(overrides, error):
    with pytest.raises(error):
        make_motor(**overrides)


def test_motor_center_of_mass_and_inertia_at_fill_levels():
    motor = make_motor()
    dry_cm = 0.2
    dry_i = np.array([0.3, 0.3, 0.1, 0.01, -0.02, 0.005])
    prop_cm = 0.8
    prop_i0 = np.array([0.6, 0.5, 0.2, 0.02, 0.01, -0.01])
    for fill in [5.0, 3.2, 0.5]:
        scale = fill / 5.0
        total = 10.0 + fill
        cm = (10.0 * dry_cm + fill * prop_cm) / total
        assert motor.total_mass_for_propellant_mass(fill) == pytest.approx(total)
        assert motor.center_of_mass_for_propellant_mass(fill) == pytest.approx(cm)
        prop_i = np.array([*motor.propellant_inertia_for_mass(fill)])
        assert np.allclose(prop_i, prop_i0 * scale)

        expected = prop_i.copy()
        expected[0] += 10.0 * (dry_cm - cm) ** 2 + fill * (prop_cm - cm) ** 2
        expected[1] += 10.0 * (dry_cm - cm) ** 2 + fill * (prop_cm - cm) ** 2
        # Axial inertia is unchanged by translation along the symmetry axis.
        expected[2] += 0.0
        expected += dry_i
        actual = np.array([*motor.inertia_about_motor_cm_for_propellant_mass(fill)])
        assert np.allclose(actual, expected)


def test_motor_inertia_derivative_matches_finite_difference():
    motor = make_motor()
    mass = 3.7
    flow = 0.25
    derivative = np.array([*motor.propellant_inertia_derivative_for_mass_flow(flow)])
    step = 1e-6
    plus = np.array([*motor.propellant_inertia_for_mass(mass - flow * step)])
    minus = np.array([*motor.propellant_inertia_for_mass(mass + flow * step)])
    finite_difference = (plus - minus) / (2 * step)
    assert np.allclose(derivative, finite_difference, rtol=1e-8, atol=1e-10)


def test_motor_profile_queries_and_validation():
    engine = make_engine()
    motor = make_motor(engine=engine)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.0, False, 0.0), (1.5, True, 0.5)],
        engine,
        usable_propellant=2.0,
    )
    # 0.1..1.0 at 0.5 kg/s = 0.45 kg; 1.55..1.5? Second burn starts 1.55.
    assert motor.on_at(0.05, profile) is False
    assert motor.on_at(0.1, profile) is True
    assert motor.throttle_at(0.5, profile) == 1.0
    assert motor.mass_flow_at(0.5, profile) == pytest.approx(0.5)
    assert motor.thrust_at(0.5, 100000.0, profile) == pytest.approx(800.0)
    assert motor.engine_thrust_at(0.5, 100000.0, profile) == pytest.approx(800.0)
    assert motor.usable_propellant_at(0.5, profile) == pytest.approx(2.0 - 0.2)
    assert motor.propellant_mass_at(0.5, profile) == pytest.approx(0.5 + 1.8)
    assert motor.on_at(1.05, profile) is False
    assert motor.thrust_at(1.05, 0.0, profile) == 0.0
    assert motor.total_mass_for_propellant_mass(
        motor.propellant_mass_at(0.5, profile)
    ) == pytest.approx(10.0 + 2.3)

    with pytest.raises(ValueError, match="required"):
        motor.on_at(1.0, None)
    other_engine = make_engine(name="Other")
    with pytest.raises(ValueError, match="different EngineModel"):
        motor.on_at(1.0, ThrottleProfile.from_commands([], other_engine, 1.0))


def test_motor_propellant_mass_clamping_and_invalid():
    motor = make_motor()
    # Mass below residual is clamped to residual, not extrapolated.
    residual = 0.5
    dry_cm, prop_cm = 0.2, 0.8
    expected_cm = (10.0 * dry_cm + residual * prop_cm) / (10.0 + residual)
    assert motor.center_of_mass_for_propellant_mass(0.0) == pytest.approx(expected_cm)
    shift = 10.0 * (dry_cm - expected_cm) ** 2 + residual * (prop_cm - expected_cm) ** 2
    assert motor.inertia_about_motor_cm_for_propellant_mass(0.0) == pytest.approx(
        (
            0.3 + 0.6 * residual / 5.0 + shift,
            0.3 + 0.5 * residual / 5.0 + shift,
            0.1 + 0.2 * residual / 5.0,
            0.01 + 0.02 * residual / 5.0,
            -0.02 + 0.01 * residual / 5.0,
            0.005 - 0.01 * residual / 5.0,
        )
    )
    assert motor.total_mass_for_propellant_mass(0.0) == pytest.approx(10.5)
    with pytest.raises(ValueError):
        motor.center_of_mass_for_propellant_mass(float("nan"))
    with pytest.raises(ValueError):
        motor.total_mass_for_propellant_mass(5.1)
