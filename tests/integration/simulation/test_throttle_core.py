import math

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from rocketpy import (
    EngineModel,
    Environment,
    Flight,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
    check_throttle_feasibility,
    feasibility_from_config,
)
from rocketpy.tools import parallel_axis_theorem_from_com

ENGINE_DIR = "data/engines"


def make_engine(**overrides):
    params = dict(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.0,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.0,
        shutdown_delay_s=0.0,
    )
    params.update(overrides)
    return EngineModel(**params)


def make_motor(engine=None, **overrides):
    params = dict(
        engine=engine or make_engine(),
        dry_mass=8.0,
        dry_inertia=(0.2, 0.2, 0.08),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.4, 0.4, 0.1),
    )
    params.update(overrides)
    return ThrottleableMotor(**params)


def make_rocket(motor, **overrides):
    params = dict(
        radius=0.06,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.5,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    params.update(overrides)
    rocket = Rocket(**params)
    rocket.add_motor(motor, position=0.0)
    return rocket


def make_env():
    return Environment(
        latitude=0.0,
        longitude=0.0,
        elevation=0.0,
        date=(2024, 1, 1, 12),
    )


def make_flight(profile, rocket, **overrides):
    params = dict(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        throttle_profile=profile,
    )
    params.update(overrides)
    return Flight(**params)


def integrate_reference(rocket, profile, t_final, mode="3dof", rtol=1e-10, atol=1e-12):
    """Independent vertical point-mass reference using profile + gravity."""
    env = make_env()
    motor = rocket.motor
    initial_mass = rocket.mass + motor.dry_mass + motor.propellant_initial_mass
    crossings = [0.0, t_final]
    crossings += [b for b in profile.boundaries if 0.0 < b < t_final]
    crossings = sorted(set(crossings))

    def rhs(t, state):
        z, vz = state
        mass = initial_mass - profile.propellant_used_at(t)
        pressure = env.pressure.get_value_opt(z)
        thrust = (
            profile.thrust_at(t, pressure)
            if mode == "3dof"
            else profile.thrust_at(t, pressure)
        )
        gravity = env.gravity.get_value_opt(z)
        return [vz, thrust / mass - gravity]

    state = [0.0, 0.0]
    on_rail = True
    for start, end in zip(crossings[:-1], crossings[1:]):
        if end <= start:
            continue
        if on_rail:
            # The launch rail holds the vehicle at rest until the net force
            # along the rail becomes positive.
            if rhs(start, state)[1] <= 0.0:
                continue
            on_rail = False
        solution = solve_ivp(
            rhs,
            (start, end),
            state,
            method="DOP853",
            rtol=rtol,
            atol=atol,
            max_step=max((end - start) / 50.0, 1e-4),
        )
        assert solution.success
        state = list(solution.y[:, -1])
    return state


def test_constant_throttle_3dof_matches_independent_vertical_reference():
    engine = make_engine()
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.5, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = make_flight(
        profile,
        rocket,
        max_time=2.5,
        rtol=1e-9,
        atol=1e-11,
    )
    ref_z, ref_vz = integrate_reference(rocket, profile, 2.5)
    assert flight.z(flight.t_final) == pytest.approx(ref_z, abs=2e-3, rel=1e-7)
    assert flight.vz(flight.t_final) == pytest.approx(ref_vz, abs=2e-3, rel=1e-7)
    assert np.all(np.isfinite(flight.solution))
    # A tighter solve reproduces the same trajectory.
    tight = make_flight(
        profile,
        rocket,
        max_time=2.5,
        rtol=1e-10,
        atol=1e-12,
        ode_solver="DOP853",
    )
    assert tight.z(tight.t_final) == pytest.approx(flight.z(flight.t_final), abs=1e-3)
    assert tight.vz(tight.t_final) == pytest.approx(flight.vz(flight.t_final), abs=1e-3)


def test_delayed_low_throttle_ignition_on_rail_uses_live_profile():
    engine = make_engine(ignition_delay_s=0.25, shutdown_delay_s=0.05)
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 0.4), (2.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = make_flight(profile, rocket, rail_length=1.0, max_time=2.0)
    assert flight.out_of_rail_time > 0.4
    assert flight.out_of_rail_time < 2.0
    # Nothing happens before the ignition delay. Check the integrated state
    # nodes directly (Function spline interpolation can ring across a long
    # constant zero-acceleration segment).
    raw = np.asarray(flight.solution_array)
    before_ignition = raw[(raw[:, 0] > 0.0) & (raw[:, 0] <= 0.25)]
    assert before_ignition.size
    assert np.allclose(before_ignition[:, 3], 0.0, atol=1e-12)
    assert np.allclose(before_ignition[:, 6], 0.0, atol=1e-12)
    assert flight.net_thrust(0.2) == 0.0
    assert flight.engine_on(0.2) == 0.0
    assert flight.throttle(0.2) == 0.0
    # While still on the rail and after delayed ignition, thrust is live.
    t_on_rail = 0.5 * (0.25 + flight.out_of_rail_time)
    pressure = flight.env.pressure.get_value_opt(flight.z(t_on_rail))
    expected_thrust = profile.thrust_at(t_on_rail, pressure)
    assert expected_thrust > 0.0
    assert flight.net_thrust(t_on_rail) == pytest.approx(expected_thrust)
    assert flight.engine_on(t_on_rail) == 1.0
    assert flight.throttle(t_on_rail) == pytest.approx(0.4)
    assert flight.vehicle_mass(t_on_rail) == pytest.approx(
        rocket.total_mass_at(t_on_rail, profile)
    )
    assert flight.z(flight.t_final) > 1.0
    assert flight.out_of_rail_velocity > 0.0


def test_two_burn_restart_with_coast_matches_reference_and_ballistic_coast():
    engine = make_engine(ignition_delay_s=0.1, shutdown_delay_s=0.05)
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    profile = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (1.5, False, 0.0),
            (4.0, True, 0.5),
            (5.0, False, 0.0),
        ],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    max_time = 6.0
    flight = make_flight(profile, rocket, max_time=max_time)
    ref_z, ref_vz = integrate_reference(rocket, profile, max_time)
    assert flight.z(flight.t_final) > 0.0
    assert flight.z(flight.t_final) == pytest.approx(ref_z, abs=2e-3, rel=1e-7)
    assert flight.vz(flight.t_final) == pytest.approx(ref_vz, abs=2e-3, rel=1e-7)

    # During coast (2.0..3.5 s), motion is gravity-only. Evaluate at
    # integrated time nodes where the output splines exactly reproduce the
    # solver states.
    coast_nodes = np.asarray([t for t in flight.time if 2.0 < t < 3.5], dtype=float)
    assert coast_nodes.size >= 2
    t1, t2 = coast_nodes[0], coast_nodes[-1]
    dt = t2 - t1
    z1, z2 = flight.z(t1), flight.z(t2)
    v1, v2 = flight.vz(t1), flight.vz(t2)
    g_mean = make_env().gravity.get_value_opt(0.5 * (z1 + z2))
    assert v2 == pytest.approx(v1 - g_mean * dt, abs=2e-2)
    assert z2 == pytest.approx(z1 + v1 * dt - 0.5 * g_mean * dt**2, abs=5e-2)
    assert flight.net_thrust(t1) == 0.0
    assert flight.engine_on(t1) == 0.0

    # Total impulse equals the analytic profile impulse.
    expected_impulse = 1000.0 * 1.45 + 500.0 * 0.95
    impulse = 0.0
    for start, end, _throttle, _mdot in profile.on_segments:
        impulse += flight.net_thrust.integral(start, end, numerical=True)
    assert impulse == pytest.approx(expected_impulse, rel=2e-3)
    # Restart at 50 % is visible in thrust and throttle outputs.
    assert flight.net_thrust(4.0) == 0.0
    assert flight.net_thrust(4.5) == pytest.approx(500.0)
    assert flight.throttle(4.5) == pytest.approx(0.5)
    assert flight.engine_on(4.5) == 1.0
    assert flight.propellant_mass(max_time) == pytest.approx(
        motor.propellant_residual_mass
        + motor.usable_propellant
        - (0.5 * 1.45 + 0.25 * 0.95)
    )


def test_propellant_exhaustion_mid_burn_truncates_thrust_and_continues_unpowered():
    engine = make_engine(ignition_delay_s=0.1, shutdown_delay_s=0.0)
    motor = make_motor(engine=engine, propellant_residual_mass=4.75)  # usable 0.25
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (2.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    assert profile.propellant_exhausted
    assert profile.exhaustion_time == pytest.approx(0.6)
    flight = make_flight(profile, rocket, max_time=2.0)
    assert flight.propellant_exhausted is True
    assert flight.exhaustion_time == pytest.approx(0.6)
    assert np.any(np.isclose(flight.time, 0.6, atol=1e-9))
    assert flight.net_thrust(0.59) == pytest.approx(1000.0)
    assert flight.net_thrust(0.6001) == 0.0
    assert flight.mass_flow_rate(0.59) == pytest.approx(0.5)
    assert flight.mass_flow_rate(0.6001) == 0.0
    assert flight.engine_on(0.59) == 1.0
    assert flight.engine_on(0.6) == 0.0
    assert flight.vehicle_mass(2.0) == pytest.approx(
        rocket.mass + motor.dry_mass + motor.propellant_residual_mass
    )
    assert flight.propellant_mass(2.0) == pytest.approx(motor.propellant_residual_mass)
    # Unpowered ballistic coast after exhaustion.
    t1, t2 = 1.0, 1.5
    dt = t2 - t1
    g = make_env().gravity.get_value_opt(flight.z(t1))
    assert flight.vz(t2) == pytest.approx(flight.vz(t1) - g * dt, abs=2e-2)
    assert np.all(np.isfinite(flight.solution))


def test_drag_gate_switches_on_positive_thrust_and_clamps_zero_net_thrust():
    engine = make_engine(exit_area=0.008)
    motor = make_motor(engine=engine, dry_mass=3.0)
    rocket = make_rocket(
        motor,
        mass=8.0,
        inertia=(0.5, 0.5, 0.1),
        power_on_drag=0.2,
        power_off_drag=1.0,
    )
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.5, True, 0.2), (2.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = make_flight(profile, rocket, max_time=2.3, rail_length=0.5)
    env = flight.env
    area = rocket.area
    raw = np.asarray(flight.solution_array)
    drag_source = np.asarray(flight.R3.source)

    def state_at_node(t):
        index = int(np.argmin(np.abs(raw[:, 0] - t)))
        assert abs(raw[index, 0] - t) < 1e-12
        return raw[index]

    def observed_cd_at_node(t):
        state = state_at_node(t)
        z = state[3]
        speed = float(np.linalg.norm(state[4:7]))
        rho = env.density.get_value_opt(z)
        index = int(np.argmin(np.abs(drag_source[:, 0] - t)))
        assert abs(drag_source[index, 0] - t) < 1e-12
        assert speed > 0.01
        return -drag_source[index, 1] / (0.5 * rho * speed**2 * area)

    def node_between(start, end):
        times = [t for t in flight.time if start < t < end]
        assert times
        return times[0]

    powered_node = node_between(0.9, 1.3)
    clamped_node = node_between(1.55, 1.9)
    coast_node = node_between(2.0, flight.t_final)

    # Powered at 100 % with positive net thrust -> power-on drag.
    assert flight.net_thrust(powered_node) > 0.0
    assert flight.engine_on(powered_node) == 1.0
    assert observed_cd_at_node(powered_node) == pytest.approx(0.2, rel=1e-2)
    # Engine commanded on at 20 %, but ambient pressure cancels all thrust:
    # measured net thrust is clamped to zero and power-off drag is used.
    assert flight.engine_on(clamped_node) == 1.0
    assert flight.throttle(clamped_node) == pytest.approx(0.2)
    assert flight.net_thrust(clamped_node) == 0.0
    assert flight.vz(clamped_node) != 0.0
    assert observed_cd_at_node(clamped_node) == pytest.approx(1.0, rel=1e-2)
    # Engine off coast -> power-off drag.
    assert flight.engine_on(coast_node) == 0.0
    assert flight.net_thrust(coast_node) == 0.0
    assert observed_cd_at_node(coast_node) == pytest.approx(1.0, rel=1e-2)


def test_standard_6dof_vertical_flight_matches_3dof_result():
    engine = make_engine(ignition_delay_s=0.05, shutdown_delay_s=0.05)
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.5, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight_3d = make_flight(profile, rocket, simulation_mode="3 DOF", max_time=2.5)
    flight_6d = make_flight(profile, rocket, simulation_mode="6 DOF", max_time=2.5)
    assert np.all(np.isfinite(flight_6d.solution))
    assert flight_6d.z(flight_6d.t_final) == pytest.approx(
        flight_3d.z(flight_3d.t_final), abs=5e-2
    )
    assert flight_6d.vz(flight_6d.t_final) == pytest.approx(
        flight_3d.vz(flight_3d.t_final), abs=5e-2
    )
    # Live history agrees with the profile and vehicle helpers in 6-DOF.
    for t in [0.0, 0.1, 0.8, 1.5, 2.0]:
        pressure = flight_6d.env.pressure.get_value_opt(flight_6d.z(t))
        assert flight_6d.net_thrust(t) == pytest.approx(
            profile.thrust_at(t, pressure), abs=1e-8
        )
        assert flight_6d.vehicle_mass(t) == pytest.approx(
            rocket.total_mass_at(t, profile), abs=1e-9
        )
        assert flight_6d.propellant_mass(t) == pytest.approx(
            motor.propellant_mass_at(t, profile), abs=1e-9
        )
    assert flight_6d.e0(flight_6d.t_final) == pytest.approx(1.0, abs=1e-6)
    assert flight_6d.throttle(0.5) == pytest.approx(1.0)


def test_post_processing_mass_properties_outputs_and_propellant_closure():
    engine = make_engine(ignition_delay_s=0.1, shutdown_delay_s=0.05)
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (1.5, False, 0.0),
            (4.0, True, 0.5),
            (5.0, False, 0.0),
        ],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    max_time = 6.0
    flight = make_flight(profile, rocket, max_time=max_time)
    for boundary in profile.boundaries:
        assert np.any(np.isclose(flight.time, boundary, atol=1e-9))
    selected_times = [0.05, 0.5, 2.0, 4.5, 5.5]
    for t in selected_times:
        pressure = flight.env.pressure.get_value_opt(flight.z(t))
        assert flight.net_thrust(t) == pytest.approx(
            profile.thrust_at(t, pressure), abs=1e-6
        )
        assert flight.engine_on(t) == (1.0 if profile.on_at(t) else 0.0)
        assert flight.throttle(t) == pytest.approx(profile.throttle_at(t))
        assert flight.mass_flow_rate(t) == pytest.approx(profile.mass_flow_at(t))
        assert flight.vehicle_mass(t) == pytest.approx(
            rocket.total_mass_at(t, profile), abs=1e-8
        )
        assert flight.propellant_mass(t) == pytest.approx(
            motor.propellant_mass_at(t, profile), abs=1e-8
        )
    # Propellant closure < 0.1 % of usable propellant.
    usable = motor.usable_propellant
    expected_used = profile.propellant_used_at(max_time)
    reported_used = rocket.propellant_mass_at(0.0, profile) - flight.propellant_mass(
        max_time
    )
    assert reported_used == pytest.approx(expected_used, abs=1e-12)
    assert abs(reported_used - expected_used) / usable < 1e-3
    # Reported mass loss equals analytic burn integral at interior times.
    t1, t2 = 0.5, 1.4
    mass_loss = flight.vehicle_mass(t1) - flight.vehicle_mass(t2)
    assert mass_loss == pytest.approx(
        profile.propellant_used_at(t2) - profile.propellant_used_at(t1)
    )
    # Post-processed mass flow integrated over a single constant segment
    # equals the reported mass loss on that segment.
    seg_start, seg_end, _u, mdot = profile.on_segments[0]
    a, b = seg_start + 0.05, seg_end - 0.05
    integral = flight.mass_flow_rate.integral(a, b, numerical=True)
    assert integral == pytest.approx(mdot * (b - a), rel=1e-4)
    assert flight.vehicle_mass(a) - flight.vehicle_mass(b) == pytest.approx(
        integral, rel=1e-4
    )


def test_instance_attributes_include_throttle_outputs_and_legacy_utility_path():
    from rocketpy import GenericMotor
    from rocketpy.utilities import get_instance_attributes

    engine = make_engine()
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = make_flight(profile, rocket, max_time=1.5)
    attributes = get_instance_attributes(flight)
    for name in (
        "throttle",
        "engine_on",
        "propellant_mass",
        "mass_flow_rate",
        "vehicle_mass",
    ):
        assert name in attributes

    legacy_motor = GenericMotor(
        burn_time=(2, 7),
        thrust_source=lambda t: 2000 - 100 * (t - 2),
        chamber_height=0.5,
        chamber_radius=0.075,
        chamber_position=-0.25,
        propellant_initial_mass=5.0,
        nozzle_position=-0.5,
        nozzle_radius=0.075,
        dry_mass=8.0,
        dry_inertia=(0.2, 0.2, 0.08),
    )
    legacy_rocket = Rocket(
        radius=0.075,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.5,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
    )
    legacy_rocket.add_motor(legacy_motor, position=0.0)
    legacy_flight = make_flight(None, legacy_rocket, max_time=2.0)
    legacy_attributes = get_instance_attributes(legacy_flight)
    for name in (
        "throttle",
        "engine_on",
        "propellant_mass",
        "mass_flow_rate",
        "vehicle_mass",
    ):
        assert name not in legacy_attributes


def test_existing_flight_plots_support_throttleable_outputs(tmp_path):
    engine = make_engine()
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = make_flight(profile, rocket, max_time=1.5)
    methods = (
        "energy_data",
        "center_of_pressure",
        "stability_and_control_data",
    )
    for method in methods:
        filename = tmp_path / f"{method}.png"
        getattr(flight.plots, method)(filename=str(filename))
        assert filename.is_file()


def test_flight_validates_throttle_profile_and_modes():
    engine = make_engine()
    motor = make_motor(engine=engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (1.0, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    with pytest.raises(ValueError, match="throttle_profile"):
        flight_kwargs = dict(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
        )
        Flight(**flight_kwargs)
    with pytest.raises(ValueError, match="solid_propulsion"):
        make_flight(
            profile,
            rocket,
            equations_of_motion="solid_propulsion",
            simulation_mode="6 DOF",
        )
    # Legacy rocket rejects a throttle profile.
    from rocketpy import GenericMotor

    legacy_motor = GenericMotor(
        burn_time=(2, 7),
        thrust_source=lambda t: 2000 - 100 * (t - 2),
        chamber_height=0.5,
        chamber_radius=0.075,
        chamber_position=-0.25,
        propellant_initial_mass=5.0,
        nozzle_position=-0.5,
        nozzle_radius=0.075,
        dry_mass=8.0,
        dry_inertia=(0.2, 0.2, 0.08),
    )
    legacy_rocket = Rocket(
        radius=0.075,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.5,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
    )
    legacy_rocket.add_motor(legacy_motor, position=0.0)
    with pytest.raises(ValueError, match="ThrottleableMotor"):
        make_flight(profile, legacy_rocket)
    # Throttleable outputs are unavailable on legacy flights.
    legacy_flight = make_flight(None, legacy_rocket, max_time=2.0)
    with pytest.raises(ValueError, match="ThrottleableMotor"):
        legacy_flight.throttle(0.0)


def test_feasibility_checks_load_three_engine_configs_and_report_limits():
    engine_250 = EngineModel.from_json(f"{ENGINE_DIR}/engine_250N_validated.json")
    engine_300 = EngineModel.from_json(f"{ENGINE_DIR}/engine_300N_throttleable.json")
    engine_2500 = EngineModel.from_json(f"{ENGINE_DIR}/engine_2500N_prayag.json")
    assert len({engine_250.name, engine_300.name, engine_2500.name}) == 3
    assert engine_2500.min_throttle == pytest.approx(0.2)

    result_250 = feasibility_from_config(
        f"{ENGINE_DIR}/engine_250N_validated.json", landing_mass=20.0
    )
    assert result_250["feasible"] is True
    assert result_250["can_throttle_below_weight"] is True
    assert result_250["can_support_weight"] is True
    assert result_250["min_throttle_thrust_N"] == pytest.approx(50.0, abs=0.1)
    assert result_250["max_throttle_thrust_N"] == pytest.approx(250.0, abs=0.1)

    result_300 = check_throttle_feasibility(engine_300, 20.0)
    assert result_300["feasible"] is True
    assert result_300["max_hover_mass_kg"] == pytest.approx(300.0 / 9.80665, rel=2e-2)
    assert check_throttle_feasibility(engine_300, 40.0)["feasible"] is False

    result_2500_light = check_throttle_feasibility(engine_2500, 25.0)
    assert result_2500_light["feasible"] is False
    assert result_2500_light["can_support_weight"] is True
    assert result_2500_light["can_throttle_below_weight"] is False
    assert result_2500_light["min_throttle_thrust_N"] == pytest.approx(337.88, abs=0.1)
    assert "minimum throttle" in result_2500_light["message"]
    result_2500_ok = check_throttle_feasibility(engine_2500, 100.0)
    assert result_2500_ok["feasible"] is True
    result_2500_heavy = check_throttle_feasibility(engine_2500, 300.0)
    assert result_2500_heavy["feasible"] is False
    assert result_2500_heavy["can_support_weight"] is False
    assert "maximum thrust" in result_2500_heavy["message"]


def test_hover_weight_matched_throttle_holds_altitude_3dof_and_6dof():
    """WP2 acceptance: a fixed weight-matched throttle hovers for 10 s.

    The flight starts already off the rail (``initial_solution`` skips the rail
    phases) at 1000 m with zero velocity, so this is a genuine free-flight
    hover rather than a rail-constrained balance.  The test engine map is
    deliberately chosen so the 10 s burn changes the vehicle mass by only
    ~0.02 kg (the Isp is unphysical; this test checks hover dynamics and mass
    bookkeeping, not engine performance).  With exit area 0 the thrust is
    altitude-independent, leaving propellant burn and the gravity gradient as
    the only drift sources; both are orders of magnitude below the pass
    thresholds.  The commanded throttle carries a 1e-9 relative excess over
    exact weight balance so the first solver step has strictly positive
    acceleration (exact balance can produce a spurious apogee event from
    round-off); that excess adds <1e-6 m of altitude drift over the run.
    """
    engine = make_engine(
        vacuum_thrust=[400.0, 1000.0, 2000.0],
        mass_flow_rate=[0.0005, 0.00125, 0.0025],
        exit_area=0.0,
    )
    motor = make_motor(engine=engine, dry_mass=20.0, propellant_initial_mass=30.0)
    rocket = make_rocket(motor, mass=100.0, power_on_drag=0.0, power_off_drag=0.0)
    z0 = 1000.0
    gravity = make_env().gravity.get_value_opt(z0)
    initial_mass = rocket.mass + motor.dry_mass + motor.propellant_initial_mass
    # This map is exactly F_vac(u) = 2000 u and mdot(u) = 0.0025 u.
    u_hover = initial_mass * gravity / 2000.0 * (1.0 + 1e-9)
    assert engine.min_throttle < u_hover < engine.max_throttle
    # WP1 analytic-hover check: the weight-matched command balances weight.
    assert engine.thrust(u_hover, 101325.0) == pytest.approx(
        initial_mass * gravity * (1.0 + 1e-9), rel=1e-12
    )

    # The cut-off command sits past the hover window so the profile stays a
    # finite on-segment; an open-ended "on forever" schedule would instead be
    # truncated by usable-propellant bookkeeping far beyond this flight.
    profile = ThrottleProfile.from_commands(
        [(0.0, True, u_hover), (10.5, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    assert not profile.propellant_exhausted
    assert profile.exhaustion_time is None

    initial_solution = [
        0.0,
        0.0,
        0.0,
        z0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]
    expected_mdot = engine.mass_flow_rate(u_hover)
    results = {}
    for mode in ("3 DOF", "6 DOF"):
        flight = make_flight(
            profile,
            rocket,
            simulation_mode=mode,
            max_time=10.0,
            initial_solution=initial_solution,
        )
        nodes = np.asarray(flight.solution_array)
        assert np.all(np.isfinite(nodes))
        assert float(flight.t_final) == pytest.approx(10.0, rel=1e-12)
        altitude = nodes[:, 3]
        vertical_speed = nodes[:, 6]
        assert np.all(np.abs(altitude - z0) <= 0.2)
        assert np.all(np.abs(vertical_speed) <= 0.05)
        assert np.all(flight.engine_on(nodes[:, 0]) == 1.0)
        assert flight.propellant_exhausted is False
        assert flight.exhaustion_time is None
        t_final = float(flight.t_final)
        np.testing.assert_allclose(
            flight.propellant_mass(t_final),
            motor.propellant_initial_mass - expected_mdot * t_final,
            rtol=1e-9,
        )
        for time in (0.0, 5.0, t_final):
            assert flight.net_thrust(time) == pytest.approx(2000.0 * u_hover, rel=1e-9)
            assert flight.vehicle_mass(time) == pytest.approx(
                rocket.total_mass_at(time, profile), abs=1e-9
            )
        results[mode] = (
            float(flight.z(t_final)),
            float(flight.vz(t_final)),
            float(flight.e0(t_final)),
        )

    # Symmetric vertical hover: 3-DOF and 6-DOF must agree.
    assert results["3 DOF"][0] == pytest.approx(results["6 DOF"][0], abs=1e-6)
    assert results["3 DOF"][1] == pytest.approx(results["6 DOF"][1], abs=1e-6)
    for mode, (_z, _vz, e0) in results.items():
        assert e0 == pytest.approx(1.0, abs=1e-6), mode
