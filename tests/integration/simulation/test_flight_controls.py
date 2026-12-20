"""Integration tests for WP3 per-flight sampled controllers and actuators."""

import math

import numpy as np
import pytest

from rocketpy import (
    Actuator,
    Controller,
    EngineModel,
    Environment,
    Flight,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
)
from rocketpy.utilities import get_instance_attributes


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


def initial_state_at(z0=1000.0):
    return [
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


SCHEDULE = [
    (0.0, True, 0.8),
    (0.3, True, 0.4),
    (0.6, False, 0.0),
    (0.8, True, 0.6),
    (1.1, False, 0.0),
]


def command_from_schedule(time, schedule=SCHEDULE):
    ignition = 0.0
    throttle = 0.2
    for timestamp, on, value in schedule:
        if time >= timestamp - 1e-9:
            ignition = 1.0 if on else 0.0
            throttle = value if on else 0.2
    return ignition, throttle


def schedule_guidance(
    time,
    sampling_rate,
    state_vector,
    state_history,
    observed_variables,
    controls,
):
    ignition, throttle = command_from_schedule(time)
    controls.ignition = ignition
    controls.throttle = throttle
    return None


def test_open_loop_controller_replay_matches_scripted_profile_with_rail():
    engine = make_engine()
    usable = 4.5
    profile_motor = make_motor(engine, propellant_initial_mass=usable + 0.5)
    profile = ThrottleProfile.from_commands(
        SCHEDULE, engine, usable_propellant=profile_motor.usable_propellant
    )
    profile_rocket = make_rocket(profile_motor)
    flight_profile = Flight(
        rocket=profile_rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        throttle_profile=profile,
        time_overshoot=False,
        max_time=1.5,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controller_motor = make_motor(engine, propellant_initial_mass=usable + 0.5)
    controller_rocket = make_rocket(controller_motor)
    controller_rocket.add_controller(
        Controller(schedule_guidance, 10.0, {}, name="Replay")
    )
    flight_controller = Flight(
        rocket=controller_rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.5,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    # Rail phases are exercised (rail exit inside the flight window).
    assert 0.0 < flight_profile.out_of_rail_time < 1.5
    assert 0.0 < flight_controller.out_of_rail_time < 1.5
    assert flight_profile.controls is None
    assert flight_controller.controls is not None
    assert flight_controller.throttle_profile is None
    assert flight_controller.propulsion_source is flight_controller.controls

    assert flight_controller.t_final == pytest.approx(flight_profile.t_final)
    assert flight_controller.z(1.5) == pytest.approx(flight_profile.z(1.5), abs=1e-4)
    assert flight_controller.vz(1.5) == pytest.approx(flight_profile.vz(1.5), abs=1e-4)
    assert flight_controller.out_of_rail_time == pytest.approx(
        flight_profile.out_of_rail_time, abs=1e-4
    )
    assert flight_controller.propellant_mass(1.5) == pytest.approx(
        flight_profile.propellant_mass(1.5), abs=1e-9
    )
    assert flight_controller.propellant_exhausted is False

    # The consolidated effective propulsion timeline matches the scripted one.
    controller_segments = flight_controller.controls.on_segments
    profile_segments = profile.on_segments
    assert len(controller_segments) == len(profile_segments) == 3
    for actual, expected in zip(controller_segments, profile_segments):
        assert actual[0] == pytest.approx(expected[0], abs=1e-12)
        if math.isfinite(expected[1]):
            assert actual[1] == pytest.approx(expected[1], abs=1e-12)
        assert actual[2] == pytest.approx(expected[2], abs=1e-12)
        assert actual[3] == pytest.approx(expected[3], abs=1e-12)

    for time in (0.0, 0.25, 0.3, 0.55, 0.6, 0.7, 0.8, 1.0, 1.1, 1.4):
        assert flight_controller.throttle(time) == pytest.approx(
            flight_profile.throttle(time), abs=1e-12
        )
        assert flight_controller.engine_on(time) == pytest.approx(
            flight_profile.engine_on(time), abs=1e-12
        )
        assert flight_controller.mass_flow_rate(time) == pytest.approx(
            flight_profile.mass_flow_rate(time), abs=1e-12
        )
        assert flight_controller.propellant_mass(time) == pytest.approx(
            flight_profile.propellant_mass(time), abs=1e-9
        )


def test_actuator_lag_rate_and_saturation_drive_in_flight_commands():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    tau = 0.25
    period = 0.1
    throttle_actuator = Actuator(
        limits=(0.2, 1.0), tau=tau, initial_value=0.2, name="Lagging throttle"
    )

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        controls.ignition = 1.0 if time < 0.8 - 1e-9 else 0.0
        if time < 0.5 - 1e-9:
            controls.throttle = 5.0  # saturates high
        else:
            controls.throttle = -3.0  # saturates low
        return {"time": time}

    rocket.add_controller(
        Controller(guidance, 10.0, {"throttle": throttle_actuator}, name="Lag")
    )
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.0,
        max_time_step=0.01,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    log = flight.control_log
    ticks = log["time"]
    assert np.array_equal(ticks, np.array([index / 10.0 for index in range(10)]))
    expected_achieved = [0.2]
    for index in range(1, len(ticks)):
        target = 1.0 if ticks[index] < 0.5 - 1e-9 else 0.2
        previous = expected_achieved[-1]
        expected_achieved.append(target + (previous - target) * math.exp(-period / tau))
    assert np.allclose(log["achieved_throttle"], expected_achieved, rtol=1e-12)
    assert np.array_equal(log["commanded_throttle"], [5.0] * 5 + [-3.0] * 5)

    for index, tick in enumerate(ticks):
        engine_on_expected = index < 8
        assert log["engine_on"][index] == (1.0 if engine_on_expected else 0.0)
        assert log["throttle_applied"][index] == pytest.approx(
            expected_achieved[index] if engine_on_expected else 0.0
        )
        # Achieved actuator values are logged even when the engine is off.
        assert log["achieved_throttle"][index] == pytest.approx(
            expected_achieved[index], rel=1e-12
        )
        assert float(flight.throttle(tick)) == pytest.approx(
            log["throttle_applied"][index], abs=1e-12
        )
        if engine_on_expected:
            pressure = flight.env.pressure.get_value_opt(flight.z(tick))
            expected_thrust = engine.thrust(expected_achieved[index], pressure)
            assert float(flight.net_thrust(tick)) == pytest.approx(
                expected_thrust, abs=1e-6
            )
    # At the first tick tau > 0 keeps the initial value (dt = 0).
    assert log["achieved_throttle"][0] == pytest.approx(0.2)

    # The last achieved throttle row is not applied after shutdown.
    assert float(flight.throttle(0.85)) == 0.0
    assert float(flight.engine_on(0.85)) == 0.0
    assert log["achieved_throttle"][-1] > 0.2

    # Exact propellant accounting from the piecewise-constant achieved mdot.
    expected_used = 0.0
    for index in range(len(ticks) - 1):
        if log["engine_on"][index]:
            dt = ticks[index + 1] - ticks[index]
            expected_used += engine.mass_flow_rate(expected_achieved[index]) * dt
    assert flight.controls.propellant_used_at(ticks[-1]) == pytest.approx(
        expected_used, rel=1e-12
    )
    assert float(flight.propellant_mass(ticks[-1])) == pytest.approx(
        motor.propellant_residual_mass + motor.usable_propellant - expected_used,
        abs=1e-12,
    )


def test_mid_tick_delays_insert_exact_events_and_latch_ignition_throttle():
    engine = make_engine(ignition_delay_s=0.25, shutdown_delay_s=0.15)
    motor = make_motor(engine)
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        if time < 0.1 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 0.8
        elif time < 0.55 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 0.5
        else:
            controls.ignition = 0.0
            controls.throttle = 0.2
        return None

    rocket.add_controller(Controller(guidance, 10.0, {}, name="Delays"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.2,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controls = flight.controls
    assert len(controls.boundaries) == 4
    ignition_time, throttle_time, low_throttle_time, shutdown_time = controls.boundaries
    assert ignition_time == pytest.approx(0.25, abs=1e-12)
    assert throttle_time == pytest.approx(0.3, abs=1e-12)
    assert low_throttle_time == pytest.approx(0.6, abs=1e-12)
    assert shutdown_time == pytest.approx(0.75, abs=1e-12)

    # Solver stops at the exact delayed ignition and shutdown event nodes.
    for event_time in (ignition_time, shutdown_time):
        assert np.any(np.isclose(flight.time, event_time, atol=1e-12))
    assert not np.any(np.isclose(flight.time, 0.35, atol=1e-12))

    assert controls.on_at(ignition_time - 1e-6) is False
    assert controls.on_at(ignition_time) is True
    # Ignition uses the throttle latched at the commanding tick (0.8), not
    # the later command (0.5) which applies starting at tick 0.3.
    assert controls.throttle_at(ignition_time) == pytest.approx(0.8)
    assert controls.throttle_at(throttle_time - 1e-6) == pytest.approx(0.8)
    assert controls.throttle_at(throttle_time) == pytest.approx(0.5)
    # Throttle changes while effectively on apply immediately, including
    # during the pending shutdown delay.
    assert controls.throttle_at(low_throttle_time - 1e-6) == pytest.approx(0.5)
    assert controls.throttle_at(low_throttle_time) == pytest.approx(0.2)
    assert controls.on_at(low_throttle_time) is True
    assert controls.on_at(shutdown_time - 1e-6) is True
    assert controls.on_at(shutdown_time) is False
    assert controls.throttle_at(shutdown_time) == 0.0

    assert float(flight.engine_on(ignition_time - 1e-6)) == 0.0
    assert float(flight.engine_on(ignition_time)) == 1.0
    assert float(flight.throttle(ignition_time - 1e-6)) == 0.0
    assert float(flight.throttle(ignition_time)) == pytest.approx(0.8)
    assert float(flight.net_thrust(ignition_time - 1e-6)) == 0.0
    assert float(flight.net_thrust(ignition_time)) > 0.0
    assert float(flight.throttle(shutdown_time - 1e-6)) == pytest.approx(0.2)
    assert float(flight.throttle(shutdown_time)) == 0.0
    assert float(flight.net_thrust(shutdown_time)) == 0.0

    mdot_ignition = engine.mass_flow_rate(0.8)
    mdot_mid = engine.mass_flow_rate(0.5)
    mdot_low = engine.mass_flow_rate(0.2)
    expected_used = (
        mdot_ignition * (throttle_time - ignition_time)
        + mdot_mid * (low_throttle_time - throttle_time)
        + mdot_low * (shutdown_time - low_throttle_time)
    )
    assert controls.propellant_used_at(1.2) == pytest.approx(expected_used, rel=1e-12)
    assert float(flight.propellant_mass(1.2)) == pytest.approx(
        motor.propellant_residual_mass + motor.usable_propellant - expected_used,
        abs=1e-12,
    )
    assert flight.propellant_exhausted is False
    assert flight.exhaustion_time is None


def test_mid_tick_exhaustion_stops_thrust_and_continues_unpowered():
    engine = make_engine()
    usable = 0.225
    motor = make_motor(
        engine,
        propellant_initial_mass=usable + 0.5,
        propellant_residual_mass=0.5,
    )
    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        controls.ignition = 1.0
        controls.throttle = 1.0
        return None

    rocket.add_controller(Controller(guidance, 10.0, {}, name="Exhaust"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.0,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    expected_exhaustion = usable / engine.mass_flow_rate(1.0)
    assert expected_exhaustion == pytest.approx(0.45)
    assert flight.propellant_exhausted is True
    assert flight.exhaustion_time == pytest.approx(expected_exhaustion, abs=1e-12)
    assert flight.controls.exhaustion_time == pytest.approx(
        expected_exhaustion, abs=1e-12
    )
    assert flight.controls.boundaries == pytest.approx(
        (expected_exhaustion,), abs=1e-12
    )
    assert np.any(np.isclose(flight.time, expected_exhaustion, atol=1e-12))
    assert flight.controls.engine_on is False
    assert float(flight.engine_on(expected_exhaustion - 1e-6)) == 1.0
    assert float(flight.engine_on(expected_exhaustion)) == 0.0
    assert float(flight.net_thrust(expected_exhaustion - 1e-6)) > 0.0
    assert float(flight.net_thrust(expected_exhaustion)) == 0.0
    assert float(flight.mass_flow_rate(expected_exhaustion)) == 0.0
    assert float(flight.propellant_mass(1.0)) == pytest.approx(
        motor.propellant_residual_mass, abs=1e-12
    )
    assert float(flight.vehicle_mass(1.0)) == pytest.approx(
        rocket.mass + motor.dry_mass + motor.propellant_residual_mass,
        abs=1e-12,
    )
    assert np.all(np.isfinite(flight.solution))
    # The unpowered remainder of the flight is a ballistic coast.
    t1, t2 = 0.5, 0.9
    dt = t2 - t1
    gravity = make_env().gravity.get_value_opt(flight.z(t1))
    assert float(flight.vz(t2)) == pytest.approx(
        float(flight.vz(t1)) - gravity * dt, abs=2e-2
    )
    log = flight.control_log
    assert log["engine_on"][-1] == 0.0
    assert log["throttle_applied"][-1] == 0.0
    assert log["mass_flow_rate"][-1] == 0.0
    assert log["propellant_used"][-1] == pytest.approx(usable, abs=1e-12)


@pytest.mark.parametrize("mode", ["3 DOF", "6 DOF"])
def test_controller_ticks_lie_on_absolute_grid_across_rail_phases(mode):
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    sample_rate = 10.0

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        assert sampling_rate == pytest.approx(sample_rate)
        assert len(state_vector) == 13
        ignition, throttle = command_from_schedule(time)
        controls.ignition = ignition
        controls.throttle = throttle
        return {"time": time}

    rocket.add_controller(Controller(guidance, sample_rate, {}, name="Grid"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode=mode,
        time_overshoot=False,
        max_time=2.0,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-8,
        atol=1e-10,
    )

    assert 0.0 < flight.out_of_rail_time < 2.0
    observed = flight.controller_observed_variables
    observed_times = np.array([row["time"] for row in observed], dtype=float)
    expected_times = np.arange(0.0, 2.0, 1.0 / sample_rate)
    assert len(observed_times) == len(expected_times) == 20
    np.testing.assert_allclose(observed_times, expected_times, rtol=0, atol=1e-12)
    assert np.array_equal(observed_times, flight.control_log["time"])
    assert len(np.unique(observed_times)) == len(observed_times)
    for tick in observed_times:
        assert np.any(np.isclose(flight.time, tick, atol=1e-9))
    assert np.all(np.isfinite(flight.solution))
    # The schedule includes a throttle change before rail exit and a restart
    # after coasting, both sampled on the same absolute grid.
    assert 0.3 < flight.out_of_rail_time < 0.4
    assert flight.throttle(0.35) == pytest.approx(0.4)
    assert flight.throttle(0.7) == 0.0
    assert flight.throttle(0.9) == pytest.approx(0.6)


def test_closed_loop_vertical_speed_feedback_smoke_3dof_and_6dof():
    engine = make_engine()
    initial_solution = initial_state_at(1000.0)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        vertical_speed = state_vector[5]
        throttle = min(max(0.3 + 0.05 * (5.0 - vertical_speed), 0.2), 1.0)
        controls.ignition = 1.0
        controls.throttle = throttle
        # Gimbal/RCS now have real authority (WP4); this smoke test isolates
        # throttle feedback, so the channels are deliberately left centered.
        # Gimbal/RCS command handling is covered by test_tvc_rcs.py.
        return {"time": time, "throttle": throttle, "vz": vertical_speed}

    results = {}
    for mode in ("3 DOF", "6 DOF"):
        motor = make_motor(engine)
        rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
        rocket.add_controller(Controller(guidance, 10.0, {}, name=f"Feedback {mode}"))
        flight = Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode=mode,
            time_overshoot=False,
            max_time=3.0,
            max_time_step=0.02,
            initial_solution=initial_solution,
            ode_solver="DOP853",
            rtol=1e-8,
            atol=1e-10,
        )
        assert float(flight.t_final) == pytest.approx(3.0, rel=1e-12)
        assert np.all(np.isfinite(flight.solution))
        assert len(flight.controller_observed_variables) == 30
        controls = flight.controls
        assert controls.propellant_exhausted is False
        assert np.all(flight.control_log["engine_on"] == 1.0)
        assert float(flight.z(3.0)) > 1000.0
        assert abs(float(flight.vz(3.0)) - 5.0) < 5.0
        assert np.any(flight.control_log["achieved_throttle"] > 0.2)
        assert np.any(flight.control_log["achieved_throttle"] < 1.0)
        results[mode] = (
            float(flight.z(3.0)),
            float(flight.vz(3.0)),
            float(flight.propellant_mass(3.0)),
        )

    assert results["3 DOF"][0] == pytest.approx(results["6 DOF"][0], abs=5e-2)
    assert results["3 DOF"][1] == pytest.approx(results["6 DOF"][1], abs=5e-2)
    assert results["3 DOF"][2] == pytest.approx(results["6 DOF"][2], abs=1e-6)


def test_multiple_mid_tick_events_stop_solver_and_exhaust():
    engine = make_engine(ignition_delay_s=0.12)
    usable = 0.025
    motor = make_motor(
        engine,
        propellant_initial_mass=usable + 0.5,
        propellant_residual_mass=0.5,
    )

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        controls.ignition = 1.0
        controls.throttle = 1.0
        return None

    rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)
    rocket.add_controller(Controller(guidance, 10.0, {}, name="MultiEvent"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=0.5,
        max_time_step=0.01,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controls = flight.controls
    assert controls.boundaries == pytest.approx((0.12, 0.17), abs=1e-12)
    assert flight.propellant_exhausted is True
    exhaustion_time = flight.exhaustion_time
    assert exhaustion_time == pytest.approx(0.17, abs=1e-12)
    for event_time in controls.boundaries:
        assert np.sum(flight.time == event_time) == 1
    assert float(flight.engine_on(0.1199)) == 0.0
    assert float(flight.engine_on(controls.boundaries[0])) == 1.0
    assert float(flight.net_thrust(controls.boundaries[0])) > 0.0
    assert float(flight.net_thrust(exhaustion_time - 1e-6)) > 0.0
    assert float(flight.engine_on(exhaustion_time)) == 0.0
    assert float(flight.net_thrust(exhaustion_time)) == 0.0
    assert float(flight.propellant_mass(0.5)) == pytest.approx(
        motor.propellant_residual_mass, abs=1e-12
    )
    assert flight.control_log["propellant_used"][-1] == pytest.approx(usable, abs=1e-12)


def test_tick_coincident_delay_events_use_tick_nodes_without_duplicates():
    engine = make_engine(ignition_delay_s=0.2, shutdown_delay_s=0.2)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        if time < 0.3 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 0.8
        else:
            controls.ignition = 0.0
            controls.throttle = 0.2
        return None

    rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)
    rocket.add_controller(Controller(guidance, 10.0, {}, name="Coincident"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.0,
        max_time_step=0.01,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controls = flight.controls
    assert controls.boundaries == pytest.approx((0.2, 0.3, 0.5), abs=1e-12)
    assert controls.last_commit_events == ()
    for event_time in (0.2, 0.5):
        assert np.sum(flight.time == event_time) == 1
    assert float(flight.engine_on(0.1999)) == 0.0
    assert float(flight.engine_on(0.2)) == 1.0
    assert float(flight.engine_on(0.2999)) == 1.0
    assert float(flight.engine_on(0.4999)) == 1.0
    assert float(flight.engine_on(0.5)) == 0.0
    # Low throttle command at tick 0.3 applies during the shutdown delay.
    assert float(flight.throttle(0.2999)) == pytest.approx(0.8)
    assert float(flight.throttle(0.3)) == pytest.approx(0.2)
    assert float(flight.throttle(0.5)) == 0.0


def test_output_sampling_places_pre_step_points_at_control_and_engine_changes():
    engine = make_engine(ignition_delay_s=0.25, shutdown_delay_s=0.15)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        if time < 0.1 - 1e-9:
            controls.ignition = 0.0
            controls.throttle = 0.2
        elif time < 0.5 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 0.8
        else:
            controls.ignition = 0.0
            controls.throttle = 0.2
        return None

    rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)
    rocket.add_controller(Controller(guidance, 10.0, {}, name="Sampling"))
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.0,
        max_time_step=0.02,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controls = flight.controls
    # Effective engine segments: ignition at 0.35, low throttle at 0.5,
    # delayed shut-off at 0.65.
    assert controls.boundaries == pytest.approx((0.35, 0.5, 0.65), abs=1e-12)

    profile_times = flight._profile_output_times
    for boundary in (0.35, 0.65):
        pre = float(np.nextafter(boundary, -np.inf))
        assert np.any(profile_times == boundary)
        assert np.any(profile_times == pre)
    pre_ignition = float(np.nextafter(0.35, -np.inf))
    assert float(flight.throttle(pre_ignition)) == 0.0
    assert float(flight.throttle(0.35)) == pytest.approx(0.8)
    assert float(flight.engine_on(pre_ignition)) == 0.0
    assert float(flight.engine_on(0.35)) == 1.0
    assert float(flight.mass_flow_rate(pre_ignition)) == 0.0
    assert float(flight.mass_flow_rate(0.35)) > 0.0
    pre_shutdown = float(np.nextafter(0.65, -np.inf))
    assert float(flight.throttle(pre_shutdown)) == pytest.approx(0.2)
    assert float(flight.throttle(0.65)) == 0.0

    control_times = flight._control_output_times
    pre_tick_1 = float(np.nextafter(0.1, -np.inf))
    pre_tick_5 = float(np.nextafter(0.5, -np.inf))
    for value in (pre_tick_1, 0.1, pre_tick_5, 0.5):
        assert np.any(control_times == value)
    # The control grid contains the solver times plus only the changed ticks
    # and their one-ULP pre-step samples.
    expected_control_times = {float(t) for t in flight.time} | {
        pre_tick_1,
        0.1,
        pre_tick_5,
        0.5,
    }
    assert {float(t) for t in control_times} == expected_control_times
    assert float(flight.commanded_throttle(pre_tick_1)) == pytest.approx(0.2)
    assert float(flight.commanded_throttle(0.1)) == pytest.approx(0.8)
    assert float(flight.commanded_throttle(pre_tick_5)) == pytest.approx(0.8)
    assert float(flight.commanded_throttle(0.5)) == pytest.approx(0.2)
    assert float(flight.gimbal_x(pre_tick_5)) == 0.0


def test_gimbal_commands_rotate_thrust_and_are_logged():
    engine = make_engine()

    def fly(with_gimbal):
        motor = make_motor(engine)
        rocket = make_rocket(motor)
        gimbal_x = Actuator(
            limits=(-0.2, 0.2), max_rate=1.0, tau=0.05, initial_value=0.0
        )
        gimbal_y = Actuator(
            limits=(-0.2, 0.2), max_rate=0.5, tau=0.0, initial_value=0.0
        )

        def guidance(
            time,
            sampling_rate,
            state_vector,
            state_history,
            observed_variables,
            controls,
        ):
            if with_gimbal:
                controls.gimbal_x = 0.1 * math.sin(time)
                controls.gimbal_y = -0.05
                controls.rcs_torque = (0.25, -0.5, 1.0)
            controls.ignition = 1.0 if time < 0.7 - 1e-9 else 0.0
            controls.throttle = 0.6
            return None

        rocket.add_controller(
            Controller(
                guidance,
                10.0,
                {"gimbal_x": gimbal_x, "gimbal_y": gimbal_y},
                name="TVС-log",
            )
        )
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            time_overshoot=False,
            max_time=1.2,
            max_time_step=0.02,
            initial_solution=initial_state_at(1000.0),
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )

    active = fly(True)
    passive = fly(False)

    # WP4: gimbal commands now rotate the thrust vector, so the deflected
    # flight diverges from the centered one. RCS stays logged-only here
    # (no rocket.add_rcs); see test_rcs_commands_are_not_applied_without_add_rcs.
    assert not np.array_equal(active.solution, passive.solution)
    assert (
        active.control_log["engine_on"].tolist()
        == passive.control_log["engine_on"].tolist()
    )
    assert np.allclose(
        active.control_log["throttle_applied"],
        passive.control_log["throttle_applied"],
    )

    log = active.control_log
    ticks = log["time"]
    expected_gimbal_x = 0.1 * np.sin(ticks)
    assert np.allclose(log["commanded_gimbal_x"], expected_gimbal_x, atol=1e-12)
    assert np.allclose(log["commanded_gimbal_y"], -0.05, atol=1e-12)
    assert log["achieved_gimbal_x"][0] == pytest.approx(0.1 * math.sin(0.0))
    # gimbal_y has max_rate=0.5, so at the first tick (dt=0) it stays at its
    # initial value and reaches the -0.05 target one tick later.
    assert log["achieved_gimbal_y"][0] == pytest.approx(0.0)
    assert np.allclose(log["achieved_gimbal_y"][1:], -0.05, atol=1e-12)
    assert not np.allclose(
        log["achieved_gimbal_x"], log["commanded_gimbal_x"], atol=1e-3
    )
    assert np.allclose(log["commanded_rcs_x"], 0.25, atol=1e-12)
    assert np.allclose(log["commanded_rcs_y"], -0.5, atol=1e-12)
    assert np.allclose(log["commanded_rcs_z"], 1.0, atol=1e-12)
    assert np.allclose(log["achieved_rcs_x"], 0.25, atol=1e-12)
    assert np.allclose(log["achieved_rcs_y"], -0.5, atol=1e-12)
    assert np.allclose(log["achieved_rcs_z"], 1.0, atol=1e-12)

    # Post-processing exposes the logged gimbal history as Functions.
    for index, tick in enumerate(ticks):
        assert float(active.gimbal_x(tick)) == pytest.approx(
            log["achieved_gimbal_x"][index], abs=1e-12
        )
        assert float(active.gimbal_y(tick)) == pytest.approx(
            log["achieved_gimbal_y"][index], abs=1e-12
        )
        assert float(active.commanded_gimbal_x(tick)) == pytest.approx(
            log["commanded_gimbal_x"][index], abs=1e-12
        )
        assert float(active.commanded_gimbal_y(tick)) == pytest.approx(
            log["commanded_gimbal_y"][index], abs=1e-12
        )
    assert float(passive.gimbal_x(0.5)) == 0.0
    assert float(passive.gimbal_y(0.5)) == 0.0


def test_rcs_commands_are_not_applied_without_add_rcs():
    engine = make_engine()

    def fly(with_rcs):
        motor = make_motor(engine)
        rocket = make_rocket(motor)

        def guidance(
            time,
            sampling_rate,
            state_vector,
            state_history,
            observed_variables,
            controls,
        ):
            if with_rcs:
                controls.rcs_torque = (0.25, -0.5, 1.0)
            controls.ignition = 1.0 if time < 0.7 - 1e-9 else 0.0
            controls.throttle = 0.6
            return None

        rocket.add_controller(Controller(guidance, 10.0, {}, name="RCS-log-only"))
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            time_overshoot=False,
            max_time=1.2,
            max_time_step=0.02,
            initial_solution=initial_state_at(1000.0),
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )

    with_rcs = fly(True)
    without = fly(False)

    # Without rocket.add_rcs, RCS commands are logged but never applied,
    # even in 6-DOF where torques would otherwise act on the attitude.
    assert np.array_equal(with_rcs.solution, without.solution)
    log = with_rcs.control_log
    assert np.allclose(log["commanded_rcs_x"], 0.25, atol=1e-12)
    assert np.allclose(log["commanded_rcs_y"], -0.5, atol=1e-12)
    assert np.allclose(log["commanded_rcs_z"], 1.0, atol=1e-12)
    assert np.allclose(log["achieved_rcs_x"], 0.25, atol=1e-12)
    assert np.allclose(log["achieved_rcs_y"], -0.5, atol=1e-12)
    assert np.allclose(log["achieved_rcs_z"], 1.0, atol=1e-12)


def test_post_processing_consistency_with_control_log_and_engine_map():
    engine = make_engine(exit_area=0.002)
    usable = 4.5
    motor = make_motor(engine, propellant_initial_mass=usable + 0.5)
    rocket = make_rocket(motor)
    throttle_actuator = Actuator(
        limits=(0.2, 1.0), tau=0.1, max_rate=2.0, initial_value=0.2
    )

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        if time < 0.4 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 1.0
        elif time < 0.9 - 1e-9:
            controls.ignition = 1.0
            controls.throttle = 0.5
        else:
            controls.ignition = 0.0
            controls.throttle = 0.2
        controls.gimbal_x = 0.01 if time < 0.6 - 1e-9 else -0.01
        controls.gimbal_y = 0.02
        controls.rcs_torque = (0.05, 0.0, -0.1)
        return {"time": time}

    rocket.add_controller(
        Controller(guidance, 10.0, {"throttle": throttle_actuator}, name="Post")
    )
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        time_overshoot=False,
        max_time=1.5,
        max_time_step=0.02,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )

    controls = flight.controls
    log = flight.control_log
    assert set(log) == set(controls.to_arrays())
    for column in log:
        assert np.array_equal(log[column], controls.to_arrays()[column])
    assert np.array_equal(controls.tick_times, log["time"])
    assert flight.controls_at.__self__ is flight
    # Commands, achieved and effective rows are distinct where actuators act.
    assert not np.allclose(log["commanded_throttle"], log["achieved_throttle"])
    assert np.all(log["achieved_throttle"] >= 0.2)
    assert np.all(log["achieved_throttle"] <= 1.0)
    assert np.any(log["engine_on"] == 1.0)
    assert np.any(log["engine_on"] == 0.0)
    off_rows = log["engine_on"] == 0.0
    assert np.all(log["throttle_applied"][off_rows] == 0.0)

    query_times = set(float(t) for t in flight.time)
    query_times.update(float(t) for t in controls.tick_times)
    query_times.update(
        [0.0, 0.05, 0.13, 0.27, 0.37, 0.47, 0.63, 0.93, 0.97, 1.17, flight.t_final]
    )
    query_times.update(np.linspace(0.0, flight.t_final, 41).tolist())
    for time in sorted(query_times):
        time = float(time)
        applied_throttle = controls.throttle_at(time)
        assert float(flight.throttle(time)) == pytest.approx(
            applied_throttle, abs=1e-12
        )
        assert float(flight.engine_on(time)) == (1.0 if controls.on_at(time) else 0.0)
        assert float(flight.mass_flow_rate(time)) == pytest.approx(
            controls.mass_flow_at(time), abs=1e-12
        )
        pressure = flight.env.pressure.get_value_opt(flight.z(time))
        expected_thrust = (
            engine.thrust(applied_throttle, pressure) if applied_throttle > 0.0 else 0.0
        )
        assert float(flight.net_thrust(time)) == pytest.approx(
            expected_thrust, abs=1e-3
        )
        assert float(flight.propellant_mass(time)) == pytest.approx(
            motor.propellant_residual_mass + controls.propellant_mass_at(time),
            abs=1e-9,
        )
        assert float(flight.vehicle_mass(time)) == pytest.approx(
            rocket.total_mass_at(time, controls), abs=1e-9
        )
        state = flight.controls_at(time)
        assert state["commanded_throttle"] == pytest.approx(
            controls.command_at(time)["throttle"], abs=1e-12
        )
        assert state["achieved_throttle"] == pytest.approx(
            controls.achieved_at(time)["throttle"], abs=1e-12
        )
        assert float(flight.commanded_throttle(time)) == pytest.approx(
            controls.command_at(time)["throttle"], abs=1e-12
        )
        assert float(flight.gimbal_x(time)) == pytest.approx(
            controls.achieved_at(time)["gimbal_x"], abs=1e-12
        )
        assert float(flight.gimbal_y(time)) == pytest.approx(
            controls.achieved_at(time)["gimbal_y"], abs=1e-12
        )
        assert float(flight.commanded_gimbal_x(time)) == pytest.approx(
            controls.command_at(time)["gimbal_x"], abs=1e-12
        )
        assert float(flight.commanded_gimbal_y(time)) == pytest.approx(
            controls.command_at(time)["gimbal_y"], abs=1e-12
        )

    # Propellant closure against the effective on-segments and control log.
    final_time = float(flight.t_final)
    used_from_segments = 0.0
    for start, end, _throttle, mdot in controls.on_segments:
        stop = final_time if math.isinf(end) else min(end, final_time)
        if stop > start:
            used_from_segments += mdot * (stop - start)
    assert used_from_segments == pytest.approx(
        controls.propellant_used_at(final_time), abs=1e-12
    )
    reported_used = rocket.propellant_mass_at(0.0, controls) - float(
        flight.propellant_mass(final_time)
    )
    assert reported_used == pytest.approx(used_from_segments, abs=1e-12)
    assert abs(reported_used - used_from_segments) / usable < 1e-3
    # Integral of the post-processed mass flow over each on-segment equals the
    # mass lost on that segment.
    for start, end, _throttle, mdot in controls.on_segments:
        if not math.isfinite(end) or end > final_time:
            continue
        a = start + 0.02
        b = end - 0.02
        if b <= a:
            continue
        integral = flight.mass_flow_rate.integral(a, b, numerical=True)
        assert integral == pytest.approx(mdot * (b - a), rel=1e-3)
        assert float(flight.vehicle_mass(a)) - float(
            flight.vehicle_mass(b)
        ) == pytest.approx(integral, rel=1e-3)


def test_repeatability_fresh_binding_and_intervening_flight_isolation():
    engine = make_engine()
    actuator_template = Actuator(
        limits=(0.2, 1.0), tau=0.05, max_rate=3.0, initial_value=0.2
    )
    initial_observed = {"count": 0}

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        observed_variables[0]["count"] += 1
        count = observed_variables[0]["count"]
        controls.ignition = 1.0 if time < 1.0 - 1e-9 else 0.0
        controls.throttle = 0.4 + 0.05 * (count % 3)
        controls.gimbal_x = 0.01 * count
        return {"time": time, "count": count}

    controller = Controller(
        guidance,
        10.0,
        {"throttle": actuator_template},
        initial_observed_variables=initial_observed,
        name="Repeatable",
    )

    def fly(rocket):
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            time_overshoot=False,
            max_time=1.4,
            max_time_step=0.02,
            initial_solution=initial_state_at(1000.0),
            ode_solver="DOP853",
            rtol=1e-8,
            atol=1e-10,
        )

    def build_rocket():
        rocket = make_rocket(make_motor(engine))
        rocket.add_controller(controller)
        return rocket

    rocket = build_rocket()
    first = fly(rocket)
    second = fly(rocket)

    # Fresh rocket with the same shared controller definition.
    fresh = build_rocket()
    third = fly(fresh)

    # Intervening flight with different commands and a different controller.
    other_rocket = make_rocket(make_motor(engine))

    def other_guidance(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.9
        return {"other": time}

    other_rocket.add_controller(
        Controller(other_guidance, 5.0, {}, initial_observed_variables={"x": 1})
    )
    other = fly(other_rocket)
    fourth = fly(rocket)

    for flight in (second, third, fourth):
        solution = np.asarray(flight.solution)
        expected_solution = np.asarray(first.solution)
        assert solution.shape == expected_solution.shape
        assert np.array_equal(solution, expected_solution)
        assert flight.t_final == first.t_final
        for column in flight.control_log:
            assert np.array_equal(flight.control_log[column], first.control_log[column])
        assert flight.controller_observed_variables == (
            first.controller_observed_variables
        )
        assert flight.controller_observed_variables is not (
            first.controller_observed_variables
        )
    assert not np.array_equal(np.asarray(other.solution), np.asarray(first.solution))
    assert len(other.control_log["time"]) == 7
    assert np.allclose(other.control_log["achieved_throttle"], 0.9)

    # Definition, templates, and initial observations were never mutated.
    assert controller.initial_observed_variables == {"count": 0}
    assert controller.actuators["throttle"] is actuator_template
    assert actuator_template.value == pytest.approx(0.2)
    assert actuator_template.command == pytest.approx(0.2)
    assert rocket._flight_controllers == [controller]
    assert first.controller_observed_variables[0] == {
        "count": len(first.control_log["time"])
    }
    assert (
        first.controller_observed_variables[0]
        is not (second.controller_observed_variables[0])
    )
    assert first.controller_observed_variables[0] is not initial_observed
    assert first.controls is not second.controls
    assert (
        first.controls is not controller._bind(engine, 1.0).controls
    )  # each binding is fresh
    counts = [row["count"] for row in first.controller_observed_variables[1:]]
    assert counts == list(range(1, len(first.control_log["time"]) + 1))
    assert len(first.controller_observed_variables) == (
        len(first.control_log["time"]) + 1
    )


def test_convergence_halving_max_step_and_doubling_rate():
    engine = make_engine()

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        vertical_speed = state_vector[5]
        throttle = min(max(0.3 + 0.05 * (5.0 - vertical_speed), 0.2), 1.0)
        controls.ignition = 1.0
        controls.throttle = throttle
        return None

    def fly(rate, max_step):
        motor = make_motor(engine)
        rocket = make_rocket(motor)
        rocket.add_controller(
            Controller(
                guidance,
                rate,
                {
                    "throttle": Actuator(
                        limits=(0.2, 1.0), tau=0.05, max_rate=4.0, initial_value=0.2
                    )
                },
                name="Convergence",
            )
        )
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            time_overshoot=False,
            max_time=3.0,
            max_time_step=max_step,
            ode_solver="DOP853",
            rtol=1e-8,
            atol=1e-10,
        )

    coarse = fly(10.0, 0.02)
    refined = fly(20.0, 0.01)
    assert float(coarse.t_final) == pytest.approx(3.0)
    assert float(refined.t_final) == pytest.approx(3.0)
    assert float(refined.z(3.0)) - float(coarse.z(3.0)) == pytest.approx(0.0, abs=1.0)
    assert float(refined.vz(3.0)) - float(coarse.vz(3.0)) == pytest.approx(
        0.0, abs=0.01
    )
    assert float(refined.propellant_mass(3.0)) - float(
        coarse.propellant_mass(3.0)
    ) == pytest.approx(0.0, abs=0.005)
    # Guided trajectory is physically plausible and non-trivial.
    assert 0.0 < float(refined.propellant_mass(3.0)) < 5.0
    assert float(refined.z(3.0)) > 1.0


def test_controller_flight_validation_and_output_availability():
    engine = make_engine()
    motor = make_motor(engine)
    usable = motor.usable_propellant
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 0.8), (0.5, False, 0.0)],
        engine,
        usable_propellant=usable,
    )

    def base_flight(rocket, **overrides):
        params = dict(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            time_overshoot=False,
            max_time=0.5,
        )
        params.update(overrides)
        return Flight(**params)

    controller = Controller(schedule_guidance, 10.0, {}, name="Validation")

    # No command source for a throttleable motor.
    with pytest.raises(ValueError, match="ThrottleableMotor"):
        base_flight(make_rocket(make_motor(engine)))
    # Both scripted profile and controller.
    both_rocket = make_rocket(make_motor(engine))
    both_rocket.add_controller(controller)
    with pytest.raises(ValueError, match="not both"):
        base_flight(both_rocket, throttle_profile=profile)
    # Two attached controllers.
    two_rocket = make_rocket(make_motor(engine))
    two_rocket.add_controller(controller)
    two_rocket.add_controller(Controller(schedule_guidance, 5.0, {}, name="Second"))
    with pytest.raises(ValueError, match="At most one"):
        base_flight(two_rocket)
    # time_overshoot must be explicitly False.
    rocket = make_rocket(make_motor(engine))
    rocket.add_controller(controller)
    with pytest.raises(ValueError, match="time_overshoot=False"):
        base_flight(rocket, time_overshoot=True)
    default_rocket = make_rocket(make_motor(engine))
    default_rocket.add_controller(controller)
    with pytest.raises(ValueError, match="time_overshoot=False"):
        Flight(
            rocket=default_rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            max_time=0.5,
        )
    # Solid-propulsion legacy equations of motion rejected.
    rocket = make_rocket(make_motor(engine))
    rocket.add_controller(controller)
    with pytest.raises(ValueError, match="solid_propulsion"):
        base_flight(
            rocket,
            equations_of_motion="solid_propulsion",
            simulation_mode="6 DOF",
        )
    # Engine-incompatible actuator limits are rejected at flight binding.
    bad_rocket = make_rocket(make_motor(engine))
    bad_rocket.add_controller(
        Controller(
            schedule_guidance,
            10.0,
            {"throttle": Actuator(limits=(0.1, 1.0))},
        )
    )
    with pytest.raises(ValueError, match="throttle"):
        base_flight(bad_rocket)

    # Legacy motors reject attached public controllers.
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
    legacy_rocket.add_controller(controller)
    with pytest.raises(ValueError, match="ThrottleableMotor"):
        base_flight(legacy_rocket)

    # Scripted flights expose throttle outputs only; controller-only outputs
    # are omitted from generic attribute collection and raise when accessed.
    scripted = base_flight(make_rocket(make_motor(engine)), throttle_profile=profile)
    assert scripted.controls is None
    assert scripted.throttle_profile is profile
    assert scripted.propulsion_source is profile
    assert scripted.controller_observed_variables is None
    scripted_attributes = get_instance_attributes(scripted)
    assert "throttle" in scripted_attributes
    for name in (
        "commanded_throttle",
        "gimbal_x",
        "gimbal_y",
        "commanded_gimbal_x",
        "commanded_gimbal_y",
        "control_log",
    ):
        assert name not in scripted_attributes
        with pytest.raises(ValueError, match="Controller-driven"):
            getattr(scripted, name)

    controlled_rocket = make_rocket(make_motor(engine))
    controlled_rocket.add_controller(controller)
    controlled = base_flight(controlled_rocket)
    controlled_attributes = get_instance_attributes(controlled)
    for name in (
        "throttle",
        "commanded_throttle",
        "gimbal_x",
        "gimbal_y",
        "commanded_gimbal_x",
        "commanded_gimbal_y",
        "control_log",
    ):
        assert name in controlled_attributes
    assert controlled.throttle_profile is None
    assert controlled.propulsion_source is controlled.controls
    assert controlled.controls.engine is engine
    assert controlled.control_log is not None
