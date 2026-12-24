"""Integration tests for WP5 touchdown detection and landing results."""

from __future__ import annotations

import contextlib
import io
import math
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pytest

from rocketpy import (
    Controller,
    EngineModel,
    Environment,
    Flight,
    LandingGear,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
)
from rocketpy.motors import SolidMotor
from rocketpy.simulation.landing import (
    LandingCriteria,
    LandingPad,
    airframe_axial_extent_body,
    foot_geometry,
)

matplotlib.use("Agg")

LOOSE = LandingCriteria(
    max_sink_rate=100.0,
    max_lateral_speed=100.0,
    max_tilt_deg=100.0,
    max_miss_distance=100.0,
)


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


def make_rocket(
    motor,
    *,
    orientation="tail_to_nose",
    center_of_mass_without_motor=0.5,
    **overrides,
):
    params = dict(
        radius=0.06,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.0,
        power_on_drag=0.0,
        center_of_mass_without_motor=center_of_mass_without_motor,
        coordinate_system_orientation=orientation,
    )
    params.update(overrides)
    rocket = Rocket(**params)
    rocket.add_motor(motor, position=0.0)
    return rocket


def make_env(**overrides):
    params = dict(
        latitude=0.0,
        longitude=0.0,
        elevation=0.0,
        date=(2024, 1, 1, 12),
        gravity=9.80665,
    )
    params.update(overrides)
    return Environment(**params)


def make_gear(**overrides):
    params = dict(
        n_legs=4,
        leg_length=0.7,
        foot_radius=0.2,
        mount_position=(0.0, 0.0, 0.5),
    )
    params.update(overrides)
    return LandingGear(**params)


def initial_com_for_geometry(rocket):
    """Return a profile (if needed) and the initial body-frame CoM z."""
    if isinstance(rocket.motor, ThrottleableMotor):
        profile = ThrottleProfile(
            rocket.motor.engine,
            [],
            usable_propellant=rocket.motor.usable_propellant,
        )
        com = rocket.center_of_mass_at(0.0, profile) * rocket._csys
        return profile, float(com)
    com = rocket.center_of_mass.get_value_opt(0.0) * rocket._csys
    return None, float(com)


def state_for_clearance(
    rocket,
    gear,
    *,
    clearance=0.0,
    ground=0.0,
    x=0.0,
    y=0.0,
    vx=0.0,
    vy=0.0,
    vz=0.0,
    quat=(1.0, 0.0, 0.0, 0.0),
):
    """Build an initial_solution with a prescribed minimum foot clearance."""
    profile, com = initial_com_for_geometry(rocket)
    _, altitudes = foot_geometry(
        gear,
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        quat,
        com,
    )
    z0 = ground + clearance - float(np.min(altitudes))
    return [
        0.0,
        x,
        y,
        z0,
        vx,
        vy,
        vz,
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
        0.0,
        0.0,
        0.0,
    ], profile


def run_throttleable_landing(
    rocket,
    gear,
    *,
    clearance,
    ground=0.0,
    env=None,
    profile=None,
    x=0.0,
    y=0.0,
    vx=0.0,
    vy=0.0,
    vz=0.0,
    quat=(1.0, 0.0, 0.0, 0.0),
    simulation_mode="3 DOF",
    **flight_overrides,
):
    env = make_env() if env is None else env
    rocket.add_landing_gear(gear)
    initial_solution, geometry_profile = state_for_clearance(
        rocket,
        gear,
        clearance=clearance,
        ground=ground,
        x=x,
        y=y,
        vx=vx,
        vy=vy,
        vz=vz,
        quat=quat,
    )
    if profile is None:
        profile = geometry_profile
    params = dict(
        rocket=rocket,
        environment=env,
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode=simulation_mode,
        initial_solution=initial_solution,
        landing_criteria=LOOSE,
        throttle_profile=profile,
        ode_solver="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    params.update(flight_overrides)
    return Flight(**params)


# ---------------------------------------------------------------------------
# Analytic trajectories and geometry
# ---------------------------------------------------------------------------


def test_dragless_freefall_matches_analytic_3dof_and_6dof():
    g = 9.80665
    expected_time = math.sqrt(2.0 * 10.0 / g)
    expected_vz = -math.sqrt(2.0 * g * 10.0)
    for mode in ("3 DOF", "6 DOF"):
        engine = make_engine()
        motor = make_motor(engine)
        rocket = make_rocket(motor)
        gear = make_gear()
        flight = run_throttleable_landing(
            rocket,
            gear,
            clearance=10.0,
            simulation_mode=mode,
            max_time=5.0,
        )
        landing = flight.landing
        assert landing.outcome == "touchdown"
        assert landing.success is True
        assert landing.touchdown_time == pytest.approx(expected_time, abs=1e-7)
        assert landing.touchdown_velocity[2] == pytest.approx(expected_vz, abs=1e-6)
        assert landing.sink_rate == pytest.approx(-expected_vz, abs=1e-6)
        assert landing.first_contact_leg == 0
        assert landing.contact_leg_indices == (0, 1, 2, 3)
        assert np.allclose(landing.foot_heights, 0.0, atol=1e-7)
        assert flight.t_final == pytest.approx(expected_time, abs=1e-7)
        assert np.allclose(flight.impact_state, flight.solution[-1][1:])
        assert flight.touchdown_event is landing.event


def test_constant_velocity_descent_matches_analytic():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    env = make_env(gravity=0.0)
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=10.0,
        env=env,
        vz=-2.0,
        max_time=6.0,
    )
    landing = flight.landing
    assert landing.outcome == "touchdown"
    assert landing.touchdown_time == pytest.approx(5.0, abs=1e-9)
    assert landing.touchdown_velocity[2] == pytest.approx(-2.0, abs=1e-9)
    assert landing.sink_rate == pytest.approx(2.0, abs=1e-9)
    assert landing.lateral_speed == pytest.approx(0.0, abs=1e-9)
    assert landing.success is True


def test_tilted_body_contacts_lowest_leg_first():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    points = [(0.4 * math.cos(angle), 0.4 * math.sin(angle), -0.7) for angle in angles]
    gear = LandingGear(leg_tip_positions_body=points)
    theta = math.radians(10.0)
    quat = (math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0)
    _, com = initial_com_for_geometry(rocket)
    _, initial_altitudes = foot_geometry(gear, [0.0] * 6, quat, com)
    lowest = int(np.argmin(initial_altitudes))
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=2.0,
        quat=quat,
        simulation_mode="6 DOF",
        max_time=5.0,
    )
    landing = flight.landing
    expected_time = math.sqrt(2.0 * 2.0 / 9.80665)
    assert landing.outcome == "touchdown"
    assert landing.touchdown_time == pytest.approx(expected_time, abs=1e-6)
    assert landing.first_contact_leg == lowest
    assert landing.contact_leg_indices == (lowest,)
    assert landing.foot_heights[lowest] == pytest.approx(0.0, abs=1e-6)
    assert np.all(landing.foot_heights[np.arange(3) != lowest] > 0.05)
    assert landing.tilt_deg == pytest.approx(10.0, abs=1e-6)
    assert landing.support_polygon_margin > 0.0
    assert landing.stable is True
    assert landing.success is True


def test_pad_height_elevation_and_miss_distance():
    g = 9.80665
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    env = make_env(elevation=100.0)
    pad = LandingPad(x=0.5, y=-0.4, height=0.0)
    flight_ground = run_throttleable_landing(
        rocket,
        gear,
        clearance=3.0,
        ground=100.0,
        env=env,
        x=0.7,
        y=-0.1,
        max_time=5.0,
        landing_pad=pad,
        landing_criteria=LandingCriteria(
            max_sink_rate=100.0,
            max_lateral_speed=100.0,
            max_tilt_deg=100.0,
            max_miss_distance=100.0,
        ),
    )
    landing_ground = flight_ground.landing
    expected_miss = math.hypot(0.7 - 0.5, -0.1 + 0.4)
    assert landing_ground.outcome == "touchdown"
    assert landing_ground.touchdown_time == pytest.approx(
        math.sqrt(2.0 * 3.0 / g), abs=1e-7
    )
    assert landing_ground.touchdown_position[:2] == pytest.approx((0.7, -0.1))
    assert landing_ground.miss_distance == pytest.approx(expected_miss, abs=1e-10)

    raised_motor = make_motor(make_engine())
    raised_rocket = make_rocket(raised_motor)
    raised_gear = make_gear()
    raised_pad = LandingPad(x=0.5, y=-0.4, height=1.5)
    flight_pad = run_throttleable_landing(
        raised_rocket,
        raised_gear,
        clearance=1.5,
        ground=101.5,
        env=env,
        x=0.7,
        y=-0.1,
        max_time=5.0,
        landing_pad=raised_pad,
        landing_criteria=LandingCriteria(
            max_sink_rate=100.0,
            max_lateral_speed=100.0,
            max_tilt_deg=100.0,
            max_miss_distance=100.0,
        ),
    )
    landing_pad = flight_pad.landing
    assert landing_pad.outcome == "touchdown"
    assert landing_pad.touchdown_time == pytest.approx(
        math.sqrt(2.0 * 1.5 / g), abs=1e-7
    )
    assert landing_pad.touchdown_position[2] == pytest.approx(
        100.0 + 1.5 + (landing_ground.touchdown_position[2] - 100.0),
        abs=1e-8,
    )
    assert landing_pad.miss_distance == pytest.approx(expected_miss, abs=1e-10)
    assert landing_pad.event.body_altitude == pytest.approx(
        landing_ground.event.body_altitude + 1.5, abs=1e-7
    )


def test_landing_away_from_pad_fails_miss_criterion():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    criteria = LandingCriteria(
        max_sink_rate=100.0,
        max_lateral_speed=100.0,
        max_tilt_deg=100.0,
        max_miss_distance=0.5,
    )
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=2.0,
        x=2.0,
        y=-1.5,
        max_time=5.0,
        landing_criteria=criteria,
    )
    landing = flight.landing
    assert landing.outcome == "touchdown"
    assert landing.miss_distance == pytest.approx(2.5, abs=1e-10)
    assert landing.criteria_results["miss_distance"] is False
    assert landing.criteria_results["sink_rate"] is True
    assert landing.criteria_margins["miss_distance"] == pytest.approx(-2.0)
    assert landing.stable is True
    assert landing.success is False


def test_coordinate_system_orientations_land_identically():
    results = []
    for orientation, sign in (("tail_to_nose", 1.0), ("nose_to_tail", -1.0)):
        engine = make_engine()
        motor = make_motor(engine)
        rocket = make_rocket(
            motor,
            orientation=orientation,
            center_of_mass_without_motor=0.5 * sign,
        )
        gear = make_gear()
        flight = run_throttleable_landing(
            rocket,
            gear,
            clearance=2.0,
            max_time=5.0,
        )
        results.append(flight.landing)
        assert flight.landing.outcome == "touchdown"
        assert flight.landing.success is True
    assert results[1].touchdown_time == pytest.approx(
        results[0].touchdown_time, abs=1e-10
    )
    assert results[1].touchdown_position == pytest.approx(
        results[0].touchdown_position, abs=1e-10
    )
    assert results[1].support_polygon_margin == pytest.approx(
        results[0].support_polygon_margin, abs=1e-10
    )


# ---------------------------------------------------------------------------
# Engine cut-off, propellant and controller behaviour
# ---------------------------------------------------------------------------


def test_engine_firing_at_contact_cuts_off_and_freezes():
    engine = make_engine(shutdown_delay_s=0.5)
    motor = make_motor(engine)
    rocket = make_rocket(motor, mass=40.0)
    gear = make_gear()
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 0.2), (0.05, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=0.6,
        profile=profile,
        vz=-2.0,
        max_time=2.0,
        continue_after_touchdown=True,
        time_overshoot=False,
        max_time_step=0.02,
    )
    landing = flight.landing
    touchdown = landing.touchdown_time
    frozen_z = landing.touchdown_state[2]
    assert landing.outcome == "touchdown"
    assert landing.engine_on_at_touchdown is True
    assert landing.engine_on_at_contact is True
    expected_remaining = 5.0 - 0.1 * touchdown
    assert landing.propellant_remaining == pytest.approx(expected_remaining, rel=1e-12)
    assert flight.propellant_exhausted is False
    assert flight.exhaustion_time is None
    assert flight.t_final == 2.0

    pre = float(np.nextafter(touchdown, -np.inf))
    assert float(flight.net_thrust(pre)) == pytest.approx(200.0, abs=1e-6)
    assert float(flight.throttle(pre)) == pytest.approx(0.2)
    assert float(flight.engine_on(pre)) == 1.0
    assert float(flight.mass_flow_rate(pre)) == pytest.approx(0.1)
    for time in (touchdown, touchdown + 0.1, 1.0, 2.0):
        assert float(flight.net_thrust(time)) == 0.0
        assert float(flight.throttle(time)) == 0.0
        assert float(flight.engine_on(time)) == 0.0
        assert float(flight.mass_flow_rate(time)) == 0.0
        assert float(flight.propellant_mass(time)) == pytest.approx(
            landing.propellant_remaining, abs=1e-12
        )
        assert float(flight.vehicle_mass(time)) == pytest.approx(
            flight.vehicle_mass(landing.touchdown_time), abs=1e-12
        )
        assert float(flight.z(time)) == pytest.approx(frozen_z, abs=1e-9)
    assert float(flight.z(2.0)) == pytest.approx(frozen_z, abs=1e-9)


def test_controller_contact_cutoff_and_no_post_contact_ticks():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor, mass=40.0)
    gear = make_gear()
    rocket.add_landing_gear(gear)
    calls = []

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        calls.append(time)
        controls.ignition = 1.0
        controls.throttle = 0.2
        controls.gimbal_x = 0.01
        controls.gimbal_y = -0.01
        return None

    rocket.add_controller(Controller(guidance, 10.0, {}, name="Landing"))
    initial_solution, _ = state_for_clearance(rocket, gear, clearance=0.6, vz=-2.0)
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        initial_solution=initial_solution,
        max_time=2.0,
        landing_criteria=LOOSE,
        continue_after_touchdown=True,
        time_overshoot=False,
        max_time_step=0.02,
        ode_solver="DOP853",
        rtol=1e-10,
        atol=1e-12,
    )
    landing = flight.landing
    touchdown = landing.touchdown_time
    log = flight.control_log
    assert landing.outcome == "touchdown"
    assert landing.engine_on_at_touchdown is True
    assert landing.propellant_remaining == pytest.approx(
        5.0 - 0.1 * touchdown, rel=1e-10
    )
    assert calls
    assert max(calls) < touchdown
    assert log["time"].max() < touchdown
    assert log["time"].max() == pytest.approx(0.2, abs=1e-12)
    assert np.all(np.diff(log["time"]) > 0.0)
    assert flight.t_final == 2.0
    assert flight.propellant_exhausted is False
    assert flight.exhaustion_time is None
    assert flight.propulsion_source.boundaries == pytest.approx((touchdown,))
    assert flight.propulsion_source.last_on_time == pytest.approx(touchdown)
    segments = flight.propulsion_source.on_segments
    assert len(segments) == 1
    assert segments[0][1] == pytest.approx(touchdown)
    assert segments[0][2] == pytest.approx(0.2)
    pre = float(np.nextafter(touchdown, -np.inf))
    assert float(flight.engine_on(pre)) == 1.0
    assert float(flight.net_thrust(pre)) > 199.0
    for time in (touchdown, touchdown + 0.1, 2.0):
        assert float(flight.engine_on(time)) == 0.0
        assert float(flight.throttle(time)) == 0.0
        assert float(flight.net_thrust(time)) == 0.0
        assert float(flight.propellant_mass(time)) == pytest.approx(
            landing.propellant_remaining, abs=1e-12
        )
        assert float(flight.z(time)) == pytest.approx(
            landing.touchdown_state[2], abs=1e-9
        )


def test_exhaustion_before_touchdown_and_after_cutoff():
    # Exhaustion at 0.5 s, well before touchdown.
    engine = make_engine()
    motor = make_motor(
        engine,
        propellant_initial_mass=0.55,
        propellant_residual_mass=0.5,
    )
    rocket = make_rocket(motor)
    gear = make_gear()
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 0.2)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=3.0,
        profile=profile,
        vz=-4.0,
        max_time=2.0,
    )
    landing = flight.landing
    assert landing.outcome == "touchdown"
    assert landing.touchdown_time > 0.5
    assert landing.engine_on_at_touchdown is False
    assert landing.propellant_remaining == pytest.approx(0.5, abs=1e-10)
    assert flight.exhaustion_time == pytest.approx(0.5, abs=1e-9)
    assert flight.propellant_exhausted is True

    # Scheduled exhaustion at 1.0 s lies beyond contact: the cut-off wins.
    engine_after = make_engine()
    motor_after = make_motor(
        engine_after,
        propellant_initial_mass=0.6,
        propellant_residual_mass=0.5,
    )
    rocket_after = make_rocket(motor_after, mass=40.0)
    gear_after = make_gear()
    profile_after = ThrottleProfile.from_commands(
        [(0.0, True, 0.2)],
        engine_after,
        usable_propellant=motor_after.usable_propellant,
    )
    flight_after = run_throttleable_landing(
        rocket_after,
        gear_after,
        clearance=0.5,
        profile=profile_after,
        vz=-2.0,
        max_time=3.0,
        continue_after_touchdown=True,
    )
    landing_after = flight_after.landing
    touchdown = landing_after.touchdown_time
    assert touchdown < 1.0
    assert landing_after.outcome == "touchdown"
    assert landing_after.engine_on_at_touchdown is True
    assert landing_after.propellant_remaining == pytest.approx(
        0.6 - 0.1 * touchdown, rel=1e-10
    )
    assert flight_after.exhaustion_time is None
    assert flight_after.propellant_exhausted is False
    assert float(flight_after.propellant_mass(3.0)) == pytest.approx(
        landing_after.propellant_remaining, abs=1e-12
    )


def test_dry_tanks_evaluate_geometry_and_criteria():
    engine = make_engine()
    motor = make_motor(
        engine,
        propellant_initial_mass=0.5,
        propellant_residual_mass=0.5,
    )
    rocket = make_rocket(motor)
    gear = make_gear()
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=1.0,
        max_time=5.0,
        landing_criteria=LandingCriteria(),
    )
    landing = flight.landing
    assert landing.outcome == "touchdown"
    assert landing.engine_on_at_touchdown is False
    assert landing.propellant_remaining == pytest.approx(0.5)
    assert landing.stable is True
    assert landing.tip_over is False
    assert landing.support_polygon_margin > 0.0
    assert landing.tilt_deg == pytest.approx(0.0)
    assert landing.miss_distance == pytest.approx(0.0)
    assert landing.first_contact_leg == 0
    assert landing.contact_leg_indices == (0, 1, 2, 3)
    assert landing.event.kind == "touchdown"
    assert np.allclose(landing.foot_heights, 0.0, atol=1e-7)
    assert landing.criteria_results == {
        "sink_rate": False,
        "lateral_speed": True,
        "tilt_deg": True,
        "miss_distance": True,
    }
    assert landing.criteria_margins["sink_rate"] < 0.0
    assert landing.success is False

    dry_motor = make_motor(
        make_engine(),
        propellant_initial_mass=0.5,
        propellant_residual_mass=0.5,
    )
    dry_rocket = make_rocket(dry_motor)
    loose_flight = run_throttleable_landing(
        dry_rocket,
        make_gear(),
        clearance=1.0,
        max_time=5.0,
        landing_criteria=LOOSE,
    )
    assert loose_flight.landing.outcome == "touchdown"
    assert loose_flight.landing.support_polygon_margin > 0.0
    assert loose_flight.landing.success is True


# ---------------------------------------------------------------------------
# Static stability, crash geometry and event arming
# ---------------------------------------------------------------------------


def test_static_tip_over_boundary_matches_support_polygon_hand_calc():
    cases = [
        ([(0.0, 0.0, -0.4), (0.4, 0.0, -0.4), (0.0, 0.4, -0.4)], 0.0),
        ([(0.1, 0.0, -0.4), (0.5, 0.0, -0.4), (0.1, 0.4, -0.4)], -0.1),
    ]
    for points, expected_margin in cases:
        engine = make_engine()
        motor = make_motor(engine)
        rocket = make_rocket(motor)
        gear = LandingGear(leg_tip_positions_body=points)
        flight = run_throttleable_landing(
            rocket,
            gear,
            clearance=0.2,
            max_time=5.0,
        )
        landing = flight.landing
        assert landing.outcome == "touchdown"
        assert landing.support_polygon_margin == pytest.approx(
            expected_margin, abs=1e-12
        )
        assert landing.stable is False
        assert landing.tip_over is True
        assert landing.criteria_passed is True
        assert landing.success is False
        assert np.allclose(landing.foot_heights, 0.0, atol=1e-7)


def test_body_impact_and_body_foot_tie():
    probe_motor = make_motor(make_engine())
    probe_rocket = make_rocket(probe_motor)
    probe_gear = make_gear(leg_length=0.7, foot_radius=0.4)
    probe_rocket.add_landing_gear(probe_gear)
    aft, _ = airframe_axial_extent_body(probe_rocket)
    mount_z = probe_gear.mount_position[2]
    tie_length = mount_z - aft + probe_rocket.radius
    g = 9.80665

    def run(leg_length):
        engine = make_engine()
        motor = make_motor(engine)
        rocket = make_rocket(motor)
        gear = make_gear(leg_length=leg_length, foot_radius=0.4)
        return run_throttleable_landing(
            rocket,
            gear,
            clearance=2.0,
            max_time=5.0,
        )

    tie_flight = run(tie_length)
    tie = tie_flight.landing
    tie_time = math.sqrt(2.0 * 2.0 / g)
    assert tie.outcome == "body_impact"
    assert tie.touchdown_time is None
    assert tie.touchdown_state is None
    assert tie.touchdown_position is None
    assert tie.touchdown_velocity is None
    assert tie.first_contact_leg is None
    assert tie.contact_leg_indices == ()
    assert tie.body_impact_time == pytest.approx(tie_time, abs=1e-6)
    assert tie.body_impact_state is not None
    assert tie.event.kind == "body_impact"
    assert tie.event.first_contact_leg is None
    assert tie.event.body_altitude == pytest.approx(0.0, abs=1e-6)
    assert np.allclose(tie.foot_heights, 0.0, atol=1e-6)
    assert tie.success is False
    assert tie_flight.touchdown_event is tie.event

    short_flight = run(tie_length - 0.1)
    short = short_flight.landing
    assert short.outcome == "body_impact"
    assert short.body_impact_time == pytest.approx(math.sqrt(2.0 * 1.9 / g), abs=1e-6)
    assert np.allclose(short.foot_heights, 0.1, atol=1e-6)
    assert short.first_contact_leg is None
    assert short.success is False

    long_flight = run(tie_length + 0.1)
    long = long_flight.landing
    assert long.outcome == "touchdown"
    assert long.touchdown_time == pytest.approx(tie_time, abs=1e-6)
    assert long.first_contact_leg == 0
    assert long.event.body_altitude == pytest.approx(0.1, abs=1e-6)
    assert long.success is True


def test_touchdown_arming_requires_free_flight_above_ground():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=0.0,
        vz=4.0,
        max_time=2.0,
    )
    expected_return = 2.0 * 4.0 / 9.80665
    assert flight.landing.outcome == "touchdown"
    assert flight.landing.touchdown_time == pytest.approx(expected_return, abs=1e-7)
    assert flight._touchdown_armed is True

    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    resting = run_throttleable_landing(
        rocket,
        gear,
        clearance=0.0,
        max_time=0.2,
    )
    assert resting._touchdown_armed is False
    assert resting.landing.outcome == "no_touchdown"
    assert resting.landing.touchdown_time is None
    assert resting.landing.success is False


def test_rail_launch_gear_lands_after_free_flight():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    rocket.add_landing_gear(gear)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (0.1, False, 0.0)],
        engine,
        usable_propellant=motor.usable_propellant,
    )
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=0.5,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        max_time=10.0,
        landing_criteria=LOOSE,
        throttle_profile=profile,
        ode_solver="DOP853",
        time_overshoot=False,
        max_time_step=0.01,
        rtol=1e-9,
        atol=1e-11,
    )
    assert 0.0 < flight.out_of_rail_time < flight.landing.touchdown_time
    assert flight.landing.outcome == "touchdown"
    assert flight._touchdown_armed is True
    assert flight.landing.success is True


def test_parachute_descent_phase_triggers_touchdown():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    rocket.add_landing_gear(gear)
    profile = ThrottleProfile(engine, [], usable_propellant=motor.usable_propellant)
    rocket.add_parachute(
        name="chute",
        cd_s=2.0,
        trigger=("time", 0.1),
        sampling_rate=100,
        lag=0,
    )
    initial_solution, _ = state_for_clearance(rocket, gear, clearance=5.0)
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        initial_solution=initial_solution,
        max_time=10.0,
        landing_criteria=LOOSE,
        throttle_profile=profile,
        ode_solver="DOP853",
        time_overshoot=False,
        rtol=1e-9,
        atol=1e-11,
    )
    assert [(time, chute.name) for time, chute in flight.parachute_events] == [
        (0.1, "chute")
    ]
    assert flight.landing.outcome == "touchdown"
    assert flight.landing.touchdown_time > 0.1
    assert flight.landing.success is True
    freefall_speed = math.sqrt(2.0 * 9.80665 * 5.0)
    assert abs(flight.landing.touchdown_velocity[2]) < freefall_speed


def test_no_touchdown_result_and_report(tmp_path):
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    gear = make_gear()
    flight = run_throttleable_landing(
        rocket,
        gear,
        clearance=100.0,
        max_time=0.2,
    )
    landing = flight.landing
    assert landing.outcome == "no_touchdown"
    assert landing.touchdown_time is None
    assert landing.touchdown_state is None
    assert landing.touchdown_position is None
    assert landing.touchdown_velocity is None
    assert landing.body_impact_time is None
    assert landing.body_impact_state is None
    assert landing.first_contact_leg is None
    assert landing.contact_leg_indices == ()
    assert landing.support_polygon_margin is None
    assert landing.sink_rate is None
    assert landing.tip_over is None
    assert landing.stable is False
    assert landing.success is False
    assert landing.event is None
    assert flight.touchdown_event is None
    assert set(landing.criteria_margins.values()) == {None}
    assert set(landing.criteria_results.values()) == {False}

    for name, method in (
        ("final", flight.plots.landing.final_approach),
        ("throttle", flight.plots.landing.throttle),
    ):
        path = tmp_path / f"no_touch_{name}.png"
        method(filename=str(path))
        assert path.is_file() and path.stat().st_size > 0
    with pytest.raises(ValueError, match="No landing contact"):
        flight.plots.landing.support_polygon(
            filename=str(tmp_path / "no_touch_poly.png")
        )
    with pytest.raises(ValueError, match="Controller"):
        flight.plots.landing.gimbal(filename=str(tmp_path / "no_touch_gimbal.png"))
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        flight.prints.landing.all()
    text = buffer.getvalue()
    assert "Outcome: no_touchdown" in text
    assert "N/A" in text
    plt.close("all")


# ---------------------------------------------------------------------------
# Legacy path and validation/report smoke
# ---------------------------------------------------------------------------


def make_solid_motor(burn_time=1.0):
    return SolidMotor(
        thrust_source=[
            (0.0, 0.0),
            (0.01, 20.0),
            (burn_time - 0.01, 20.0),
            (burn_time, 0.0),
        ],
        burn_time=burn_time,
        dry_mass=1.0,
        dry_inertia=(0.0, 0.0, 0.0),
        center_of_dry_mass_position=0.1,
        grain_number=1,
        grain_separation=0.0,
        grain_density=1800.0,
        grain_outer_radius=0.03,
        grain_initial_inner_radius=0.015,
        grain_initial_height=0.12,
        nozzle_radius=0.02,
        throat_radius=0.01,
        grains_center_of_mass_position=0.0,
        nozzle_position=0.0,
    )


def make_legacy_rocket(motor, *, drag=0.0):
    rocket = Rocket(
        radius=0.06,
        mass=12.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=drag,
        power_on_drag=drag,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.0)
    return rocket


def test_legacy_firing_cutoff_and_frozen_continue_phase():
    motor = make_solid_motor(burn_time=1.0)
    rocket = make_legacy_rocket(motor)
    gear = make_gear()
    rocket.add_landing_gear(gear)
    initial_solution, _ = state_for_clearance(rocket, gear, clearance=0.5, vz=-2.0)
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        initial_solution=initial_solution,
        max_time=1.0,
        landing_criteria=LOOSE,
        continue_after_touchdown=True,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    landing = flight.landing
    touchdown = landing.touchdown_time
    assert landing.outcome == "touchdown"
    assert touchdown < motor.burn_out_time
    assert landing.engine_on_at_touchdown is True
    assert 0.0 < landing.propellant_remaining < motor.propellant_initial_mass
    assert landing.success is True
    assert flight.t_final == 1.0
    assert flight.z(1.0) == pytest.approx(landing.touchdown_state[2], abs=1e-9)
    assert flight.vz(1.0) == pytest.approx(landing.touchdown_state[5], abs=1e-9)
    pre = float(np.nextafter(touchdown, -np.inf))
    assert float(flight.net_thrust(pre)) == pytest.approx(20.0, abs=1e-4)
    for time in (touchdown, touchdown + 0.05, 0.5, 1.0):
        assert float(flight.net_thrust(time)) == 0.0
    times = np.linspace(touchdown, 1.0, 25)
    assert np.max(np.abs(flight.net_thrust(times))) == 0.0


def test_legacy_no_gear_impact_path_unchanged():
    motor = make_solid_motor(burn_time=0.21)
    rocket = make_legacy_rocket(motor, drag=0.5)
    initial_solution = [
        0.0,
        0.0,
        0.0,
        10.0,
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
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        initial_solution=initial_solution,
        max_time=5.0,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    assert flight.landing is None
    assert flight.touchdown_event is None
    assert flight.t_final < 5.0
    assert flight.impact_state.shape[0] >= 7
    assert abs(flight.impact_state[2]) < 0.05
    assert flight.x_impact == pytest.approx(0.0)
    assert flight.impact_velocity < 0.0


def test_validation_errors():
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor)
    profile = ThrottleProfile(engine, [], usable_propellant=motor.usable_propellant)
    base = dict(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        throttle_profile=profile,
        max_time=0.1,
    )
    with pytest.raises(ValueError, match="LandingGear"):
        Flight(**base, landing_criteria=LandingCriteria())
    with pytest.raises(ValueError, match="LandingGear"):
        Flight(**base, landing_pad=LandingPad())
    with pytest.raises(ValueError, match="LandingGear"):
        Flight(**base, continue_after_touchdown=True)

    geared_motor = make_motor(make_engine())
    geared_rocket = make_rocket(geared_motor)
    geared_rocket.add_landing_gear(make_gear())
    geared_profile = ThrottleProfile(
        geared_motor.engine, [], usable_propellant=geared_motor.usable_propellant
    )
    geared_base = dict(
        rocket=geared_rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        throttle_profile=geared_profile,
        max_time=0.1,
    )
    with pytest.raises(TypeError, match="LandingCriteria"):
        Flight(**geared_base, landing_criteria=object())
    with pytest.raises(TypeError, match="LandingPad"):
        Flight(**geared_base, landing_pad=object())


def test_plots_and_prints_smoke_for_controller_touchdown(tmp_path):
    engine = make_engine()
    motor = make_motor(engine)
    rocket = make_rocket(motor, mass=40.0)
    gear = make_gear()
    rocket.add_landing_gear(gear)

    def guidance(
        time,
        sampling_rate,
        state_vector,
        state_history,
        observed_variables,
        controls,
    ):
        controls.ignition = 1.0
        controls.throttle = 0.2
        controls.gimbal_x = 0.01
        controls.gimbal_y = -0.01
        return None

    rocket.add_controller(Controller(guidance, 10.0, {}, name="Landing"))
    initial_solution, _ = state_for_clearance(rocket, gear, clearance=0.6, vz=-2.0)
    flight = Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="3 DOF",
        initial_solution=initial_solution,
        max_time=1.0,
        landing_criteria=LOOSE,
        continue_after_touchdown=True,
        time_overshoot=False,
        max_time_step=0.02,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )
    assert flight.landing.outcome == "touchdown"
    for name, method in (
        ("final", flight.plots.landing.final_approach),
        ("throttle", flight.plots.landing.throttle),
        ("gimbal", flight.plots.landing.gimbal),
        ("polygon", flight.plots.landing.support_polygon),
    ):
        path = Path(tmp_path) / f"{name}.png"
        method(filename=str(path))
        assert path.is_file() and path.stat().st_size > 0
    flight.plots.landing.all()
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        flight.prints.landing.all()
    text = buffer.getvalue()
    assert "Outcome: touchdown" in text
    assert "Success:" in text
    assert "Support polygon margin:" in text
    assert "Landing Criteria Checks" in text
    assert "miss_distance" in text
    plt.close("all")
