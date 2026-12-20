"""Integration tests for WP4 thrust vector control and RCS physics."""

import math

import numpy as np
import pytest

from rocketpy import (
    Actuator,
    Controller,
    EngineModel,
    Environment,
    Flight,
    RCS,
    Rocket,
    ThrottleableMotor,
)
from rocketpy.control.tvc import gimbal_moment_body, thrust_direction
from rocketpy.mathutils.vector_matrix import Matrix, Vector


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
        latitude=0.0, longitude=0.0, elevation=0.0, date=(2024, 1, 1, 12)
    )


def initial_state_at(z0=1000.0):
    # Flight.initial_solution format: [t, x, y, z, vx, vy, vz,
    #                                  e0, e1, e2, e3, w1, w2, w3].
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


def static_state(z=500.0, vz=20.0, omega=(0.1, -0.05, 0.02)):
    """An upright free-flight state for direct RHS evaluation."""
    return [
        0.0,
        0.0,
        z,
        0.0,
        0.0,
        vz,
        1.0,
        0.0,
        0.0,
        0.0,
        omega[0],
        omega[1],
        omega[2],
    ]


def fly_guided_flight(
    engine, delta, throttle=0.6, rate=10.0, rcs=None, **rocket_kwargs
):
    """Fly a 6-DOF controller flight with constant gimbal command ``delta``."""
    motor = make_motor(engine)
    rocket = make_rocket(motor, **rocket_kwargs)
    if rcs is not None:
        rocket.add_rcs(rcs)

    delta_x, delta_y = delta

    def guidance(time, sampling_rate, state_vector, state_history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = throttle
        controls.gimbal_x = delta_x
        controls.gimbal_y = delta_y
        return None

    rocket.add_controller(Controller(guidance, rate, {}, name="TVC-static"))
    return Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="6 DOF",
        time_overshoot=False,
        max_time=0.5,
        max_time_step=0.01,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )


def recover_gimbal_moment(flight_gimbal, flight_axial, t, u, delta):
    """Recover the gimbal moment from two 6-DOF RHS evaluations.

    Two otherwise-identical flights differ only in commanded gimbal, so at a
    shared state and time:

        I_CM @ (w_dot_gimbal - w_dot_axial) = M_gimbal + (dF ^ r_cm)

    where ``dF`` is the thrust-vector difference.  Rearranged, this recovers
    ``M_gimbal`` to numerical precision.  Returns ``(recovered, expected)``
    vectors plus the shared ``net_thrust``.
    """
    rocket = flight_gimbal.rocket
    source = flight_gimbal.propulsion_source
    net_thrust = flight_gimbal._propulsion_at(t, u[2])[0]
    com_to_cdm = rocket.com_to_cdm_at(t, source)
    total_mass = rocket.total_mass_at(t, source)
    inertia_tensor = rocket.get_inertia_tensor_at_time(t, source)

    r_cm = Vector([0, 0, -com_to_cdm])
    h = (r_cm.cross_matrix @ -r_cm.cross_matrix) * total_mass
    i_cm = inertia_tensor - h

    direction = thrust_direction(*delta)
    force_gimbal = Vector(
        [
            net_thrust * direction[0],
            net_thrust * direction[1],
            net_thrust * direction[2],
        ]
    )
    delta_force = force_gimbal - Vector([0, 0, net_thrust])

    w_dot_gimbal = Vector(flight_gimbal.u_dot_generalized(t, u)[10:13])
    w_dot_axial = Vector(flight_axial.u_dot_generalized(t, u)[10:13])
    delta_w_dot = w_dot_gimbal - w_dot_axial

    moment_recovered = (i_cm @ delta_w_dot) - (delta_force ^ r_cm)
    moment_expected = Vector(
        gimbal_moment_body(
            com_to_cdm - rocket.gimbal_pivot_to_cdm,
            (force_gimbal.x, force_gimbal.y, force_gimbal.z),
        )
    )
    return moment_recovered, moment_expected, net_thrust


def test_static_gimbal_moment_equals_r_cross_f():
    """The gimbal moment about the CoM equals (r_pivot - r_cm) x F exactly."""
    engine = make_engine()
    delta = (0.05, -0.03)
    flight_gimbal = fly_guided_flight(
        engine, delta, power_on_drag=0.0, power_off_drag=0.0
    )
    flight_axial = fly_guided_flight(
        engine, (0.0, 0.0), power_on_drag=0.0, power_off_drag=0.0
    )
    moment_recovered, moment_expected, net_thrust = recover_gimbal_moment(
        flight_gimbal, flight_axial, 0.3, static_state(), delta
    )
    assert net_thrust > 0.0
    assert moment_recovered.x == pytest.approx(moment_expected.x, abs=1e-9)
    assert moment_recovered.y == pytest.approx(moment_expected.y, abs=1e-9)
    assert moment_recovered.z == pytest.approx(moment_expected.z, abs=1e-9)
    # The recovered moment is non-trivial (not vacuously zero).
    assert abs(moment_recovered.x) > 1e-3 or abs(moment_recovered.y) > 1e-3


def test_gimbal_moment_scales_with_pivot_offset():
    """Moving the gimbal pivot changes the moment by the predicted arm."""
    engine = make_engine()
    delta = (0.06, 0.0)
    base = make_motor(engine, nozzle_position=-0.5, gimbal_pivot_position=-0.5)
    shifted = make_motor(engine, nozzle_position=-0.5, gimbal_pivot_position=-0.3)
    assert base.gimbal_pivot_position == -0.5
    assert shifted.gimbal_pivot_position == -0.3

    def build(motor, delta_cmd):
        rocket = make_rocket(motor, power_on_drag=0.0, power_off_drag=0.0)

        def guidance(time, sampling_rate, state, history, observed, controls):
            controls.ignition = 1.0
            controls.throttle = 0.6
            controls.gimbal_x = delta_cmd[0]
            controls.gimbal_y = delta_cmd[1]
            return None

        rocket.add_controller(Controller(guidance, 10.0, {}, name="pivot"))
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            time_overshoot=False,
            max_time=0.5,
            max_time_step=0.01,
            initial_solution=initial_state_at(1000.0),
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )

    u = static_state()
    t = 0.3
    axial = build(base, (0.0, 0.0))
    flight_base = build(base, delta)
    flight_shift = build(shifted, delta)
    m_base, _, net_thrust = recover_gimbal_moment(flight_base, axial, t, u, delta)
    m_shift, _, _ = recover_gimbal_moment(flight_shift, axial, t, u, delta)

    direction = thrust_direction(*delta)
    force = Vector(
        [
            net_thrust * direction[0],
            net_thrust * direction[1],
            net_thrust * direction[2],
        ]
    )
    # M = (com_to_cdm - gimbal_pivot_to_cdm, 0, 0) x F, so shifting the pivot
    # changes the moment by gimbal_moment_body(dz_base - dz_shifted, F).
    arm_base = flight_base.rocket.gimbal_pivot_to_cdm
    arm_shift = flight_shift.rocket.gimbal_pivot_to_cdm
    predicted_change = Vector(
        gimbal_moment_body(arm_base - arm_shift, (force.x, force.y, force.z))
    )
    actual_change = m_shift - m_base
    assert actual_change.x == pytest.approx(predicted_change.x, abs=1e-9)
    assert actual_change.y == pytest.approx(predicted_change.y, abs=1e-9)


def test_3dof_gimbal_rotates_thrust_force():
    """In 3-DOF the gimbal rotates the thrust force vector (no moments)."""
    engine = make_engine()
    delta = (0.1, 0.0)

    def build(delta_cmd):
        rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)

        def guidance(time, sampling_rate, state, history, observed, controls):
            controls.ignition = 1.0
            controls.throttle = 0.6
            controls.gimbal_x = delta_cmd[0]
            controls.gimbal_y = delta_cmd[1]
            return None

        rocket.add_controller(Controller(guidance, 10.0, {}, name="3dof-tilt"))
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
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

    flight_gimbal = build(delta)
    flight_axial = build((0.0, 0.0))
    # The deflected flight genuinely diverges from the axial one.
    assert not np.array_equal(flight_gimbal.solution, flight_axial.solution)

    t = 0.3
    u = static_state()
    e = u[6:10]
    k_transpose = Matrix.transformation(e).transpose
    total_mass = flight_gimbal.rocket.total_mass_at(t, flight_gimbal.propulsion_source)
    net_thrust = flight_gimbal._propulsion_at(t, u[2])[0]

    v_dot_gimbal = Vector(flight_gimbal.u_dot_generalized_3dof(t, u)[3:6])
    v_dot_axial = Vector(flight_axial.u_dot_generalized_3dof(t, u)[3:6])
    delta_v_dot = v_dot_gimbal - v_dot_axial
    # weight and drag cancel in the difference; recover the thrust delta.
    delta_force = total_mass * (k_transpose @ delta_v_dot)

    direction = thrust_direction(*delta)
    expected = Vector(
        [
            net_thrust * direction[0],
            net_thrust * direction[1],
            net_thrust * direction[2] - net_thrust,
        ]
    )
    assert delta_force.x == pytest.approx(expected.x, abs=1e-9)
    assert delta_force.y == pytest.approx(expected.y, abs=1e-9)
    assert delta_force.z == pytest.approx(expected.z, abs=1e-9)


def test_gimbal_magnitude_preserved_and_zero_thrust_inert():
    """|F| is preserved by rotation, and zero thrust has no gimbal effect."""
    engine = make_engine()
    flight = fly_guided_flight(engine, (0.1, -0.08))
    t = 0.3
    u = static_state()
    z = u[2]
    net_thrust = flight._propulsion_at(t, z)[0]

    # The rotated thrust vector keeps the commanded magnitude exactly.
    thrust_vector = flight._thrust_vector_at(t, net_thrust)
    assert abs(thrust_vector) == pytest.approx(net_thrust, rel=1e-12)

    # Zero thrust short-circuits to the axial vector regardless of gimbal.
    assert flight._thrust_vector_at(t, 0.0) == Vector([0, 0, 0.0])


def _fly_simple(engine, guidance, mode="6 DOF", **rocket_kwargs):
    rocket = make_rocket(make_motor(engine), **rocket_kwargs)
    rocket.add_controller(Controller(guidance, 10.0, {}, name="bit"))
    return Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode=mode,
        time_overshoot=False,
        max_time=0.6,
        max_time_step=0.01,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )


def test_centered_gimbal_command_is_bit_identical_to_no_gimbal():
    """A centered gimbal channel does not perturb the trajectory at all."""
    engine = make_engine()

    def with_centered_gimbal(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.6
        controls.gimbal_x = 0.0
        controls.gimbal_y = 0.0
        return None

    def without_gimbal(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.6
        return None

    flight_a = _fly_simple(engine, with_centered_gimbal)
    flight_b = _fly_simple(engine, without_gimbal)
    assert np.array_equal(flight_a.solution, flight_b.solution)
    assert np.array_equal(
        flight_a.control_log["achieved_gimbal_x"],
        flight_b.control_log["achieved_gimbal_x"],
    )


def _fly_rail(engine, guidance):
    """Fly from the default ground state so a real rail phase exists."""
    rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)
    rocket.add_controller(Controller(guidance, 10.0, {}, name="rail"))
    return Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="6 DOF",
        time_overshoot=False,
        max_time=0.6,
        max_time_step=0.01,
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )


def test_gimbal_during_rail_phase_is_inert():
    """Rail equations ignore the gimbal; a rail-only deflection is invisible."""
    engine = make_engine()
    switch = 0.1

    def gimbal_during_rail(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.6
        controls.gimbal_x = 0.3 if time < switch - 1e-9 else 0.0
        return None

    def no_gimbal(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.6
        return None

    flight_a = _fly_rail(engine, gimbal_during_rail)
    flight_b = _fly_rail(engine, no_gimbal)
    # The deflection window must lie entirely inside the rail phase.
    assert flight_a.out_of_rail_time > switch
    assert flight_a.controls.achieved_gimbal_at(0.05)[0] == pytest.approx(0.3)
    assert np.array_equal(flight_a.solution, flight_b.solution)


def test_gimbal_has_zero_authority_when_engine_off():
    """With no thrust the rotated thrust vector and moment both vanish."""
    engine = make_engine()

    def deflected_engine_off(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 0.0
        controls.throttle = 0.6
        controls.gimbal_x = 0.2
        controls.gimbal_y = -0.1
        return None

    def centered_engine_off(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 0.0
        controls.throttle = 0.6
        return None

    flight_a = _fly_simple(engine, deflected_engine_off)
    flight_b = _fly_simple(engine, centered_engine_off)
    assert np.all(flight_a.control_log["engine_on"] == 0.0)
    assert np.array_equal(flight_a.solution, flight_b.solution)


def initial_state_with_omega(z0=1000.0, omega=(0.4, -0.3, 0.2)):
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
        omega[0],
        omega[1],
        omega[2],
    ]


def _omega_mag(row):
    # Solution rows are [t, x, y, z, vx, vy, vz, e0..e3, w1..w3].
    return float(np.linalg.norm(np.asarray(row[11:14], dtype=float)))


def _tilt_deg(row):
    e0, e1, e2, e3 = np.asarray(row[7:11], dtype=float)
    body_z_dot_up = 1.0 - 2.0 * (e1**2 + e2**2)
    return float(np.degrees(np.arccos(np.clip(body_z_dot_up, -1.0, 1.0))))


def test_rcs_torque_is_clipped_to_configured_authority():
    """An over-limit RCS command is applied clipped, as a pure moment."""
    engine = make_engine()

    def build(with_rcs):
        rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)
        if with_rcs:
            rocket.add_rcs(RCS(max_torque=(1.0, 2.0, 3.0)))

        def guidance(time, sampling_rate, state, history, observed, controls):
            controls.ignition = 1.0
            controls.throttle = 0.6
            controls.rcs_torque = (10.0, -10.0, 10.0)  # beyond the limits
            return None

        rocket.add_controller(Controller(guidance, 10.0, {}, name="rcs-clip"))
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            time_overshoot=False,
            max_time=0.5,
            max_time_step=0.01,
            initial_solution=initial_state_at(1000.0),
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )

    flight_rcs = build(True)
    flight_ref = build(False)
    t = 0.3
    u = static_state()

    w_dot_rcs = Vector(flight_rcs.u_dot_generalized(t, u)[10:13])
    w_dot_ref = Vector(flight_ref.u_dot_generalized(t, u)[10:13])
    delta_w_dot = w_dot_rcs - w_dot_ref

    rocket = flight_rcs.rocket
    source = flight_rcs.propulsion_source
    com_to_cdm = rocket.com_to_cdm_at(t, source)
    total_mass = rocket.total_mass_at(t, source)
    inertia_tensor = rocket.get_inertia_tensor_at_time(t, source)
    r_cm = Vector([0, 0, -com_to_cdm])
    i_cm = inertia_tensor - (r_cm.cross_matrix @ -r_cm.cross_matrix) * total_mass

    # RCS adds a pure moment (no force), so I_CM @ dw_dot == applied torque.
    applied = i_cm @ delta_w_dot
    assert applied.x == pytest.approx(1.0, abs=1e-9)
    assert applied.y == pytest.approx(-2.0, abs=1e-9)
    assert applied.z == pytest.approx(3.0, abs=1e-9)


def test_rcs_coast_attitude_hold_prevents_tumble():
    """A PD RCS law holds attitude through an engine-off coast without tumbling."""
    engine = make_engine()

    def pd_guidance(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 0.0  # pure coast
        e = state[6:10]
        omega = Vector(state[10:13])
        body_z = Vector(
            [
                2 * (e[1] * e[3] + e[0] * e[2]),
                2 * (e[2] * e[3] - e[0] * e[1]),
                1 - 2 * (e[1] ** 2 + e[2] ** 2),
            ]
        )
        # body_z x target is the corrective rotation axis, so the
        # proportional term is +Kp (restoring); -Kd*w damps the spin.
        c_body = Matrix.transformation(e).transpose @ (body_z ^ Vector([0, 0, 1]))
        torque = 10.0 * c_body - 4.0 * omega
        controls.rcs_torque = (torque.x, torque.y, torque.z)
        return None

    def build(with_rcs):
        rocket = make_rocket(make_motor(engine))
        if with_rcs:
            rocket.add_rcs(RCS(max_torque=5.0, deadband=0.0))
        rocket.add_controller(Controller(pd_guidance, 20.0, {}, name="att-hold"))
        return Flight(
            rocket=rocket,
            environment=make_env(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            time_overshoot=False,
            max_time=2.0,
            max_time_step=0.01,
            initial_solution=initial_state_with_omega(1000.0, (0.4, -0.3, 0.2)),
            ode_solver="DOP853",
            rtol=1e-8,
            atol=1e-10,
        )

    held = build(True)
    uncontrolled = build(False)

    # Engine is off for the whole coast.
    assert np.all(held.control_log["engine_on"] == 0.0)
    # The RCS law actually commands torques.
    assert np.any(np.abs(held.control_log["commanded_rcs_x"]) > 1e-6)

    held_omega = [_omega_mag(row) for row in held.solution]
    free_omega = [_omega_mag(row) for row in uncontrolled.solution]
    initial_omega = _omega_mag(held.solution[0])

    # Uncontrolled coast conserves the spin (no torque authority).
    assert free_omega[-1] == pytest.approx(free_omega[0], rel=2e-2)
    # RCS damps the disturbance instead of letting it tumble.
    assert held_omega[-1] < 0.25 * initial_omega
    assert max(held_omega) < 1.2 * initial_omega  # no runaway spin
    # Attitude is held near vertical throughout the coast.
    assert max(_tilt_deg(row) for row in held.solution) < 15.0
    assert _tilt_deg(held.solution[-1]) < 5.0
    # The contrast documents that the RCS is doing the work.
    assert held_omega[-1] < free_omega[-1]


def _fly_sinusoidal(engine, amplitude, freq=2.0, rate=50.0):
    rocket = make_rocket(make_motor(engine), power_on_drag=0.0, power_off_drag=0.0)

    def guidance(time, sampling_rate, state, history, observed, controls):
        controls.ignition = 1.0
        controls.throttle = 0.6
        controls.gimbal_y = amplitude * math.sin(2 * math.pi * freq * time)
        return None

    rocket.add_controller(Controller(guidance, rate, {}, name="doublet"))
    return Flight(
        rocket=rocket,
        environment=make_env(),
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode="6 DOF",
        time_overshoot=False,
        max_time=0.5,
        max_time_step=0.005,
        initial_solution=initial_state_at(1000.0),
        ode_solver="DOP853",
        rtol=1e-9,
        atol=1e-11,
    )


def _roll_rate(flight):
    # Solution rows are [t, x, y, z, vx, vy, vz, e0..e3, w1, w2, w3].
    return np.asarray([row[11] for row in flight.solution], dtype=float)


def test_sinusoidal_gimbal_response_is_linear_and_matches_model():
    """Small-angle sinusoidal gimbal gives a linear roll response.

    The rigorous content is superposition: doubling the deflection amplitude
    doubles the roll-rate response (the hallmark of the linearized rigid-body
    model), and the no-gimbal baseline is exactly zero.  A loose comparison
    against the closed-form linearized reference confirms the physical scale.
    """
    engine = make_engine()
    freq = 2.0
    flight_a = _fly_sinusoidal(engine, 0.02, freq)
    flight_half = _fly_sinusoidal(engine, 0.01, freq)
    flight_zero = _fly_sinusoidal(engine, 0.0)

    w1_a = _roll_rate(flight_a)
    w1_half = _roll_rate(flight_half)
    w1_zero = _roll_rate(flight_zero)

    # No-gimbal baseline produces no roll rate at all.
    assert np.max(np.abs(w1_zero)) < 1e-9

    # Superposition / linearity: doubling amplitude doubles the response.
    peak_ratio = np.max(np.abs(w1_a)) / np.max(np.abs(w1_half))
    rms_a = float(np.sqrt(np.mean(w1_a**2)))
    rms_half = float(np.sqrt(np.mean(w1_half**2)))
    rms_ratio = rms_a / rms_half
    assert peak_ratio == pytest.approx(2.0, rel=2e-2)
    assert rms_ratio == pytest.approx(2.0, rel=2e-2)

    # Non-trivial, bounded response.
    peak = float(np.max(np.abs(w1_a)))
    assert peak > 0.1
    assert peak < 1.0

    # Loose scale check against the closed-form linearized reference
    #   w1(t) = (-dz * F * A / (I * 2 pi f)) * (1 - cos(2 pi f t)),
    # using launch values for the (slowly varying) pivot arm, thrust and
    # roll inertia.  Tolerance is generous because dz, F and I drift with
    # burn; the exact moment model is verified separately to 1e-9.
    t0 = 0.0
    u0 = initial_state_at(1000.0)[1:]
    net_thrust = flight_a._propulsion_at(t0, u0[2])[0]
    com_to_cdm = flight_a.rocket.com_to_cdm_at(t0, flight_a.propulsion_source)
    total_mass = flight_a.rocket.total_mass_at(t0, flight_a.propulsion_source)
    inertia = flight_a.rocket.get_inertia_tensor_at_time(t0, flight_a.propulsion_source)
    r_cm = Vector([0, 0, -com_to_cdm])
    i_cm = inertia - (r_cm.cross_matrix @ -r_cm.cross_matrix) * total_mass
    dz = com_to_cdm - flight_a.rocket.gimbal_pivot_to_cdm
    i_roll = float(i_cm[0, 0])
    amplitude = 0.02
    coefficient = (-dz * net_thrust * amplitude) / (i_roll * 2 * math.pi * freq)
    times = np.asarray([row[0] for row in flight_a.solution], dtype=float)
    reference = coefficient * (1.0 - np.cos(2 * math.pi * freq * times))
    rms_reference = float(np.sqrt(np.mean(reference**2)))
    rms_diff = float(np.sqrt(np.mean((w1_a - reference) ** 2)))
    assert rms_reference > 0.05
    assert rms_diff / rms_reference < 0.4
