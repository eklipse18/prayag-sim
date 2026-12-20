"""Unit tests for per-flight controls and the public Controller definition."""

import math
from dataclasses import dataclass

import numpy as np
import pytest

from rocketpy import EngineModel
from rocketpy.control import Actuator, Controller, FlightControls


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


def make_controls(engine=None, usable=1.0, rate=10.0, actuators=None, name="Test"):
    return FlightControls(
        engine=engine or make_engine(),
        usable_propellant=usable,
        actuators=actuators,
        sampling_rate=rate,
        name=name,
    )


def ignite(controls, throttle=1.0):
    controls.ignition = 1.0
    controls.throttle = throttle


def test_source_protocol_before_any_tick():
    engine = make_engine()
    controls = make_controls(engine=engine, usable=1.5)
    assert controls.engine is engine
    assert controls.name == "Test"
    assert controls.sampling_rate == 10.0
    assert controls.period == pytest.approx(0.1)
    for t in (-1.0, 0.0, 0.5, 2.0):
        assert controls.on_at(t) is False
        assert controls.throttle_at(t) == 0.0
        assert controls.mass_flow_at(t) == 0.0
        assert controls.vacuum_thrust_at(t) == 0.0
        assert controls.thrust_at(t, 1000.0) == 0.0
        assert controls.isp_vacuum_at(t) == 0.0
        assert controls.propellant_used_at(t) == 0.0
        assert controls.propellant_mass_at(t) == pytest.approx(1.5)
    assert controls.boundaries == ()
    assert controls.on_segments == []
    assert controls.last_on_time == 0.0
    assert controls.propellant_exhausted is False
    assert controls.exhaustion_time is None
    assert controls.engine_on is False
    assert controls.propellant_used == 0.0
    assert controls.propellant_mass == pytest.approx(1.5)
    assert controls.time is None

    state = controls.state_at(0.0)
    assert state["time"] == 0.0
    assert state["commanded"]["ignition"] == 0.0
    assert state["commanded"]["throttle"] == pytest.approx(0.2)
    assert state["achieved"]["throttle"] == pytest.approx(0.2)
    assert state["achieved"]["ignition"] == 0.0
    assert state["engine_on"] is False
    assert state["throttle_applied"] == 0.0
    assert state["propellant_mass"] == pytest.approx(1.5)


def test_queries_reject_non_finite_time():
    controls = make_controls()
    for query in (
        controls.on_at,
        controls.throttle_at,
        controls.mass_flow_at,
        controls.propellant_used_at,
        controls.propellant_mass_at,
        controls.vacuum_thrust_at,
        controls.thrust_at,
        controls.isp_vacuum_at,
        controls.state_at,
    ):
        with pytest.raises(ValueError):
            query(math.nan)


def test_tick_hold_right_continuity_segments_and_log():
    engine = make_engine()
    controls = make_controls(engine=engine, usable=1.0, rate=10.0)

    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.time == 0.0
    assert controls.engine_on is True
    assert controls.on_at(0.0) is True
    assert controls.throttle_at(0.0) == pytest.approx(0.8)
    assert controls.thrust_at(0.0, 0.0) == pytest.approx(800.0)
    assert controls.vacuum_thrust_at(0.0) == pytest.approx(800.0)
    assert controls.isp_vacuum_at(0.0) == pytest.approx(engine.isp_vacuum(0.8))
    assert controls.mass_flow_at(0.0) == pytest.approx(0.4)
    assert controls.propellant_used_at(0.0) == 0.0
    assert controls.achieved_ignition == pytest.approx(1.0)
    assert controls.achieved_throttle == pytest.approx(0.8)
    assert controls.achieved_gimbal_x == 0.0
    assert controls.achieved_gimbal_y == 0.0
    assert controls.achieved_rcs_torque == (0.0, 0.0, 0.0)

    assert controls.commit(0.1) == ()
    assert controls.boundaries == ()

    controls.throttle = 0.4
    assert controls.commit(0.2) == ()
    assert controls.throttle_at(0.199999) == pytest.approx(0.8)
    assert controls.throttle_at(0.2) == pytest.approx(0.4)
    assert controls.mass_flow_at(0.2) == pytest.approx(0.2)
    assert controls.thrust_at(0.2, 0.0) == pytest.approx(400.0)
    assert controls.propellant_used_at(0.25) == pytest.approx(0.08 + 0.2 * 0.05)
    assert controls.propellant_mass_at(0.25) == pytest.approx(0.91)

    controls.ignition = 0.0
    assert controls.commit(0.3) == ()
    assert controls.throttle_at(0.299999) == pytest.approx(0.4)
    assert controls.throttle_at(0.3) == 0.0
    assert controls.on_at(0.3) is False
    assert controls.engine_on is False
    assert controls.propellant_used == pytest.approx(0.1)
    assert controls.propellant_mass == pytest.approx(0.9)
    assert controls.boundaries == pytest.approx((0.2, 0.3))
    assert controls.on_segments == [
        (0.0, pytest.approx(0.2), pytest.approx(0.8), pytest.approx(0.4)),
        (
            pytest.approx(0.2),
            pytest.approx(0.3),
            pytest.approx(0.4),
            pytest.approx(0.2),
        ),
    ]
    assert controls.last_on_time == pytest.approx(0.3)

    log = controls.control_log
    expected_columns = {
        "time",
        "commanded_ignition",
        "commanded_throttle",
        "commanded_gimbal_x",
        "commanded_gimbal_y",
        "commanded_rcs_x",
        "commanded_rcs_y",
        "commanded_rcs_z",
        "achieved_ignition",
        "achieved_throttle",
        "achieved_gimbal_x",
        "achieved_gimbal_y",
        "achieved_rcs_x",
        "achieved_rcs_y",
        "achieved_rcs_z",
        "engine_on",
        "throttle_applied",
        "mass_flow_rate",
        "propellant_used",
    }
    assert set(log) == expected_columns
    assert len(log["time"]) == 4
    assert np.allclose(log["time"], [0.0, 0.1, 0.2, 0.3])
    assert np.allclose(log["commanded_throttle"], [0.8, 0.8, 0.4, 0.4])
    assert np.allclose(log["achieved_throttle"], [0.8, 0.8, 0.4, 0.4])
    assert np.allclose(log["throttle_applied"], [0.8, 0.8, 0.4, 0.0])
    assert np.allclose(log["engine_on"], [1.0, 1.0, 1.0, 0.0])
    assert np.allclose(log["mass_flow_rate"], [0.4, 0.4, 0.2, 0.0])
    assert np.allclose(log["propellant_used"], [0.0, 0.04, 0.08, 0.1])
    assert np.array_equal(controls.tick_times, log["time"])
    assert set(controls.to_arrays()) == expected_columns
    for column in expected_columns:
        assert np.array_equal(controls.to_arrays()[column], log[column])

    mid = controls.state_at(0.25)
    assert mid["commanded"]["throttle"] == pytest.approx(0.4)
    assert mid["achieved"]["throttle"] == pytest.approx(0.4)
    assert mid["engine_on"] is True
    assert mid["throttle_applied"] == pytest.approx(0.4)
    assert mid["mass_flow_rate"] == pytest.approx(0.2)
    assert mid["propellant_used"] == pytest.approx(0.09)
    assert mid["propellant_mass"] == pytest.approx(0.91)
    assert controls.command_at(0.25)["throttle"] == pytest.approx(0.4)
    assert controls.achieved_at(0.25)["throttle"] == pytest.approx(0.4)


def test_achieved_gimbal_and_rcs_lookups_are_zero_order_held():
    engine = make_engine()
    gimbal_x = Actuator(limits=(-0.2, 0.2), tau=0.05, initial_value=0.0)
    rcs_z = Actuator(limits=None, tau=0.0, initial_value=0.0)
    controls = make_controls(
        engine=engine,
        actuators={"gimbal_x": gimbal_x, "rcs_z": rcs_z},
        rate=10.0,
    )
    # Before any tick the initial actuator values are returned.
    assert controls.achieved_gimbal_at(0.0) == pytest.approx((0.0, 0.0))
    assert controls.achieved_rcs_torque_at(0.0) == pytest.approx((0.0, 0.0, 0.0))

    controls.gimbal_x = 0.1
    controls.gimbal_y = -0.05
    controls.rcs_torque = (0.0, 0.0, 1.0)
    controls.commit(0.0)
    # First tick uses dt = 0: the lagged gimbal_x stays at its initial 0,
    # while the tau = 0 gimbal_y and RCS channels snap to the command.
    assert controls.achieved_gimbal_at(0.0) == pytest.approx((0.0, -0.05))
    assert controls.achieved_rcs_torque_at(0.0) == pytest.approx((0.0, 0.0, 1.0))

    controls.commit(0.1)
    # Parity with the full achieved_at state and zero-order hold between
    # ticks.
    for query in (0.05, 0.1, 0.15, 0.2):
        assert controls.achieved_gimbal_at(query) == pytest.approx(
            (
                controls.achieved_at(query)["gimbal_x"],
                controls.achieved_at(query)["gimbal_y"],
            )
        )
        assert controls.achieved_rcs_torque_at(query) == pytest.approx(
            controls.achieved_at(query)["rcs_torque"]
        )
    # The lagged gimbal_x has moved toward its 0.1 target but not reached it.
    assert 0.0 < controls.achieved_gimbal_at(0.1)[0] < 0.1


def test_achieved_lookups_reject_non_finite_time():
    controls = make_controls(rate=10.0)
    for bad in (math.nan, math.inf, "abc"):
        with pytest.raises((ValueError, TypeError)):
            controls.achieved_gimbal_at(bad)
        with pytest.raises((ValueError, TypeError)):
            controls.achieved_rcs_torque_at(bad)


def test_tick_time_validation_duplicate_and_no_sampling_rate():
    no_rate = FlightControls(make_engine(), 1.0)
    with pytest.raises(ValueError):
        no_rate.commit(0.0)

    controls = make_controls(rate=10.0)
    ignite(controls)
    controls.commit(0.1)
    assert len(controls.tick_times) == 1
    # Duplicate tick is ignored without mutating or logging.
    assert controls.commit(0.1) == ()
    assert len(controls.tick_times) == 1
    with pytest.raises(ValueError):
        controls.commit(0.05)
    with pytest.raises(ValueError):
        controls.commit(math.nan)
    with pytest.raises(ValueError):
        controls.commit(-0.1)


def test_first_tick_lag_starts_from_initial_actuator_value():
    engine = make_engine()
    throttle = Actuator(
        limits=(engine.min_throttle, engine.max_throttle),
        tau=0.2,
        initial_value=engine.min_throttle,
    )
    controls = make_controls(
        engine=engine, usable=5.0, actuators={"throttle": throttle}
    )
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    assert controls.control_log["achieved_throttle"][0] == pytest.approx(0.2)
    assert controls.throttle_at(0.0) == pytest.approx(0.2)

    for index in range(1, 6):
        controls.commit(index * 0.1)
        expected = 1.0 - (1.0 - 0.2) * math.exp(-(index * 0.1) / 0.2)
        assert controls.control_log["achieved_throttle"][index] == pytest.approx(
            expected, rel=1e-12
        )
        assert controls.throttle_at(index * 0.1) == pytest.approx(expected, rel=1e-12)


def test_exhaustion_mid_tick_truncates_and_exposes_event():
    engine = make_engine()
    controls = make_controls(engine=engine, usable=0.225, rate=10.0)
    ignite(controls, throttle=1.0)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    assert controls.commit(0.2) == ()
    assert controls.commit(0.3) == ()
    assert controls.propellant_exhausted is False

    events = controls.commit(0.4)
    assert len(events) == 1
    assert events[0] == pytest.approx(0.45)
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.45)
    assert controls.boundaries == pytest.approx((0.45,))
    assert controls.on_at(0.449999) is True
    assert controls.throttle_at(0.449999) == pytest.approx(1.0)
    assert controls.mass_flow_at(0.449999) == pytest.approx(0.5)
    assert controls.on_at(0.45) is False
    assert controls.throttle_at(0.45) == 0.0
    assert controls.mass_flow_at(0.45) == 0.0
    assert controls.thrust_at(0.449999, 0.0) == pytest.approx(1000.0)
    assert controls.thrust_at(0.45, 0.0) == 0.0
    assert controls.propellant_used_at(0.45) == pytest.approx(0.225)
    assert controls.propellant_mass_at(0.45) == pytest.approx(0.0)
    assert controls.propellant_used_at(1.0) == pytest.approx(0.225)
    assert controls.last_on_time == pytest.approx(0.45)
    assert controls.on_segments == [(0.0, pytest.approx(0.45), 1.0, pytest.approx(0.5))]
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(1.0)
    assert controls.control_log["propellant_used"][-1] == pytest.approx(0.2)

    assert controls.take_new_events() == pytest.approx((0.45,))
    assert controls.take_new_events() == ()

    assert controls.commit(0.5) == ()
    log = controls.control_log
    assert log["engine_on"][-1] == 0.0
    assert log["throttle_applied"][-1] == 0.0
    assert log["mass_flow_rate"][-1] == 0.0
    assert log["propellant_used"][-1] == pytest.approx(0.225)
    assert controls.boundaries == pytest.approx((0.45,))


def test_exhaustion_exactly_at_tick_horizon_is_right_continuous():
    controls = make_controls(usable=0.25, rate=10.0)
    ignite(controls, throttle=1.0)
    for tick in (0.0, 0.1, 0.2, 0.3):
        assert controls.commit(tick) == ()
    # Exhaustion time 0.5 equals the next horizon, so it is left for tick 0.5.
    assert controls.commit(0.4) == ()
    assert controls.propellant_exhausted is False
    assert controls.on_at(0.499999) is True
    assert controls.propellant_used_at(0.499999) == pytest.approx(0.2499995)

    assert controls.commit(0.5) == ()
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.5)
    assert controls.boundaries == pytest.approx((0.5,))
    assert controls.on_at(0.5) is False
    assert controls.throttle_at(0.5) == 0.0
    assert controls.propellant_used_at(0.5) == pytest.approx(0.25)
    assert controls.control_log["engine_on"][-1] == 0.0
    assert controls.control_log["throttle_applied"][-1] == 0.0
    assert controls.control_log["propellant_used"][-1] == pytest.approx(0.25)


def test_zero_usable_propellant_ignition_stays_off_and_exhausted():
    controls = make_controls(usable=0.0, rate=10.0)
    ignite(controls, throttle=1.0)
    assert controls.commit(0.0) == ()
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == 0.0
    assert controls.on_at(0.0) is False
    assert controls.control_log["engine_on"][-1] == 0.0
    assert controls.control_log["throttle_applied"][-1] == 0.0
    assert controls.commit(0.1) == ()
    assert controls.on_at(0.1) is False
    assert controls.propellant_used_at(1.0) == 0.0


def test_delayed_ignition_mid_tick_event_and_latched_throttle():
    engine = make_engine(ignition_delay_s=0.35)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    assert controls.commit(0.2) == ()
    assert controls.on_at(0.3) is False
    assert controls.control_log["engine_on"][-1] == 0.0
    events = controls.commit(0.3)
    assert events == pytest.approx((0.35,))
    assert controls.boundaries == pytest.approx((0.35,))
    assert controls.on_at(0.349999) is False
    assert controls.throttle_at(0.349999) == 0.0
    assert controls.on_at(0.35) is True
    assert controls.throttle_at(0.35) == pytest.approx(0.8)
    assert controls.propellant_used_at(0.35) == 0.0
    assert controls.take_new_events() == pytest.approx((0.35,))

    assert controls.commit(0.4) == ()
    assert controls.propellant_used_at(0.4) == pytest.approx(0.5 * 0.8 * 0.05)
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(0.8)


def test_ignition_throttle_is_latched_at_commanding_tick():
    engine = make_engine(ignition_delay_s=0.35)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.5)
    assert controls.commit(0.0) == ()
    controls.throttle = 1.0
    assert controls.commit(0.1) == ()
    controls.throttle = 0.6
    assert controls.commit(0.2) == ()
    assert controls.control_log["achieved_throttle"][-1] == pytest.approx(0.6)
    assert controls.commit(0.3) == pytest.approx((0.35,))
    assert controls.throttle_at(0.35) == pytest.approx(0.5)
    assert controls.on_at(0.35) is True

    assert controls.commit(0.4) == ()
    assert controls.boundaries == pytest.approx((0.35, 0.4))
    assert controls.throttle_at(0.399999) == pytest.approx(0.5)
    assert controls.throttle_at(0.4) == pytest.approx(0.6)
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(0.6)


def test_delayed_transition_due_exactly_at_tick_uses_latched_then_achieved():
    engine = make_engine(ignition_delay_s=0.2)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    assert controls.on_at(0.199999) is False
    # Throttle command changes on the same tick the delayed ignition matures.
    controls.throttle = 0.5
    assert controls.commit(0.2) == ()
    assert controls.boundaries == pytest.approx((0.2,))
    assert controls.on_at(0.2) is True
    assert controls.throttle_at(0.2) == pytest.approx(0.8)
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.control_log["achieved_throttle"][-1] == pytest.approx(0.5)
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(0.8)

    assert controls.commit(0.3) == ()
    assert controls.boundaries == pytest.approx((0.2, 0.3))
    assert controls.throttle_at(0.3) == pytest.approx(0.5)
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(0.5)


def test_delayed_shutdown_mid_tick_repeated_off_does_not_restart_delay():
    engine = make_engine(shutdown_delay_s=0.25)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    controls.ignition = 0.0
    assert controls.commit(0.2) == ()
    # Repeated off command while pending keeps the original effective time.
    assert controls.commit(0.3) == ()
    assert controls.on_at(0.449999) is True
    events = controls.commit(0.4)
    assert events == pytest.approx((0.45,))
    assert controls.boundaries == pytest.approx((0.45,))
    assert controls.on_at(0.449999) is True
    assert controls.throttle_at(0.449999) == pytest.approx(0.8)
    assert controls.on_at(0.45) is False
    assert controls.throttle_at(0.45) == 0.0
    assert controls.propellant_used_at(0.45) == pytest.approx(0.4 * 0.45)
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.commit(0.5) == ()
    assert controls.control_log["engine_on"][-1] == 0.0
    assert controls.control_log["throttle_applied"][-1] == 0.0
    assert controls.last_on_time == pytest.approx(0.45)


def test_transition_due_exactly_at_tick_resolves_without_mid_tick_event():
    engine = make_engine(ignition_delay_s=0.1)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.7)
    assert controls.commit(0.0) == ()
    assert controls.on_at(0.099999) is False
    assert controls.boundaries == ()
    assert controls.commit(0.1) == ()
    assert controls.boundaries == pytest.approx((0.1,))
    assert controls.on_at(0.1) is True
    assert controls.throttle_at(0.1) == pytest.approx(0.7)
    assert controls.control_log["engine_on"][-1] == 1.0


def test_pending_ignition_supersede_matrix():
    engine = make_engine(ignition_delay_s=0.35, shutdown_delay_s=0.25)

    # Cancel by commanding off while still effectively off.
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.ignition = 0.0
    assert controls.commit(0.1) == ()
    for tick in (0.2, 0.3, 0.4, 0.5):
        assert controls.commit(tick) == ()
    assert controls.on_at(1.0) is False
    assert controls.boundaries == ()
    assert controls.propellant_used_at(1.0) == 0.0

    # Repeated on commands keep the original pending time.
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.commit(0.1)
    assert controls.commit(0.2) == ()
    events = controls.commit(0.3)
    assert events == pytest.approx((0.35,))
    assert controls.on_at(0.35) is True

    # Off cancels, then a new on schedules a fresh delay from the new tick.
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.ignition = 1.0
    controls.commit(0.2)
    for tick in (0.3, 0.4):
        assert controls.commit(tick) == ()
    events = controls.commit(0.5)
    assert events == pytest.approx((0.55,))
    assert controls.on_at(0.55) is True


def test_pending_shutdown_supersede_matrix():
    engine = make_engine(shutdown_delay_s=0.25)

    # On cancels a pending shutdown.
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.ignition = 1.0
    assert controls.commit(0.2) == ()
    for tick in (0.3, 0.4, 0.5):
        assert controls.commit(tick) == ()
    assert controls.on_at(0.35) is True
    assert controls.on_at(0.399999) is True
    assert controls.control_log["engine_on"][-1] == 1.0

    # On cancels, then a fresh off schedules a new delay from that tick.
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.ignition = 1.0
    controls.commit(0.2)
    controls.ignition = 0.0
    controls.commit(0.3)
    assert controls.commit(0.4) == ()
    events = controls.commit(0.5)
    assert events == pytest.approx((0.55,))
    assert controls.on_at(0.549999) is True
    assert controls.on_at(0.55) is False
    assert controls.last_on_time == pytest.approx(0.55)


def test_throttle_change_while_effectively_on_during_pending_shutdown():
    engine = make_engine(shutdown_delay_s=0.25)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.5)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.throttle = 0.9
    assert controls.commit(0.2) == ()
    assert controls.boundaries == pytest.approx((0.2,))
    assert controls.control_log["engine_on"][-1] == 1.0
    assert controls.control_log["throttle_applied"][-1] == pytest.approx(0.9)
    assert controls.on_at(0.25) is True
    assert controls.throttle_at(0.25) == pytest.approx(0.9)
    events = controls.commit(0.3)
    assert events == pytest.approx((0.35,))
    assert controls.throttle_at(0.349999) == pytest.approx(0.9)
    assert controls.throttle_at(0.35) == 0.0
    assert controls.on_at(0.35) is False


def test_multiple_events_in_one_tick_interval_are_sorted_and_exposed():
    engine = make_engine(ignition_delay_s=0.12)
    controls = make_controls(engine=engine, usable=0.025, rate=10.0)
    ignite(controls, throttle=1.0)
    assert controls.commit(0.0) == ()
    events = controls.commit(0.1)
    assert events == pytest.approx((0.12, 0.17))
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.17)
    assert controls.boundaries == pytest.approx((0.12, 0.17))
    assert controls.on_at(0.119999) is False
    assert controls.on_at(0.12) is True
    assert controls.on_at(0.169999) is True
    assert controls.on_at(0.17) is False
    assert controls.propellant_used_at(0.15) == pytest.approx(0.015)
    assert controls.propellant_used_at(0.17) == pytest.approx(0.025)
    assert controls.control_log["engine_on"][-1] == 0.0
    assert controls.control_log["propellant_used"][-1] == 0.0
    assert controls.take_new_events() == pytest.approx((0.12, 0.17))
    assert controls.commit(0.2) == ()
    assert controls.control_log["propellant_used"][-1] == pytest.approx(0.025)
    assert controls.boundaries == pytest.approx((0.12, 0.17))


def test_finalize_trims_speculative_tail_and_synchronizes_exhaustion():
    engine = make_engine()
    controls = make_controls(engine=engine, usable=0.12, rate=10.0)
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    controls.commit(0.1)
    events = controls.commit(0.2)
    assert events == pytest.approx((0.24,))
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.24)

    # The flight ends at 0.2 before the forecast exhaustion at 0.24.
    controls.finalize(0.2)
    assert controls.propellant_exhausted is False
    assert controls.exhaustion_time is None
    assert controls.boundaries == ()
    assert controls.on_at(0.2) is True
    assert controls.propellant_used_at(0.2) == pytest.approx(0.1)
    assert controls.propellant_mass_at(0.2) == pytest.approx(0.02)
    assert controls.last_on_time == math.inf

    # Keeping a tail at/before t_final retains the exhaustion event.
    controls = make_controls(engine=engine, usable=0.12, rate=10.0)
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    controls.commit(0.1)
    controls.commit(0.2)
    controls.finalize(0.25)
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.24)
    assert controls.boundaries == pytest.approx((0.24,))
    assert controls.on_at(0.25) is False
    assert controls.propellant_used_at(0.25) == pytest.approx(0.12)


def test_finalize_applies_pending_transition_within_final_time():
    engine = make_engine(shutdown_delay_s=0.25)
    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.finalize(0.2)
    # Pending due at 0.35 is beyond t_final=0.2 and is discarded.
    assert controls.on_at(0.2) is True
    assert controls.boundaries == ()

    controls = make_controls(engine=engine, usable=5.0, rate=10.0)
    ignite(controls, throttle=0.8)
    controls.commit(0.0)
    controls.ignition = 0.0
    controls.commit(0.1)
    controls.finalize(0.35)
    assert controls.on_at(0.349999) is True
    assert controls.on_at(0.35) is False
    assert controls.boundaries == pytest.approx((0.35,))
    assert controls.last_on_time == pytest.approx(0.35)
    assert controls.propellant_used_at(0.35) == pytest.approx(0.4 * 0.35)


def test_finalize_pending_shutdown_precedes_would_be_exhaustion():
    engine = make_engine(shutdown_delay_s=0.5)
    controls = make_controls(engine=engine, usable=0.35, rate=10.0)
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    controls.ignition = 0.0
    for tick in (0.1, 0.2, 0.3, 0.4, 0.5):
        assert controls.commit(tick) == ()
    assert controls._pending["effective_time"] == pytest.approx(0.6)
    # Unstopped, this segment would exhaust at 0.7 after the 0.6 shutdown.
    controls.finalize(0.8)
    assert controls.propellant_exhausted is False
    assert controls.exhaustion_time is None
    assert controls.boundaries == pytest.approx((0.6,))
    assert controls.on_at(0.5999) is True
    assert controls.on_at(0.6) is False
    assert controls.propellant_used_at(0.8) == pytest.approx(0.3)
    assert controls.propellant_mass_at(0.8) == pytest.approx(0.05)
    assert controls.on_segments == [(0.0, pytest.approx(0.6), 1.0, pytest.approx(0.5))]


def test_finalize_exhaustion_before_pending_shutdown_cancels_it():
    engine = make_engine(shutdown_delay_s=0.5)
    controls = make_controls(engine=engine, usable=0.275, rate=10.0)
    ignite(controls, throttle=1.0)
    controls.commit(0.0)
    controls.ignition = 0.0
    for tick in (0.1, 0.2, 0.3, 0.4):
        assert controls.commit(tick) == ()
    assert controls._pending["effective_time"] == pytest.approx(0.6)
    controls.finalize(0.8)
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.55)
    assert controls.boundaries == pytest.approx((0.55,))
    assert controls.on_at(0.5499) is True
    assert controls.on_at(0.55) is False
    assert controls.propellant_used_at(0.8) == pytest.approx(0.275)
    assert controls.propellant_mass_at(0.8) == pytest.approx(0.0)


def test_finalize_pending_ignition_without_existing_segments():
    engine = make_engine(ignition_delay_s=0.25)
    controls = make_controls(engine=engine, usable=0.05, rate=10.0)
    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    assert controls._pending["effective_time"] == pytest.approx(0.25)
    assert controls.boundaries == ()
    controls.finalize(0.5)
    # Ignition at 0.25 is followed by exact exhaustion at 0.375.
    assert controls.propellant_exhausted is True
    assert controls.exhaustion_time == pytest.approx(0.375)
    assert controls.boundaries == pytest.approx((0.25, 0.375))
    assert controls.on_at(0.2499) is False
    assert controls.on_at(0.25) is True
    assert controls.on_at(0.3749) is True
    assert controls.on_at(0.375) is False
    assert controls.propellant_used_at(0.5) == pytest.approx(0.05)
    assert controls.on_segments == [
        (0.25, pytest.approx(0.375), 0.8, pytest.approx(0.4))
    ]


def test_finalize_pending_ignition_at_exact_final_time():
    engine = make_engine(ignition_delay_s=0.3)
    controls = make_controls(engine=engine, usable=1.0, rate=10.0)
    ignite(controls, throttle=0.8)
    assert controls.commit(0.0) == ()
    assert controls.commit(0.1) == ()
    assert controls.commit(0.2) == ()
    assert controls._pending["effective_time"] == pytest.approx(0.3)
    controls.finalize(0.3)
    assert controls.propellant_exhausted is False
    assert controls.boundaries == pytest.approx((0.3,))
    assert controls.on_at(0.2999) is False
    assert controls.on_at(0.3) is True
    assert controls.throttle_at(0.3) == pytest.approx(0.8)
    assert controls.propellant_used_at(0.3) == pytest.approx(0.0)


def test_rcs_gimbal_channels_logging_and_optional_actuators():
    engine = make_engine()
    gimbal_x = Actuator(limits=(-0.1, 0.1), max_rate=0.5, tau=0.0, initial_value=0.0)
    rcs_x = Actuator(limits=(-1.0, 1.0), quantization=0.5, tau=0.0, initial_value=0.0)
    throttle_template = Actuator(
        limits=(engine.min_throttle, 0.9), tau=0.1, initial_value=0.3
    )
    controls = make_controls(
        engine=engine,
        usable=2.0,
        rate=10.0,
        actuators={"gimbal_x": gimbal_x, "rcs_x": rcs_x, "throttle": throttle_template},
    )
    assert controls._actuators["gimbal_x"] is not gimbal_x
    assert controls._actuators["rcs_x"] is not rcs_x
    assert controls._actuators["throttle"] is not throttle_template

    controls.set_command(
        gimbal_x=0.25,
        gimbal_y=-0.03,
        rcs_torque=(0.7, -0.9, 3.2),
        throttle=2.0,
    )
    assert controls.gimbal_x == pytest.approx(0.25)
    assert controls.gimbal_y == pytest.approx(-0.03)
    assert controls.rcs_torque == pytest.approx((0.7, -0.9, 3.2))
    assert controls.throttle == pytest.approx(2.0)
    assert controls.commit(0.0) == ()
    assert controls.achieved_gimbal_x == 0.0
    assert controls.achieved_gimbal_y == pytest.approx(-0.03)
    assert controls.achieved_rcs_torque == pytest.approx((0.5, -0.9, 3.2))
    assert controls.achieved_throttle == pytest.approx(0.3)
    log = controls.control_log
    assert log["commanded_gimbal_x"][-1] == pytest.approx(0.25)
    assert log["achieved_gimbal_x"][-1] == 0.0
    assert log["commanded_gimbal_y"][-1] == pytest.approx(-0.03)
    assert log["achieved_gimbal_y"][-1] == pytest.approx(-0.03)
    assert np.allclose(
        [
            log["commanded_rcs_x"][-1],
            log["commanded_rcs_y"][-1],
            log["commanded_rcs_z"][-1],
        ],
        [0.7, -0.9, 3.2],
    )
    assert np.allclose(
        [
            log["achieved_rcs_x"][-1],
            log["achieved_rcs_y"][-1],
            log["achieved_rcs_z"][-1],
        ],
        [0.5, -0.9, 3.2],
    )
    assert log["commanded_throttle"][-1] == pytest.approx(2.0)
    assert log["achieved_throttle"][-1] == pytest.approx(0.3)
    assert log["engine_on"][-1] == 0.0
    assert log["throttle_applied"][-1] == 0.0

    assert controls.commit(0.1) == ()
    assert controls.achieved_gimbal_x == pytest.approx(0.05)
    assert controls.achieved_rcs_torque == pytest.approx((0.5, -0.9, 3.2))
    assert controls.achieved_throttle == pytest.approx(
        0.3 + (0.9 - 0.3) * (1.0 - math.exp(-0.1 / 0.1))
    )

    state = controls.state_at(0.1)
    assert state["commanded"]["gimbal_x"] == pytest.approx(0.25)
    assert state["achieved"]["gimbal_x"] == pytest.approx(0.05)
    assert state["commanded"]["rcs_torque"] == pytest.approx((0.7, -0.9, 3.2))
    assert state["achieved"]["rcs_torque"] == pytest.approx((0.5, -0.9, 3.2))
    assert state["commanded_throttle"] == pytest.approx(2.0)
    assert state["achieved_throttle"] == pytest.approx(controls.achieved_throttle)
    assert state["commanded_gimbal_x"] == pytest.approx(0.25)
    assert state["achieved_gimbal_x"] == pytest.approx(0.05)

    # Templates supplied by the caller are never mutated by the flight copy.
    assert gimbal_x.value == 0.0
    assert rcs_x.value == 0.0
    assert throttle_template.value == pytest.approx(0.3)


def test_rcs_torque_and_set_command_validation():
    controls = make_controls()
    for bad in ((1.0, 2.0), (1.0, 2.0, 3.0, 4.0), "abc", 3.0):
        with pytest.raises(ValueError):
            controls.rcs_torque = bad
    for bad_channel in (math.nan, math.inf, "bad"):
        with pytest.raises(ValueError):
            controls.gimbal_x = bad_channel
        with pytest.raises(ValueError):
            controls.set_command(throttle=bad_channel)
    with pytest.raises(ValueError):
        controls.set_command(rcs_torque=(1.0, 2.0))


@pytest.mark.parametrize(
    "kwargs",
    [
        {"engine": None},
        {"engine": object()},
        {"usable": -1.0},
        {"usable": math.nan},
        {"rate": 0.0},
        {"rate": -5.0},
        {"rate": math.nan},
        {"rate": "bad"},
        {"actuators": []},
        {"actuators": {"unknown": Actuator()}},
        {"actuators": {"throttle": object()}},
        {
            "engine": make_engine(),
            "actuators": {"throttle": Actuator(limits=(0.1, 1.0))},
        },
        {
            "engine": make_engine(),
            "actuators": {"throttle": Actuator(limits=(0.2, 1.1))},
        },
        {
            "engine": make_engine(),
            "actuators": {"throttle": Actuator(limits=None)},
        },
        {
            "engine": make_engine(),
            "actuators": {"ignition": Actuator(limits=(-0.1, 1.0))},
        },
        {
            "engine": make_engine(),
            "actuators": {"ignition": Actuator(limits=(0.0, 1.1))},
        },
        {
            "engine": make_engine(),
            "actuators": {"ignition": Actuator(limits=None)},
        },
    ],
)
def test_invalid_flight_controls_configuration_raises(kwargs):
    params = dict(engine=make_engine(), usable=1.0, rate=10.0)
    params.update(kwargs)
    with pytest.raises((ValueError, TypeError)):
        FlightControls(
            engine=params.pop("engine"),
            usable_propellant=params.pop("usable"),
            actuators=params.pop("actuators", None),
            sampling_rate=params.pop("rate"),
        )


def test_optional_throttle_and_ignition_actuator_configs():
    engine = make_engine()
    controls = make_controls(
        engine=engine,
        usable=1.0,
        actuators={
            "ignition": Actuator(
                limits=(0.0, 1.0), max_rate=2.0, tau=0.0, initial_value=0.0
            ),
            "throttle": Actuator(
                limits=(0.4, 0.8), max_rate=1.0, tau=0.0, initial_value=0.4
            ),
        },
    )
    controls.ignition = 1.0
    controls.throttle = 1.0
    controls.commit(0.0)
    # dt=0 at first commit: neither rate-limited actuator moves.
    assert controls.on_at(0.0) is False
    assert controls.throttle_at(0.0) == 0.0
    controls.commit(0.1)
    # Ignition 0.2 < 0.5 threshold: still off; throttle ramped 0.1.
    assert controls.on_at(0.1) is False
    controls.commit(0.2)
    # Ignition reaches 0.4, off.
    assert controls.achieved_ignition == pytest.approx(0.4)
    assert controls.on_at(0.2) is False
    controls.commit(0.3)
    # Ignition reaches 0.6 >= 0.5: engine turns on with achieved throttle 0.7.
    assert controls.achieved_ignition == pytest.approx(0.6)
    assert controls.on_at(0.3) is True
    assert controls.throttle_at(0.3) == pytest.approx(0.7)
    controls.commit(0.4)
    assert controls.throttle_at(0.4) == pytest.approx(0.8)


@dataclass
class DummySensors:
    name: str = "sensor"


def test_controller_binding_shims_observed_variables_and_isolation():
    engine = make_engine()
    initial = {"deployment": 0.0}
    calls = []

    def guidance6(time, sampling_rate, state, history, observed, controls):
        calls.append(("6", time, sampling_rate, state, history, observed))
        controls.ignition = 1.0
        controls.throttle = 1.0
        return {"time": time}

    controller = Controller(
        guidance_function=guidance6,
        sampling_rate=10.0,
        actuators={},
        initial_observed_variables=initial,
        name="Six",
    )
    runtime = controller._bind(engine, 1.0)
    assert runtime.sampling_rate == 10.0
    assert runtime.name == "Six"
    assert not runtime.is_continuous
    assert runtime.observed_variables[0] is not initial
    assert runtime.observed_variables[0] == initial

    state = [0.0] * 13
    history = [[0.0, *state]]
    sensors = [DummySensors()]
    environment = object()
    result = runtime(0.0, state, history, sensors, environment)
    assert result == ()
    assert len(calls) == 1
    assert calls[0][0] == "6"
    assert calls[0][1] == 0.0
    assert calls[0][2] == 10.0
    assert calls[0][3] is state
    assert calls[0][4] is history
    assert calls[0][5] is runtime.observed_variables
    assert runtime.observed_variables[-1] == {"time": 0.0}
    assert isinstance(runtime.controls, FlightControls)
    assert runtime.controls.engine is engine
    assert runtime.controls.on_at(0.0) is True

    # A second binding gets fresh controls/actuators and observed variables.
    runtime2 = controller._bind(engine, 1.0)
    assert runtime2.controls is not runtime.controls
    assert runtime2.observed_variables is not runtime.observed_variables
    assert runtime2.observed_variables[0] == initial
    assert runtime2.observed_variables[0] is not runtime.observed_variables[0]
    runtime.observed_variables[0]["deployment"] = 7.0
    assert initial["deployment"] == 0.0
    assert runtime2.observed_variables[0]["deployment"] == 0.0

    calls.clear()

    def guidance7(time, sampling_rate, state, history, observed, controls, sensors):
        calls.append(("7", sensors))
        return None

    controller7 = Controller(guidance7, 5.0, {})
    runtime7 = controller7._bind(engine, 1.0)
    runtime7(0.2, state, history, sensors, environment)
    assert len(calls) == 1
    assert calls[0][0] == "7"
    assert calls[0][1] is sensors
    assert runtime7.observed_variables == []
    assert len(runtime7.controls.tick_times) == 1
    assert runtime7.controls.tick_times[0] == pytest.approx(0.2)

    calls.clear()

    def guidance8(
        time, sampling_rate, state, history, observed, controls, sensors, environment
    ):
        calls.append(("8", sensors, environment))
        return "done"

    controller8 = Controller(guidance8, 20.0, {})
    runtime8 = controller8._bind(engine, 1.0)
    runtime8(0.0, state, history, sensors, environment)
    assert len(calls) == 1
    assert calls[0][0] == "8"
    assert calls[0][1] is sensors
    assert calls[0][2] is environment
    assert runtime8.observed_variables == ["done"]
    assert "Six" in str(controller)
    assert "Controller" in repr(controller)


def test_invalid_controller_definitions_rejected():
    def guidance6(a, b, c, d, e, f):
        return None

    for bad in (None, 3, "not callable"):
        with pytest.raises(ValueError):
            Controller(bad, 10.0, {})

    with pytest.raises(ValueError):

        def too_few(a, b, c, d, e):
            return None

        Controller(too_few, 10.0, {})

    with pytest.raises(ValueError):

        def too_many(a, b, c, d, e, f, g, h, i):
            return None

        Controller(too_many, 10.0, {})

    for rate in (0.0, -1.0, math.nan, math.inf, None, "bad"):
        with pytest.raises(ValueError):
            Controller(guidance6, rate, {})

    with pytest.raises(ValueError):
        Controller(guidance6, 10.0, {"unknown": Actuator()})
    with pytest.raises(ValueError):
        Controller(guidance6, 10.0, {"throttle": object()})
    with pytest.raises(ValueError):
        Controller(guidance6, 10.0, [])
