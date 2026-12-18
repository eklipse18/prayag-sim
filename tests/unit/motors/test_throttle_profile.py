import math

import numpy as np
import pytest

from rocketpy.motors.engine_model import EngineModel
from rocketpy.motors.throttle_profile import ThrottleProfile


def make_engine(ignition_delay=0.0, shutdown_delay=0.0):
    return EngineModel(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=ignition_delay,
        shutdown_delay_s=shutdown_delay,
    )


def test_profile_applies_ignition_and_shutdown_delays():
    engine = make_engine(ignition_delay=0.2, shutdown_delay=0.1)
    profile = ThrottleProfile.from_commands(
        [(1.0, True, 1.0), (2.0, False, 0.0)],
        engine,
        usable_propellant=10.0,
    )
    assert not profile.on_at(0.0)
    assert not profile.on_at(1.19)
    assert profile.on_at(1.2)
    assert profile.throttle_at(1.2) == 1.0
    assert profile.mass_flow_at(1.2) == 0.5
    assert profile.on_at(2.09)
    assert not profile.on_at(2.1)
    assert profile.throttle_at(2.1) == 0.0
    # Effective boundaries are ignition and delayed cut-off.
    assert profile.boundaries == pytest.approx((1.2, 2.1))
    assert profile.on_segments[0][:3] == pytest.approx((1.2, 2.1, 1.0))
    assert not profile.propellant_exhausted


def test_profile_immediate_throttle_change_while_on():
    engine = make_engine(ignition_delay=0.1, shutdown_delay=0.1)
    profile = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (1.0, True, 0.5),
            (1.5, False, 0.0),
        ],
        engine,
        usable_propellant=10.0,
    )
    assert profile.on_at(0.1)
    assert profile.throttle_at(0.99) == 1.0
    assert profile.throttle_at(1.0) == 0.5
    assert profile.mass_flow_at(1.0) == pytest.approx(0.25)
    assert profile.on_at(1.59)
    assert not profile.on_at(1.6)
    assert profile.boundaries == pytest.approx((0.1, 1.0, 1.6))
    # Delay after gauge/off does not double-count.
    assert profile.propellant_used_at(1.0) == pytest.approx(0.5 * 0.9)
    assert profile.propellant_used_at(1.6) == pytest.approx(0.5 * 0.9 + 0.25 * 0.6)


def test_profile_boundary_query_semantics_and_restart():
    engine = make_engine(ignition_delay=0.0, shutdown_delay=0.0)
    profile = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (1.0, False, 0.0),
            (2.0, True, 0.25),
            (3.0, False, 0.0),
        ],
        engine,
        usable_propellant=10.0,
    )
    assert profile.on_at(0.0)
    assert profile.throttle_at(1.0) == 0.0
    assert profile.on_at(1.0) is False
    assert profile.on_at(2.0)
    assert profile.throttle_at(2.0) == pytest.approx(0.25)
    assert profile.mass_flow_at(2.0) == pytest.approx(0.125)
    assert profile.on_at(3.0) is False
    assert profile.vacuum_thrust_at(2.0) == pytest.approx(250.0)
    assert profile.thrust_at(2.0, 100000.0) == pytest.approx(50.0)
    assert profile.boundaries == pytest.approx((1.0, 2.0, 3.0))


def test_profile_no_commands_is_off_forever():
    engine = make_engine()
    profile = ThrottleProfile.from_commands([], engine, usable_propellant=1.0)
    for t in (0.0, 1.0, 100.0):
        assert not profile.on_at(t)
        assert profile.thrust_at(t, 101325.0) == 0.0
        assert profile.propellant_used_at(t) == 0.0
    assert profile.on_segments == []
    assert profile.boundaries == ()


def test_profile_exhaustion_truncates_mid_segment_exactly():
    engine = make_engine(ignition_delay=0.1, shutdown_delay=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0), (2.0, False, 0.0)],
        engine,
        usable_propellant=0.3,  # 0.6 s at 0.5 kg/s -> starts 0.1, ends 0.7
    )
    assert profile.propellant_exhausted
    assert profile.exhaustion_time == pytest.approx(0.7)
    assert profile.on_at(0.69)
    assert not profile.on_at(0.7)
    assert not profile.on_at(1.5)
    assert profile.throttle_at(0.7) == 0.0
    assert profile.propellant_used_at(0.7) == pytest.approx(0.3)
    assert profile.propellant_used_at(10.0) == pytest.approx(0.3)
    assert profile.propellant_mass_at(0.5) == pytest.approx(0.1)
    assert profile.propellant_mass_at(10.0) == pytest.approx(0.0)
    assert profile.boundaries == pytest.approx((0.1, 0.7))
    segment = profile.on_segments[0]
    assert segment[0] == pytest.approx(0.1)
    assert segment[1] == pytest.approx(0.7)
    assert segment[2] == 1.0
    assert segment[3] == pytest.approx(0.5)
    # Profile cannot resume after exhaustion even though a restart is scheduled.
    profile2 = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (0.5, False, 0.0),
            (1.0, True, 0.5),
        ],
        engine,
        usable_propellant=0.3,
    )
    # First burn uses 0.2 kg; restart at 0.5 throttle uses remaining 0.1 kg in
    # 0.4 s, so exhaustion is at 1.1 + 0.4 = 1.5 s.
    assert profile2.propellant_used_at(0.5) == pytest.approx(0.2)
    assert profile2.on_at(1.1)
    assert profile2.exhaustion_time == pytest.approx(1.5)
    assert not profile2.on_at(1.5)


def test_profile_exhaustion_at_exact_segment_end_blocks_restart():
    engine = make_engine()
    profile = ThrottleProfile.from_commands(
        [
            (0.0, True, 1.0),
            (1.0, False, 0.0),
            (2.0, True, 1.0),
        ],
        engine,
        usable_propellant=0.5,  # exactly 1 s at 0.5 kg/s
    )
    assert profile.propellant_exhausted
    assert profile.exhaustion_time == pytest.approx(1.0)
    assert not profile.on_at(1.0)
    assert not profile.on_at(2.5)
    assert profile.propellant_mass_at(5.0) == pytest.approx(0.0)


def test_profile_zero_usable_propellant_exhausts_immediately():
    engine = make_engine(ignition_delay=0.1)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 1.0)], engine, usable_propellant=0.0
    )
    assert profile.propellant_exhausted
    assert profile.exhaustion_time == pytest.approx(0.1)
    assert not profile.on_at(0.1)
    assert profile.propellant_used_at(1.0) == 0.0


def test_profile_prefix_integrals_match_independent_overlap_sum():
    engine = make_engine(ignition_delay=0.07, shutdown_delay=0.03)
    rng = np.random.default_rng(42)
    commands = []
    t = 0.0
    for index in range(12):
        if index % 2 == 0:
            commands.append((t, True, float(rng.choice([0.2, 0.5, 0.8, 1.0]))))
            t += float(rng.uniform(0.3, 1.2))
        else:
            commands.append((t, False, 0.0))
            t += float(rng.uniform(0.9, 1.8))
    if commands[-1][1] is not False:
        commands.append((t, False, 0.0))
    # Last state is off, so all on-segments are finite.
    profile = ThrottleProfile.from_commands(commands, engine, usable_propellant=100.0)
    segments = profile.on_segments
    assert all(math.isfinite(seg[1]) for seg in segments)

    def overlap_sum(query_t):
        total = 0.0
        for start, end, _throttle, mdot in segments:
            overlap = max(0.0, min(query_t, end) - start)
            total += mdot * overlap
        return total

    for query_t in np.linspace(0.0, t + 3.0, 200):
        assert profile.propellant_used_at(query_t) == pytest.approx(
            overlap_sum(float(query_t)), rel=1e-12, abs=1e-12
        )


@pytest.mark.parametrize(
    "schedule,message",
    [
        ([(1.0, True, 0.5), (0.5, False, 0.0)], "strictly increasing"),
        ([(0.0, True, 0.1)], "outside"),
        ([(0.0, True, 1.0), (1.0, False, 0.2)], "non-zero throttle"),
        ([(0.0, False, 0.0)], "already off"),
        ([(0.0, True, 1.0), (0.02, True, 0.5)], "overlaps"),
        ([(-1.0, True, 0.5)], "non-negative"),
    ],
)
def test_profile_validation_errors(schedule, message):
    engine = make_engine(ignition_delay=0.1, shutdown_delay=0.1)
    with pytest.raises(ValueError, match=message):
        ThrottleProfile.from_commands(schedule, engine, usable_propellant=5.0)


def test_profile_repr_and_ignition_change_sequence():
    engine = make_engine(ignition_delay=0.05, shutdown_delay=0.0)
    profile = ThrottleProfile.from_commands(
        [(0.0, True, 0.2), (0.5, True, 0.5), (1.0, False, 0.0)],
        engine,
        usable_propellant=1.0,
    )
    assert "ThrottleProfile" in repr(profile)
    assert profile.throttle_at(0.05) == 0.2
    assert profile.throttle_at(0.5) == 0.5
    assert profile.mass_flow_at(0.5) == 0.25
    assert profile.propellant_used_at(1.0) == pytest.approx(
        0.1 * (0.5 - 0.05) + 0.25 * 0.5
    )
    assert not profile.propellant_exhausted
    assert profile.exhaustion_time is None
