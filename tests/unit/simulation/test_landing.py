"""Unit tests for WP5 landing geometry, results and cut-off wrapper."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from rocketpy import EngineModel, LandingGear, ThrottleProfile
from rocketpy.rocket.aero_surface import NoseCone
from rocketpy.simulation.landing import (
    LandingCriteria,
    LandingPad,
    LandingResult,
    TouchdownEvent,
    _CutoffPropulsionSource,
    airframe_axial_extent_body,
    capsule_lowest_altitude,
    convex_hull_2d,
    evaluate_landing,
    find_first_root,
    foot_geometry,
    rotation_matrix,
    support_polygon_margin,
    tilt_angle_deg,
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


def symmetric_gear(mass=0.0, **overrides):
    params = dict(
        n_legs=4,
        leg_length=0.5,
        foot_radius=0.4,
        mount_position=(0.0, 0.0, 0.0),
        leg_mass=mass,
    )
    params.update(overrides)
    return LandingGear(**params)


# ---------------------------------------------------------------------------
# Pad and criteria
# ---------------------------------------------------------------------------


def test_landing_pad_attributes_validation_and_repr():
    pad = LandingPad(x=1.5, y=-2.0, height=0.75)
    assert pad.x == 1.5
    assert pad.y == -2.0
    assert pad.height == 0.75
    assert "LandingPad" in repr(pad)
    assert "0.750" in repr(pad)
    default = LandingPad()
    assert (default.x, default.y, default.height) == (0.0, 0.0, 0.0)
    for kwargs, error, match in [
        (dict(height=-0.1), ValueError, "non-negative"),
        (dict(height=float("nan")), ValueError, "finite"),
        (dict(x="far"), TypeError, "real number"),
        (dict(y=True), TypeError, "real number"),
    ]:
        with pytest.raises(error, match=match):
            LandingPad(**kwargs)


def test_landing_criteria_validation_and_repr():
    criteria = LandingCriteria()
    assert criteria.max_sink_rate == 2.0
    assert criteria.max_lateral_speed == 0.5
    assert criteria.max_tilt_deg == 8.0
    assert criteria.max_miss_distance == 0.5
    assert "LandingCriteria" in repr(criteria)
    with pytest.raises(ValueError, match="between 0 and 180"):
        LandingCriteria(max_tilt_deg=180.1)
    with pytest.raises(ValueError, match="non-negative"):
        LandingCriteria(max_sink_rate=-1.0)
    with pytest.raises(TypeError, match="real number"):
        LandingCriteria(max_miss_distance="close")


def test_landing_criteria_margins_and_check():
    criteria = LandingCriteria(
        max_sink_rate=2.0,
        max_lateral_speed=0.5,
        max_tilt_deg=8.0,
        max_miss_distance=0.5,
    )
    result = LandingResult(
        criteria,
        outcome="touchdown",
        touchdown_time=1.0,
        sink_rate=1.5,
        lateral_speed=0.5,
        tilt_deg=9.0,
        miss_distance=0.1,
    )
    assert result.criteria_margins == pytest.approx(
        {
            "sink_rate": 0.5,
            "lateral_speed": 0.0,
            "tilt_deg": -1.0,
            "miss_distance": 0.4,
        }
    )
    assert result.criteria_results == {
        "sink_rate": True,
        "lateral_speed": True,
        "tilt_deg": False,
        "miss_distance": True,
    }
    assert result.criteria_passed is False
    empty = LandingResult(criteria, outcome="no_touchdown")
    assert empty.criteria_margins == {
        "sink_rate": None,
        "lateral_speed": None,
        "tilt_deg": None,
        "miss_distance": None,
    }
    assert empty.criteria_results == {
        "sink_rate": False,
        "lateral_speed": False,
        "tilt_deg": False,
        "miss_distance": False,
    }
    assert empty.criteria_passed is False


# ---------------------------------------------------------------------------
# Result and event semantics
# ---------------------------------------------------------------------------


def test_touchdown_event_copies_data_and_repr():
    state = np.zeros(13)
    foot_heights = np.array([0.0, 0.1])
    event = TouchdownEvent(
        2.0,
        state,
        kind="body_impact",
        first_contact_leg=None,
        foot_heights=foot_heights,
        contact_leg_indices=[0, 1],
        body_altitude=0.0,
    )
    state[2] = 99.0
    foot_heights[0] = 99.0
    assert event.time == 2.0
    assert event.state[2] == 0.0
    assert event.kind == "body_impact"
    assert event.first_contact_leg is None
    assert event.foot_heights[0] == 0.0
    assert event.contact_leg_indices == (0, 1)
    assert event.body_altitude == 0.0
    assert "body_impact" in repr(event)


def test_landing_result_touchdown_success_and_tip_over():
    criteria = LandingCriteria()
    stable = LandingResult(
        criteria,
        outcome="touchdown",
        touchdown_time=1.0,
        touchdown_state=np.zeros(13),
        touchdown_position=(0.0, 0.0, 1.0),
        touchdown_velocity=(0.0, 0.0, -1.0),
        sink_rate=1.0,
        lateral_speed=0.2,
        tilt_deg=3.0,
        miss_distance=0.1,
        support_polygon_margin=0.25,
        engine_on_at_touchdown=False,
        propellant_remaining=0.5,
        event=TouchdownEvent(1.0, np.zeros(13)),
    )
    assert stable.stable is True
    assert stable.tip_over is False
    assert stable.success is True
    assert stable.engine_on_at_contact is False
    summary = stable.summary()
    assert summary["outcome"] == "touchdown"
    assert summary["success"] is True
    assert summary["touchdown_time"] == 1.0
    assert summary["support_polygon_margin"] == 0.25
    assert summary["propellant_remaining"] == 0.5
    assert "LandingResult" in repr(stable)

    boundary = LandingResult(
        criteria,
        outcome="touchdown",
        touchdown_time=1.0,
        sink_rate=0.0,
        lateral_speed=0.0,
        tilt_deg=0.0,
        miss_distance=0.0,
        support_polygon_margin=0.0,
    )
    assert boundary.stable is False
    assert boundary.tip_over is True
    assert boundary.success is False

    outside = LandingResult(
        criteria,
        outcome="touchdown",
        touchdown_time=1.0,
        sink_rate=0.0,
        lateral_speed=0.0,
        tilt_deg=0.0,
        miss_distance=0.0,
        support_polygon_margin=-0.1,
    )
    assert outside.tip_over is True


def test_landing_result_body_impact_and_no_touchdown_never_succeed():
    criteria = LandingCriteria(
        max_sink_rate=100.0,
        max_lateral_speed=100.0,
        max_tilt_deg=100.0,
        max_miss_distance=100.0,
    )
    for outcome in ("body_impact", "no_touchdown"):
        result = LandingResult(
            criteria,
            outcome=outcome,
            sink_rate=0.1,
            lateral_speed=0.0,
            tilt_deg=0.0,
            miss_distance=0.0,
            support_polygon_margin=1.0,
        )
        assert result.criteria_passed is True
        assert result.success is False
    no_contact = LandingResult(criteria)
    assert no_contact.touchdown_time is None
    assert no_contact.stable is False
    assert no_contact.tip_over is None
    assert no_contact.success is False
    with pytest.raises(ValueError, match="outcome"):
        LandingResult(outcome="landed")
    with pytest.raises(TypeError, match="criteria"):
        LandingResult(criteria="bad")
    with pytest.raises(TypeError, match="TouchdownEvent"):
        LandingResult(event="bad")
    with pytest.raises(TypeError, match="LandingPad"):
        LandingResult(pad="bad")


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------


def test_convex_hull_2d_and_margins():
    points = np.array(
        [
            [0.0, 0.0],
            [2.0, 0.0],
            [2.0, 2.0],
            [0.0, 2.0],
            [1.0, 1.0],
            [1.0, 0.5],
            [1.0, 1.0],
        ]
    )
    hull = convex_hull_2d(points)
    assert hull.shape == (4, 2)
    # Counter-clockwise square.
    signed_area = 0.5 * sum(
        hull[index, 0] * hull[(index + 1) % 4, 1]
        - hull[(index + 1) % 4, 0] * hull[index, 1]
        for index in range(4)
    )
    assert signed_area == pytest.approx(4.0)
    assert {tuple(point) for point in hull} == {
        (0.0, 0.0),
        (2.0, 0.0),
        (2.0, 2.0),
        (0.0, 2.0),
    }
    # Duplicate / collinear points collapse appropriately.
    assert convex_hull_2d([[0, 0], [0, 0], [1, 0], [1, 0]]).shape[0] == 2
    assert convex_hull_2d([[0, 0], [1, 0], [2, 0]]).shape[0] == 2
    with pytest.raises(ValueError, match="\\(n, 2\\)"):
        convex_hull_2d([[0, 0, 0]])
    with pytest.raises(ValueError, match="finite"):
        convex_hull_2d([[0, float("nan")]])


def test_support_polygon_margin_hand_calculations():
    square = np.array([[1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0], [1.0, -1.0]])
    assert support_polygon_margin(square) == pytest.approx(1.0)
    # Equilateral triangle of circumradius 1: inradius = 0.5.
    angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    triangle = np.array([[math.cos(a), math.sin(a)] for a in angles])
    assert support_polygon_margin(triangle) == pytest.approx(0.5)
    # CoM on an edge is the boundary (margin 0), outside is negative.
    boundary = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 2.0]])
    assert support_polygon_margin(boundary) == pytest.approx(0.0)
    outside = np.array([[1.0, 0.0], [2.0, 0.0], [1.0, 1.0]])
    assert support_polygon_margin(outside) == pytest.approx(-1.0)
    # Degenerate footprint is unstable.
    assert support_polygon_margin([[0, 0], [1, 0], [2, 0]]) == float("-inf")


def test_tilt_angle_deg_rotation_cases():
    assert tilt_angle_deg([1.0, 0.0, 0.0, 0.0]) == pytest.approx(0.0)
    theta = math.radians(30.0)
    pitch = [math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0]
    assert tilt_angle_deg(pitch) == pytest.approx(30.0)
    roll_90 = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    assert tilt_angle_deg(roll_90) == pytest.approx(90.0)
    assert tilt_angle_deg([0.0, 1.0, 0.0, 0.0]) == pytest.approx(180.0)
    yaw = [0.0, 0.0, 0.0, 1.0]
    assert tilt_angle_deg(yaw) == pytest.approx(0.0)
    with pytest.raises(ValueError, match="non-zero"):
        tilt_angle_deg([0.0, 0.0, 0.0, 0.0])


def test_foot_geometry_returns_rotated_offsets_and_altitudes():
    gear = symmetric_gear()
    state = [1.0, 2.0, 10.0, 0.0, 0.0, 0.0]
    rotated, altitudes = foot_geometry(gear, state, [1.0, 0.0, 0.0, 0.0])
    assert rotated.shape == (4, 3)
    assert np.allclose(altitudes, 10.0 - 0.5)
    matrix = rotation_matrix([1.0, 0.0, 0.0, 0.0])
    assert isinstance(matrix, object)
    assert np.allclose(rotated[:, 0], gear.leg_tip_positions_body[:, 0])
    assert np.allclose(altitudes, 10.0 + rotated[:, 2])


def test_airframe_axial_extent_body_tail_and_nose_positions():
    nose = NoseCone(length=0.4, kind="conical", base_radius=0.1, rocket_radius=0.1)
    surface_components = [
        SimpleNamespace(component=nose, position=SimpleNamespace(z=2.0)),
        SimpleNamespace(component="fins", position=SimpleNamespace(z=0.5)),
    ]

    class Surfaces:
        def __iter__(self):
            return iter(surface_components)

    rocket = SimpleNamespace(
        _csys=1, nozzle_position=-1.0, aerodynamic_surfaces=Surfaces()
    )
    assert airframe_axial_extent_body(rocket) == pytest.approx((-1.0, 2.0))
    # Nose-to-tail flips all user-frame positions into the body frame.
    rocket = SimpleNamespace(
        _csys=-1, nozzle_position=1.0, aerodynamic_surfaces=Surfaces()
    )
    rocket.aerodynamic_surfaces = type(
        "Surfaces",
        (),
        {
            "__iter__": staticmethod(
                lambda: iter(
                    [
                        SimpleNamespace(
                            component=nose, position=SimpleNamespace(z=-2.0)
                        ),
                        SimpleNamespace(
                            component="fins", position=SimpleNamespace(z=-0.5)
                        ),
                    ]
                )
            )
        },
    )()
    assert airframe_axial_extent_body(rocket) == pytest.approx((-1.0, 2.0))
    minimal = SimpleNamespace(_csys=1, nozzle_position=None, aerodynamic_surfaces=None)
    assert airframe_axial_extent_body(minimal) == pytest.approx((0.0, 0.0))


def test_capsule_lowest_altitude_matches_segment_and_radius():
    state = [0.0, 0.0, 10.0, 0.0, 0.0, 0.0]
    assert capsule_lowest_altitude(
        state, [1.0, 0.0, 0.0, 0.0], 0.1, -1.0, 2.0
    ) == pytest.approx(10.0 - 1.0 - 0.1)
    # CoM shift moves the segment relative to the CoM altitude.
    assert capsule_lowest_altitude(
        state, [1.0, 0.0, 0.0, 0.0], 0.1, -1.0, 2.0, com_z_body=0.5
    ) == pytest.approx(10.0 - 1.5 - 0.1)
    # 90 degree roll makes the body axis horizontal.
    roll_90 = [math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0]
    assert capsule_lowest_altitude(state, roll_90, 0.1, -1.0, 2.0) == pytest.approx(
        10.0 - 0.1
    )
    # 180 degree pitch reverses the axial extent.
    assert capsule_lowest_altitude(
        state, [0.0, 1.0, 0.0, 0.0], 0.1, -1.0, 2.0
    ) == pytest.approx(10.0 - 2.0 - 0.1)
    with pytest.raises(ValueError, match="radius"):
        capsule_lowest_altitude(state, [1, 0, 0, 0], -0.1, -1.0, 2.0)
    with pytest.raises(TypeError, match="radius"):
        capsule_lowest_altitude(state, [1, 0, 0, 0], "big", -1.0, 2.0)


def test_find_first_root_bracketed_endpoints_and_errors():
    assert find_first_root(lambda t: t * t - 4.0, 0.0, 3.0) == pytest.approx(
        2.0, abs=1e-10
    )
    assert find_first_root(lambda t: t - 1.0, 1.0, 3.0) == 1.0
    assert find_first_root(lambda t: t - 1.0, 0.0, 1.0) == 1.0
    assert find_first_root(lambda t: 0.0, 2.0, 2.0) == 2.0
    with pytest.raises(ValueError, match="not bracketed"):
        find_first_root(lambda t: t * t + 1.0, 0.0, 3.0)
    with pytest.raises(ValueError, match="t_high"):
        find_first_root(lambda t: t, 3.0, 0.0)
    with pytest.raises(ValueError, match="non-finite"):
        find_first_root(lambda t: float("nan"), 0.0, 1.0)
    with pytest.raises(ValueError, match="finite"):
        find_first_root(lambda t: t, 0.0, float("inf"))


def test_evaluate_landing_touchdown_and_body_impact():
    gear = symmetric_gear(leg_length=0.5, foot_radius=0.4)
    rocket = SimpleNamespace(
        _csys=1,
        center_of_mass=SimpleNamespace(get_value_opt=lambda t: 0.25),
    )
    pad = LandingPad(x=0.25, y=0.5, height=0.0)
    state = np.array(
        [0.25, 0.5, 1.75, 0.2, 0.0, -1.5, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    )
    result = evaluate_landing(
        outcome="touchdown",
        criteria=LandingCriteria(),
        gear=gear,
        rocket=rocket,
        profile=None,
        pad=pad,
        time=2.0,
        state=state,
        ground=1.0,
        engine_on_at_touchdown=True,
        propellant_remaining=0.75,
    )
    assert result.outcome == "touchdown"
    assert result.touchdown_time == 2.0
    assert result.touchdown_position == pytest.approx((0.25, 0.5, 1.75))
    assert result.touchdown_velocity == pytest.approx((0.2, 0.0, -1.5))
    assert result.sink_rate == pytest.approx(1.5)
    assert result.lateral_speed == pytest.approx(0.2)
    assert result.miss_distance == pytest.approx(0.0)
    assert result.tilt_deg == pytest.approx(0.0)
    assert result.support_polygon_margin == pytest.approx(0.4 / math.sqrt(2.0))
    assert result.first_contact_leg == 0
    assert result.contact_leg_indices == (0, 1, 2, 3)
    assert np.allclose(result.foot_heights, 0.0, atol=1e-12)
    assert result.engine_on_at_touchdown is True
    assert result.propellant_remaining == 0.75
    assert result.event.kind == "touchdown"
    assert result.event.first_contact_leg == 0
    assert result.event.body_altitude is None
    # Geometry/attitude-only landing still respects stable/criteria flags.
    assert result.stable is True

    body = evaluate_landing(
        outcome="body_impact",
        criteria=LandingCriteria(),
        gear=gear,
        rocket=rocket,
        profile=None,
        pad=pad,
        time=2.5,
        state=state,
        ground=1.0,
        engine_on_at_touchdown=False,
        propellant_remaining=0.4,
    )
    assert body.outcome == "body_impact"
    assert body.touchdown_time is None
    assert body.touchdown_state is None
    assert body.touchdown_position is None
    assert body.touchdown_velocity is None
    assert body.first_contact_leg is None
    assert body.contact_leg_indices == ()
    assert body.body_impact_time == 2.5
    assert np.allclose(body.body_impact_state, state)
    assert body.support_polygon_margin == pytest.approx(0.4 / math.sqrt(2.0))
    assert body.sink_rate == pytest.approx(1.5)
    assert body.tilt_deg == pytest.approx(0.0)
    assert body.miss_distance == pytest.approx(0.0)
    assert body.success is False
    assert body.event.kind == "body_impact"
    assert body.event.first_contact_leg is None


def test_evaluate_landing_validation_and_no_contact():
    gear = symmetric_gear()
    rocket = SimpleNamespace(_csys=1, center_of_dry_mass_position=0.25)
    criteria = LandingCriteria()
    empty = evaluate_landing(
        outcome="no_touchdown",
        criteria=criteria,
        gear=gear,
        rocket=rocket,
        profile=None,
        pad=LandingPad(),
        time=None,
        state=None,
        engine_on_at_touchdown=None,
        propellant_remaining=None,
    )
    assert empty.outcome == "no_touchdown"
    assert empty.event is None
    with pytest.raises(ValueError, match="13-element"):
        evaluate_landing(
            outcome="touchdown",
            criteria=criteria,
            gear=gear,
            rocket=rocket,
            profile=None,
            pad=LandingPad(),
            time=1.0,
            state=np.zeros(12),
            ground=0.0,
        )
    with pytest.raises(ValueError, match="outcome"):
        evaluate_landing(
            outcome="no_touchdown",
            criteria=criteria,
            gear=gear,
            rocket=rocket,
            profile=None,
            pad=LandingPad(),
            time=1.0,
            state=np.zeros(13),
            ground=0.0,
        )
    with pytest.raises(TypeError, match="criteria"):
        evaluate_landing(
            outcome="no_touchdown",
            criteria=object(),
            gear=gear,
            rocket=rocket,
            profile=None,
            pad=LandingPad(),
            time=None,
            state=None,
        )
    with pytest.raises(TypeError, match="pad"):
        evaluate_landing(
            outcome="no_touchdown",
            criteria=criteria,
            gear=gear,
            rocket=rocket,
            profile=None,
            pad=object(),
            time=None,
            state=None,
        )


# ---------------------------------------------------------------------------
# Cut-off wrapper
# ---------------------------------------------------------------------------


def make_wrapper_profile(commands, usable=10.0, engine=None):
    engine = engine or make_engine()
    profile = ThrottleProfile.from_commands(commands, engine, usable_propellant=usable)
    return engine, profile


def test_cutoff_wrapper_right_continuity_and_propellant_freeze():
    engine, profile = make_wrapper_profile(
        [(0.0, True, 1.0), (2.0, True, 0.5), (4.0, False, 0.0)],
        usable=10.0,
    )
    wrapper = _CutoffPropulsionSource(profile, cutoff_time=1.0)
    assert wrapper.engine is engine
    assert wrapper.usable_propellant == 10.0
    assert "CutoffPropulsionSource" in repr(wrapper)
    # Before cutoff: fully delegated.
    assert wrapper.on_at(0.5) is True
    assert wrapper.throttle_at(0.5) == pytest.approx(1.0)
    assert wrapper.mass_flow_at(0.5) == pytest.approx(0.5)
    assert wrapper.thrust_at(0.5) == pytest.approx(1000.0)
    assert wrapper.vacuum_thrust_at(0.5) == pytest.approx(1000.0)
    assert wrapper.isp_vacuum_at(0.5) > 0.0
    assert wrapper.propellant_used_at(0.5) == pytest.approx(0.25)
    assert wrapper.propellant_mass_at(0.5) == pytest.approx(9.75)
    frozen_used = profile.propellant_used_at(1.0)
    frozen_mass = profile.propellant_mass_at(1.0)
    # At and after cutoff: engine off, thrust/mdot zero, mass frozen.
    for time in (1.0, 1.5, 3.0, 10.0):
        assert wrapper.on_at(time) is False
        assert wrapper.throttle_at(time) == 0.0
        assert wrapper.mass_flow_at(time) == 0.0
        assert wrapper.thrust_at(time) == 0.0
        assert wrapper.vacuum_thrust_at(time) == 0.0
        assert wrapper.isp_vacuum_at(time) == 0.0
        assert wrapper.propellant_used_at(time) == pytest.approx(frozen_used)
        assert wrapper.propellant_mass_at(time) == pytest.approx(frozen_mass)
    # Unknown attributes delegate.
    assert wrapper.cutoff_time == 1.0
    with pytest.raises(AttributeError):
        _ = wrapper.does_not_exist


def test_cutoff_wrapper_boundaries_segments_and_last_on_time():
    _, profile = make_wrapper_profile(
        [(0.0, True, 1.0), (2.0, True, 0.5), (4.0, False, 0.0)],
        usable=10.0,
    )
    wrapper = _CutoffPropulsionSource(profile, cutoff_time=1.0)
    assert wrapper.boundaries == pytest.approx((1.0,))
    assert np.allclose(wrapper.on_segments, [(0.0, 1.0, 1.0, 0.5)])
    assert wrapper.last_on_time == pytest.approx(1.0)
    # Cutoff during an off segment leaves only earlier on-segments.
    early_cut = _CutoffPropulsionSource(profile, cutoff_time=0.0)
    assert early_cut.boundaries == ()
    assert early_cut.on_segments == []
    assert early_cut.last_on_time == pytest.approx(0.0)
    assert early_cut.on_at(0.0) is False
    # No zero-duration segment is emitted when cutoff equals a segment start.
    at_change = _CutoffPropulsionSource(profile, cutoff_time=2.0)
    assert all(end > start for start, end, _, _ in at_change.on_segments)
    assert np.allclose(at_change.on_segments, [(0.0, 2.0, 1.0, 0.5)])
    # Cutoff exactly at existing transition does not duplicate boundary.
    assert at_change.boundaries == pytest.approx((2.0,))
    with pytest.raises(ValueError, match="finite"):
        _CutoffPropulsionSource(profile, cutoff_time=float("nan"))


def test_cutoff_wrapper_exhaustion_before_and_after_cutoff():
    engine, profile = make_wrapper_profile([(0.0, True, 1.0)], usable=0.25)
    # mdot at throttle 1 is 0.5 kg/s; usable 0.25 exhausts at t=0.5 s.
    assert profile.exhaustion_time == pytest.approx(0.5)
    after_exhaust = _CutoffPropulsionSource(profile, cutoff_time=1.0)
    assert after_exhaust.propellant_exhausted is True
    assert after_exhaust.exhaustion_time == pytest.approx(0.5)
    assert after_exhaust.boundaries == pytest.approx((0.5, 1.0))
    assert np.allclose(after_exhaust.on_segments, [(0.0, 0.5, 1.0, 0.5)])
    assert after_exhaust.last_on_time == pytest.approx(0.5)
    before_exhaust = _CutoffPropulsionSource(profile, cutoff_time=0.25)
    assert before_exhaust.propellant_exhausted is False
    assert before_exhaust.exhaustion_time is None
    assert before_exhaust.boundaries == pytest.approx((0.25,))
    assert np.allclose(before_exhaust.on_segments, [(0.0, 0.25, 1.0, 0.5)])
    assert before_exhaust.last_on_time == pytest.approx(0.25)
    assert before_exhaust.propellant_mass_at(0.25) == pytest.approx(0.125)
    # The wrapper's cached propellant mass is derived from the source at cutoff.
    assert after_exhaust.propellant_mass_at(5.0) == pytest.approx(0.0)
    assert before_exhaust.propellant_mass_at(5.0) == pytest.approx(0.125)
