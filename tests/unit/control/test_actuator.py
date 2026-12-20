"""Unit tests for the discrete actuator model."""

import math

import numpy as np
import pytest

from rocketpy.control import Actuator


def test_defaults_use_limits_lower_bound_as_initial_value():
    actuator = Actuator(limits=(0.2, 1.0))
    assert actuator.value == pytest.approx(0.2)
    assert actuator.initial_value == pytest.approx(0.2)
    assert actuator.command == pytest.approx(0.2)
    assert actuator.limits == (0.2, 1.0)
    assert actuator.max_rate is None
    assert actuator.tau == 0.0
    assert actuator.quantization is None

    unbounded = Actuator(limits=None)
    assert unbounded.value == 0.0
    assert unbounded.limits is None


@pytest.mark.parametrize(
    "kwargs",
    [
        {"limits": (1.0, 0.0)},
        {"limits": (0.0, math.inf)},
        {"limits": (math.nan, 1.0)},
        {"limits": (0.0, 1.0, 2.0)},
        {"limits": "bad"},
        {"max_rate": 0.0},
        {"max_rate": -1.0},
        {"max_rate": math.nan},
        {"max_rate": math.inf},
        {"tau": -0.1},
        {"tau": math.nan},
        {"tau": math.inf},
        {"quantization": 0.0},
        {"quantization": -0.1},
        {"quantization": math.nan},
        {"quantization": math.inf},
        {"initial_value": math.nan},
        {"initial_value": math.inf},
    ],
)
def test_invalid_actuator_configuration_raises(kwargs):
    with pytest.raises(ValueError):
        Actuator(**kwargs)


@pytest.mark.parametrize("bad_command", [math.nan, math.inf, -math.inf, "bad"])
def test_invalid_step_command_raises(bad_command):
    actuator = Actuator(limits=(0.0, 1.0))
    with pytest.raises(ValueError):
        actuator.step(bad_command, dt=0.1)


@pytest.mark.parametrize("bad_dt", [-0.1, math.nan, math.inf, "bad"])
def test_invalid_step_dt_raises(bad_dt):
    actuator = Actuator(limits=(0.0, 1.0))
    with pytest.raises(ValueError):
        actuator.step(0.5, dt=bad_dt)


def test_saturation_at_both_limits():
    actuator = Actuator(limits=(0.2, 1.0), tau=0.0, initial_value=0.5)
    assert actuator.step(5.0, dt=0.1) == pytest.approx(1.0)
    assert actuator.step(-3.0, dt=0.1) == pytest.approx(0.2)
    assert actuator.command == pytest.approx(-3.0)
    assert 0.2 <= actuator.value <= 1.0


def test_pure_rate_limit_ramps_at_max_rate_and_stops_at_target():
    actuator = Actuator(limits=(0.0, 1.0), max_rate=0.5, tau=0.0, initial_value=0.0)
    values = [actuator.step(1.0, dt=0.1) for _ in range(25)]
    expected_ramp = [min(0.05 * (index + 1), 1.0) for index in range(25)]
    assert values == pytest.approx(expected_ramp)
    for previous, current in zip([0.0, *values[:-1]], values):
        assert abs(current - previous) <= 0.5 * 0.1 + 1e-12
    assert values[-1] == pytest.approx(1.0)

    down = actuator.step(0.0, dt=0.1)
    assert down == pytest.approx(0.95)
    assert down == pytest.approx(1.0 - 0.5 * 0.1)


def test_first_order_lag_matches_analytic_step_response():
    tau = 0.4
    dt = 0.1
    target = 1.0
    actuator = Actuator(limits=(0.0, 2.0), tau=tau, initial_value=0.0)
    x = 0.0
    for index in range(1, 16):
        x = actuator.step(target, dt=dt)
        assert x == pytest.approx(
            target - target * math.exp(-(index * dt) / tau), rel=1e-12, abs=1e-14
        )


def test_first_order_lag_mid_run_target_change():
    tau = 0.25
    dt = 0.05
    actuator = Actuator(limits=(0.0, 2.0), tau=tau, initial_value=0.0)
    x = 0.0
    for _ in range(8):
        x = actuator.step(1.0, dt=dt)
    expected = 1.0 - math.exp(-(8 * dt) / tau)
    assert x == pytest.approx(expected)

    new_target = 0.3
    for _ in range(5):
        previous = x
        x = actuator.step(new_target, dt=dt)
        expected_next = new_target + (previous - new_target) * math.exp(-dt / tau)
        assert x == pytest.approx(expected_next)
    assert x == pytest.approx(
        new_target + (expected - new_target) * math.exp(-(5 * dt) / tau)
    )


def test_quantization_rounds_target_and_initial_value():
    actuator = Actuator(
        limits=(0.0, 1.0), quantization=0.25, tau=0.0, initial_value=0.38
    )
    assert actuator.initial_value == pytest.approx(0.5)
    assert actuator.value == pytest.approx(0.5)
    assert actuator.step(0.37, dt=0.1) == pytest.approx(0.25)
    assert actuator.step(0.13, dt=0.1) == pytest.approx(0.25)
    assert actuator.step(0.63, dt=0.1) == pytest.approx(0.75)

    signed = Actuator(limits=(-1.0, 1.0), quantization=0.5, tau=0.0, initial_value=-0.7)
    assert signed.value == pytest.approx(-0.5)
    assert signed.step(-0.8, dt=0.1) == pytest.approx(-1.0)
    assert signed.step(0.74, dt=0.1) == pytest.approx(0.5)


def test_step_order_saturate_quantize_lag_rate_clamp_limit_clamp():
    actuator = Actuator(
        limits=(0.0, 1.0),
        quantization=0.2,
        max_rate=2.0,
        tau=0.0,
        initial_value=0.0,
    )
    # Command 1.5 saturates to 1.0 (already a quantized multiple).
    # tau=0 snaps internally to 1.0, then max_rate=2.0 with dt=0.05 clamps
    # the final output change to 0.1.
    assert actuator.step(1.5, dt=0.05) == pytest.approx(0.1)
    # Command 0.55 quantizes to 0.6; snap to 0.6 is clamped to +0.1.
    assert actuator.step(0.55, dt=0.05) == pytest.approx(0.2)
    assert actuator.value <= 1.0

    # Lag plus rate clamp: lag wants to move toward 1.0, rate limits it.
    lagged = Actuator(limits=(0.2, 1.0), max_rate=0.5, tau=0.1, initial_value=0.2)
    value = lagged.step(1.0, dt=0.1)
    assert value == pytest.approx(0.25)
    value = lagged.step(1.0, dt=0.1)
    assert value == pytest.approx(0.3)


def test_zero_dt_no_movement_unless_snap_without_rate_limit():
    lagged = Actuator(limits=(0.0, 1.0), tau=0.5, initial_value=0.25)
    assert lagged.step(1.0, dt=0.0) == pytest.approx(0.25)
    assert lagged.step(1.0) == pytest.approx(0.25)

    snappy = Actuator(limits=(0.0, 1.0), tau=0.0, initial_value=0.25)
    assert snappy.step(1.0, dt=0.0) == pytest.approx(1.0)

    limited = Actuator(limits=(0.0, 1.0), max_rate=2.0, tau=0.0, initial_value=0.25)
    assert limited.step(1.0, dt=0.0) == pytest.approx(0.25)


def test_reset_and_copy_restore_and_isolate_state():
    actuator = Actuator(
        limits=(0.0, 1.0),
        quantization=0.25,
        tau=0.0,
        initial_value=0.5,
        name="Test",
    )
    assert actuator.step(1.0, dt=0.1) == pytest.approx(1.0)
    assert actuator.reset() == pytest.approx(0.5)
    assert actuator.value == pytest.approx(0.5)
    assert actuator.command == pytest.approx(0.5)
    assert actuator.reset(0.61) == pytest.approx(0.5)
    assert actuator.reset(1.4) == pytest.approx(1.0)

    clone = actuator.copy()
    assert clone is not actuator
    assert clone.name == "Test"
    assert clone.limits == actuator.limits
    assert clone.initial_value == actuator.initial_value
    clone.step(0.0, dt=0.1)
    assert clone.value == pytest.approx(0.0)
    assert actuator.value == pytest.approx(1.0)
