from copy import deepcopy

import pytest

from rocketpy import Actuator, Controller, EngineModel, Rocket
from rocketpy.control import _Controller
from rocketpy.motors import ThrottleableMotor


def make_guidance(time, sampling_rate, state, history, observed, controls):
    controls.ignition = 1.0
    controls.throttle = 0.5
    return {"time": time}


def make_controller(**overrides):
    params = dict(
        guidance_function=make_guidance,
        sampling_rate=10.0,
        actuators={
            "throttle": Actuator(
                limits=(0.2, 1.0), max_rate=2.0, tau=0.1, initial_value=0.2
            )
        },
        initial_observed_variables={"step": 0},
        name="Flight controller",
    )
    params.update(overrides)
    return Controller(**params)


def make_rocket():
    engine = EngineModel(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[200.0, 500.0, 1000.0],
        mass_flow_rate=[0.1, 0.25, 0.5],
        exit_area=0.0,
        min_throttle=0.2,
        max_throttle=1.0,
    )
    motor = ThrottleableMotor(
        engine=engine,
        dry_mass=8.0,
        dry_inertia=(0.2, 0.2, 0.08),
        nozzle_radius=0.03,
        center_of_dry_mass_position=0.2,
        propellant_initial_mass=5.0,
        propellant_residual_mass=0.5,
        propellant_center_of_mass_position=0.8,
        propellant_inertia=(0.4, 0.4, 0.1),
    )
    rocket = Rocket(
        radius=0.06,
        mass=15.0,
        inertia=(1.0, 1.0, 0.2),
        power_off_drag=0.5,
        power_on_drag=0.4,
        center_of_mass_without_motor=0.5,
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.0)
    return rocket


def test_add_controller_stores_definition_in_separate_flight_list():
    rocket = make_rocket()
    controller = make_controller()

    assert rocket._flight_controllers == []
    assert rocket._controllers == []
    assert rocket.add_controller(controller) is None

    assert rocket._flight_controllers == [controller]
    assert rocket._flight_controllers[0] is controller
    assert rocket._controllers == []


def test_add_controller_rejects_non_public_controller_objects():
    rocket = make_rocket()
    legacy = _Controller(
        interactive_objects=[],
        controller_function=make_guidance,
        sampling_rate=10.0,
        initial_observed_variables=None,
    )
    for invalid in (None, object(), legacy, make_guidance):
        with pytest.raises(TypeError, match="Controller"):
            rocket.add_controller(invalid)
    assert rocket._flight_controllers == []
    assert rocket._controllers == []


def test_legacy_controller_list_is_untouched_by_add_controller():
    rocket = make_rocket()

    def legacy_function(time, sampling_rate, state, history, observed, objects):
        return None

    legacy = _Controller(interactive_objects=[], controller_function=legacy_function)
    rocket._add_controllers(legacy)
    controller = make_controller()
    rocket.add_controller(controller)

    assert rocket._controllers == [legacy]
    assert rocket._flight_controllers == [controller]
    assert legacy not in rocket._flight_controllers
    assert controller not in rocket._controllers


def test_rocket_deepcopy_isolates_controller_definition_state():
    rocket = make_rocket()
    controller = make_controller()
    rocket.add_controller(controller)

    cloned = deepcopy(rocket)

    assert cloned is not rocket
    assert cloned._flight_controllers[0] is not controller
    cloned_controller = cloned._flight_controllers[0]
    assert cloned_controller.name == controller.name
    assert cloned_controller.sampling_rate == controller.sampling_rate
    assert (
        cloned_controller.actuators["throttle"] is not controller.actuators["throttle"]
    )
    assert cloned_controller.initial_observed_variables == {"step": 0}

    cloned_controller.actuators["throttle"].reset(0.9)
    cloned_controller.initial_observed_variables["step"] = 4
    assert controller.actuators["throttle"].value == pytest.approx(0.2)
    assert controller.initial_observed_variables == {"step": 0}
    assert rocket._flight_controllers == [controller]


def test_binding_a_controller_never_mutates_the_shared_definition():
    rocket = make_rocket()
    controller = make_controller()
    rocket.add_controller(controller)
    throttle_template = controller.actuators["throttle"]

    first = controller._bind(rocket.motor.engine, rocket.motor.usable_propellant)
    second = controller._bind(rocket.motor.engine, rocket.motor.usable_propellant)
    first.controls.throttle = 0.1
    first.controls.commit(0.0)
    first.controls.throttle = 1.0
    first.controls.commit(0.1)
    first.observed_variables.append({"changed": True})

    assert first.controls._actuators["throttle"] is not throttle_template
    assert second.controls._actuators["throttle"] is not throttle_template
    assert (
        first.controls._actuators["throttle"]
        is not second.controls._actuators["throttle"]
    )
    assert throttle_template.value == pytest.approx(0.2)
    assert throttle_template.command == pytest.approx(0.2)
    assert second.controls.throttle_at(0.1) == 0.0
    assert second.controls.tick_times.size == 0
    assert second.observed_variables == [{"step": 0}]
    assert first.observed_variables[0] is not second.observed_variables[0]
    assert controller.initial_observed_variables == {"step": 0}
