from copy import deepcopy
from inspect import signature
import math
from typing import Iterable

from rocketpy.tools import from_hex_decode, to_hex_encode

from ..prints.controller_prints import _ControllerPrints
from .actuator import Actuator
from .flight_controls import ACTUATOR_CHANNELS, FlightControls


class _Controller:
    """A class for storing and running controllers on a rocket. Controllers
    have a controller function that is called at a specified sampling rate
    during the simulation. The controller function can access and modify
    the objects that are passed to it. The controller function also stores the
    variables of interest in the objects that are passed to it."""

    def __init__(
        self,
        interactive_objects,
        controller_function,
        sampling_rate=None,
        initial_observed_variables=None,
        name="Controller",
    ):
        """Initialize the class with the controller function and the objects to
        be observed.

        Parameters
        ----------
        interactive_objects : list or object
            A collection of objects that the controller function can access and
            potentially modify. This can be either a list of objects or a single
            object. The objects listed here are provided to the controller function
            as the last argument, maintaining the order specified in this list if
            it's a list. The controller function gains the ability to interact with
            and make adjustments to these objects during its execution.
        controller_function : function, callable
            An user-defined function responsible for controlling the simulation.
            This function is expected to take the following arguments, in order:

            1. `time` (float): The current simulation time in seconds.
            2. `sampling_rate` (float or None): The rate at which the controller
               function is called, measured in Hertz (Hz). It is None for
               continuous controllers (called every solver step), so any
               `1 / sampling_rate` computation must guard against None.
            3. `state` (list): The state vector of the simulation, structured as
               `[x, y, z, vx, vy, vz, e0, e1, e2, e3, wx, wy, wz]`.
            4. `state_history` (list): A record of the rocket's state at each
               step throughout the simulation. It is organized as a list of
               lists, ordered oldest to newest, where each sublist is a
               *time-prefixed* state row `[t, x, y, z, vx, vy, vz, e0, e1, e2,
               e3, wx, wy, wz]` (i.e. the same layout as `Flight.solution`, one
               leading `time` element ahead of the `state` layout in item 3).
               The last item corresponds to the most recent recorded step.
            5. `observed_variables` (list): A list containing the variables that
               the controller function returns. The return of each controller
               function call is appended to the observed_variables list. The
               initial value in the first step of the simulation of this list is
               provided by the `initial_observed_variables` argument.
            6. `interactive_objects` (list): A list containing the objects that
               the controller function can interact with. The objects are
               listed in the same order as they are provided in the
               `interactive_objects`.
            7. `sensors` (list): A list of sensors that are attached to the
                rocket. The most recent measurements of the sensors are provided
                with the ``sensor.measurement`` attribute. The sensors are
                listed in the same order as they are added to the rocket.
            8. `environment` (Environment): The environment object containing
                atmospheric conditions, wind data, gravity, and other
                environmental parameters. This allows the controller to access
                environmental data locally without relying on global variables.

            This function will be called during the simulation at the specified
            sampling rate. The function should evaluate and change the interactive
            objects as needed. The function return statement can be used to save
            relevant information in the `observed_variables` list.

            .. note:: The function will be called according to the sampling
               rate specified. If `sampling_rate` is None, the controller
               function is called at every solver step of the simulation.
        sampling_rate : float, optional
            The sampling rate of the controller function in Hertz (Hz). This
            means that the controller function will be called every
            `1/sampling_rate` seconds. If None, it is treated as a
            continuous controller and called at every solver step.
        initial_observed_variables : list, optional
            A list of the initial values of the variables that the controller
            function returns. This list is used to initialize the
            `observed_variables` argument of the controller function. The
            default value is None, which initializes the list as an empty list.
        name : str
            The name of the controller. This will be used for printing and
            plotting.

        Returns
        -------
        None
        """
        self.interactive_objects = interactive_objects
        self.base_controller_function = controller_function
        self.controller_function = self.__init_controller_function(controller_function)
        self.sampling_rate = sampling_rate
        self.initial_observed_variables = initial_observed_variables
        self.name = name
        self.prints = _ControllerPrints(self)

        if initial_observed_variables is not None:
            self.observed_variables = [initial_observed_variables]
        else:
            self.observed_variables = []

    def __init_controller_function(self, controller_function):
        """Checks number of arguments of the controller function and initializes
        it with the correct number of arguments. This is a workaround to allow
        the controller function to receive sensors and environment without breaking changes"""
        sig = signature(controller_function)
        if len(sig.parameters) == 6:
            # pylint: disable=unused-argument
            def new_controller_function(
                time,
                sampling_rate,
                state_vector,
                state_history,
                observed_variables,
                interactive_objects,
                sensors,
                environment,
            ):
                return controller_function(
                    time,
                    sampling_rate,
                    state_vector,
                    state_history,
                    observed_variables,
                    interactive_objects,
                )

        elif len(sig.parameters) == 7:
            # pylint: disable=unused-argument
            def new_controller_function(
                time,
                sampling_rate,
                state_vector,
                state_history,
                observed_variables,
                interactive_objects,
                sensors,
                environment,
            ):
                return controller_function(
                    time,
                    sampling_rate,
                    state_vector,
                    state_history,
                    observed_variables,
                    interactive_objects,
                    sensors,
                )

        elif len(sig.parameters) == 8:
            new_controller_function = controller_function
        else:
            raise ValueError(
                "The controller function must have 6, 7, or 8 arguments. "
                "The arguments must be in the following order: "
                "(time, sampling_rate, state_vector, state_history, "
                "observed_variables, interactive_objects, sensors, environment). "
                "Supported signatures: "
                "6 parameters (no sensors, no environment), "
                "7 parameters (with sensors, no environment), or "
                "8 parameters (with sensors and environment)."
            )
        return new_controller_function

    def __call__(self, time, state_vector, state_history, sensors, environment):
        """Call the controller function. This is used by the simulation class.

        Parameters
        ----------
        time : float
            The time of the simulation in seconds.
        state_vector : list
            The state vector of the simulation, which is defined as:

            `[x, y, z, vx, vy, vz, e0, e1, e2, e3, wx, wy, wz]`.
        state_history : list
            A list containing the state history of the simulation, ordered
            oldest to newest. Each sublist is a *time-prefixed* state row
            `[t, x, y, z, vx, vy, vz, e0, e1, e2, e3, wx, wy, wz]` (the same
            layout as `Flight.solution`, with a leading `time` element ahead of
            the `state_vector` layout). The last item is the most recent
            recorded step.
        sensors : list
            A list of sensors that are attached to the rocket. The most recent
            measurements of the sensors are provided with the
            ``sensor.measurement`` attribute. The sensors are listed in the same
            order as they are added to the rocket.
        environment : Environment
            The environment object containing atmospheric conditions, wind data,
            gravity, and other environmental parameters.

        Returns
        -------
        None
        """
        observed_variables = self.controller_function(
            time,
            self.sampling_rate,
            state_vector,
            state_history,
            self.observed_variables,
            self.interactive_objects,
            sensors,
            environment,
        )
        if observed_variables is not None:
            self.observed_variables.append(observed_variables)

    @property
    def is_continuous(self):
        """bool: True if the controller runs at every solver step (i.e.
        ``sampling_rate`` is None), False if it is sampled at a fixed rate."""
        return self.sampling_rate is None

    def __str__(self):
        if self.is_continuous:
            return f"Controller '{self.name}' with continuous sampling."
        return f"Controller '{self.name}' with sampling rate {self.sampling_rate} Hz."

    def info(self):
        """Prints out summarized information about the controller."""
        self.prints.all()

    def all_info(self):
        """Prints out all information about the controller."""
        self.info()

    def to_dict(self, **kwargs):
        allow_pickle = kwargs.get("allow_pickle", True)

        if allow_pickle:
            controller_function = to_hex_encode(self.controller_function)
        else:
            controller_function = self.controller_function.__name__

        return {
            "controller_function": controller_function,
            "sampling_rate": self.sampling_rate,
            "initial_observed_variables": self.initial_observed_variables,
            "name": self.name,
            "_interactive_objects_hash": hash(self.interactive_objects)
            if not isinstance(self.interactive_objects, Iterable)
            else [hash(obj) for obj in self.interactive_objects],
        }

    @classmethod
    def from_dict(cls, data):
        interactive_objects = data.get("interactive_objects", [])
        controller_function = data.get("controller_function")
        sampling_rate = data.get("sampling_rate")
        initial_observed_variables = data.get("initial_observed_variables")
        name = data.get("name", "Controller")

        try:
            controller_function = from_hex_decode(controller_function)
        except (TypeError, ValueError):
            pass

        obj = cls(
            interactive_objects=interactive_objects,
            controller_function=controller_function,
            sampling_rate=sampling_rate,
            initial_observed_variables=initial_observed_variables,
            name=name,
        )
        setattr(
            obj, "_interactive_objects_hash", data.get("_interactive_objects_hash", [])
        )
        return obj


class Controller:
    """Reusable definition of a sampled throttle/gimbal guidance controller.

    A ``Controller`` is a stateless definition attached to a
    :class:`~rocketpy.rocket.rocket.Rocket` with
    :meth:`Rocket.add_controller <rocketpy.rocket.rocket.Rocket.add_controller>`.
    Every :class:`~rocketpy.simulation.flight.Flight` creates a fresh runtime
    binding with fresh actuator instances and fresh ``observed_variables``, so
    repeated flights and Monte Carlo runs cannot leak control state.

    Parameters
    ----------
    guidance_function : callable
        Called once per control tick.  It may take 6, 7 or 8 positional
        arguments, mirroring the existing controller adapter:
        ``(time, sampling_rate, state, state_history, observed_variables,
        controls, [sensors, [environment]])``.  ``controls`` is a per-flight
        :class:`~rocketpy.control.flight_controls.FlightControls` object:
        assign ``controls.ignition``, ``controls.throttle``,
        ``controls.gimbal_x``, ``controls.gimbal_y`` or
        ``controls.rcs_torque`` to request commands, and read achieved state or
        remaining propellant for feedback.  The function's return value, when
        not ``None``, is appended to ``observed_variables``.
    sampling_rate : float
        Control tick rate in Hz.  Must be finite and positive; continuous-time
        controllers are not supported in this phase.
    actuators : mapping of str to Actuator
        Actuator definitions for command channels (``ignition``, ``throttle``,
        ``gimbal_x``, ``gimbal_y``).  Omitted channels use the defaults of
        :class:`~rocketpy.control.flight_controls.FlightControls`.  Definitions
        are cloned when a flight binds them.
    initial_observed_variables : object, optional
        Optional initial value placed as the first entry of each flight's
        ``observed_variables`` list.  It is deep-copied per flight.
    name : str, optional
        Human-readable controller name.
    """

    _CHANNELS = ACTUATOR_CHANNELS

    def __init__(
        self,
        guidance_function,
        sampling_rate,
        actuators,
        initial_observed_variables=None,
        name="Controller",
    ):
        if not callable(guidance_function):
            raise ValueError("guidance_function must be callable.")
        try:
            rate = float(sampling_rate)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "sampling_rate must be a finite positive number, got "
                f"{sampling_rate!r}."
            ) from error
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError(
                "sampling_rate must be a finite positive number, got "
                f"{sampling_rate!r}."
            )
        if actuators is not None:
            if not hasattr(actuators, "items"):
                raise ValueError(
                    "actuators must be a mapping of channel name to Actuator."
                )
            resolved = {}
            for channel, actuator in actuators.items():
                if channel not in self._CHANNELS:
                    raise ValueError(
                        f"Unknown actuator channel {channel!r}; expected one of "
                        f"{self._CHANNELS}."
                    )
                if not isinstance(actuator, Actuator):
                    raise ValueError(
                        f"Actuator for channel {channel!r} must be an Actuator "
                        "instance."
                    )
                resolved[channel] = actuator
            actuators = resolved
        else:
            actuators = {}

        self.guidance_function = guidance_function
        self.sampling_rate = rate
        self.actuators = actuators
        self.initial_observed_variables = initial_observed_variables
        self.name = str(name)
        # Validate the argument count/adaptation immediately so invalid
        # definitions are rejected at construction.
        self._adapted_guidance = self._adapt_guidance_function(guidance_function)

    @staticmethod
    def _adapt_guidance_function(guidance_function):
        """Wrap 6/7-argument guidance functions to the 8-argument form."""
        sig = signature(guidance_function)
        try:
            parameter_count = len(sig.parameters)
        except (TypeError, ValueError):
            parameter_count = 0
        if parameter_count == 6:

            def adapted(
                time,
                sampling_rate,
                state_vector,
                state_history,
                observed_variables,
                controls,
                sensors,
                environment,
            ):
                return guidance_function(
                    time,
                    sampling_rate,
                    state_vector,
                    state_history,
                    observed_variables,
                    controls,
                )

        elif parameter_count == 7:

            def adapted(
                time,
                sampling_rate,
                state_vector,
                state_history,
                observed_variables,
                controls,
                sensors,
                environment,
            ):
                return guidance_function(
                    time,
                    sampling_rate,
                    state_vector,
                    state_history,
                    observed_variables,
                    controls,
                    sensors,
                )

        elif parameter_count == 8:
            adapted = guidance_function
        else:
            raise ValueError(
                "The guidance function must have 6, 7, or 8 arguments. The "
                "arguments must be in the following order: (time, sampling_rate, "
                "state_vector, state_history, observed_variables, controls, "
                "sensors, environment). Supported signatures: 6 parameters (no "
                "sensors, no environment), 7 parameters (with sensors, no "
                "environment), or 8 parameters (with sensors and environment)."
            )
        return adapted

    @property
    def is_continuous(self):
        """Whether this controller runs continuously (always False here)."""
        return False

    def _bind(self, engine, usable_propellant):
        """Create a fresh per-flight runtime binding."""
        controls = FlightControls(
            engine=engine,
            usable_propellant=usable_propellant,
            actuators=self.actuators,
            sampling_rate=self.sampling_rate,
            name=f"{self.name} Controls",
        )
        observed_variables = []
        if self.initial_observed_variables is not None:
            observed_variables.append(deepcopy(self.initial_observed_variables))
        return _ControllerRuntime(
            definition=self,
            controls=controls,
            observed_variables=observed_variables,
        )

    def __str__(self):
        return (
            f"Controller '{self.name}' sampled at {self.sampling_rate:g} Hz "
            "(throttle/flight controls)."
        )

    def __repr__(self):
        return (
            f"<Controller(name={self.name!r}, "
            f"sampling_rate={self.sampling_rate}, actuators={tuple(self.actuators)})>"
        )


class _ControllerRuntime:
    """Per-flight binding of a public :class:`Controller` definition."""

    _is_flight_controls_runtime = True

    def __init__(self, definition, controls, observed_variables):
        self.definition = definition
        self.controls = controls
        self.sampling_rate = definition.sampling_rate
        self.name = definition.name
        self.observed_variables = observed_variables
        self._guidance = definition._adapted_guidance

    @property
    def is_continuous(self):
        return False

    def __call__(self, time, state_vector, state_history, sensors, environment):
        result = self._guidance(
            time,
            self.sampling_rate,
            state_vector,
            state_history,
            self.observed_variables,
            self.controls,
            sensors,
            environment,
        )
        if result is not None:
            self.observed_variables.append(result)
        return self.controls.commit(time)

    def __repr__(self):
        return (
            f"<ControllerRuntime(name={self.name!r}, "
            f"sampling_rate={self.sampling_rate})>"
        )
