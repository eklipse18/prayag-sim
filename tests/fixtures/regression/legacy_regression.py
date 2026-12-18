"""Deterministic legacy RocketPy flights used for golden regression tests.

The flights in this module only use RocketPy v1.14.0 public APIs and legacy
motor models (no throttleable additions).  Their outputs were generated from
the pristine v1.14.0 baseline commit and are stored as JSON fixtures.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rocketpy import Environment, Flight, Rocket, SolidMotor
from rocketpy.motors import CylindricalTank, Fluid, HybridMotor
from rocketpy.motors.point_mass_motor import PointMassMotor
from rocketpy.motors.tank import MassFlowRateBasedTank
from rocketpy.rocket.point_mass_rocket import PointMassRocket

ROOT = Path(__file__).resolve().parents[3]

SUMMARY_ATTRIBUTES = (
    "apogee",
    "apogee_time",
    "t_final",
    "max_speed",
    "x_impact",
    "y_impact",
    "impact_velocity",
)

ARRAY_FUNCTIONS = ("x", "y", "z", "vx", "vy", "vz", "speed")


def _standard_environment():
    """Return a deterministic standard-atmosphere launch environment."""
    return Environment(
        latitude=32.990254,
        longitude=-106.974998,
        elevation=1400,
        date=(2024, 6, 21, 12),
    )


def _point_mass_3dof():
    """3-DOF point-mass flight (legacy PointMassMotor)."""
    motor = PointMassMotor(
        str(ROOT / "data/motors/aerotech/AeroTech_K828FJ.eng"),
        dry_mass=1.0,
        propellant_initial_mass=1.373,
        burn_time=2.43,
    )
    rocket = PointMassRocket(
        radius=0.078,
        mass=17.227,
        center_of_mass_without_motor=0,
        power_off_drag=0.43,
        power_on_drag=0.43,
        weathercock_coeff=0.0,
    )
    rocket.add_motor(motor, position=0)
    return Flight(
        rocket=rocket,
        environment=_standard_environment(),
        rail_length=4.2,
        inclination=85,
        heading=0,
        simulation_mode="3 DOF",
    )


def _solid_6dof():
    """6-DOF finned solid-motor flight (legacy SolidMotor)."""
    motor = SolidMotor(
        thrust_source=str(ROOT / "data/motors/aerotech/AeroTech_K828FJ.eng"),
        burn_time=2.43,
        dry_mass=1.0,
        dry_inertia=(0.0, 0.0, 0.0),
        center_of_dry_mass_position=0.0,
        grains_center_of_mass_position=-1.0,
        grain_number=3,
        grain_separation=0.003,
        grain_density=782.4,
        grain_outer_radius=0.042799,
        grain_initial_inner_radius=0.033147,
        grain_initial_height=0.1524,
        nozzle_radius=0.04445,
        throat_radius=0.0214376,
        interpolation_method="linear",
        nozzle_position=-1.1356,
    )
    rocket = Rocket(
        radius=0.078,
        mass=17.227,
        inertia=(0.78267, 0.78267, 0.064244),
        power_off_drag=0.43,
        power_on_drag=0.43,
        center_of_mass_without_motor=0,
    )
    rocket.set_rail_buttons(0.1, -0.5)
    rocket.add_motor(motor, position=-1.1356)
    rocket.add_nose(length=0.242, kind="tangent", position=1.542)
    rocket.add_trapezoidal_fins(
        3,
        span=0.200,
        root_chord=0.280,
        tip_chord=0.125,
        position=-0.75,
    )
    rocket.add_tail(
        top_radius=0.078,
        bottom_radius=0.0675,
        length=0.050,
        position=-1.0856,
    )
    return Flight(
        rocket=rocket,
        environment=_standard_environment(),
        rail_length=4.2,
        inclination=89,
        heading=45,
    )


def _hybrid_6dof():
    """6-DOF hybrid-motor flight matching RocketPy's Defiance example."""
    environment = Environment(
        latitude=47.966527,
        longitude=-81.87413,
        elevation=1383.4,
        date=(2024, 8, 24, 0),
    )
    environment.set_atmospheric_model(type="custom_atmosphere", wind_v=1.0, wind_u=-2.9)
    liquid_oxidizer = Fluid(name="N2O_l", density=960)
    gaseous_oxidizer = Fluid(name="N2O_g", density=1.9277)
    oxidizer_tank = MassFlowRateBasedTank(
        name="oxidizer_tank",
        geometry=CylindricalTank(radius_function=0.0665, height=1.79),
        flux_time=6.5,
        liquid=liquid_oxidizer,
        gas=gaseous_oxidizer,
        initial_liquid_mass=17,
        initial_gas_mass=0,
        liquid_mass_flow_rate_in=0,
        liquid_mass_flow_rate_out=17 / 6.5,
        gas_mass_flow_rate_in=0,
        gas_mass_flow_rate_out=0,
    )
    motor = HybridMotor(
        thrust_source=str(ROOT / "data/rockets/defiance/Thrust_curve.csv"),
        dry_mass=13.832,
        dry_inertia=(1.801, 1.801, 0.0305),
        center_of_dry_mass_position=0.780,
        grain_number=1,
        grain_separation=0,
        grain_outer_radius=0.0665,
        grain_initial_inner_radius=0.061,
        grain_initial_height=1.25,
        grain_density=920,
        nozzle_radius=0.0447,
        throat_radius=0.0234,
        grains_center_of_mass_position=0.377,
        coordinate_system_orientation="nozzle_to_combustion_chamber",
    )
    motor.add_tank(tank=oxidizer_tank, position=2.2)
    rocket = Rocket(
        radius=0.07,
        mass=37.211,
        inertia=(94.14, 94.14, 0.09),
        center_of_mass_without_motor=3.29,
        power_off_drag=str(ROOT / "data/rockets/defiance/DragCurve.csv"),
        power_on_drag=str(ROOT / "data/rockets/defiance/DragCurve.csv"),
        coordinate_system_orientation="tail_to_nose",
    )
    rocket.add_motor(motor, position=0.2)
    rocket.add_nose(length=0.563, kind="vonKarman", position=4.947)
    rocket.add_trapezoidal_fins(
        n=3,
        span=0.115,
        root_chord=0.4,
        tip_chord=0.2,
        position=0.175,
    )
    rocket.add_tail(
        top_radius=0.07,
        bottom_radius=0.064,
        length=0.0597,
        position=0.1,
    )
    rocket.add_parachute(name="main", cd_s=2.2, trigger=305, sampling_rate=100, lag=0)
    rocket.add_parachute(
        name="drogue",
        cd_s=1.55,
        trigger="apogee",
        sampling_rate=100,
        lag=0,
    )
    return Flight(
        rocket=rocket,
        environment=environment,
        inclination=85,
        heading=90,
        rail_length=10,
    )


BUILDERS = {
    "point_mass_3dof": _point_mass_3dof,
    "solid_6dof": _solid_6dof,
    "hybrid_6dof": _hybrid_6dof,
}


def summarize_flight(flight, samples=41):
    """Return scalar and sampled-array outputs for a completed flight."""
    times = np.linspace(0.0, float(flight.t_final), samples)
    return {
        "t_final": float(flight.t_final),
        "scalars": {name: float(getattr(flight, name)) for name in SUMMARY_ATTRIBUTES},
        "sample_times": times.tolist(),
        "arrays": {
            name: [float(value) for value in getattr(flight, name)(times)]
            for name in ARRAY_FUNCTIONS
        },
    }


def build_and_summarize():
    """Build every legacy regression flight and return their summaries."""
    return {name: summarize_flight(builder()) for name, builder in BUILDERS.items()}
