"""Engine throttle-range feasibility checks for powered landing.

A throttleable landing engine must be able to produce both less than and more
than the vehicle's landing weight at landing-site ambient pressure.  If the
minimum throttle thrust exceeds weight, the vehicle cannot throttle down to
hover/terminal descent; if maximum thrust is below weight, it cannot arrest
the descent.
"""

from __future__ import annotations

import json
from pathlib import Path

from .engine_model import G0, EngineModel


def check_throttle_feasibility(
    engine,
    landing_mass,
    ambient_pressure=101325.0,
    gravity=G0,
):
    """Check whether ``engine`` can hover a given landing mass.

    Parameters
    ----------
    engine : EngineModel
        Engine model with a fitted throttle map.
    landing_mass : float
        Vehicle mass at landing (dry + residual propellant + landing gear), kg.
    ambient_pressure : float, optional
        Landing-site ambient pressure in Pa.  Default sea-level standard.
    gravity : float, optional
        Local gravitational acceleration in m/s².  Default 9.80665.

    Returns
    -------
    dict
        Keys: ``feasible``, ``can_throttle_below_weight``,
        ``can_support_weight``, ``landing_mass_kg``, ``weight_N``,
        ``min_throttle_thrust_N``, ``max_throttle_thrust_N``,
        ``min_hover_mass_kg``, ``max_hover_mass_kg``, ``min_throttle``,
        ``max_throttle``, ``ambient_pressure_Pa``.  A human-readable
        ``message`` is included.
    """
    if not isinstance(engine, EngineModel):
        raise TypeError("engine must be an EngineModel instance.")
    mass = float(landing_mass)
    if mass <= 0:
        raise ValueError("landing_mass must be positive.")
    gravity = float(gravity)
    if gravity <= 0:
        raise ValueError("gravity must be positive.")
    min_thrust = engine.thrust(engine.min_throttle, ambient_pressure)
    max_thrust = engine.thrust(engine.max_throttle, ambient_pressure)
    weight = mass * gravity
    can_throttle_below_weight = min_thrust <= weight
    can_support_weight = max_thrust >= weight
    feasible = can_throttle_below_weight and can_support_weight
    min_hover_mass = min_thrust / gravity
    max_hover_mass = max_thrust / gravity
    if feasible:
        message = (
            f"Feasible: weight {weight:.1f} N lies within throttle range "
            f"[{min_thrust:.1f}, {max_thrust:.1f}] N at {ambient_pressure:.0f} Pa."
        )
    elif not can_support_weight:
        message = (
            f"Infeasible: maximum thrust {max_thrust:.1f} N is below landing "
            f"weight {weight:.1f} N; vehicle cannot support itself."
        )
    else:
        message = (
            f"Infeasible: minimum throttle thrust {min_thrust:.1f} N exceeds "
            f"landing weight {weight:.1f} N; vehicle cannot throttle below "
            "its own weight (minimum hoverable mass is "
            f"{min_hover_mass:.1f} kg)."
        )
    return {
        "engine": engine.name,
        "feasible": feasible,
        "can_throttle_below_weight": can_throttle_below_weight,
        "can_support_weight": can_support_weight,
        "landing_mass_kg": mass,
        "weight_N": weight,
        "min_throttle_thrust_N": min_thrust,
        "max_throttle_thrust_N": max_thrust,
        "min_throttle": engine.min_throttle,
        "max_throttle": engine.max_throttle,
        "min_hover_mass_kg": min_hover_mass,
        "max_hover_mass_kg": max_hover_mass,
        "ambient_pressure_Pa": float(ambient_pressure),
        "message": message,
    }


def feasibility_from_config(engine_config, landing_mass, ambient_pressure=101325.0):
    """Load an engine JSON config and run :func:`check_throttle_feasibility`."""
    engine = (
        engine_config
        if isinstance(engine_config, EngineModel)
        else EngineModel.from_json(engine_config)
    )
    return check_throttle_feasibility(
        engine, landing_mass, ambient_pressure=ambient_pressure
    )


def load_vehicle_config(vehicle_config_path):
    """Load a vehicle JSON config and its referenced engine config.

    The ``engine_config`` path is resolved relative to the vehicle config file.
    The returned dictionary includes the loaded ``engine`` and the resolved
    ``engine_config_path`` alongside the raw JSON fields.
    """
    path = Path(vehicle_config_path)
    with open(path, "r", encoding="utf-8") as file:
        config = json.load(file)
    if "engine_config" not in config:
        raise ValueError(f"Vehicle config {path} is missing 'engine_config'.")
    engine_ref = Path(config["engine_config"])
    engine_path = engine_ref if engine_ref.is_absolute() else path.parent / engine_ref
    engine_path = engine_path.resolve()
    config["engine_config_path"] = str(engine_path)
    config["engine"] = EngineModel.from_json(engine_path)
    return config


def feasibility_from_vehicle_config(
    vehicle_config_path, ambient_pressure=101325.0, landing_mass=None
):
    """Check throttle feasibility for a vehicle JSON config.

    ``landing_mass`` overrides the config's ``landing_mass_kg`` when supplied.
    """
    config = load_vehicle_config(vehicle_config_path)
    mass = config["landing_mass_kg"] if landing_mass is None else landing_mass
    result = check_throttle_feasibility(
        config["engine"], mass, ambient_pressure=ambient_pressure
    )
    result["vehicle"] = config.get("name", str(vehicle_config_path))
    result["vehicle_config"] = str(vehicle_config_path)
    return result
