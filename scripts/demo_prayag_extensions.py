"""End-to-end Prayag RocketPy extension demo (WP1-WP5).

Runs the synthetic 300 N-class hop demonstrator through the capabilities added
on the ``prayag/throttle-core`` branch:

1. engine-map and hover-feasibility checks for the three placeholder vehicles;
2. the existing scripted two-burn propulsion demo in 3-DOF and 6-DOF;
3. a controller-driven 6-DOF flight with rate/lag-limited throttle and gimbal
   actuators plus clipped RCS torque, followed by an RCS attitude-hold check;
4. a powered 6-DOF descent onto a raised pad with landing gear, engine cut-off
   at contact and a frozen post-touchdown phase, plus negative and boundary
   landing cases and a landing-gear mass-property check.

All engine, vehicle and gear values are SYNTHETIC PLACEHOLDERS.  Outputs are
written under the selected output directory (default ``data/demo``) and the
script exits non-zero if any expected check fails.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import platform
import subprocess
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rocketpy import (  # noqa: E402
    Actuator,
    Controller,
    Environment,
    Flight,
    LandingCriteria,
    LandingGear,
    LandingPad,
    RCS,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
    load_vehicle_config,
)
from rocketpy.motors.feasibility import check_throttle_feasibility  # noqa: E402
from rocketpy.simulation.landing import (  # noqa: E402
    airframe_axial_extent_body,
    foot_geometry,
)

DEFAULT_VEHICLE = ROOT / "data/vehicles/vehicle_300N_hop_100m.json"
VEHICLE_CONFIGS = {
    "validated_250N": ROOT / "data/vehicles/vehicle_250N_validated.json",
    "hop_300N": ROOT / "data/vehicles/vehicle_300N_hop_100m.json",
    "sounding_2500N": ROOT / "data/vehicles/vehicle_2500N_sounding_40km.json",
}
DATA_STATUS = (
    "SYNTHETIC PLACEHOLDERS - engine maps, hot-fire CSVs, vehicle mass "
    "properties and landing-gear geometry are not qualified Prayag data."
)
SCHEMA_PREFIX = "prayag.demo"

# Demo scenario constants.
ENV_ELEVATION_M = 500.0
ENV_GRAVITY_M_S2 = 9.80665
PAD_HEIGHT_M = 0.5
NOMINAL_CLEARANCE_M = 10.0
NOMINAL_INITIAL_VZ_M_S = -1.2
NOMINAL_MAX_TIME_S = 12.0
NOMINAL_TARGET_VZ_M_S = -1.2
NOMINAL_THROTTLE_BASE = 0.38
NOMINAL_THROTTLE_GAIN = 0.15


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _jsonable(value):
    """Convert numpy/scientific values into strict JSON-compatible objects."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        value = float(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, payload):
    """Write strict JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def relative_path(path):
    """Return a repository-relative path when possible."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def sha256_file(path):
    """Return the SHA-256 hex digest of ``path``."""
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args):
    """Run a git command and return its stripped stdout (or ``None``)."""
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


@contextlib.contextmanager
def quiet_solver_warnings():
    """Hide the harmless SciPy ``min_step`` warning used by LSODA/DOP853."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The following arguments have no effect for a chosen solver.*",
            category=UserWarning,
        )
        yield


def _tilt_deg_from_solution_row(row):
    """Body tilt from a time-prefixed solution row."""
    e1 = float(row[8])
    e2 = float(row[9])
    return math.degrees(
        math.acos(float(np.clip(1.0 - 2.0 * (e1 * e1 + e2 * e2), -1.0, 1.0)))
    )


def _omega_mag(row):
    """Angular-speed magnitude from a time-prefixed solution row."""
    return float(np.linalg.norm(np.asarray(row[11:14], dtype=float)))


# ---------------------------------------------------------------------------
# Vehicle, environment and geometry helpers
# ---------------------------------------------------------------------------


def make_environment():
    """Return the fixed demo environment (500 m elevation, standard gravity)."""
    return Environment(
        latitude=17.3,
        longitude=78.5,
        elevation=ENV_ELEVATION_M,
        date=(2024, 6, 21, 12),
        gravity=ENV_GRAVITY_M_S2,
    )


def standard_gear(**overrides):
    """Return the nominal four-leg synthetic landing gear."""
    params = {
        "n_legs": 4,
        "leg_length": 0.7,
        "foot_radius": 0.2,
        "mount_position": (0.0, 0.0, 0.5),
        "name": "Demo four-leg landing gear",
    }
    params.update(overrides)
    return LandingGear(**params)


def build_rocket(config, *, gear=None, rocket_overrides=None):
    """Build a throttleable rocket from a loaded vehicle config."""
    rocket_params = dict(config["rocket"])
    if rocket_overrides:
        rocket_params.update(rocket_overrides)
    motor_fields = dict(config["motor"])
    motor = ThrottleableMotor(engine=config["engine"], **motor_fields)
    rocket = Rocket(**rocket_params)
    rocket.add_motor(motor, position=float(config.get("motor_position", 0.0)))
    if gear is not None:
        rocket.add_landing_gear(gear)
    return rocket, motor


def empty_profile(motor):
    """Return a throttle profile that keeps the engine off."""
    return ThrottleProfile(motor.engine, [], usable_propellant=motor.usable_propellant)


def initial_com_z_body(rocket):
    """Initial body-frame CoM z coordinate from live mass properties."""
    profile = empty_profile(rocket.motor)
    return float(rocket.center_of_mass_at(0.0, profile) * rocket._csys)  # pylint: disable=protected-access


def make_initial_solution(
    rocket,
    gear,
    *,
    clearance,
    ground_abs,
    x=0.0,
    y=0.0,
    vx=0.0,
    vy=0.0,
    vz=0.0,
    quat=(1.0, 0.0, 0.0, 0.0),
):
    """Build a state whose lowest foot starts ``clearance`` above ground."""
    com_z = initial_com_z_body(rocket)
    _, foot_altitudes = foot_geometry(gear, [0.0] * 6, quat, com_z)
    z0 = float(ground_abs) + float(clearance) - float(np.min(foot_altitudes))
    return [
        0.0,
        float(x),
        float(y),
        z0,
        float(vx),
        float(vy),
        float(vz),
        float(quat[0]),
        float(quat[1]),
        float(quat[2]),
        float(quat[3]),
        0.0,
        0.0,
        0.0,
    ]


def landing_payload(flight):
    """Serialize the landing result, event, criteria and flight end state."""
    landing = flight.landing
    event = landing.event
    criteria = landing.criteria
    payload = {
        "outcome": landing.outcome,
        "success": bool(landing.success),
        "criteria_passed": bool(landing.criteria_passed),
        "stable": bool(landing.stable),
        "tip_over": landing.tip_over,
        "touchdown_time_s": landing.touchdown_time,
        "touchdown_state": landing.touchdown_state,
        "touchdown_position": landing.touchdown_position,
        "touchdown_velocity": landing.touchdown_velocity,
        "sink_rate_m_s": landing.sink_rate,
        "lateral_speed_m_s": landing.lateral_speed,
        "tilt_deg": landing.tilt_deg,
        "miss_distance_m": landing.miss_distance,
        "support_polygon_margin_m": landing.support_polygon_margin,
        "first_contact_leg": landing.first_contact_leg,
        "contact_leg_indices": landing.contact_leg_indices,
        "foot_heights_m": landing.foot_heights,
        "foot_impact_velocities_m_s": landing.foot_impact_velocities,
        "engine_on_at_touchdown": landing.engine_on_at_touchdown,
        "engine_on_at_contact": landing.engine_on_at_contact,
        "propellant_remaining_kg": landing.propellant_remaining,
        "body_impact_time_s": landing.body_impact_time,
        "body_impact_state": landing.body_impact_state,
        "pad": {
            "x_m": landing.pad.x,
            "y_m": landing.pad.y,
            "height_m": landing.pad.height,
            "surface_altitude_m": flight.env.elevation + landing.pad.height,
        },
        "criteria": {
            "max_sink_rate_m_s": criteria.max_sink_rate,
            "max_lateral_speed_m_s": criteria.max_lateral_speed,
            "max_tilt_deg": criteria.max_tilt_deg,
            "max_miss_distance_m": criteria.max_miss_distance,
        },
        "criteria_margins": landing.criteria_margins,
        "criteria_results": landing.criteria_results,
        "event": None,
        "t_final_s": float(flight.t_final),
        "propellant_exhausted": bool(flight.propellant_exhausted),
        "exhaustion_time_s": flight.exhaustion_time,
    }
    if event is not None:
        payload["event"] = {
            "kind": event.kind,
            "time_s": event.time,
            "state": event.state,
            "first_contact_leg": event.first_contact_leg,
            "contact_leg_indices": event.contact_leg_indices,
            "foot_heights_m": event.foot_heights,
            "body_altitude_m": event.body_altitude,
        }
    return payload


def cutoff_payload(flight, landing):
    """Collect one-ULP cutoff values, frozen-phase checks and tick timing."""
    touchdown = float(landing.touchdown_time)
    pre = float(np.nextafter(touchdown, -np.inf))
    after = touchdown + 0.1
    final = float(flight.t_final)

    def sample(time):
        return {
            "time_s": float(time),
            "net_thrust_N": float(flight.net_thrust(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "engine_on": float(flight.engine_on(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "throttle": float(flight.throttle(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "mass_flow_rate_kg_s": float(flight.mass_flow_rate(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "propellant_mass_kg": float(flight.propellant_mass(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "vehicle_mass_kg": float(flight.vehicle_mass(time))
            if getattr(flight, "_is_throttleable", False)
            else None,
            "z_m": float(flight.z(time)),
        }

    tick_times = (
        np.asarray(flight.control_log["time"], dtype=float)
        if flight.controls is not None
        else np.asarray([], dtype=float)
    )
    payload = {
        "one_ulp_before_contact": sample(pre),
        "at_contact": sample(touchdown),
        "after_contact_0p1_s": sample(after),
        "final_time": sample(final),
        "post_contact_tick_count": int(np.sum(tick_times >= touchdown)),
        "last_control_tick_s": float(tick_times[-1]) if tick_times.size else None,
        "control_tick_count": int(tick_times.size),
        "frozen_altitude": bool(
            abs(float(flight.z(after)) - float(landing.touchdown_state[2])) < 1e-9
            and abs(float(flight.z(final)) - float(landing.touchdown_state[2])) < 1e-9
        ),
        "frozen_propellant": bool(
            abs(
                float(flight.propellant_mass(after))
                - float(flight.propellant_mass(touchdown))
            )
            < 1e-12
            and abs(
                float(flight.propellant_mass(final))
                - float(flight.propellant_mass(touchdown))
            )
            < 1e-12
        ),
    }
    return payload


# ---------------------------------------------------------------------------
# Scene 1: engine, vehicle and feasibility static data
# ---------------------------------------------------------------------------


def collect_engine_and_feasibility():
    """Collect engine map points, vehicle masses and feasibility flags."""
    config = load_vehicle_config(DEFAULT_VEHICLE)
    engine = config["engine"]
    landing_mass = float(config["landing_mass_kg"])
    weight = landing_mass * ENV_GRAVITY_M_S2
    points = []
    for throttle, vacuum_thrust, mass_flow in zip(
        engine.throttle_points,
        engine.vacuum_thrust_values,
        engine.mass_flow_values,
    ):
        throttle = float(throttle)
        vacuum_thrust = float(vacuum_thrust)
        mass_flow = float(mass_flow)
        sea_level_thrust = float(engine.thrust(throttle, 101325.0))
        points.append(
            {
                "throttle": throttle,
                "vacuum_thrust_N": vacuum_thrust,
                "sea_level_net_thrust_N": sea_level_thrust,
                "mass_flow_rate_kg_s": mass_flow,
                "isp_vacuum_s": vacuum_thrust / (ENV_GRAVITY_M_S2 * mass_flow),
                "thrust_to_configured_landing_weight": sea_level_thrust / weight,
            }
        )

    cases = []
    for label, path in VEHICLE_CONFIGS.items():
        vehicle = load_vehicle_config(path)
        result = check_throttle_feasibility(
            vehicle["engine"], vehicle["landing_mass_kg"]
        )
        result["label"] = label
        result["vehicle_config"] = relative_path(path)
        cases.append(result)

    heavy = load_vehicle_config(VEHICLE_CONFIGS["sounding_2500N"])
    extra = check_throttle_feasibility(heavy["engine"], 25.0)
    extra["label"] = "sounding_2500N_25kg_check"
    extra["vehicle_config"] = relative_path(VEHICLE_CONFIGS["sounding_2500N"])
    extra["note"] = (
        "Oversized-engine check: T_min exceeds the 25 kg landing weight, so "
        "steady low-thrust descent is infeasible without ballast or hoverslam."
    )

    motor_fields = config["motor"]
    rocket_fields = config["rocket"]
    inert_plus_residual = (
        float(rocket_fields["mass"])
        + float(motor_fields["dry_mass"])
        + float(motor_fields["propellant_residual_mass"])
    )
    initial_mass = (
        float(rocket_fields["mass"])
        + float(motor_fields["dry_mass"])
        + float(motor_fields["propellant_initial_mass"])
    )
    return {
        "schema": f"{SCHEMA_PREFIX}_engine_feasibility/1",
        "data_status": DATA_STATUS,
        "reference_pressure_Pa": 101325.0,
        "engine_300N": {
            "name": engine.name,
            "engine_config": relative_path(config["engine_config_path"]),
            "min_throttle": engine.min_throttle,
            "max_throttle": engine.max_throttle,
            "exit_area_m2": engine.exit_area,
            "ignition_delay_s": engine.ignition_delay_s,
            "shutdown_delay_s": engine.shutdown_delay_s,
            "points": points,
        },
        "vehicle_300N": {
            "name": config.get("name"),
            "vehicle_config": relative_path(DEFAULT_VEHICLE),
            "configured_landing_mass_kg": landing_mass,
            "weight_at_configured_landing_mass_N": weight,
            "rocket_dry_mass_kg": float(rocket_fields["mass"]),
            "motor_dry_mass_kg": float(motor_fields["dry_mass"]),
            "propellant_initial_mass_kg": float(
                motor_fields["propellant_initial_mass"]
            ),
            "propellant_residual_mass_kg": float(
                motor_fields["propellant_residual_mass"]
            ),
            "usable_propellant_kg": float(motor_fields["propellant_initial_mass"])
            - float(motor_fields["propellant_residual_mass"]),
            "inert_plus_residual_mass_kg": inert_plus_residual,
            "initial_vehicle_mass_no_gear_kg": initial_mass,
            "config_name": config.get("name"),
        },
        "configured_cases": cases,
        "extra_checks": [extra],
    }


def scene_feasibility_text(payload):
    """Return a compact Markdown rendering of the feasibility payload."""
    engine = payload["engine_300N"]
    lines = [
        "### Engine map points (300 N placeholder)",
        "",
        "| Throttle | Vacuum thrust (N) | Sea-level net thrust (N) | Mass flow (kg/s) | Isp vac (s) | T/W at 8 kg |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for point in engine["points"]:
        lines.append(
            f"| {point['throttle']:.2f} | {point['vacuum_thrust_N']:.2f} | "
            f"{point['sea_level_net_thrust_N']:.2f} | "
            f"{point['mass_flow_rate_kg_s']:.5f} | "
            f"{point['isp_vacuum_s']:.1f} | "
            f"{point['thrust_to_configured_landing_weight']:.2f} |"
        )
    lines.extend(
        [
            "",
            "### Feasibility checks",
            "",
            "| Case | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible |",
            "|---|---:|---:|---:|---:|---|",
        ]
    )
    for result in [*payload["configured_cases"], *payload["extra_checks"]]:
        lines.append(
            f"| {result['label']} | {result['landing_mass_kg']:.2f} | "
            f"{result['weight_N']:.2f} | "
            f"{result['min_throttle_thrust_N']:.2f} | "
            f"{result['max_throttle_thrust_N']:.2f} | "
            f"{'yes' if result['feasible'] else 'no'} |"
        )
    lines.append("")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Scene 2: existing scripted two-burn demo
# ---------------------------------------------------------------------------


def run_scripted_demo(output_dir):
    """Run scripts/demo_throttle_core.py into ``output_dir/scripted``."""
    target = output_dir / "scripted"
    target.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "scripts" / "demo_throttle_core.py"),
        "--output-dir",
        str(target),
    ]
    done = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode != 0:
        raise RuntimeError(
            "Scripted propulsion demo failed:\n"
            f"stdout:\n{done.stdout}\nstderr:\n{done.stderr}"
        )
    summary_path = target / "demo_throttle_core_summary.json"
    with open(summary_path, "r", encoding="utf-8") as file:
        summary = json.load(file)
    summary["_artifacts"] = {
        "summary_json": relative_path(summary_path),
        "summary_markdown": relative_path(target / "demo_throttle_core_summary.md"),
        "trajectory_plot": relative_path(target / "demo_throttle_core_trajectory.png"),
        "log_tail": done.stdout.splitlines()[-8:],
    }
    return summary


# ---------------------------------------------------------------------------
# Scene 3: controller, actuators, TVC and RCS
# ---------------------------------------------------------------------------


CONTROL_RATE_HZ = 50.0


def _control_actuators():
    return {
        "throttle": Actuator(
            limits=(0.2, 1.0),
            tau=0.08,
            max_rate=2.5,
            initial_value=0.2,
            name="Throttle actuator",
        ),
        "gimbal_x": Actuator(
            limits=(-0.12, 0.12),
            tau=0.04,
            max_rate=0.8,
            initial_value=0.0,
            name="Gimbal X actuator",
        ),
        "gimbal_y": Actuator(
            limits=(-0.12, 0.12),
            tau=0.04,
            max_rate=0.8,
            initial_value=0.0,
            name="Gimbal Y actuator",
        ),
        "rcs_x": Actuator(
            limits=(-2.0, 2.0),
            tau=0.02,
            max_rate=20.0,
            initial_value=0.0,
            name="RCS X actuator",
        ),
        "rcs_y": Actuator(
            limits=(-2.0, 2.0),
            tau=0.02,
            max_rate=20.0,
            initial_value=0.0,
            name="RCS Y actuator",
        ),
        "rcs_z": Actuator(
            limits=(-2.0, 2.0),
            tau=0.02,
            max_rate=20.0,
            initial_value=0.0,
            name="RCS Z actuator",
        ),
    }


def _run_actuated_control_flight(*, active=True):
    config = load_vehicle_config(DEFAULT_VEHICLE)
    rocket, _ = build_rocket(config)
    if active:
        rocket.add_rcs(RCS(max_torque=(0.5, 0.5, 0.5), deadband=0.05))

    def guidance(time, sampling_rate, state, history, observed, controls):
        # Engine demand: burn [0, 0.75) s, then shut down.  The engine model
        # adds 0.08 s ignition delay and 0.05 s shutdown delay.
        controls.ignition = 1.0 if time < 0.75 - 1e-9 else 0.0
        if time < 0.18 - 1e-9:
            controls.throttle = 1.25  # deliberately above actuator limit
        elif time < 0.48 - 1e-9:
            controls.throttle = 0.35
        elif time < 0.75 - 1e-9:
            controls.throttle = 0.70
        else:
            controls.throttle = 0.20
        if not active:
            controls.gimbal_x = 0.0
            controls.gimbal_y = 0.0
            controls.rcs_torque = (0.0, 0.0, 0.0)
            return None
        controls.gimbal_x = 0.07 * math.sin(2.0 * math.pi * 1.0 * time)
        controls.gimbal_y = -0.04 if 0.20 <= time < 0.65 else 0.0
        controls.rcs_torque = (
            (1.0, -0.7, 0.6) if 0.25 <= time < 0.55 else (0.0, 0.0, 0.0)
        )
        return None

    rocket.add_controller(
        Controller(
            guidance,
            CONTROL_RATE_HZ,
            _control_actuators(),
            name="Actuated TVC/RCS demo",
        )
    )
    initial = [0.0, 0.0, 0.0, 1000.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    with quiet_solver_warnings():
        return Flight(
            rocket=rocket,
            environment=make_environment(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            initial_solution=initial,
            max_time=1.2,
            max_time_step=0.01,
            time_overshoot=False,
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )


def _flight_attitude_metrics(flight):
    rows = np.asarray(flight.solution, dtype=float)
    tilt = np.asarray([_tilt_deg_from_solution_row(row) for row in rows], dtype=float)
    omega = np.asarray([_omega_mag(row) for row in rows], dtype=float)
    return {
        "t_final_s": float(flight.t_final),
        "final_altitude_m": float(rows[-1, 3]),
        "final_vertical_velocity_m_s": float(rows[-1, 6]),
        "max_tilt_deg": float(np.max(tilt)),
        "final_tilt_deg": float(tilt[-1]),
        "max_angular_rate_rad_s": float(np.max(omega)),
        "final_angular_rate_rad_s": float(omega[-1]),
        "solution_rows": int(len(rows)),
    }


def _scan_engine_on_transitions(flight, samples=20001):
    source = flight.propulsion_source
    times = np.linspace(0.0, float(flight.t_final), samples)
    states = np.asarray([source.on_at(float(t)) for t in times], dtype=bool)
    changes = np.flatnonzero(states[1:] != states[:-1])
    transitions = []
    for index in changes:
        transitions.append(
            {
                "time_s": float(times[index + 1]),
                "to": "on" if bool(states[index + 1]) else "off",
            }
        )
    return transitions


def _run_rcs_hold_flight(*, with_rcs):
    config = load_vehicle_config(DEFAULT_VEHICLE)
    rocket, _ = build_rocket(config)
    if with_rcs:
        rocket.add_rcs(RCS(max_torque=5.0, deadband=0.0))

    def guidance(time, sampling_rate, state, history, observed, controls):
        # Engine-off PD attitude hold with RCS body torques, adapted from the
        # WP4 attitude-hold acceptance case.
        controls.ignition = 0.0
        e0, e1, e2, e3 = (float(value) for value in state[6:10])
        omega = [float(value) for value in state[10:13]]
        body_z = np.asarray(
            [
                2.0 * (e1 * e3 + e0 * e2),
                2.0 * (e2 * e3 - e0 * e1),
                1.0 - 2.0 * (e1 * e1 + e2 * e2),
            ],
            dtype=float,
        )
        target = np.asarray([0.0, 0.0, 1.0], dtype=float)
        axis = np.cross(body_z, target)
        torque = 10.0 * axis - 4.0 * np.asarray(omega, dtype=float)
        controls.rcs_torque = (float(torque[0]), float(torque[1]), float(torque[2]))
        return None

    rocket.add_controller(
        Controller(
            guidance,
            20.0,
            {},
            name="RCS attitude hold" if with_rcs else "No-RCS baseline",
        )
    )
    initial = [
        0.0,
        0.0,
        0.0,
        1000.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        0.0,
        0.4,
        -0.3,
        0.2,
    ]
    with quiet_solver_warnings():
        return Flight(
            rocket=rocket,
            environment=make_environment(),
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            initial_solution=initial,
            max_time=2.0,
            max_time_step=0.01,
            time_overshoot=False,
            ode_solver="DOP853",
            rtol=1e-8,
            atol=1e-10,
        )


def run_control_and_rcs():
    """Run the actuated TVC/RCS flight, axial baseline and RCS hold flights."""
    active = _run_actuated_control_flight(active=True)
    baseline = _run_actuated_control_flight(active=False)

    log = active.control_log
    ticks = np.asarray(log["time"], dtype=float)
    commanded_throttle = np.asarray(log["commanded_throttle"], dtype=float)
    achieved_throttle = np.asarray(log["achieved_throttle"], dtype=float)
    commanded_gimbal = np.asarray(
        [log["commanded_gimbal_x"], log["commanded_gimbal_y"]], dtype=float
    )
    achieved_gimbal = np.asarray(
        [log["achieved_gimbal_x"], log["achieved_gimbal_y"]], dtype=float
    )
    achieved_rcs = np.column_stack(
        [log["achieved_rcs_x"], log["achieved_rcs_y"], log["achieved_rcs_z"]]
    )
    commanded_rcs = np.column_stack(
        [log["commanded_rcs_x"], log["commanded_rcs_y"], log["commanded_rcs_z"]]
    )
    applied_rcs = np.asarray(
        [active.rocket.rcs.apply(tuple(row)) for row in achieved_rcs], dtype=float
    )

    saturation_ticks = int(
        np.sum(np.abs(commanded_throttle - achieved_throttle) > 0.25)
    )
    rcs_clip_ticks = int(
        np.sum(np.max(np.abs(achieved_rcs - applied_rcs), axis=1) > 1e-9)
    )
    # Ticks lie on the executing subset of the absolute grid; just record
    # the maximum grid residual and the count.
    grid_error = (
        float(
            np.max(np.abs(ticks * CONTROL_RATE_HZ - np.round(ticks * CONTROL_RATE_HZ)))
        )
        / CONTROL_RATE_HZ
    )

    # RCS coast attitude-hold comparison.
    held = _run_rcs_hold_flight(with_rcs=True)
    free = _run_rcs_hold_flight(with_rcs=False)
    held_rows = np.asarray(held.solution, dtype=float)
    free_rows = np.asarray(free.solution, dtype=float)
    held_omega = np.asarray([_omega_mag(row) for row in held_rows], dtype=float)
    free_omega = np.asarray([_omega_mag(row) for row in free_rows], dtype=float)
    held_tilt = np.asarray(
        [_tilt_deg_from_solution_row(row) for row in held_rows], dtype=float
    )
    free_tilt = np.asarray(
        [_tilt_deg_from_solution_row(row) for row in free_rows], dtype=float
    )
    hold_log = held.control_log
    hold_command_nonzero = int(
        np.sum(np.abs(np.asarray(hold_log["commanded_rcs_x"])) > 1e-6)
    )

    payload = {
        "schema": f"{SCHEMA_PREFIX}_control_tvc_rcs/1",
        "data_status": DATA_STATUS,
        "controller": {
            "rate_hz": CONTROL_RATE_HZ,
            "tick_count": int(len(ticks)),
            "smallest_tick_s": float(ticks[0]),
            "largest_tick_s": float(ticks[-1]),
            "max_grid_error_s": grid_error,
            "engine_on_transitions": _scan_engine_on_transitions(active),
        },
        "actuators": {
            "throttle": {
                "limits": [0.2, 1.0],
                "tau_s": 0.08,
                "max_rate_per_s": 2.5,
                "initial_value": 0.2,
            },
            "gimbal_x": {
                "limits": [-0.12, 0.12],
                "tau_s": 0.04,
                "max_rate_rad_s": 0.8,
            },
            "gimbal_y": {
                "limits": [-0.12, 0.12],
                "tau_s": 0.04,
                "max_rate_rad_s": 0.8,
            },
            "rcs": {
                "limits": [-2.0, 2.0],
                "tau_s": 0.02,
                "max_rate_nm_s": 20.0,
            },
        },
        "rcs": {"max_torque_nm": [0.5, 0.5, 0.5], "deadband_nm": 0.05},
        "actuated_flight": {
            **_flight_attitude_metrics(active),
            "max_commanded_throttle": float(np.max(commanded_throttle)),
            "max_achieved_throttle": float(np.max(achieved_throttle)),
            "max_abs_throttle_tracking_error": float(
                np.max(np.abs(commanded_throttle - achieved_throttle))
            ),
            "throttle_saturation_ticks": saturation_ticks,
            "max_commanded_gimbal_rad": float(np.max(np.abs(commanded_gimbal))),
            "max_achieved_gimbal_rad": float(np.max(np.abs(achieved_gimbal))),
            "max_abs_gimbal_tracking_error_rad": float(
                np.max(np.abs(commanded_gimbal - achieved_gimbal))
            ),
            "max_commanded_rcs_nm": float(np.max(np.abs(commanded_rcs))),
            "max_achieved_rcs_nm": float(np.max(np.abs(achieved_rcs))),
            "max_applied_rcs_nm": float(np.max(np.abs(applied_rcs))),
            "rcs_clip_ticks": rcs_clip_ticks,
        },
        "axial_baseline": _flight_attitude_metrics(baseline),
        "rcs_coast_hold": {
            "with_rcs": {
                "initial_omega_rad_s": float(held_omega[0]),
                "final_omega_rad_s": float(held_omega[-1]),
                "max_omega_rad_s": float(np.max(held_omega)),
                "final_tilt_deg": float(held_tilt[-1]),
                "max_tilt_deg": float(np.max(held_tilt)),
                "commanded_rcs_nonzero_ticks": hold_command_nonzero,
            },
            "without_rcs": {
                "initial_omega_rad_s": float(free_omega[0]),
                "final_omega_rad_s": float(free_omega[-1]),
                "max_omega_rad_s": float(np.max(free_omega)),
                "final_tilt_deg": float(free_tilt[-1]),
                "max_tilt_deg": float(np.max(free_tilt)),
            },
        },
        "_series": {
            "control": {
                "time": ticks,
                "commanded_throttle": commanded_throttle,
                "achieved_throttle": achieved_throttle,
                "engine_on": np.asarray(log["engine_on"], dtype=float),
                "commanded_gimbal_x": commanded_gimbal[0],
                "achieved_gimbal_x": achieved_gimbal[0],
                "commanded_gimbal_y": commanded_gimbal[1],
                "achieved_gimbal_y": achieved_gimbal[1],
                "commanded_rcs_magnitude": np.linalg.norm(commanded_rcs, axis=1),
                "achieved_rcs_magnitude": np.linalg.norm(achieved_rcs, axis=1),
                "applied_rcs_magnitude": np.linalg.norm(applied_rcs, axis=1),
            },
            "rcs_hold": {
                "held_time": held_rows[:, 0],
                "held_omega": held_omega,
                "free_time": free_rows[:, 0],
                "free_omega": free_omega,
            },
        },
    }
    checks = {
        "controller_ticks_on_grid": grid_error < 1e-9,
        "engine_ignition_transition_observed": any(
            item["to"] == "on" and abs(item["time_s"] - 0.08) < 0.003
            for item in payload["controller"]["engine_on_transitions"]
        ),
        "engine_shutdown_transition_observed": any(
            item["to"] == "off" and abs(item["time_s"] - 0.81) < 0.003
            for item in payload["controller"]["engine_on_transitions"]
        ),
        "throttle_saturation_observed": saturation_ticks > 0
        and payload["actuated_flight"]["max_achieved_throttle"] <= 1.0 + 1e-12,
        "rcs_clipping_observed": rcs_clip_ticks > 0
        and payload["actuated_flight"]["max_applied_rcs_nm"] <= 0.5 + 1e-12,
        "active_control_excites_attitude": payload["actuated_flight"][
            "max_angular_rate_rad_s"
        ]
        > 1e-3,
        "axial_baseline_stays_upright": payload["axial_baseline"][
            "max_angular_rate_rad_s"
        ]
        < 1e-9,
        "rcs_hold_reduces_rate": payload["rcs_coast_hold"]["with_rcs"][
            "final_omega_rad_s"
        ]
        < 0.5 * payload["rcs_coast_hold"]["without_rcs"]["final_omega_rad_s"],
        "rcs_hold_stays_near_vertical": payload["rcs_coast_hold"]["with_rcs"][
            "final_tilt_deg"
        ]
        < 10.0,
    }
    payload["checks"] = checks
    payload["all_checks_passed"] = bool(all(checks.values()))
    return payload


def plot_control_and_rcs(payload, path):
    """Write a 2x2 command/response and RCS-hold figure."""
    series = payload["_series"]
    control = series["control"]
    hold = series["rcs_hold"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    ax.step(
        control["time"],
        control["commanded_throttle"],
        where="post",
        label="Commanded throttle",
        color="tab:orange",
        linestyle="--",
    )
    ax.step(
        control["time"],
        control["achieved_throttle"],
        where="post",
        label="Achieved throttle",
        color="tab:blue",
    )
    ax.fill_between(
        control["time"],
        0.0,
        1.3,
        where=control["engine_on"] > 0.5,
        color="tab:green",
        alpha=0.08,
        step="post",
        label="Engine effective on",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Throttle (-)")
    ax.set_title("Throttle: saturation, lag and engine delays")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.step(
        control["time"],
        control["commanded_gimbal_x"],
        where="post",
        linestyle="--",
        color="tab:orange",
        label="Commanded $\\delta_x$",
    )
    ax.step(
        control["time"],
        control["achieved_gimbal_x"],
        where="post",
        color="tab:blue",
        label="Achieved $\\delta_x$",
    )
    ax.step(
        control["time"],
        control["commanded_gimbal_y"],
        where="post",
        linestyle="--",
        color="tab:red",
        label="Commanded $\\delta_y$",
    )
    ax.step(
        control["time"],
        control["achieved_gimbal_y"],
        where="post",
        color="tab:purple",
        label="Achieved $\\delta_y$",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gimbal deflection (rad)")
    ax.set_title("Gimbal commands through rate/lag actuator")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    ax.step(
        control["time"],
        control["commanded_rcs_magnitude"],
        where="post",
        linestyle="--",
        color="tab:orange",
        label="Commanded |torque|",
    )
    ax.step(
        control["time"],
        control["achieved_rcs_magnitude"],
        where="post",
        color="tab:blue",
        label="Achieved |torque|",
    )
    ax.step(
        control["time"],
        control["applied_rcs_magnitude"],
        where="post",
        color="tab:green",
        label="Applied |torque| (clipped)",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("RCS torque magnitude (N m)")
    ax.set_title("RCS torque authority: command vs applied")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(
        hold["held_time"],
        hold["held_omega"],
        label="RCS attitude hold",
        color="tab:blue",
    )
    ax.plot(
        hold["free_time"],
        hold["free_omega"],
        label="No RCS",
        color="tab:red",
        linestyle="--",
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Angular speed (rad/s)")
    ax.set_title("Engine-off coast with initial tip rate")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    fig.suptitle("Closed-loop control, TVC and RCS demo (synthetic 300 N plant)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Scene 4: powered landing, cutoff and variants
# ---------------------------------------------------------------------------


def _landing_guidance(time, sampling_rate, state, history, observed, controls):
    """Simple vertical-speed feedback for the demo descent (not flight GNC)."""
    vertical_speed = float(state[5])
    command = NOMINAL_THROTTLE_BASE + NOMINAL_THROTTLE_GAIN * (
        NOMINAL_TARGET_VZ_M_S - vertical_speed
    )
    controls.ignition = 1.0
    controls.throttle = command
    return {"time": time, "vertical_speed": vertical_speed, "throttle_command": command}


def _make_pad():
    return LandingPad(x=0.0, y=0.0, height=PAD_HEIGHT_M)


def _make_landing_environment():
    return make_environment()


def run_nominal_landing(output_dir):
    """Run the nominal 6-DOF controller descent and save plots/prints."""
    config = load_vehicle_config(DEFAULT_VEHICLE)
    environment = _make_landing_environment()
    pad = _make_pad()
    ground = float(environment.elevation) + pad.height
    gear = standard_gear()
    rocket, motor = build_rocket(config, gear=gear)
    rocket.add_controller(
        Controller(
            _landing_guidance,
            CONTROL_RATE_HZ,
            {},
            name="Demo vertical-speed landing guidance",
        )
    )
    initial = make_initial_solution(
        rocket,
        gear,
        clearance=NOMINAL_CLEARANCE_M,
        ground_abs=ground,
        vz=NOMINAL_INITIAL_VZ_M_S,
    )
    with quiet_solver_warnings():
        flight = Flight(
            rocket=rocket,
            environment=environment,
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="6 DOF",
            initial_solution=initial,
            max_time=NOMINAL_MAX_TIME_S,
            max_time_step=0.02,
            landing_criteria=LandingCriteria(),
            landing_pad=pad,
            continue_after_touchdown=True,
            time_overshoot=False,
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )

    landing = flight.landing
    cutoff = cutoff_payload(flight, landing)
    plots = {
        "final_approach": output_dir / "landing_final_approach.png",
        "throttle": output_dir / "landing_throttle.png",
        "support_polygon": output_dir / "landing_support_polygon.png",
    }
    flight.plots.landing.final_approach(filename=str(plots["final_approach"]))
    flight.plots.landing.throttle(filename=str(plots["throttle"]))
    flight.plots.landing.support_polygon(filename=str(plots["support_polygon"]))

    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        flight.prints.landing.landing_summary()
    print_text = buffer.getvalue()
    print_path = output_dir / "landing_nominal_print.txt"
    print_path.write_text(print_text, encoding="utf-8")

    payload = {
        "schema": f"{SCHEMA_PREFIX}_landing_nominal/1",
        "data_status": DATA_STATUS,
        "scenario": {
            "simulation_mode": "6 DOF",
            "solver": "DOP853",
            "rtol": 1e-9,
            "atol": 1e-11,
            "max_time_step_s": 0.02,
            "controller_rate_hz": CONTROL_RATE_HZ,
            "initial_clearance_m": NOMINAL_CLEARANCE_M,
            "initial_vz_m_s": NOMINAL_INITIAL_VZ_M_S,
            "target_vz_m_s": NOMINAL_TARGET_VZ_M_S,
            "throttle_base": NOMINAL_THROTTLE_BASE,
            "throttle_gain": NOMINAL_THROTTLE_GAIN,
            "max_time_s": NOMINAL_MAX_TIME_S,
            "continue_after_touchdown": True,
            "gear": {
                "n_legs": gear.n_legs,
                "leg_length_m": gear.leg_length,
                "foot_radius_m": gear.foot_radius,
                "mount_position_body_m": gear.mount_position,
                "leg_mass_kg": gear.mass,
            },
            "initial_state": initial,
            "observed_variable_count": len(flight.controller_observed_variables),
        },
        "landing": landing_payload(flight),
        "cutoff": cutoff,
        "touchdown_event_is_result_event": flight.touchdown_event is landing.event,
        "artifacts": {
            "final_approach_plot": relative_path(plots["final_approach"]),
            "throttle_plot": relative_path(plots["throttle"]),
            "support_polygon_plot": relative_path(plots["support_polygon"]),
            "print_summary": relative_path(print_path),
        },
    }
    touchdown = landing.touchdown_time
    checks = {
        "outcome_touchdown": landing.outcome == "touchdown",
        "success_true": landing.success is True,
        "all_criteria_pass": landing.criteria_passed is True,
        "stable_polygon": landing.stable is True and landing.tip_over is False,
        "engine_on_at_contact": landing.engine_on_at_touchdown is True,
        "net_thrust_positive_one_ulp_before": cutoff["one_ulp_before_contact"][
            "net_thrust_N"
        ]
        > 0.0,
        "net_thrust_zero_at_contact": abs(cutoff["at_contact"]["net_thrust_N"]) == 0.0,
        "engine_off_at_contact": cutoff["at_contact"]["engine_on"] == 0.0,
        "net_thrust_zero_after": abs(cutoff["final_time"]["net_thrust_N"]) == 0.0,
        "zero_post_contact_ticks": cutoff["post_contact_tick_count"] == 0,
        "state_frozen_after_contact": cutoff["frozen_altitude"] is True,
        "propellant_frozen_after_contact": cutoff["frozen_propellant"] is True,
        "touchdown_before_max_time": touchdown is not None
        and touchdown < float(flight.t_final),
        "event_matches_result": flight.touchdown_event is landing.event,
    }
    payload["checks"] = checks
    payload["all_checks_passed"] = bool(all(checks.values()))
    return payload, print_text


def _run_unpowered_landing(
    *,
    gear,
    environment,
    pad,
    clearance,
    simulation_mode="3 DOF",
    quat=(1.0, 0.0, 0.0, 0.0),
    x=0.0,
    y=0.0,
    drag=0.0,
    max_time=4.0,
    criteria=None,
):
    config = load_vehicle_config(DEFAULT_VEHICLE)
    rocket, motor = build_rocket(
        config,
        gear=gear,
        rocket_overrides={
            "power_off_drag": drag,
            "power_on_drag": drag,
        },
    )
    profile = empty_profile(motor)
    ground = float(environment.elevation) + pad.height
    initial = make_initial_solution(
        rocket,
        gear,
        clearance=clearance,
        ground_abs=ground,
        x=x,
        y=y,
        quat=quat,
    )
    with quiet_solver_warnings():
        return Flight(
            rocket=rocket,
            environment=environment,
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode=simulation_mode,
            initial_solution=initial,
            max_time=max_time,
            throttle_profile=profile,
            landing_criteria=LandingCriteria() if criteria is None else criteria,
            landing_pad=pad,
            time_overshoot=False,
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )


def _run_controller_landing_variant(*, x=0.0, y=0.0, clearance=10.0):
    config = load_vehicle_config(DEFAULT_VEHICLE)
    environment = _make_landing_environment()
    pad = _make_pad()
    ground = float(environment.elevation) + pad.height
    gear = standard_gear()
    rocket, _ = build_rocket(config, gear=gear)
    rocket.add_controller(
        Controller(
            _landing_guidance,
            CONTROL_RATE_HZ,
            {},
            name="Demo vertical-speed landing guidance",
        )
    )
    initial = make_initial_solution(
        rocket,
        gear,
        clearance=clearance,
        ground_abs=ground,
        x=x,
        y=y,
        vz=NOMINAL_INITIAL_VZ_M_S,
    )
    with quiet_solver_warnings():
        return Flight(
            rocket=rocket,
            environment=environment,
            rail_length=1.0,
            inclination=90.0,
            heading=0.0,
            simulation_mode="3 DOF",
            initial_solution=initial,
            max_time=NOMINAL_MAX_TIME_S,
            max_time_step=0.02,
            landing_criteria=LandingCriteria(),
            landing_pad=pad,
            continue_after_touchdown=False,
            time_overshoot=False,
            ode_solver="DOP853",
            rtol=1e-9,
            atol=1e-11,
        )


def run_landing_variants():
    """Run negative, boundary and analytic landing cases."""
    environment = _make_landing_environment()
    ground_pad = LandingPad(x=0.0, y=0.0, height=0.0)
    variants = []

    # 1. Analytic unpowered drop from 10 m (minimum foot clearance).
    gear = standard_gear()
    flight = _run_unpowered_landing(
        gear=gear,
        environment=environment,
        pad=ground_pad,
        clearance=10.0,
        drag=0.0,
        max_time=4.0,
    )
    landing = flight.landing
    gravity = float(flight.env.gravity(0.0))
    expected_time = math.sqrt(2.0 * 10.0 / gravity)
    expected_speed = math.sqrt(2.0 * gravity * 10.0)
    payload = landing_payload(flight)
    payload["expected"] = {
        "analytic_touchdown_time_s": expected_time,
        "analytic_impact_speed_m_s": expected_speed,
    }
    payload["observed"] = {
        "touchdown_time_error_s": abs(landing.touchdown_time - expected_time),
        "sink_rate_error_m_s": abs(landing.sink_rate - expected_speed),
    }
    checks = {
        "outcome_touchdown": landing.outcome == "touchdown",
        "analytic_time": abs(landing.touchdown_time - expected_time) < 1e-5,
        "analytic_speed": abs(landing.sink_rate - expected_speed) < 1e-5,
        "sink_criterion_fails": landing.criteria_results["sink_rate"] is False,
        "success_false": landing.success is False,
        "stable": landing.stable is True,
    }
    variants.append(
        {
            "name": "freefall_10m_analytic",
            "description": "Drag-free unpowered drop from 10 m minimum foot clearance",
            "landing": payload,
            "checks": checks,
            "all_checks_passed": bool(all(checks.values())),
        }
    )

    # 2. Controlled landing 2.5 m away from the pad centre.
    flight = _run_controller_landing_variant(x=2.5, clearance=6.0)
    landing = flight.landing
    payload = landing_payload(flight)
    checks = {
        "outcome_touchdown": landing.outcome == "touchdown",
        "miss_distance_2p5": abs(landing.miss_distance - 2.5) < 0.05,
        "miss_criterion_fails": landing.criteria_results["miss_distance"] is False,
        "other_criteria_pass": all(
            value
            for key, value in landing.criteria_results.items()
            if key != "miss_distance"
        ),
        "stable": landing.stable is True,
        "success_false": landing.success is False,
    }
    variants.append(
        {
            "name": "offpad_2p5m",
            "description": "Controlled vertical descent starting 2.5 m off the pad centre",
            "landing": payload,
            "checks": checks,
            "all_checks_passed": bool(all(checks.values())),
        }
    )

    # 3. 10 degree initial tilt on three legs: lowest leg contacts first.
    points = [
        (0.4 * math.cos(angle), 0.4 * math.sin(angle), -0.7)
        for angle in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0)
    ]
    tilted_gear = LandingGear(leg_tip_positions_body=points)
    theta = math.radians(10.0)
    quat = (math.cos(theta / 2.0), 0.0, math.sin(theta / 2.0), 0.0)
    config = load_vehicle_config(DEFAULT_VEHICLE)
    probe_rocket, _ = build_rocket(config, gear=tilted_gear)
    com_z = initial_com_z_body(probe_rocket)
    _, initial_foot_altitudes = foot_geometry(
        tilted_gear, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], quat, com_z
    )
    lowest_leg = int(np.argmin(initial_foot_altitudes))
    flight = _run_unpowered_landing(
        gear=tilted_gear,
        environment=environment,
        pad=ground_pad,
        clearance=2.0,
        simulation_mode="6 DOF",
        quat=quat,
        drag=0.0,
        max_time=3.0,
    )
    landing = flight.landing
    payload = landing_payload(flight)
    payload["expected"] = {"lowest_leg_index": lowest_leg}
    other_heights = [
        float(height)
        for index, height in enumerate(landing.foot_heights)
        if index != lowest_leg
    ]
    checks = {
        "outcome_touchdown": landing.outcome == "touchdown",
        "lowest_leg_first": landing.first_contact_leg == lowest_leg,
        "lowest_leg_at_surface": abs(landing.foot_heights[lowest_leg]) < 1e-6,
        "other_legs_above_surface": min(other_heights) > 0.05,
        "tilt_about_10deg": abs(landing.tilt_deg - 10.0) < 1e-4,
        "tilt_criterion_fails": landing.criteria_results["tilt_deg"] is False,
        "success_false": landing.success is False,
    }
    variants.append(
        {
            "name": "tilt_10deg_three_leg",
            "description": "Unpowered 10 degree tilted drop on a three-leg layout",
            "landing": payload,
            "checks": checks,
            "all_checks_passed": bool(all(checks.values())),
        }
    )

    # 4. Body impact: shorten the legs until the airframe capsule touches first.
    probe_gear = standard_gear()
    probe_rocket, _ = build_rocket(config, gear=probe_gear)
    aft_z, _ = airframe_axial_extent_body(probe_rocket)
    tie_length = (
        float(probe_gear.mount_position[2]) - aft_z + float(probe_rocket.radius)
    )
    short_length = max(0.05, tie_length - 0.1)
    short_gear = standard_gear(leg_length=short_length)
    flight = _run_unpowered_landing(
        gear=short_gear,
        environment=environment,
        pad=ground_pad,
        clearance=2.0,
        drag=0.0,
        max_time=3.0,
    )
    landing = flight.landing
    payload = landing_payload(flight)
    payload["geometry"] = {
        "airframe_aft_body_m": aft_z,
        "body_foot_tie_leg_length_m": tie_length,
        "short_leg_length_m": short_length,
    }
    checks = {
        "outcome_body_impact": landing.outcome == "body_impact",
        "body_impact_time_present": landing.body_impact_time is not None,
        "touchdown_time_is_none": landing.touchdown_time is None,
        "touchdown_position_is_none": landing.touchdown_position is None,
        "first_contact_leg_is_none": landing.first_contact_leg is None,
        "contact_leg_indices_empty": landing.contact_leg_indices == (),
        "feet_above_surface_at_body_impact": min(landing.foot_heights) > 0.05,
        "success_false": landing.success is False,
    }
    variants.append(
        {
            "name": "body_impact_short_legs",
            "description": "Unpowered drop with legs shortened so the airframe capsule hits first",
            "landing": payload,
            "checks": checks,
            "all_checks_passed": bool(all(checks.values())),
        }
    )

    # 5. Static tip-over boundary: CoM projection on the support-polygon edge.
    boundary_gear = LandingGear(
        leg_tip_positions_body=[
            (0.0, 0.0, -0.4),
            (0.4, 0.0, -0.4),
            (0.0, 0.4, -0.4),
        ]
    )
    flight = _run_unpowered_landing(
        gear=boundary_gear,
        environment=environment,
        pad=ground_pad,
        clearance=0.2,
        drag=0.0,
        max_time=2.0,
    )
    landing = flight.landing
    payload = landing_payload(flight)
    checks = {
        "outcome_touchdown": landing.outcome == "touchdown",
        "margin_zero": abs(landing.support_polygon_margin) < 1e-9,
        "unstable": landing.stable is False,
        "tip_over_true": landing.tip_over is True,
        "all_criteria_pass": landing.criteria_passed is True,
        "success_false": landing.success is False,
    }
    variants.append(
        {
            "name": "static_tipover_boundary",
            "description": "Unpowered 0.2 m drop on a triangular footprint with CoM on its boundary",
            "landing": payload,
            "checks": checks,
            "all_checks_passed": bool(all(checks.values())),
        }
    )

    # 6. Landing-gear mass-property composition (static, no flight).
    def _mass_props(leg_mass):
        gear_with_mass = standard_gear(leg_mass=leg_mass, name=f"Gear {leg_mass} kg")
        rocket, motor = build_rocket(config, gear=gear_with_mass)
        profile = empty_profile(motor)
        return {
            "leg_mass_kg": float(leg_mass),
            "gear_mass_kg": float(gear_with_mass.mass),
            "gear_center_of_mass_body_m": gear_with_mass.center_of_mass_position,
            "gear_inertia_components_kg_m2": gear_with_mass.inertia,
            "rocket_dry_mass_kg": float(rocket.dry_mass),
            "rocket_dry_center_of_mass_m": float(rocket.center_of_dry_mass_position),
            "rocket_dry_I11_kg_m2": float(rocket.dry_I_11),
            "rocket_dry_I33_kg_m2": float(rocket.dry_I_33),
            "initial_total_mass_kg": float(rocket.total_mass_at(0.0, profile)),
            "initial_com_body_z_m": float(
                rocket.center_of_mass_at(0.0, profile) * rocket._csys
            ),
        }

    massless = _mass_props(0.0)
    massive = _mass_props(0.8)
    mass_checks = {
        "dry_mass_increase_0p8kg": abs(
            (massive["rocket_dry_mass_kg"] - massless["rocket_dry_mass_kg"]) - 0.8
        )
        < 1e-12,
        "dry_com_moves": abs(
            massive["rocket_dry_center_of_mass_m"]
            - massless["rocket_dry_center_of_mass_m"]
        )
        > 0.01,
        "dry_I11_changes": abs(
            massive["rocket_dry_I11_kg_m2"] - massless["rocket_dry_I11_kg_m2"]
        )
        > 0.01,
        "initial_total_mass_increase_0p8kg": abs(
            massive["initial_total_mass_kg"] - massless["initial_total_mass_kg"] - 0.8
        )
        < 1e-12,
    }
    gear_mass = {
        "description": "Static composition of a synthetic 0.8 kg landing gear with the 300 N hop vehicle",
        "massless_gear": massless,
        "massive_gear": massive,
        "checks": mass_checks,
        "all_checks_passed": bool(all(mass_checks.values())),
    }

    return {
        "schema": f"{SCHEMA_PREFIX}_landing_variants/1",
        "data_status": DATA_STATUS,
        "variants": variants,
        "gear_mass_check": gear_mass,
        "all_checks_passed": bool(
            all(item["all_checks_passed"] for item in variants)
            and gear_mass["all_checks_passed"]
        ),
    }


# ---------------------------------------------------------------------------
# Markdown summary and manifest
# ---------------------------------------------------------------------------


def _fmt(value, spec=".3f", default="N/A"):
    if value is None:
        return default
    return format(float(value), spec)


def _landing_row(name, landing):
    return (
        f"| {name} | {landing.get('outcome')} | {landing.get('first_contact_leg')} | "
        f"{_fmt(landing.get('sink_rate_m_s'), '.2f')} | "
        f"{_fmt(landing.get('tilt_deg'), '.2f')} | "
        f"{_fmt(landing.get('miss_distance_m'), '.2f')} | "
        f"{_fmt(landing.get('support_polygon_margin_m'), '.3f')} | "
        f"{landing.get('stable')} | {landing.get('criteria_passed')} | "
        f"{landing.get('success')} |"
    )


def build_summary_markdown(
    feasibility, scripted, control, nominal, variants, verification=None
):
    """Render a complete raw-results Markdown summary."""
    lines = [
        "# Prayag RocketPy extension demo - raw results",
        "",
        f"> **Data status:** {DATA_STATUS}",
        "",
        "## 1. Engine map and feasibility",
        "",
        scene_feasibility_text(feasibility),
        "## 2. Scripted propulsion (existing Phase 1 demo)",
        "",
        "| Mode | t_final (s) | Max altitude AGL (m) | Final AGL (m) | Max thrust error (N) | Closure (%) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode, item in scripted["flights"].items():
        checks = item["checks"]
        lines.append(
            f"| {mode} | {item['t_final_s']:.3f} | "
            f"{item['max_altitude_agl_m']:.3f} | {item['final_agl_m']:.3f} | "
            f"{checks['max_abs_thrust_error_N']:.3e} | "
            f"{checks['propellant_closure_percent']:.6f} |"
        )
    lines.extend(
        [
            "",
            f"3-DOF sizing benchmark: median "
            f"{_fmt(scripted['benchmark']['median_s'], '.4f')} s, max "
            f"{_fmt(scripted['benchmark']['max_s'], '.4f')} s "
            f"(target < {scripted['benchmark']['target_s']:.1f} s).",
            "",
            "## 3. Closed-loop control, TVC and RCS",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Controller rate / ticks | {control['controller']['rate_hz']:.0f} Hz / {control['controller']['tick_count']} |",
            f"| Max tick-grid error (s) | {control['controller']['max_grid_error_s']:.3e} |",
            f"| Max commanded / achieved throttle | {_fmt(control['actuated_flight']['max_commanded_throttle'], '.3f')} / {_fmt(control['actuated_flight']['max_achieved_throttle'], '.3f')} |",
            f"| Throttle saturation ticks | {control['actuated_flight']['throttle_saturation_ticks']} |",
            f"| Max commanded / achieved gimbal (rad) | {_fmt(control['actuated_flight']['max_commanded_gimbal_rad'], '.3f')} / {_fmt(control['actuated_flight']['max_achieved_gimbal_rad'], '.3f')} |",
            f"| Max achieved / applied RCS (N m) | {_fmt(control['actuated_flight']['max_achieved_rcs_nm'], '.3f')} / {_fmt(control['actuated_flight']['max_applied_rcs_nm'], '.3f')} |",
            f"| Active max / final angular rate (rad/s) | {_fmt(control['actuated_flight']['max_angular_rate_rad_s'], '.4f')} / {_fmt(control['actuated_flight']['final_angular_rate_rad_s'], '.4f')} |",
            f"| Axial baseline max angular rate (rad/s) | {_fmt(control['axial_baseline']['max_angular_rate_rad_s'], '.3e')} |",
            f"| RCS hold final omega, with / without RCS (rad/s) | {_fmt(control['rcs_coast_hold']['with_rcs']['final_omega_rad_s'], '.4f')} / {_fmt(control['rcs_coast_hold']['without_rcs']['final_omega_rad_s'], '.4f')} |",
            f"| RCS hold final tilt, with / without RCS (deg) | {_fmt(control['rcs_coast_hold']['with_rcs']['final_tilt_deg'], '.2f')} / {_fmt(control['rcs_coast_hold']['without_rcs']['final_tilt_deg'], '.2f')} |",
            "",
            "## 4. Nominal powered landing",
            "",
            "| Metric | Value |",
            "|---|---:|",
            f"| Outcome / success | {nominal['landing']['outcome']} / {nominal['landing']['success']} |",
            f"| Touchdown time (s) | {_fmt(nominal['landing']['touchdown_time_s'], '.6f')} |",
            f"| Final simulation time (s) | {_fmt(nominal['landing']['t_final_s'], '.6f')} |",
            f"| Sink rate (m/s) | {_fmt(nominal['landing']['sink_rate_m_s'], '.4f')} |",
            f"| Lateral speed (m/s) | {_fmt(nominal['landing']['lateral_speed_m_s'], '.5f')} |",
            f"| Tilt (deg) | {_fmt(nominal['landing']['tilt_deg'], '.5f')} |",
            f"| Miss distance (m) | {_fmt(nominal['landing']['miss_distance_m'], '.5f')} |",
            f"| Support-polygon margin (m) | {_fmt(nominal['landing']['support_polygon_margin_m'], '.5f')} |",
            f"| Stable / tip-over | {nominal['landing']['stable']} / {nominal['landing']['tip_over']} |",
            f"| First contact leg / contact legs | {nominal['landing']['first_contact_leg']} / {nominal['landing']['contact_leg_indices']} |",
            f"| Engine on at contact | {nominal['landing']['engine_on_at_touchdown']} |",
            f"| Propellant remaining (kg) | {_fmt(nominal['landing']['propellant_remaining_kg'], '.6f')} |",
            f"| Post-contact controller ticks | {nominal['cutoff']['post_contact_tick_count']} |",
            "",
            "### Criteria",
            "",
            "| Criterion | Limit | Metric | Margin | Passed |",
            "|---|---:|---:|---:|---|",
        ]
    )
    limits = nominal["landing"]["criteria"]
    for name, metric_key, limit_key, unit in (
        ("sink_rate", "sink_rate_m_s", "max_sink_rate_m_s", "m/s"),
        ("lateral_speed", "lateral_speed_m_s", "max_lateral_speed_m_s", "m/s"),
        ("tilt_deg", "tilt_deg", "max_tilt_deg", "deg"),
        ("miss_distance", "miss_distance_m", "max_miss_distance_m", "m"),
    ):
        lines.append(
            f"| {name} | {_fmt(limits[limit_key], '.3f')} {unit} | "
            f"{_fmt(nominal['landing'][metric_key], '.4f')} {unit} | "
            f"{_fmt(nominal['landing']['criteria_margins'][name], '.4f')} | "
            f"{nominal['landing']['criteria_results'][name]} |"
        )
    pre = nominal["cutoff"]["one_ulp_before_contact"]
    at = nominal["cutoff"]["at_contact"]
    final = nominal["cutoff"]["final_time"]
    lines.extend(
        [
            "",
            "### Cut-off and frozen phase",
            "",
            "| Time point | Time (s) | Net thrust (N) | Engine on | Throttle | Mass flow (kg/s) | Propellant (kg) | z (m) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
            f"| One ULP before contact | {pre['time_s']:.6f} | {pre['net_thrust_N']:.4f} | {pre['engine_on']:.0f} | {pre['throttle']:.4f} | {pre['mass_flow_rate_kg_s']:.5f} | {pre['propellant_mass_kg']:.6f} | {pre['z_m']:.6f} |",
            f"| At contact | {at['time_s']:.6f} | {at['net_thrust_N']:.4f} | {at['engine_on']:.0f} | {at['throttle']:.4f} | {at['mass_flow_rate_kg_s']:.5f} | {at['propellant_mass_kg']:.6f} | {at['z_m']:.6f} |",
            f"| Final time | {final['time_s']:.6f} | {final['net_thrust_N']:.4f} | {final['engine_on']:.0f} | {final['throttle']:.4f} | {final['mass_flow_rate_kg_s']:.5f} | {final['propellant_mass_kg']:.6f} | {final['z_m']:.6f} |",
            "",
            "## 5. Negative, boundary and mass-property cases",
            "",
            "| Case | Outcome | First leg | Sink (m/s) | Tilt (deg) | Miss (m) | Margin (m) | Stable | Criteria | Success |",
            "|---|---|---:|---:|---:|---:|---:|---|---|---|",
        ]
    )
    for item in variants["variants"]:
        landing = item["landing"]
        lines.append(_landing_row(item["name"], landing))
    massless = variants["gear_mass_check"]["massless_gear"]
    massive = variants["gear_mass_check"]["massive_gear"]
    lines.extend(
        [
            "",
            "### Landing-gear mass composition (static check)",
            "",
            "| Quantity | Massless gear | 0.8 kg gear |",
            "|---|---:|---:|",
            f"| Rocket dry mass (kg) | {massless['rocket_dry_mass_kg']:.6f} | {massive['rocket_dry_mass_kg']:.6f} |",
            f"| Dry CoM (m) | {massless['rocket_dry_center_of_mass_m']:.6f} | {massive['rocket_dry_center_of_mass_m']:.6f} |",
            f"| Dry I11 (kg m2) | {massless['rocket_dry_I11_kg_m2']:.6f} | {massive['rocket_dry_I11_kg_m2']:.6f} |",
            f"| Initial total mass (kg) | {massless['initial_total_mass_kg']:.6f} | {massive['initial_total_mass_kg']:.6f} |",
            f"| Initial CoM body z (m) | {massless['initial_com_body_z_m']:.6f} | {massive['initial_com_body_z_m']:.6f} |",
            "",
        ]
    )
    if verification:
        lines.extend(
            [
                "## 6. Verification",
                "",
                f"- Focused WP1–WP5 tests: {verification.get('focused_wp_tests', 'not provided')}",
                f"- Full pytest suite: {verification.get('full_suite', 'not provided')}",
                f"- Legacy golden regression: {verification.get('golden_regression', 'not provided')}",
                f"- Doctests: {verification.get('doctests', 'not provided')}",
                f"- Ruff format/check: {verification.get('ruff', 'not provided')}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## 6. Verification",
                "",
                "Not embedded by the demo script; see docs/demo/prayag-extensions-demo-report.md and docs/validation/.",
                "",
            ]
        )
    lines.extend(
        [
            "## Demo checks",
            "",
            f"- Engine map and feasibility checks passed: {feasibility['all_checks_passed']}",
            f"- Scripted propulsion checks passed: {scripted['all_demo_checks_passed']}",
            f"- Control/TVC/RCS checks passed: {control['all_checks_passed']}",
            f"- Nominal landing checks passed: {nominal['all_checks_passed']}",
            f"- Landing variant and gear-mass checks passed: {variants['all_checks_passed']}",
            "",
        ]
    )
    return "\n".join(lines)


def write_manifest(output_dir, artifacts, verification=None):
    config = load_vehicle_config(DEFAULT_VEHICLE)
    manifest = {
        "schema": f"{SCHEMA_PREFIX}_manifest/1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_status": DATA_STATUS,
        "git_commit": git_output("rev-parse", "HEAD"),
        "git_branch": git_output("rev-parse", "--abbrev-ref", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain")),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "vehicle_config": relative_path(DEFAULT_VEHICLE),
        "vehicle_config_sha256": sha256_file(DEFAULT_VEHICLE),
        "engine_config": relative_path(config["engine_config_path"]),
        "engine_config_sha256": sha256_file(config["engine_config_path"]),
        "artifacts": artifacts,
        "verification": verification or {},
    }
    write_json(output_dir / "manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data/demo"),
        help="Directory for JSON, Markdown and PNG demo artifacts.",
    )
    parser.add_argument(
        "--verification-json",
        default=None,
        help="Optional JSON file with saved verification summary fields.",
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    verification = None
    verification_source = None
    if args.verification_json:
        verification_source = Path(args.verification_json).resolve()
        with open(verification_source, "r", encoding="utf-8") as file:
            verification = json.load(file)

    print("1/5 Engine map and feasibility ...", flush=True)
    feasibility = collect_engine_and_feasibility()
    feasibility_checks = {
        "configured_cases_feasible": all(
            item["feasible"] for item in feasibility["configured_cases"]
        ),
        "sounding_25kg_flagged_infeasible": (
            feasibility["extra_checks"][0]["feasible"] is False
        ),
        "three_configured_cases": len(feasibility["configured_cases"]) == 3,
    }
    feasibility["checks"] = feasibility_checks
    feasibility["all_checks_passed"] = bool(all(feasibility_checks.values()))
    write_json(output_dir / "engine_feasibility.json", feasibility)
    print(scene_feasibility_text(feasibility), flush=True)

    print("2/5 Scripted two-burn propulsion demo ...", flush=True)
    scripted = run_scripted_demo(output_dir)
    scripted_checks = {
        "modes_present": set(scripted["flights"]) == {"3 DOF", "6 DOF"},
        "closure_under_0p1_percent": all(
            item["checks"]["propellant_closure_percent"] < 0.1
            for item in scripted["flights"].values()
        ),
        "thrust_error_below_1e_4_N": all(
            item["checks"]["max_abs_thrust_error_N"] < 1e-4
            for item in scripted["flights"].values()
        ),
        "benchmark_passed": bool(scripted["benchmark"]["passed"]),
        "ends_in_air": all(
            item["ends_in_air"] for item in scripted["flights"].values()
        ),
    }
    scripted["demo_checks"] = scripted_checks
    scripted["all_demo_checks_passed"] = bool(all(scripted_checks.values()))
    print(
        f"  3-DOF/6-DOF final AGL: "
        f"{scripted['flights']['3 DOF']['final_agl_m']:.2f} / "
        f"{scripted['flights']['6 DOF']['final_agl_m']:.2f} m; "
        f"closure: "
        f"{scripted['flights']['3 DOF']['checks']['propellant_closure_percent']:.3e}% / "
        f"{scripted['flights']['6 DOF']['checks']['propellant_closure_percent']:.3e}%",
        flush=True,
    )

    print("3/5 Closed-loop control, TVC and RCS ...", flush=True)
    control = run_control_and_rcs()
    control_path = output_dir / "control_tvc_rcs.png"
    plot_control_and_rcs(control, control_path)
    control_public = {key: value for key, value in control.items() if key != "_series"}
    control_public["artifacts"] = {"control_plot": relative_path(control_path)}
    write_json(output_dir / "control_tvc_rcs.json", control_public)
    print(
        f"  ticks={control['controller']['tick_count']}, "
        f"sat ticks={control['actuated_flight']['throttle_saturation_ticks']}, "
        f"RCS clip ticks={control['actuated_flight']['rcs_clip_ticks']}, "
        f"active final omega={control['actuated_flight']['final_angular_rate_rad_s']:.4f}, "
        f"RCS hold final omega={control['rcs_coast_hold']['with_rcs']['final_omega_rad_s']:.4f} "
        f"vs no-RCS {control['rcs_coast_hold']['without_rcs']['final_omega_rad_s']:.4f} rad/s",
        flush=True,
    )

    print("4/5 Powered landing and negative/boundary cases ...", flush=True)
    nominal, nominal_print = run_nominal_landing(output_dir)
    write_json(output_dir / "landing_nominal.json", nominal)
    print(nominal_print, flush=True)
    variants = run_landing_variants()
    write_json(output_dir / "landing_variants.json", variants)
    print(
        "  Variants: "
        + ", ".join(
            f"{item['name']}={item['landing']['outcome']}"
            f"(success={item['landing']['success']})"
            for item in variants["variants"]
        )
        + f"; gear mass check={variants['gear_mass_check']['all_checks_passed']}",
        flush=True,
    )

    print("5/5 Summary and manifest ...", flush=True)
    summary_path = output_dir / "demo_summary.md"
    summary_text = build_summary_markdown(
        feasibility, scripted, control_public, nominal, variants, verification
    )
    summary_path.write_text(summary_text, encoding="utf-8")

    artifacts = {
        "engine_feasibility": relative_path(output_dir / "engine_feasibility.json"),
        "scripted_summary_json": relative_path(
            output_dir / "scripted" / "demo_throttle_core_summary.json"
        ),
        "scripted_summary_markdown": relative_path(
            output_dir / "scripted" / "demo_throttle_core_summary.md"
        ),
        "scripted_trajectory_plot": relative_path(
            output_dir / "scripted" / "demo_throttle_core_trajectory.png"
        ),
        "control_json": relative_path(output_dir / "control_tvc_rcs.json"),
        "control_plot": relative_path(control_path),
        "landing_nominal_json": relative_path(output_dir / "landing_nominal.json"),
        "landing_final_approach_plot": nominal["artifacts"]["final_approach_plot"],
        "landing_throttle_plot": nominal["artifacts"]["throttle_plot"],
        "landing_support_polygon_plot": nominal["artifacts"]["support_polygon_plot"],
        "landing_print_summary": nominal["artifacts"]["print_summary"],
        "landing_variants_json": relative_path(output_dir / "landing_variants.json"),
        "summary_markdown": relative_path(summary_path),
    }
    if verification_source is not None:
        artifacts["verification_json"] = relative_path(verification_source)
    write_manifest(output_dir, artifacts, verification)

    all_checks = {
        "feasibility": feasibility["all_checks_passed"],
        "scripted": scripted["all_demo_checks_passed"],
        "control_tvc_rcs": control["all_checks_passed"],
        "landing_nominal": nominal["all_checks_passed"],
        "landing_variants": variants["all_checks_passed"],
    }
    print("\nDemo check results:")
    for name, passed in all_checks.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")
    if not all(all_checks.values()):
        raise SystemExit("One or more demo checks failed; see JSON artifacts.")
    print(f"\nWrote demo artifacts to {output_dir}")


if __name__ == "__main__":
    main()
