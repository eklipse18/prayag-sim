"""Phase 1 throttle-core end-to-end demo (Gate G1).

Runs the placeholder 300 N hop vehicle with a scripted schedule:
100 % ascent burn -> coast -> restart at 55 % -> shutdown, in both 3-DOF and
standard 6-DOF modes.  Writes a summary JSON, a short markdown summary and a
trajectory summary plot, and verifies live thrust, mass, propellant closure and
ending-in-air conditions.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rocketpy import (  # noqa: E402
    Environment,
    Flight,
    Rocket,
    ThrottleProfile,
    ThrottleableMotor,
    load_vehicle_config,
)

DEFAULT_VEHICLE = ROOT / "data/vehicles/vehicle_300N_hop_100m.json"
SCHEDULE = [
    (0.0, True, 1.0),  # 100 % ascent burn
    (1.5, False, 0.0),  # cut-off
    (3.0, True, 0.55),  # restart at 55 %
    (4.0, False, 0.0),  # final cut-off, flight ends in the air
]


def _build_rocket(engine, config):
    motor_fields = dict(config["motor"])
    motor = ThrottleableMotor(engine=engine, **motor_fields)
    rocket = Rocket(**dict(config["rocket"]))
    rocket.add_motor(motor, position=float(config.get("motor_position", 0.0)))
    return rocket, motor


def _run_flight(config, engine, profile, simulation_mode, max_time):
    rocket, motor = _build_rocket(engine, config)
    environment = Environment(
        latitude=17.3,
        longitude=78.5,
        elevation=500,
        date=(2024, 6, 21, 12),
    )
    flight = Flight(
        rocket=rocket,
        environment=environment,
        rail_length=1.0,
        inclination=90.0,
        heading=0.0,
        simulation_mode=simulation_mode,
        throttle_profile=profile,
        max_time=max_time,
    )
    return flight, rocket, motor


def _check_live_outputs(flight, rocket, motor, profile):
    # Compare at raw solver nodes.  Output splines are exact at those nodes,
    # including the profile boundaries that Flight inserts as time nodes.
    nodes = np.asarray(flight.solution_array)
    max_thrust_abs_error = 0.0
    max_mass_abs_error = 0.0
    max_propellant_abs_error = 0.0
    for node in nodes:
        time = float(node[0])
        pressure = flight.env.pressure.get_value_opt(float(node[3]))
        expected_thrust = profile.thrust_at(time, pressure)
        max_thrust_abs_error = max(
            max_thrust_abs_error, abs(float(flight.net_thrust(time)) - expected_thrust)
        )
        max_mass_abs_error = max(
            max_mass_abs_error,
            abs(float(flight.vehicle_mass(time)) - rocket.total_mass_at(time, profile)),
        )
        max_propellant_abs_error = max(
            max_propellant_abs_error,
            abs(
                float(flight.propellant_mass(time))
                - motor.propellant_mass_at(time, profile)
            ),
        )
    final_time = float(flight.t_final)
    reported_used = float(
        rocket.propellant_mass_at(0.0, profile) - flight.propellant_mass(final_time)
    )
    expected_used = float(profile.propellant_used_at(final_time))
    closure = (
        abs(reported_used - expected_used) / motor.usable_propellant
        if motor.usable_propellant > 0
        else 0.0
    )
    return {
        "max_abs_thrust_error_N": max_thrust_abs_error,
        "max_abs_vehicle_mass_error_kg": max_mass_abs_error,
        "max_abs_propellant_mass_error_kg": max_propellant_abs_error,
        "propellant_used_reported_kg": reported_used,
        "propellant_used_expected_kg": expected_used,
        "propellant_closure_relative": closure,
        "propellant_closure_percent": closure * 100.0,
    }


def _plots(flights, profile, path):
    fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
    colors = {"3 DOF": "tab:blue", "6 DOF": "tab:orange"}
    for label, flight in flights.items():
        times = np.linspace(0.0, float(flight.t_final), 300)
        axes[0].plot(
            times,
            flight.z(times) - flight.env.elevation,
            label=label,
            color=colors[label],
        )
        axes[1].plot(times, flight.net_thrust(times), label=label, color=colors[label])
        axes[2].plot(
            times,
            flight.propellant_mass(times),
            label=f"{label} remaining propellant mass",
            color=colors[label],
        )
    axes[0].set_ylabel("Altitude AGL (m)")
    axes[0].set_title("Phase 1 throttle-core demo: 100 % burn -> coast -> 55 % restart")
    axes[1].set_ylabel("Net thrust (N)")
    axes[2].set_ylabel("Remaining propellant mass (kg)")
    axes[2].set_xlabel("Time (s)")
    for axis in axes:
        axis.grid(True, alpha=0.3)
        axis.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vehicle", default=str(DEFAULT_VEHICLE))
    parser.add_argument("--max-time", type=float, default=5.5)
    parser.add_argument("--benchmark-runs", type=int, default=5)
    parser.add_argument("--output-dir", default=str(ROOT / "data/hotfire/fitted"))
    args = parser.parse_args()

    config = load_vehicle_config(args.vehicle)
    engine = config["engine"]
    # Build a temporary motor to size usable propellant for the profile.
    _, motor_for_profile = _build_rocket(engine, config)
    profile = ThrottleProfile.from_commands(
        SCHEDULE,
        engine,
        usable_propellant=motor_for_profile.usable_propellant,
    )
    summary = {
        "schema": "prayag.throttle_core_demo/1",
        "vehicle_config": str(args.vehicle),
        "schedule": [{"time_s": t, "on": on, "throttle": u} for t, on, u in SCHEDULE],
        "profile_boundaries_s": list(profile.boundaries),
        "on_segments": [
            {
                "start_s": start,
                "end_s": None if math.isinf(end) else end,
                "throttle": throttle,
                "mass_flow_rate_kg_s": mdot,
            }
            for start, end, throttle, mdot in profile.on_segments
        ],
        "flights": {},
    }
    flights = {}
    for mode in ("3 DOF", "6 DOF"):
        flight, rocket, motor = _run_flight(
            config, engine, profile, mode, args.max_time
        )
        checks = _check_live_outputs(flight, rocket, motor, profile)
        finite = bool(np.all(np.isfinite(np.asarray(flight.solution_array))))
        final_agl = float(flight.z(flight.t_final) - flight.env.elevation)
        sample_times = np.linspace(0.0, float(flight.t_final), 300)
        max_altitude_agl = float(np.max(flight.z(sample_times)) - flight.env.elevation)
        mode_summary = {
            "t_final_s": float(flight.t_final),
            "max_altitude_agl_m": max_altitude_agl,
            "final_agl_m": final_agl,
            "final_vz_m_s": float(flight.vz(flight.t_final)),
            "ends_in_air": final_agl > 0.0,
            "peacefully_finite": finite,
            "propellant_exhausted": bool(flight.propellant_exhausted),
            "exhaustion_time_s": flight.exhaustion_time,
            "checks": checks,
        }
        assert mode_summary["ends_in_air"], mode
        assert mode_summary["peacefully_finite"], mode
        assert checks["propellant_closure_relative"] < 1e-3, mode
        assert checks["max_abs_thrust_error_N"] < 1e-4, mode
        summary["flights"][mode] = mode_summary
        flights[mode] = flight

    benchmark_samples = []
    for _ in range(max(0, args.benchmark_runs)):
        started = time.perf_counter()
        _run_flight(config, engine, profile, "3 DOF", args.max_time)
        benchmark_samples.append(time.perf_counter() - started)
    benchmark = {
        "runs": len(benchmark_samples),
        "median_s": float(np.median(benchmark_samples)) if benchmark_samples else None,
        "max_s": float(np.max(benchmark_samples)) if benchmark_samples else None,
        "samples_s": benchmark_samples,
        "target_s": 0.2,
        "passed": bool(benchmark_samples and max(benchmark_samples) < 0.2),
    }
    assert benchmark["passed"], benchmark

    summary["benchmark"] = benchmark
    summary["comparison"] = {
        "final_agl_difference_m": abs(
            summary["flights"]["3 DOF"]["final_agl_m"]
            - summary["flights"]["6 DOF"]["final_agl_m"]
        ),
        "propellant_closure_under_0_1_percent": all(
            item["checks"]["propellant_closure_relative"] < 1e-3
            for item in summary["flights"].values()
        ),
    }
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "demo_throttle_core_summary.json"
    with open(json_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")
    plot_path = output_dir / "demo_throttle_core_trajectory.png"
    _plots(flights, profile, plot_path)
    md_lines = [
        "# Phase 1 throttle-core demo output",
        "",
        f"- Vehicle config: `{args.vehicle}` (placeholder config)",
        f"- Schedule: 100 % burn -> coast -> 55 % restart -> shutdown; "
        f"profile boundaries {summary['profile_boundaries_s']} s",
        "",
        "| Mode | Final time (s) | Max altitude AGL (m) | Final AGL (m) | Ends in air | Max thrust error (N) | Propellant closure |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    for mode, item in summary["flights"].items():
        md_lines.append(
            f"| {mode} | {item['t_final_s']:.3f} | {item['max_altitude_agl_m']:.2f} | "
            f"{item['final_agl_m']:.2f} | {item['ends_in_air']} | "
            f"{item['checks']['max_abs_thrust_error_N']:.3e} | "
            f"{item['checks']['propellant_closure_percent']:.6f}% |"
        )
    md_lines.extend(
        [
            "",
            f"3-DOF sizing benchmark ({benchmark['runs']} runs): median "
            f"{benchmark['median_s']:.4f} s, max {benchmark['max_s']:.4f} s "
            f"(target < {benchmark['target_s']:.1f} s).",
            "",
            f"Summary JSON: `{json_path}`",
            f"Trajectory plot: `{plot_path}`",
            "",
        ]
    )
    (output_dir / "demo_throttle_core_summary.md").write_text(
        "\n".join(md_lines), encoding="utf-8"
    )
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
