"""Generate clearly labelled synthetic hot-fire CSVs for workflow validation.

Real Prayag Aerospace hot-fire data is not available in this repository.  This
script synthesises sweep and step-test CSVs from the placeholder engine JSON
configs in ``data/engines/`` so that the fitting and validation pipeline can
be exercised end-to-end.  Filenames and every report containing these files
must retain the ``SYNTHETIC`` provenance marker.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from rocketpy.motors.engine_model import EngineModel

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ENGINES = (
    "engine_250N_validated.json",
    "engine_300N_throttleable.json",
    "engine_2500N_prayag.json",
)
REFERENCE_PRESSURE = 101325.0
STEP_TAU_S = 0.06


def _write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(columns)
        for row in rows:
            writer.writerow(row)


def _sweep_schedule(throttles, dwell_s=4.0, gap_s=1.0, lead_off_s=0.5):
    """Return (start, end, on, throttle) intervals for a throttle sweep."""
    segments = [(0.0, lead_off_s, False, 0.0)]
    time = lead_off_s
    for index, throttle in enumerate(throttles):
        segments.append((time, time + dwell_s, True, float(throttle)))
        time += dwell_s
        if index < len(throttles) - 1:
            segments.append((time, time + gap_s, False, 0.0))
            time += gap_s
    segments.append((time, time + gap_s, False, 0.0))
    return segments, time + gap_s


def _step_schedule():
    """Command schedule for restart and throttle step tests."""
    return [
        (0.0, False, 0.0),
        (0.5, True, 1.0),
        (2.0, True, 0.5),
        (3.0, True, 0.2),
        (4.0, False, 0.0),
        (5.0, True, 0.6),
        (6.5, False, 0.0),
    ]


def _state_at(schedule, time):
    on, throttle = False, 0.0
    for t_cmd, state_on, state_throttle in schedule:
        if time + 1e-12 >= t_cmd:
            on, throttle = bool(state_on), float(state_throttle)
        else:
            break
    return on, throttle


def _segment_state_at(segments, time):
    on, throttle = False, 0.0
    for start, end, state_on, state_throttle in segments:
        if start - 1e-12 <= time < end - 1e-12:
            on, throttle = bool(state_on), float(state_throttle)
            break
    return on, throttle


def _make_sweep(model, engine_key, include_mdot, include_mass, noise_std):
    rng = np.random.default_rng(20261218 + sum(map(ord, engine_key)))
    segments, duration = _sweep_schedule(model.throttle_points)
    times = np.arange(0.0, duration + 1e-9, 0.02)
    columns = [
        "time_s",
        "command_on",
        "throttle_cmd",
        "thrust_N",
        "chamber_pressure_Pa",
        "tank_pressure_Pa",
        "ambient_pressure_Pa",
    ]
    if include_mass:
        columns.append("propellant_mass_kg")
    if include_mdot:
        columns.append("mdot_kg_s")

    # Start with enough tank mass for the complete burn plus margin.
    max_mdot = model.mass_flow_rate(model.max_throttle)
    propellant_mass = max_mdot * 20.0
    rows = []
    for time in times:
        on, throttle = _segment_state_at(segments, time)
        if on:
            net_thrust = model.thrust(throttle, REFERENCE_PRESSURE)
            mdot = model.mass_flow_rate(throttle)
            chamber = 300_000.0 + 2_500_000.0 * throttle
        else:
            net_thrust = 0.0
            mdot = 0.0
            chamber = REFERENCE_PRESSURE
        measured_thrust = net_thrust + rng.normal(0.0, noise_std)
        propellant_mass -= mdot * 0.02
        row = [
            f"{time:.6f}",
            "true" if on else "false",
            f"{throttle:.6f}" if on else "0.000000",
            f"{measured_thrust:.6f}",
            f"{chamber:.3f}",
            "2800000.000",
            f"{REFERENCE_PRESSURE:.3f}",
        ]
        if include_mass:
            row.append(f"{propellant_mass:.9f}")
        if include_mdot:
            row.append(f"{mdot:.9f}")
        rows.append(row)
    return columns, rows


def _make_steps(model, noise_std):
    rng = np.random.default_rng(20261219 + len(model.name))
    schedule = _step_schedule()
    dt = 0.005
    duration = 8.0
    times = np.arange(0.0, duration + 1e-9, dt)
    columns = [
        "time_s",
        "command_on",
        "throttle_cmd",
        "thrust_N",
        "chamber_pressure_Pa",
        "tank_pressure_Pa",
        "ambient_pressure_Pa",
        "mdot_kg_s",
        "propellant_mass_kg",
    ]
    decay = math.exp(-dt / STEP_TAU_S)
    vacuum_thrust = 0.0
    mdot_state = 0.0
    propellant_mass = model.mass_flow_rate(model.max_throttle) * 20.0

    # Commands take effect after the engine's fixed delays.  A throttle change
    # while already on takes effect immediately.
    transitions = []
    commanded_on = False
    for t_cmd, on, throttle in schedule:
        if on:
            if commanded_on:
                transitions.append((t_cmd, True, throttle))
            else:
                transitions.append((t_cmd + model.ignition_delay_s, True, throttle))
            commanded_on = True
        else:
            if commanded_on:
                transitions.append((t_cmd + model.shutdown_delay_s, False, 0.0))
            commanded_on = False

    rows = []
    for time in times:
        on, throttle = _state_at(schedule, time)
        effective_on, effective_throttle = _state_at(transitions, time)
        target_thrust = model.vacuum_thrust(effective_throttle) if effective_on else 0.0
        target_mdot = model.mass_flow_rate(effective_throttle) if effective_on else 0.0
        vacuum_thrust = target_thrust + (vacuum_thrust - target_thrust) * decay
        mdot_state = target_mdot + (mdot_state - target_mdot) * decay
        net_thrust = max(vacuum_thrust - REFERENCE_PRESSURE * model.exit_area, 0.0)
        measured_thrust = net_thrust + rng.normal(0.0, noise_std)
        propellant_mass -= mdot_state * dt
        chamber = (
            300_000.0 + 2_500_000.0 * effective_throttle
            if effective_on
            else REFERENCE_PRESSURE
        )
        rows.append(
            [
                f"{time:.6f}",
                "true" if on else "false",
                f"{throttle:.6f}" if on else "0.000000",
                f"{measured_thrust:.6f}",
                f"{chamber:.3f}",
                "2800000.000",
                f"{REFERENCE_PRESSURE:.3f}",
                f"{mdot_state:.9f}",
                f"{propellant_mass:.9f}",
            ]
        )
    return columns, rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine-dir", default=str(ROOT / "data/engines"))
    parser.add_argument("--output-dir", default=str(ROOT / "data/hotfire"))
    args = parser.parse_args()
    engine_dir = Path(args.engine_dir)
    output_dir = Path(args.output_dir)
    manifest = {"schema": "prayag.synthetic_hotfire/1", "engines": []}
    for filename in DEFAULT_ENGINES:
        model = EngineModel.from_json(engine_dir / filename)
        engine_key = Path(filename).stem
        max_thrust = model.vacuum_thrust(model.max_throttle)
        noise_std = max(0.05, 0.0008 * max_thrust)
        if "2500" in engine_key:
            include_mdot, include_mass = True, False
        elif "250N" in engine_key:
            include_mdot, include_mass = False, True
        else:
            include_mdot, include_mass = False, False
        sweep_columns, sweep_rows = _make_sweep(
            model, engine_key, include_mdot, include_mass, noise_std
        )
        sweep_path = output_dir / f"{engine_key}_sweep_SYNTHETIC.csv"
        _write_csv(sweep_path, sweep_columns, sweep_rows)
        step_columns, step_rows = _make_steps(model, noise_std)
        step_path = output_dir / f"{engine_key}_steps_SYNTHETIC.csv"
        _write_csv(step_path, step_columns, step_rows)
        manifest["engines"].append(
            {
                "engine_key": engine_key,
                "source_engine_config": str(Path("data/engines") / filename),
                "sweep_csv": str(sweep_path.relative_to(ROOT)),
                "steps_csv": str(step_path.relative_to(ROOT)),
                "mdot_channel_included": include_mdot,
                "propellant_mass_channel_included": include_mass,
                "synthetic": True,
            }
        )
    manifest_path = output_dir / "synthetic_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=2)
        file.write("\n")
    print(f"Wrote synthetic hot-fire CSVs to {output_dir}")


if __name__ == "__main__":
    main()
