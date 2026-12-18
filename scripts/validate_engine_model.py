"""Validate a fitted EngineModel against hot-fire sweep and step-test CSVs.

Reports steady-state residuals per throttle point, an independent step-test
steady check, and observed response delay / first-order time constant for
Phase-2 actuator diagnostics (diagnostics only; not part of the Phase-1
flight model).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rocketpy.motors.engine_model import (  # noqa: E402
    EngineModel,
    _read_hotfire_csv,
    _segment_on_dwells,
)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _steady_points(
    csv_path, model, steady_fraction=0.5, steady_window_s=None, min_window_samples=3
):
    """Compute steady-window residual statistics from a sweep CSV."""
    data, _ = _read_hotfire_csv(csv_path)
    pressure = (
        float(np.mean(data["ambient_pressure_Pa"]))
        if "ambient_pressure_Pa" in data
        else float(model.reference_pressure or 101325.0)
    )
    per_throttle = {}
    measured_by_throttle = {}
    for start, stop, throttle in _segment_on_dwells(data):
        t = data["time_s"][start:stop]
        duration = t[-1] - t[0] if t.size > 1 else 0.0
        window = (
            float(steady_window_s)
            if steady_window_s is not None
            else duration * steady_fraction
        )
        if window <= 0:
            continue
        mask = t >= t[-1] - window - 1e-12
        if int(np.sum(mask)) < min_window_samples:
            continue
        measured = data["thrust_N"][start:stop][mask]
        predicted = model.thrust(throttle, pressure)
        residuals = measured - predicted
        key = round(float(throttle), 9)
        per_throttle.setdefault(key, []).extend(list(residuals))
        measured_by_throttle.setdefault(key, []).append(float(measured.mean()))
    points = []
    for throttle in sorted(per_throttle):
        residuals = np.asarray(per_throttle[throttle], dtype=float)
        measured_mean = float(np.mean(measured_by_throttle[throttle]))
        rms = float(np.sqrt(np.mean(residuals**2)))
        points.append(
            {
                "throttle": float(throttle),
                "samples": int(residuals.size),
                "measured_thrust_ambient_N": measured_mean,
                "fitted_thrust_ambient_N": float(model.thrust(throttle, pressure)),
                "mean_residual_N": float(np.mean(residuals)),
                "residual_rms_N": rms,
                "residual_rms_relative": (
                    rms / abs(measured_mean) if measured_mean else float("nan")
                ),
            }
        )
    return points, pressure


def _step_steady_checks(csv_path, model, window_s=0.5, min_window_samples=20):
    data, _ = _read_hotfire_csv(csv_path)
    pressure = (
        float(np.mean(data["ambient_pressure_Pa"]))
        if "ambient_pressure_Pa" in data
        else float(model.reference_pressure or 101325.0)
    )
    checks = []
    for start, stop, throttle in _segment_on_dwells(data):
        t = data["time_s"][start:stop]
        if t.size < min_window_samples or t[-1] - t[0] < 2 * window_s:
            continue
        mask = t >= t[-1] - window_s - 1e-12
        if int(np.sum(mask)) < min_window_samples:
            continue
        measured = data["thrust_N"][start:stop][mask]
        mean_value = float(np.mean(measured))
        predicted = float(model.thrust(throttle, pressure))
        error = mean_value - predicted
        checks.append(
            {
                "throttle": float(throttle),
                "window_s": [float(t[mask][0]), float(t[mask][-1])],
                "samples": int(np.sum(mask)),
                "measured_thrust_ambient_N": mean_value,
                "fitted_thrust_ambient_N": predicted,
                "mean_error_N": error,
                "relative_error": error / predicted if predicted else float("nan"),
            }
        )
    return checks


def _first_crossing(times, progress, threshold):
    """Return (time, value) of first upward crossing of ``threshold``."""
    for index, value in enumerate(progress):
        if value >= threshold:
            if index == 0:
                return float(times[0]), float(value)
            previous = progress[index - 1]
            fraction = (
                (threshold - previous) / (value - previous)
                if value != previous
                else 0.0
            )
            time = times[index - 1] + fraction * (times[index] - times[index - 1])
            return float(time), float(threshold)
    return None, None


def _analyse_step_transitions(csv_path, model, max_abs_window_s=1.8):
    data, _ = _read_hotfire_csv(csv_path)
    times = data["time_s"]
    on = data["command_on"]
    throttle_cmd = data["throttle_cmd"]
    thrust = data["thrust_N"]
    pressure = (
        data["ambient_pressure_Pa"]
        if "ambient_pressure_Pa" in data
        else np.full_like(times, float(model.reference_pressure or 101325.0))
    )
    # Estimate measurement noise from the initial off segment.
    initial = np.ones(times.size, dtype=bool)
    changes = []
    previous = (False, 0.0)
    for index in range(times.size):
        current = (bool(on[index]), float(throttle_cmd[index]) if on[index] else 0.0)
        if current != previous:
            changes.append((index, previous, current))
            previous = current
    if changes:
        initial = np.arange(times.size) < changes[0][0]
    noise_sigma = float(np.std(thrust[initial])) if np.sum(initial) > 5 else 0.1
    results = []
    for change_number, (index, previous, current) in enumerate(changes):
        t_cmd = float(times[index])
        next_index = (
            changes[change_number + 1][0]
            if change_number + 1 < len(changes)
            else times.size
        )
        end_time = min(float(times[next_index - 1]), t_cmd + max_abs_window_s)
        # Only evaluate transitions whose command window is non-degenerate.
        mask = (times >= t_cmd - 1e-12) & (times <= end_time + 1e-12)
        segment_t = times[mask]
        segment_y = thrust[mask]
        segment_p = pressure[mask]
        previous_on, previous_u = previous
        current_on, current_u = current
        previous_target = (
            model.thrust(previous_u, float(segment_p[0])) if previous_on else 0.0
        )
        current_target = (
            model.thrust(current_u, float(segment_p[0])) if current_on else 0.0
        )
        delta = current_target - previous_target
        if abs(delta) < 1e-6 or segment_t.size < 10:
            continue
        # Final value from the last 25 % of the window to avoid future steps.
        tail_count = max(5, segment_t.size // 4)
        final_value = float(np.mean(segment_y[-tail_count:]))
        effective_delta = final_value - previous_target
        if abs(effective_delta) < 1e-6:
            continue
        sign = 1.0 if effective_delta > 0 else -1.0
        progress = sign * (segment_y - previous_target) / abs(effective_delta)
        noise_fraction = (
            noise_sigma / abs(effective_delta) if abs(effective_delta) > 0 else 0.0
        )
        start_threshold = max(0.02, 5.0 * noise_fraction)
        t_start, _ = _first_crossing(segment_t, progress, start_threshold)
        t10, _ = _first_crossing(segment_t, progress, 0.10)
        t90, _ = _first_crossing(segment_t, progress, 0.90)
        if t_start is None:
            continue
        if t_start <= segment_t[0] + 1e-12 and abs(previous_target) < 1e-9:
            # Ignition starts before the first sample; still usable.
            pass
        # Estimate tau from the exponential tail using log-linear regression.
        y_start = float(np.interp(t_start, segment_t, segment_y))
        selected_t = []
        selected_y = []
        tau_est = float("nan") if current_on else None
        delay_est = float("nan") if current_on else float(t_start - t_cmd)
        if current_on:
            for sample_index, (time_value, value) in enumerate(
                zip(segment_t, segment_y)
            ):
                if time_value < t_start + 1e-9:
                    continue
                if progress[sample_index] < start_threshold:
                    continue
                if progress[sample_index] > 0.95:
                    continue
                selected_t.append(time_value)
                selected_y.append(value)
        if current_on and len(selected_t) >= 5:
            selected_t = np.asarray(selected_t)
            selected_y = np.asarray(selected_y)
            remaining = final_value - selected_y
            initial_remaining = final_value - y_start
            if abs(initial_remaining) > 1e-9 and np.all(
                remaining * initial_remaining > 0
            ):
                ratio = np.abs(remaining / initial_remaining)
                good = (ratio > 0.02) & (ratio < 0.98)
                if np.sum(good) >= 4:
                    coefficients = np.polyfit(
                        selected_t[good] - t_start, np.log(ratio[good]), 1
                    )
                    if coefficients[0] < -1e-6:
                        tau_est = float(-1.0 / coefficients[0])
        if (
            current_on
            and tau_est is not None
            and math.isfinite(tau_est)
            and tau_est > 0
        ):
            delay_est = float(
                t_start - t_cmd - tau_est * math.log(1.0 / (1.0 - start_threshold))
            )
        rise_10_90 = (
            float(t90 - t10) if t10 is not None and t90 is not None else float("nan")
        )
        results.append(
            {
                "command_time_s": t_cmd,
                "from": {"on": previous_on, "throttle": previous_u},
                "to": {"on": current_on, "throttle": current_u},
                "delta_net_thrust_N": float(current_target - previous_target),
                "response_start_s": t_start,
                "estimated_delay_s": delay_est,
                "estimated_tau_s": tau_est,
                "rise_10_90_s": rise_10_90,
            }
        )
    return results, noise_sigma


def _write_report(path, payload):
    lines = [
        f"# Engine model validation — {payload['engine']}",
        "",
        f"- Fitted map: `{payload['map_path']}`",
        f"- Map SHA-256: `{payload['map_sha256']}`",
        f"- Sweep CSV: `{payload['sweep_csv']}` (SHA-256 `{payload['sweep_sha256']}`)",
    ]
    if payload.get("steps_csv"):
        lines.append(
            f"- Steps CSV: `{payload['steps_csv']}` "
            f"(SHA-256 `{payload['steps_sha256']}`)"
        )
    lines.extend(
        [
            f"- Residual RMS threshold: {payload['residual_threshold'] * 100:.2f}%",
            f"- Validation status: {'PASS' if payload['passed'] else 'FAIL'}",
            "",
        ]
    )
    if payload.get("provenance"):
        lines.extend([f"> **Provenance:** {payload['provenance']}", ""])
    lines.extend(
        [
            "## Sweep steady-state residuals",
            "",
            "| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Mean residual (N) | RMS residual (N) | RMS residual (%) |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for point in payload["sweep_points"]:
        lines.append(
            f"| {point['throttle']:.3f} | {point['samples']} | "
            f"{point['measured_thrust_ambient_N']:.3f} | "
            f"{point['fitted_thrust_ambient_N']:.3f} | "
            f"{point['mean_residual_N']:.4f} | "
            f"{point['residual_rms_N']:.4f} | "
            f"{point['residual_rms_relative'] * 100:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Maximum sweep RMS residual: "
            f"{payload['max_sweep_residual_relative'] * 100:.3f}%.",
            "",
        ]
    )
    if payload.get("step_steady_checks"):
        lines.extend(
            [
                "## Step-test steady-state checks",
                "",
                "| Throttle | Samples | Measured ambient thrust (N) | Fitted ambient thrust (N) | Relative error (%) |",
                "|---:|---:|---:|---:|---:|",
            ]
        )
        for check in payload["step_steady_checks"]:
            lines.append(
                f"| {check['throttle']:.3f} | {check['samples']} | "
                f"{check['measured_thrust_ambient_N']:.3f} | "
                f"{check['fitted_thrust_ambient_N']:.3f} | "
                f"{check['relative_error'] * 100:+.3f} |"
            )
        lines.append("")
    if payload.get("step_transitions"):
        lines.extend(
            [
                "## Step-response diagnostics (Phase 2 only)",
                "",
                "| Command time (s) | Transition | Delta net thrust (N) | Estimated delay (s) | Estimated tau (s) | 10–90% rise (s) |",
                "|---:|---|---:|---:|---:|---:|",
            ]
        )
        for item in payload["step_transitions"]:
            from_state = (
                f"{item['from']['throttle']:.2f}" if item["from"]["on"] else "off"
            )
            to_state = f"{item['to']['throttle']:.2f}" if item["to"]["on"] else "off"
            tau_text = (
                f"{item['estimated_tau_s']:.4f}"
                if item["estimated_tau_s"] is not None
                else "n/a (clamped)"
            )
            lines.append(
                f"| {item['command_time_s']:.3f} | {from_state} → {to_state} | "
                f"{item['delta_net_thrust_N']:.2f} | "
                f"{item['estimated_delay_s']:.4f} | "
                f"{tau_text} | "
                f"{item['rise_10_90_s']:.4f} |"
            )
        lines.extend(
            [
                "",
                "Fixed ignition/shutdown delays remain the Phase-1 model; the "
                "fitted time constants are recorded for the Phase-2 actuator "
                "model and are not applied to flight thrust.",
                "",
            ]
        )
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--map", required=True)
    parser.add_argument("--steps", default=None)
    parser.add_argument("--output", required=True)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--steady-fraction", type=float, default=0.5)
    parser.add_argument("--steady-window", type=float, default=None)
    parser.add_argument("--min-window-samples", type=int, default=3)
    parser.add_argument("--residual-threshold", type=float, default=0.03)
    parser.add_argument("--provenance", default=None)
    args = parser.parse_args()

    model = EngineModel.from_json(args.map)
    sweep_points, _ = _steady_points(
        args.csv,
        model,
        args.steady_fraction,
        args.steady_window,
        args.min_window_samples,
    )
    residual_rels = [
        point["residual_rms_relative"]
        for point in sweep_points
        if np.isfinite(point["residual_rms_relative"])
    ]
    max_rel = max(residual_rels) if residual_rels else float("nan")
    step_checks = []
    step_transitions = []
    noise_sigma = None
    if args.steps:
        step_checks = _step_steady_checks(args.steps, model)
        step_transitions, noise_sigma = _analyse_step_transitions(args.steps, model)
    passed = bool(
        np.isfinite(max_rel)
        and max_rel <= args.residual_threshold
        and all(
            abs(check["relative_error"]) <= args.residual_threshold
            for check in step_checks
        )
    )
    provenance = args.provenance or model.metadata.get("provenance")
    payload = {
        "engine": model.name,
        "map_path": args.map,
        "map_sha256": _sha256(args.map),
        "sweep_csv": args.csv,
        "sweep_sha256": _sha256(args.csv),
        "steps_csv": args.steps,
        "steps_sha256": _sha256(args.steps) if args.steps else None,
        "residual_threshold": args.residual_threshold,
        "max_sweep_residual_relative": max_rel,
        "sweep_points": sweep_points,
        "step_steady_checks": step_checks,
        "step_transitions": step_transitions,
        "step_noise_sigma_N": noise_sigma,
        "provenance": provenance,
        "passed": passed,
    }
    _write_report(args.output, payload)
    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2)
            file.write("\n")
    print(
        f"Validated {args.map}: max sweep residual "
        f"{max_rel * 100:.3f}% -> {'PASS' if passed else 'FAIL'}"
    )
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
