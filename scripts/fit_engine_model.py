"""Fit an EngineModel throttle map from a hot-fire sweep CSV.

Example
-------
python scripts/fit_engine_model.py \
    --csv data/hotfire/engine_2500N_prayag_sweep_SYNTHETIC.csv \
    --output data/hotfire/fitted/engine_2500N_prayag_map.json \
    --name "2.5 kN Prayag landing engine" \
    --exit-area 0.002 \
    --ignition-delay 0.10 --shutdown-delay 0.06 \
    --report-md data/hotfire/fitted/engine_2500N_prayag_fit_report.md \
    --report-json data/hotfire/fitted/engine_2500N_prayag_fit_report.json \
    --plots-dir data/hotfire/fitted \
    --synthetic-placeholder
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rocketpy.motors.engine_model import (  # noqa: E402
    G0,
    _read_hotfire_csv,
    _segment_on_dwells,
    fit_engine_model_from_csv,
)


def _parse_isp_vacuum(value):
    """Parse a constant Isp, a JSON dict string, or a JSON file path."""
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    path = Path(text)
    if path.is_file():
        payload = json.loads(path.read_text(encoding="utf-8"))
    else:
        payload = json.loads(text)
    if isinstance(payload, (int, float)):
        return float(payload)
    if isinstance(payload, dict):
        return {float(key): float(item) for key, item in payload.items()}
    if (
        isinstance(payload, list)
        and len(payload) == 2
        and all(isinstance(item, list) for item in payload)
    ):
        return np.asarray(payload, dtype=float)
    raise ValueError(
        "--isp-vacuum must be a number, a {throttle: Isp} JSON object, a "
        "JSON file containing one, or a list of [throttle, Isp] pairs."
    )


def _steady_samples(csv_path, steady_fraction, steady_window_s, min_window_samples):
    """Return per-dwell steady-window samples keyed by throttle."""
    data, _ = _read_hotfire_csv(csv_path)
    pressure = (
        float(np.mean(data["ambient_pressure_Pa"]))
        if "ambient_pressure_Pa" in data
        else None
    )
    dwells = []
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
        dwells.append(
            {
                "start": float(t[0]),
                "end": float(t[-1]),
                "throttle": float(throttle),
                "thrust": data["thrust_N"][start:stop][mask],
            }
        )
    return dwells, pressure


def _residual_summary(dwells, model, pressure, fitted_thrust_values):
    """Compute per-throttle RMS residuals between steady data and the map."""
    by_throttle = {}
    for dwell in dwells:
        key = round(dwell["throttle"], 9)
        by_throttle.setdefault(key, []).append(dwell)
    points = []
    for fitted in fitted_thrust_values:
        throttle = round(float(fitted["throttle"]), 9)
        group = by_throttle.get(throttle, [])
        residuals = []
        for dwell in group:
            predicted = model.thrust(dwell["throttle"], pressure)
            residuals.extend(list(dwell["thrust"] - predicted))
        residuals = np.asarray(residuals, dtype=float)
        rms = float(np.sqrt(np.mean(residuals**2))) if residuals.size else float("nan")
        measured_net = (
            float(np.mean([np.mean(d["thrust"]) for d in group]))
            if group
            else float("nan")
        )
        relative = (
            rms / abs(measured_net)
            if measured_net and np.isfinite(measured_net)
            else float("nan")
        )
        points.append(
            {
                "throttle": float(fitted["throttle"]),
                "measured_thrust_ambient_N": measured_net,
                "fitted_thrust_ambient_N": float(
                    model.thrust(float(fitted["throttle"]), pressure)
                ),
                "residual_rms_N": rms,
                "residual_rms_relative": relative,
                "samples": int(residuals.size),
                "vacuum_thrust_measured_N": float(fitted["vacuum_thrust_N"]),
                "vacuum_thrust_std_N": float(fitted["vacuum_thrust_std_N"]),
                "mass_flow_rate_kg_s": float(fitted["mass_flow_rate_kg_s"]),
                "mdot_source": fitted["mdot_source"],
                "isp_vacuum_s": float(fitted["isp_vacuum_s"]),
                "dwells": int(fitted["dwells"]),
            }
        )
    return points


def _plot_results(model, report_points, csv_path, pressure, plots_dir, engine_key):
    """Write thrust/mdot/Isp map plots and a measured-vs-fitted time trace."""
    plots_dir.mkdir(parents=True, exist_ok=True)
    u = np.linspace(model.min_throttle, model.max_throttle, 201)
    vacuum = np.array([model.vacuum_thrust(value) for value in u])
    mdot = np.array([model.mass_flow_rate(value) for value in u])
    isp = vacuum / (G0 * mdot)
    points_u = np.array([p["throttle"] for p in report_points])
    points_vac = np.array([p["vacuum_thrust_measured_N"] for p in report_points])
    points_mdot = np.array([p["mass_flow_rate_kg_s"] for p in report_points])
    points_isp = np.array([p["isp_vacuum_s"] for p in report_points])

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(u, vacuum, label="Fitted vacuum thrust")
    ax.scatter(
        points_u, points_vac, color="tab:orange", label="Steady-window measurements"
    )
    ax.set_xlabel("Throttle command u")
    ax.set_ylabel("Vacuum thrust (N)")
    ax.set_title(f"{model.name}: vacuum thrust map")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / f"{engine_key}_thrust_vs_throttle.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(u, mdot, color="tab:blue", label="Mass flow (kg/s)")
    ax.set_xlabel("Throttle command u")
    ax.set_ylabel("Mass flow rate (kg/s)", color="tab:blue")
    ax.tick_params(axis="y", colors="tab:blue")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(u, isp, color="tab:red", label="Isp vacuum (s)")
    ax2.set_ylabel("Vacuum Isp (s)", color="tab:red")
    ax2.tick_params(axis="y", colors="tab:red")
    ax.scatter(points_u, points_mdot, color="tab:blue")
    ax2.scatter(points_u, points_isp, color="tab:red")
    ax.set_title(f"{model.name}: mass flow and Isp maps")
    fig.tight_layout()
    fig.savefig(plots_dir / f"{engine_key}_mdot_isp_vs_throttle.png", dpi=140)
    plt.close(fig)

    data, _ = _read_hotfire_csv(csv_path)
    time = data["time_s"]
    measured = data["thrust_N"]
    predicted = np.array(
        [
            model.thrust(throttle, ambient) if on else 0.0
            for on, throttle, ambient in zip(
                data["command_on"],
                data["throttle_cmd"],
                data.get(
                    "ambient_pressure_Pa",
                    np.full_like(time, pressure),
                ),
            )
        ]
    )
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(time, measured, label="Measured thrust (synthetic sweep)", lw=1.0)
    ax.plot(time, predicted, "--", label="Fitted map at command", lw=1.2)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Net thrust (N)")
    ax.set_title(f"{model.name}: measured vs fitted sweep trace")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(plots_dir / f"{engine_key}_measured_vs_fitted_trace.png", dpi=140)
    plt.close(fig)


def _render_markdown(report, status_note, threshold):
    lines = [
        f"# Engine model fit report — {report['engine']}",
        "",
        f"- Output map: `{report['output_map']}`",
        f"- Source CSV: `{report['source_csv']}`",
        f"- Source SHA-256: `{report['source_sha256']}`",
        f"- Exit area: {report['exit_area_m2']} m²",
        f"- Reference pressure: {report['reference_pressure_Pa']} Pa",
        f"- Throttle range: [{report['min_throttle']}, {report['max_throttle']}]",
        f"- Ignition delay: {report['ignition_delay_s']} s",
        f"- Shutdown delay: {report['shutdown_delay_s']} s",
        f"- Steady-window fraction: {report['steady_fraction']}",
        f"- Residual RMS pass threshold: {threshold * 100:.2f}% of reading",
        f"- Fit status: {'PASS' if report['fit_passed'] else 'FAIL'}",
        "",
    ]
    if status_note:
        lines.extend([f"> **Provenance:** {status_note}", ""])
    lines.extend(
        [
            "## Steady-state points and residuals",
            "",
            "| Throttle | Dwells | Samples | Measured net thrust (N) | Fitted net thrust (N) | RMS residual (N) | RMS residual (%) | mdot (kg/s) | mdot source | Isp vacuum (s) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for point in report["points"]:
        sources = ", ".join(point["mdot_source"])
        lines.append(
            f"| {point['throttle']:.3f} | {point['dwells']} | {point['samples']} | "
            f"{point['measured_thrust_ambient_N']:.3f} | "
            f"{point['fitted_thrust_ambient_N']:.3f} | "
            f"{point['residual_rms_N']:.4f} | "
            f"{point['residual_rms_relative'] * 100:.3f} | "
            f"{point['mass_flow_rate_kg_s']:.6f} | {sources} | "
            f"{point['isp_vacuum_s']:.2f} |"
        )
    lines.extend(
        [
            "",
            f"Maximum point RMS residual: "
            f"{report['max_residual_rms_relative'] * 100:.3f}% "
            f"({report['max_residual_rms_N']:.4f} N).",
            "",
            "## Interpolation and bounds",
            "",
            "Piecewise-linear interpolation between fitted throttle points.",
            "Requests outside the allowed throttle range raise `ValueError`; no",
            "silent extrapolation is performed. Ambient correction is",
            "`F = max(F_vac(u) - p_amb * A_e, 0)`.",
            "",
        ]
    )
    if report.get("ignored_segments"):
        lines.append("## Ignored dwells")
        lines.append("")
        for segment in report["ignored_segments"]:
            lines.append(
                f"- {segment['start_time_s']:.2f}–{segment['end_time_s']:.2f} s "
                f"at throttle {segment['throttle']:.3f}: {segment['reason']}"
            )
        lines.append("")
    lines.extend(
        [
            "## Plots",
            "",
            f"- `{report['plots']['thrust_vs_throttle']}`",
            f"- `{report['plots']['mdot_isp_vs_throttle']}`",
            f"- `{report['plots']['measured_vs_fitted_trace']}`",
            "",
        ]
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--name", default="Engine")
    parser.add_argument("--exit-area", type=float, required=True)
    parser.add_argument("--min-throttle", type=float, default=0.2)
    parser.add_argument("--max-throttle", type=float, default=1.0)
    parser.add_argument("--ignition-delay", type=float, default=0.0)
    parser.add_argument("--shutdown-delay", type=float, default=0.0)
    parser.add_argument("--reference-pressure", type=float, default=None)
    parser.add_argument("--isp-vacuum", default=None)
    parser.add_argument("--steady-fraction", type=float, default=0.5)
    parser.add_argument("--steady-window", type=float, default=None)
    parser.add_argument("--min-window-samples", type=int, default=3)
    parser.add_argument("--report-json", default=None)
    parser.add_argument("--report-md", default=None)
    parser.add_argument("--plots-dir", default=None)
    parser.add_argument("--residual-threshold", type=float, default=0.03)
    parser.add_argument("--provenance", default=None)
    parser.add_argument("--synthetic-placeholder", action="store_true")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    output_path = Path(args.output)
    isp_vacuum = _parse_isp_vacuum(args.isp_vacuum)
    model, fit_report = fit_engine_model_from_csv(
        csv_path,
        exit_area=args.exit_area,
        min_throttle=args.min_throttle,
        max_throttle=args.max_throttle,
        ignition_delay_s=args.ignition_delay,
        shutdown_delay_s=args.shutdown_delay,
        reference_pressure=args.reference_pressure,
        isp_vacuum=isp_vacuum,
        steady_fraction=args.steady_fraction,
        steady_window_s=args.steady_window,
        min_window_samples=args.min_window_samples,
        name=args.name,
    )
    pressure = float(fit_report["reference_pressure_Pa"])
    dwells, _ = _steady_samples(
        csv_path,
        args.steady_fraction,
        args.steady_window,
        args.min_window_samples,
    )
    points = _residual_summary(dwells, model, pressure, fit_report["points"])
    residual_rels = [
        point["residual_rms_relative"]
        for point in points
        if np.isfinite(point["residual_rms_relative"])
    ]
    max_rel = max(residual_rels) if residual_rels else float("nan")
    index_max = int(np.argmax(residual_rels)) if residual_rels else 0
    max_rms = points[index_max]["residual_rms_N"] if points else float("nan")
    fit_passed = bool(np.isfinite(max_rel) and max_rel <= args.residual_threshold)

    status_note = args.provenance
    if args.synthetic_placeholder:
        status_note = (
            "SYNTHETIC PLACEHOLDER DATA — not real hot-fire measurements. "
            + (status_note or "")
        ).strip()
    model.metadata.update(
        {
            "data_status": (
                "synthetic_placeholder"
                if args.synthetic_placeholder
                else "supplied_csv"
            ),
            "provenance": status_note or f"Fitted from {csv_path}",
            "residual_threshold": args.residual_threshold,
        }
    )
    model.to_json(output_path)

    engine_key = output_path.stem.replace("_map", "")
    plots_paths = {}
    if args.plots_dir:
        plots_dir = Path(args.plots_dir)
        _plot_results(model, points, csv_path, pressure, plots_dir, engine_key)
        plots_paths = {
            "thrust_vs_throttle": str(
                (plots_dir / f"{engine_key}_thrust_vs_throttle.png").relative_to(ROOT)
                if (plots_dir / f"{engine_key}_thrust_vs_throttle.png").is_relative_to(
                    ROOT
                )
                else plots_dir / f"{engine_key}_thrust_vs_throttle.png"
            ),
            "mdot_isp_vs_throttle": str(
                (plots_dir / f"{engine_key}_mdot_isp_vs_throttle.png").relative_to(ROOT)
                if (
                    plots_dir / f"{engine_key}_mdot_isp_vs_throttle.png"
                ).is_relative_to(ROOT)
                else plots_dir / f"{engine_key}_mdot_isp_vs_throttle.png"
            ),
            "measured_vs_fitted_trace": str(
                (plots_dir / f"{engine_key}_measured_vs_fitted_trace.png").relative_to(
                    ROOT
                )
                if (
                    plots_dir / f"{engine_key}_measured_vs_fitted_trace.png"
                ).is_relative_to(ROOT)
                else plots_dir / f"{engine_key}_measured_vs_fitted_trace.png"
            ),
        }

    report_payload = dict(fit_report)
    report_payload.update(
        {
            "output_map": str(output_path),
            "map_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
            "provenance": status_note,
            "synthetic_placeholder": bool(args.synthetic_placeholder),
            "residual_threshold": args.residual_threshold,
            "max_residual_rms_N": max_rms,
            "max_residual_rms_relative": max_rel,
            "fit_passed": fit_passed,
            "points": points,
            "plots": plots_paths,
        }
    )
    report_payload.pop("map", None)
    if args.report_json:
        report_path = Path(args.report_json)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with open(report_path, "w", encoding="utf-8") as file:
            json.dump(report_payload, file, indent=2)
            file.write("\n")
    if args.report_md:
        report_path = Path(args.report_md)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            _render_markdown(report_payload, status_note, args.residual_threshold),
            encoding="utf-8",
        )
    print(
        f"Wrote {output_path}; max steady residual "
        f"{max_rel * 100:.3f}% -> {'PASS' if fit_passed else 'FAIL'}"
    )
    if not fit_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
