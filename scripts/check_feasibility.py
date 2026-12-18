"""Report hover-feasibility flags for the placeholder engine/vehicle configs.

The hover check compares sea-level minimum/maximum throttle thrust with the
landing weight ``m g``.  A minimum throttle thrust at or above landing weight
is flagged as infeasible for steady low-thrust descent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rocketpy.motors.feasibility import (  # noqa: E402
    check_throttle_feasibility,
    feasibility_from_vehicle_config,
    load_vehicle_config,
)

VEHICLE_CONFIGS = (
    "data/vehicles/vehicle_250N_validated.json",
    "data/vehicles/vehicle_300N_hop_100m.json",
    "data/vehicles/vehicle_2500N_sounding_40km.json",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default=str(ROOT / "data/hotfire/fitted/feasibility_report.md"),
    )
    parser.add_argument("--report-json", default=None)
    args = parser.parse_args()

    rows = []
    extra_checks = []
    for relative in VEHICLE_CONFIGS:
        path = ROOT / relative
        config = load_vehicle_config(path)
        result = feasibility_from_vehicle_config(path)
        rows.append(result)
        # Demonstrate the T_min >= m g flag for the 2.5 kN engine at hop-scale
        # landing mass in addition to its configured 40 km vehicle landing mass.
        if "2500N" in relative:
            extra = check_throttle_feasibility(config["engine"], 25.0)
            extra["vehicle"] = f"{config['name']} (25 kg landing-mass check)"
            extra["vehicle_config"] = relative
            extra_checks.append(extra)

    lines = [
        "# Hover-feasibility report (placeholder configs)",
        "",
        "> **Provenance:** SYNTHETIC PLACEHOLDER CONFIGURATIONS — engine maps and",
        "> vehicle masses are placeholders, not qualified Prayag hardware data.",
        "",
        "Criterion: feasible steady hover/descent requires",
        "`T_min(20 % floor) <= m_landing g <= T_max` at sea-level ambient pressure.",
        "`T_min >= m g` is explicitly flagged: the vehicle cannot throttle below",
        "its own weight without hoverslam or ballast.",
        "",
        "## Configured vehicles",
        "",
        "| Vehicle | Engine | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible | Flag / message |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for result in rows:
        flag = "OK" if result["feasible"] else "FLAGGED"
        lines.append(
            f"| {result['vehicle']} | {result['engine']} | "
            f"{result['landing_mass_kg']:.2f} | {result['weight_N']:.2f} | "
            f"{result['min_throttle_thrust_N']:.2f} | "
            f"{result['max_throttle_thrust_N']:.2f} | "
            f"{'yes' if result['feasible'] else 'no'} | {flag}: "
            f"{result['message']} |"
        )
    lines.extend(
        [
            "",
            "## 2.5 kN / 20 % floor oversized-engine check",
            "",
            "| Case | Landing mass (kg) | Weight (N) | T_min (N) | T_max (N) | Feasible | Flag / message |",
            "|---|---:|---:|---:|---:|---|---|",
        ]
    )
    for result in extra_checks:
        flag = "OK" if result["feasible"] else "FLAGGED"
        lines.append(
            f"| {result['vehicle']} | {result['landing_mass_kg']:.2f} | "
            f"{result['weight_N']:.2f} | "
            f"{result['min_throttle_thrust_N']:.2f} | "
            f"{result['max_throttle_thrust_N']:.2f} | "
            f"{'yes' if result['feasible'] else 'no'} | {flag}: "
            f"{result['message']} |"
        )
    lines.extend(
        [
            "",
            "Note: 2.5 kN map values and landing masses are synthetic placeholders;",
            "the `T_min >= m g` flag logic is the deliverable checked here.",
            "",
        ]
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines), encoding="utf-8")
    if args.report_json:
        json_path = Path(args.report_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as file:
            json.dump(
                {"configured": rows, "extra_checks": extra_checks},
                file,
                indent=2,
            )
            file.write("\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
