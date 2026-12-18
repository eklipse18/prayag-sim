"""Generate golden legacy regression fixtures from a pristine RocketPy checkout.

Usage (from the repository root, with the desired RocketPy on PYTHONPATH):

    python tests/fixtures/regression/generate_golden.py \
        --output tests/fixtures/regression/golden_legacy_v1_14_0.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# Append (do not prepend) so an explicit PYTHONPATH checkout can take
# precedence when generating a baseline fixture.
_ROOT = str(Path(__file__).resolve().parents[3])
if _ROOT not in sys.path:
    sys.path.append(_ROOT)

from tests.fixtures.regression.legacy_regression import (  # noqa: E402
    build_and_summarize,
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(Path(__file__).resolve().parent / "golden_legacy_v1_14_0.json"),
    )
    args = parser.parse_args()
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:  # pragma: no cover - provenance only
        commit = "unknown"
    payload = {
        "schema": "prayag.legacy_regression/1",
        "rocketpy_version": "1.14.0",
        "baseline_commit": commit,
        "description": (
            "Outputs generated from pristine RocketPy v1.14.0 for legacy "
            "PointMassMotor, SolidMotor and HybridMotor flights."
        ),
        "flights": build_and_summarize(),
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2)
        file.write("\n")
    print(f"Wrote {output} (baseline commit {commit})")


if __name__ == "__main__":
    main()
