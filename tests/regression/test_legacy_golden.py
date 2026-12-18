"""Golden legacy regression tests.

These tests compare deterministic legacy-motor flights against fixtures
generated from pristine RocketPy v1.14.0.  Any drift outside numerical noise
indicates that the legacy code path was modified unintentionally.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from tests.fixtures.regression.legacy_regression import build_and_summarize

GOLDEN_PATH = (
    Path(__file__).resolve().parents[1]
    / "fixtures/regression/golden_legacy_v1_14_0.json"
)


def test_legacy_flights_match_v1_14_0_golden():
    """Legacy flights must match the stored v1.14.0 baseline outputs."""
    with open(GOLDEN_PATH, "r", encoding="utf-8") as file:
        golden = json.load(file)
    current = build_and_summarize()

    assert set(golden["flights"]) == set(current)
    for name, expected in golden["flights"].items():
        actual = current[name]
        assert actual["t_final"] == np.float64(expected["t_final"]) or np.isclose(
            actual["t_final"],
            expected["t_final"],
            rtol=1e-12,
            atol=1e-12,
        ), name
        for key, value in expected["scalars"].items():
            np.testing.assert_allclose(
                actual["scalars"][key],
                value,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"{name}: scalar {key} drifted",
            )
        times = np.asarray(expected["sample_times"])
        np.testing.assert_allclose(
            actual["sample_times"],
            times,
            rtol=1e-12,
            atol=1e-12,
            err_msg=f"{name}: sample times drifted",
        )
        for key, value in expected["arrays"].items():
            np.testing.assert_allclose(
                actual["arrays"][key],
                value,
                rtol=1e-12,
                atol=1e-12,
                err_msg=f"{name}: array {key} drifted",
            )
