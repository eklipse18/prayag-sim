import json

import numpy as np
import pytest

from rocketpy.motors.engine_model import (
    G0,
    EngineModel,
    fit_engine_model_from_csv,
)


def make_engine(**overrides):
    params = dict(
        throttle_points=[0.2, 0.5, 1.0],
        vacuum_thrust=[220.0, 520.0, 1000.0],
        mass_flow_rate=[0.1, 0.22, 0.4],
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.05,
        shutdown_delay_s=0.03,
        reference_pressure=101325.0,
        name="TestEngine",
    )
    params.update(overrides)
    return EngineModel(**params)


def test_engine_maps_interpolate_and_correct_for_ambient_pressure():
    engine = make_engine()
    assert engine.vacuum_thrust(0.5) == pytest.approx(520.0)
    assert engine.vacuum_thrust(0.35) == pytest.approx((220.0 + 520.0) / 2)
    assert engine.mass_flow_rate(0.75) == pytest.approx((0.22 + 0.4) / 2)
    assert engine.isp_vacuum(1.0) == pytest.approx(1000.0 / (G0 * 0.4))
    assert engine.thrust(1.0, 0.0) == pytest.approx(1000.0)
    assert engine.thrust(1.0, 50000.0) == pytest.approx(900.0)
    assert engine.min_vacuum_thrust == pytest.approx(220.0)
    assert engine.max_vacuum_thrust == pytest.approx(1000.0)


def test_engine_rejects_out_of_range_and_negative_ambient_pressure():
    engine = make_engine()
    with pytest.raises(ValueError):
        engine.vacuum_thrust(0.19)
    with pytest.raises(ValueError):
        engine.mass_flow_rate(1.01)
    with pytest.raises(ValueError):
        engine.thrust(0.5, -1.0)


def test_engine_thrust_clamps_at_zero_for_high_ambient_pressure():
    engine = make_engine(
        throttle_points=[0.2, 1.0],
        vacuum_thrust=[20.0, 100.0],
        mass_flow_rate=[0.05, 0.4],
        exit_area=1.0,
    )
    assert engine.thrust(0.2, 101325.0) == 0.0


def test_engine_validation_errors():
    with pytest.raises(ValueError):
        make_engine(throttle_points=[0.2, 0.2, 1.0])
    with pytest.raises(ValueError):
        make_engine(mass_flow_rate=[0.1, 0.0, 0.4])
    with pytest.raises(ValueError):
        make_engine(min_throttle=0.1)
    with pytest.raises(ValueError):
        make_engine(ignition_delay_s=-0.1)
    with pytest.raises(ValueError):
        make_engine(vacuum_thrust=[220.0, 520.0])


def test_engine_json_round_trip(tmp_path):
    engine = make_engine(metadata={"source": "unit-test"})
    path = tmp_path / "engine.json"
    engine.to_json(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["schema"] == "prayag.engine_model/1"
    loaded = EngineModel.from_json(path)
    assert loaded.name == engine.name
    assert np.allclose(loaded.throttle_points, engine.throttle_points)
    assert np.allclose(loaded.vacuum_thrust_values, engine.vacuum_thrust_values)
    assert np.allclose(loaded.mass_flow_values, engine.mass_flow_values)
    assert loaded.exit_area == engine.exit_area
    assert loaded.metadata == {"source": "unit-test"}


def _write_hotfire_csv(path, include_mdot=True, include_mass=False):
    rows = ["time_s,command_on,throttle_cmd,thrust_N,ambient_pressure_Pa"]
    if include_mdot:
        rows[0] += ",mdot_kg_s"
    if include_mass:
        rows[0] += ",propellant_mass_kg"
    area = 0.002
    p_test = 100000.0
    # Each dwell: 1.0 s ramp/transient followed by 1.0 s steady plateau.
    dwells = [
        (0.2, 220.0, 0.10, 0.0),
        (0.5, 520.0, 0.22, 100.0),
        (1.0, 1000.0, 0.40, 200.0),
    ]
    t = 0.0
    mass = 100.0
    for throttle, thrust_vac, mdot, gap in dwells:
        # off gap
        for _ in range(int(gap / 0.05)):
            rows.append(f"{t:.3f},0,0,0,{p_test}")
            if include_mdot:
                rows[-1] += ",0"
            if include_mass:
                rows[-1] += f",{mass:.6f}"
            t += 0.05
        thrust_amb = thrust_vac - p_test * area
        for idx in range(40):  # 2 s at 20 Hz
            if idx < 20:
                frac = 0.5 + 0.5 * idx / 20
            else:
                frac = 1.0
            value = thrust_amb * frac
            row = f"{t:.3f},1,{throttle},{value},{p_test}"
            if include_mdot:
                row += f",{mdot * frac}"
            if include_mass:
                if idx > 0:
                    mass -= mdot * 0.05
                row += f",{mass:.6f}"
            rows.append(row)
            t += 0.05
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def test_fit_engine_from_hotfire_measured_mdot(tmp_path):
    csv_path = tmp_path / "sweep.csv"
    _write_hotfire_csv(csv_path)
    model, report = EngineModel.from_hotfire(
        csv_path,
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        ignition_delay_s=0.1,
        shutdown_delay_s=0.04,
        steady_window_s=0.8,
        min_window_samples=5,
        name="Fitted",
    )
    assert np.allclose(model.throttle_points, [0.2, 0.5, 1.0])
    assert np.allclose(model.vacuum_thrust_values, [220.0, 520.0, 1000.0], rtol=1e-3)
    assert np.allclose(model.mass_flow_values, [0.1, 0.22, 0.4], rtol=1e-3)
    assert len(report["points"]) == 3
    assert all(p["mdot_source"] == ["measured"] for p in report["points"])
    assert report["source_sha256"]
    assert model.metadata["source_files"][0]["sha256"] == report["source_sha256"]


def test_fit_engine_from_hotfire_tank_slope(tmp_path):
    csv_path = tmp_path / "sweep_mass.csv"
    _write_hotfire_csv(csv_path, include_mdot=False, include_mass=True)
    model, report = EngineModel.from_hotfire(
        csv_path,
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        steady_window_s=0.8,
        min_window_samples=5,
    )
    assert np.allclose(model.mass_flow_values, [0.1, 0.22, 0.4], rtol=2e-2)
    assert report["points"][0]["mdot_source"] == ["measured_from_tank_slope"]


def test_fit_engine_from_hotfire_estimated_isp(tmp_path):
    csv_path = tmp_path / "sweep_no_flow.csv"
    _write_hotfire_csv(csv_path, include_mdot=False)
    with pytest.raises(ValueError):
        fit_engine_model_from_csv(
            csv_path,
            exit_area=0.002,
            min_throttle=0.2,
            max_throttle=1.0,
            steady_window_s=0.8,
        )
    model, report = EngineModel.from_hotfire(
        csv_path,
        exit_area=0.002,
        min_throttle=0.2,
        max_throttle=1.0,
        steady_window_s=0.8,
        isp_vacuum=lambda throttle: 250.0,
    )
    expected = np.asarray(model.vacuum_thrust_values) / (G0 * 250.0)
    assert np.allclose(model.mass_flow_values, expected)
    assert all(p["mdot_source"] == ["estimated_from_isp"] for p in report["points"])


def test_fit_engine_requires_ambient_pressure(tmp_path):
    csv_path = tmp_path / "no_pressure.csv"
    csv_path.write_text(
        "time_s,command_on,throttle_cmd,thrust_N,mdot_kg_s\n"
        "0,1,0.5,500,0.2\n0.1,1,0.5,500,0.2\n0.2,1,0.5,500,0.2\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="ambient pressure"):
        EngineModel.from_hotfire(
            csv_path,
            exit_area=0.001,
            min_throttle=0.2,
            max_throttle=1.0,
        )
