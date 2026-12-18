"""Integration checks for the placeholder engine/vehicle configurations."""

from pathlib import Path

import pytest

from rocketpy import (
    EngineModel,
    Rocket,
    ThrottleableMotor,
    check_throttle_feasibility,
    feasibility_from_vehicle_config,
    load_vehicle_config,
)

ROOT = Path(__file__).resolve().parents[3]
VEHICLE_CONFIGS = (
    ROOT / "data/vehicles/vehicle_250N_validated.json",
    ROOT / "data/vehicles/vehicle_300N_hop_100m.json",
    ROOT / "data/vehicles/vehicle_2500N_sounding_40km.json",
)


@pytest.mark.parametrize(
    "config_path,engine_config_name",
    (
        (VEHICLE_CONFIGS[0], "engine_250N_validated_map.json"),
        (VEHICLE_CONFIGS[1], "engine_300N_throttleable_map.json"),
        (VEHICLE_CONFIGS[2], "engine_2500N_prayag_map.json"),
    ),
)
def test_vehicle_configs_build_motor_and_report_feasibility(
    config_path, engine_config_name
):
    config = load_vehicle_config(config_path)
    assert config["engine_config_path"].endswith(engine_config_name)
    assert isinstance(config["engine"], EngineModel)
    motor = ThrottleableMotor(engine=config["engine"], **config["motor"])
    rocket = Rocket(**config["rocket"])
    rocket.add_motor(motor, position=config["motor_position"])
    assert motor.usable_propellant == pytest.approx(
        config["motor"]["propellant_initial_mass"]
        - config["motor"]["propellant_residual_mass"]
    )
    result = feasibility_from_vehicle_config(config_path)
    expected = check_throttle_feasibility(config["engine"], config["landing_mass_kg"])
    assert all(result[key] == value for key, value in expected.items())
    assert result["vehicle"] == config["name"]
    assert result["feasible"] is True
    assert result["min_throttle_thrust_N"] <= result["weight_N"]
    assert result["max_throttle_thrust_N"] >= result["weight_N"]


def test_2500n_20_percent_floor_flags_light_landing_mass():
    path = ROOT / "data/vehicles/vehicle_2500N_sounding_40km.json"
    config = load_vehicle_config(path)
    result = check_throttle_feasibility(config["engine"], 25.0)
    assert result["feasible"] is False
    assert result["can_support_weight"] is True
    assert result["can_throttle_below_weight"] is False
    assert result["min_throttle_thrust_N"] > result["weight_N"]
    assert "minimum throttle" in result["message"]


def test_fitted_placeholder_maps_are_committed_and_load():
    fitted_dir = ROOT / "data/hotfire/fitted"
    for engine_key in (
        "engine_250N_validated",
        "engine_300N_throttleable",
        "engine_2500N_prayag",
    ):
        model = EngineModel.from_json(fitted_dir / f"{engine_key}_map.json")
        assert model.metadata["data_status"] == "synthetic_placeholder"
        assert model.min_throttle == pytest.approx(0.2)
        assert model.max_throttle == pytest.approx(1.0)
        report = (fitted_dir / f"{engine_key}_fit_report.md").read_text(
            encoding="utf-8"
        )
        assert "Fit status: PASS" in report
        validation = (fitted_dir / f"{engine_key}_validation.md").read_text(
            encoding="utf-8"
        )
        assert "Validation status: PASS" in validation
