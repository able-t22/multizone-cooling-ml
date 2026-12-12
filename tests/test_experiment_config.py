
import pytest

from src.experiment_config import (
    ExperimentScenario,
    ScenarioManager,
)


def test_default_scenarios():

    manager = ScenarioManager(seed=42)

    scenarios = manager.generate_default_scenarios()

    assert len(scenarios) == 10


def test_scenario_lookup():

    manager = ScenarioManager()

    manager.generate_default_scenarios()

    scenario = manager.get("baseline")

    assert scenario.name == "baseline"


def test_scenario_names():

    manager = ScenarioManager()

    manager.generate_default_scenarios()

    assert "fan_1_stall" in manager.list_scenarios()
    assert "high_thermal_coupling" in manager.list_scenarios()


def test_sim_config_conversion():

    scenario = ExperimentScenario(name="test")

    config = scenario.to_sim_config()

    assert config.thermal_tau == scenario.thermal_tau

    assert config.ambient_temperature == 25.0


def test_invalid_workload():

    with pytest.raises(ValueError):

        ExperimentScenario(
            name="invalid",
            workloads=(1.5, 0.5, 0.5),
        )


def test_invalid_failure_fan():

    with pytest.raises(ValueError):

        ExperimentScenario(
            name="invalid",
            failure_fan=5,
            failure_mode="stall",
            failure_start=100,
        )


def test_invalid_coupling():

    with pytest.raises(ValueError):

        ExperimentScenario(
            name="invalid",
            thermal_coupling=((0.1, 0.2),),
        )


def test_save_and_load(tmp_path):

    manager = ScenarioManager(seed=42)

    manager.generate_default_scenarios()

    filepath = tmp_path / "scenarios.json"

    manager.save(filepath)

    manager2 = ScenarioManager()

    manager2.load(filepath)

    assert manager2.list_scenarios() == manager.list_scenarios()


def test_duplicate_scenario():

    manager = ScenarioManager()

    scenario = ExperimentScenario(name="baseline")

    manager.add(scenario)

    with pytest.raises(ValueError):

        manager.add(scenario)
