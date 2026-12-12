"""Regression smoke tests for the committed simulator baseline.

These tests intentionally verify invariants rather than physical accuracy.
The simulator is synthetic and must not be treated as a validated plant model.
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_sim import SimConfig, ThermalSimulator  # noqa: E402


def test_same_seed_produces_same_initial_state_and_trajectory():
    first = ThermalSimulator(seed=123)
    second = ThermalSimulator(seed=123)

    np.testing.assert_allclose(first.temp, second.temp)
    assert first.ambient == second.ambient

    for _ in range(20):
        row_a = first.step([40, 50, 60], [0.4, 0.5, 0.6])
        row_b = second.step([40, 50, 60], [0.4, 0.5, 0.6])
        np.testing.assert_allclose(
            [row_a[f"temperature_zone_{i}"] for i in range(1, 4)],
            [row_b[f"temperature_zone_{i}"] for i in range(1, 4)],
        )


def test_step_returns_finite_measurements_and_bounded_rpm():
    sim = ThermalSimulator(seed=7, config=SimConfig(sensor_noise_std=0.0))
    row = sim.step([25, 50, 75], [0.2, 0.5, 1.0])

    expected = [
        "temperature_zone_1", "temperature_zone_2", "temperature_zone_3",
        "fan_1_rpm", "fan_2_rpm", "fan_3_rpm",
        "ambient_temperature", "fan_power",
    ]
    assert all(key in row for key in expected)
    assert np.isfinite([row[key] for key in expected]).all()
    assert all(0.0 <= row[f"fan_{i}_rpm"] <= sim.cfg.max_rpm
               for i in range(1, 4))


def test_pwm_and_heat_inputs_are_clipped_to_supported_ranges():
    sim = ThermalSimulator(seed=9, config=SimConfig(sensor_noise_std=0.0))
    row = sim.step([-100, 50, 200], [-1, 0.5, 3])

    assert row["fan_1_pwm"] == 0.0
    assert row["fan_2_pwm"] == 50.0
    assert row["fan_3_pwm"] == 100.0
    assert row["workload_zone_1"] == 0.0
    assert row["workload_zone_2"] == 0.5
    assert row["workload_zone_3"] == 1.5


def test_failed_fan_spins_down():
    sim = ThermalSimulator(seed=11, config=SimConfig(sensor_noise_std=0.0))
    sim.fault_fan = 1
    sim.fault_status = 1

    for _ in range(30):
        row = sim.step([80, 80, 80], [0.5, 0.5, 0.5])

    assert row["fan_2_rpm"] < row["fan_1_rpm"]
    assert row["fan_2_rpm"] < row["fan_3_rpm"]
    assert row["fault_status"] == 1
    assert row["failed_fan"] == 1



def test_measure_temperatures_is_reproducible_and_does_not_mutate_plant_state():
    first = ThermalSimulator(seed=321)
    second = ThermalSimulator(seed=321)
    state_before = first.temp.copy()

    measured_first = first.measure_temperatures()
    measured_second = second.measure_temperatures()

    np.testing.assert_array_equal(measured_first, measured_second)
    np.testing.assert_array_equal(first.temp, state_before)
    assert measured_first.shape == (first.cfg.n_zones,)



def test_simulator_config_rejects_unsupported_or_invalid_parameters():
    import pytest

    with pytest.raises(ValueError):
        SimConfig(n_zones=4)
    with pytest.raises(ValueError):
        SimConfig(sensor_noise_std=-0.1)
    with pytest.raises(ValueError):
        SimConfig(dt=0.0)
    with pytest.raises(ValueError):
        SimConfig(ambient_min=30.0, ambient_max=20.0)
    with pytest.raises(ValueError):
        SimConfig(rpm_time_constant=0.0)
