import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_control_report import render_control_report  # noqa: E402


def test_control_report_includes_scenario_comparisons_and_limitations():
    metrics = {
        "experiment": {
            "seeds": [1, 2],
            "training_runs_per_seed": 20,
            "training_steps_per_run": 100,
            "simulation_steps": 50,
            "horizon": 4,
            "temperature_limit_degC": 45.0,
            "simulator_config": {"sensor_noise_std": 0.12},
        },
        "scenario_summary": {
            "normal": {
                "fixed": {
                    "mean_maximum_temperature_degC": 42.0,
                    "mean_temperature_violation_steps": 0.0,
                    "mean_fan_energy_proxy": 100.0,
                    "mean_fallback_steps": 0.0,
                    "mean_fault_detection_step": None,
                },
                "mpc_online_rls": {
                    "mean_maximum_temperature_degC": 39.5,
                    "mean_temperature_violation_steps": 0.0,
                    "mean_fan_energy_proxy": 88.0,
                    "mean_fallback_steps": 1.0,
                    "mean_fault_detection_step": 3.0,
                    "mean_accepted_updates": 12.0,
                    "mean_rejected_updates": 3.0,
                    "change_vs_fixed": {
                        "maximum_temperature_degC": -2.5,
                        "temperature_violation_steps": 0.0,
                        "fan_energy_proxy": -12.0,
                    },
                },
                "mpc": {
                    "mean_maximum_temperature_degC": 40.0,
                    "mean_temperature_violation_steps": 0.0,
                    "mean_fan_energy_proxy": 90.0,
                    "mean_fallback_steps": 2.0,
                    "mean_fault_detection_step": 3.0,
                    "change_vs_fixed": {
                        "maximum_temperature_degC": -2.0,
                        "temperature_violation_steps": 0.0,
                        "fan_energy_proxy": -10.0,
                    },
                },
            }
        },
        "limitations": ["Synthetic simulator only."],
    }
    report = render_control_report(metrics)
    assert "normal" in report
    assert "Controller change versus fixed policy" in report
    assert "mpc_online_rls" in report
    assert "12.00" in report
    assert "Fault detection step" in report
    assert "3.00" in report
    assert "-2.000" in report
    assert "Synthetic simulator only." in report
    assert "Sensor-noise standard deviation: 0.12 °C" in report


def test_control_report_rejects_missing_scenario_results():
    with pytest.raises(ValueError):
        render_control_report({})
