import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_probe_safety_report import render_probe_report  # noqa: E402


def test_probe_report_renders_scenario_metrics_and_limitations():
    metrics = {
        "experiment": {
            "name": "uncertainty_aware_single_fan_probe_safety",
            "seeds": [1, 2],
            "training_runs_per_seed": 20,
            "training_steps_per_run": 100,
            "simulation_steps": 50,
            "horizon": 4,
            "temperature_limit_degC": 45.0,
            "engineering_margin_degC": 1.0,
            "simulator_config": {"sensor_noise_std": 0.12},
        },
        "scenario_summary": {
            "normal": {
                "mean_selected_probes": 10.0,
                "mean_rejected_candidate_count": 5.0,
                "mean_faulted_probe_candidates_skipped": 2.0,
                "mean_unsafe_accepted_probes": 0.0,
                "unsafe_accepted_probe_rate": 0.0,
                "mean_temperature_violation_steps": 0.0,
                "mean_maximum_temperature_degC": 40.0,
                "mean_fan_energy_proxy": 100.0,
            }
        },
        "limitations": ["Synthetic simulator only."],
    }
    report = render_probe_report(metrics)
    assert "normal" in report
    assert "Unsafe accepted probes" in report
    assert "Synthetic simulator only." in report
    assert "Sensor-noise standard deviation: 0.12 °C" in report


def test_probe_report_rejects_unrecognized_metrics():
    with pytest.raises(ValueError):
        render_probe_report({})
