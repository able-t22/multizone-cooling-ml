import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_probe_safety_evaluation import (  # noqa: E402
    _eligible_probe_order,
    _probe_sequences,
    run_probe_safety_evaluation,
)


def test_probe_sequences_change_only_one_fan_at_a_time():
    base = np.array([50.0, 60.0, 70.0])
    sequences = _probe_sequences(base, 3, probe_increment=10.0)

    assert sequences.shape == (4, 3, 3)
    np.testing.assert_array_equal(sequences[0], np.tile(base, (3, 1)))
    for index in range(3):
        expected = base.copy()
        expected[index] += 10.0
        np.testing.assert_array_equal(
            sequences[index + 1], np.tile(expected, (3, 1))
        )


def test_probe_safety_experiment_records_normal_and_n_minus_one_scenarios(tmp_path):
    result = run_probe_safety_evaluation(
        seeds=[13],
        training_runs=12,
        training_steps=25,
        simulation_steps=10,
        horizon=2,
        temperature_limit=45.0,
        engineering_margin=1.0,
        output_dir=tmp_path,
    )

    metrics_path = tmp_path / "probe_safety_metrics.json"
    trace_path = tmp_path / "probe_safety_trace.csv"
    assert metrics_path.exists()
    assert trace_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["experiment"]["simulator_only"] is True
    assert saved["experiment"]["simulator_config"]["sensor_noise_std"] == 0.12
    assert saved["experiment"]["python_version"]
    partitions = saved["experiment"]["runwise_partitions_by_seed"]["13"]
    assert not set(partitions["training_run_ids"]) & set(partitions["uncertainty_calibration_run_ids"])
    assert not set(partitions["training_run_ids"]) & set(partitions["online_update_validation_run_ids"])
    assert not set(partitions["uncertainty_calibration_run_ids"]) & set(partitions["online_update_validation_run_ids"])
    assert set(saved["scenario_summary"]) == {
        "normal", "fan_1_failed", "fan_2_failed", "fan_3_failed"
    }
    assert len(result["per_run_results"]) == 4
    assert len(__import__("pandas").read_csv(trace_path)) == 40
    assert all("trace" not in row for row in result["per_run_results"])



def test_probe_order_skips_tachometer_faulted_fans_and_rotates_healthy_fans():
    faulted = np.array([True, False, False])
    assert _eligible_probe_order(faulted, 0) == [2, 3, 0]
    assert _eligible_probe_order(faulted, 1) == [3, 2, 0]
    assert _eligible_probe_order(np.array([True, True, True]), 0) == [0]



def test_probe_safety_never_commands_a_tachometer_confirmed_failed_fan():
    from run_probe_safety_evaluation import _run_probe_scenario
    from thermal_sim import SimConfig, ThermalSimulator
    from sklearn.preprocessing import StandardScaler
    from run_closed_loop_evaluation import _fit_dynamics, _training_data

    train, calibration, validation = _training_data(12, 25, 29)
    scaler, model, quantiles, _ = _fit_dynamics(train, calibration, validation)
    result = _run_probe_scenario(
        seed=1029,
        failed_fan=0,
        steps=15,
        horizon=2,
        scaler=scaler,
        model=model,
        uncertainty_quantiles=quantiles,
        temperature_limit=45.0,
        engineering_margin=1.0,
        minimum_headroom=0.0,
        probe_increment=10.0,
    )

    assert result["fault_detection_step"] is not None
    detected_rows = [
        row for row in result["trace"]
        if row["step"] >= result["fault_detection_step"]
    ]
    assert detected_rows
    assert all(row["tachometer_confirmed_faults"][0] for row in detected_rows)
    assert all(row["fan_1_pwm"] == 0.0 for row in detected_rows)
