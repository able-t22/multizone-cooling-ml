import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_closed_loop_evaluation import run_closed_loop_evaluation  # noqa: E402


def test_closed_loop_evaluation_records_normal_and_n_minus_one_scenarios(tmp_path):
    result = run_closed_loop_evaluation(
        seeds=[9],
        training_runs=12,
        training_steps=25,
        simulation_steps=25,
        temperature_limit=45.0,
        horizon=2,
        output_dir=tmp_path,
    )

    path = tmp_path / "closed_loop_metrics.json"
    assert path.exists()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["experiment"]["simulator_only"] is True
    assert "workload applied during the next transition" in saved["experiment"]["feature_alignment"]
    assert saved["experiment"]["code_revision"]
    assert saved["experiment"]["python_version"]
    assert saved["experiment"]["simulator_config"]["sensor_noise_std"] == 0.12
    assert saved["experiment"]["model_config"]["online_rls_forgetting_factor"] == 0.995
    assert set(saved["scenario_summary"]) == {
        "normal", "fan_1_failed", "fan_2_failed", "fan_3_failed"
    }
    for scenario in saved["scenario_summary"].values():
        assert set(scenario) == {"fixed", "mpc", "mpc_online_rls"}
        assert scenario["fixed"]["runs"] == 1
        assert scenario["mpc"]["runs"] == 1
        assert scenario["mpc_online_rls"]["runs"] == 1
        assert "change_vs_fixed" in scenario["mpc"]
        assert "change_vs_fixed" in scenario["mpc_online_rls"]
        assert "mean_fault_detection_step" in scenario["mpc"]
        assert "mean_fault_detection_step" in scenario["mpc_online_rls"]
        assert scenario["mpc_online_rls"]["mean_accepted_updates"] >= 0
    assert len(result["per_run_results"]) == 12
    for row in result["per_run_results"]:
        if row["policy"] == "mpc_online_rls":
            adaptation = row["online_adaptation"]
            assert adaptation["attempted_updates"] == 24
            assert adaptation["rolling_residual_samples"] == 24
            assert adaptation["adaptive_uncertainty_active"] is True
            assert (
                adaptation["accepted_updates"] + adaptation["rejected_updates"]
                == adaptation["attempted_updates"]
            )
            assert adaptation["guard_is_thermal_safety_proof"] is False
    split = saved["experiment"]["runwise_split"]
    assert split["partitions_disjoint"] is True
    assert not set(split["training_run_ids"]) & set(split["uncertainty_calibration_run_ids"])
    assert not set(split["training_run_ids"]) & set(split["online_update_validation_run_ids"])
    assert not set(split["uncertainty_calibration_run_ids"]) & set(split["online_update_validation_run_ids"])
    assert all(
        "emergency_max_cooling_steps" in row
        for row in result["per_run_results"] if row["policy"] in ("mpc", "mpc_online_rls")
    )
    assert any(
        "held constant over the MPC horizon" in item
        for item in result["limitations"]
    )



def test_mpc_rollout_uses_sensor_temperature_not_hidden_plant_temperature():
    import numpy as np
    from sklearn.preprocessing import StandardScaler

    from run_closed_loop_evaluation import _rollout_model
    from thermal_sim import ThermalSimulator

    class ZeroDeltaModel:
        def predict(self, features):
            return np.zeros((len(features), 3), dtype=float)

    first = ThermalSimulator(seed=404)
    second = ThermalSimulator(seed=404)
    second.temp = second.temp + 12.0
    scaler = StandardScaler().fit(np.zeros((2, 13)))
    observed = np.array([29.0, 30.0, 31.0])
    common = {
        "scaler": scaler,
        "model": ZeroDeltaModel(),
        "heat": np.array([0.5, 0.6, 0.7]),
        "faulted_fans": np.array([False, False, False]),
        "observed_temperature": observed,
        "horizon": 3,
    }

    first_prediction = _rollout_model(
        np.full((3, 3), 50.0), simulator=first, **common
    )
    second_prediction = _rollout_model(
        np.full((3, 3), 50.0), simulator=second, **common
    )

    np.testing.assert_array_equal(first_prediction, second_prediction)
