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
        simulation_steps=10,
        temperature_limit=45.0,
        horizon=2,
        output_dir=tmp_path,
    )

    path = tmp_path / "closed_loop_metrics.json"
    assert path.exists()
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["experiment"]["simulator_only"] is True
    assert set(saved["scenario_summary"]) == {
        "normal", "fan_1_failed", "fan_2_failed", "fan_3_failed"
    }
    for scenario in saved["scenario_summary"].values():
        assert set(scenario) == {"fixed", "mpc"}
        assert scenario["fixed"]["runs"] == 1
        assert scenario["mpc"]["runs"] == 1
        assert "change_vs_fixed" in scenario["mpc"]
    assert len(result["per_run_results"]) == 8
    assert all(
        "emergency_max_cooling_steps" in row
        for row in result["per_run_results"] if row["policy"] == "mpc"
    )
    assert any(
        "held constant over the MPC horizon" in item
        for item in result["limitations"]
    )
