import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_online_adaptation import (  # noqa: E402
    _make_shifted_run,
    run_online_adaptation,
)
from run_research_evaluation import WORKLOAD  # noqa: E402


def test_online_adaptation_records_pre_and_post_shift_predictions(tmp_path):
    result = run_online_adaptation(
        runs=12,
        training_steps=25,
        test_steps=30,
        seed=31,
        shift_fraction=0.5,
        fan_effect_scale=0.6,
        output_dir=tmp_path,
    )

    metrics_path = tmp_path / "online_adaptation_metrics.json"
    trace_path = tmp_path / "online_adaptation_trace.csv"
    assert metrics_path.exists()
    assert trace_path.exists()
    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["experiment"]["simulator_only"] is True
    assert saved["experiment"]["prediction_before_update"] is True
    assert set(saved["phase_metrics"]) == {"pre_shift", "post_shift"}
    for phase in saved["phase_metrics"].values():
        assert phase["samples"] > 0
        assert set(phase) >= {"ridge_frozen", "rls_frozen", "rls_online"}
    assert result["artifacts"]["trace_csv"] == str(trace_path)



def test_shifted_run_aligns_workload_to_next_temperature_transition():
    steps = 90
    frame = _make_shifted_run(
        run_id=99,
        seed=501,
        steps=steps,
        shift_fraction=0.5,
        fan_effect_scale=0.6,
    )
    # The generated workload is piecewise constant, with a transition at 70.
    # The prepared sample immediately before that boundary must carry the
    # workload used by the transition at the boundary.
    boundary_row = frame.loc[frame["timestamp"] == 69.0].iloc[0]
    for column in WORKLOAD:
        zone = int(column.rsplit("_", 1)[1])
        assert boundary_row[column] == frame.loc[
            frame["timestamp"] == 70.0, column
        ].iloc[0]
