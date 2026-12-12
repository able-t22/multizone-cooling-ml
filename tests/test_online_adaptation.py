import json
import sys

import numpy as np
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
    assert "next-step workload" in saved["experiment"]["feature_alignment"]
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
    # Recreate the deterministic workload schedule used by the generator.
    rng = np.random.default_rng(501 + 100)
    pwm = rng.uniform(35, 65, size=3)
    heat = rng.uniform(0.25, 0.8, size=3)
    applied_workloads = []
    for step in range(steps):
        if step % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, size=3), 20, 95)
        if step % 70 == 0:
            heat = rng.uniform(0.2, 1.2, size=3)
        applied_workloads.append(heat.copy())

    boundary_row = frame.loc[frame["timestamp"] == 69.0].iloc[0]
    np.testing.assert_array_equal(
        boundary_row[WORKLOAD].to_numpy(dtype=float),
        applied_workloads[70],
    )
