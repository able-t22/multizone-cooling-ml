import json
import sys

import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_research_evaluation import (  # noqa: E402
    WORKLOAD,
    build_experiment_frame,
    run_benchmark,
)
from generate_dataset import generate_run  # noqa: E402


def test_runwise_benchmark_writes_reproducible_manifest_and_dataset(tmp_path):
    result = run_benchmark(runs=12, steps=40, seed=123, output_dir=tmp_path)

    metrics_path = tmp_path / "benchmark_metrics.json"
    dataset_path = tmp_path / "benchmark_dataset.csv"
    assert metrics_path.exists()
    assert dataset_path.exists()
    assert (tmp_path / "plots" / "ridge_prediction_parity.png").exists()
    assert (tmp_path / "plots" / "ridge_residual_distribution.png").exists()

    saved = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert saved["experiment"]["simulator_only"] is True
    assert "next-step workload" in saved["experiment"]["feature_alignment"]
    assert saved["experiment"]["split_method"].startswith("independent run IDs")
    assert set(saved["experiment"]["train_run_ids"]).isdisjoint(
        saved["experiment"]["calibration_run_ids"]
    )
    assert set(saved["experiment"]["train_run_ids"]).isdisjoint(
        saved["experiment"]["test_run_ids"]
    )
    assert set(saved["experiment"]["calibration_run_ids"]).isdisjoint(
        saved["experiment"]["test_run_ids"]
    )
    assert "ridge_full" in result["models"]
    assert "rls_full" in result["models"]
    assert "fan_lag_features" in result["ablations"]
    assert result["models"]["ridge_full"]["uncertainty"]["calibration_samples"] > 0
    assert "recursive_horizon_metrics" in result
    assert "1" in result["recursive_horizon_metrics"]["ridge_full"]
    assert "10" in result["recursive_horizon_metrics"]["rls_full"]
    assert "uncertainty" in result["recursive_horizon_metrics"]["ridge_full"]["10"]
    assert result["recursive_horizon_metrics"]["ridge_full"]["10"]["uncertainty"]["calibration_samples"] > 0



def test_workload_features_align_to_the_temperature_transition_being_predicted():
    seed = 321
    steps = 90
    raw = pd.DataFrame(generate_run(0, seed=seed, steps=steps))
    prepared = build_experiment_frame(runs=12, steps=steps, seed=seed)
    prepared_run = prepared[prepared["run_id"] == 0].reset_index(drop=True)

    assert len(prepared_run) == steps - 1
    for column in WORKLOAD:
        expected = raw[column].shift(-1).dropna().to_numpy()
        np.testing.assert_array_equal(prepared_run[column].to_numpy(), expected)
