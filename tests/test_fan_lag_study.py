from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd
import pytest

from run_fan_lag_study import CONFIGURATIONS, MAX_LAG, build_frame, run_study


def test_lag_study_uses_common_aligned_rows_and_lag_features():
    frame = build_frame(runs=12, steps=30, seed=701)
    assert set(frame.groupby("run_id").size()) == {30 - MAX_LAG - 1}
    for lag in (0, 1, 2, 4, 8):
        assert all(f"fan_{fan}_rpm_history_{lag}" in frame for fan in range(1, 4))


def test_lag_configurations_are_predeclared_and_include_no_fan_baseline():
    assert list(CONFIGURATIONS)[0] == "no_fan"
    assert CONFIGURATIONS["fan_lag_1"] == [1]
    assert CONFIGURATIONS["fan_current_plus_lags_1_2_4_8"] == [0, 1, 2, 4, 8]


def test_study_rejects_duplicate_or_single_seed(tmp_path):
    with pytest.raises(ValueError):
        run_study(seeds=[1], runs=12, steps=30, output_dir=tmp_path / "one")
    with pytest.raises(ValueError):
        run_study(seeds=[1, 1], runs=12, steps=30, output_dir=tmp_path / "dup")


def test_smoke_study_emits_metrics_and_report(tmp_path):
    result = run_study(seeds=[701, 702], runs=12, steps=30, output_dir=tmp_path)
    assert result["experiment"]["simulator_only"] is True
    assert set(result["summary"]) == set(CONFIGURATIONS)
    assert (tmp_path / "fan_lag_study.json").is_file()
    assert (tmp_path / "fan_lag_study.md").is_file()
    for seed in result["seed_results"]:
        assert not set(seed["train_run_ids"]) & set(seed["test_run_ids"])
