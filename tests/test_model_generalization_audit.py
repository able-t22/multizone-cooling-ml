from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from run_model_generalization_audit import (
    add_causal_temperature_filter,
    grouped_holdout,
)


def _tiny_frame():
    rows = []
    for run_id, offset in (("run-A", 0.0), ("run-B", 100.0)):
        for step in range(10):
            row = {
                "group_key": run_id,
                "run_id": run_id,
                "timestamp": step,
                "ambient_temperature": 25.0,
                "fault_status": 0,
                "experiment_seed": 1,
            }
            for zone in range(1, 4):
                row[f"temperature_zone_{zone}"] = offset + step + zone
                row[f"fan_{zone}_rpm"] = 1000.0 + step
                row[f"fan_{zone}_rpm_lag1"] = 990.0 + step
                row[f"workload_zone_{zone}"] = 0.5
                row[f"target_delta_temperature_zone_{zone}"] = 1.0
            rows.append(row)
    return pd.DataFrame(rows)


def test_temperature_filter_is_causal_and_does_not_cross_run_boundaries():
    filtered = add_causal_temperature_filter(_tiny_frame(), window=7)
    assert len(filtered) == 6  # 3 retained transitions from each 10-step run
    first = filtered[filtered.group_key == "run-A"].iloc[0]
    second = filtered[filtered.group_key == "run-B"].iloc[0]
    assert first.temperature_zone_1 == np.mean([1, 2, 3, 4, 5, 6, 7])
    assert second.temperature_zone_1 == np.mean([101, 102, 103, 104, 105, 106, 107])
    # The label is the next filtered value minus the current filtered value.
    assert np.isclose(first.target_delta_temperature_zone_1, 1.0)


def test_group_holdout_has_zero_run_overlap():
    frame = _tiny_frame()
    train, test, info = grouped_holdout(frame, test_size=0.5, random_state=7)
    assert set(train.group_key).isdisjoint(set(test.group_key))
    assert info["group_overlap_count"] == 0
    assert info["training_group_count"] + info["test_group_count"] == 2
