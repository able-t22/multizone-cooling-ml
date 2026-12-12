import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_joint_robustness import FEATURES, TARGETS, WORKLOADS, build_data


def test_joint_design_has_all_workload_fault_cells_and_disjoint_runs():
    train, test = build_data(12, 2, 120, 2026)
    assert set(train["workload_scenario"]) == {"ordinary"}
    assert set(test["workload_scenario"]) == set(WORKLOADS)
    assert set(train["run_id"]).isdisjoint(set(test["run_id"]))
    assert set(test["failed_fan"]) == {-1, 0, 1, 2}
    assert np.isfinite(train[FEATURES + TARGETS].to_numpy(float)).all()
    assert np.isfinite(test[FEATURES + TARGETS].to_numpy(float)).all()
    assert test.groupby(["workload_scenario", "failed_fan"])["run_id"].nunique().eq(2).all()


def test_rejects_invalid_design_sizes():
    with pytest.raises(ValueError):
        build_data(5, 2, 120, 2026)
    with pytest.raises(ValueError):
        build_data(12, 1, 120, 2026)
    with pytest.raises(ValueError):
        build_data(12, 2, 50, 2026)
