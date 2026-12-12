import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_scenario_generalization import FEATURES, SCENARIOS, TARGETS, build_datasets


def test_builds_disjoint_ordinary_and_held_out_scenario_runs():
    train, test = build_datasets(12, 120, 2026)
    assert set(train["scenario"]) == {"ordinary_train"}
    assert set(test["scenario"]) == set(SCENARIOS)
    assert set(train["run_id"]).isdisjoint(set(test["run_id"]))
    assert set(FEATURES + TARGETS).issubset(train.columns)
    assert set(FEATURES + TARGETS).issubset(test.columns)
    assert np.isfinite(train[FEATURES + TARGETS].to_numpy(float)).all()
    assert np.isfinite(test[FEATURES + TARGETS].to_numpy(float)).all()


def test_rejects_too_few_runs():
    with pytest.raises(ValueError):
        build_datasets(5, 120, 2026)


def test_rejects_short_runs():
    with pytest.raises(ValueError):
        build_datasets(12, 50, 2026)
