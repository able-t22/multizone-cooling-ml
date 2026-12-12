import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_exogenous_forecast_sensitivity import make_future_inputs


def test_oracle_preserves_observed_future_inputs():
    initial = np.arange(12, dtype=float)
    future = np.vstack([initial + 1, initial + 2])
    result = make_future_inputs(initial, future, mode="oracle_all",
                                workload_indices=np.asarray([6, 7, 8]))
    np.testing.assert_array_equal(result, future)


def test_hold_workload_only_holds_workload_and_preserves_other_future_inputs():
    initial = np.arange(12, dtype=float)
    future = np.vstack([initial + 1, initial + 2])
    result = make_future_inputs(initial, future, mode="hold_workload",
                                workload_indices=np.asarray([6, 7, 8]))
    np.testing.assert_array_equal(result[:, 6:9], np.tile(initial[6:9], (2, 1)))
    np.testing.assert_array_equal(result[:, 3:6], future[:, 3:6])
    np.testing.assert_array_equal(result[:, 9:], future[:, 9:])


def test_hold_all_holds_every_non_temperature_feature():
    initial = np.arange(12, dtype=float)
    future = np.vstack([initial + 1, initial + 2])
    result = make_future_inputs(initial, future, mode="hold_all",
                                workload_indices=np.asarray([6, 7, 8]))
    np.testing.assert_array_equal(result[:, :3], future[:, :3])
    np.testing.assert_array_equal(result[:, 3:], np.tile(initial[3:], (2, 1)))


def test_rejects_invalid_mode_and_feature_indices():
    initial = np.arange(12, dtype=float)
    future = initial.reshape(1, -1)
    with pytest.raises(ValueError):
        make_future_inputs(initial, future, mode="unknown",
                           workload_indices=np.asarray([6, 7, 8]))
    with pytest.raises(ValueError):
        make_future_inputs(initial, future, mode="hold_workload",
                           workload_indices=np.asarray([1, 7, 8]))
