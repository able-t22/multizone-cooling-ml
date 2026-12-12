import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from adaptive_thermal_model import GuardedOnlineThermalModel  # noqa: E402
from online_rls import MultiOutputRLS  # noqa: E402


def _model():
    x = np.linspace(-2.0, 2.0, 80).reshape(-1, 1)
    y = np.column_stack((2.0 * x[:, 0], -0.5 * x[:, 0]))
    scaler = StandardScaler().fit(x)
    xs = scaler.transform(x)
    estimator = MultiOutputRLS(1, 2, forgetting_factor=0.995, delta=100.0)
    estimator.fit(xs, y)
    return x, y, scaler, estimator


def test_guarded_online_model_rejects_validation_degrading_update():
    x, y, scaler, estimator = _model()
    validation_x = scaler.transform(x[:20])
    validation_y = y[:20]
    adapter = GuardedOnlineThermalModel(
        estimator, scaler, validation_x, validation_y,
        max_relative_degradation=0.0, absolute_tolerance=0.0,
    )
    before = estimator.get_state()
    result = adapter.observe([1.5], [1000.0, -1000.0])

    assert not result.accepted
    assert result.reason == "validator_rejected"
    assert estimator.samples_seen == before.samples_seen
    np.testing.assert_array_equal(
        estimator.get_state().coefficients, before.coefficients
    )


def test_guarded_online_model_accepts_consistent_observation_and_reports_counts():
    x, y, scaler, estimator = _model()
    adapter = GuardedOnlineThermalModel(
        estimator, scaler, scaler.transform(x[:20]), y[:20],
        max_relative_degradation=0.05,
    )
    result = adapter.observe([0.25], [0.5, -0.125])

    assert result.accepted
    summary = adapter.summary()
    assert summary["attempted_updates"] == 1
    assert summary["accepted_updates"] == 1
    assert summary["rejected_updates"] == 0
    assert summary["guard_is_thermal_safety_proof"] is False
