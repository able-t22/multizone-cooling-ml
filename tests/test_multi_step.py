from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from multi_step import recursive_forecast  # noqa: E402


class ConstantHeatingModel:
    def predict(self, X):
        row = np.asarray(X, dtype=float)
        if row.ndim == 1:
            row = row.reshape(1, -1)
        # Feature 0 is temperature; feature 1 is known heating input.
        return (row[:, [0]] + row[:, [1]] * 0.5)


def test_recursive_forecast_feeds_predictions_into_next_step():
    model = ConstantHeatingModel()
    initial = np.array([20.0, 0.0])
    future = np.column_stack((np.zeros(4), np.full(4, 2.0)))

    result = recursive_forecast(
        model, initial, future, state_feature_indices=[0]
    )
    np.testing.assert_allclose(result[:, 0], [21.0, 22.0, 23.0, 24.0])


def test_recursive_forecast_preserves_known_future_inputs():
    class RecordingModel:
        def __init__(self):
            self.seen = []

        def predict(self, X):
            row = np.asarray(X, dtype=float).reshape(1, -1)
            self.seen.append(row.copy())
            return row[:, [0]] + row[:, [1]]

    model = RecordingModel()
    future = np.array([[999.0, 1.0], [999.0, 3.0]])
    recursive_forecast(model, [10.0, 0.0], future, state_feature_indices=[0])

    assert model.seen[0][0, 0] == 10.0
    assert model.seen[1][0, 0] == 11.0
    assert model.seen[1][0, 1] == 3.0


@pytest.mark.parametrize(
    "initial,future,indices",
    [
        ([1.0, 2.0], [[1.0]], [0]),
        ([1.0, 2.0], [[1.0, 2.0]], [2]),
        ([1.0, 2.0], [[1.0, 2.0]], [0, 0]),
        ([1.0, np.nan], [[1.0, 2.0]], [0]),
    ],
)
def test_invalid_forecast_inputs_are_rejected(initial, future, indices):
    with pytest.raises(ValueError):
        recursive_forecast(
            ConstantHeatingModel(), initial, future, state_feature_indices=indices
        )
