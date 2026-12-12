from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from online_rls import MultiOutputRLS  # noqa: E402


def test_multi_output_rls_learns_linear_mapping_with_intercept():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(800, 3))
    weights = np.array([[1.2, -0.4], [0.5, 2.0], [-1.1, 0.7]])
    bias = np.array([0.3, -1.4])
    y = X @ weights + bias

    model = MultiOutputRLS(3, 2, forgetting_factor=1.0, delta=1_000_000.0)
    model.partial_fit(X, y)

    np.testing.assert_allclose(model.coef_.T, weights, atol=1e-6)
    np.testing.assert_allclose(model.intercept_, bias, atol=1e-6)
    np.testing.assert_allclose(model.predict(X[:10]), y[:10], atol=1e-6)
    assert model.samples_seen == len(X)


def test_rls_accepts_single_multi_output_observation():
    model = MultiOutputRLS(2, 2)
    model.partial_fit([1.0, 2.0], [3.0, 4.0])
    assert model.predict([1.0, 2.0]).shape == (1, 2)
    assert np.isfinite(model.get_state().coefficients).all()
    assert model.samples_seen == 1


def test_rls_partial_fit_matches_one_batch_sequential_processing():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(100, 2))
    y = np.column_stack((X[:, 0] - 2 * X[:, 1], 3 * X[:, 0] + 0.2))

    batch = MultiOutputRLS(2, 2, forgetting_factor=0.99)
    batch.partial_fit(X, y)

    streamed = MultiOutputRLS(2, 2, forgetting_factor=0.99)
    for index in range(len(X)):
        streamed.partial_fit(X[index], y[index])

    np.testing.assert_allclose(batch.coef_, streamed.coef_, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(batch.intercept_, streamed.intercept_, atol=1e-11)
    np.testing.assert_allclose(
        batch.get_state().covariance, streamed.get_state().covariance, atol=1e-10
    )


def test_state_snapshot_can_be_restored_without_aliasing():
    model = MultiOutputRLS(2, 1)
    model.partial_fit([[1, 2]], [[4]])
    state = model.get_state()

    restored = MultiOutputRLS(2, 1)
    restored.set_state(state)
    np.testing.assert_allclose(restored.predict([[1, 2]]), model.predict([[1, 2]]))
    assert restored.samples_seen == model.samples_seen

    state.coefficients[:] = 0
    assert not np.allclose(restored.get_state().coefficients, state.coefficients)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"n_features": 0, "n_outputs": 1},
        {"n_features": 1, "n_outputs": 0},
        {"n_features": 1, "n_outputs": 1, "forgetting_factor": 0},
        {"n_features": 1, "n_outputs": 1, "forgetting_factor": 1.1},
        {"n_features": 1, "n_outputs": 1, "delta": 0},
    ],
)
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        MultiOutputRLS(**kwargs)


def test_invalid_shapes_and_non_finite_values_are_rejected():
    model = MultiOutputRLS(2, 2)
    with pytest.raises(ValueError):
        model.partial_fit([[1.0]], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        model.partial_fit([[1.0, np.nan]], [[1.0, 2.0]])
    with pytest.raises(ValueError):
        model.partial_fit([[1.0, 2.0]], [[1.0]])
