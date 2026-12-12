from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fan_delays import build_delayed_features, identify_fan_delays  # noqa: E402


def test_delayed_features_align_each_fan_independently():
    inputs = np.column_stack((np.arange(8), 100 + np.arange(8)))
    features = build_delayed_features(inputs, [2, 1])

    np.testing.assert_array_equal(features[:, 0], np.arange(2, 8) - 2)
    np.testing.assert_array_equal(features[:, 1], 100 + np.arange(2, 8) - 1)


def test_identifies_distinct_delays_for_independent_fan_inputs():
    rng = np.random.default_rng(2026)
    inputs = rng.normal(size=(1200, 3))
    expected = (2, 5, 1)
    delayed = build_delayed_features(inputs, expected)
    weights = np.array([[1.4, -0.3], [0.7, 1.1], [-0.5, 0.8]])
    response = np.zeros((1200, 2))
    response[5:] = delayed @ weights + np.array([22.0, 24.0])

    result = identify_fan_delays(inputs, response, max_delay=7)
    assert result.delays == expected
    assert result.residual_sum_squares < 1e-18
    assert result.residual_sum_squares < result.baseline_residual_sum_squares


@pytest.mark.parametrize("delays", [[-1, 0], [0], [0, 1.5]])
def test_invalid_delays_are_rejected(delays):
    with pytest.raises(ValueError):
        build_delayed_features(np.ones((10, 2)), delays)


def test_delay_identification_rejects_non_finite_or_mismatched_data():
    with pytest.raises(ValueError):
        identify_fan_delays(np.ones((10, 2)), np.ones((9, 1)), max_delay=2)
    with pytest.raises(ValueError):
        identify_fan_delays([[1.0], [np.nan], [2.0]], [[1.0], [2.0], [3.0]], max_delay=0)
