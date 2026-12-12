import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mpc import select_mpc_sequence  # noqa: E402


def simple_rollout(sequence):
    # More fan command reduces predicted temperature.
    cooling = np.mean(sequence, axis=1)
    return (80.0 - 0.15 * cooling).reshape(-1, 1)


def test_mpc_selects_lowest_cost_candidate_that_meets_hard_limits():
    candidates = np.array([
        [[0.0], [0.0]],
        [[40.0], [40.0]],
        [[80.0], [80.0]],
    ])
    result = select_mpc_sequence(
        candidates,
        rollout=simple_rollout,
        temperature_limits=[76.0],
        target_temperatures=[72.0],
        fallback_sequence=[[50.0], [50.0]],
    )

    assert result.feasible
    assert not result.used_fallback
    np.testing.assert_array_equal(result.sequence, candidates[1])
    assert np.max(result.predicted_temperatures) <= 76.0


def test_mpc_uses_fallback_when_no_candidate_is_safe():
    candidates = np.zeros((2, 2, 1))
    fallback = np.full((2, 1), 80.0)
    result = select_mpc_sequence(
        candidates,
        rollout=simple_rollout,
        temperature_limits=[70.0],
        target_temperatures=[65.0],
        fallback_sequence=fallback,
    )

    assert result.feasible
    assert result.used_fallback
    np.testing.assert_array_equal(result.sequence, fallback)
    assert np.max(result.predicted_temperatures) <= 70.0


def test_mpc_returns_no_sequence_if_fallback_is_also_unsafe():
    result = select_mpc_sequence(
        np.zeros((1, 2, 1)),
        rollout=simple_rollout,
        temperature_limits=[70.0],
        target_temperatures=[65.0],
        fallback_sequence=np.zeros((2, 1)),
    )
    assert result.sequence is None
    assert result.predicted_temperatures is None


def test_mpc_rejects_malformed_candidates_and_unsafe_margins():
    with pytest.raises(ValueError):
        select_mpc_sequence(
            np.zeros((2, 1)), rollout=simple_rollout, temperature_limits=[80.0],
            target_temperatures=[70.0], fallback_sequence=[[0.0], [0.0]]
        )
    with pytest.raises(ValueError):
        select_mpc_sequence(
            np.zeros((1, 2, 1)), rollout=simple_rollout, temperature_limits=[80.0],
            target_temperatures=[70.0], fallback_sequence=[[0.0], [0.0]],
            uncertainty_margin=-1.0
        )



def test_empty_candidate_set_uses_only_the_separately_checked_fallback():
    fallback = np.full((2, 2), 60.0)
    result = select_mpc_sequence(
        np.empty((0, 2, 2)),
        rollout=lambda sequence: np.full((2, 1), 40.0),
        temperature_limits=[45.0],
        target_temperatures=[40.0],
        fallback_sequence=fallback,
    )

    assert result.feasible
    assert result.used_fallback
    np.testing.assert_array_equal(result.sequence, fallback)
