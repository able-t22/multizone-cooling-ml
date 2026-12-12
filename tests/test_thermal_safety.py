import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from thermal_safety import assess_probe_candidates, compute_thermal_headroom  # noqa: E402


def test_headroom_accounts_for_uncertainty_and_engineering_margin():
    predicted = np.array([[70.0, 75.0], [72.0, 77.0]])
    headroom = compute_thermal_headroom(
        predicted,
        [80.0, 85.0],
        uncertainty_margin=[2.0, 3.0],
        engineering_margin=1.0,
    )
    np.testing.assert_allclose(headroom, [[7.0, 6.0], [5.0, 4.0]])


def test_safety_gate_rejects_unsafe_probe_and_selects_first_safe_candidate():
    candidates = np.array([
        [[78.0, 80.0], [82.0, 79.0]],
        [[70.0, 72.0], [74.0, 75.0]],
        [[68.0, 70.0], [72.0, 74.0]],
    ])
    decision = assess_probe_candidates(candidates, [80.0, 80.0], minimum_headroom=2.0)

    assert decision.safe_candidates == (False, True, True)
    assert decision.selected_candidate_index == 1
    assert decision.minimum_headroom_by_candidate[0] == -2.0


def test_safety_gate_rejects_all_candidates_when_none_meet_margin():
    decision = assess_probe_candidates(np.full((2, 3, 2), 79.0), [80.0, 80.0],
                                       minimum_headroom=2.0)
    assert decision.selected_candidate_index is None
    assert decision.safe_candidates == (False, False)


def test_headroom_rejects_invalid_limits_and_negative_margins():
    with pytest.raises(ValueError):
        compute_thermal_headroom([[70.0, 71.0]], [80.0])
    with pytest.raises(ValueError):
        compute_thermal_headroom([[70.0]], [80.0], uncertainty_margin=-1.0)
    with pytest.raises(ValueError):
        assess_probe_candidates(np.ones((2, 3)), [80.0])
