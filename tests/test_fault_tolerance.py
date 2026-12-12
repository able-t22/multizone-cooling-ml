import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fault_tolerance import evaluate_n_minus_one  # noqa: E402


def test_n_minus_one_reports_safe_and_unsafe_outages_per_fan():
    trajectories = {
        "fan_1": np.array([[70.0, 72.0], [74.0, 75.0]]),
        "fan_2": np.array([[78.0, 79.0], [82.0, 77.0]]),
    }
    results = evaluate_n_minus_one(trajectories, [80.0, 80.0])

    assert results["fan_1"]["safe"] is True
    assert results["fan_1"]["minimum_headroom"] == 5.0
    assert results["fan_2"]["safe"] is False
    assert results["fan_2"]["minimum_headroom"] == -2.0


def test_n_minus_one_includes_explicit_uncertainty_and_engineering_margins():
    results = evaluate_n_minus_one(
        {"fan_1": [[70.0, 70.0]]},
        [80.0, 80.0],
        uncertainty_margin=3.0,
        engineering_margin=2.0,
    )
    assert results["fan_1"]["minimum_headroom"] == 5.0


def test_n_minus_one_rejects_empty_or_malformed_trajectories():
    with pytest.raises(ValueError):
        evaluate_n_minus_one({}, [80.0])
    with pytest.raises(ValueError):
        evaluate_n_minus_one({"fan_1": [70.0, 71.0]}, [80.0])
