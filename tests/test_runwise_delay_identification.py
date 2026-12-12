import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_research_evaluation import estimate_fan_delays_by_run  # noqa: E402


def _make_run(run_id: int, seed: int, delays=(2, 1, 0), steps: int = 500):
    rng = np.random.default_rng(seed)
    inputs = rng.normal(size=(steps, 3))
    response = np.zeros((steps, 3), dtype=float)
    for zone, delay in enumerate(delays):
        response[delay:, zone] = inputs[: steps - delay, zone]
    frame = pd.DataFrame({
        "run_id": run_id,
        "timestamp": np.arange(steps),
        **{f"fan_{i + 1}_rpm": inputs[:, i] for i in range(3)},
        **{f"target_delta_temperature_zone_{i + 1}": response[:, i] for i in range(3)},
    })
    return frame


def test_fan_delay_identification_is_per_run_and_aggregated():
    frame = pd.concat([
        _make_run(4, 101),
        _make_run(9, 202),
        _make_run(15, 303),
    ], ignore_index=True)

    result = estimate_fan_delays_by_run(frame, max_delay=3)

    assert result["runs_used"] == 3
    assert result["estimated_sample_delays"] == [2, 1, 0]
    assert [item["run_id"] for item in result["per_run_estimates"]] == [4, 9, 15]
    assert all(item["delays"] == [2, 1, 0] for item in result["per_run_estimates"])


def test_fan_delay_identification_skips_runs_too_short_for_requested_lag():
    short = _make_run(1, 11, steps=5)
    valid = _make_run(2, 22, steps=100)

    result = estimate_fan_delays_by_run(
        pd.concat([short, valid], ignore_index=True),
        max_delay=3,
    )

    assert result["runs_used"] == 1
    assert result["per_run_estimates"][0]["run_id"] == 2
