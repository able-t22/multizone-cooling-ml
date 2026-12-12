import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyze_stage1 import _validate_partitions, summarize_residuals  # noqa: E402


def test_residual_summary_reports_bias_and_tail_error():
    actual = np.array([[1.0, 2.0, 3.0], [2.0, 3.0, 4.0], [3.0, 4.0, 5.0]])
    predicted = actual - np.array([[0.1, -0.2, 0.0], [0.1, -0.2, 0.0], [0.1, -0.2, 0.0]])
    result = summarize_residuals(actual, predicted)
    assert result["samples"] == 3
    assert result["per_zone"]["target_delta_temperature_zone_1"]["bias_degC_per_step"] == pytest.approx(0.1)
    assert result["per_zone"]["target_delta_temperature_zone_2"]["bias_degC_per_step"] == pytest.approx(-0.2)
    assert result["per_zone"]["target_delta_temperature_zone_3"]["p95_absolute_error_degC_per_step"] == pytest.approx(0.0)


def test_residual_summary_rejects_non_finite_values():
    actual = np.zeros((2, 3))
    predicted = np.zeros((2, 3))
    predicted[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        summarize_residuals(actual, predicted)


def test_partition_validation_rejects_run_leakage():
    with pytest.raises(ValueError, match="overlap"):
        _validate_partitions({
            "train_run_ids": [1, 2],
            "calibration_run_ids": [2, 3],
            "test_run_ids": [4],
        })


def test_residual_summary_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="matching"):
        summarize_residuals(np.zeros((2, 3)), np.zeros((3, 3)))
