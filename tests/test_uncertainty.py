import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from uncertainty import ResidualIntervalCalibrator  # noqa: E402


def test_calibrator_builds_finite_sample_symmetric_intervals():
    actual = np.array([[1.0, 10.0], [2.0, 12.0], [3.0, 13.0], [4.0, 15.0]])
    predicted = np.zeros_like(actual)
    calibrator = ResidualIntervalCalibrator(coverage=0.75).fit(actual, predicted)

    lower, upper = calibrator.predict_interval([[5.0, 20.0]])
    np.testing.assert_allclose(lower, [[2.0, 5.0]])
    np.testing.assert_allclose(upper, [[8.0, 35.0]])
    assert calibrator.n_calibration_ == 4


def test_calibrator_reports_empirical_coverage_and_width():
    calibrator = ResidualIntervalCalibrator(coverage=0.8)
    calibrator.fit([0.0, 1.0, 2.0, 3.0, 4.0], [0.0] * 5)
    lower, upper = calibrator.predict_interval([10.0, 10.0])
    metrics = calibrator.evaluate_coverage([10.0, 14.0], lower, upper)

    assert metrics["mean_coverage"] == 0.5
    assert metrics["mean_interval_width"] > 0


def test_calibrator_requires_fit_and_matching_shapes():
    calibrator = ResidualIntervalCalibrator()
    with pytest.raises(RuntimeError):
        calibrator.predict_interval([1.0])
    with pytest.raises(ValueError):
        calibrator.fit([[1.0, 2.0]], [[1.0]])
    with pytest.raises(ValueError):
        ResidualIntervalCalibrator(coverage=1.0)


def test_calibrator_rejects_non_finite_calibration_data():
    with pytest.raises(ValueError):
        ResidualIntervalCalibrator().fit([1.0, np.nan], [1.0, 2.0])
