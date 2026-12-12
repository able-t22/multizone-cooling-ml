"""Split-conformal residual uncertainty calibration for multi-output forecasts."""
from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray


class ResidualIntervalCalibrator:
    """Calibrate symmetric per-output prediction intervals on held-out residuals.

    Fit this object only on a calibration partition not used to fit the point
    predictor. The finite-sample absolute-residual quantile gives marginal
    split-conformal intervals under exchangeability; it is not a guarantee
    under distribution shift or arbitrary time dependence.
    """

    def __init__(self, coverage: float = 0.95) -> None:
        if not np.isfinite(coverage) or not 0.0 < coverage < 1.0:
            raise ValueError("coverage must be between 0 and 1")
        self.coverage = float(coverage)
        self.quantiles_: NDArray[np.float64] | None = None
        self.n_calibration_: int = 0

    @staticmethod
    def _matrix(values: ArrayLike, name: str) -> NDArray[np.float64]:
        array = np.asarray(values, dtype=np.float64)
        if array.ndim == 1:
            array = array.reshape(-1, 1)
        if array.ndim != 2 or array.shape[0] < 1:
            raise ValueError(f"{name} must be a non-empty 1D or 2D array")
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")
        return array

    def fit(self, y_true: ArrayLike, y_pred: ArrayLike) -> "ResidualIntervalCalibrator":
        actual = self._matrix(y_true, "y_true")
        predicted = self._matrix(y_pred, "y_pred")
        if actual.shape != predicted.shape:
            raise ValueError("y_true and y_pred must have identical shapes")
        n = actual.shape[0]
        rank = min(n, int(np.ceil((n + 1) * self.coverage)))
        residuals = np.abs(actual - predicted)
        self.quantiles_ = np.sort(residuals, axis=0)[rank - 1]
        self.n_calibration_ = n
        return self

    def predict_interval(
        self, point_predictions: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        if self.quantiles_ is None:
            raise RuntimeError("calibrator must be fitted before predicting intervals")
        point = self._matrix(point_predictions, "point_predictions")
        if point.shape[1] != self.quantiles_.size:
            raise ValueError("point prediction output count differs from calibration")
        return point - self.quantiles_, point + self.quantiles_

    def evaluate_coverage(
        self, y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike
    ) -> dict[str, NDArray[np.float64] | float]:
        actual = self._matrix(y_true, "y_true")
        lo = self._matrix(lower, "lower")
        hi = self._matrix(upper, "upper")
        if actual.shape != lo.shape or actual.shape != hi.shape:
            raise ValueError("y_true, lower and upper must have identical shapes")
        if np.any(lo > hi):
            raise ValueError("lower bounds cannot exceed upper bounds")
        covered = (actual >= lo) & (actual <= hi)
        per_output = np.mean(covered, axis=0)
        return {
            "coverage_per_output": per_output,
            "mean_coverage": float(np.mean(per_output)),
            "mean_interval_width": float(np.mean(hi - lo)),
        }
