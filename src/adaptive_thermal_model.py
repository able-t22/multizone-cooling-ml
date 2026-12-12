"""Safety-gated online RLS adapter for the synthetic cooling controller.

The acceptance guard checks that a candidate update does not materially degrade
prediction error on a fixed, run-disjoint validation set. It is an accuracy
guard, not a proof of thermal safety; MPC temperature constraints remain a
separate control-layer check.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import StandardScaler

from online_rls import MultiOutputRLS
from transactional_rls import TransactionalRLS, UpdateResult


@dataclass(frozen=True)
class AdaptationSummary:
    attempted_updates: int
    accepted_updates: int
    rejected_updates: int
    rejection_reasons: dict[str, int]
    validation_mae_baseline: float
    validation_mae_final: float


class GuardedOnlineThermalModel:
    """RLS predictor whose updates must pass a fixed holdout-error gate."""

    def __init__(
        self,
        estimator: MultiOutputRLS,
        scaler: StandardScaler,
        validation_features_scaled: ArrayLike,
        validation_targets: ArrayLike,
        *,
        max_relative_degradation: float = 0.02,
        absolute_tolerance: float = 1e-5,
        residual_window: int = 100,
        uncertainty_coverage: float = 0.95,
        minimum_residual_samples: int = 20,
    ) -> None:
        x_val = np.asarray(validation_features_scaled, dtype=float)
        y_val = np.asarray(validation_targets, dtype=float)
        if x_val.ndim != 2 or x_val.shape[1] != estimator.n_features:
            raise ValueError("validation features have incompatible shape")
        if y_val.shape != (len(x_val), estimator.n_outputs):
            raise ValueError("validation targets have incompatible shape")
        if len(x_val) == 0 or not np.isfinite(x_val).all() or not np.isfinite(y_val).all():
            raise ValueError("validation data must be non-empty and finite")
        if max_relative_degradation < 0 or absolute_tolerance < 0:
            raise ValueError("acceptance tolerances must be non-negative")
        if residual_window < 1 or minimum_residual_samples < 1:
            raise ValueError("residual window and minimum sample count must be positive")
        if not 0.0 < uncertainty_coverage < 1.0:
            raise ValueError("uncertainty_coverage must be in (0, 1]")

        self.estimator = estimator
        self.transaction = TransactionalRLS(estimator)
        self.scaler = scaler
        self.validation_features = x_val.copy()
        self.validation_targets = y_val.copy()
        self.max_relative_degradation = float(max_relative_degradation)
        self.absolute_tolerance = float(absolute_tolerance)
        self.baseline_mae = float(
            mean_absolute_error(y_val, estimator.predict(x_val))
        )
        self.attempted_updates = 0
        self.accepted_updates = 0
        self.rejection_reasons: dict[str, int] = {}
        self.residual_window = int(residual_window)
        self.uncertainty_coverage = float(uncertainty_coverage)
        self.minimum_residual_samples = int(minimum_residual_samples)
        self._absolute_residuals: list[NDArray[np.float64]] = []

    def predict(self, scaled_features: ArrayLike) -> NDArray[np.float64]:
        return self.estimator.predict(scaled_features)

    def observe(self, raw_features: ArrayLike, target_delta: ArrayLike) -> UpdateResult:
        raw = np.asarray(raw_features, dtype=float).reshape(1, -1)
        scaled = self.scaler.transform(raw)
        target = np.asarray(target_delta, dtype=float).reshape(1, -1)
        if target.shape[1] != self.estimator.n_outputs or not np.isfinite(target).all():
            raise ValueError("target_delta must contain one finite value per output")
        self.attempted_updates += 1

        # Score the current model before learning this newly observed transition.
        # These pre-update residuals provide a causal, rolling uncertainty signal.
        prior_prediction = self.estimator.predict(scaled)[0]
        self._absolute_residuals.append(np.abs(target[0] - prior_prediction))
        if len(self._absolute_residuals) > self.residual_window:
            self._absolute_residuals.pop(0)

        allowed_mae = (
            self.baseline_mae * (1.0 + self.max_relative_degradation)
            + self.absolute_tolerance
        )

        def validator(candidate: MultiOutputRLS) -> bool:
            predictions = candidate.predict(self.validation_features)
            if not np.isfinite(predictions).all():
                return False
            candidate_mae = float(
                mean_absolute_error(self.validation_targets, predictions)
            )
            return candidate_mae <= allowed_mae

        result = self.transaction.update(scaled, target, validator=validator)
        if result.accepted:
            self.accepted_updates += 1
        else:
            self.rejection_reasons[result.reason] = (
                self.rejection_reasons.get(result.reason, 0) + 1
            )
        return result

    def uncertainty_quantiles(self, fallback: ArrayLike) -> NDArray[np.float64]:
        """Return rolling one-step absolute-residual quantiles.

        Before enough causal residuals are available, retain the caller's
        independent calibration quantiles. Once populated, use the finite-sample
        higher order statistic per output. Serial dependence means this rolling
        estimate is a heuristic, not a conformal coverage guarantee.
        """
        fallback_values = np.asarray(fallback, dtype=float)
        if fallback_values.shape != (self.estimator.n_outputs,):
            raise ValueError("fallback must have one quantile per output")
        if not np.isfinite(fallback_values).all() or np.any(fallback_values < 0):
            raise ValueError("fallback quantiles must be finite and non-negative")
        if len(self._absolute_residuals) < self.minimum_residual_samples:
            return fallback_values.copy()

        residuals = np.vstack(self._absolute_residuals)
        ordered = np.sort(residuals, axis=0)
        rank = min(
            len(ordered),
            int(np.ceil((len(ordered) + 1) * self.uncertainty_coverage)),
        )
        return ordered[rank - 1].copy()

    def summary(self) -> dict[str, Any]:
        final_mae = float(
            mean_absolute_error(
                self.validation_targets,
                self.estimator.predict(self.validation_features),
            )
        )
        return {
            "attempted_updates": int(self.attempted_updates),
            "accepted_updates": int(self.accepted_updates),
            "rejected_updates": int(self.attempted_updates - self.accepted_updates),
            "rejection_reasons": dict(self.rejection_reasons),
            "validation_mae_baseline": self.baseline_mae,
            "validation_mae_final": final_mae,
            "rolling_residual_samples": len(self._absolute_residuals),
            "adaptive_uncertainty_active": (
                len(self._absolute_residuals) >= self.minimum_residual_samples
            ),
            "rolling_residual_window": self.residual_window,
            "minimum_residual_samples_for_adaptive_uncertainty": self.minimum_residual_samples,
            "adaptive_uncertainty_coverage_parameter": self.uncertainty_coverage,
            "acceptance_rule": (
                "fixed run-disjoint validation MAE <= baseline MAE * "
                f"{1.0 + self.max_relative_degradation:.4f} + "
                f"{self.absolute_tolerance:g}"
            ),
            "guard_is_thermal_safety_proof": False,
        }
