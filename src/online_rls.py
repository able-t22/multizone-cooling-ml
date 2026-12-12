"""Numerically guarded multi-output recursive least squares (RLS).

The estimator learns a linear mapping y = x @ coef_ + intercept_ with a
shared covariance matrix across output dimensions. Inputs should be scaled
consistently by the caller. This module is dependency-light and uses NumPy only.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class RLSState:
    """Serializable snapshot of the estimator's numerical state."""

    coefficients: NDArray[np.float64]
    covariance: NDArray[np.float64]
    samples_seen: int


class MultiOutputRLS:
    """Multi-target RLS with forgetting and a shared feature covariance.

    Parameters
    ----------
    n_features:
        Number of input features, excluding the automatically added intercept.
    n_outputs:
        Number of target dimensions.
    forgetting_factor:
        Value in (0, 1]. Smaller values adapt faster but forget older samples.
    delta:
        Positive initial covariance scale. Larger values imply a less certain
        initial parameter estimate and generally faster early adaptation.
    fit_intercept:
        If true, append a constant feature internally.
    """

    def __init__(
        self,
        n_features: int,
        n_outputs: int,
        *,
        forgetting_factor: float = 0.995,
        delta: float = 1000.0,
        fit_intercept: bool = True,
    ) -> None:
        if n_features < 1 or n_outputs < 1:
            raise ValueError("n_features and n_outputs must both be positive")
        if not 0.0 < forgetting_factor <= 1.0:
            raise ValueError("forgetting_factor must be in (0, 1]")
        if not np.isfinite(delta) or delta <= 0.0:
            raise ValueError("delta must be finite and positive")

        self.n_features = int(n_features)
        self.n_outputs = int(n_outputs)
        self.forgetting_factor = float(forgetting_factor)
        self.fit_intercept = bool(fit_intercept)
        self.delta = float(delta)
        self._n_parameters = self.n_features + int(self.fit_intercept)
        self._coefficients = np.zeros((self._n_parameters, self.n_outputs))
        self._covariance = np.eye(self._n_parameters) * self.delta
        self.samples_seen = 0

    def _prepare_x(self, X: ArrayLike) -> NDArray[np.float64]:
        x = np.asarray(X, dtype=np.float64)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[1] != self.n_features:
            raise ValueError(
                f"X must have shape (n_samples, {self.n_features}); got {x.shape}"
            )
        if not np.isfinite(x).all():
            raise ValueError("X must contain only finite values")
        if self.fit_intercept:
            x = np.column_stack((x, np.ones(x.shape[0], dtype=np.float64)))
        return x

    def _prepare_y(self, y: ArrayLike, n_samples: int) -> NDArray[np.float64]:
        target = np.asarray(y, dtype=np.float64)
        if target.ndim == 1:
            if self.n_outputs == 1:
                target = target.reshape(-1, 1)
            elif n_samples == 1 and target.size == self.n_outputs:
                target = target.reshape(1, -1)
        if target.ndim != 2 or target.shape != (n_samples, self.n_outputs):
            raise ValueError(
                "y must have shape "
                f"({n_samples}, {self.n_outputs}); got {target.shape}"
            )
        if not np.isfinite(target).all():
            raise ValueError("y must contain only finite values")
        return target

    def predict(self, X: ArrayLike) -> NDArray[np.float64]:
        """Predict one or more output vectors without changing estimator state."""
        x = self._prepare_x(X)
        return x @ self._coefficients

    def partial_fit(self, X: ArrayLike, y: ArrayLike) -> "MultiOutputRLS":
        """Update parameters sequentially for each row in X and y."""
        x_batch = self._prepare_x(X)
        y_batch = self._prepare_y(y, x_batch.shape[0])
        lam = self.forgetting_factor

        for x, target in zip(x_batch, y_batch):
            # Convert NumPy overflow/invalid warnings into a controlled
            # FloatingPointError so transactional callers can reject safely.
            with np.errstate(over="raise", invalid="raise", divide="raise"):
                px = self._covariance @ x
                denominator = lam + float(x @ px)
                if (
                    not np.isfinite(denominator)
                    or denominator <= np.finfo(float).eps
                ):
                    raise FloatingPointError(
                        "RLS gain denominator is not positive finite"
                    )

                gain = px / denominator
                error = target - (x @ self._coefficients)
                self._coefficients += np.outer(gain, error)
                self._covariance = (
                    self._covariance - np.outer(gain, x @ self._covariance)
                ) / lam
                # Round-off can introduce a tiny asymmetric component.
                self._covariance = 0.5 * (
                    self._covariance + self._covariance.T
                )
                if not (
                    np.isfinite(self._coefficients).all()
                    and np.isfinite(self._covariance).all()
                ):
                    raise FloatingPointError("RLS update produced non-finite state")
            self.samples_seen += 1

        return self

    def fit(self, X: ArrayLike, y: ArrayLike) -> "MultiOutputRLS":
        """Reset to the configured prior, then process the supplied sequence."""
        self._coefficients.fill(0.0)
        self._covariance = np.eye(self._n_parameters) * self.delta
        self.samples_seen = 0
        return self.partial_fit(X, y)

    @property
    def coef_(self) -> NDArray[np.float64]:
        """Feature coefficients, excluding the intercept when enabled."""
        if self.fit_intercept:
            return self._coefficients[:-1].T.copy()
        return self._coefficients.T.copy()

    @property
    def intercept_(self) -> NDArray[np.float64]:
        """Per-output intercept; zeros when fit_intercept is disabled."""
        if self.fit_intercept:
            return self._coefficients[-1].copy()
        return np.zeros(self.n_outputs, dtype=np.float64)

    def get_state(self) -> RLSState:
        """Return a defensive snapshot suitable for checkpointing."""
        return RLSState(
            coefficients=self._coefficients.copy(),
            covariance=self._covariance.copy(),
            samples_seen=self.samples_seen,
        )

    def set_state(self, state: RLSState) -> None:
        """Restore a compatible state snapshot."""
        coefficients = np.asarray(state.coefficients, dtype=np.float64)
        covariance = np.asarray(state.covariance, dtype=np.float64)
        if coefficients.shape != self._coefficients.shape:
            raise ValueError("state coefficient shape is incompatible")
        if covariance.shape != self._covariance.shape:
            raise ValueError("state covariance shape is incompatible")
        if not np.isfinite(coefficients).all() or not np.isfinite(covariance).all():
            raise ValueError("state arrays must contain only finite values")
        if state.samples_seen < 0:
            raise ValueError("samples_seen cannot be negative")
        self._coefficients = coefficients.copy()
        self._covariance = 0.5 * (covariance + covariance.T)
        self.samples_seen = int(state.samples_seen)
