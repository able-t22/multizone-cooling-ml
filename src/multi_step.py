"""Recursive multi-step forecasting for learned one-step thermal models."""
from __future__ import annotations

from typing import Protocol
import numpy as np
from numpy.typing import ArrayLike, NDArray


class Predictor(Protocol):
    def predict(self, X: ArrayLike) -> NDArray[np.float64]: ...


def recursive_forecast(
    model: Predictor,
    initial_features: ArrayLike,
    future_features: ArrayLike,
    *,
    state_feature_indices: ArrayLike,
) -> NDArray[np.float64]:
    """Roll a one-step model forward using its own predicted state.

    future_features contains one feature row per horizon step. Columns listed
    in state_feature_indices are overwritten with the latest predicted state.
    Other columns carry known/planned inputs such as workload, ambient
    temperature and fan commands.
    """
    initial = np.asarray(initial_features, dtype=np.float64)
    future = np.asarray(future_features, dtype=np.float64)
    indices_raw = np.asarray(state_feature_indices)

    if initial.ndim != 1:
        raise ValueError("initial_features must be a one-dimensional feature vector")
    if future.ndim != 2 or future.shape[1] != initial.size or future.shape[0] < 1:
        raise ValueError("future_features must have shape (horizon, n_features)")
    if not np.isfinite(initial).all() or not np.isfinite(future).all():
        raise ValueError("features must contain only finite values")
    if indices_raw.ndim != 1 or indices_raw.size < 1:
        raise ValueError("state_feature_indices must be a non-empty 1D sequence")
    if not np.issubdtype(indices_raw.dtype, np.integer):
        raise ValueError("state_feature_indices must contain integers")
    indices = indices_raw.astype(int)
    if np.any(indices < 0) or np.any(indices >= initial.size):
        raise ValueError("state feature index is out of bounds")
    if np.unique(indices).size != indices.size:
        raise ValueError("state feature indices must be unique")

    state = initial[indices].copy()
    predictions = np.empty((future.shape[0], indices.size), dtype=np.float64)
    for step in range(future.shape[0]):
        row = future[step].copy()
        row[indices] = state
        prediction = np.asarray(model.predict(row), dtype=np.float64)
        if prediction.shape == (1, indices.size):
            prediction = prediction[0]
        if prediction.shape != (indices.size,) or not np.isfinite(prediction).all():
            raise ValueError("model must return one finite prediction per state variable")
        predictions[step] = prediction
        state = prediction.copy()
    return predictions
