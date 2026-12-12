"""Small-horizon constrained MPC action selection with a safe fallback."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class MPCResult:
    sequence: NDArray[np.float64] | None
    predicted_temperatures: NDArray[np.float64] | None
    cost: float | None
    feasible: bool
    used_fallback: bool


def select_mpc_sequence(
    candidate_sequences: ArrayLike,
    *,
    rollout: Callable[[NDArray[np.float64]], ArrayLike],
    temperature_limits: ArrayLike,
    target_temperatures: ArrayLike,
    fallback_sequence: ArrayLike,
    energy_weight: float = 0.01,
    smoothness_weight: float = 0.001,
    uncertainty_margin: ArrayLike = 0.0,
) -> MPCResult:
    """Choose the lowest-cost safe fan sequence from a finite candidate set.

    rollout(sequence) must return predicted temperatures shaped (horizon, zones).
    Temperature limits are hard constraints applied to every predicted step
    after adding the supplied uncertainty margin. If no candidate is safe, a
    separately evaluated fallback is returned only if it also satisfies limits.
    """
    candidates = np.asarray(candidate_sequences, dtype=np.float64)
    fallback = np.asarray(fallback_sequence, dtype=np.float64)
    limits = np.asarray(temperature_limits, dtype=np.float64)
    targets = np.asarray(target_temperatures, dtype=np.float64)
    if candidates.ndim != 3 or candidates.shape[1] < 1 or candidates.shape[2] < 1:
        raise ValueError(
            "candidate_sequences must have shape (n_candidates, horizon, fans)"
        )
    # An empty candidate set is valid: the separately checked fallback is then
    # the only action that can be returned.
    if fallback.shape != candidates.shape[1:]:
        raise ValueError("fallback_sequence must match candidate horizon and fan dimensions")
    if not np.isfinite(candidates).all() or not np.isfinite(fallback).all():
        raise ValueError("fan sequences must be finite")
    if np.any((candidates < 0) | (candidates > 100)) or np.any((fallback < 0) | (fallback > 100)):
        raise ValueError("fan commands must be in [0, 100]")
    if limits.ndim != 1 or targets.shape != limits.shape:
        raise ValueError("limits and targets must be 1D arrays with matching zone count")
    if not np.isfinite(limits).all() or not np.isfinite(targets).all():
        raise ValueError("limits and targets must be finite")
    if not np.isfinite(energy_weight) or energy_weight < 0:
        raise ValueError("energy_weight must be finite and non-negative")
    if not np.isfinite(smoothness_weight) or smoothness_weight < 0:
        raise ValueError("smoothness_weight must be finite and non-negative")

    def assess(sequence: NDArray[np.float64]):
        prediction = np.asarray(rollout(sequence.copy()), dtype=np.float64)
        if prediction.shape != (sequence.shape[0], limits.size):
            raise ValueError("rollout must return (horizon, n_zones) temperatures")
        if not np.isfinite(prediction).all():
            raise ValueError("rollout predictions must be finite")
        margin = np.asarray(uncertainty_margin, dtype=np.float64)
        try:
            upper = prediction + margin
        except ValueError as exc:
            raise ValueError("uncertainty_margin is not broadcastable to predictions") from exc
        if not np.isfinite(upper).all() or np.any(margin < 0):
            raise ValueError("uncertainty_margin must be finite and non-negative")
        safe = bool(np.all(upper <= limits))
        tracking = float(np.sum((prediction - targets) ** 2))
        energy = float(np.sum((sequence / 100.0) ** 3))
        smoothness = float(np.sum(np.diff(sequence, axis=0) ** 2)) if sequence.shape[0] > 1 else 0.0
        cost = tracking + energy_weight * energy + smoothness_weight * smoothness
        return safe, prediction, cost

    best_sequence = None
    best_prediction = None
    best_cost = float("inf")
    for sequence in candidates:
        safe, prediction, cost = assess(sequence)
        if safe and cost < best_cost:
            best_sequence = sequence.copy()
            best_prediction = prediction
            best_cost = cost
    if best_sequence is not None:
        return MPCResult(best_sequence, best_prediction, best_cost, True, False)

    fallback_safe, fallback_prediction, fallback_cost = assess(fallback)
    if fallback_safe:
        return MPCResult(fallback.copy(), fallback_prediction, fallback_cost, True, True)
    return MPCResult(None, None, None, False, True)
