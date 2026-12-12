"""Fan-specific input-delay estimation and alignment utilities.

Delays are integer sample offsets. A delay of d means the response at t is
associated with the fan command at t-d. This is a data-driven identification
utility for simulated/recorded experiments, not a physical actuator guarantee.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class DelayEstimate:
    """Identified delay for each input and the fitted residual score."""

    delays: tuple[int, ...]
    residual_sum_squares: float
    baseline_residual_sum_squares: float


def _as_2d(values: ArrayLike, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if array.ndim != 2 or array.shape[0] < 3:
        raise ValueError(f"{name} must be a 1D or 2D array with at least 3 rows")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} must contain only finite values")
    return array


def build_delayed_features(
    inputs: ArrayLike, delays: ArrayLike
) -> NDArray[np.float64]:
    """Align each input column to its own non-negative integer delay.

    Returns rows corresponding to original times max(delays)..n_samples-1.
    """
    x = _as_2d(inputs, "inputs")
    raw_delays = np.asarray(delays)
    if raw_delays.ndim != 1 or raw_delays.size != x.shape[1]:
        raise ValueError("delays must contain exactly one value per input column")
    if not np.issubdtype(raw_delays.dtype, np.integer):
        if not np.isfinite(raw_delays.astype(float)).all() or not np.equal(
            raw_delays, np.floor(raw_delays.astype(float))
        ).all():
            raise ValueError("delays must be integers")
    lag = raw_delays.astype(int)
    if np.any(lag < 0):
        raise ValueError("delays cannot be negative")
    max_lag = int(lag.max(initial=0))
    if max_lag >= x.shape[0] - 1:
        raise ValueError("maximum delay leaves fewer than two aligned samples")
    times = np.arange(max_lag, x.shape[0])
    return np.column_stack([x[times - lag[j], j] for j in range(x.shape[1])])


def _fit_score(features: NDArray[np.float64], target: NDArray[np.float64]) -> float:
    design = np.column_stack((features, np.ones(features.shape[0])))
    coefficients, *_ = np.linalg.lstsq(design, target, rcond=None)
    residual = target - design @ coefficients
    return float(np.sum(residual * residual))


def identify_fan_delays(
    fan_inputs: ArrayLike,
    response: ArrayLike,
    *,
    max_delay: int,
    coordinate_passes: int = 3,
) -> DelayEstimate:
    """Estimate per-fan integer delays by minimizing multi-output OLS error.

    Candidate delays are selected jointly by coordinate descent. The same
    aligned time window is used for every candidate to make scores comparable.
    """
    x = _as_2d(fan_inputs, "fan_inputs")
    y = _as_2d(response, "response")
    if x.shape[0] != y.shape[0]:
        raise ValueError("fan_inputs and response must have the same row count")
    if not isinstance(max_delay, (int, np.integer)) or max_delay < 0:
        raise ValueError("max_delay must be a non-negative integer")
    if max_delay >= x.shape[0] - 2:
        raise ValueError("max_delay is too large for the available observations")
    if not isinstance(coordinate_passes, (int, np.integer)) or coordinate_passes < 1:
        raise ValueError("coordinate_passes must be a positive integer")

    # Restrict all comparisons to the same trailing window.
    y_aligned = y[max_delay:]
    delays = np.zeros(x.shape[1], dtype=int)
    baseline = _fit_score(x[max_delay:], y_aligned)

    for _ in range(int(coordinate_passes)):
        changed = False
        for fan in range(x.shape[1]):
            best_delay = int(delays[fan])
            best_score = float("inf")
            for candidate in range(int(max_delay) + 1):
                trial = delays.copy()
                trial[fan] = candidate
                features = np.column_stack(
                    [x[max_delay - trial[j] : x.shape[0] - trial[j], j]
                     for j in range(x.shape[1])]
                )
                score = _fit_score(features, y_aligned)
                if score < best_score:
                    best_score, best_delay = score, candidate
            changed |= best_delay != delays[fan]
            delays[fan] = best_delay
        if not changed:
            break

    final_features = np.column_stack(
        [x[max_delay - delays[j] : x.shape[0] - delays[j], j]
         for j in range(x.shape[1])]
    )
    score = _fit_score(final_features, y_aligned)
    return DelayEstimate(
        delays=tuple(int(value) for value in delays),
        residual_sum_squares=score,
        baseline_residual_sum_squares=baseline,
    )
