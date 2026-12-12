"""Temperature headroom and conservative probe safety checks."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class ProbeSafetyDecision:
    """Safety assessment for a set of candidate probe trajectories."""

    safe_candidates: tuple[bool, ...]
    selected_candidate_index: int | None
    minimum_headroom_by_candidate: tuple[float, ...]


def compute_thermal_headroom(
    predicted_temperatures: ArrayLike,
    temperature_limits: ArrayLike,
    *,
    uncertainty_margin: ArrayLike = 0.0,
    engineering_margin: ArrayLike = 0.0,
) -> NDArray[np.float64]:
    """Return limit minus conservative predicted temperature, per zone.

    Inputs may have leading batch/horizon dimensions; the final dimension is
    zones. Margins are non-negative and broadcast against the temperature
    array. Positive headroom means the prediction remains below the limit.
    """
    predicted = np.asarray(predicted_temperatures, dtype=np.float64)
    limits = np.asarray(temperature_limits, dtype=np.float64)
    uncertainty = np.asarray(uncertainty_margin, dtype=np.float64)
    engineering = np.asarray(engineering_margin, dtype=np.float64)
    if predicted.ndim < 1 or predicted.shape[-1] < 1:
        raise ValueError("predicted_temperatures must have a zone dimension")
    if limits.shape != (predicted.shape[-1],):
        raise ValueError("temperature_limits must contain one limit per zone")
    for name, value in (
        ("predicted_temperatures", predicted),
        ("temperature_limits", limits),
        ("uncertainty_margin", uncertainty),
        ("engineering_margin", engineering),
    ):
        if not np.isfinite(value).all():
            raise ValueError(f"{name} must contain only finite values")
    if np.any(uncertainty < 0) or np.any(engineering < 0):
        raise ValueError("uncertainty and engineering margins cannot be negative")
    try:
        conservative = predicted + uncertainty + engineering
        return limits - conservative
    except ValueError as exc:
        raise ValueError("margins must be broadcastable to the temperature shape") from exc


def assess_probe_candidates(
    candidate_upper_temperatures: ArrayLike,
    temperature_limits: ArrayLike,
    *,
    minimum_headroom: float = 0.0,
) -> ProbeSafetyDecision:
    """Reject any candidate whose upper-bound trajectory breaches a limit.

    Candidate input shape is (n_candidates, horizon, n_zones). The first safe
    candidate in caller-provided order is selected; no candidate is modified.
    """
    trajectories = np.asarray(candidate_upper_temperatures, dtype=np.float64)
    if trajectories.ndim != 3 or trajectories.shape[0] < 1 or trajectories.shape[1] < 1:
        raise ValueError(
            "candidate_upper_temperatures must have shape "
            "(n_candidates, horizon, n_zones)"
        )
    if not np.isfinite(minimum_headroom) or minimum_headroom < 0:
        raise ValueError("minimum_headroom must be finite and non-negative")
    headroom = compute_thermal_headroom(trajectories, temperature_limits)
    minimums = np.min(headroom, axis=(1, 2))
    safe = minimums >= float(minimum_headroom)
    selected = next((i for i, is_safe in enumerate(safe) if is_safe), None)
    return ProbeSafetyDecision(
        safe_candidates=tuple(bool(value) for value in safe),
        selected_candidate_index=selected,
        minimum_headroom_by_candidate=tuple(float(value) for value in minimums),
    )
