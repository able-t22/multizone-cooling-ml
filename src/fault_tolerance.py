"""N-1 fan-outage evaluation helpers for simulated thermal trajectories."""
from __future__ import annotations

from collections.abc import Mapping
import numpy as np
from numpy.typing import ArrayLike

from thermal_safety import compute_thermal_headroom


def evaluate_n_minus_one(
    trajectories_by_failed_fan: Mapping[str, ArrayLike],
    temperature_limits: ArrayLike,
    *,
    uncertainty_margin: ArrayLike = 0.0,
    engineering_margin: ArrayLike = 0.0,
) -> dict[str, dict[str, object]]:
    """Summarize worst-case headroom for each single-fan-outage trajectory.

    Each mapping value must have shape (time, zones). Limits and margins are
    explicit caller-supplied engineering assumptions; this function does not
    choose universal safe temperatures.
    """
    if not isinstance(trajectories_by_failed_fan, Mapping) or not trajectories_by_failed_fan:
        raise ValueError("provide at least one failed-fan trajectory")
    results: dict[str, dict[str, object]] = {}
    for fan, values in trajectories_by_failed_fan.items():
        temperatures = np.asarray(values, dtype=np.float64)
        if temperatures.ndim != 2 or temperatures.shape[0] < 1:
            raise ValueError(f"trajectory for {fan} must have shape (time, zones)")
        headroom = compute_thermal_headroom(
            temperatures,
            temperature_limits,
            uncertainty_margin=uncertainty_margin,
            engineering_margin=engineering_margin,
        )
        worst_by_zone = np.min(headroom, axis=0)
        results[str(fan)] = {
            "safe": bool(np.all(headroom >= 0.0)),
            "minimum_headroom": float(np.min(headroom)),
            "minimum_headroom_by_zone": tuple(float(v) for v in worst_by_zone),
            "maximum_temperature_by_zone": tuple(
                float(v) for v in np.max(temperatures, axis=0)
            ),
            "samples_evaluated": int(temperatures.shape[0]),
        }
    return results
