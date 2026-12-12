"""Integrated tachometer-aware, safety-constrained cooling control step."""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable
import numpy as np
from numpy.typing import ArrayLike, NDArray

from mpc import MPCResult, select_mpc_sequence
from tachometer import TachometerMonitor


@dataclass(frozen=True)
class ControlStepResult:
    fan_command: NDArray[np.float64] | None
    faulted_fans: tuple[bool, ...]
    mpc: MPCResult


class SafetyAwareCoolingController:
    """Combine tachometer fault isolation with constrained finite-candidate MPC.

    Candidate sequences that command a latched-fault fan are removed. The
    fallback is forced to zero on faulted fans and independently checked by
    the MPC safety constraints. If neither candidates nor fallback are safe,
    fan_command is None and an external hardware-safe fallback is required.
    """

    def __init__(self, tachometer: TachometerMonitor) -> None:
        self.tachometer = tachometer

    def step(
        self,
        commanded_pwm: ArrayLike,
        measured_rpm: ArrayLike,
        candidate_sequences: ArrayLike,
        *,
        rollout: Callable[[NDArray[np.float64], NDArray[np.bool_]], ArrayLike],
        temperature_limits: ArrayLike,
        target_temperatures: ArrayLike,
        fallback_sequence: ArrayLike,
        energy_weight: float = 0.01,
        smoothness_weight: float = 0.001,
        uncertainty_margin: ArrayLike = 0.0,
    ) -> ControlStepResult:
        status = self.tachometer.update(commanded_pwm, measured_rpm)
        faulted = np.asarray(status.faulted, dtype=bool)
        candidates = np.asarray(candidate_sequences, dtype=np.float64)
        fallback = np.asarray(fallback_sequence, dtype=np.float64)
        if candidates.ndim != 3 or candidates.shape[2] != faulted.size:
            raise ValueError("candidate sequence fan dimension must match tachometer")
        if fallback.shape != candidates.shape[1:]:
            raise ValueError("fallback sequence shape must match candidate horizon and fans")

        if np.any(faulted):
            # Keep only sequences that do not request a failed fan.
            usable = np.all(np.abs(candidates[:, :, faulted]) <= 1e-12, axis=(1, 2))
            candidates = candidates[usable]
        fallback = fallback.copy()
        fallback[:, faulted] = 0.0

        if candidates.shape[0] == 0:
            # A single zero-command candidate makes the fallback path explicit.
            candidates = fallback[np.newaxis, :, :]

        mpc_result = select_mpc_sequence(
            candidates,
            rollout=lambda sequence: rollout(sequence, faulted.copy()),
            temperature_limits=temperature_limits,
            target_temperatures=target_temperatures,
            fallback_sequence=fallback,
            energy_weight=energy_weight,
            smoothness_weight=smoothness_weight,
            uncertainty_margin=uncertainty_margin,
        )
        action = None if mpc_result.sequence is None else mpc_result.sequence[0].copy()
        return ControlStepResult(
            fan_command=action,
            faulted_fans=tuple(bool(value) for value in faulted),
            mpc=mpc_result,
        )
