
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ExcitationConfig:
    dt: float = 1.0
    max_pwm: float = 1.0
    min_pwm: float = 0.0
    baseline_pwm: float = 0.0
    step_duration: int = 100
    prbs_min_dwell: int = 10
    prbs_max_dwell: int = 30
    seed: Optional[int] = 42

    def __post_init__(self):

        if self.dt <= 0:
            raise ValueError("dt must be positive")

        if not 0 <= self.min_pwm < self.max_pwm <= 1:
            raise ValueError("Invalid PWM limits")

        if not self.min_pwm <= self.baseline_pwm <= self.max_pwm:
            raise ValueError("Invalid baseline PWM")

        if self.step_duration <= 0:
            raise ValueError("step_duration must be positive")

        if self.prbs_min_dwell <= 0:
            raise ValueError("Minimum dwell must be positive")

        if self.prbs_max_dwell < self.prbs_min_dwell:
            raise ValueError("Invalid dwell range")


class FanExcitation:

    """
    Independent excitation signal generator for a
    three-fan, three-zone thermal system.
    """

    def __init__(
        self,
        config: Optional[ExcitationConfig] = None,
        seed: Optional[int] = None,
    ):

        self.config = config or ExcitationConfig()

        if seed is None:
            seed = self.config.seed

        self.rng = np.random.default_rng(seed)

    # --------------------------------------------------------
    # 1. INDIVIDUAL FAN STEP TEST
    # --------------------------------------------------------

    def individual_step_test(
        self,
        fan_index: int,
        duration: int,
        amplitude: float = 0.8,
        baseline: Optional[float] = None,
        start_step: int = 0,
    ):

        if fan_index not in (0, 1, 2):
            raise ValueError("fan_index must be 0, 1 or 2")

        if duration <= 0 or start_step < 0:
            raise ValueError("Invalid duration or start_step")

        if baseline is None:
            baseline = self.config.baseline_pwm

        self._validate_pwm(amplitude)
        self._validate_pwm(baseline)

        signal = np.full(
            (duration, 3),
            baseline,
            dtype=float,
        )

        signal[start_step:, fan_index] = amplitude

        return signal

    # --------------------------------------------------------
    # 2. SEQUENTIAL INDIVIDUAL FAN STEP TESTS
    # --------------------------------------------------------

    def sequential_step_tests(
        self,
        steps_per_fan: int = 150,
        amplitude: float = 0.8,
        baseline: Optional[float] = None,
    ):

        if steps_per_fan <= 0:
            raise ValueError("steps_per_fan must be positive")

        if baseline is None:
            baseline = self.config.baseline_pwm

        signals = []

        for fan in range(3):

            signal = np.full(
                (steps_per_fan, 3),
                baseline,
                dtype=float,
            )

            signal[:, fan] = amplitude

            signals.append(signal)

        return np.vstack(signals)

    # --------------------------------------------------------
    # 3. PSEUDO-RANDOM BINARY SEQUENCE (PRBS)
    # --------------------------------------------------------

    def prbs(
        self,
        duration: int,
        low: float = 0.2,
        high: float = 0.9,
        dwell_min: Optional[int] = None,
        dwell_max: Optional[int] = None,
    ):

        if duration <= 0:
            raise ValueError("duration must be positive")

        self._validate_pwm(low)
        self._validate_pwm(high)

        if low >= high:
            raise ValueError("low must be smaller than high")

        if dwell_min is None:
            dwell_min = self.config.prbs_min_dwell

        if dwell_max is None:
            dwell_max = self.config.prbs_max_dwell

        if dwell_min <= 0 or dwell_max < dwell_min:
            raise ValueError("Invalid dwell limits")

        signal = np.empty(duration, dtype=float)

        position = 0

        while position < duration:

            level = self.rng.choice([low, high])

            dwell = int(
                self.rng.integers(
                    dwell_min,
                    dwell_max + 1,
                )
            )

            end = min(position + dwell, duration)

            signal[position:end] = level

            position = end

        return signal

    # --------------------------------------------------------
    # 4. INDEPENDENT MULTI-FAN PRBS
    # --------------------------------------------------------

    def independent_prbs(
        self,
        duration: int,
        low: float = 0.2,
        high: float = 0.9,
        dwell_min: Optional[int] = None,
        dwell_max: Optional[int] = None,
    ):

        if duration <= 0:
            raise ValueError("duration must be positive")

        signals = np.column_stack([
            self.prbs(
                duration,
                low,
                high,
                dwell_min,
                dwell_max,
            )
            for _ in range(3)
        ])

        return signals

    # --------------------------------------------------------
    # 5. COMBINED EXCITATION
    # --------------------------------------------------------

    def combined_excitation(
        self,
        duration: int,
        step_duration: int = 100,
        amplitude: float = 0.8,
        low: float = 0.2,
        high: float = 0.9,
        baseline: Optional[float] = None,
    ):

        if duration <= 0 or step_duration <= 0:
            raise ValueError("Durations must be positive")

        if baseline is None:
            baseline = self.config.baseline_pwm

        self._validate_pwm(amplitude)
        self._validate_pwm(baseline)

        signals = []

        # Reserve initial segments for individual fan tests.
        for fan in range(3):

            segment_length = min(
                step_duration,
                duration - sum(len(x) for x in signals),
            )

            if segment_length <= 0:
                break

            segment = np.full(
                (segment_length, 3),
                baseline,
                dtype=float,
            )

            segment[:, fan] = amplitude

            signals.append(segment)

        remaining = duration - sum(
            len(x) for x in signals
        )

        if remaining > 0:

            signals.append(
                self.independent_prbs(
                    duration=remaining,
                    low=low,
                    high=high,
                )
            )

        return np.vstack(signals)

    # --------------------------------------------------------
    # 6. INPUT VALIDATION
    # --------------------------------------------------------

    def _validate_pwm(self, value):

        if not np.isfinite(value):
            raise ValueError("PWM must be finite")

        if not (
            self.config.min_pwm
            <= value
            <= self.config.max_pwm
        ):
            raise ValueError("PWM outside configured limits")
