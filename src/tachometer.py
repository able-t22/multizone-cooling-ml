"""Debounced fan command-versus-tachometer fault monitoring."""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class TachometerStatus:
    faulted: tuple[bool, ...]
    mismatch_counts: tuple[int, ...]
    healthy_counts: tuple[int, ...]


class TachometerMonitor:
    """Detect fans that fail to achieve expected RPM after a command.

    The monitor uses a minimum commanded PWM, a measured/expected RPM ratio,
    and consecutive-sample debounce. Faults clear only after a separate
    healthy-sample debounce to avoid rapid state flapping.
    """

    def __init__(
        self,
        n_fans: int,
        *,
        max_rpm: float = 3000.0,
        minimum_command_pwm: float = 20.0,
        minimum_rpm_ratio: float = 0.5,
        fault_debounce: int = 3,
        recovery_debounce: int = 5,
    ) -> None:
        if n_fans < 1 or max_rpm <= 0 or not np.isfinite(max_rpm):
            raise ValueError("n_fans and max_rpm must be positive")
        if not 0 <= minimum_command_pwm <= 100:
            raise ValueError("minimum_command_pwm must be in [0, 100]")
        if not 0 < minimum_rpm_ratio <= 1:
            raise ValueError("minimum_rpm_ratio must be in (0, 1]")
        if fault_debounce < 1 or recovery_debounce < 1:
            raise ValueError("debounce counts must be positive")
        self.n_fans = int(n_fans)
        self.max_rpm = float(max_rpm)
        self.minimum_command_pwm = float(minimum_command_pwm)
        self.minimum_rpm_ratio = float(minimum_rpm_ratio)
        self.fault_debounce = int(fault_debounce)
        self.recovery_debounce = int(recovery_debounce)
        self._faulted = np.zeros(self.n_fans, dtype=bool)
        self._mismatch = np.zeros(self.n_fans, dtype=int)
        self._healthy = np.zeros(self.n_fans, dtype=int)

    def update(self, commanded_pwm: ArrayLike, measured_rpm: ArrayLike) -> TachometerStatus:
        command = np.asarray(commanded_pwm, dtype=np.float64)
        rpm = np.asarray(measured_rpm, dtype=np.float64)
        if command.shape != (self.n_fans,) or rpm.shape != (self.n_fans,):
            raise ValueError("commanded_pwm and measured_rpm must match n_fans")
        if not np.isfinite(command).all() or not np.isfinite(rpm).all():
            raise ValueError("commands and tachometer readings must be finite")
        if np.any((command < 0) | (command > 100)) or np.any(rpm < 0):
            raise ValueError("PWM must be in [0, 100] and RPM cannot be negative")

        expected = self.max_rpm * command / 100.0
        commanded = command >= self.minimum_command_pwm
        mismatch = commanded & (rpm < expected * self.minimum_rpm_ratio)
        healthy_response = commanded & ~mismatch

        for fan in range(self.n_fans):
            if mismatch[fan]:
                self._mismatch[fan] += 1
                self._healthy[fan] = 0
                if self._mismatch[fan] >= self.fault_debounce:
                    self._faulted[fan] = True
            elif healthy_response[fan]:
                # Recovery requires positive evidence: the fan must be
                # commanded above the diagnostic threshold and meet expected
                # RPM for consecutive samples. An uncommanded fan is unknown,
                # not healthy.
                self._healthy[fan] += 1
                self._mismatch[fan] = 0
                if self._healthy[fan] >= self.recovery_debounce:
                    self._faulted[fan] = False
            else:
                self._healthy[fan] = 0
                self._mismatch[fan] = 0

        return TachometerStatus(
            faulted=tuple(bool(value) for value in self._faulted),
            mismatch_counts=tuple(int(value) for value in self._mismatch),
            healthy_counts=tuple(int(value) for value in self._healthy),
        )
