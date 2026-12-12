
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


# ============================================================
# 1. SIMULATION CONFIGURATION
# ============================================================

@dataclass
class SimConfig:
    """
    Configuration for a three-zone, three-fan thermal system.

    Units:
        Temperature: Celsius
        Time: seconds
        Fan speed: RPM
        Workload: normalized [0, 1]
        Fan command: normalized PWM [0, 1]
        Thermal coupling: degrees Celsius / second
        Heat gain: degrees Celsius / second
    """

    # Simulation
    dt: float = 1.0
    seed: Optional[int] = 42

    # Ambient conditions
    ambient_temperature: float = 25.0
    ambient_min: float = 20.0
    ambient_max: float = 32.0

    # Three-zone thermal characteristics
    thermal_tau: tuple = (100.0, 110.0, 95.0)

    # Heat generation per unit workload
    heat_gain: tuple = (0.12, 0.14, 0.11)

    # Fan-to-zone cooling influence matrix.
    # Rows = zones, columns = fans.
    thermal_coupling: tuple = (
        (0.105, 0.025, 0.008),
        (0.018, 0.110, 0.022),
        (0.012, 0.020, 0.100),
    )

    # Fan-to-zone transport delays in seconds.
    # Rows = zones, columns = fans.
    fan_zone_delays: tuple = (
        (0.0, 2.0, 3.0),
        (2.0, 0.0, 2.0),
        (3.0, 2.0, 0.0),
    )

    # Independent fan characteristics
    fan_max_rpm: tuple = (3000.0, 3000.0, 3000.0)

    fan_tau_accel: tuple = (4.0, 5.0, 4.5)
    fan_tau_decel: tuple = (5.0, 6.0, 5.5)

    fan_tau_startup: tuple = (6.0, 7.0, 6.5)

    startup_threshold_rpm: float = 100.0

    # Initial conditions
    initial_temperatures: tuple = (30.0, 30.0, 30.0)

    # Sensor noise
    temperature_noise_std: float = 0.12
    fan_rpm_noise_std: float = 5.0

    def __post_init__(self):

        if self.dt <= 0:
            raise ValueError("dt must be positive.")

        if not (
            self.ambient_min <= self.ambient_temperature
            <= self.ambient_max
        ):
            raise ValueError(
                "Initial ambient temperature must be within "
                "ambient_min and ambient_max."
            )

        if self.ambient_min >= self.ambient_max:
            raise ValueError(
                "ambient_min must be smaller than ambient_max."
            )

        if len(self.thermal_tau) != 3:
            raise ValueError("Exactly three thermal time constants required.")

        if len(self.heat_gain) != 3:
            raise ValueError("Exactly three heat gain values required.")

        if len(self.initial_temperatures) != 3:
            raise ValueError("Exactly three initial temperatures required.")

        if np.asarray(self.thermal_coupling).shape != (3, 3):
            raise ValueError(
                "thermal_coupling must be a 3x3 matrix."
            )

        if np.asarray(self.fan_zone_delays).shape != (3, 3):
            raise ValueError(
                "fan_zone_delays must be a 3x3 matrix."
            )

        fan_parameters = (
            self.fan_max_rpm,
            self.fan_tau_accel,
            self.fan_tau_decel,
            self.fan_tau_startup,
        )

        if any(len(values) != 3 for values in fan_parameters):
            raise ValueError(
                "Each fan parameter must contain exactly three values."
            )

        if any(t <= 0 for t in self.thermal_tau):
            raise ValueError("Thermal time constants must be positive.")

        for values in (
            self.fan_tau_accel,
            self.fan_tau_decel,
            self.fan_tau_startup,
            self.fan_max_rpm,
        ):
            if any(value <= 0 for value in values):
                raise ValueError("Fan parameters must be positive.")

        if any(value < 0 for value in self.heat_gain):
            raise ValueError("Heat gains cannot be negative.")

        if np.any(np.asarray(self.thermal_coupling) < 0):
            raise ValueError(
                "Thermal cooling coefficients cannot be negative."
            )

        if np.any(np.asarray(self.fan_zone_delays) < 0):
            raise ValueError("Fan delays cannot be negative.")

        if self.temperature_noise_std < 0:
            raise ValueError("Temperature noise cannot be negative.")

        if self.fan_rpm_noise_std < 0:
            raise ValueError("Fan RPM noise cannot be negative.")

        if self.startup_threshold_rpm < 0:
            raise ValueError(
                "Startup threshold cannot be negative."
            )


# ============================================================
# 2. THERMAL SIMULATOR
# ============================================================

class ThermalSimulator:
    """
    Three-zone, three-fan thermal simulation environment.

    Input:
        fan_pwm: Three normalized fan commands [0, 1].
        workloads: Three normalized workloads [0, 1].
        ambient_temperature: Optional ambient temperature.

    Output:
        Dictionary containing true temperatures, measured
        temperatures, actual RPM, measured RPM and fault states.
    """

    def __init__(
        self,
        config: Optional[SimConfig] = None,
        seed: Optional[int] = None,
    ):

        self.config = config or SimConfig()

        if seed is None:
            seed = self.config.seed

        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.thermal_tau = np.asarray(
            self.config.thermal_tau, dtype=float
        )

        self.heat_gain = np.asarray(
            self.config.heat_gain, dtype=float
        )

        self.thermal_coupling = np.asarray(
            self.config.thermal_coupling, dtype=float
        )

        self.fan_zone_delays = np.asarray(
            self.config.fan_zone_delays, dtype=float
        )

        self.fan_max_rpm = np.asarray(
            self.config.fan_max_rpm, dtype=float
        )

        self.fan_tau_accel = np.asarray(
            self.config.fan_tau_accel, dtype=float
        )

        self.fan_tau_decel = np.asarray(
            self.config.fan_tau_decel, dtype=float
        )

        self.fan_tau_startup = np.asarray(
            self.config.fan_tau_startup, dtype=float
        )

        # Convert delays into integer simulation steps.
        self.delay_steps = np.rint(
            self.fan_zone_delays / self.config.dt
        ).astype(int)

        max_delay = int(np.max(self.delay_steps))

        self._rpm_history = deque(
            [
                np.zeros(3, dtype=float)
                for _ in range(max_delay + 1)
            ],
            maxlen=max_delay + 1,
        )

        self.reset(seed=seed)

    # --------------------------------------------------------
    # 3. RESET SIMULATION
    # --------------------------------------------------------

    def reset(
        self,
        seed: Optional[int] = None,
        initial_temperatures: Optional[tuple] = None,
    ):
        """
        Reset the simulator to its initial condition.
        """

        if seed is not None:
            self.seed = seed

        if self.seed is not None:
            self.rng = np.random.default_rng(self.seed)

        if initial_temperatures is None:
            initial_temperatures = self.config.initial_temperatures

        temperatures = np.asarray(
            initial_temperatures, dtype=float
        )

        if temperatures.shape != (3,):
            raise ValueError(
                "initial_temperatures must contain three values."
            )

        self.true_temp = temperatures.copy()

        self.measured_temp = (
            self.true_temp
            + self.rng.normal(
                0,
                self.config.temperature_noise_std,
                size=3,
            )
        )

        self.fan_rpm = np.zeros(3, dtype=float)

        self.measured_fan_rpm = np.zeros(3, dtype=float)

        self.fan_pwm = np.zeros(3, dtype=float)

        self.workloads = np.zeros(3, dtype=float)

        self.ambient_temperature = (
            self.config.ambient_temperature
        )

        self.time = 0.0
        self.step_count = 0

        self._rpm_history.clear()

        max_delay = int(np.max(self.delay_steps))

        for _ in range(max_delay + 1):
            self._rpm_history.append(
                np.zeros(3, dtype=float)
            )

        # One independent fault state per fan.
        self.faults = [
            {
                "mode": None,
                "remaining_steps": None,
                "degradation_factor": 1.0,
            }
            for _ in range(3)
        ]

        return self.get_state()

    # --------------------------------------------------------
    # 4. FAN FAILURE MANAGEMENT
    # --------------------------------------------------------

    def set_fan_failure(
        self,
        fan_index: int,
        mode: str = "stall",
        duration_steps: Optional[int] = None,
        degradation_factor: float = 0.5,
    ):
        """
        Activate a fault on a fan.

        fan_index:
            Zero-based index: 0, 1, or 2.

        mode:
            'stall'       -> immediate RPM shutdown.
            'coastdown'   -> gradual RPM reduction.
            'degradation' -> reduced achievable RPM.

        duration_steps:
            Number of simulation steps before automatic recovery.
            None means indefinite failure.

        degradation_factor:
            Achievable RPM fraction during degradation.
        """

        self._validate_fan_index(fan_index)

        if mode not in ("stall", "coastdown", "degradation"):
            raise ValueError("Unsupported fan failure mode.")

        if duration_steps is not None:
            if not isinstance(duration_steps, (int, np.integer)):
                raise ValueError(
                    "duration_steps must be an integer or None."
                )

            if duration_steps <= 0:
                raise ValueError(
                    "duration_steps must be positive."
                )

        if not 0 < degradation_factor <= 1:
            raise ValueError(
                "degradation_factor must be in (0, 1]."
            )

        self.faults[fan_index] = {
            "mode": mode,
            "remaining_steps": duration_steps,
            "degradation_factor": degradation_factor,
        }

        # A sudden stall represents an immediate mechanical stop.
        if mode == "stall":
            self.fan_rpm[fan_index] = 0.0

    def recover_fan(self, fan_index: int):
        """
        Manually recover a fan from failure.
        """

        self._validate_fan_index(fan_index)

        self.faults[fan_index] = {
            "mode": None,
            "remaining_steps": None,
            "degradation_factor": 1.0,
        }

    @staticmethod
    def _validate_fan_index(fan_index: int):

        if fan_index not in (0, 1, 2):
            raise ValueError(
                "fan_index must be 0, 1 or 2."
            )

    def _update_fault_timers(self):

        for fault in self.faults:

            remaining = fault["remaining_steps"]

            if remaining is not None:

                fault["remaining_steps"] = remaining - 1

                if fault["remaining_steps"] <= 0:

                    fault["mode"] = None
                    fault["remaining_steps"] = None
                    fault["degradation_factor"] = 1.0

    # --------------------------------------------------------
    # 5. INDIVIDUAL FAN DYNAMICS
    # --------------------------------------------------------

    def _update_fans(self, fan_pwm: np.ndarray):
        """
        Update each fan independently using asymmetric
        first-order response dynamics.
        """

        self.fan_pwm = fan_pwm.copy()

        for j in range(3):

            fault = self.faults[j]
            mode = fault["mode"]

            # A stall is an instantaneous stop.
            if mode == "stall":
                self.fan_rpm[j] = 0.0
                continue

            target_rpm = (
                fan_pwm[j] * self.fan_max_rpm[j]
            )

            # Degraded fan cannot reach its normal target.
            if mode == "degradation":

                target_rpm *= fault["degradation_factor"]

            # Coast-down means the fan receives no effective
            # driving command.
            if mode == "coastdown":

                target_rpm = 0.0

            current_rpm = self.fan_rpm[j]

            if target_rpm > current_rpm:

                if current_rpm < self.config.startup_threshold_rpm:

                    tau = self.fan_tau_startup[j]

                else:

                    tau = self.fan_tau_accel[j]

            else:

                tau = self.fan_tau_decel[j]

            # Exact first-order response for a constant target.
            alpha = 1.0 - np.exp(
                -self.config.dt / tau
            )

            self.fan_rpm[j] += (
                alpha * (target_rpm - current_rpm)
            )

            self.fan_rpm[j] = np.clip(
                self.fan_rpm[j],
                0.0,
                self.fan_max_rpm[j],
            )

    # --------------------------------------------------------
    # 6. DELAYED FAN INPUTS
    # --------------------------------------------------------

    def _get_delayed_fan_speeds(self):
        """
        Return a 3x3 matrix containing delayed normalized
        fan speeds for each zone.

        Rows = zones.
        Columns = fans.
        """

        normalized_rpm = (
            self.fan_rpm / self.fan_max_rpm
        )

        self._rpm_history.append(normalized_rpm.copy())

        delayed_speeds = np.zeros((3, 3), dtype=float)

        for zone in range(3):

            for fan in range(3):

                delay = self.delay_steps[zone, fan]

                delayed_speeds[zone, fan] = (
                    self._rpm_history[-(delay + 1)][fan]
                )

        return delayed_speeds

    # --------------------------------------------------------
    # 7. THERMAL DYNAMICS
    # --------------------------------------------------------

    def _update_temperatures(
        self,
        workloads: np.ndarray,
        ambient_temperature: float,
        delayed_speeds: np.ndarray,
    ):
        """
        Update the three true thermal states.

        Uses exact discretization of a first-order thermal
        model under constant inputs during one time step.
        """

        dt = self.config.dt

        # Zone-specific heat generation.
        heat_rate = self.heat_gain * workloads

        # Each zone receives cooling from all three fans.
        cooling_rate = np.sum(
            self.thermal_coupling * delayed_speeds,
            axis=1,
        )

        # Net external heat input.
        net_heat_rate = heat_rate - cooling_rate

        decay = np.exp(
            -dt / self.thermal_tau
        )

        response = 1.0 - decay

        # Exact first-order discretization.
        self.true_temp = (
            ambient_temperature
            + (self.true_temp - ambient_temperature) * decay
            + self.thermal_tau * net_heat_rate * response
        )

        self.measured_temp = (
            self.true_temp
            + self.rng.normal(
                0,
                self.config.temperature_noise_std,
                size=3,
            )
        )

    # --------------------------------------------------------
    # 8. MAIN SIMULATION STEP
    # --------------------------------------------------------

    def step(
        self,
        fan_pwm,
        workloads,
        ambient_temperature: Optional[float] = None,
    ):
        """
        Advance the simulation by one time step.

        Parameters
        ----------
        fan_pwm:
            Three normalized fan commands between 0 and 1.

        workloads:
            Three normalized zone workloads between 0 and 1.

        ambient_temperature:
            Optional ambient temperature in Celsius.
        """

        fan_pwm = np.asarray(fan_pwm, dtype=float)

        workloads = np.asarray(workloads, dtype=float)

        if fan_pwm.shape != (3,):
            raise ValueError(
                "fan_pwm must contain exactly three values."
            )

        if workloads.shape != (3,):
            raise ValueError(
                "workloads must contain exactly three values."
            )

        if not np.all(np.isfinite(fan_pwm)):
            raise ValueError("fan_pwm contains invalid values.")

        if not np.all(np.isfinite(workloads)):
            raise ValueError("workloads contain invalid values.")

        if np.any((fan_pwm < 0) | (fan_pwm > 1)):
            raise ValueError(
                "Fan PWM commands must be between 0 and 1."
            )

        if np.any((workloads < 0) | (workloads > 1)):
            raise ValueError(
                "Workloads must be between 0 and 1."
            )

        if ambient_temperature is None:

            ambient_temperature = (
                self.config.ambient_temperature
            )

        if not np.isfinite(ambient_temperature):
            raise ValueError(
                "Ambient temperature must be finite."
            )

        if not (
            self.config.ambient_min
            <= ambient_temperature
            <= self.config.ambient_max
        ):
            raise ValueError(
                "Ambient temperature is outside the configured range."
            )

        self.ambient_temperature = float(
            ambient_temperature
        )

        self.workloads = workloads.copy()

        # Update fan states.
        self._update_fans(fan_pwm)

        # Apply individual fan-to-zone delays.
        delayed_speeds = self._get_delayed_fan_speeds()

        # Update true and measured temperatures.
        self._update_temperatures(
            workloads,
            self.ambient_temperature,
            delayed_speeds,
        )

        # Generate noisy fan RPM measurements.
        self.measured_fan_rpm = (
            self.fan_rpm
            + self.rng.normal(
                0,
                self.config.fan_rpm_noise_std,
                size=3,
            )
        )

        self.measured_fan_rpm = np.maximum(
            self.measured_fan_rpm,
            0.0,
        )

        # Advance simulation time.
        self.time += self.config.dt
        self.step_count += 1

        # Update fault timers after completing this step.
        self._update_fault_timers()

        return self.get_state()

    # --------------------------------------------------------
    # 9. STATE OUTPUT
    # --------------------------------------------------------

    def get_state(self):
        """
        Return a copy of the current simulation state.
        """

        return {
            "time": self.time,
            "step": self.step_count,

            "true_temperatures": self.true_temp.copy(),

            "measured_temperatures": (
                self.measured_temp.copy()
            ),

            "fan_rpm": self.fan_rpm.copy(),

            "measured_fan_rpm": (
                self.measured_fan_rpm.copy()
            ),

            "fan_pwm": self.fan_pwm.copy(),

            "workloads": self.workloads.copy(),

            "ambient_temperature": (
                self.ambient_temperature
            ),

            "fault_modes": tuple(
                fault["mode"]
                for fault in self.faults
            ),
        }
