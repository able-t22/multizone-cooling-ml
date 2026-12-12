"""A simple, configurable 3-zone / 3-fan thermal simulation.

This is a synthetic plant for algorithm development, not a validated physical model.
Temperatures are in degC, RPM is revolutions/minute, heat_load is a normalized input.
"""
from dataclasses import dataclass
import numpy as np

@dataclass
class SimConfig:
    n_zones: int = 3
    n_fans: int = 3
    dt: float = 1.0
    ambient_min: float = 20.0
    ambient_max: float = 32.0
    max_rpm: float = 3000.0
    sensor_noise_std: float = 0.12
    rpm_time_constant: float = 4.0
    thermal_time_constant: float = 100.0

    def __post_init__(self):
        if self.n_zones != 3 or self.n_fans != 3:
            raise ValueError("the current thermal plant supports exactly three zones and three fans")
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("dt must be finite and positive")
        if (
            not np.isfinite(self.ambient_min)
            or not np.isfinite(self.ambient_max)
            or self.ambient_min >= self.ambient_max
        ):
            raise ValueError("ambient bounds must be finite and ambient_min < ambient_max")
        for name, value in (
            ("max_rpm", self.max_rpm),
            ("rpm_time_constant", self.rpm_time_constant),
            ("thermal_time_constant", self.thermal_time_constant),
        ):
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not np.isfinite(self.sensor_noise_std) or self.sensor_noise_std < 0:
            raise ValueError("sensor_noise_std must be finite and non-negative")


class ThermalSimulator:
    def __init__(self, seed=1, config=None):
        self.cfg = config or SimConfig()
        self.rng = np.random.default_rng(seed)
        # Rows = zones; columns = fans. Positive values cool a zone.
        # Some cross-zone terms are deliberately weaker and one can be negative
        # to represent a possible recirculation / airflow interaction.
        self.fan_effect = np.array([
            [0.105, 0.025, -0.008],
            [0.018, 0.110, 0.022],
            [0.012, 0.020, 0.100],
        ], dtype=float)
        self.heat_gain = np.array([0.20, 0.19, 0.21])
        self.ambient = float(self.rng.uniform(
            self.cfg.ambient_min, self.cfg.ambient_max))
        self.temp = np.full(3, self.ambient + 3.0)
        self.rpm = np.zeros(3)
        self.prev_rpm = np.zeros(3)
        self.fault_fan = -1
        self.fault_status = 0
        self.t = 0

    def measure_temperatures(self):
        """Return the current sensor observation without exposing plant state."""
        return self.temp + self.rng.normal(
            0.0, self.cfg.sensor_noise_std, size=self.cfg.n_zones
        )

    def step(self, pwm, heat_load):
        pwm = np.clip(np.asarray(pwm, dtype=float), 0.0, 100.0)
        heat_load = np.clip(np.asarray(heat_load, dtype=float), 0.0, 1.5)
        self.prev_rpm = self.rpm.copy()

        desired_rpm = self.cfg.max_rpm * pwm / 100.0
        if self.fault_fan >= 0:
            desired_rpm[self.fault_fan] = 0.0

        alpha = self.cfg.dt / max(self.cfg.rpm_time_constant, self.cfg.dt)
        self.rpm += alpha * (desired_rpm - self.rpm)
        self.rpm = np.clip(self.rpm, 0.0, self.cfg.max_rpm)

        normalized_rpm = self.rpm / self.cfg.max_rpm
        # Natural heat loss toward ambient, internal heat generation,
        # and fan-induced cooling / cross-zone airflow effects.
        natural_loss = (self.temp - self.ambient) / self.cfg.thermal_time_constant
        fan_cooling = self.fan_effect @ normalized_rpm
        heating = self.heat_gain * heat_load
        dtemp = heating - natural_loss - fan_cooling
        self.temp = self.temp + self.cfg.dt * dtemp

        measured = self.measure_temperatures()
        fan_power = float(np.sum(0.8 + 7.0 * normalized_rpm**3))
        row = {
            "timestamp": self.t * self.cfg.dt,
            "temperature_zone_1": measured[0],
            "temperature_zone_2": measured[1],
            "temperature_zone_3": measured[2],
            "fan_1_pwm": pwm[0], "fan_2_pwm": pwm[1], "fan_3_pwm": pwm[2],
            "fan_1_rpm": self.rpm[0], "fan_2_rpm": self.rpm[1],
            "fan_3_rpm": self.rpm[2],
            "fan_1_rpm_lag1": self.prev_rpm[0],
            "fan_2_rpm_lag1": self.prev_rpm[1],
            "fan_3_rpm_lag1": self.prev_rpm[2],
            "workload_zone_1": heat_load[0],
            "workload_zone_2": heat_load[1],
            "workload_zone_3": heat_load[2],
            "ambient_temperature": self.ambient,
            "fan_power": fan_power,
            "fault_status": self.fault_status,
            "failed_fan": self.fault_fan,
        }
        self.t += 1
        return row
