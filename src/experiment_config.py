
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional
import json

import numpy as np

try:
    from src.thermal_sim_advanced import SimConfig
except ModuleNotFoundError:  # Support direct execution as a script.
    from thermal_sim_advanced import SimConfig


@dataclass
class ExperimentScenario:

    name: str

    thermal_tau: tuple = (100.0, 110.0, 95.0)

    heat_gain: tuple = (0.12, 0.14, 0.11)

    thermal_coupling: tuple = (
        (0.105, 0.025, 0.008),
        (0.018, 0.110, 0.022),
        (0.012, 0.020, 0.100),
    )

    fan_zone_delays: tuple = (
        (0.0, 2.0, 3.0),
        (2.0, 0.0, 2.0),
        (3.0, 2.0, 0.0),
    )

    ambient_temperature: float = 25.0

    workloads: tuple = (0.5, 0.5, 0.5)

    initial_temperatures: tuple = (30.0, 30.0, 30.0)

    seed: int = 42

    failure_fan: Optional[int] = None

    failure_mode: Optional[str] = None

    failure_start: Optional[int] = None

    failure_duration: Optional[int] = None

    degradation_factor: float = 0.5

    def __post_init__(self):

        if not self.name:
            raise ValueError("Scenario name cannot be empty")

        if len(self.thermal_tau) != 3:
            raise ValueError("Three thermal time constants required")

        if len(self.heat_gain) != 3:
            raise ValueError("Three heat gains required")

        if len(self.workloads) != 3:
            raise ValueError("Three workloads required")

        if len(self.initial_temperatures) != 3:
            raise ValueError("Three initial temperatures required")

        if np.asarray(self.thermal_coupling).shape != (3, 3):
            raise ValueError("Coupling matrix must be 3x3")

        if np.asarray(self.fan_zone_delays).shape != (3, 3):
            raise ValueError("Delay matrix must be 3x3")

        if any(t <= 0 for t in self.thermal_tau):
            raise ValueError("Thermal time constants must be positive")

        if any(q < 0 or q > 1 for q in self.workloads):
            raise ValueError("Workloads must be between 0 and 1")

        if not 20 <= self.ambient_temperature <= 32:
            raise ValueError("Ambient temperature must be between 20 and 32")

        if self.failure_fan is not None:

            if self.failure_fan not in (0, 1, 2):
                raise ValueError("failure_fan must be 0, 1 or 2")

            if self.failure_mode not in (
                "stall", "coastdown", "degradation"
            ):
                raise ValueError("Invalid failure mode")

            if self.failure_start is None or self.failure_start < 0:
                raise ValueError("Valid failure_start required")

            if self.failure_duration is not None:
                if self.failure_duration <= 0:
                    raise ValueError("Invalid failure duration")

            if not 0 < self.degradation_factor <= 1:
                raise ValueError("Invalid degradation factor")

    def to_sim_config(self):

        return SimConfig(
            seed=self.seed,
            ambient_temperature=self.ambient_temperature,
            thermal_tau=self.thermal_tau,
            heat_gain=self.heat_gain,
            thermal_coupling=self.thermal_coupling,
            fan_zone_delays=self.fan_zone_delays,
            initial_temperatures=self.initial_temperatures,
        )


class ScenarioManager:

    def __init__(self, seed=42):

        self.seed = seed
        self.scenarios = {}

    def add(self, scenario):

        if scenario.name in self.scenarios:
            raise ValueError("Scenario already exists")

        self.scenarios[scenario.name] = scenario

    def get(self, name):

        if name not in self.scenarios:
            raise KeyError(f"Unknown scenario: {name}")

        return self.scenarios[name]

    def list_scenarios(self):

        return list(self.scenarios.keys())

    def generate_default_scenarios(self):

        self.add(
            ExperimentScenario(
                name="baseline",
                seed=self.seed,
            )
        )

        self.add(
            ExperimentScenario(
                name="high_thermal_coupling",
                thermal_coupling=(
                    (0.15, 0.06, 0.03),
                    (0.05, 0.16, 0.06),
                    (0.03, 0.05, 0.15),
                ),
                seed=self.seed + 1,
            )
        )

        self.add(
            ExperimentScenario(
                name="low_thermal_coupling",
                thermal_coupling=(
                    (0.07, 0.01, 0.005),
                    (0.01, 0.075, 0.01),
                    (0.005, 0.01, 0.07),
                ),
                seed=self.seed + 2,
            )
        )

        self.add(
            ExperimentScenario(
                name="high_workload",
                workloads=(0.95, 0.90, 0.95),
                heat_gain=(0.16, 0.18, 0.15),
                seed=self.seed + 3,
            )
        )

        self.add(
            ExperimentScenario(
                name="low_workload",
                workloads=(0.15, 0.20, 0.10),
                seed=self.seed + 4,
            )
        )

        self.add(
            ExperimentScenario(
                name="high_ambient",
                ambient_temperature=32.0,
                seed=self.seed + 5,
            )
        )

        self.add(
            ExperimentScenario(
                name="low_ambient",
                ambient_temperature=20.0,
                seed=self.seed + 6,
            )
        )

        self.add(
            ExperimentScenario(
                name="fan_1_stall",
                failure_fan=0,
                failure_mode="stall",
                failure_start=500,
                failure_duration=200,
                seed=self.seed + 7,
            )
        )

        self.add(
            ExperimentScenario(
                name="fan_2_degradation",
                failure_fan=1,
                failure_mode="degradation",
                failure_start=500,
                failure_duration=300,
                degradation_factor=0.5,
                seed=self.seed + 8,
            )
        )

        self.add(
            ExperimentScenario(
                name="fan_3_coastdown",
                failure_fan=2,
                failure_mode="coastdown",
                failure_start=500,
                failure_duration=200,
                seed=self.seed + 9,
            )
        )

        return self.scenarios

    def save(self, filepath):

        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)

        data = {
            name: asdict(scenario)
            for name, scenario in self.scenarios.items()
        }

        with open(path, "w") as file:
            json.dump(data, file, indent=4)

        print(f"Saved scenarios to {path}")

    def load(self, filepath):

        with open(filepath, "r") as file:
            data = json.load(file)

        self.scenarios = {}

        for name, values in data.items():

            self.add(
                ExperimentScenario(**values)
            )

        return self.scenarios
