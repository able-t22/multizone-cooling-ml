"""Generate independent simulated experimental runs and save a legacy-compatible CSV.

The thermal simulator uses normalized PWM in [0, 1] and returns a structured
state. This module deliberately preserves the original dataset-generation
interface: PWM columns remain percentages, workload columns retain their
legacy names, and each step is flattened into the schema consumed by
prepare_data.py, train_model.py, and the existing evaluation scripts.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.thermal_sim_advanced import ThermalSimulator
except ModuleNotFoundError:  # Support direct execution as a script.
    from thermal_sim_advanced import ThermalSimulator


def generate_run(run_id, seed, steps=600):
    sim = ThermalSimulator(seed=seed)

    # Preserve the original fault-injection cadence while using the new
    # simulator's explicit fault API.
    failed_fan = -1
    if run_id % 5 == 0:
        failed_fan = int(np.random.default_rng(seed + 900).integers(0, 3))
        sim.set_fan_failure(failed_fan, mode="stall")

    rows = []
    rng = np.random.default_rng(seed + 100)
    pwm = rng.uniform(35, 65, size=3)
    # The new simulator defines normalized workload in [0, 1].
    heat = rng.uniform(0.25, 0.8, size=3)
    previous_rpm = np.zeros(3, dtype=float)

    for k in range(steps):
        if k % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, size=3), 20, 95)
        if k % 70 == 0:
            heat = rng.uniform(0.2, 1.0, size=3)

        state = sim.step(pwm / 100.0, heat)
        rpm = state["fan_rpm"]
        normalized_rpm = rpm / np.asarray(sim.config.fan_max_rpm, dtype=float)
        fan_power = float(np.sum(0.8 + 7.0 * normalized_rpm**3))
        fault_status = int(failed_fan >= 0)

        row = {
            "timestamp": k * sim.config.dt,
            "temperature_zone_1": state["measured_temperatures"][0],
            "temperature_zone_2": state["measured_temperatures"][1],
            "temperature_zone_3": state["measured_temperatures"][2],
            "fan_1_pwm": pwm[0],
            "fan_2_pwm": pwm[1],
            "fan_3_pwm": pwm[2],
            "fan_1_rpm": rpm[0],
            "fan_2_rpm": rpm[1],
            "fan_3_rpm": rpm[2],
            "fan_1_rpm_lag1": previous_rpm[0],
            "fan_2_rpm_lag1": previous_rpm[1],
            "fan_3_rpm_lag1": previous_rpm[2],
            "workload_zone_1": heat[0],
            "workload_zone_2": heat[1],
            "workload_zone_3": heat[2],
            "ambient_temperature": state["ambient_temperature"],
            "fan_power": fan_power,
            "fault_status": fault_status,
            "failed_fan": failed_fan,
            "run_id": run_id,
        }
        rows.append(row)
        previous_rpm = rpm.copy()

    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", default="data/raw/simulation_dataset.csv")
    args = parser.parse_args()

    if args.runs <= 0 or args.steps <= 0:
        parser.error("--runs and --steps must both be positive")

    all_rows = []
    for run_id in range(args.runs):
        all_rows.extend(
            generate_run(run_id, seed=1000 + run_id, steps=args.steps)
        )

    df = pd.DataFrame(all_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(
        f"Saved {len(df):,} rows from {args.runs} independent runs to {args.out}"
    )
    print(df.head())


if __name__ == "__main__":
    main()
