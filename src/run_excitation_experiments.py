
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.thermal_sim_advanced import ThermalSimulator, SimConfig
    from src.excitation import FanExcitation, ExcitationConfig
except ModuleNotFoundError:  # Support direct execution as a script.
    from thermal_sim_advanced import ThermalSimulator, SimConfig
    from excitation import FanExcitation, ExcitationConfig


OUTPUT_DIR = Path("data/experiments/excitation")


def run_experiment(
    experiment_name,
    pwm_signals,
    seed=42,
    workloads=None,
    ambient_temperature=25.0,
):
    """Run an excitation signal through the thermal simulator."""

    sim_config = SimConfig(seed=seed)
    sim = ThermalSimulator(sim_config, seed=seed)

    if workloads is None:
        workloads = np.array([0.5, 0.5, 0.5])

    records = []

    for step, pwm in enumerate(pwm_signals):

        state = sim.step(
            fan_pwm=pwm,
            workloads=workloads,
            ambient_temperature=ambient_temperature,
        )

        record = {
            "experiment": experiment_name,
            "run_id": experiment_name,
            "timestamp": state["time"],
            "step": step,
            "ambient_temperature": state["ambient_temperature"],
        }

        for i in range(3):

            zone = i + 1
            fan = i + 1

            record[f"fan_{fan}_pwm"] = pwm[i]

            record[f"fan_{fan}_rpm"] = state["fan_rpm"][i]

            record[f"measured_fan_{fan}_rpm"] = (
                state["measured_fan_rpm"][i]
            )

            record[f"workload_zone_{zone}"] = workloads[i]

            record[f"true_temperature_zone_{zone}"] = (
                state["true_temperatures"][i]
            )

            record[f"temperature_zone_{zone}"] = (
                state["measured_temperatures"][i]
            )

            record[f"fan_{fan}_fault"] = (
                state["fault_modes"][i] or "normal"
            )

        records.append(record)

    return pd.DataFrame(records)


def save_experiment(df, experiment_name):

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    filepath = OUTPUT_DIR / f"{experiment_name}.csv"

    df.to_csv(filepath, index=False)

    print(f"Saved: {filepath}")

    return filepath


def run_individual_step_experiments(duration=300, seed=42):

    excitation = FanExcitation(
        ExcitationConfig(seed=seed)
    )

    results = []

    for fan in range(3):

        experiment_name = f"fan_{fan + 1}_step"

        signal = excitation.individual_step_test(
            fan_index=fan,
            duration=duration,
            amplitude=0.8,
        )

        df = run_experiment(
            experiment_name,
            signal,
            seed=seed,
        )

        save_experiment(df, experiment_name)

        results.append(df)

    return results


def run_independent_prbs_experiment(
    duration=3000,
    seed=42,
):

    excitation = FanExcitation(
        ExcitationConfig(seed=seed)
    )

    signal = excitation.independent_prbs(
        duration=duration,
        low=0.2,
        high=0.9,
        dwell_min=10,
        dwell_max=30,
    )

    df = run_experiment(
        "independent_prbs",
        signal,
        seed=seed,
    )

    save_experiment(df, "independent_prbs")

    return df


def run_combined_experiment(
    duration=3000,
    seed=42,
):

    excitation = FanExcitation(
        ExcitationConfig(seed=seed)
    )

    signal = excitation.combined_excitation(
        duration=duration,
        step_duration=300,
        amplitude=0.8,
        low=0.2,
        high=0.9,
    )

    df = run_experiment(
        "combined_excitation",
        signal,
        seed=seed,
    )

    save_experiment(df, "combined_excitation")

    return df


def main():

    parser = argparse.ArgumentParser(
        description="Run multi-zone thermal excitation experiments."
    )

    parser.add_argument(
        "--duration",
        type=int,
        default=3000,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--experiment",
        choices=[
            "step",
            "prbs",
            "combined",
            "all",
        ],
        default="all",
    )

    args = parser.parse_args()

    if args.duration <= 0:
        parser.error("--duration must be positive")

    print("\nMULTI-ZONE THERMAL EXCITATION EXPERIMENTS")
    print("=" * 55)

    if args.experiment in ("step", "all"):

        print("\nRunning individual fan step experiments...")

        run_individual_step_experiments(
            duration=args.duration,
            seed=args.seed,
        )

    if args.experiment in ("prbs", "all"):

        print("\nRunning independent PRBS experiment...")

        run_independent_prbs_experiment(
            duration=args.duration,
            seed=args.seed,
        )

    if args.experiment in ("combined", "all"):

        print("\nRunning combined excitation experiment...")

        run_combined_experiment(
            duration=args.duration,
            seed=args.seed,
        )

    print("\nAll requested experiments completed.")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
