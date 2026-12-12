
"""Run all configured thermal scenarios and save individual datasets."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from src.experiment_config import ScenarioManager
    from src.thermal_sim_advanced import ThermalSimulator
except ModuleNotFoundError:  # Support direct execution as a script.
    from experiment_config import ScenarioManager
    from thermal_sim_advanced import ThermalSimulator


OUTPUT_DIR = Path("data/experiments/scenarios")


def generate_fan_inputs(rng, step, hold_steps=40):
    """Generate independent, reproducible fan excitation signals."""
    if step % hold_steps == 0:
        generate_fan_inputs.values = rng.choice(
            [0.25, 0.55, 0.85], size=3
        )
    return generate_fan_inputs.values.copy()


def run_scenario(scenario, duration):
    rng = np.random.default_rng(scenario.seed + 1000)
    simulator = ThermalSimulator(
        config=scenario.to_sim_config(),
        seed=scenario.seed,
    )

    rows = []
    failure_activated = False

    for step in range(duration):
        # Activate the configured failure exactly once.
        if (
            scenario.failure_fan is not None
            and scenario.failure_start is not None
            and step == scenario.failure_start
            and not failure_activated
        ):
            simulator.set_fan_failure(
                fan_index=scenario.failure_fan,
                mode=scenario.failure_mode,
                duration_steps=scenario.failure_duration,
                degradation_factor=scenario.degradation_factor,
            )
            failure_activated = True

        fan_pwm = generate_fan_inputs(rng, step)

        state = simulator.step(
            fan_pwm=fan_pwm,
            workloads=list(scenario.workloads),
            ambient_temperature=scenario.ambient_temperature,
        )

        row = {
            "scenario_name": scenario.name,
            "run_id": scenario.name,
            "step": step,
            "time": state["time"],
            "ambient_temperature": state["ambient_temperature"],
        }

        for zone in range(3):
            row[f"workload_zone_{zone + 1}"] = scenario.workloads[zone]
            row[f"true_temperature_zone_{zone + 1}"] = (
                state["true_temperatures"][zone]
            )
            row[f"temperature_zone_{zone + 1}"] = (
                state["measured_temperatures"][zone]
            )

        for fan in range(3):
            row[f"fan_{fan + 1}_pwm"] = state["fan_pwm"][fan]
            row[f"fan_{fan + 1}_rpm"] = state["fan_rpm"][fan]
            row[f"measured_fan_{fan + 1}_rpm"] = (
                state["measured_fan_rpm"][fan]
            )
            row[f"fan_{fan + 1}_fault"] = (
    state["fault_modes"][fan] or "none"
)

        rows.append(row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=3000)
    parser.add_argument(
        "--scenario",
        type=str,
        default="all",
        help="Scenario name or 'all'",
    )
    args = parser.parse_args()

    if args.duration <= 0:
        raise ValueError("Duration must be positive.")

    manager = ScenarioManager()
    manager.load(OUTPUT_DIR / "scenarios.json")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.scenario == "all":
        scenarios = [
            manager.get(name) for name in manager.list_scenarios()
        ]
    else:
        scenarios = [manager.get(args.scenario)]

    summary = []

    for scenario in scenarios:
        print(f"\nRunning scenario: {scenario.name}")

        df = run_scenario(scenario, args.duration)

        output_path = OUTPUT_DIR / f"{scenario.name}.csv"
        df.to_csv(output_path, index=False)

        summary.append({
            "scenario": scenario.name,
            "rows": len(df),
            "columns": len(df.columns),
            "missing_values": int(df.isna().sum().sum()),
            "output_file": str(output_path),
            "temperature_min": float(
                df.filter(regex=r"^temperature_zone_").min().min()
            ),
            "temperature_max": float(
                df.filter(regex=r"^temperature_zone_").max().max()
            ),
        })

        print(f"Saved: {output_path}")
        print(f"Rows: {len(df)} | Columns: {len(df.columns)}")

    summary_path = OUTPUT_DIR / "scenario_run_summary.json"
    with open(summary_path, "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print(f"\nSummary saved: {summary_path}")
    print(f"Completed {len(scenarios)} scenario(s).")


if __name__ == "__main__":
    main()
