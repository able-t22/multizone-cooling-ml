"""Evaluate thermal-delta generalization to unseen workload scenarios.

Training uses only the simulator's ordinary slowly-changing workload process.
Testing uses four deliberately shifted workload patterns. Results are synthetic
simulator evidence and do not establish real-world generalization.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from generate_dataset import generate_run
from thermal_sim import ThermalSimulator

TEMPS = [f"temperature_zone_{i}" for i in range(1, 4)]
FANS = [f"fan_{i}_rpm" for i in range(1, 4)]
FAN_LAGS = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
WORK = [f"workload_zone_{i}" for i in range(1, 4)]
FEATURES = TEMPS + FANS + FAN_LAGS + WORK + ["ambient_temperature"]
TARGETS = [f"delta_temperature_zone_{i}" for i in range(1, 4)]
SCENARIOS = ("burst", "ramp", "alternating", "zone_shift")


def _scenario_workload(name: str, step: int, steps: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array([0.35, 0.42, 0.30], dtype=float)
    if name == "burst":
        heat = base.copy()
        if steps // 4 <= step < steps // 4 + 35:
            heat += np.array([0.65, 0.45, 0.75])
        if steps // 2 <= step < steps // 2 + 25:
            heat += np.array([0.35, 0.70, 0.40])
    elif name == "ramp":
        heat = base + 0.65 * (step / max(1, steps - 1))
    elif name == "alternating":
        phase = (step // 20) % 2
        heat = base + (np.array([0.65, 0.15, 0.55]) if phase else np.array([0.05, 0.60, 0.20]))
    elif name == "zone_shift":
        phase = (step // max(1, steps // 3)) % 3
        heat = base.copy()
        heat[phase] += 0.75
    else:
        raise ValueError(f"unknown scenario: {name}")
    return np.clip(heat + rng.normal(0, 0.015, size=3), 0.1, 1.2)


def generate_scenario_run(run_id: int, seed: int, steps: int, scenario: str) -> list[dict]:
    sim = ThermalSimulator(seed=seed)
    rng = np.random.default_rng(seed + 100)
    pwm = rng.uniform(35, 65, size=3)
    rows = []
    for step in range(steps):
        if step % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, size=3), 20, 95)
        workload = _scenario_workload(scenario, step, steps, rng)
        previous = sim.temp.copy()
        row = sim.step(pwm, workload)
        # Use the simulator's latent plant state for the next-state target;
        # input temperatures remain the same noisy sensor observations as the
        # other benchmark datasets.
        row["run_id"] = run_id
        row["scenario"] = scenario
        row.update({TARGETS[i]: float(sim.temp[i] - previous[i]) for i in range(3)})
        rows.append(row)
    return rows


def build_datasets(runs: int, steps: int, seed: int):
    if runs < 12:
        raise ValueError("runs must be at least 12")
    if steps < 100:
        raise ValueError("steps must be at least 100")
    train_rows = []
    for run_id in range(runs):
        rows = generate_run(run_id, seed + run_id, steps=steps)
        for index, row in enumerate(rows):
            row["scenario"] = "ordinary_train"
            row[TARGETS[0]] = rows[index + 1]["temperature_zone_1"] - row["temperature_zone_1"] if index + 1 < len(rows) else np.nan
            row[TARGETS[1]] = rows[index + 1]["temperature_zone_2"] - row["temperature_zone_2"] if index + 1 < len(rows) else np.nan
            row[TARGETS[2]] = rows[index + 1]["temperature_zone_3"] - row["temperature_zone_3"] if index + 1 < len(rows) else np.nan
        train_rows.extend(rows[:-1])
    test_rows = []
    for scenario_index, scenario in enumerate(SCENARIOS):
        for run_offset in range(max(2, runs // 5)):
            run_id = 100000 + scenario_index * 10000 + run_offset
            test_rows.extend(generate_scenario_run(run_id, seed + 50000 + scenario_index * 1000 + run_offset, steps, scenario))
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)


def evaluate(runs: int = 50, steps: int = 500, seed: int = 2026, output_dir: str = "data/experiments/scenario_generalization"):
    train, test = build_datasets(runs, steps, seed)
    x_train = train[FEATURES].to_numpy(float)
    y_train = train[TARGETS].to_numpy(float)
    scaler = StandardScaler().fit(x_train)
    model = Ridge(alpha=1.0).fit(scaler.transform(x_train), y_train)
    predictions = model.predict(scaler.transform(test[FEATURES].to_numpy(float)))
    truth = test[TARGETS].to_numpy(float)
    results = {}
    for scenario in SCENARIOS:
        mask = test["scenario"].to_numpy() == scenario
        results[scenario] = {
            "runs": int(test.loc[mask, "run_id"].nunique()),
            "samples": int(mask.sum()),
            "ridge_mae_degC_per_step": float(mean_absolute_error(truth[mask], predictions[mask])),
            "ridge_rmse_degC_per_step": float(mean_squared_error(truth[mask], predictions[mask]) ** 0.5),
            "zero_delta_baseline_mae_degC_per_step": float(mean_absolute_error(truth[mask], np.zeros_like(truth[mask]))),
        }
    payload = {
        "experiment": {
            "name": "unseen_workload_scenario_generalization",
            "seed": seed, "training_runs": runs, "test_runs_per_scenario": max(2, runs // 5),
            "steps_per_run": steps, "training_distribution": "ordinary slowly changing workloads",
            "held_out_scenarios": list(SCENARIOS), "split": "entire scenario families held out from training",
            "simulator_only": True,
        },
        "training": {"runs": runs, "samples": int(len(train)), "feature_count": len(FEATURES)},
        "results": results,
        "limitations": [
            "Synthetic simulator only; no real cooling-system telemetry.",
            "Scenario patterns are designed stress tests, not measured production workloads.",
            "Sensor noise and simulator parameters may not represent deployed hardware.",
            "The zero-delta baseline is a simple reference, not a production controller.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "scenario_generalization_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# Unseen workload scenario generalization", "", "Synthetic simulator evidence only.", "",
             "| Held-out scenario | Runs | Samples | Ridge MAE | Ridge RMSE | Zero-delta MAE |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, item in results.items():
        lines.append(f"| {name} | {item['runs']} | {item['samples']} | {item['ridge_mae_degC_per_step']:.6f} | {item['ridge_rmse_degC_per_step']:.6f} | {item['zero_delta_baseline_mae_degC_per_step']:.6f} |")
    lines += ["", "## Limitations", *[f"- {item}" for item in payload["limitations"]], ""]
    (out / "scenario_generalization_report.md").write_text("\n".join(lines))
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="data/experiments/scenario_generalization")
    args = parser.parse_args()
    result = evaluate(args.runs, args.steps, args.seed, args.out)
    for name, item in result["results"].items():
        print(f"{name}: MAE={item['ridge_mae_degC_per_step']:.6f}, RMSE={item['ridge_rmse_degC_per_step']:.6f}")


if __name__ == "__main__":
    main()
