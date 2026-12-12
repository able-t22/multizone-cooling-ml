"""Joint workload-shift and fan-failure robustness evaluation.

Train on healthy, ordinary workload runs. Test on the Cartesian product of
four shifted workload families and five fan states (healthy or one failed fan).
All evidence is synthetic and simulator-only.
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from thermal_sim import ThermalSimulator

TEMPS = [f"temperature_zone_{i}" for i in range(1, 4)]
FANS = [f"fan_{i}_rpm" for i in range(1, 4)]
FAN_LAGS = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
WORK = [f"workload_zone_{i}" for i in range(1, 4)]
FEATURES = TEMPS + FANS + FAN_LAGS + WORK + ["ambient_temperature"]
TARGETS = [f"delta_temperature_zone_{i}" for i in range(1, 4)]
WORKLOADS = ("burst", "ramp", "alternating", "zone_shift")
FAULTS = (-1, 0, 1, 2)


def workload_for(name: str, step: int, steps: int, rng: np.random.Generator) -> np.ndarray:
    base = np.array([0.35, 0.42, 0.30])
    if name == "burst":
        heat = base.copy()
        if steps // 4 <= step < steps // 4 + max(20, steps // 14):
            heat += np.array([0.65, 0.45, 0.75])
        if steps // 2 <= step < steps // 2 + max(15, steps // 20):
            heat += np.array([0.35, 0.70, 0.40])
    elif name == "ramp":
        heat = base + 0.65 * step / max(1, steps - 1)
    elif name == "alternating":
        phase = (step // 20) % 2
        heat = base + (np.array([0.65, 0.15, 0.55]) if phase else np.array([0.05, 0.60, 0.20]))
    elif name == "zone_shift":
        phase = (step // max(1, steps // 3)) % 3
        heat = base.copy()
        heat[phase] += 0.75
    else:
        raise ValueError(f"unknown workload: {name}")
    return np.clip(heat + rng.normal(0, 0.015, 3), 0.1, 1.2)


def _rows_for_run(run_id: int, seed: int, steps: int, workload_name: str,
                  failed_fan: int) -> list[dict]:
    sim = ThermalSimulator(seed=seed)
    if failed_fan >= 0:
        sim.fault_fan = failed_fan
        sim.fault_status = 1
    rng = np.random.default_rng(seed + 100)
    pwm = rng.uniform(35, 65, 3)
    rows = []
    heat = rng.uniform(0.2, 1.2, 3)
    for step in range(steps):
        if step % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, 3), 20, 95)
        if workload_name == "ordinary":
            # Same slowly varying workload process used by the base generator.
            if step % 70 == 0:
                heat = rng.uniform(0.2, 1.2, 3)
        else:
            heat = workload_for(workload_name, step, steps, rng)
        row = sim.step(pwm, heat)
        row["run_id"] = run_id
        row["workload_scenario"] = workload_name
        row["failed_fan"] = failed_fan
        rows.append(row)
    for i in range(len(rows) - 1):
        for z in range(3):
            rows[i][TARGETS[z]] = rows[i + 1][TEMPS[z]] - rows[i][TEMPS[z]]
    return rows[:-1]


def build_data(train_runs: int, test_runs_per_cell: int, steps: int, seed: int):
    if train_runs < 12 or test_runs_per_cell < 2 or steps < 100:
        raise ValueError("require train_runs>=12, test_runs_per_cell>=2, and steps>=100")
    train_rows = []
    for rid in range(train_runs):
        train_rows.extend(_rows_for_run(rid, seed + rid, steps, "ordinary", -1))
    test_rows = []
    cell = 0
    for workload, fault in itertools.product(WORKLOADS, FAULTS):
        for replicate in range(test_runs_per_cell):
            rid = 100000 + cell * 100 + replicate
            test_rows.extend(_rows_for_run(
                rid, seed + 50000 + cell * 100 + replicate, steps, workload, fault
            ))
        cell += 1
    return pd.DataFrame(train_rows), pd.DataFrame(test_rows)


def evaluate(train_runs: int = 50, test_runs_per_cell: int = 10,
             steps: int = 500, seed: int = 2026,
             output_dir: str = "data/experiments/joint_fault_workload_robustness"):
    train, test = build_data(train_runs, test_runs_per_cell, steps, seed)
    scaler = StandardScaler().fit(train[FEATURES].to_numpy(float))
    model = Ridge(alpha=1.0).fit(
        scaler.transform(train[FEATURES].to_numpy(float)),
        train[TARGETS].to_numpy(float),
    )
    x_test = scaler.transform(test[FEATURES].to_numpy(float))
    truth = test[TARGETS].to_numpy(float)
    pred = model.predict(x_test)
    zero = np.zeros_like(truth)
    results = {}
    for workload, fault in itertools.product(WORKLOADS, FAULTS):
        mask = ((test["workload_scenario"].to_numpy() == workload) &
                (test["failed_fan"].to_numpy() == fault))
        results[f"{workload}__{'healthy' if fault < 0 else f'fan_{fault + 1}_failed'}"] = {
            "workload_scenario": workload,
            "failed_fan": None if fault < 0 else fault + 1,
            "runs": int(test.loc[mask, "run_id"].nunique()),
            "samples": int(mask.sum()),
            "ridge_mae_degC_per_step": float(mean_absolute_error(truth[mask], pred[mask])),
            "ridge_rmse_degC_per_step": float(mean_squared_error(truth[mask], pred[mask]) ** 0.5),
            "zero_delta_mae_degC_per_step": float(mean_absolute_error(truth[mask], zero[mask])),
        }
    fault_groups = {}
    for fault in FAULTS:
        mask = test["failed_fan"].to_numpy() == fault
        fault_groups["healthy" if fault < 0 else f"fan_{fault + 1}_failed"] = {
            "samples": int(mask.sum()),
            "ridge_mae_degC_per_step": float(mean_absolute_error(truth[mask], pred[mask])),
            "zero_delta_mae_degC_per_step": float(mean_absolute_error(truth[mask], zero[mask])),
        }
    payload = {
        "experiment": {
            "name": "joint_workload_shift_and_fan_failure_robustness",
            "training_distribution": "healthy plant with ordinary slowly changing workloads",
            "test_design": "fully held-out workload patterns crossed with healthy and each single-fan failure",
            "training_runs": train_runs, "test_runs_per_cell": test_runs_per_cell,
            "steps_per_run": steps, "seed": seed, "simulator_only": True,
            "features": FEATURES, "target": "next-step observed temperature delta",
        },
        "training": {"samples": int(len(train)), "runs": train_runs},
        "results_by_workload_and_fault": results,
        "aggregated_by_fault": fault_groups,
        "limitations": [
            "Synthetic simulator only; no real cooling-system telemetry or hardware fault data.",
            "Only one failed fan at a time; simultaneous multiple-fan failures are not covered.",
            "The model is not a safety controller and metrics do not establish safe operating limits.",
            "Designed workload patterns do not represent measured production distributions.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "joint_robustness_metrics.json").write_text(json.dumps(payload, indent=2) + "\n")
    lines = ["# Joint workload-shift and fan-failure robustness", "",
             "Synthetic simulator evidence only.", "",
             "| Workload | Fan state | Runs | Samples | Ridge MAE | Ridge RMSE | Zero-delta MAE |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for item in results.values():
        fault_label = "healthy" if item["failed_fan"] is None else f"fan {item['failed_fan']} failed"
        lines.append(f"| {item['workload_scenario']} | {fault_label} | {item['runs']} | {item['samples']} | {item['ridge_mae_degC_per_step']:.6f} | {item['ridge_rmse_degC_per_step']:.6f} | {item['zero_delta_mae_degC_per_step']:.6f} |")
    lines += ["", "## Aggregated by fault state", "",
              "| Fan state | Samples | Ridge MAE | Zero-delta MAE |", "|---|---:|---:|---:|"]
    for name, item in fault_groups.items():
        lines.append(f"| {name} | {item['samples']} | {item['ridge_mae_degC_per_step']:.6f} | {item['zero_delta_mae_degC_per_step']:.6f} |")
    lines += ["", "## Limitations", *[f"- {x}" for x in payload["limitations"]], ""]
    (out / "joint_robustness_report.md").write_text("\n".join(lines))
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-runs", type=int, default=50)
    parser.add_argument("--test-runs-per-cell", type=int, default=10)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="data/experiments/joint_fault_workload_robustness")
    args = parser.parse_args()
    result = evaluate(args.train_runs, args.test_runs_per_cell, args.steps, args.seed, args.out)
    print(f"Training samples: {result['training']['samples']}")
    for name, metrics in result["aggregated_by_fault"].items():
        print(f"{name}: MAE={metrics['ridge_mae_degC_per_step']:.6f}")


if __name__ == "__main__":
    main()
