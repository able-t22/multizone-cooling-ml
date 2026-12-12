"""Run-wise study of fan RPM history at multiple candidate delays.

All results are synthetic simulator evidence. Every configuration uses the
same run-wise train/calibration/test split and common aligned sample window.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from generate_dataset import generate_run
from run_research_evaluation import split_run_ids

TEMPERATURES = [f"temperature_zone_{i}" for i in range(1, 4)]
FANS = [f"fan_{i}_rpm" for i in range(1, 4)]
WORKLOAD = [f"workload_zone_{i}" for i in range(1, 4)]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]
MAX_LAG = 8
BASE = TEMPERATURES + WORKLOAD + ["ambient_temperature"]
CONFIGURATIONS = {
    "no_fan": [],
    "fan_current": [0],
    "fan_lag_1": [1],
    "fan_lag_2": [2],
    "fan_lag_4": [4],
    "fan_lag_8": [8],
    "fan_current_plus_lags_1_2_4_8": [0, 1, 2, 4, 8],
}


def build_frame(runs: int, steps: int, seed: int) -> pd.DataFrame:
    if runs < 12 or steps <= MAX_LAG + 2:
        raise ValueError(f"runs must be >=12 and steps must exceed {MAX_LAG + 2}")
    rows: list[dict[str, Any]] = []
    for run_id in range(runs):
        rows.extend(generate_run(run_id, seed=seed + run_id, steps=steps))
    frame = pd.DataFrame(rows).sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    for column in TEMPERATURES:
        frame[f"target_delta_{column}"] = frame.groupby("run_id")[column].shift(-1) - frame[column]
    for column in WORKLOAD:
        frame[column] = frame.groupby("run_id")[column].shift(-1)
    # Construct all candidate histories independently inside each run.
    for lag in range(MAX_LAG + 1):
        for fan in FANS:
            frame[f"{fan}_history_{lag}"] = frame.groupby("run_id")[fan].shift(lag)
    required = BASE + TARGETS + [f"{fan}_history_{MAX_LAG}" for fan in FANS]
    return frame.dropna(subset=required).reset_index(drop=True)


def _score(train: pd.DataFrame, test: pd.DataFrame, features: list[str]) -> dict[str, float]:
    scaler = StandardScaler().fit(train[features].to_numpy(dtype=float))
    x_train = scaler.transform(train[features].to_numpy(dtype=float))
    x_test = scaler.transform(test[features].to_numpy(dtype=float))
    y_train = train[TARGETS].to_numpy(dtype=float)
    y_test = test[TARGETS].to_numpy(dtype=float)
    model = Ridge(alpha=1.0).fit(x_train, y_train)
    prediction = model.predict(x_test)
    return {
        "mae_degC_per_step": float(mean_absolute_error(y_test, prediction)),
        "rmse_degC_per_step": float(mean_squared_error(y_test, prediction) ** 0.5),
        "test_samples": int(len(test)),
    }


def run_study(
    *, seeds: list[int], runs: int = 50, steps: int = 500,
    output_dir: str | Path = "data/experiments/fan_lag_study",
) -> dict[str, Any]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two unique seeds are required")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    seed_results = []
    for seed in seeds:
        frame = build_frame(runs, steps, int(seed))
        train_ids, calibration_ids, test_ids = split_run_ids(frame.run_id.unique(), int(seed) + 17)
        train = frame[frame.run_id.isin(train_ids)]
        test = frame[frame.run_id.isin(test_ids)]
        configurations = {}
        for name, lags in CONFIGURATIONS.items():
            fan_features = [f"{fan}_history_{lag}" for lag in lags for fan in FANS]
            configurations[name] = _score(train, test, BASE + fan_features)
        baseline = configurations["no_fan"]
        for values in configurations.values():
            values["mae_change_vs_no_fan"] = values["mae_degC_per_step"] - baseline["mae_degC_per_step"]
            values["rmse_change_vs_no_fan"] = values["rmse_degC_per_step"] - baseline["rmse_degC_per_step"]
        seed_results.append({
            "seed": int(seed),
            "train_run_ids": train_ids,
            "calibration_run_ids": calibration_ids,
            "test_run_ids": test_ids,
            "aligned_samples_per_run": int(frame.groupby("run_id").size().iloc[0]),
            "configurations": configurations,
        })

    summary = {}
    for name in CONFIGURATIONS:
        maes = np.asarray([item["configurations"][name]["mae_degC_per_step"] for item in seed_results])
        rmses = np.asarray([item["configurations"][name]["rmse_degC_per_step"] for item in seed_results])
        summary[name] = {
            "mae_mean": float(maes.mean()), "mae_std_population": float(maes.std()),
            "rmse_mean": float(rmses.mean()), "rmse_std_population": float(rmses.std()),
        }
    manifest = {
        "experiment": {
            "name": "fan_rpm_history_lag_ablation",
            "seeds": [int(value) for value in seeds],
            "runs_per_seed": int(runs),
            "steps_per_run": int(steps),
            "max_common_history_lag": MAX_LAG,
            "model": "Ridge(alpha=1.0), StandardScaler fitted on training runs only",
            "split": "60% train, 20% calibration, 20% test by independent run ID; calibration partition reserved and not used for fitting",
            "simulator_only": True,
        },
        "configurations": CONFIGURATIONS,
        "summary": summary,
        "seed_results": seed_results,
        "limitations": [
            "Synthetic simulator evidence only; no physical cooling hardware validation.",
            "All configurations share a common aligned window so comparisons use identical samples.",
            "Candidate lags are fixed a priori; no test-set tuning is performed.",
            "The calibration partition is reserved but not required for point-prediction MAE/RMSE.",
            "A small score difference does not establish a physically meaningful actuator delay.",
        ],
    }
    json_path = destination / "fan_lag_study.json"
    report_path = destination / "fan_lag_study.md"
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    lines = [
        "# Fan RPM history ablation",
        "",
        "> Synthetic simulator evidence only; not hardware validation.",
        "",
        f"Seeds: {seeds}; runs per seed: {runs}; steps per run: {steps}.",
        "",
        "| Configuration | Mean MAE | MAE SD | Mean RMSE | RMSE SD |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, values in summary.items():
        lines.append(f"| {name} | {values['mae_mean']:.6f} | {values['mae_std_population']:.6f} | {values['rmse_mean']:.6f} | {values['rmse_std_population']:.6f} |")
    lines.extend(["", "## Per-seed MAE changes vs no-fan baseline", "", "| Seed | Configuration | MAE change | RMSE change |", "|---:|---|---:|---:|"])
    for item in seed_results:
        for name, values in item["configurations"].items():
            lines.append(f"| {item['seed']} | {name} | {values['mae_change_vs_no_fan']:+.6f} | {values['rmse_change_vs_no_fan']:+.6f} |")
    lines.extend(["", "## Interpretation", "", "Negative changes indicate lower error than the no-fan baseline. Compare changes with seed-to-seed variability; do not infer physical actuator delays from predictive scores alone.", "", "## Limitations", ""])
    lines.extend(f"- {value}" for value in manifest["limitations"])
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"metrics": str(json_path), "report": str(report_path), "summary": summary}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", default="data/experiments/fan_lag_study")
    args = parser.parse_args()
    run_study(seeds=args.seeds, runs=args.runs, steps=args.steps, output_dir=args.out)


if __name__ == "__main__":
    main()
