"""Measure how recursive thermal forecasts depend on future exogenous inputs.

The oracle mode receives future fan/workload/ambient telemetry and is an
optimistic reference, not a deployable forecast. Persistence modes use only
the origin's exogenous values for unavailable future inputs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from multi_step import recursive_forecast
from run_research_evaluation import (
    FEATURES,
    TARGETS,
    TEMPERATURES,
    WORKLOAD,
    build_experiment_frame,
    split_run_ids,
)

HORIZONS = (1, 3, 5, 10)
MODES = ("oracle_all", "hold_workload", "hold_all")


def make_future_inputs(
    initial_features: np.ndarray,
    observed_future: np.ndarray,
    *,
    mode: str,
    workload_indices: np.ndarray,
) -> np.ndarray:
    """Return future feature rows under a documented exogenous-input policy."""
    initial = np.asarray(initial_features, dtype=float)
    future = np.asarray(observed_future, dtype=float)
    indices = np.asarray(workload_indices)
    if initial.ndim != 1 or future.ndim != 2 or future.shape[1] != initial.size:
        raise ValueError("feature shapes do not match")
    if future.shape[0] < 1 or not np.isfinite(initial).all() or not np.isfinite(future).all():
        raise ValueError("features must be non-empty and finite")
    if indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer):
        raise ValueError("workload_indices must be a 1D integer array")
    if np.any(indices < 3) or np.any(indices >= initial.size) or len(np.unique(indices)) != len(indices):
        raise ValueError("workload indices must be unique non-state feature indices")
    result = future.copy()
    if mode == "oracle_all":
        return result
    if mode == "hold_workload":
        result[:, indices] = initial[indices]
        return result
    if mode == "hold_all":
        result[:, 3:] = initial[3:]
        return result
    raise ValueError(f"unknown exogenous-input mode: {mode}")


def _metric(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    return {
        "samples": int(actual.shape[0]),
        "mae_degC": float(mean_absolute_error(actual, predicted)),
        "rmse_degC": float(mean_squared_error(actual, predicted) ** 0.5),
        "per_zone": {
            TARGETS[index]: {
                "mae_degC": float(mean_absolute_error(actual[:, index], predicted[:, index])),
                "rmse_degC": float(mean_squared_error(actual[:, index], predicted[:, index]) ** 0.5),
            }
            for index in range(len(TARGETS))
        },
    }


def run_study(
    *,
    runs: int = 50,
    steps: int = 500,
    seeds: tuple[int, ...] = (2026, 2027, 2028),
    output_dir: str | Path = "data/experiments/exogenous_forecast_sensitivity",
) -> dict[str, Any]:
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("provide at least two unique seeds")
    if runs < 12 or steps <= max(HORIZONS) + 2:
        raise ValueError("insufficient runs or steps")
    workload_indices = np.asarray([FEATURES.index(column) for column in WORKLOAD], dtype=int)
    seed_results: list[dict[str, Any]] = []

    for seed in seeds:
        frame = build_experiment_frame(runs, steps, seed)
        train_ids, calibration_ids, test_ids = split_run_ids(frame["run_id"].unique(), seed + 17)
        train = frame[frame.run_id.isin(train_ids)]
        test = frame[frame.run_id.isin(test_ids)]
        scaler = StandardScaler().fit(train[FEATURES].to_numpy(dtype=float))
        model = Ridge(alpha=1.0).fit(
            scaler.transform(train[FEATURES].to_numpy(dtype=float)),
            train[TARGETS].to_numpy(dtype=float),
        )

        class TemperaturePredictor:
            def predict(self, features):
                values = np.asarray(features, dtype=float)
                if values.ndim == 1:
                    values = values.reshape(1, -1)
                delta = model.predict(scaler.transform(values))
                return values[:, :3] + delta

        predictor = TemperaturePredictor()
        accum = {
            mode: {horizon: {"actual": [], "predicted": []} for horizon in HORIZONS}
            for mode in MODES
        }
        origins = 0
        for _, run in test.groupby("run_id", sort=True):
            run = run.sort_values("timestamp").reset_index(drop=True)
            if len(run) <= max(HORIZONS):
                continue
            features = run[FEATURES].to_numpy(dtype=float)
            temperatures = run[TEMPERATURES].to_numpy(dtype=float)
            stride = max(1, max(HORIZONS) // 2)
            for start in range(0, len(run) - max(HORIZONS), stride):
                observed = features[start:start + max(HORIZONS)]
                origins += 1
                for mode in MODES:
                    future = make_future_inputs(
                        features[start], observed, mode=mode,
                        workload_indices=workload_indices,
                    )
                    prediction = recursive_forecast(
                        predictor, features[start], future,
                        state_feature_indices=np.asarray([0, 1, 2], dtype=int),
                    )
                    for horizon in HORIZONS:
                        accum[mode][horizon]["actual"].append(temperatures[start + horizon])
                        accum[mode][horizon]["predicted"].append(prediction[horizon - 1])

        metrics: dict[str, Any] = {}
        for mode in MODES:
            metrics[mode] = {}
            for horizon in HORIZONS:
                actual = np.vstack(accum[mode][horizon]["actual"])
                predicted = np.vstack(accum[mode][horizon]["predicted"])
                metrics[mode][str(horizon)] = _metric(actual, predicted)

        seed_results.append({
            "seed": int(seed),
            "train_run_ids": train_ids,
            "calibration_run_ids_reserved_unused": calibration_ids,
            "test_run_ids": test_ids,
            "forecast_origins": origins,
            "metrics": metrics,
        })

    summary: dict[str, Any] = {}
    for mode in MODES:
        summary[mode] = {}
        for horizon in HORIZONS:
            values = [item["metrics"][mode][str(horizon)] for item in seed_results]
            summary[mode][str(horizon)] = {
                "mae_mean_degC": float(np.mean([item["mae_degC"] for item in values])),
                "mae_population_sd_degC": float(np.std([item["mae_degC"] for item in values])),
                "rmse_mean_degC": float(np.mean([item["rmse_degC"] for item in values])),
                "rmse_population_sd_degC": float(np.std([item["rmse_degC"] for item in values])),
                "mean_test_forecast_samples": float(np.mean([item["samples"] for item in values])),
            }

    result = {
        "experiment": {
            "name": "exogenous_forecast_input_sensitivity",
            "seeds": list(seeds),
            "runs_per_seed": runs,
            "steps_per_run": steps,
            "horizons": list(HORIZONS),
            "modes": {
                "oracle_all": "Uses observed future fan RPM, fan RPM lag, workload and ambient inputs; optimistic oracle reference only.",
                "hold_workload": "Holds workload at its origin value; uses observed future fan RPM, fan RPM lag and ambient inputs to isolate workload forecast error.",
                "hold_all": "Holds all non-temperature features at their origin values; simple persistence baseline for unavailable future exogenous inputs.",
            },
            "split_method": "independent run IDs; train/test disjoint; calibration partition reserved and unused",
            "model": "Ridge(alpha=1.0), StandardScaler fitted on training runs only",
            "simulator_only": True,
            "code_revision": os.environ.get("GITHUB_SHA", "not_recorded"),
        },
        "summary": summary,
        "seed_results": seed_results,
        "limitations": [
            "All data are generated by the synthetic simulator; no physical cooling hardware is evaluated.",
            "oracle_all and hold_workload use future fan telemetry and ambient values and are not deployable autonomous forecasts.",
            "hold_all is a naive persistence baseline, not a learned workload or fan-command predictor.",
            "The calibration run partition is reserved but not used in this point-forecast comparison.",
            "The same simulator family is used for training and evaluation; scenario and hardware distribution shift remain untested.",
            "Forecast errors are empirical point metrics, not probabilistic coverage or safety guarantees.",
        ],
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "exogenous_forecast_sensitivity.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    lines = [
        "# Exogenous-input sensitivity in recursive thermal forecasts",
        "",
        "**Synthetic simulator evidence only; not hardware validation or a safety guarantee.**",
        "",
        "The oracle mode uses observed future exogenous inputs and is an optimistic reference. The hold-workload mode isolates workload forecast error while retaining future fan/ambient telemetry. The hold-all mode is a simple persistence baseline for all unavailable future inputs.",
        "",
        "| Mode | Horizon | Mean MAE (°C) | MAE SD | Mean RMSE (°C) | RMSE SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mode in MODES:
        for horizon in HORIZONS:
            item = summary[mode][str(horizon)]
            lines.append(
                f"| {mode} | {horizon} | {item['mae_mean_degC']:.6f} | "
                f"{item['mae_population_sd_degC']:.6f} | {item['rmse_mean_degC']:.6f} | "
                f"{item['rmse_population_sd_degC']:.6f} |"
            )
    lines.extend(["", "## Limitations", ""] + [f"- {item}" for item in result["limitations"]])
    (destination / "exogenous_forecast_sensitivity.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--out", default="data/experiments/exogenous_forecast_sensitivity")
    args = parser.parse_args()
    result = run_study(
        runs=args.runs, steps=args.steps, seeds=tuple(args.seeds), output_dir=args.out
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
