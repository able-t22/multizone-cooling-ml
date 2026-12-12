"""Reproducible run-wise benchmark and ablation suite for the cooling prototype.

Example:
  python src/run_research_evaluation.py --runs 50 --steps 500 --seed 2026

All metrics are simulation-only. Splits are by independent run to avoid
leakage between adjacent time samples. Calibration runs are kept separate
from model fitting and final test runs.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from fan_delays import identify_fan_delays
from multi_step import recursive_forecast
from generate_dataset import generate_run
from online_rls import MultiOutputRLS
from uncertainty import ResidualIntervalCalibrator


TEMPERATURES = [f"temperature_zone_{i}" for i in range(1, 4)]
FAN_RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
FAN_LAG = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
WORKLOAD = [f"workload_zone_{i}" for i in range(1, 4)]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]
FEATURES = TEMPERATURES + FAN_RPM + FAN_LAG + WORKLOAD + ["ambient_temperature"]
ABLATION_FEATURES = TEMPERATURES + FAN_RPM + WORKLOAD + ["ambient_temperature"]


def build_experiment_frame(runs: int, steps: int, seed: int) -> pd.DataFrame:
    if runs < 12:
        raise ValueError("runs must be at least 12 for independent train/calibration/test splits")
    if steps < 20:
        raise ValueError("steps must be at least 20")
    rows: list[dict[str, Any]] = []
    for run_id in range(runs):
        rows.extend(generate_run(run_id, seed=seed + run_id, steps=steps))
    frame = pd.DataFrame(rows).sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    for column in TEMPERATURES:
        frame[f"target_delta_{column}"] = (
            frame.groupby("run_id")[column].shift(-1) - frame[column]
        )
    # A row predicts the next temperature transition. Align known workload
    # inputs to the next transition, not the workload that produced the
    # already-observed current temperature.
    for column in WORKLOAD:
        frame[column] = frame.groupby("run_id")[column].shift(-1)
    return frame.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)


def split_run_ids(run_ids: np.ndarray, seed: int) -> tuple[list[int], list[int], list[int]]:
    shuffled = np.random.default_rng(seed).permutation(run_ids)
    n_train = max(6, int(round(len(shuffled) * 0.6)))
    n_calibration = max(2, int(round(len(shuffled) * 0.2)))
    if n_train + n_calibration >= len(shuffled):
        n_train = len(shuffled) - n_calibration - 1
    if n_train < 6 or n_calibration < 2:
        raise ValueError("not enough independent runs for requested split")
    return (
        sorted(int(v) for v in shuffled[:n_train]),
        sorted(int(v) for v in shuffled[n_train:n_train + n_calibration]),
        sorted(int(v) for v in shuffled[n_train + n_calibration:]),
    )


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    per_zone = {}
    for index, name in enumerate(TARGETS):
        per_zone[name] = {
            "mae_degC_per_step": float(mean_absolute_error(y_true[:, index], y_pred[:, index])),
            "rmse_degC_per_step": float(mean_squared_error(y_true[:, index], y_pred[:, index]) ** 0.5),
        }
    return {
        "mae_mean_degC_per_step": float(mean_absolute_error(y_true, y_pred)),
        "rmse_mean_degC_per_step": float(mean_squared_error(y_true, y_pred) ** 0.5),
        "per_zone": per_zone,
    }


def _fit_predict(
    model_name: str,
    feature_columns: list[str],
    train: pd.DataFrame,
    evaluation: pd.DataFrame,
) -> tuple[np.ndarray, dict[str, Any]]:
    x_train = train[feature_columns].to_numpy(dtype=float)
    y_train = train[TARGETS].to_numpy(dtype=float)
    x_eval = evaluation[feature_columns].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    x_eval_scaled = scaler.transform(x_eval)

    if model_name == "ridge":
        model = Ridge(alpha=1.0)
        model.fit(x_train_scaled, y_train)
        predictions = model.predict(x_eval_scaled)
    elif model_name == "rls":
        model = MultiOutputRLS(
            x_train_scaled.shape[1], len(TARGETS),
            forgetting_factor=0.999, delta=1000.0,
        )
        model.fit(x_train_scaled, y_train)
        predictions = model.predict(x_eval_scaled)
    else:
        raise ValueError(f"unknown model: {model_name}")
    return predictions, {
        "model": model_name,
        "feature_count": len(feature_columns),
        "training_samples": int(len(train)),
        "evaluation_samples": int(len(evaluation)),
    }




def _recursive_horizon_metrics(
    model_name: str,
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    test: pd.DataFrame,
    *,
    horizons: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, Any]:
    """Evaluate recursive forecasts and calibrate each horizon on held-out runs."""
    x_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train[TARGETS].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x_train)
    x_train_scaled = scaler.transform(x_train)
    if model_name == "ridge":
        delta_model = Ridge(alpha=1.0).fit(x_train_scaled, y_train)
    elif model_name == "rls":
        delta_model = MultiOutputRLS(
            x_train_scaled.shape[1], len(TARGETS),
            forgetting_factor=0.999, delta=1000.0,
        ).fit(x_train_scaled, y_train)
    else:
        raise ValueError(f"unknown model: {model_name}")

    class DeltaToTemperature:
        def predict(self, features):
            values = np.asarray(features, dtype=float)
            if values.ndim == 1:
                values = values.reshape(1, -1)
            delta = delta_model.predict(scaler.transform(values))
            return values[:, :3] + delta

    predictor = DeltaToTemperature()
    max_horizon = max(horizons)

    def collect(frame: pd.DataFrame):
        actual_by_horizon: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
        predicted_by_horizon: dict[int, list[np.ndarray]] = {h: [] for h in horizons}
        origins = 0
        for _, run in frame.groupby("run_id", sort=True):
            run = run.sort_values("timestamp").reset_index(drop=True)
            if len(run) <= max_horizon:
                continue
            x_run = run[FEATURES].to_numpy(dtype=float)
            temperatures = run[TEMPERATURES].to_numpy(dtype=float)
            stride = max(1, max_horizon // 2)
            for start in range(0, len(run) - max_horizon, stride):
                forecast = recursive_forecast(
                    predictor,
                    x_run[start],
                    x_run[start:start + max_horizon],
                    state_feature_indices=[0, 1, 2],
                )
                origins += 1
                for horizon in horizons:
                    actual_by_horizon[horizon].append(temperatures[start + horizon])
                    predicted_by_horizon[horizon].append(forecast[horizon - 1])
        packed = {}
        for horizon in horizons:
            if actual_by_horizon[horizon]:
                packed[horizon] = (
                    np.vstack(actual_by_horizon[horizon]),
                    np.vstack(predicted_by_horizon[horizon]),
                )
        return origins, packed

    calibration_origins, calibration_data = collect(calibration)
    test_origins, test_data = collect(test)
    metrics: dict[str, Any] = {
        "calibration_forecast_origins": calibration_origins,
        "test_forecast_origins": test_origins,
        "interval_nominal_coverage": 0.95,
    }
    for horizon in horizons:
        if horizon not in calibration_data or horizon not in test_data:
            continue
        cal_actual, cal_predicted = calibration_data[horizon]
        actual, predicted = test_data[horizon]
        horizon_metrics = {
            "mae_degC": float(mean_absolute_error(actual, predicted)),
            "rmse_degC": float(mean_squared_error(actual, predicted) ** 0.5),
            "samples": int(actual.shape[0]),
        }
        calibrator = ResidualIntervalCalibrator(coverage=0.95)
        calibrator.fit(cal_actual, cal_predicted)
        lower, upper = calibrator.predict_interval(predicted)
        interval = calibrator.evaluate_coverage(actual, lower, upper)
        horizon_metrics["uncertainty"] = {
            "empirical_coverage_mean": interval["mean_coverage"],
            "empirical_coverage_per_zone": interval["coverage_per_output"].tolist(),
            "mean_interval_width_degC": interval["mean_interval_width"],
            "calibration_samples": calibrator.n_calibration_,
            "note": "Horizon-specific marginal calibration on independent calibration runs; temporal dependence and distribution shift can invalidate nominal coverage.",
        }
        metrics[str(horizon)] = horizon_metrics
    return metrics

def estimate_fan_delays_by_run(
    frame: pd.DataFrame, *, max_delay: int
) -> dict[str, Any]:
    """Estimate fan delays independently per run, then aggregate robustly.

    Concatenating independent runs before lagging creates artificial temporal
    adjacency at run boundaries. Each run is therefore aligned and estimated
    separately; the reported central estimate is the per-fan median.
    """
    required = {"run_id", *FAN_RPM, *TARGETS}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing delay-identification columns: {sorted(missing)}")

    estimates: list[dict[str, Any]] = []
    for run_id, run in frame.groupby("run_id", sort=True):
        run = run.sort_values("timestamp")
        if len(run) <= max_delay + 2:
            continue
        estimate = identify_fan_delays(
            run[FAN_RPM].to_numpy(dtype=float),
            run[TARGETS].to_numpy(dtype=float),
            max_delay=max_delay,
        )
        estimates.append({
            "run_id": int(run_id),
            "delays": list(estimate.delays),
            "residual_sum_squares": float(estimate.residual_sum_squares),
            "zero_delay_baseline_residual_sum_squares": float(
                estimate.baseline_residual_sum_squares
            ),
        })

    if not estimates:
        raise ValueError("no training run has enough rows for delay identification")

    delay_matrix = np.asarray([item["delays"] for item in estimates], dtype=float)
    median_delays = np.rint(np.median(delay_matrix, axis=0)).astype(int)
    return {
        "estimated_sample_delays": median_delays.tolist(),
        "per_run_estimates": estimates,
        "runs_used": len(estimates),
        "aggregation": "per-fan median of independently estimated training-run delays",
    }


def run_benchmark(
    *,
    runs: int = 50,
    steps: int = 500,
    seed: int = 2026,
    output_dir: str | Path = "data/experiments/research_evaluation",
) -> dict[str, Any]:
    frame = build_experiment_frame(runs, steps, seed)
    train_ids, calibration_ids, test_ids = split_run_ids(
        frame["run_id"].unique(), seed + 17
    )
    train = frame[frame.run_id.isin(train_ids)]
    calibration = frame[frame.run_id.isin(calibration_ids)]
    test = frame[frame.run_id.isin(test_ids)]

    y_cal = calibration[TARGETS].to_numpy(dtype=float)
    y_test = test[TARGETS].to_numpy(dtype=float)
    experiments: dict[str, Any] = {}
    predictions_by_name: dict[str, np.ndarray] = {}

    configurations = {
        "ridge_full": ("ridge", FEATURES),
        "ridge_without_fan_lags": ("ridge", ABLATION_FEATURES),
        "rls_full": ("rls", FEATURES),
        "rls_without_fan_lags": ("rls", ABLATION_FEATURES),
    }
    for name, (model_name, feature_columns) in configurations.items():
        calibration_prediction, fit_info = _fit_predict(
            model_name, feature_columns, train, calibration
        )
        test_prediction, _ = _fit_predict(
            model_name, feature_columns, train, test
        )
        predictions_by_name[name] = test_prediction
        result = _metrics(y_test, test_prediction)
        result["fit"] = fit_info
        if name == "ridge_full":
            calibrator = ResidualIntervalCalibrator(coverage=0.95)
            calibrator.fit(y_cal, calibration_prediction)
            lower, upper = calibrator.predict_interval(test_prediction)
            interval = calibrator.evaluate_coverage(y_test, lower, upper)
            result["uncertainty"] = {
                "nominal_coverage": 0.95,
                "empirical_coverage_mean": interval["mean_coverage"],
                "empirical_coverage_per_zone": interval["coverage_per_output"].tolist(),
                "mean_interval_width_degC_per_step": interval["mean_interval_width"],
                "calibration_samples": calibrator.n_calibration_,
                "note": "Marginal split-conformal calibration; exchangeability may not hold under temporal or scenario shift.",
            }
        experiments[name] = result

    # Estimate fan-specific delays independently within each training run.
    delay_result = estimate_fan_delays_by_run(
        train, max_delay=min(8, max(1, steps // 10))
    )

    # Evaluate faulted and non-faulted subsets separately for the selected Ridge baseline.
    test_fault = test["fault_status"].to_numpy() > 0
    ridge_prediction = predictions_by_name["ridge_full"]
    fault_metrics = {}
    for label, mask in (("faulted", test_fault), ("non_faulted", ~test_fault)):
        if np.any(mask):
            fault_metrics[label] = _metrics(y_test[mask], ridge_prediction[mask])
            fault_metrics[label]["samples"] = int(mask.sum())

    result: dict[str, Any] = {
        "experiment": {
            "name": "multi_zone_cooling_runwise_benchmark",
            "seed": int(seed),
            "runs_requested": int(runs),
            "steps_per_run": int(steps),
            "rows_after_target_alignment": int(len(frame)),
            "feature_alignment": "each row uses the next-step workload input to predict the following temperature delta",
            "split_method": "independent run IDs; no row-wise random split",
            "train_run_ids": train_ids,
            "calibration_run_ids": calibration_ids,
            "test_run_ids": test_ids,
            "simulator_only": True,
            "code_revision": os.environ.get("GITHUB_SHA", "not_recorded"),
        },
        "models": experiments,
        "ablations": {
            "fan_lag_features": {
                "ridge_mae_change_without_lags": (
                    experiments["ridge_without_fan_lags"]["mae_mean_degC_per_step"]
                    - experiments["ridge_full"]["mae_mean_degC_per_step"]
                ),
                "rls_mae_change_without_lags": (
                    experiments["rls_without_fan_lags"]["mae_mean_degC_per_step"]
                    - experiments["rls_full"]["mae_mean_degC_per_step"]
                ),
                "interpretation": "Positive change means removing fan lag features worsened MAE.",
            }
        },
        "fault_condition_metrics_ridge_full": fault_metrics,
        "recursive_horizon_metrics": {
            "ridge_full": _recursive_horizon_metrics("ridge", train, calibration, test),
            "rls_full": _recursive_horizon_metrics("rls", train, calibration, test),
        },
        "fan_delay_identification": {
            **delay_result,
            "interpretation": "Exploratory linear coordinate-search estimate aggregated across independent training runs; not a physical actuator delay measurement.",
        },
        "limitations": [
            "All results are generated by the synthetic simulator, not physical hardware.",
            "Recursive horizon metrics use observed future fan/workload/ambient inputs; they are not a fully autonomous closed-loop control evaluation.",
            "The fan-delay estimate is exploratory and may be confounded by correlated fan commands, workload and thermal inertia.",
            "Conformal coverage is marginal and relies on calibration/test exchangeability.",
            "MPC and safety utilities are unit-tested but not yet benchmarked in closed-loop multi-seed scenarios.",
        ],
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    json_path = destination / "benchmark_metrics.json"
    csv_path = destination / "benchmark_dataset.csv"
    plots_dir = destination / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    parity_path = plots_dir / "ridge_prediction_parity.png"
    residual_path = plots_dir / "ridge_residual_distribution.png"
    frame.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, len(TARGETS), figsize=(15, 4))
    for index, axis in enumerate(np.atleast_1d(axes)):
        axis.scatter(y_test[:, index], ridge_prediction[:, index], s=8, alpha=0.35)
        low = float(min(y_test[:, index].min(), ridge_prediction[:, index].min()))
        high = float(max(y_test[:, index].max(), ridge_prediction[:, index].max()))
        axis.plot([low, high], [low, high], linestyle="--")
        axis.set_title(f"Zone {index + 1}")
        axis.set_xlabel("Actual ΔT (°C/step)")
        axis.set_ylabel("Predicted ΔT (°C/step)")
    fig.tight_layout()
    fig.savefig(parity_path, dpi=150)
    plt.close(fig)

    residuals = y_test - ridge_prediction
    fig, axis = plt.subplots(figsize=(8, 4))
    for index in range(len(TARGETS)):
        axis.hist(residuals[:, index], bins=35, alpha=0.45, label=f"Zone {index + 1}")
    axis.set_xlabel("Prediction residual (°C/step)")
    axis.set_ylabel("Samples")
    axis.legend()
    fig.tight_layout()
    fig.savefig(residual_path, dpi=150)
    plt.close(fig)

    result["artifacts"] = {
        "metrics_json": str(json_path),
        "dataset_csv": str(csv_path),
        "prediction_parity_plot": str(parity_path),
        "residual_distribution_plot": str(residual_path),
    }
    # Rewrite once so artifact paths are included in the manifest.
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "metrics_json": str(json_path),
        "dataset_csv": str(csv_path),
        "ridge_full_mae": experiments["ridge_full"]["mae_mean_degC_per_step"],
        "rls_full_mae": experiments["rls_full"]["mae_mean_degC_per_step"],
        "test_runs": test_ids,
    }, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--out", default="data/experiments/research_evaluation")
    args = parser.parse_args()
    run_benchmark(runs=args.runs, steps=args.steps, seed=args.seed, output_dir=args.out)


if __name__ == "__main__":
    main()
