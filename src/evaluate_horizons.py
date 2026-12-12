"""Evaluate recursive multi-step temperature forecasts on held-out runs.

Future fan RPM, lagged RPM, workload and ambient inputs are taken from the
recorded trajectory (known-input/open-loop evaluation). Only temperatures are
fed back recursively from the model. This isolates state-prediction error; it
is not a closed-loop controller evaluation.
"""
from pathlib import Path
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]


def main():
    parser = argparse.ArgumentParser(
        description="Measure recursive prediction error at multiple horizons."
    )
    parser.add_argument("--input", default="data/processed/clean_dataset.csv")
    parser.add_argument("--model", default="models/thermal_ridge.joblib")
    parser.add_argument("--out-dir", default="data/experiments/multi_step")
    parser.add_argument("--horizons", nargs="+", type=int,
                        default=[1, 5, 10, 20, 30])
    parser.add_argument("--max-starts-per-run", type=int, default=100,
                        help="Evenly sample at most this many forecast origins per run.")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    horizons = sorted(set(args.horizons))
    if not horizons or horizons[0] < 1:
        parser.error("All horizons must be positive integers.")
    if args.max_starts_per_run < 1:
        parser.error("--max-starts-per-run must be at least 1.")

    data = pd.read_csv(args.input)
    bundle = joblib.load(args.model)
    model = bundle["model"]
    features = bundle["features"]

    required = list(dict.fromkeys(features + TARGETS + TEMP + ["run_id", "timestamp"]))
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Input dataset is missing columns: {missing}")
    data = data.dropna(subset=required).copy()

    # Match train_model.py's row order and deterministic run-wise holdout exactly.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.test_size, random_state=args.seed
    )
    _, test_idx = next(splitter.split(data[features], data[TARGETS], data["run_id"]))
    test_runs = set(data.iloc[test_idx]["run_id"].unique())

    data = data.sort_values(["run_id", "timestamp"]).reset_index(drop=True)

    records = []
    max_horizon = max(horizons)
    for run_id, run in data[data["run_id"].isin(test_runs)].groupby("run_id", sort=True):
        run = run.sort_values("timestamp").reset_index(drop=True)
        last_start = len(run) - max_horizon - 1
        if last_start < 0:
            continue

        candidates = np.arange(last_start + 1)
        if len(candidates) > args.max_starts_per_run:
            candidates = np.linspace(
                0, last_start, args.max_starts_per_run, dtype=int
            )
            candidates = np.unique(candidates)

        for start in candidates:
            predicted_temp = run.loc[start, TEMP].to_numpy(dtype=float)
            wanted = set(horizons)
            for step in range(1, max_horizon + 1):
                current = run.loc[start + step - 1, features].copy()
                for col, value in zip(TEMP, predicted_temp):
                    if col in current.index:
                        current[col] = value

                x = pd.DataFrame([current], columns=features)
                delta = np.asarray(model.predict(x), dtype=float).reshape(-1)
                if len(delta) != len(TEMP):
                    raise ValueError(
                        f"Expected {len(TEMP)} model outputs, received {len(delta)}."
                    )
                predicted_temp = predicted_temp + delta

                if step in wanted:
                    actual = run.loc[start + step, TEMP].to_numpy(dtype=float)
                    row = {
                        "run_id": run_id,
                        "start_timestamp": float(run.loc[start, "timestamp"]),
                        "horizon_steps": step,
                    }
                    for zone, pred, truth in zip(TEMP, predicted_temp, actual):
                        row[f"predicted_{zone}"] = float(pred)
                        row[f"actual_{zone}"] = float(truth)
                        row[f"absolute_error_{zone}"] = float(abs(pred - truth))
                    records.append(row)

    if not records:
        raise RuntimeError(
            "No forecast windows were evaluated. Check dataset length and horizons."
        )

    predictions = pd.DataFrame(records)
    metrics = {
        "evaluation": "recursive multi-step, known future exogenous inputs",
        "test_runs": sorted(str(run) for run in test_runs),
        "horizons_steps": horizons,
        "max_starts_per_run": args.max_starts_per_run,
        "forecast_windows": int(len(predictions)),
        "notes": [
            "Entire runs are held out using the same GroupShuffleSplit seed and test size as train_model.py.",
            "Temperatures are recursively fed back from model predictions.",
            "Fan RPM, lagged RPM, workloads and ambient temperature use recorded future values.",
            "Results are synthetic-simulation metrics, not physical-system validation."
        ],
        "by_horizon": {}
    }

    for horizon, group in predictions.groupby("horizon_steps"):
        zone_metrics = {}
        all_errors = []
        for zone in TEMP:
            errors = (
                group[f"predicted_{zone}"].to_numpy()
                - group[f"actual_{zone}"].to_numpy()
            )
            all_errors.extend(errors.tolist())
            zone_metrics[zone] = {
                "mae_degC": float(np.mean(np.abs(errors))),
                "rmse_degC": float(np.sqrt(np.mean(errors ** 2))),
            }
        all_errors = np.asarray(all_errors)
        metrics["by_horizon"][str(int(horizon))] = {
            "windows": int(len(group)),
            "overall_mae_degC": float(np.mean(np.abs(all_errors))),
            "overall_rmse_degC": float(np.sqrt(np.mean(all_errors ** 2))),
            "zones": zone_metrics,
        }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "horizon_predictions.csv"
    metrics_path = out_dir / "horizon_metrics.json"
    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\\n", encoding="utf-8")

    print(f"Evaluated {len(predictions):,} forecast windows across "
          f"{len(test_runs)} held-out runs.")
    for horizon in horizons:
        result = metrics["by_horizon"].get(str(horizon))
        if result:
            print(f"Horizon {horizon:>3} steps: "
                  f"MAE={result['overall_mae_degC']:.4f} degC, "
                  f"RMSE={result['overall_rmse_degC']:.4f} degC")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()
