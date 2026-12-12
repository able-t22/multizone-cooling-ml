"""Evaluate multi-output recursive least squares (RLS) adaptation.

The offline Ridge model is the initial parameter estimate. RLS then predicts
each held-out sample before updating from its observed next-step temperature
change (prequential evaluation). RLS state is reset to the offline estimate at
the start of each independent test run.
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


class MultiOutputRLS:
    """Multi-target RLS with a shared covariance matrix."""

    def __init__(self, theta, initial_covariance=10.0, forgetting_factor=0.995):
        if initial_covariance <= 0:
            raise ValueError("initial_covariance must be positive.")
        if not 0 < forgetting_factor <= 1:
            raise ValueError("forgetting_factor must be in (0, 1].")
        self.theta = np.asarray(theta, dtype=float).copy()
        self.P = np.eye(self.theta.shape[0]) * float(initial_covariance)
        self.forgetting_factor = float(forgetting_factor)

    def predict(self, x):
        return np.asarray(x, dtype=float) @ self.theta

    def update(self, x, y):
        x = np.asarray(x, dtype=float).reshape(-1)
        y = np.asarray(y, dtype=float).reshape(-1)
        px = self.P @ x
        denominator = self.forgetting_factor + float(x @ px)
        gain = px / denominator
        error = y - x @ self.theta
        self.theta += np.outer(gain, error)
        self.P = (self.P - np.outer(gain, x @ self.P)) / self.forgetting_factor
        self.P = 0.5 * (self.P + self.P.T)
        return error


def score(errors):
    errors = np.asarray(errors, dtype=float)
    return {
        "mae_degC_per_step": float(np.mean(np.abs(errors))),
        "rmse_degC_per_step": float(np.sqrt(np.mean(errors ** 2))),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Compare offline Ridge with online multi-output RLS."
    )
    parser.add_argument("--input", default="data/processed/clean_dataset.csv")
    parser.add_argument("--model", default="models/thermal_ridge.joblib")
    parser.add_argument("--out-dir", default="data/experiments/rls")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--forgetting-factor", type=float, default=0.995)
    parser.add_argument("--initial-covariance", type=float, default=10.0)
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["model"]
    features = bundle["features"]
    targets = bundle["targets"]

    data = pd.read_csv(args.input)
    required = list(dict.fromkeys(features + targets + ["run_id", "timestamp"]))
    missing = sorted(set(required) - set(data.columns))
    if missing:
        raise ValueError(f"Input dataset is missing columns: {missing}")
    data = data.dropna(subset=required).copy()

    # Keep the exact row ordering and split convention used during Ridge training.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=args.test_size, random_state=args.seed
    )
    _, test_idx = next(
        splitter.split(data[features], data[targets], data["run_id"])
    )
    test_runs = set(data.iloc[test_idx]["run_id"].unique())
    test_data = data[data["run_id"].isin(test_runs)].copy()
    test_data = test_data.sort_values(["run_id", "timestamp"])

    scaler = model.named_steps["scale"]
    ridge = model.named_steps["ridge"]
    # sklearn Ridge stores coefficients as (outputs, features).
    theta0 = np.vstack([ridge.coef_.T, np.asarray(ridge.intercept_).reshape(1, -1)])

    records = []
    for run_id, run in test_data.groupby("run_id", sort=True):
        rls = MultiOutputRLS(
            theta0,
            initial_covariance=args.initial_covariance,
            forgetting_factor=args.forgetting_factor,
        )
        x_raw = run[features].to_numpy(dtype=float)
        y_true = run[targets].to_numpy(dtype=float)
        x_scaled = scaler.transform(x_raw)
        x_augmented = np.column_stack(
            [x_scaled, np.ones(len(x_scaled), dtype=float)]
        )
        ridge_predictions = np.asarray(model.predict(run[features]), dtype=float)

        for index, (x, y) in enumerate(zip(x_augmented, y_true)):
            # Predict first; update only after the actual target is observed.
            ridge_prediction = ridge_predictions[index].reshape(-1)
            rls_prediction = rls.predict(x)
            rls.update(x, y)

            row = {
                "run_id": run_id,
                "timestamp": float(run.iloc[index]["timestamp"]),
                "sample_index": index,
            }
            for j, target in enumerate(targets):
                row[f"actual_{target}"] = float(y[j])
                row[f"ridge_{target}"] = float(ridge_prediction[j])
                row[f"rls_{target}"] = float(rls_prediction[j])
                row[f"ridge_error_{target}"] = float(ridge_prediction[j] - y[j])
                row[f"rls_error_{target}"] = float(rls_prediction[j] - y[j])
            records.append(row)

    if not records:
        raise RuntimeError("No held-out samples were evaluated.")

    predictions = pd.DataFrame(records)
    metrics = {
        "evaluation": "one-step prequential online adaptation",
        "test_runs": sorted(str(run) for run in test_runs),
        "samples": int(len(predictions)),
        "forgetting_factor": args.forgetting_factor,
        "initial_covariance": args.initial_covariance,
        "rls_initialization": "offline Ridge coefficients and intercept",
        "reset_policy": "RLS covariance and parameters reset to offline Ridge at each run",
        "by_model": {},
        "by_zone": {},
        "learning_curve": [],
        "notes": [
            "Each prediction is recorded before its target is used for the RLS update.",
            "Test runs are excluded from the offline training fit by run_id.",
            "This is online one-step identification, not a closed-loop control evaluation.",
            "All data are generated by the synthetic simulator."
        ],
    }

    for label in ("ridge", "rls"):
        errors = np.column_stack([
            predictions[f"{label}_error_{target}"].to_numpy()
            for target in targets
        ])
        metrics["by_model"][label] = score(errors.ravel())

    for target in targets:
        metrics["by_zone"][target] = {
            label: score(predictions[f"{label}_error_{target}"].to_numpy())
            for label in ("ridge", "rls")
        }

    # Sequential bins make it possible to see whether adaptation improves over time.
    bin_count = min(10, len(predictions))
    for bin_index, indices in enumerate(np.array_split(np.arange(len(predictions)), bin_count)):
        if len(indices) == 0:
            continue
        entry = {"bin": bin_index + 1, "samples": int(len(indices))}
        for label in ("ridge", "rls"):
            cols = [f"{label}_error_{target}" for target in targets]
            entry[label] = score(predictions.iloc[indices][cols].to_numpy().ravel())
        metrics["learning_curve"].append(entry)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = out_dir / "rls_predictions.csv"
    metrics_path = out_dir / "rls_metrics.json"
    predictions.to_csv(predictions_path, index=False)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\\n", encoding="utf-8")

    print(f"Evaluated {len(predictions):,} held-out samples across "
          f"{len(test_runs)} runs.")
    for label in ("ridge", "rls"):
        result = metrics["by_model"][label]
        print(f"{label.upper():>5}: MAE={result['mae_degC_per_step']:.5f}, "
              f"RMSE={result['rmse_degC_per_step']:.5f} degC/step")
    print(f"Saved metrics: {metrics_path}")
    print(f"Saved predictions: {predictions_path}")


if __name__ == "__main__":
    main()
