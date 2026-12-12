
"""Comprehensive evaluation of the trained multi-output thermal predictor."""

from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error


DATA_PATH = Path("data/processed/clean_dataset.csv")
MODEL_PATH = Path("models/thermal_ridge.joblib")
OUTPUT_DIR = Path("data/experiments/model_evaluation")
PLOT_DIR = OUTPUT_DIR / "plots"

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
HEAT = [f"workload_zone_{i}" for i in range(1, 4)]


def calculate_metrics(actual, predicted):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    return {"MAE": float(mae), "RMSE": float(rmse)}


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load data and trained model
    df = pd.read_csv(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    features = bundle["features"]
    targets = bundle["targets"]

    required = features + targets + ["run_id"]
    df = df.dropna(subset=required).copy()

    X = df[features]
    y = df[targets]
    groups = df["run_id"]

    # 2. Reproduce the original run-wise holdout
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_test = X.iloc[test_idx]
    y_test = y.iloc[test_idx]

    test_df = df.iloc[test_idx].copy()

    # 3. Generate predictions
    predictions = model.predict(X_test)

    results = pd.DataFrame(index=test_df.index)

    results["run_id"] = test_df["run_id"].values

    metrics = {}

    for i in range(3):
        zone = i + 1

        actual_delta = y_test.iloc[:, i].to_numpy()
        predicted_delta = predictions[:, i]

        current_temp = test_df[
            f"temperature_zone_{zone}"
        ].to_numpy()

        # Reconstruct absolute next-step temperatures
        actual_temp = current_temp + actual_delta
        predicted_temp = current_temp + predicted_delta

        delta_error = actual_delta - predicted_delta
        temp_error = actual_temp - predicted_temp

        # Save predictions and residuals
        results[f"actual_delta_zone_{zone}"] = actual_delta
        results[f"predicted_delta_zone_{zone}"] = predicted_delta
        results[f"delta_residual_zone_{zone}"] = delta_error

        results[f"actual_temp_zone_{zone}"] = actual_temp
        results[f"predicted_temp_zone_{zone}"] = predicted_temp
        results[f"temp_residual_zone_{zone}"] = temp_error

        metrics[f"zone_{zone}"] = {
            "delta_temperature": calculate_metrics(
                actual_delta, predicted_delta
            ),
            "absolute_temperature": calculate_metrics(
                actual_temp, predicted_temp
            )
        }

    # 4. Include operating conditions
    for column in RPM + HEAT + ["ambient_temperature"]:
        results[column] = test_df[column].values

    results.to_csv(
        OUTPUT_DIR / "test_predictions.csv",
        index=False
    )

    with open(OUTPUT_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=4)

    # 5. Report dataset and split information
    train_runs = sorted(groups.iloc[train_idx].unique().tolist())
    test_runs = sorted(groups.iloc[test_idx].unique().tolist())

    print("\n========== DATASET INFORMATION ==========")
    print("Total usable observations:", len(df))
    print("Training observations:", len(train_idx))
    print("Testing observations:", len(test_idx))
    print("Training runs:", train_runs)
    print("Testing runs:", test_runs)

    print("\n========== MODEL PERFORMANCE ==========")

    for zone, values in metrics.items():
        print(f"\n{zone.upper()}")

        for metric_type, scores in values.items():
            print(metric_type)
            print(f"  MAE:  {scores['MAE']:.6f} degC")
            print(f"  RMSE: {scores['RMSE']:.6f} degC")

    # 6. Plot actual vs predicted temperature changes
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for i, ax in enumerate(axes):
        actual = results[f"actual_delta_zone_{i+1}"]
        predicted = results[f"predicted_delta_zone_{i+1}"]

        ax.scatter(actual, predicted, alpha=0.35, s=10)

        low = min(actual.min(), predicted.min())
        high = max(actual.max(), predicted.max())

        ax.plot([low, high], [low, high], "r--")

        ax.set_title(f"Zone {i+1}")
        ax.set_xlabel("Actual Δ Temperature (°C)")
        ax.set_ylabel("Predicted Δ Temperature (°C)")
        ax.grid(True)

    fig.suptitle("Actual vs Predicted Temperature Changes")
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "actual_vs_predicted.png",
        dpi=150
    )
    plt.close(fig)

    # 7. Plot residual distributions
    fig, axes = plt.subplots(1, 3, figsize=(17, 5))

    for i, ax in enumerate(axes):
        residual = results[f"delta_residual_zone_{i+1}"]

        ax.hist(residual, bins=50)
        ax.axvline(0, color="red", linestyle="--")

        ax.set_title(f"Zone {i+1}")
        ax.set_xlabel("Residual (°C)")
        ax.set_ylabel("Frequency")
        ax.grid(True)

    fig.suptitle("Temperature Prediction Residual Distributions")
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "residual_distributions.png",
        dpi=150
    )
    plt.close(fig)

    # 8. Plot residuals against operating conditions
    fig, axes = plt.subplots(3, 2, figsize=(14, 13))

    for i in range(3):
        zone = i + 1
        residual = results[f"delta_residual_zone_{zone}"]

        axes[i, 0].scatter(
            results[f"fan_{zone}_rpm"],
            residual,
            alpha=0.3,
            s=10
        )

        axes[i, 0].set_title(
            f"Zone {zone}: Residual vs Fan {zone} RPM"
        )
        axes[i, 0].set_xlabel("Fan RPM")
        axes[i, 0].set_ylabel("Residual (°C)")
        axes[i, 0].grid(True)

        axes[i, 1].scatter(
            results[f"workload_zone_{zone}"],
            residual,
            alpha=0.3,
            s=10
        )

        axes[i, 1].set_title(
            f"Zone {zone}: Residual vs Workload"
        )
        axes[i, 1].set_xlabel("Workload")
        axes[i, 1].set_ylabel("Residual (°C)")
        axes[i, 1].grid(True)

    fig.suptitle("Prediction Error vs Operating Conditions")
    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "residuals_vs_conditions.png",
        dpi=150
    )
    plt.close(fig)

    # 9. Report results
    print("\n========== OUTPUT FILES ==========")
    print("Predictions:", OUTPUT_DIR / "test_predictions.csv")
    print("Metrics:", OUTPUT_DIR / "metrics.json")
    print("Plots:", PLOT_DIR)
    print("\nEvaluation completed successfully.")


if __name__ == "__main__":
    main()
