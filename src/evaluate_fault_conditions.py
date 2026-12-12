
"""Baseline comparison and fault-conditioned thermal model evaluation."""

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

OUTPUT_DIR = Path("data/experiments/fault_evaluation")
PLOT_DIR = OUTPUT_DIR / "plots"


def get_metrics(actual, predicted):
    if len(actual) == 0:
        return {"count": 0, "MAE": None, "RMSE": None}

    return {
        "count": int(len(actual)),
        "MAE": float(mean_absolute_error(actual, predicted)),
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, predicted)
        ))
    }


def format_metric(value):
    """Format a metric while preserving empty-subset N/A values."""
    return "N/A" if value is None else f"{value:.6f}"


def evaluate_subset(actual, predictions):
    """Evaluate three predictors for all three temperature zones."""


    result = {}

    for i in range(3):
        zone = f"zone_{i+1}"

        result[zone] = {
            "zero_baseline": get_metrics(
                actual[:, i],
                predictions["zero"][:, i]
            ),
            "training_mean_baseline": get_metrics(
                actual[:, i],
                predictions["mean"][:, i]
            ),
            "ridge": get_metrics(
                actual[:, i],
                predictions["ridge"][:, i]
            )
        }

    return result


def main():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # 1. Load dataset and existing trained model
    # --------------------------------------------------

    df = pd.read_csv(DATA_PATH)

    bundle = joblib.load(MODEL_PATH)

    model = bundle["model"]
    features = bundle["features"]
    targets = bundle["targets"]

    df = df.dropna(
        subset=features + targets + ["run_id", "fault_status", "failed_fan"]
    ).copy()

    X = df[features]
    y = df[targets]
    groups = df["run_id"]

    # --------------------------------------------------
    # 2. Reproduce exact original run-wise split
    # --------------------------------------------------

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]
    y_test = y.iloc[test_idx]

    test_df = df.iloc[test_idx].copy()

    actual = y_test.to_numpy()

    # --------------------------------------------------
    # 3. Generate three sets of predictions
    # --------------------------------------------------

    ridge_predictions = model.predict(X_test)

    zero_predictions = np.zeros_like(actual)

    # Mean baseline uses training targets only.
    training_mean = y_train.mean(axis=0).to_numpy()

    mean_predictions = np.tile(
        training_mean,
        (len(actual), 1)
    )

    predictions = {
        "zero": zero_predictions,
        "mean": mean_predictions,
        "ridge": ridge_predictions
    }

    # --------------------------------------------------
    # 4. Evaluate all observations
    # --------------------------------------------------

    report = {}

    report["overall"] = evaluate_subset(
        actual,
        predictions
    )

    # --------------------------------------------------
    # 5. Evaluate normal and fault conditions
    # --------------------------------------------------

    conditions = {
        "normal": test_df["fault_status"].to_numpy() == 0,
        "fan_1_failure": test_df["failed_fan"].to_numpy() == 0,
        "fan_2_failure": test_df["failed_fan"].to_numpy() == 1,
        "fan_3_failure": test_df["failed_fan"].to_numpy() == 2
    }

    for name, mask in conditions.items():

        report[name] = {
            "runs": sorted(
                test_df.loc[mask, "run_id"].unique().tolist()
            ),
            "metrics": evaluate_subset(
                actual[mask],
                {
                    key: value[mask]
                    for key, value in predictions.items()
                }
            )
        }

    # --------------------------------------------------
    # 6. Save observation-level diagnostic data
    # --------------------------------------------------

    results = pd.DataFrame({
        "run_id": test_df["run_id"].to_numpy(),
        "fault_status": test_df["fault_status"].to_numpy(),
        "failed_fan": test_df["failed_fan"].to_numpy()
    })

    for fan in range(1, 4):
        results[f"fan_{fan}_rpm"] = test_df[
            f"fan_{fan}_rpm"
        ].to_numpy()

    for zone in range(1, 4):

        i = zone - 1

        results[f"actual_zone_{zone}"] = actual[:, i]

        for name, prediction in predictions.items():

            results[f"{name}_zone_{zone}"] = prediction[:, i]

            results[f"{name}_residual_zone_{zone}"] = (
                actual[:, i] - prediction[:, i]
            )

    results.to_csv(
        OUTPUT_DIR / "fault_condition_predictions.csv",
        index=False
    )

    # --------------------------------------------------
    # 7. Print performance comparison
    # --------------------------------------------------

    for condition, data in report.items():

        print(f"\n========== {condition.upper()} ==========")

        if condition == "overall":
            zone_metrics = data
        else:
            print("Testing runs:", data["runs"])
            zone_metrics = data["metrics"]

        for zone, values in zone_metrics.items():

            print(f"\n{zone.upper()}")

            for method, scores in values.items():

                print(
                    f"{method:22s} "
                    f"MAE={format_metric(scores['MAE'])} "
                    f"RMSE={format_metric(scores['RMSE'])} "
                    f"N={scores['count']}"
                )

    # --------------------------------------------------
    # 8. Save numerical report
    # --------------------------------------------------

    with open(OUTPUT_DIR / "fault_metrics.json", "w") as f:
        json.dump(report, f, indent=4)

    # --------------------------------------------------
    # 9. Cross-zone fan residual analysis
    # --------------------------------------------------

    fig, axes = plt.subplots(
        3, 3,
        figsize=(17, 13)
    )

    for zone in range(1, 4):

        residual = (
            actual[:, zone - 1]
            - ridge_predictions[:, zone - 1]
        )

        for fan in range(1, 4):

            ax = axes[zone - 1, fan - 1]

            rpm = test_df[
                f"fan_{fan}_rpm"
            ].to_numpy()

            ax.scatter(
                rpm,
                residual,
                alpha=0.25,
                s=8
            )

            ax.axhline(0, color="red", linestyle="--")

            ax.set_title(
                f"Zone {zone} residual vs Fan {fan} RPM"
            )

            ax.set_xlabel(f"Fan {fan} RPM")
            ax.set_ylabel("Residual (°C)")
            ax.grid(True)

    fig.suptitle(
        "Cross-Zone Thermal Prediction Residual Analysis"
    )

    fig.tight_layout()

    fig.savefig(
        PLOT_DIR / "cross_zone_fan_residuals.png",
        dpi=150
    )

    plt.close(fig)

    # --------------------------------------------------
    # 10. Save final run and dataset information
    # --------------------------------------------------

    print("\n========== EXPERIMENT INFORMATION ==========")

    print("Training observations:", len(train_idx))
    print("Testing observations:", len(test_idx))

    print(
        "Training runs:",
        sorted(groups.iloc[train_idx].unique().tolist())
    )

    print(
        "Testing runs:",
        sorted(groups.iloc[test_idx].unique().tolist())
    )

    print("\nSaved report:", OUTPUT_DIR / "fault_metrics.json")
    print("Saved predictions:", OUTPUT_DIR / "fault_condition_predictions.csv")
    print("Saved plot:", PLOT_DIR / "cross_zone_fan_residuals.png")

    print("\nFault-conditioned evaluation completed.")


if __name__ == "__main__":
    main()
