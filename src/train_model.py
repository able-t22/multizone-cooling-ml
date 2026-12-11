"""Train a multi-output one-step thermal predictor with run-wise holdout."""
from pathlib import Path
import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
RPM_LAG = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
HEAT = [f"workload_zone_{i}" for i in range(1, 4)]
FEATURES = TEMP + RPM + RPM_LAG + HEAT + ["ambient_temperature"]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/processed/clean_dataset.csv")
    parser.add_argument("--model-out", default="models/thermal_ridge.joblib")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    # Keep only rows with all model inputs and targets.
    df = df.dropna(subset=FEATURES + TARGETS + ["run_id"])
    X, y, groups = df[FEATURES], df[TARGETS], df["run_id"]

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    model = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=1.0))
    ])
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    print("Held-out experimental runs:", sorted(groups.iloc[test_idx].unique().tolist()))
    for i, target in enumerate(TARGETS):
        mae = mean_absolute_error(y_test.iloc[:, i], pred[:, i])
        rmse = mean_squared_error(y_test.iloc[:, i], pred[:, i]) ** 0.5
        print(f"{target}: MAE={mae:.5f} degC/step, RMSE={rmse:.5f} degC/step")

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "targets": TARGETS},
                args.model_out)
    print(f"Saved trained model to {args.model_out}")

if __name__ == "__main__":
    main()
