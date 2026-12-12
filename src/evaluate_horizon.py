"""Evaluate recursive multi-step temperature predictions on held-out runs.

Future fan RPM, lagged RPM, workload and ambient temperature are supplied from
the held-out simulation trace. Only zone temperatures are recursively predicted.
This isolates thermal-state prediction error from future-control forecasting.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
RPM_LAG = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
HEAT = [f"workload_zone_{i}" for i in range(1, 4)]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]


def parse_horizons(value: str) -> list[int]:
    try:
        horizons = sorted({int(part.strip()) for part in value.split(",")})
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Horizons must be comma-separated integers") from exc
    if not horizons or horizons[0] < 1:
        raise argparse.ArgumentTypeError("Every horizon must be >= 1")
    return horizons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/processed/clean_dataset.csv")
    parser.add_argument("--model", default="models/thermal_ridge.joblib")
    parser.add_argument("--out-dir", default="data/experiments/horizon_evaluation")
    parser.add_argument("--horizons", type=parse_horizons, default=parse_horizons("1,5,10,20,30"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--max-starts-per-run", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.test_size < 1.0:
        parser.error("--test-size must be between 0 and 1")
    if args.max_starts_per_run < 1:
        parser.error("--max-starts-per-run must be >= 1")

    df = pd.read_csv(args.input).sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    required = ["run_id", "timestamp", *TEMP, *RPM, *RPM_LAG, *HEAT, "ambient_temperature"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Input dataset is missing columns: {missing}")

    bundle = joblib.load(args.model)
    model = bundle["model"]
    features = bundle["features"]
    required_features = set(TEMP + RPM + RPM_LAG + HEAT + ["ambient_temperature"])
    if set(features) != required_features:
        raise ValueError(
            "Model feature schema does not match this evaluator. "
            f"Expected {sorted(required_features)}, got {features}"
        )

    splitter = GroupShuffleSplit(n_splits=1, test_size=args.test_size, random_state=args.seed)
    dummy_x = np.zeros((len(df), 1))
    _, test_idx = next(splitter.split(dummy_x, groups=df["run_id"]))
    test_run_ids = set(df.iloc[test_idx]["run_id"].unique().tolist())

    records: list[dict] = []
    run_count = 0
    for run_id, run in df[df["run_id"].isin(test_run_ids)].groupby("run_id", sort=True):
        run = run.reset_index(drop=True)
        max_horizon = max(args.horizons)
        possible_starts = len(run) - max_horizon
        if possible_starts < 1:
            continue
        starts = np.linspace(
            0, possible_starts - 1,
            num=min(args.max_starts_per_run, possible_starts),
            dtype=int,
        )
        run_count += 1

        for start in starts:
            predicted_temp = run.loc[start, TEMP].to_numpy(dtype=float)
            for step in range(1, max_horizon + 1):
                future = run.iloc[start + step]
                row = {
                    **{TEMP[i]: predicted_temp[i] for i in range(3)},
                    **{col: float(future[col]) for col in RPM + RPM_LAG + HEAT},
                    "ambient_temperature": float(future["ambient_temperature"]),
                }
                x = pd.DataFrame([row], columns=features)
                delta = np.asarray(model.predict(x), dtype=float).reshape(-1)
                if delta.size != 3 or not np.all(np.isfinite(delta)):
                    raise ValueError(f"Invalid model output at run {run_id}, step {step}: {delta}")
                predicted_temp = predicted_temp + delta

                if step in args.horizons:
                    actual_temp = future[TEMP].to_numpy(dtype=float)
                    for zone in range(3):
                        records.append({
                            "run_id": run_id,
                            "start_index": int(start),
                            "horizon": step,
                            "zone": zone + 1,
                            "actual_temperature": float(actual_temp[zone]),
                            "predicted_temperature": float(predicted_temp[zone]),
                            "error": float(predicted_temp[zone] - actual_temp[zone]),
                        })

    if not records:
        raise RuntimeError("No evaluation samples were produced; check dataset length and horizons.")

    detail = pd.DataFrame(records)
    summary = []
    for (horizon, zone), group in detail.groupby(["horizon", "zone"], sort=True):
        summary.append({
            "horizon_steps": int(horizon),
            "zone": int(zone),
            "samples": int(len(group)),
            "mae_degC": float(mean_absolute_error(group["actual_temperature"], group["predicted_temperature"])),
            "rmse_degC": float(mean_squared_error(group["actual_temperature"], group["predicted_temperature"]) ** 0.5),
            "bias_degC": float(group["error"].mean()),
        })

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "horizon_predictions.csv"
    summary_path = out_dir / "horizon_metrics.csv"
    report_path = out_dir / "horizon_metrics.json"
    detail.to_csv(detail_path, index=False)
    pd.DataFrame(summary).to_csv(summary_path, index=False)

    report = {
        "evaluation": "recursive multi-step prediction with known future exogenous inputs",
        "test_run_ids": sorted(test_run_ids),
        "evaluated_run_count": run_count,
        "horizons_steps": args.horizons,
        "max_starts_per_run": args.max_starts_per_run,
        "sample_count": int(len(detail)),
        "metrics": summary,
        "limitations": [
            "Future fan RPM, workload and ambient temperature are taken from the held-out trace.",
            "This is a conditional thermal-state forecast, not a forecast of future controls or workload.",
            "The plant and dataset are synthetic; results are simulation evidence only.",
        ],
    }
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"Evaluated held-out runs: {sorted(test_run_ids)}")
    print(pd.DataFrame(summary).to_string(index=False, float_format=lambda x: f"{x:.5f}"))
    print(f"Saved detailed predictions: {detail_path}")
    print(f"Saved metrics: {summary_path} and {report_path}")


if __name__ == "__main__":
    main()
