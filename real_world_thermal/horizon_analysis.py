"""Run-disjoint, multi-horizon BMC temperature-delta benchmark.

Run after the real-world ingestion pipeline:
    python -m real_world_thermal.horizon_analysis --seeds 42 7 21 84 123

This is a fixed Ridge(alpha=10) sensitivity benchmark, not model selection or
control validation. Future targets are generated independently within each run.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline

from .pipeline import (
    BMC_CATEGORICAL,
    BMC_NUMERIC_CANDIDATES,
    BMC_ZONES,
    PROCESSED,
    OUT,
    add_future_horizon_targets,
    build_preprocessor,
)

DEFAULT_HORIZONS_SECONDS = (60, 120, 180, 300)
DEFAULT_SEEDS = (42, 7, 21, 84, 123)
MODEL_ALPHA = 10.0
DEFAULT_TOLERANCE_SECONDS = 30.0


def add_runwise_horizon_targets(
    frame: pd.DataFrame,
    *,
    horizons_seconds: list[int] | tuple[int, ...] = DEFAULT_HORIZONS_SECONDS,
    tolerance_seconds: float = DEFAULT_TOLERANCE_SECONDS,
) -> pd.DataFrame:
    """Add future targets independently per run, never across run boundaries."""
    required = {"run_id", "timestamp", *BMC_ZONES}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Processed BMC data is missing required columns: {missing}")
    if tolerance_seconds < 0:
        raise ValueError("tolerance_seconds must be non-negative")
    horizons = [int(value) for value in horizons_seconds]
    if not horizons or any(value <= 0 for value in horizons):
        raise ValueError("horizons_seconds must contain positive integers")
    if len(set(horizons)) != len(horizons):
        raise ValueError("horizons_seconds must not contain duplicates")

    prepared_runs: list[pd.DataFrame] = []
    for _, run in frame.groupby("run_id", sort=False, dropna=False):
        part = run.copy()
        part["timestamp"] = pd.to_datetime(part["timestamp"], utc=True, errors="coerce")
        part = part.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        if part.empty:
            continue
        for horizon in horizons:
            part = add_future_horizon_targets(
                part,
                BMC_ZONES,
                horizon_seconds=float(horizon),
                tolerance_seconds=float(tolerance_seconds),
            )
        prepared_runs.append(part)
    if not prepared_runs:
        raise ValueError("No valid BMC runs were available for horizon target generation")
    return (
        pd.concat(prepared_runs, ignore_index=True)
        .sort_values(["run_id", "timestamp"])
        .reset_index(drop=True)
    )


def _metric_bundle(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    prediction = np.asarray(y_pred, dtype=float).reshape(-1)
    return {
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "r2": float(r2_score(truth, prediction)) if len(truth) > 1 else float("nan"),
    }


def _fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    targets: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Fit a fixed Ridge model and return test metadata for exactly scored rows."""
    numeric = [
        column for column in BMC_NUMERIC_CANDIDATES
        if column in train.columns
        and pd.to_numeric(train[column], errors="coerce").notna().any()
    ]
    categorical = [
        column for column in BMC_CATEGORICAL
        if column in train.columns and train[column].notna().any()
    ]
    if not numeric and not categorical:
        raise ValueError("No usable BMC predictors are available")

    feature_columns = numeric + categorical
    model = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("ridge", Ridge(alpha=MODEL_ALPHA)),
    ])
    y_train = train[targets].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y_test = test[targets].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid_train = np.isfinite(y_train).all(axis=1)
    valid_test = np.isfinite(y_test).all(axis=1)
    if not valid_train.any() or not valid_test.any():
        raise ValueError("A run-wise split has no rows with complete finite horizon targets")

    scored_train = train.loc[valid_train].reset_index(drop=True)
    scored_test = test.loc[valid_test].reset_index(drop=True)
    y_train = y_train[valid_train]
    y_test = y_test[valid_test]
    model.fit(scored_train[feature_columns], y_train)
    prediction = np.asarray(model.predict(scored_test[feature_columns]), dtype=float)
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    return y_test, prediction, scored_test


def run_horizon_analysis(
    *,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
    horizons_seconds: list[int] | tuple[int, ...] = DEFAULT_HORIZONS_SECONDS,
    tolerance_seconds: float = DEFAULT_TOLERANCE_SECONDS,
    processed_path: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate 60/120/180/300-second targets on paired run-disjoint splits."""
    source = processed_path or (PROCESSED / "bmc_component_temperature_transitions.csv")
    output = output_dir or (OUT / "horizon_analysis")
    if not source.is_file():
        raise FileNotFoundError(
            f"Processed BMC transitions not found at {source}; run the pipeline first"
        )
    frame = pd.read_csv(source)
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True, errors="coerce")
    frame = frame.dropna(subset=["timestamp", "run_id"]).copy()
    frame = add_runwise_horizon_targets(
        frame,
        horizons_seconds=horizons_seconds,
        tolerance_seconds=tolerance_seconds,
    )
    seeds_list = [int(seed) for seed in seeds]
    if len(seeds_list) < 3:
        raise ValueError("Use at least three seeds for the horizon generalization study")
    if frame["run_id"].nunique() < 5:
        raise ValueError("At least five independent BMC runs are required")

    records: list[dict[str, Any]] = []
    per_run_records: list[dict[str, Any]] = []
    for horizon in [int(value) for value in horizons_seconds]:
        targets = [f"target_delta_{horizon}s_{zone}" for zone in BMC_ZONES]
        horizon_frame = frame.dropna(subset=targets).copy()
        if horizon_frame["run_id"].nunique() < 5:
            records.append({
                "horizon_seconds": horizon,
                "seed": None,
                "status": "insufficient_runs",
                "usable_runs": int(horizon_frame["run_id"].nunique()),
                "usable_rows": int(len(horizon_frame)),
            })
            continue

        groups = horizon_frame["run_id"].astype(str)
        for seed in seeds_list:
            splitter = GroupShuffleSplit(
                n_splits=1, test_size=0.2, random_state=seed
            )
            train_idx, test_idx = next(
                splitter.split(horizon_frame, horizon_frame[targets], groups)
            )
            train = horizon_frame.iloc[train_idx].reset_index(drop=True)
            test = horizon_frame.iloc[test_idx].reset_index(drop=True)
            overlap = sorted(
                set(train["run_id"].astype(str)) & set(test["run_id"].astype(str))
            )
            if overlap:
                raise RuntimeError(
                    f"Run leakage at {horizon}s, seed {seed}: {overlap[:5]}"
                )
            y_true, prediction, scored_test = _fit_predict(train, test, targets)
            persistence = np.zeros_like(y_true)
            scored = _metric_bundle(y_true, prediction)
            baseline = _metric_bundle(y_true, persistence)
            improvement = (
                100.0 * (baseline["mae"] - scored["mae"]) / baseline["mae"]
                if baseline["mae"] > 0 else float("nan")
            )
            records.append({
                "horizon_seconds": horizon,
                "seed": seed,
                "status": "evaluated",
                "model": f"Ridge(alpha={MODEL_ALPHA:g})",
                **scored,
                "persistence_mae": baseline["mae"],
                "persistence_rmse": baseline["rmse"],
                "improvement_vs_persistence_pct": improvement,
                "train_runs": int(train["run_id"].nunique()),
                "test_runs": int(scored_test["run_id"].nunique()),
                "train_rows": int(len(train)),
                "test_rows": int(len(scored_test)),
                "run_overlap": len(overlap),
            })

            run_ids = scored_test["run_id"].astype(str).to_numpy()
            abs_error = np.abs(y_true - prediction)
            abs_persistence = np.abs(y_true)
            for run_id in sorted(set(run_ids)):
                positions = np.flatnonzero(run_ids == run_id)
                run_row: dict[str, Any] = {
                    "horizon_seconds": horizon,
                    "seed": seed,
                    "run_id": run_id,
                    "rows": int(len(positions)),
                    "mae": float(abs_error[positions].mean()),
                    "persistence_mae": float(abs_persistence[positions].mean()),
                }
                for field in ("workload_label", "fan_mode", "governor"):
                    if field in scored_test.columns:
                        values = scored_test.loc[
                            scored_test["run_id"].astype(str) == run_id, field
                        ].dropna()
                        run_row[field] = (
                            str(values.iloc[0]) if len(values) else "unknown"
                        )
                per_run_records.append(run_row)

    metrics = pd.DataFrame(records)
    per_run = pd.DataFrame(per_run_records)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    per_run.to_csv(output / "per_run_metrics.csv", index=False)

    aggregates: list[dict[str, Any]] = []
    evaluated = metrics[metrics["status"] == "evaluated"].copy()
    for horizon, group in evaluated.groupby("horizon_seconds"):
        aggregates.append({
            "horizon_seconds": int(horizon),
            "evaluations": int(len(group)),
            "mae_mean": float(group["mae"].mean()),
            "mae_std": float(group["mae"].std(ddof=1)) if len(group) > 1 else 0.0,
            "rmse_mean": float(group["rmse"].mean()),
            "r2_mean": float(group["r2"].mean()),
            "persistence_mae_mean": float(group["persistence_mae"].mean()),
            "mean_improvement_vs_persistence_pct": float(
                group["improvement_vs_persistence_pct"].mean()
            ),
            "evaluations_beating_persistence": int(
                (group["improvement_vs_persistence_pct"] > 0).sum()
            ),
            "all_splits_run_disjoint": bool((group["run_overlap"] == 0).all()),
        })
    result = {
        "study": "BMC multi-horizon temperature-delta forecast",
        "evidence_type": "measured public BMC telemetry; source-server-specific",
        "model": f"Ridge(alpha={MODEL_ALPHA:g}) fixed for horizon sensitivity; not model selection",
        "seeds": seeds_list,
        "horizons_seconds": [int(value) for value in horizons_seconds],
        "maximum_horizon_tolerance_seconds": float(tolerance_seconds),
        "run_count": int(frame["run_id"].nunique()),
        "row_count": int(len(frame)),
        "feature_policy": (
            "Current and backward-looking BMC telemetry only; no future measurements, "
            "future target intervals, or target-derived features."
        ),
        "results": aggregates,
        "insufficient_horizons": [
            row for row in records if row.get("status") != "evaluated"
        ],
        "limits": [
            "Targets are the first recorded observation at or after the requested horizon, accepted only up to horizon plus the configured tolerance.",
            "Each target is constructed inside its independent source run; no future value is read from another run.",
            "Splits hold out complete source runs, and zero-change persistence is reported on every split.",
            "The public BMC data is a four-component server benchmark, not the proposed three-zone enclosure.",
            "The dataset does not contain commanded fan PWM time series or a controlled N-1 failure campaign.",
            "This fixed Ridge study is sensitivity analysis, not production model selection or control-safety validation.",
        ],
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False), encoding="utf-8"
    )

    report_lines = [
        "# BMC multi-horizon prediction analysis",
        "",
        f"- Model: Ridge(alpha={MODEL_ALPHA:g}), fixed for horizon sensitivity.",
        f"- Run-disjoint seeds: {', '.join(map(str, seeds_list))}.",
        f"- Maximum accepted observation delay after each requested horizon: {tolerance_seconds:.1f} seconds.",
        f"- Independent source runs: {frame['run_id'].nunique()}.",
        "- Future targets are generated inside individual runs; feature columns contain only current/past telemetry.",
        "- Persistence predicts zero temperature change.",
        "",
        "## Results",
        "",
        "| Horizon | Evaluations | MAE | RMSE | R² | Persistence MAE | Mean MAE improvement | Beats persistence |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        report_lines.append(
            f"| {row['horizon_seconds']} s | {row['evaluations']} | "
            f"{row['mae_mean']:.6f} | {row['rmse_mean']:.6f} | {row['r2_mean']:.4f} | "
            f"{row['persistence_mae_mean']:.6f} | "
            f"{row['mean_improvement_vs_persistence_pct']:.2f}% | "
            f"{row['evaluations_beating_persistence']}/{row['evaluations']} |"
        )
    if result["insufficient_horizons"]:
        report_lines += ["", "## Insufficient horizons", ""]
        for row in result["insufficient_horizons"]:
            report_lines.append(
                f"- {row['horizon_seconds']} s: {row['usable_runs']} usable runs "
                f"and {row['usable_rows']} usable rows."
            )
    report_lines += ["", "## Interpretation limits", ""]
    report_lines.extend(f"- {item}" for item in result["limits"])
    (output / "report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--horizons", nargs="+", type=int, default=list(DEFAULT_HORIZONS_SECONDS))
    parser.add_argument(
        "--tolerance-seconds", type=float, default=DEFAULT_TOLERANCE_SECONDS
    )
    args = parser.parse_args()
    result = run_horizon_analysis(
        seeds=args.seeds,
        horizons_seconds=args.horizons,
        tolerance_seconds=args.tolerance_seconds,
    )
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
