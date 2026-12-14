"""Paired, run-disjoint feature ablation and operating-condition holdouts.

Run after the main measured-data pipeline:
    python -m real_world_thermal.feature_ablation --seeds 42 7 21 84 123

This study fixes Ridge(alpha=10) to isolate feature-set effects. It is a
sensitivity analysis, not a model-selection result and not a replacement for
the grouped-CV champion benchmark in pipeline.py.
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
    AAU_FEATURES,
    AAU_HISTORY_FEATURES,
    AAU_EXTENDED_HISTORY_FEATURES,
    AAU_TARGET,
    BMC_CATEGORICAL,
    BMC_HISTORY_FEATURES,
    BMC_EXTENDED_HISTORY_FEATURES,
    BMC_NUMERIC_CANDIDATES,
    BMC_ZONES,
    PROCESSED,
    OUT,
    build_preprocessor,
)

MODEL_ALPHA = 10.0
MIN_CATEGORY_RUNS = 5


def canonical_workload_family(value: Any) -> str:
    """Coarsen descriptive workload labels without changing the source label."""
    label = str(value).strip().casefold()
    if "for-and-join" in label:
        return "for_and_join"
    if "idle" in label:
        return "idle"
    if "stress" in label:
        return "stress"
    if "kernel" in label:
        return "kernel"
    if "jenkins" in label:
        return "jenkins"
    if "specint" in label:
        return "specint2006"
    if "google" in label:
        return "google_v1"
    if "llama" in label:
        return "llamabench"
    return "other"


def canonical_fan_family(value: Any) -> str:
    """Map source fan-mode labels into broad controller families."""
    mode = str(value).strip().casefold()
    if mode.startswith("pwm"):
        return "pwm"
    if mode.startswith("pid") or mode.startswith("ppid"):
        return "pid"
    if "teap" in mode:
        return "teap"
    return "other"


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    truth_2d = np.asarray(y_true, dtype=float)
    prediction_2d = np.asarray(y_pred, dtype=float)
    truth = truth_2d.reshape(-1)
    prediction = prediction_2d.reshape(-1)
    return {
        "mae": float(mean_absolute_error(truth, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(truth, prediction))),
        "r2": float(r2_score(truth_2d, prediction_2d, multioutput="uniform_average"))
        if len(truth_2d) > 1 else float("nan"),
    }


def _fit_predict(
    train: pd.DataFrame,
    test: pd.DataFrame,
    targets: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    """Fit only on training runs and return metadata aligned to scored rows."""
    numeric = [
        column for column in numeric_features
        if column in train.columns
        and pd.to_numeric(train[column], errors="coerce").notna().any()
    ]
    categorical = [
        column for column in categorical_features
        if column in train.columns and train[column].notna().any()
    ]
    if not numeric and not categorical:
        raise ValueError("No usable features in training rows")
    feature_columns = numeric + categorical
    model = Pipeline([
        ("preprocess", build_preprocessor(numeric, categorical)),
        ("ridge", Ridge(alpha=MODEL_ALPHA)),
    ])
    y_train = train[targets].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    y_test = test[targets].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    valid_train = np.isfinite(y_train).all(axis=1)
    valid_test = np.isfinite(y_test).all(axis=1)
    if not valid_train.any():
        raise ValueError("No training rows have complete finite targets")
    if not valid_test.any():
        raise ValueError("No test rows have complete finite targets")

    # Keep metadata aligned with the exact rows that are fitted/scored. This is
    # important for per-run diagnostics when some target rows are incomplete.
    scored_train = train.loc[valid_train].reset_index(drop=True)
    scored_test = test.loc[valid_test].reset_index(drop=True)
    y_train, y_test = y_train[valid_train], y_test[valid_test]

    model.fit(scored_train[feature_columns], y_train)
    prediction = np.asarray(model.predict(scored_test[feature_columns]), dtype=float)
    if prediction.ndim == 1:
        prediction = prediction.reshape(-1, 1)
    return y_test, prediction, scored_train, scored_test


def _evaluate_pair(
    dataset_name: str,
    frame: pd.DataFrame,
    targets: list[str],
    base_numeric: list[str],
    categorical: list[str],
    history_features: list[str],
    extended_history_features: list[str],
    train: pd.DataFrame,
    test: pd.DataFrame,
    *,
    split_name: str,
    split_value: str,
    seed: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    run_records: list[dict[str, Any]] = []
    overlap = sorted(set(train["run_id"].astype(str)) & set(test["run_id"].astype(str)))
    if overlap:
        raise RuntimeError(f"Run leakage in {dataset_name}/{split_name}: {overlap[:5]}")

    for variant, numeric in (
        ("no_history", base_numeric),
        ("history_v1", base_numeric + history_features),
        ("history_v2", base_numeric + history_features + extended_history_features),
    ):
        y_true, prediction, scored_train, scored_test = _fit_predict(
            train, test, targets, numeric, categorical
        )
        zero = np.zeros_like(y_true)
        scored = _metrics(y_true, prediction)
        persistence = _metrics(y_true, zero)
        improvement = (
            100.0 * (persistence["mae"] - scored["mae"]) / persistence["mae"]
            if persistence["mae"] > 0 else float("nan")
        )
        records.append({
            "dataset": dataset_name,
            "split": split_name,
            "heldout_category": split_value,
            "seed": seed,
            "variant": variant,
            "model": f"Ridge(alpha={MODEL_ALPHA:g})",
            **scored,
            "persistence_mae": persistence["mae"],
            "persistence_rmse": persistence["rmse"],
            "improvement_vs_persistence_pct": improvement,
            "train_runs": int(scored_train["run_id"].nunique()),
            "test_runs": int(scored_test["run_id"].nunique()),
            "train_rows": int(len(scored_train)),
            "test_rows": int(len(scored_test)),
            "run_overlap": len(overlap),
        })

        # Per-run scores are important because large runs must not hide a
        # complete failure on a small workload or control mode.
        run_ids = scored_test["run_id"].astype(str).to_numpy()
        abs_error = np.abs(y_true - prediction)
        abs_persistence = np.abs(y_true)
        for run_id in sorted(set(run_ids)):
            positions = np.flatnonzero(run_ids == run_id)
            run_true = y_true[positions]
            run_pred = prediction[positions]
            run_record: dict[str, Any] = {
                "dataset": dataset_name,
                "split": split_name,
                "heldout_category": split_value,
                "seed": seed,
                "variant": variant,
                "run_id": run_id,
                "rows": int(len(positions)),
                "mae": float(abs_error[positions].mean()),
                "persistence_mae": float(abs_persistence[positions].mean()),
            }
            for field in ("workload_label", "fan_mode", "governor"):
                if field in scored_test.columns:
                    values = scored_test.loc[scored_test["run_id"].astype(str) == run_id, field].dropna()
                    run_record[field] = str(values.iloc[0]) if len(values) else "unknown"
            run_records.append(run_record)
    return records, run_records


def run_feature_ablation(
    *, seeds: list[int] | None = None,
    min_category_runs: int = MIN_CATEGORY_RUNS,
) -> dict[str, Any]:
    """Run paired seeds plus leave-one-workload/fan-family-out holdouts."""
    seeds = seeds or [42, 7, 21, 84, 123]
    output = OUT / "feature_ablation"
    output.mkdir(parents=True, exist_ok=True)

    datasets: list[tuple[str, pd.DataFrame, list[str], list[str], list[str], list[str], list[str]]] = []
    bmc_path = PROCESSED / "bmc_component_temperature_transitions.csv"
    aau_path = PROCESSED / "aau_inlet_temperature_transitions.csv"
    if bmc_path.is_file():
        bmc = pd.read_csv(bmc_path)
        bmc_targets = [f"target_delta_{zone}" for zone in BMC_ZONES]
        bmc_history_all = set(BMC_HISTORY_FEATURES + BMC_EXTENDED_HISTORY_FEATURES)
        base_numeric = [c for c in BMC_NUMERIC_CANDIDATES if c not in bmc_history_all]
        datasets.append(("bmc_one_step", bmc, bmc_targets, base_numeric,
                         list(BMC_CATEGORICAL), list(BMC_HISTORY_FEATURES),
                         list(BMC_EXTENDED_HISTORY_FEATURES)))
        horizon_targets = [f"target_delta_60s_{zone}" for zone in BMC_ZONES]
        if all(c in bmc.columns for c in horizon_targets):
            horizon = bmc.dropna(subset=horizon_targets + ["target_60s_actual_interval_seconds"]).copy()
            datasets.append(("bmc_60s", horizon, horizon_targets, base_numeric,
                             list(BMC_CATEGORICAL), list(BMC_HISTORY_FEATURES),
                             list(BMC_EXTENDED_HISTORY_FEATURES)))
    if aau_path.is_file():
        aau = pd.read_csv(aau_path)
        datasets.append(("aau_inlet", aau, list(AAU_TARGET), list(AAU_FEATURES),
                         [], list(AAU_HISTORY_FEATURES), list(AAU_EXTENDED_HISTORY_FEATURES)))

    summary_rows: list[dict[str, Any]] = []
    run_rows: list[dict[str, Any]] = []
    for dataset_name, frame, targets, base_numeric, categorical, history, extended in datasets:
        if frame["run_id"].nunique() < 5:
            continue
        groups = frame["run_id"].astype(str)
        for seed in seeds:
            splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=int(seed))
            train_idx, test_idx = next(splitter.split(frame, frame[targets], groups))
            train = frame.iloc[train_idx].reset_index(drop=True)
            test = frame.iloc[test_idx].reset_index(drop=True)
            metrics, runs = _evaluate_pair(
                dataset_name, frame, targets, base_numeric, categorical, history, extended,
                train, test, split_name="seeded_run_holdout", split_value="all",
                seed=int(seed),
            )
            summary_rows.extend(metrics)
            run_rows.extend(runs)

    # Leave an entire workload family or controller family out. The held-out
    # raw category strings are unseen to the one-hot encoder at training time.
    if bmc_path.is_file():
        bmc = pd.read_csv(bmc_path)
        bmc["workload_family"] = bmc["workload_label"].map(canonical_workload_family)
        bmc["fan_family"] = bmc["fan_mode"].map(canonical_fan_family)
        targets = [f"target_delta_{zone}" for zone in BMC_ZONES]
        bmc_history_all = set(BMC_HISTORY_FEATURES + BMC_EXTENDED_HISTORY_FEATURES)
        base_numeric = [c for c in BMC_NUMERIC_CANDIDATES if c not in bmc_history_all]
        for dimension in ("workload_family", "fan_family"):
            run_metadata = bmc[["run_id", dimension]].drop_duplicates("run_id")
            counts = run_metadata.groupby(dimension)["run_id"].nunique()
            for category, count in counts.items():
                if category == "other" or int(count) < int(min_category_runs):
                    continue
                heldout_runs = set(
                    run_metadata.loc[run_metadata[dimension] == category, "run_id"].astype(str)
                )
                train_runs = set(
                    run_metadata.loc[run_metadata[dimension] != category, "run_id"].astype(str)
                )
                train = bmc[bmc["run_id"].astype(str).isin(train_runs)].reset_index(drop=True)
                test = bmc[bmc["run_id"].astype(str).isin(heldout_runs)].reset_index(drop=True)
                if train["run_id"].nunique() < 5 or test["run_id"].nunique() < int(min_category_runs):
                    continue
                metrics, runs = _evaluate_pair(
                    f"bmc_{dimension}", bmc, targets, base_numeric, list(BMC_CATEGORICAL),
                    list(BMC_HISTORY_FEATURES), list(BMC_EXTENDED_HISTORY_FEATURES),
                    train, test, split_name="leave_one_category_out",
                    split_value=str(category), seed=None,
                )
                summary_rows.extend(metrics)
                run_rows.extend(runs)

    summary_frame = pd.DataFrame(summary_rows)
    per_run_frame = pd.DataFrame(run_rows)
    summary_frame.to_csv(output / "metrics.csv", index=False)
    per_run_frame.to_csv(output / "per_run_metrics.csv", index=False)

    aggregate_rows = []
    for (dataset, split, variant), group in summary_frame.groupby(["dataset", "split", "variant"]):
        aggregate_rows.append({
            "dataset": dataset,
            "split": split,
            "variant": variant,
            "n_evaluations": int(len(group)),
            "mae_mean": float(group["mae"].mean()),
            "mae_std": float(group["mae"].std(ddof=1)) if len(group) > 1 else 0.0,
            "rmse_mean": float(group["rmse"].mean()),
            "rmse_std": float(group["rmse"].std(ddof=1)) if len(group) > 1 else 0.0,
            "r2_mean": float(group["r2"].mean()),
            "persistence_mae_mean": float(group["persistence_mae"].mean()),
            "mean_improvement_vs_persistence_pct": float(group["improvement_vs_persistence_pct"].mean()),
            "evaluations_beating_persistence": int((group["improvement_vs_persistence_pct"] > 0).sum()),
            "evaluations": int(len(group)),
            "all_splits_run_disjoint": bool((group["run_overlap"] == 0).all()),
        })
    result = {
        "study": "paired run-wise history-feature ablation and category holdouts",
        "model": f"Ridge(alpha={MODEL_ALPHA:g}) fixed for feature sensitivity; not model selection",
        "seeds": [int(seed) for seed in seeds],
        "minimum_category_runs": int(min_category_runs),
        "evidence_type": "measured public BMC/AAU telemetry; source-system-specific",
        "results": aggregate_rows,
    }
    (output / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# Multi-seed feature ablation and operating-condition generalization",
        "",
        f"- Fixed estimator: Ridge(alpha={MODEL_ALPHA:g}).",
        f"- Run-wise split seeds: {', '.join(str(seed) for seed in seeds)}.",
        f"- Category holdout minimum: {min_category_runs} independent runs.",
        "- History v1 uses previous-sample temperature deltas and elapsed interval.",
        "- History v2 adds per-second temperature/fan RPM slopes and two-observation deltas/slopes, all from past/current samples only.",
        "- Future targets and the next-observation interval are never used as predictors.",
        "- This paired fixed-estimator study isolates feature-set sensitivity; it is not a model-selection result.",
        "- The primary grouped-CV benchmark remains the model-selection result.",
        "",
        "## Aggregate results",
        "",
        "| Dataset | Split | Variant | MAE | RMSE | R² | Mean change vs persistence | Beats persistence |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate_rows:
        lines.append(
            f"| {row['dataset']} | {row['split']} | {row['variant']} | "
            f"{row['mae_mean']:.6f} | {row['rmse_mean']:.6f} | {row['r2_mean']:.4f} | "
            f"{row['mean_improvement_vs_persistence_pct']:.2f}% | "
            f"{row['evaluations_beating_persistence']}/{row['evaluations']} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- MAE is pooled across targets for the BMC multi-output task and evaluated in °C per recorded transition.",
        "- Seeded runs use disjoint source files in train and test. Category holdouts remove every run in the named category from training.",
        "- Unseen workload and fan-mode results test source-domain transfer, not arbitrary hardware transfer.",
        "- The BMC fan modes are metadata labels from the source inventory; they are not commanded PWM time-series.",
        "- No public source run constitutes a controlled N−1 fan failure campaign.",
        "- A model must be judged against persistence on each split; lower error than another ML model alone is insufficient.",
    ]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 7, 21, 84, 123])
    parser.add_argument("--min-category-runs", type=int, default=MIN_CATEGORY_RUNS)
    args = parser.parse_args()
    result = run_feature_ablation(seeds=args.seeds, min_category_runs=args.min_category_runs)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
