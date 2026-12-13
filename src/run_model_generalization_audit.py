"""Leakage-safe generalization audit and noise-aware thermal model selection.

This audit uses five independent simulator seeds and group-wise splits. A
causal trailing moving-average temperature state is trained alongside the raw
one-step delta baseline. The reported tolerance score is regression accuracy
within an explicitly stated error tolerance, not classification accuracy.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from run_research_evaluation import (
    FEATURES,
    TARGETS,
    TEMPERATURES,
    build_experiment_frame,
)

DEFAULT_SEEDS = (2026, 2027, 2028, 2029, 2030)
DEFAULT_WINDOW = 7
TOLERANCES = (0.01, 0.02, 0.03, 0.05, 0.10)


def build_multiseed_frame(
    *, seeds: tuple[int, ...] | list[int], runs: int, steps: int
) -> pd.DataFrame:
    frames = []
    for seed in seeds:
        frame = build_experiment_frame(runs=runs, steps=steps, seed=int(seed))
        frame = frame.copy()
        frame["group_key"] = frame["run_id"].map(
            lambda run_id: f"{int(seed)}:{int(run_id)}"
        )
        frame["experiment_seed"] = int(seed)
        frames.append(frame)
    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["group_key", "timestamp"]).reset_index(drop=True)


def add_causal_temperature_filter(
    frame: pd.DataFrame, window: int = DEFAULT_WINDOW
) -> pd.DataFrame:
    """Replace temperature inputs by causal trailing means and rebuild targets.

    The rolling window is computed independently per experimental run. No
    future samples are used; the first window-1 samples are omitted so every
    retained prediction has a fully populated filter history.
    """
    if window < 1:
        raise ValueError("window must be at least 1")
    required = {"group_key", *TEMPERATURES}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing columns: {sorted(missing)}")

    result = frame.copy().sort_values(["group_key", "timestamp"]).reset_index(drop=True)
    for column in TEMPERATURES:
        result[column] = result.groupby("group_key", sort=False)[column].transform(
            lambda values: values.rolling(window=window, min_periods=window).mean()
        )
        # Build the next-step change from the same filtered temperature signal.
        result[f"target_delta_{column}"] = (
            result.groupby("group_key", sort=False)[column].shift(-1) - result[column]
        )
    return result.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)


def grouped_holdout(
    frame: pd.DataFrame, *, test_size: float = 0.20, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    groups = frame["group_key"].to_numpy()
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=test_size, random_state=random_state
    )
    train_index, test_index = next(
        splitter.split(frame[FEATURES], frame[TARGETS], groups)
    )
    train = frame.iloc[train_index].copy()
    test = frame.iloc[test_index].copy()
    train_groups = set(train["group_key"].unique())
    test_groups = set(test["group_key"].unique())
    if train_groups.intersection(test_groups):
        raise AssertionError("run leakage: an experimental run appears in train and test")
    split_info = {
        "method": "GroupShuffleSplit by seed:run_id",
        "test_fraction": float(test_size),
        "random_state": int(random_state),
        "training_rows": int(len(train)),
        "test_rows": int(len(test)),
        "training_groups": sorted(train_groups),
        "test_groups": sorted(test_groups),
        "training_group_count": len(train_groups),
        "test_group_count": len(test_groups),
        "group_overlap_count": len(train_groups.intersection(test_groups)),
    }
    return train, test, split_info


def _pipeline(name: str):
    if name.startswith("ridge_alpha_"):
        alpha = float(name.rsplit("_", 1)[1])
        return Pipeline([
            ("scale", StandardScaler()),
            ("regressor", Ridge(alpha=alpha)),
        ])
    if name == "hist_gradient_boosting":
        return MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=80,
                max_leaf_nodes=31,
                learning_rate=0.05,
                l2_regularization=2.0,
                random_state=42,
            )
        )
    if name == "persistence_zero_delta":
        return MultiOutputRegressor(
            DummyRegressor(strategy="constant", constant=0.0)
        )
    raise ValueError(f"unsupported candidate: {name}")


def _metrics(
    actual: np.ndarray, predicted: np.ndarray
) -> dict[str, Any]:
    errors = predicted - actual
    absolute = np.abs(errors)
    per_zone: dict[str, Any] = {}
    for index, target in enumerate(TARGETS):
        per_zone[target] = {
            "mae_degC_per_step": float(mean_absolute_error(actual[:, index], predicted[:, index])),
            "rmse_degC_per_step": float(mean_squared_error(actual[:, index], predicted[:, index]) ** 0.5),
            "r2": float(r2_score(actual[:, index], predicted[:, index])),
        }
    return {
        "mae_degC_per_step": float(mean_absolute_error(actual, predicted)),
        "rmse_degC_per_step": float(mean_squared_error(actual, predicted) ** 0.5),
        "r2_uniform_average": float(r2_score(actual, predicted, multioutput="uniform_average")),
        "tolerance_accuracy": {
            f"within_{tol:.2f}_degC_per_step": float(np.mean(absolute <= tol))
            for tol in TOLERANCES
        },
        "per_zone": per_zone,
    }


def _cv_candidate(
    name: str, train: pd.DataFrame, folds: int = 4
) -> tuple[dict[str, Any], np.ndarray]:
    x = train[FEATURES].to_numpy(dtype=float)
    y = train[TARGETS].to_numpy(dtype=float)
    groups = train["group_key"].to_numpy()
    cv = GroupKFold(n_splits=folds)
    fold_rows = []
    for fold, (fit_index, validation_index) in enumerate(cv.split(x, y, groups), 1):
        fit_groups = set(groups[fit_index])
        validation_groups = set(groups[validation_index])
        if fit_groups.intersection(validation_groups):
            raise AssertionError("run leakage detected inside grouped cross-validation")
        model = _pipeline(name)
        model.fit(x[fit_index], y[fit_index])
        fit_prediction = model.predict(x[fit_index])
        validation_prediction = model.predict(x[validation_index])
        fit_metric = _metrics(y[fit_index], fit_prediction)
        validation_metric = _metrics(y[validation_index], validation_prediction)
        fold_rows.append({
            "fold": fold,
            "training_groups": len(fit_groups),
            "validation_groups": len(validation_groups),
            "train_mae": fit_metric["mae_degC_per_step"],
            "validation_mae": validation_metric["mae_degC_per_step"],
            "validation_rmse": validation_metric["rmse_degC_per_step"],
            "validation_r2": validation_metric["r2_uniform_average"],
        })
    train_mae = np.asarray([row["train_mae"] for row in fold_rows])
    validation_mae = np.asarray([row["validation_mae"] for row in fold_rows])
    validation_rmse = np.asarray([row["validation_rmse"] for row in fold_rows])
    summary = {
        "candidate": name,
        "folds": fold_rows,
        "cv_train_mae_mean": float(train_mae.mean()),
        "cv_validation_mae_mean": float(validation_mae.mean()),
        "cv_validation_mae_std": float(validation_mae.std(ddof=0)),
        "cv_validation_rmse_mean": float(validation_rmse.mean()),
        "cv_validation_r2_mean": float(np.mean([r["validation_r2"] for r in fold_rows])),
        "generalization_gap_mae": float(validation_mae.mean() - train_mae.mean()),
        "generalization_gap_relative": float(
            (validation_mae.mean() - train_mae.mean()) / max(train_mae.mean(), 1e-12)
        ),
    }
    return summary, validation_mae


def _group_learning_curve(
    model_name: str, train: pd.DataFrame, *, random_state: int = 2026
) -> list[dict[str, Any]]:
    """Use an inner run-wise validation split; the outer test set stays untouched."""
    groups = np.asarray(sorted(train["group_key"].unique()))
    inner = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=random_state)
    fit_idx, validation_idx = next(
        inner.split(groups.reshape(-1, 1), groups=groups)
    )
    fit_groups = groups[fit_idx]
    validation_groups = set(groups[validation_idx])
    x_val_frame = train[train["group_key"].isin(validation_groups)]
    x_val = x_val_frame[FEATURES].to_numpy(float)
    y_val = x_val_frame[TARGETS].to_numpy(float)
    rng = np.random.default_rng(random_state)
    shuffled = rng.permutation(fit_groups)
    fractions = (0.20, 0.40, 0.60, 0.80, 1.0)
    output = []
    for fraction in fractions:
        count = max(5, int(round(len(shuffled) * fraction)))
        selected_groups = set(shuffled[:count])
        fit_frame = train[train["group_key"].isin(selected_groups)]
        x_fit = fit_frame[FEATURES].to_numpy(float)
        y_fit = fit_frame[TARGETS].to_numpy(float)
        model = _pipeline(model_name)
        model.fit(x_fit, y_fit)
        fit_prediction = model.predict(x_fit)
        val_prediction = model.predict(x_val)
        output.append({
            "training_group_fraction": float(fraction),
            "training_groups": int(len(selected_groups)),
            "training_rows": int(len(fit_frame)),
            "training_mae": float(mean_absolute_error(y_fit, fit_prediction)),
            "validation_mae": float(mean_absolute_error(y_val, val_prediction)),
        })
    return output


def _write_plots(
    out: Path,
    candidate_rows: list[dict[str, Any]],
    selected_name: str,
    actual: np.ndarray,
    predicted: np.ndarray,
    test_frame: pd.DataFrame,
    learning_curve: list[dict[str, Any]],
) -> dict[str, str]:
    plots = out / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    names = [row["candidate"] for row in candidate_rows]
    train_mae = [row["cv_train_mae_mean"] for row in candidate_rows]
    val_mae = [row["cv_validation_mae_mean"] for row in candidate_rows]
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(names))
    ax.bar(x - 0.18, train_mae, width=0.36, label="CV train MAE")
    ax.bar(x + 0.18, val_mae, width=0.36, label="CV validation MAE")
    ax.set_xticks(x, names, rotation=20, ha="right")
    ax.set_ylabel("MAE (°C per step)")
    ax.set_title("Grouped cross-validation: training vs validation error")
    ax.legend()
    fig.tight_layout()
    path = plots / "generalization_gap.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["generalization_gap"] = str(path)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for index, ax in enumerate(axes):
        ax.scatter(actual[:, index], predicted[:, index], s=5, alpha=0.25)
        low = float(min(actual[:, index].min(), predicted[:, index].min()))
        high = float(max(actual[:, index].max(), predicted[:, index].max()))
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_title(f"Zone {index + 1}")
        ax.set_xlabel("Actual filtered ΔT (°C)")
        ax.set_ylabel("Predicted filtered ΔT (°C)")
    fig.suptitle(f"Held-out-run parity — {selected_name}")
    fig.tight_layout()
    path = plots / "heldout_prediction_parity.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["prediction_parity"] = str(path)

    residual = predicted - actual
    fig, ax = plt.subplots(figsize=(9, 4))
    for index in range(3):
        ax.hist(residual[:, index], bins=50, alpha=0.4, label=f"Zone {index + 1}")
    ax.axvline(0.0, linestyle="--", linewidth=1)
    ax.set_xlabel("Prediction residual (°C per step)")
    ax.set_ylabel("Count")
    ax.set_title("Held-out residual distributions")
    ax.legend()
    fig.tight_layout()
    path = plots / "heldout_residuals.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["residual_distribution"] = str(path)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        [row["training_rows"] for row in learning_curve],
        [row["training_mae"] for row in learning_curve],
        marker="o", label="Training MAE",
    )
    ax.plot(
        [row["training_rows"] for row in learning_curve],
        [row["validation_mae"] for row in learning_curve],
        marker="o", label="Internal validation MAE",
    )
    ax.set_xlabel("Training rows (group-wise subsets)")
    ax.set_ylabel("MAE (°C per step)")
    ax.set_title("Grouped learning curve")
    ax.legend()
    fig.tight_layout()
    path = plots / "learning_curve.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    paths["learning_curve"] = str(path)

    if "experiment_seed" in test_frame:
        seed_metrics = []
        test_frame = test_frame.copy()
        test_frame["abs_err"] = np.mean(np.abs(residual), axis=1)
        for seed, group in test_frame.groupby("experiment_seed"):
            seed_metrics.append((int(seed), float(group["abs_err"].mean())))
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar([str(seed) for seed, _ in seed_metrics], [value for _, value in seed_metrics])
        ax.set_xlabel("Independent simulator seed")
        ax.set_ylabel("Mean absolute error (°C per step)")
        ax.set_title("Held-out MAE by simulator seed")
        fig.tight_layout()
        path = plots / "heldout_error_by_seed.png"
        fig.savefig(path, dpi=160)
        plt.close(fig)
        paths["error_by_seed"] = str(path)

    return paths


def run_audit(
    *,
    seeds: tuple[int, ...] | list[int] = DEFAULT_SEEDS,
    runs: int = 50,
    steps: int = 500,
    window: int = DEFAULT_WINDOW,
    out_dir: str | Path = "data/experiments/model_generalization_audit",
) -> dict[str, Any]:
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Use at least three unique simulator seeds.")
    if runs < 20 or steps < 50:
        raise ValueError("The audit requires at least 20 runs and 50 steps per run.")

    raw = build_multiseed_frame(seeds=seeds, runs=runs, steps=steps)
    raw_train, raw_test, raw_split = grouped_holdout(raw)
    filtered = add_causal_temperature_filter(raw, window=window)
    train, test, split = grouped_holdout(filtered)
    # The filtering operation removes a fixed warm-up prefix per run; the
    # deterministic group split must therefore remain identical.
    if set(raw_split["test_groups"]) != set(split["test_groups"]):
        raise AssertionError("raw and filtered tasks did not retain the same held-out runs")

    candidates = [
        "persistence_zero_delta",
        "ridge_alpha_0.1",
        "ridge_alpha_1.0",
        "ridge_alpha_10.0",
        "ridge_alpha_100.0",
        "hist_gradient_boosting",
    ]
    candidate_rows = []
    for name in candidates:
        summary, _ = _cv_candidate(name, train, folds=4)
        candidate_rows.append(summary)
    candidate_rows.sort(key=lambda row: row["cv_validation_mae_mean"])
    selected_name = candidate_rows[0]["candidate"]

    x_train = train[FEATURES].to_numpy(float)
    y_train = train[TARGETS].to_numpy(float)
    x_test = test[FEATURES].to_numpy(float)
    y_test = test[TARGETS].to_numpy(float)
    selected_model = _pipeline(selected_name)
    selected_model.fit(x_train, y_train)
    train_prediction = selected_model.predict(x_train)
    test_prediction = selected_model.predict(x_test)

    raw_model = Pipeline([
        ("scale", StandardScaler()),
        ("regressor", Ridge(alpha=1.0)),
    ])
    raw_model.fit(raw_train[FEATURES].to_numpy(float), raw_train[TARGETS].to_numpy(float))
    raw_test_prediction = raw_model.predict(raw_test[FEATURES].to_numpy(float))

    test_metrics = _metrics(y_test, test_prediction)
    training_metrics = _metrics(y_train, train_prediction)
    raw_metrics = _metrics(
        raw_test[TARGETS].to_numpy(float), raw_test_prediction
    )

    persistence = np.zeros_like(y_test)
    persistence_metrics = _metrics(y_test, persistence)
    improvement_vs_persistence = 1.0 - (
        test_metrics["mae_degC_per_step"] /
        max(persistence_metrics["mae_degC_per_step"], 1e-12)
    )

    # Fault and seed subsets are reported as diagnostics, not used for model selection.
    subgroup_metrics: dict[str, Any] = {}
    if "fault_status" in test.columns:
        fault = test["fault_status"].to_numpy() > 0
        for name, mask in (("faulted", fault), ("non_faulted", ~fault)):
            if np.any(mask):
                subgroup_metrics[name] = {
                    "samples": int(mask.sum()),
                    **_metrics(y_test[mask], test_prediction[mask]),
                }
    for seed, group in test.assign(_seed=test["experiment_seed"]).groupby("_seed"):
        indices = group.index.to_numpy()
        positions = test.index.get_indexer(indices)
        subgroup_metrics[f"seed_{int(seed)}"] = {
            "groups": sorted(group["group_key"].unique()),
            "samples": int(len(group)),
            **_metrics(y_test[positions], test_prediction[positions]),
        }

    best_cv = candidate_rows[0]
    gap_relative = best_cv["generalization_gap_relative"]
    if gap_relative > 0.20:
        fit_verdict = "Overfitting signal: validation MAE is more than 20% above fold-training MAE."
    elif gap_relative > 0.10:
        fit_verdict = "Possible moderate overfitting: validation MAE is 10–20% above fold-training MAE."
    elif best_cv["cv_validation_r2_mean"] < 0.0 or improvement_vs_persistence < 0.02:
        fit_verdict = "Limited fit: little improvement over persistence or negative validation R²; investigate features, target quality and model bias."
    elif best_cv["cv_validation_r2_mean"] < 0.25:
        fit_verdict = "No material overfitting detected; predictive fit is limited, with low explained variance."
    else:
        fit_verdict = "No material overfitting detected; train/validation gap is small and held-out generalization is consistent."

    learning_curve = _group_learning_curve(selected_name, train)
    output = Path(out_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "thermal_filtered_best.joblib"
    bundle = {
        "model": selected_model,
        "features": FEATURES,
        "targets": TARGETS,
        "model_name": selected_name,
        "temperature_filter_window": int(window),
        "workload_alignment": "next_step",
        "target_definition": "next-step change in causal trailing moving-average temperature",
        "prediction_horizon_steps": 1,
        "evidence_type": "synthetic_simulation_only",
        "seeds": list(seeds),
        "runs_per_seed": int(runs),
        "steps_per_run": int(steps),
    }
    joblib.dump(bundle, model_path)

    metrics = {
        "experiment": {
            "name": "noise_aware_model_generalization_audit",
            "seeds": list(seeds),
            "runs_per_seed": int(runs),
            "steps_per_run": int(steps),
            "raw_rows": int(len(raw)),
            "filtered_rows": int(len(filtered)),
            "experimental_groups": int(raw["group_key"].nunique()),
            "temperature_filter_window": int(window),
            "feature_count": len(FEATURES),
            "target_count": len(TARGETS),
            "evidence_type": "synthetic_simulation_only",
            "split_method": "run-wise holdout plus 4-fold GroupKFold",
        },
        "leakage_checks": {
            "outer_train_test_group_overlap": split["group_overlap_count"],
            "raw_test_group_ids": raw_split["test_groups"],
            "filtered_test_group_ids": split["test_groups"],
            "filter_is_causal": True,
            "filter_applied_within_run_boundaries": True,
            "test_set_used_for_model_selection": False,
        },
        "split": split,
        "candidate_comparison": candidate_rows,
        "selected_model": {
            "name": selected_name,
            "fit_train_metrics": training_metrics,
            "group_cv": best_cv,
            "heldout_test_metrics": test_metrics,
            "improvement_vs_filtered_persistence_baseline_fraction": float(improvement_vs_persistence),
            "subgroups": subgroup_metrics,
        },
        "filtered_persistence_baseline": persistence_metrics,
        "raw_instantaneous_ridge_reference": {
            "description": "Separate, harder task: next raw one-step sensor-temperature delta, without trailing temperature filtering. Do not compare its MAE directly with the filtered-target MAE as though they were the same target.",
            "heldout_test_metrics": raw_metrics,
        },
        "learning_curve": learning_curve,
        "fit_diagnosis": {
            "verdict": fit_verdict,
            "cv_train_mae": best_cv["cv_train_mae_mean"],
            "cv_validation_mae": best_cv["cv_validation_mae_mean"],
            "relative_generalization_gap": gap_relative,
            "test_mae": test_metrics["mae_degC_per_step"],
            "validation_r2": best_cv["cv_validation_r2_mean"],
            "guidance": [
                "A small train/validation gap is evidence against substantial overfitting for this simulator split.",
                "Low R² or weak improvement over persistence indicates limited predictive signal or model bias, not proof of underfitting by itself.",
                "The selected target is a filtered sensor trajectory. A seven-sample trailing average suppresses noise but delays sudden changes.",
                "Retain raw-sensor hard safety thresholds and fault interlocks; never use the smoothed prediction as the sole safety mechanism.",
                "All findings are synthetic-simulator evidence and require independent hardware validation.",
            ],
        },
        "model_artifact": str(model_path),
    }

    # Add per-zone metrics, residuals, and per-tolerance accuracy already included
    # by _metrics. The report labels all accuracy percentages as tolerance scores.
    metrics_path = output / "model_generalization_metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(candidate_rows).to_csv(output / "candidate_comparison.csv", index=False)
    residual_frame = test[["group_key", "experiment_seed", "run_id", "timestamp"]].copy()
    residual_frame["actual_delta"] = list(y_test)
    residual_frame["predicted_delta"] = list(test_prediction)
    residual_frame["absolute_error"] = list(np.abs(test_prediction - y_test))
    residual_frame.to_pickle(output / "heldout_predictions.pkl")
    test_export = test[["group_key", "experiment_seed", "run_id", "timestamp", *FEATURES, *TARGETS]].copy()
    for index, target in enumerate(TARGETS):
        test_export[f"predicted_{target}"] = test_prediction[:, index]
        test_export[f"residual_{target}"] = test_prediction[:, index] - y_test[:, index]
    test_export.to_csv(output / "heldout_predictions.csv", index=False)

    plots = _write_plots(
        output, candidate_rows, selected_name, y_test, test_prediction,
        test, learning_curve
    )
    metrics["plots"] = plots
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    best_mae = test_metrics["mae_degC_per_step"]
    tolerance = test_metrics["tolerance_accuracy"]
    report = [
        "# Noise-aware thermal model generalization audit",
        "",
        "## Executive result",
        "",
        f"- Selected model: **{selected_name}**",
        f"- Test MAE: **{best_mae:.5f} °C per step**",
        f"- Test RMSE: **{test_metrics['rmse_degC_per_step']:.5f} °C per step**",
        f"- Test R²: **{test_metrics['r2_uniform_average']:.4f}**",
        f"- Improvement over filtered persistence: **{100*improvement_vs_persistence:.1f}% MAE reduction**",
        f"- Train/validation gap: **{100*gap_relative:.3f}%**",
        f"- Fit diagnosis: **{fit_verdict}**",
        "",
        "## What does accuracy mean here?",
        "",
        "This is a regression task, so ordinary classification accuracy is not defined. The table reports the proportion of zone-step predictions whose absolute error falls within an explicit temperature-change tolerance.",
        "",
        "| Tolerance | Held-out tolerance accuracy |",
        "|---:|---:|",
    ]
    for key, value in tolerance.items():
        report.append(f"| {key.replace('within_', '±').replace('_degC_per_step', ' °C/step')} | {100*value:.2f}% |")
    report += [
        "",
        "## Leakage-safe evaluation design",
        "",
        f"- Seeds: {list(seeds)}",
        f"- Independent runs: {raw['group_key'].nunique()}",
        f"- Raw rows: {len(raw):,}; filtered rows after rolling warm-up: {len(filtered):,}",
        f"- Training runs: {split['training_group_count']}; held-out test runs: {split['test_group_count']}",
        "- All rows from one seed/run pair stay in a single split.",
        "- Four-fold GroupKFold is used for model selection on training runs only.",
        "- The held-out test groups are not used to select model or hyperparameters.",
        "- The temperature filter is trailing and causal; it never reads future samples.",
        "",
        "## Train versus validation versus test",
        "",
        f"- Cross-validation training MAE: {best_cv['cv_train_mae_mean']:.5f} °C/step",
        f"- Cross-validation validation MAE: {best_cv['cv_validation_mae_mean']:.5f} ± {best_cv['cv_validation_mae_std']:.5f} °C/step",
        f"- Independent test MAE: {test_metrics['mae_degC_per_step']:.5f} °C/step",
        "",
        "## Baselines and model candidates",
        "",
        "| Candidate | CV train MAE | CV validation MAE | CV validation R² |",
        "|---|---:|---:|---:|",
    ]
    for row in candidate_rows:
        report.append(
            f"| {row['candidate']} | {row['cv_train_mae_mean']:.5f} | "
            f"{row['cv_validation_mae_mean']:.5f} | {row['cv_validation_r2_mean']:.4f} |"
        )
    report += [
        "",
        "## Per-zone held-out metrics",
        "",
        "| Zone | MAE (°C/step) | RMSE (°C/step) | R² |",
        "|---|---:|---:|---:|",
    ]
    for index, target in enumerate(TARGETS, 1):
        z = test_metrics["per_zone"][target]
        report.append(f"| Zone {index} | {z['mae_degC_per_step']:.5f} | {z['rmse_degC_per_step']:.5f} | {z['r2']:.4f} |")
    report += [
        "",
        "## Raw target versus filtered target",
        "",
        f"- Raw instantaneous Ridge reference MAE: {raw_metrics['mae_degC_per_step']:.5f} °C/step.",
        f"- Filtered-target model MAE: {best_mae:.5f} °C/step.",
        "- These are different prediction targets. The filtered target predicts the next change in a causal seven-sample moving-average temperature signal; it must not be presented as the error on the raw instantaneous sensor reading.",
        "- The filtered predictor is suitable for trend estimation and supervisory prediction only. Keep independent raw-sensor safety limits and fault interlocks.",
        "",
        "## Visual diagnostics",
        "",
        "- plots/generalization_gap.png",
        "- plots/heldout_prediction_parity.png",
        "- plots/heldout_residuals.png",
        "- plots/learning_curve.png",
        "- plots/heldout_error_by_seed.png",
        "",
        "## Limitations",
        "",
        "- Evidence is synthetic simulator data only; it is not real-hardware validation.",
        "- The seven-sample filter smooths noise but also attenuates and delays abrupt transients.",
        "- The per-step target assumes next-step workload is available as an input, matching the simulator experiment configuration.",
        "- Do not describe tolerance accuracy as generic ML accuracy.",
        "- No claim of perfect prediction, safe operation, or hardware generalization is made.",
    ]
    report_path = output / "model_generalization_report.md"
    report_path.write_text("\n".join(report) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--out", default="data/experiments/model_generalization_audit")
    args = parser.parse_args()
    result = run_audit(
        seeds=args.seeds, runs=args.runs, steps=args.steps,
        window=args.window, out_dir=args.out
    )
    print(json.dumps({
        "selected_model": result["selected_model"]["name"],
        "fit_verdict": result["fit_diagnosis"]["verdict"],
        "heldout_test": result["selected_model"]["heldout_test_metrics"],
        "output_dir": args.out,
    }, indent=2))


if __name__ == "__main__":
    main()
