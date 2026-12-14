"""Pure helpers for measured-data dashboard rendering and diagnostics."""
from __future__ import annotations

import re
from typing import Any

import pandas as pd


DATASET_LABELS = {
    "bmc": "BMC server telemetry — next observation",
    "bmc_60s": "BMC server telemetry — approximately 60 seconds",
    "aau": "AAU server-room inlet temperature",
}


def iter_dataset_metrics(document: dict[str, Any], source_name: str = "metrics") -> list[tuple[str, dict[str, Any]]]:
    """Return datasets from either the combined pipeline summary or one metrics JSON."""
    results: list[tuple[str, dict[str, Any]]] = []
    datasets = document.get("datasets")
    if isinstance(datasets, dict):
        for key, metrics in datasets.items():
            if isinstance(metrics, dict) and isinstance(metrics.get("heldout_test"), dict):
                label = DATASET_LABELS.get(key, key.replace("_", " ").title())
                results.append((label, metrics))
    elif isinstance(document.get("heldout_test"), dict):
        dataset = document.get("dataset") or source_name
        results.append((str(dataset), document))
    return results


def _fit_diagnosis(metrics: dict[str, Any]) -> dict[str, Any]:
    generalization = metrics.get("generalization_analysis", {})
    saved = generalization.get("fit_diagnosis")
    if isinstance(saved, dict) and saved.get("classification"):
        return saved

    train = generalization.get("train_mae", metrics.get("train_fit", {}).get("mae"))
    test = generalization.get("heldout_test_mae", metrics.get("heldout_test", {}).get("mae"))
    cv_rows = metrics.get("cv", [])
    cv = min((row.get("cv_mae_mean", float("inf")) for row in cv_rows), default=None)
    selected = metrics.get("selected_model", "")
    test_scores = metrics.get("heldout_test", {})
    improvement = metrics.get("heldout_mae_improvement_vs_persistence_percent")
    r2 = test_scores.get("r2_uniform_average", float("nan"))
    if train is None or test is None:
        return {"classification": "not available", "explanation": "Train/test metrics are missing."}
    gap = 100.0 * (test - train) / train if train > 0 else None
    cv_gap = 100.0 * (test - cv) / cv if cv and cv > 0 else None

    if selected == "zero_change_persistence" or (
        improvement is not None and improvement <= 0 and r2 <= 0
    ):
        label = "Baseline-dominated / weak predictive fit"
        explanation = "Persistence is selected or ML does not beat it. This is not an overfit signal in the selected baseline; predictive signal is weak."
    elif gap is not None and gap >= 100:
        label = "Strong in-sample overfitting"
        explanation = "Training error is much lower than held-out error. The grouped-CV/test comparison is the better estimate of out-of-sample performance."
    elif gap is not None and gap >= 35:
        label = "Moderate train/test fit gap"
        explanation = "Training error is materially lower than held-out error. Compare grouped CV with test to assess whether generalization is unstable."
    elif r2 <= 0:
        label = "Weak predictive fit"
        explanation = "Held-out R² is non-positive; the model does not explain held-out target variation well."
    else:
        label = "No strong overfitting signal"
        explanation = "Train/CV/test errors do not show a large fit gap under this heuristic."
    return {
        "classification": label,
        "explanation": explanation,
        "train_to_test_mae_gap_percent": gap,
        "cv_to_test_mae_gap_percent": cv_gap,
        "heuristic_only": True,
    }


def build_real_world_performance_rows(document: dict[str, Any], source_name: str = "metrics") -> list[dict[str, Any]]:
    """Flatten public-measurement model results to one dashboard row per task."""
    rows = []
    for label, metrics in iter_dataset_metrics(document, source_name):
        train = metrics.get("train_fit", {})
        test = metrics.get("heldout_test", {})
        persistence = metrics.get("persistence_baseline", {})
        cv_rows = metrics.get("cv", [])
        best_cv = min(
            (float(row["cv_mae_mean"]) for row in cv_rows if "cv_mae_mean" in row),
            default=float("nan"),
        )
        improvement = metrics.get("heldout_mae_improvement_vs_persistence_percent")
        if improvement is None and persistence.get("mae") not in (None, 0):
            improvement = 100.0 * (persistence["mae"] - test.get("mae", float("nan"))) / persistence["mae"]
        rows.append({
            "dataset": label,
            "selected_model": metrics.get("selected_model", "unknown"),
            "train_mae": train.get("mae"),
            "grouped_cv_mae": best_cv,
            "test_mae": test.get("mae"),
            "test_rmse": test.get("rmse"),
            "test_r2": test.get("r2_uniform_average"),
            "improvement_vs_persistence_pct": improvement,
            "train_test_gap_pct": _fit_diagnosis(metrics).get("train_to_test_mae_gap_percent"),
            "diagnosis": _fit_diagnosis(metrics).get("classification"),
        })
    return rows


def tolerance_rate_rows(metrics: dict[str, Any]) -> list[dict[str, Any]]:
    """Return regression error-threshold rates; these are not classification accuracy."""
    scores = metrics.get("heldout_test", {}).get("tolerance_scores_not_classification_accuracy", {})
    rows = []
    for key, value in scores.items():
        match = re.search(r"within_±([0-9.]+)_degC_per_transition", key)
        if match:
            rows.append({
                "absolute_error_tolerance_c": float(match.group(1)),
                "fraction_within_tolerance": float(value),
            })
    return rows


def measured_temperature_columns(frame: pd.DataFrame) -> list[str]:
    """Detect numeric measured-temperature channels, excluding targets/history exports."""
    preferred = [
        "Cpu1_Temp", "Cpu2_Temp", "Chipset_Temp", "Chipset2_Temp",
        "Inlet Temp. Avg.", "Outlet Temp. Avg.",
        "Cooling Supply Avg.", "Cooling Return Avg.",
        "ambient_temperature_c", "zone_1_temperature_c",
        "zone_2_temperature_c", "zone_3_temperature_c",
    ]
    columns = [
        column for column in preferred
        if column in frame.columns and pd.to_numeric(frame[column], errors="coerce").notna().any()
    ]
    if columns:
        return columns
    for column in frame.columns:
        name = str(column).lower()
        if any(token in name for token in ("temp", "temperature")) and not any(
            token in name for token in ("target", "delta", "slope", "source_export", "previous")
        ):
            if pd.to_numeric(frame[column], errors="coerce").notna().any():
                columns.append(column)
    return columns


def measured_fan_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Return actual command and tachometer channels without treating RPM as PWM."""
    command = []
    speed = []
    for column in frame.columns:
        name = str(column)
        lower = name.lower()
        if re.fullmatch(r"fan_\d+_(?:command_pct|pwm)", lower):
            command.append(column)
        elif re.fullmatch(r"fan_\d+_rpm", lower):
            speed.append(column)
        elif re.fullmatch(r"FAN\d+", name):
            speed.append(column)
    return command, speed
