from __future__ import annotations

import pandas as pd

from dashboard.real_world import (
    build_real_world_performance_rows,
    iter_dataset_metrics,
    measured_fan_columns,
    measured_temperature_columns,
    tolerance_rate_rows,
)


def _metrics(model="hist_gradient_boosting", train=0.17, cv=0.22, test=0.25, r2=0.57, improvement=24.5):
    return {
        "dataset": "sample measured data",
        "selected_model": model,
        "train_fit": {"mae": train},
        "cv": [{"model": model, "cv_mae_mean": cv}],
        "heldout_test": {
            "mae": test,
            "rmse": 0.35,
            "r2_uniform_average": r2,
            "tolerance_scores_not_classification_accuracy": {
                "within_±0.5_degC_per_transition": 0.87
            },
        },
        "persistence_baseline": {"mae": 0.33},
        "heldout_mae_improvement_vs_persistence_percent": improvement,
        "generalization_analysis": {"train_mae": train, "heldout_test_mae": test},
    }


def test_metrics_loader_accepts_combined_summary_and_individual_metrics():
    combined = {"datasets": {"bmc_60s": _metrics()}}
    assert len(iter_dataset_metrics(combined)) == 1
    assert iter_dataset_metrics(combined)[0][0] == "BMC server telemetry — approximately 60 seconds"
    assert len(iter_dataset_metrics(_metrics(), "bmc_metrics.json")) == 1


def test_performance_rows_expose_train_cv_test_and_model_diagnosis():
    rows = build_real_world_performance_rows(_metrics())
    assert rows[0]["selected_model"] == "hist_gradient_boosting"
    assert rows[0]["train_mae"] == 0.17
    assert rows[0]["grouped_cv_mae"] == 0.22
    assert rows[0]["test_mae"] == 0.25
    assert rows[0]["diagnosis"] == "Moderate train/test fit gap"


def test_persistence_dominance_is_not_misreported_as_overfitting():
    row = build_real_world_performance_rows(_metrics(
        model="zero_change_persistence", train=0.096, cv=0.096, test=0.099,
        r2=-0.01, improvement=0.0,
    ))[0]
    assert row["diagnosis"] == "Baseline-dominated / weak predictive fit"


def test_aau_tree_fit_gap_is_flagged_as_strong_overfitting():
    row = build_real_world_performance_rows(_metrics(
        model="extra_trees_leaf2", train=0.25, cv=1.75, test=1.95,
        r2=0.42, improvement=18.0,
    ))[0]
    assert row["diagnosis"] == "Strong in-sample overfitting"


def test_tolerance_rates_are_separate_from_accuracy():
    rows = tolerance_rate_rows(_metrics())
    assert rows == [{"absolute_error_tolerance_c": 0.5, "fraction_within_tolerance": 0.87}]


def test_measured_temperature_and_fan_channels_support_bmc_and_aau_schemas():
    bmc = pd.DataFrame({
        "Cpu1_Temp": [45, 46], "Chipset_Temp": [40, 41],
        "FAN1": [1200, 1250], "FAN1_lag1": [1190, 1210],
        "target_delta_Cpu1_Temp": [1, 0],
    })
    temps = measured_temperature_columns(bmc)
    command, speed = measured_fan_columns(bmc)
    assert temps == ["Cpu1_Temp", "Chipset_Temp"]
    assert command == []
    assert speed == ["FAN1"]

    aau = pd.DataFrame({"Inlet Temp. Avg.": [22, 23], "PIT": [100, 110]})
    assert measured_temperature_columns(aau) == ["Inlet Temp. Avg."]
