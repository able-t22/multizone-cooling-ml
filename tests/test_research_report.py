import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from generate_research_report import render_report  # noqa: E402


def test_report_includes_metrics_horizons_and_simulation_limitations():
    metrics = {
        "experiment": {
            "seed": 7,
            "runs_requested": 12,
            "steps_per_run": 50,
            "rows_after_target_alignment": 588,
            "split_method": "independent run IDs",
            "train_run_ids": [0, 1],
            "calibration_run_ids": [2],
            "test_run_ids": [3],
        },
        "models": {
            "ridge_full": {
                "mae_mean_degC_per_step": 0.01,
                "rmse_mean_degC_per_step": 0.02,
                "uncertainty": {
                    "nominal_coverage": 0.95,
                    "empirical_coverage_mean": 0.93,
                    "mean_interval_width_degC_per_step": 0.1,
                    "calibration_samples": 50,
                    "note": "marginal calibration",
                },
            }
        },
        "recursive_horizon_metrics": {
            "ridge_full": {
                "forecast_origins": 20,
                "calibration_forecast_origins": 20,
                "test_forecast_origins": 30,
                "interval_nominal_coverage": 0.95,
                "1": {
                    "mae_degC": 0.1,
                    "rmse_degC": 0.2,
                    "samples": 20,
                    "uncertainty": {"empirical_coverage_mean": 0.9},
                },
            }
        },
        "fan_delay_identification": {
            "estimated_sample_delays": [2, 1, 0],
            "runs_used": 3,
            "aggregation": "per-run median",
            "interpretation": "Exploratory only.",
        },
        "limitations": ["Synthetic simulator only."],
        "artifacts": {"dataset_csv": "dataset.csv"},
    }
    report = render_report(metrics)
    assert "synthetic simulation only" in report.lower()
    assert "Recursive prediction by horizon" in report
    assert "90.0%" in report
    assert "0.010000" in report
    assert "Synthetic simulator only." in report
    assert "dataset.csv" in report
    assert "Independent training runs used: 3" in report
    assert "calibration_forecast_origins" not in report


def test_report_rejects_incomplete_metrics():
    with pytest.raises(ValueError):
        render_report({})
