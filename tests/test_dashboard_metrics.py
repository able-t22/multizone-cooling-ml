from dashboard.metrics import (
    stage15_ablation_rows,
    stage15_control_rows,
    stage15_model_rows,
)


def test_stage15_model_chart_rows_preserve_mean_and_spread():
    rows = stage15_model_rows({
        "models.ridge_full.mae_mean_degC_per_step": {
            "mean": 0.12, "population_std": 0.01,
        },
        "models.rls_full.rmse_mean_degC_per_step": {
            "mean": 0.18, "population_std": 0.02,
        },
    })
    assert rows == [
        {"model": "RIDGE", "metric": "MAE", "mean": 0.12, "population_sd": 0.01},
        {"model": "RLS", "metric": "RMSE", "mean": 0.18, "population_sd": 0.02},
    ]


def test_stage15_ablation_chart_keeps_negative_mae_change():
    rows = stage15_ablation_rows({
        "ablations.fan_lag_features.ridge_mae_change_without_lags": {
            "mean": -0.001, "population_std": 0.0002,
        },
    })
    assert len(rows) == 1
    assert rows[0]["model"] == "Ridge"
    assert rows[0]["MAE change without fan lags"] == -0.001


def test_stage15_control_chart_filters_non_chart_metrics():
    rows = stage15_control_rows({
        "normal.mpc.mean_maximum_temperature_degC": {
            "mean": 38.0, "population_std": 0.5,
        },
        "fan_1_failed.fixed.mean_fan_energy_proxy": {
            "mean": 900.0, "population_std": 12.0,
        },
        "normal.mpc.mean_accepted_updates": {
            "mean": 140.0, "population_std": 1.0,
        },
        "malformed.key": {"mean": 1.0, "population_std": 0.0},
    })
    assert len(rows) == 2
    assert {row["metric"] for row in rows} == {
        "mean_maximum_temperature_degC",
        "mean_fan_energy_proxy",
    }
    assert rows[0]["population_sd"] == 0.5
