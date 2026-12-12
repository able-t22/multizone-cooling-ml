"""Pure data transformations used by the research dashboard charts."""


def stage15_model_rows(model_summary):
    rows = []
    for model_name in ("ridge_full", "rls_full"):
        for metric_name, label in (
            ("mae_mean_degC_per_step", "MAE"),
            ("rmse_mean_degC_per_step", "RMSE"),
        ):
            key = f"models.{model_name}.{metric_name}"
            if key in model_summary:
                value = model_summary[key]
                rows.append({
                    "model": model_name.replace("_full", "").upper(),
                    "metric": label,
                    "mean": value["mean"],
                    "population_sd": value["population_std"],
                })
    return rows


def stage15_ablation_rows(model_summary):
    rows = []
    for key, label in (
        ("ablations.fan_lag_features.ridge_mae_change_without_lags", "Ridge"),
        ("ablations.fan_lag_features.rls_mae_change_without_lags", "RLS"),
    ):
        if key in model_summary:
            value = model_summary[key]
            rows.append({
                "model": label,
                "MAE change without fan lags": value["mean"],
                "population_sd": value["population_std"],
            })
    return rows


def stage15_control_rows(control_summary):
    allowed_metrics = {
        "mean_maximum_temperature_degC",
        "mean_temperature_violation_steps",
        "mean_fan_energy_proxy",
    }
    rows = []
    for key, value in control_summary.items():
        parts = key.split(".")
        if len(parts) != 3:
            continue
        scenario, policy, metric_name = parts
        if metric_name not in allowed_metrics:
            continue
        rows.append({
            "scenario": scenario,
            "policy": policy,
            "metric": metric_name,
            "mean": value["mean"],
            "population_sd": value["population_std"],
        })
    return rows
