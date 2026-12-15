"""Inference adapters for released BMC and AAU measured-data forecasting models.

The input is a processed transition CSV from the real-world pipeline. It must include
run_id, timestamp, current measured fields, and the prior-step interval/delta/slope
features used by training. The adapter never uses target columns as model features.
"""
from __future__ import annotations

from pathlib import Path
from typing import Union

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DEFAULT_MODEL_DIR = ROOT / "model_release"


def engineer_measured_features(df: pd.DataFrame, task: str) -> pd.DataFrame:
    """Recreate current/past lag and aggregate features independently per run."""
    if task not in {"bmc60", "aau"}:
        raise ValueError("task must be 'bmc60' or 'aau'")
    required = {"run_id", "timestamp"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input is missing required run/time columns: {missing}")

    d = df.copy()
    d["_input_row_order"] = np.arange(len(d))
    d["timestamp_parsed"] = pd.to_datetime(d["timestamp"], errors="coerce", utc=True)
    if d["timestamp_parsed"].isna().any():
        raise ValueError("Some timestamps could not be parsed; use the pipeline's timezone-qualified timestamp column.")
    d = d.sort_values(["run_id", "timestamp_parsed"], kind="stable").reset_index(drop=True)

    if task == "bmc60":
        sensors = [
            "Cpu1_Temp", "Cpu2_Temp", "Chipset_Temp", "Chipset2_Temp",
            "FAN1", "FAN2", "FAN3", "FAN4", "Inlet_Temp", "Outlet_Temp",
            "PSU1_Total_Power", "PSU2_Total_Power",
        ]
        required_measurements = [
            "Cpu1_Temp", "Cpu2_Temp", "Chipset_Temp", "Chipset2_Temp",
            "FAN1", "FAN2", "FAN3", "FAN4", "PSU1_Total_Power",
            "PSU2_Total_Power", "Inlet_Temp", "Outlet_Temp", "PSU1_Inlet", "PSU2_Inlet",
        ]
        missing = sorted(set(required_measurements) - set(d.columns))
        if missing:
            raise ValueError(f"BMC input is missing measured fields required by this model: {missing}")
        cpu_cols = ["Cpu1_Temp", "Cpu2_Temp"]
        chip_cols = ["Chipset_Temp", "Chipset2_Temp"]
        fan_cols = ["FAN1", "FAN2", "FAN3", "FAN4"]
        power_cols = ["PSU1_Total_Power", "PSU2_Total_Power"]
        d["CPU_Temp_Mean"] = d[cpu_cols].mean(axis=1)
        d["CPU_Temp_Spread"] = d[cpu_cols].max(axis=1) - d[cpu_cols].min(axis=1)
        d["Chipset_Temp_Mean"] = d[chip_cols].mean(axis=1)
        d["Chipset_Temp_Spread"] = d[chip_cols].max(axis=1) - d[chip_cols].min(axis=1)
        d["Fan_RPM_Mean"] = d[fan_cols].mean(axis=1)
        d["Fan_RPM_Spread"] = d[fan_cols].max(axis=1) - d[fan_cols].min(axis=1)
        d["PSU_Power_Total"] = d[power_cols].sum(axis=1, min_count=1)
        d["CPU_Inlet_Delta"] = d["CPU_Temp_Mean"] - d["Inlet_Temp"]
        d["Outlet_Inlet_Delta"] = d["Outlet_Temp"] - d["Inlet_Temp"]
        d["PSU_Inlet_Mean"] = d[["PSU1_Inlet", "PSU2_Inlet"]].mean(axis=1)
    else:
        sensors = [
            "Inlet Temp. Avg.", "Outlet Temp. Avg.", "Cooling Supply Avg.",
            "Cooling Return Avg.", "PIT", "PDC",
        ]
        missing = sorted(set(sensors) - set(d.columns))
        if missing:
            raise ValueError(f"AAU input is missing measured fields required by this model: {missing}")
        d["Room_Temp_Delta"] = d["Outlet Temp. Avg."] - d["Inlet Temp. Avg."]
        d["Cooling_Loop_Delta"] = d["Cooling Return Avg."] - d["Cooling Supply Avg."]
        d["Supply_to_Inlet_Delta"] = d["Cooling Supply Avg."] - d["Inlet Temp. Avg."]
        d["Cooling_Power_Ratio"] = d["PIT"] / (d["PDC"].abs() + 0.05)
        rid = d["run_id"].astype(str)
        d["experiment_family"] = rid.str.replace(r"_\\d+percent$", "", regex=True)
        d["nominal_load_pct"] = pd.to_numeric(rid.str.extract(r"_(\\d+)percent$")[0], errors="coerce")
        d["load_band"] = pd.cut(
            d["nominal_load_pct"], bins=[0, 25, 50, 75, 100],
            labels=["0-25", "25-50", "50-75", "75-100"], include_lowest=True,
        ).astype(str)

    for column in sensors:
        grouped = d.groupby("run_id", sort=False)[column]
        d[f"{column}__lag1"] = grouped.shift(1)
        d[f"{column}__lag2"] = grouped.shift(2)
        d[f"{column}__roll3_mean"] = grouped.transform(lambda s: s.rolling(3, min_periods=1).mean())
    d["run_elapsed_seconds"] = d.groupby("run_id", sort=False)["timestamp_parsed"].transform(
        lambda s: (s - s.iloc[0]).dt.total_seconds()
    )
    d["run_elapsed_minutes"] = d["run_elapsed_seconds"] / 60.0
    return d


def load_bmc60_model(model_path: Union[str, Path, None] = None):
    path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / "bmc60_blended_final_model.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Missing BMC model artifact: {path}")
    return joblib.load(path)


def load_aau_model(model_path: Union[str, Path, None] = None):
    path = Path(model_path) if model_path else DEFAULT_MODEL_DIR / "aau_extratrees_final_model.joblib"
    if not path.is_file():
        raise FileNotFoundError(f"Missing AAU model artifact: {path}")
    return joblib.load(path)


def predict_bmc60(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Return per-component ~60 s change and future-level forecasts in processed BMC units."""
    bundle = model if model is not None else load_bmc60_model()
    d = engineer_measured_features(df, "bmc60")
    feature_columns = bundle["numeric_features"] + bundle["categorical_features"]
    missing = [c for c in feature_columns if c not in d.columns]
    if missing:
        raise ValueError(f"BMC input is missing model features: {missing}")
    X = d[feature_columns]
    predictions = []
    for model_name, fitted_model in bundle["models"].items():
        weight = bundle["weights"][model_name]
        predictions.append(
            np.asarray(fitted_model.predict(X), dtype=float).reshape(len(X), -1) * weight
        )
    delta = np.sum(predictions, axis=0)
    current = d[bundle["current_temperature_columns"]].astype(float).to_numpy()
    labels = ["Cpu1_Temp", "Cpu2_Temp", "Chipset_Temp", "Chipset2_Temp"]
    out = d[["run_id", "timestamp", "_input_row_order"]].copy()
    for j, label in enumerate(labels):
        out[f"predicted_delta_{label}"] = delta[:, j]
        out[f"predicted_future_{label}"] = current[:, j] + delta[:, j]
    out["forecast_horizon"] = "approximately 60 seconds (median measured target interval 66 s)"
    return out.sort_values("_input_row_order").drop(columns="_input_row_order").reset_index(drop=True)


def predict_aau_next_observation(df: pd.DataFrame, model=None) -> pd.DataFrame:
    """Return next-observation inlet-temperature change and future-level forecasts in °C."""
    bundle = model if model is not None else load_aau_model()
    d = engineer_measured_features(df, "aau")
    feature_columns = bundle["numeric_features"] + bundle["categorical_features"]
    missing = [c for c in feature_columns if c not in d.columns]
    if missing:
        raise ValueError(f"AAU input is missing model features: {missing}")
    X = d[feature_columns]
    delta = np.asarray(bundle["pipeline"].predict(X), dtype=float).reshape(len(X), -1).ravel()
    current = d[bundle["current_temperature_columns"][0]].astype(float).to_numpy()
    out = d[["run_id", "timestamp", "_input_row_order"]].copy()
    out["predicted_delta_inlet_temperature_C"] = delta
    out["predicted_future_inlet_temperature_C"] = current + delta
    out["forecast_horizon"] = "next measured observation (approximately 2 seconds)"
    return out.sort_values("_input_row_order").drop(columns="_input_row_order").reset_index(drop=True)
