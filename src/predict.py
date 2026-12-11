"""Load the trained predictor and predict next-step temperature changes."""
import joblib
import pandas as pd

bundle = joblib.load("models/thermal_ridge.joblib")
model = bundle["model"]
features = bundle["features"]

example = pd.DataFrame([{
    "temperature_zone_1": 40.0,
    "temperature_zone_2": 42.0,
    "temperature_zone_3": 39.0,
    "fan_1_rpm": 1800.0,
    "fan_2_rpm": 1600.0,
    "fan_3_rpm": 1900.0,
    "fan_1_rpm_lag1": 1750.0,
    "fan_2_rpm_lag1": 1580.0,
    "fan_3_rpm_lag1": 1850.0,
    "workload_zone_1": 0.7,
    "workload_zone_2": 0.8,
    "workload_zone_3": 0.6,
    "ambient_temperature": 25.0,
}])[features]

delta = model.predict(example)[0]
current = example[[f"temperature_zone_{i}" for i in range(1, 4)]].to_numpy()[0]
next_temp = current + delta
print("Predicted next-step temperature changes (degC):", delta)
print("Predicted next-step temperatures (degC):", next_temp)
