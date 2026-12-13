from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from live_model_lab import FEATURES, run_model_loop


class DeterministicTestModel:
    def __init__(self, delta=(0.01, -0.02, 0.015)):
        self.delta = np.asarray(delta, dtype=float)
        self.last_features = None

    def predict(self, frame):
        self.last_features = frame.copy()
        return np.tile(self.delta, (len(frame), 1))


def run(failed_fan=0):
    return run_model_loop(
        {"model": DeterministicTestModel(), "features": FEATURES},
        steps=80,
        seed=2026,
        ambient=26.0,
        noise=0.12,
        fan_pwm=(55.0, 58.0, 52.0),
        workloads=(0.55, 0.65, 0.60),
        failed_fan=failed_fan,
        fan_profile="Fan 1 step probe",
        load_profile="Zone 2 workload step",
        event_step=35,
        magnitude=12.0,
    )


def test_raw_one_step_model_is_aligned_to_next_sensor_observation():
    frame, coupling, metrics = run()
    scored = frame.dropna(subset=["predicted_temperature_zone_1"])
    assert len(scored) == 79
    assert np.isfinite(metrics["mae"])
    assert np.isfinite(metrics["rmse"])
    assert np.isfinite(metrics["persistence_mae"])
    expected = (
        scored["predicted_temperature_zone_1"] -
        scored["smoothed_temperature_zone_1"]
    )
    np.testing.assert_allclose(expected, scored["prediction_error_zone_1"])
    assert coupling.shape == (3, 3)


def test_failed_fan_is_forced_to_zero_rpm_while_model_keeps_predicting():
    frame, _, metrics = run(failed_fan=2)
    assert frame["fan_2_rpm"].max() == 0.0
    assert frame["fan_1_rpm"].max() > 0.0
    assert metrics["samples"] == 79


def test_seven_sample_model_waits_for_full_causal_history_and_scores_filtered_target():
    bundle = {
        "model": DeterministicTestModel(delta=(0.0, 0.0, 0.0)),
        "features": FEATURES,
        "temperature_filter_window": 7,
        "workload_alignment": "next_step",
    }
    frame, _, metrics = run_model_loop(
        bundle,
        steps=80,
        seed=2026,
        ambient=26.0,
        noise=0.12,
        fan_pwm=(55.0, 58.0, 52.0),
        workloads=(0.55, 0.65, 0.60),
        failed_fan=0,
        fan_profile="Constant fan commands",
        load_profile="Zone 2 workload step",
        event_step=35,
        magnitude=12.0,
    )
    assert frame["predicted_temperature_zone_1"].isna().sum() == 7
    assert metrics["samples"] == 73
    scored = frame.dropna(subset=["predicted_temperature_zone_1"])
    expected_error = (
        scored["predicted_temperature_zone_1"] -
        scored["smoothed_temperature_zone_1"]
    )
    np.testing.assert_allclose(expected_error, scored["prediction_error_zone_1"])
    assert metrics["filter_window_samples"] == 7
    assert metrics["prediction_target"] == "next filtered sensor temperature"
    assert metrics["tolerance_accuracy"]["within_0.05_degC"] >= 0.0
