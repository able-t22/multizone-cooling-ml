from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

APP_DIR = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP_DIR))

from live_model_lab import FEATURES, run_model_loop


class DeterministicTestModel:
    def predict(self, frame):
        return np.tile(np.array([0.01, -0.02, 0.015]), (len(frame), 1))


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


def test_live_model_inference_is_one_step_ahead_and_sensor_aligned():
    frame, coupling, metrics = run()
    scored = frame.dropna(subset=["predicted_temperature_zone_1"])
    assert len(scored) == 79
    assert np.isfinite(metrics["mae"])
    assert np.isfinite(metrics["rmse"])
    assert np.isfinite(metrics["persistence_mae"])
    expected = (
        scored["predicted_temperature_zone_1"] -
        scored["temperature_zone_1"]
    )
    np.testing.assert_allclose(expected, scored["prediction_error_zone_1"])
    assert coupling.shape == (3, 3)


def test_failed_fan_is_forced_to_zero_rpm_while_model_keeps_predicting():
    frame, _, metrics = run(failed_fan=2)
    assert frame["fan_2_rpm"].max() == 0.0
    assert frame["fan_1_rpm"].max() > 0.0
    assert metrics["samples"] == 79
