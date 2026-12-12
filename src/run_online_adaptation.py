"""Evaluate streaming RLS adaptation after a synthetic thermal-plant shift.

The experiment trains on independent nominal runs, then evaluates on a separate
run whose fan-cooling effectiveness changes partway through. Predictions are
recorded before each online update to avoid same-sample target leakage.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from online_rls import MultiOutputRLS
from run_research_evaluation import (
    FEATURES,
    TARGETS,
    TEMPERATURES,
    WORKLOAD,
    build_experiment_frame,
)


def _make_shifted_run(
    *,
    run_id: int,
    seed: int,
    steps: int,
    shift_fraction: float,
    fan_effect_scale: float,
) -> pd.DataFrame:
    from thermal_sim import ThermalSimulator

    if not 0.0 < shift_fraction < 1.0:
        raise ValueError("shift_fraction must be strictly between 0 and 1")
    if not 0.0 < fan_effect_scale < 1.0:
        raise ValueError("fan_effect_scale must be strictly between 0 and 1")

    simulator = ThermalSimulator(seed=seed)
    rng = np.random.default_rng(seed + 100)
    pwm = rng.uniform(35, 65, size=3)
    heat = rng.uniform(0.25, 0.8, size=3)
    shift_step = int(steps * shift_fraction)
    rows = []

    for step in range(steps):
        if step == shift_step:
            simulator.fan_effect = simulator.fan_effect * fan_effect_scale
        if step % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, size=3), 20, 95)
        if step % 70 == 0:
            heat = rng.uniform(0.2, 1.2, size=3)
        row = simulator.step(pwm, heat)
        row["run_id"] = run_id
        rows.append(row)

    frame = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    for column in TEMPERATURES:
        frame[f"target_delta_{column}"] = frame[column].shift(-1) - frame[column]
    for column in WORKLOAD:
        frame[column] = frame[column].shift(-1)
    frame = frame.dropna(subset=FEATURES + TARGETS).reset_index(drop=True)
    # Label the target transition, not merely the row's current timestamp:
    # the first post-shift thermal response is observed at timestamp shift_step.
    frame["phase"] = np.where(
        frame["timestamp"] + 1.0 < shift_step, "pre_shift", "post_shift"
    )
    return frame


def _phase_metrics(
    actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    phases: np.ndarray,
) -> dict[str, Any]:
    from sklearn.metrics import mean_absolute_error, mean_squared_error

    output: dict[str, Any] = {}
    for phase in ("pre_shift", "post_shift"):
        mask = phases == phase
        if not np.any(mask):
            continue
        output[phase] = {"samples": int(mask.sum())}
        for name, predicted in predictions.items():
            output[phase][name] = {
                "mae_degC_per_step": float(
                    mean_absolute_error(actual[mask], predicted[mask])
                ),
                "rmse_degC_per_step": float(
                    mean_squared_error(actual[mask], predicted[mask]) ** 0.5
                ),
            }
    return output


def run_online_adaptation(
    *,
    runs: int = 30,
    training_steps: int = 300,
    test_steps: int = 300,
    seed: int = 2026,
    shift_fraction: float = 0.5,
    fan_effect_scale: float = 0.6,
    forgetting_factor: float = 0.995,
    output_dir: str | Path = "data/experiments/online_adaptation",
) -> dict[str, Any]:
    if runs < 12 or training_steps < 20 or test_steps < 20:
        raise ValueError("runs must be >=12 and training/test steps must be >=20")
    if not 0.0 < forgetting_factor <= 1.0:
        raise ValueError("forgetting_factor must be in (0, 1]")

    training = build_experiment_frame(runs, training_steps, seed)
    x_train = training[FEATURES].to_numpy(dtype=float)
    y_train = training[TARGETS].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x_train)
    x_scaled = scaler.transform(x_train)

    ridge = Ridge(alpha=1.0).fit(x_scaled, y_train)
    rls = MultiOutputRLS(
        x_scaled.shape[1],
        len(TARGETS),
        forgetting_factor=forgetting_factor,
        delta=1000.0,
    ).fit(x_scaled, y_train)

    shifted = _make_shifted_run(
        run_id=runs,
        seed=seed + 100_000,
        steps=test_steps,
        shift_fraction=shift_fraction,
        fan_effect_scale=fan_effect_scale,
    )
    x_test = scaler.transform(shifted[FEATURES].to_numpy(dtype=float))
    y_test = shifted[TARGETS].to_numpy(dtype=float)

    ridge_predictions = ridge.predict(x_test)
    frozen_rls_predictions = rls.predict(x_test)
    online_predictions = np.empty_like(y_test)
    for index in range(len(x_test)):
        # Predict first; only then reveal this sample's target to the learner.
        online_predictions[index] = rls.predict(x_test[index])[0]
        rls.partial_fit(x_test[index], y_test[index])

    phases = shifted["phase"].to_numpy()
    predictions = {
        "ridge_frozen": ridge_predictions,
        "rls_frozen": frozen_rls_predictions,
        "rls_online": online_predictions,
    }
    result: dict[str, Any] = {
        "experiment": {
            "name": "online_rls_adaptation_under_fan_effect_shift",
            "seed": int(seed),
            "training_runs": int(runs),
            "training_steps_per_run": int(training_steps),
            "test_steps": int(test_steps),
            "shift_step": int(test_steps * shift_fraction),
            "shift_fraction": float(shift_fraction),
            "fan_effect_scale_after_shift": float(fan_effect_scale),
            "forgetting_factor": float(forgetting_factor),
            "training_run_ids": sorted(int(v) for v in training.run_id.unique()),
            "test_run_id": int(runs),
            "code_revision": os.environ.get("GITHUB_SHA", "not_recorded"),
            "simulator_only": True,
            "prediction_before_update": True,
            "feature_alignment": "next-step workload is paired with the temperature delta caused by that workload",
        },
        "phase_metrics": _phase_metrics(y_test, predictions, phases),
        "limitations": [
            "The distribution shift is a controlled synthetic reduction in fan-cooling effectiveness.",
            "The same simulator family generates training and test data; this is not cross-hardware validation.",
            "The online RLS update is evaluated without transactional safety gating in this experiment.",
            "The shift is abrupt and known only for analysis; the learner receives no explicit shift label.",
        ],
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "online_adaptation_metrics.json"
    trace_path = destination / "online_adaptation_trace.csv"
    trace = pd.DataFrame({
        "timestamp": shifted["timestamp"],
        "phase": phases,
        **{
            f"actual_{name}": y_test[:, index]
            for index, name in enumerate(TARGETS)
        },
    })
    for model_name, values in predictions.items():
        for index, target_name in enumerate(TARGETS):
            trace[f"{model_name}_{target_name}"] = values[:, index]
    trace.to_csv(trace_path, index=False)
    result["artifacts"] = {
        "metrics_json": str(metrics_path),
        "trace_csv": str(trace_path),
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({
        "metrics_json": str(metrics_path),
        "phase_metrics": result["phase_metrics"],
    }, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--test-steps", type=int, default=300)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--shift-fraction", type=float, default=0.5)
    parser.add_argument("--fan-effect-scale", type=float, default=0.6)
    parser.add_argument("--forgetting-factor", type=float, default=0.995)
    parser.add_argument("--out", default="data/experiments/online_adaptation")
    args = parser.parse_args()
    run_online_adaptation(
        runs=args.runs,
        training_steps=args.training_steps,
        test_steps=args.test_steps,
        seed=args.seed,
        shift_fraction=args.shift_fraction,
        fan_effect_scale=args.fan_effect_scale,
        forgetting_factor=args.forgetting_factor,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
