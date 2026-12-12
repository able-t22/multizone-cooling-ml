"""Closed-loop simulation comparison: fixed fan policy versus model-based MPC.

This experiment uses an explicitly synthetic temperature limit. It is a
software evaluation harness, not hardware safety evidence.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from generate_dataset import generate_run
from online_rls import MultiOutputRLS
from adaptive_thermal_model import GuardedOnlineThermalModel
from tachometer import TachometerMonitor
from thermal_sim import SimConfig, ThermalSimulator
from uncertainty import ResidualIntervalCalibrator
from mpc import select_mpc_sequence
from control_loop import SafetyAwareCoolingController


TEMPS = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
RPM_LAG = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
HEAT = [f"workload_zone_{i}" for i in range(1, 4)]
FEATURES = TEMPS + RPM + RPM_LAG + HEAT + ["ambient_temperature"]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]


def _training_data(runs: int, steps: int, seed: int):
    rows = []
    for run_id in range(runs):
        rows.extend(generate_run(run_id, seed=seed + run_id, steps=steps))
    frame = pd.DataFrame(rows).sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    for column in TEMPS:
        frame[f"target_delta_{column}"] = (
            frame.groupby("run_id")[column].shift(-1) - frame[column]
        )
    # Align each row's workload to the next state transition being predicted.
    for column in HEAT:
        frame[column] = frame.groupby("run_id")[column].shift(-1)
    frame = frame.dropna(subset=FEATURES + TARGETS)
    ids = np.random.default_rng(seed + 77).permutation(frame.run_id.unique())
    train_count = max(6, int(len(ids) * 0.6))
    calibration_count = max(2, int(len(ids) * 0.2))
    train_ids = ids[:train_count]
    calibration_ids = ids[train_count:train_count + calibration_count]
    validation_ids = ids[train_count + calibration_count:]
    if len(validation_ids) < 2:
        raise ValueError("at least two independent online-validation runs are required")
    train = frame[frame.run_id.isin(train_ids)]
    calibration = frame[frame.run_id.isin(calibration_ids)]
    online_validation = frame[frame.run_id.isin(validation_ids)]
    return train, calibration, online_validation


def _fit_dynamics(
    train: pd.DataFrame,
    calibration: pd.DataFrame,
    online_validation: pd.DataFrame,
):
    x_train = train[FEATURES].to_numpy(dtype=float)
    y_train = train[TARGETS].to_numpy(dtype=float)
    scaler = StandardScaler().fit(x_train)
    model = Ridge(alpha=1.0).fit(scaler.transform(x_train), y_train)

    x_cal = calibration[FEATURES].to_numpy(dtype=float)
    y_cal = calibration[TARGETS].to_numpy(dtype=float)
    x_validation = online_validation[FEATURES].to_numpy(dtype=float)
    y_validation = online_validation[TARGETS].to_numpy(dtype=float)
    calibration_prediction = model.predict(scaler.transform(x_cal))
    calibrator = ResidualIntervalCalibrator(coverage=0.95).fit(
        y_cal, calibration_prediction
    )

    x_train_scaled = scaler.transform(x_train)
    x_validation_scaled = scaler.transform(x_validation)
    adaptive_template = MultiOutputRLS(
        x_train_scaled.shape[1],
        y_train.shape[1],
        forgetting_factor=0.995,
        delta=1000.0,
    ).fit(x_train_scaled, y_train)
    adaptive_state = {
        "state": adaptive_template.get_state(),
        "validation_features_scaled": x_validation_scaled,
        "validation_targets": y_validation,
        "validation_run_ids": sorted(
            int(value) for value in online_validation.run_id.unique()
        ),
        "forgetting_factor": adaptive_template.forgetting_factor,
        "delta": adaptive_template.delta,
    }
    return scaler, model, calibrator.quantiles_.copy(), adaptive_state


def _candidate_sequences(horizon: int) -> np.ndarray:
    levels = (0.0, 35.0, 60.0, 85.0)
    rows = []
    for combination in itertools.product(levels, repeat=3):
        rows.append(np.tile(np.asarray(combination, dtype=float), (horizon, 1)))
    return np.stack(rows)


def _workload_profile(steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    profile = np.empty((steps, 3), dtype=float)
    current = rng.uniform(0.25, 0.8, size=3)
    for step in range(steps):
        if step % 25 == 0:
            current = rng.uniform(0.25, 1.2, size=3)
        profile[step] = current
    return profile


def _rollout_model(
    sequence: np.ndarray,
    *,
    simulator: ThermalSimulator,
    scaler: StandardScaler,
    model: Any,
    heat: np.ndarray,
    faulted_fans: np.ndarray,
    observed_temperature: np.ndarray,
    horizon: int,
) -> np.ndarray:
    temperature = np.asarray(observed_temperature, dtype=float).copy()
    if temperature.shape != (3,) or not np.isfinite(temperature).all():
        raise ValueError("observed_temperature must contain three finite zone readings")
    rpm = simulator.rpm.copy()
    previous_rpm = simulator.prev_rpm.copy()
    predictions = np.empty((horizon, 3), dtype=float)
    alpha = simulator.cfg.dt / max(simulator.cfg.rpm_time_constant, simulator.cfg.dt)

    for step in range(horizon):
        features = np.concatenate((
            temperature, rpm, previous_rpm, heat, [simulator.ambient]
        )).reshape(1, -1)
        delta = model.predict(scaler.transform(features))[0]
        temperature = temperature + delta
        predictions[step] = temperature

        desired_rpm = simulator.cfg.max_rpm * sequence[step] / 100.0
        # Only model faults already detected by the tachometer. Do not read
        # simulator.fault_fan here: that would leak hidden fault state to MPC.
        desired_rpm[np.asarray(faulted_fans, dtype=bool)] = 0.0
        next_rpm = rpm + alpha * (desired_rpm - rpm)
        previous_rpm, rpm = rpm, next_rpm
    return predictions


def _run_policy(
    *,
    seed: int,
    steps: int,
    failed_fan: int,
    policy: str,
    scaler: StandardScaler,
    model: Ridge,
    uncertainty_quantiles: np.ndarray,
    temperature_limit: float,
    horizon: int,
    sensor_noise_std: float,
    adaptive_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    simulator = ThermalSimulator(
        seed=seed,
        config=SimConfig(sensor_noise_std=sensor_noise_std),
    )
    simulator.fault_fan = int(failed_fan)
    simulator.fault_status = int(failed_fan >= 0)
    workloads = _workload_profile(steps, seed + 5000)
    candidate_sequences = _candidate_sequences(horizon)
    uncertainty_margin = (
        np.arange(1, horizon + 1, dtype=float)[:, None]
        * uncertainty_quantiles[None, :]
    )
    limits = np.full(3, temperature_limit, dtype=float)
    targets = np.full(3, temperature_limit - 8.0, dtype=float)

    controller = SafetyAwareCoolingController(
        TachometerMonitor(3, fault_debounce=3, recovery_debounce=5)
    )
    adaptive_model = None
    if policy == "mpc_online_rls":
        if adaptive_state is None:
            raise ValueError("adaptive_state is required for mpc_online_rls")
        adaptive_estimator = MultiOutputRLS(
            len(FEATURES),
            len(TARGETS),
            forgetting_factor=adaptive_state["forgetting_factor"],
            delta=adaptive_state["delta"],
        )
        adaptive_estimator.set_state(adaptive_state["state"])
        adaptive_model = GuardedOnlineThermalModel(
            adaptive_estimator,
            scaler,
            adaptive_state["validation_features_scaled"],
            adaptive_state["validation_targets"],
        )
    previous_observation: dict[str, Any] | None = None
    previous_command = np.zeros(3, dtype=float)
    temperature_history = []
    power_history = []
    fallback_steps = 0
    no_safe_action_steps = 0
    emergency_max_cooling_steps = 0
    fault_detected_at = None
    observed_temperature = simulator.measure_temperatures()

    for step in range(steps):
        heat = workloads[step]
        if policy == "fixed":
            command = np.full(3, 70.0)
            if failed_fan >= 0:
                command[failed_fan] = 70.0
        elif policy in ("mpc", "mpc_online_rls"):
            rollout_model = adaptive_model if adaptive_model is not None else model
            current_uncertainty_margin = uncertainty_margin
            if adaptive_model is not None:
                rolling_quantiles = adaptive_model.uncertainty_quantiles(
                    uncertainty_quantiles
                )
                current_uncertainty_margin = (
                    np.arange(1, horizon + 1, dtype=float)[:, None]
                    * rolling_quantiles[None, :]
                )
            rollout = lambda sequence, faulted_fans: _rollout_model(
                sequence,
                simulator=simulator,
                scaler=scaler,
                model=rollout_model,
                heat=heat,
                faulted_fans=faulted_fans,
                observed_temperature=observed_temperature,
                horizon=horizon,
            )
            decision = controller.step(
                previous_command,
                simulator.rpm.copy(),
                candidate_sequences,
                rollout=rollout,
                temperature_limits=limits,
                target_temperatures=targets,
                fallback_sequence=np.full((horizon, 3), 100.0),
                energy_weight=0.02,
                smoothness_weight=0.001,
                uncertainty_margin=current_uncertainty_margin,
            )
            if decision.faulted_fans[failed_fan] if failed_fan >= 0 else False:
                if fault_detected_at is None:
                    fault_detected_at = step
            if decision.mpc.used_fallback:
                fallback_steps += 1
            if decision.fan_command is None:
                no_safe_action_steps += 1
                emergency_max_cooling_steps += 1
                command = np.full(3, 100.0)
                if failed_fan >= 0:
                    command[failed_fan] = 0.0
            else:
                command = decision.fan_command
        else:
            raise ValueError("policy must be 'fixed' or 'mpc'")

        row = simulator.step(command, heat)
        if adaptive_model is not None and previous_observation is not None:
            prior_features = np.asarray(
                [previous_observation[column] for column in FEATURES], dtype=float
            )
            # The current workload is the exogenous input for the transition
            # whose temperature delta has just become observable.
            for zone_index, column in enumerate(HEAT):
                prior_features[FEATURES.index(column)] = heat[zone_index]
            observed_delta = np.asarray(
                [row[column] - previous_observation[column] for column in TEMPS],
                dtype=float,
            )
            # The transition label is available only after the next simulator
            # observation arrives. This update affects subsequent MPC decisions.
            adaptive_model.observe(prior_features, observed_delta)
        previous_observation = row
        observed_temperature = np.asarray(
            [row[column] for column in TEMPS], dtype=float
        )
        previous_command = command.copy()
        temperature_history.append(simulator.temp.copy())
        power_history.append(row["fan_power"])

    temperatures = np.vstack(temperature_history)
    violations = temperatures > limits
    return {
        "policy": policy,
        "failed_fan": int(failed_fan),
        "steps": int(steps),
        "maximum_temperature_by_zone_degC": temperatures.max(axis=0).tolist(),
        "maximum_temperature_degC": float(temperatures.max()),
        "temperature_violation_samples": int(violations.sum()),
        "temperature_violation_steps": int(np.any(violations, axis=1).sum()),
        "fan_energy_proxy": float(np.sum(power_history)),
        "mean_fan_power_proxy": float(np.mean(power_history)),
        "fallback_steps": int(fallback_steps),
        "no_safe_action_steps": int(no_safe_action_steps),
        "emergency_max_cooling_steps": int(emergency_max_cooling_steps),
        "fault_detection_step": fault_detected_at,
        "simulation_temperature_limit_degC": float(temperature_limit),
        "online_adaptation": (
            adaptive_model.summary() if adaptive_model is not None else None
        ),
    }


def run_closed_loop_evaluation(
    *,
    seeds: list[int] = [2026, 2027],
    training_runs: int = 20,
    training_steps: int = 300,
    simulation_steps: int = 150,
    temperature_limit: float = 45.0,
    horizon: int = 4,
    sensor_noise_std: float = 0.12,
    output_dir: str | Path = "data/experiments/closed_loop_evaluation",
) -> dict[str, Any]:
    if len(seeds) < 1 or len(set(seeds)) != len(seeds):
        raise ValueError("provide one or more unique seeds")
    if training_runs < 12 or training_steps < 20 or simulation_steps < 10:
        raise ValueError("insufficient run/step count for evaluation")
    if not np.isfinite(temperature_limit) or temperature_limit <= 0:
        raise ValueError("temperature_limit must be finite and positive")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not np.isfinite(sensor_noise_std) or sensor_noise_std < 0:
        raise ValueError("sensor_noise_std must be finite and non-negative")

    all_results = []
    for seed in seeds:
        train, calibration, online_validation = _training_data(
            training_runs, training_steps, seed
        )
        scaler, model, quantiles, adaptive_state = _fit_dynamics(
            train, calibration, online_validation
        )
        for failed_fan in (-1, 0, 1, 2):
            for policy in ("fixed", "mpc", "mpc_online_rls"):
                all_results.append(_run_policy(
                    seed=seed + 10000,
                    steps=simulation_steps,
                    failed_fan=failed_fan,
                    policy=policy,
                    scaler=scaler,
                    model=model,
                    uncertainty_quantiles=quantiles,
                    temperature_limit=temperature_limit,
                    horizon=horizon,
                    sensor_noise_std=sensor_noise_std,
                    adaptive_state=adaptive_state,
                ))

    grouped: dict[str, Any] = {}
    for failed_fan in (-1, 0, 1, 2):
        scenario = "normal" if failed_fan < 0 else f"fan_{failed_fan + 1}_failed"
        grouped[scenario] = {}
        for policy in ("fixed", "mpc", "mpc_online_rls"):
            rows = [r for r in all_results if r["failed_fan"] == failed_fan and r["policy"] == policy]
            detected_steps = [
                row["fault_detection_step"]
                for row in rows
                if row["fault_detection_step"] is not None
            ]
            grouped[scenario][policy] = {
                "runs": len(rows),
                "mean_fault_detection_step": (
                    float(np.mean(detected_steps)) if detected_steps else None
                ),
                "mean_maximum_temperature_degC": float(np.mean([r["maximum_temperature_degC"] for r in rows])),
                "std_maximum_temperature_degC": float(np.std([r["maximum_temperature_degC"] for r in rows])),
                "mean_temperature_violation_steps": float(np.mean([r["temperature_violation_steps"] for r in rows])),
                "std_temperature_violation_steps": float(np.std([r["temperature_violation_steps"] for r in rows])),
                "mean_fan_energy_proxy": float(np.mean([r["fan_energy_proxy"] for r in rows])),
                "std_fan_energy_proxy": float(np.std([r["fan_energy_proxy"] for r in rows])),
                "mean_fallback_steps": float(np.mean([r["fallback_steps"] for r in rows])),
                "mean_no_safe_action_steps": float(np.mean([r["no_safe_action_steps"] for r in rows])),
            }
            if policy == "mpc_online_rls":
                grouped[scenario][policy]["mean_accepted_updates"] = float(
                    np.mean([r["online_adaptation"]["accepted_updates"] for r in rows])
                )
                grouped[scenario][policy]["mean_rejected_updates"] = float(
                    np.mean([r["online_adaptation"]["rejected_updates"] for r in rows])
                )
                grouped[scenario][policy]["mean_rolling_residual_samples"] = float(
                    np.mean([r["online_adaptation"]["rolling_residual_samples"] for r in rows])
                )
                grouped[scenario][policy]["adaptive_uncertainty_active_runs"] = int(
                    sum(
                        r["online_adaptation"]["adaptive_uncertainty_active"]
                        for r in rows
                    )
                )
        fixed_metrics = grouped[scenario]["fixed"]
        for adaptive_policy in ("mpc", "mpc_online_rls"):
            mpc_metrics = grouped[scenario][adaptive_policy]
            mpc_metrics["change_vs_fixed"] = {
                "maximum_temperature_degC": (
                mpc_metrics["mean_maximum_temperature_degC"]
                - fixed_metrics["mean_maximum_temperature_degC"]
            ),
                "temperature_violation_steps": (
                    mpc_metrics["mean_temperature_violation_steps"]
                    - fixed_metrics["mean_temperature_violation_steps"]
                ),
                "fan_energy_proxy": (
                    mpc_metrics["mean_fan_energy_proxy"]
                    - fixed_metrics["mean_fan_energy_proxy"]
                ),
            }

    result = {
        "experiment": {
            "name": "fixed_vs_frozen_mpc_vs_transactional_online_rls_mpc",
            "seeds": [int(seed) for seed in seeds],
            "training_runs_per_seed": int(training_runs),
            "training_steps_per_run": int(training_steps),
            "simulation_steps": int(simulation_steps),
            "horizon": int(horizon),
            "temperature_limit_degC": float(temperature_limit),
            "temperature_limit_scope": "synthetic benchmark assumption only; not a hardware safety limit",
            "feature_alignment": "current measured state plus the workload applied during the next transition",
            "simulator_only": True,
            "code_revision": os.environ.get("GITHUB_SHA", "not_recorded"),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": __import__("sklearn").__version__,
            "simulator_config": asdict(SimConfig(sensor_noise_std=sensor_noise_std)),
            "training_seed_derivation": "run seed = base seed + run_id",
            "simulation_seed_derivation": "simulation seed = base seed + 10000; workload seed = simulation seed + 5000",
            "controller_config": {
                "candidate_fan_pwm_levels": [0.0, 35.0, 60.0, 85.0],
                "energy_weight": 0.02,
                "smoothness_weight": 0.001,
                "tachometer_fault_debounce": 3,
                "tachometer_recovery_debounce": 5,
                "fallback_pwm": 100.0,
                "emergency_override": "100% PWM on non-faulted fans when MPC returns no safe action",
            },
            "model_config": {
                "ridge_alpha": 1.0,
                "online_rls_forgetting_factor": 0.995,
                "online_rls_delta": 1000.0,
                "online_validation_max_relative_degradation": 0.02,
                "online_validation_absolute_tolerance": 1e-5,
                "uncertainty_calibration_coverage": 0.95,
                "uncertainty_source": "frozen Ridge residual quantiles until 20 online residuals are available, then rolling causal absolute RLS residual quantiles; heuristic only",
                "online_residual_window": 100,
                "online_residual_minimum_samples": 20,
                "online_residual_quantile_parameter": 0.95,
            },
            "runwise_split": {
                "training_run_ids": sorted(int(v) for v in train.run_id.unique()),
                "uncertainty_calibration_run_ids": sorted(
                    int(v) for v in calibration.run_id.unique()
                ),
                "online_update_validation_run_ids": adaptive_state["validation_run_ids"],
                "partitions_disjoint": (
                    len(
                        set(train.run_id.unique())
                        | set(calibration.run_id.unique())
                        | set(online_validation.run_id.unique())
                    )
                    == (
                        train.run_id.nunique()
                        + calibration.run_id.nunique()
                        + online_validation.run_id.nunique()
                    )
                ),
            },
        },
        "scenario_summary": grouped,
        "per_run_results": all_results,
        "limitations": [
            "The predictor is trained and evaluated on the same synthetic simulator family.",
            "Online RLS updates are accepted only when prediction MAE on a fixed, run-disjoint validation set remains within the configured tolerance of its pre-update baseline; this is an accuracy guard, not a thermal safety proof.",
            "For online RLS MPC, uncertainty margins begin with Ridge calibration and switch after 20 observations to rolling causal one-step RLS residual quantiles; serial dependence means these are heuristic and not a calibrated multi-step trajectory confidence bound.",
            "The online update uses the previous observation row only after the next observation arrives, so it cannot use the current transition target before prediction.",
            "The online update acceptance set is a separate run-wise partition from both model training and uncertainty calibration; repeated validation can still overfit this fixed partition.",
            "The current workload is held constant over the MPC horizon; within-horizon workload transitions are not forecast.",
            "The additive horizon uncertainty margin is a conservative heuristic, not a jointly calibrated trajectory confidence bound.",
            "The finite candidate set is not a globally optimal continuous MPC solution.",
            "When MPC returns no safe action, this simulation harness applies maximum cooling on non-faulted fans; that emergency override is not independently proven safe.",
            "No physical hardware, real fan tachometer, or validated temperature limit is involved.",
        ],
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    path = destination / "closed_loop_metrics.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["artifacts"] = {"metrics_json": str(path)}
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved closed-loop simulation metrics to {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027])
    parser.add_argument("--training-runs", type=int, default=20)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--simulation-steps", type=int, default=150)
    parser.add_argument("--temperature-limit", type=float, default=45.0)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--sensor-noise-std", type=float, default=0.12)
    parser.add_argument("--out", default="data/experiments/closed_loop_evaluation")
    args = parser.parse_args()
    run_closed_loop_evaluation(
        seeds=args.seeds,
        training_runs=args.training_runs,
        training_steps=args.training_steps,
        simulation_steps=args.simulation_steps,
        temperature_limit=args.temperature_limit,
        horizon=args.horizon,
        sensor_noise_std=args.sensor_noise_std,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
