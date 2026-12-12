"""Evaluate uncertainty-aware fan probing under normal and N-1 conditions.

All predictions use only the learned model and tachometer-confirmed faults.
A deep-copied simulator is used after each decision solely to score the
selected probe's counterfactual trajectory; this oracle is never available to
the safety gate or controller.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.preprocessing import StandardScaler

from run_closed_loop_evaluation import (
    _fit_dynamics,
    _rollout_model,
    _training_data,
    _workload_profile,
)
from tachometer import TachometerMonitor
from thermal_safety import assess_probe_candidates
from thermal_sim import SimConfig, ThermalSimulator


def _probe_sequences(
    current_pwm: np.ndarray,
    horizon: int,
    *,
    probe_increment: float = 10.0,
) -> np.ndarray:
    """Return baseline plus one-fan-at-a-time positive PWM probes."""
    if current_pwm.shape != (3,):
        raise ValueError("current_pwm must contain three fan commands")
    if horizon < 1 or probe_increment <= 0:
        raise ValueError("horizon and probe_increment must be positive")
    sequences = np.tile(current_pwm, (4, horizon, 1)).astype(float)
    for fan_index in range(3):
        sequences[fan_index + 1, :, fan_index] = np.clip(
            sequences[fan_index + 1, :, fan_index] + probe_increment,
            0.0,
            100.0,
        )
    return sequences


def _eligible_probe_order(
    faulted_fans: np.ndarray,
    step: int,
) -> list[int]:
    """Return healthy single-fan probes in a rotating order, then baseline."""
    faulted = np.asarray(faulted_fans, dtype=bool)
    if faulted.shape != (3,):
        raise ValueError("faulted_fans must contain three flags")
    healthy = [index for index in range(3) if not faulted[index]]
    if healthy:
        offset = int(step) % len(healthy)
        healthy = healthy[offset:] + healthy[:offset]
    return [index + 1 for index in healthy] + [0]


def _score_counterfactual(
    simulator: ThermalSimulator,
    sequence: np.ndarray,
    workloads: np.ndarray,
    step: int,
    *,
    temperature_limit: float,
) -> tuple[bool, float]:
    """Use a private simulator copy to score the selected probe after selection."""
    oracle = copy.deepcopy(simulator)
    maximum = -np.inf
    for offset, command in enumerate(sequence):
        heat = workloads[min(step + offset, len(workloads) - 1)]
        oracle.step(command, heat)
        maximum = max(maximum, float(np.max(oracle.temp)))
    return maximum <= temperature_limit, maximum


def _run_probe_scenario(
    *,
    seed: int,
    failed_fan: int,
    steps: int,
    horizon: int,
    scaler: StandardScaler,
    model: Any,
    uncertainty_quantiles: np.ndarray,
    temperature_limit: float,
    engineering_margin: float,
    minimum_headroom: float,
    probe_increment: float,
    sensor_noise_std: float,
) -> dict[str, Any]:
    simulator = ThermalSimulator(
        seed=seed,
        config=SimConfig(sensor_noise_std=sensor_noise_std),
    )
    simulator.fault_fan = int(failed_fan)
    simulator.fault_status = int(failed_fan >= 0)
    workloads = _workload_profile(steps, seed + 5000)
    monitor = TachometerMonitor(3, fault_debounce=3, recovery_debounce=5)
    probe_baseline_pwm = np.full(3, 50.0, dtype=float)
    last_command = probe_baseline_pwm.copy()
    limits = np.full(3, temperature_limit, dtype=float)
    horizon_scale = np.arange(1, horizon + 1, dtype=float)[:, None]
    uncertainty_margin = horizon_scale * uncertainty_quantiles[None, :]
    engineering = np.full((horizon, 3), engineering_margin, dtype=float)

    trace: list[dict[str, Any]] = []
    rejected_candidates = 0
    faulted_probe_candidates_skipped = 0
    selected_probes = 0
    unsafe_accepted_probes = 0
    no_safe_candidate_steps = 0
    temperature_violations = 0
    fault_detected_at = None
    observed_temperature = simulator.measure_temperatures()

    for step in range(steps):
        heat = workloads[step]
        status = monitor.update(last_command, simulator.rpm.copy())
        faulted = np.asarray(status.faulted, dtype=bool)
        if failed_fan >= 0 and faulted[failed_fan] and fault_detected_at is None:
            fault_detected_at = step

        sequences = _probe_sequences(
            probe_baseline_pwm, horizon, probe_increment=probe_increment
        )
        # Fault isolation applies to every candidate, including the baseline.
        # Otherwise the baseline could keep requesting PWM from a latched-fault
        # fan even though that fan's individual probe is omitted from the order.
        sequences[:, :, faulted] = 0.0
        predicted = np.stack([
            _rollout_model(
                sequence,
                simulator=simulator,
                scaler=scaler,
                model=model,
                heat=heat,
                faulted_fans=faulted,
                observed_temperature=observed_temperature,
                horizon=horizon,
            )
            for sequence in sequences
        ])
        upper = predicted + uncertainty_margin[None, :, :] + engineering[None, :, :]
        decision = assess_probe_candidates(
            upper,
            limits,
            minimum_headroom=minimum_headroom,
        )
        order = _eligible_probe_order(faulted, step)
        rejected_candidates += sum(
            not decision.safe_candidates[index] for index in order
        )
        faulted_probe_candidates_skipped += int(np.sum(faulted))

        # Prefer a safe probe on a tachometer-healthy fan. The unperturbed
        # baseline remains eligible and is considered last.
        selected_index = next(
            (index for index in order if decision.safe_candidates[index]),
            None,
        )
        if selected_index is None:
            no_safe_candidate_steps += 1
            command = last_command.copy()
            command[faulted] = 0.0
            chosen_probe = False
            predicted_minimum_headroom = min(decision.minimum_headroom_by_candidate)
            counterfactual_safe = None
            counterfactual_maximum = None
        else:
            sequence = sequences[selected_index]
            command = sequence[0].copy()
            chosen_probe = selected_index != 0
            predicted_minimum_headroom = decision.minimum_headroom_by_candidate[selected_index]
            counterfactual_safe, counterfactual_maximum = _score_counterfactual(
                simulator,
                sequence,
                workloads,
                step,
                temperature_limit=temperature_limit,
            )
            if chosen_probe:
                selected_probes += 1
                if not counterfactual_safe:
                    unsafe_accepted_probes += 1

        row = simulator.step(command, heat)
        violation = bool(np.any(simulator.temp > limits))
        temperature_violations += int(violation)
        trace.append({
            "step": int(step),
            "selected_candidate_index": selected_index,
            "probe_selected": bool(chosen_probe),
            "tachometer_confirmed_faults": faulted.tolist(),
            "faulted_probe_candidates_skipped": int(np.sum(faulted)),
            "minimum_predicted_headroom_degC": float(predicted_minimum_headroom),
            "counterfactual_horizon_safe": counterfactual_safe,
            "counterfactual_maximum_temperature_degC": counterfactual_maximum,
            "actual_maximum_temperature_degC": float(np.max(simulator.temp)),
            "actual_temperature_violation": violation,
            "fan_1_pwm": float(command[0]),
            "fan_2_pwm": float(command[1]),
            "fan_3_pwm": float(command[2]),
            "fan_energy_proxy": float(row["fan_power"]),
        })
        observed_temperature = np.asarray(
            [row[f"temperature_zone_{zone}"] for zone in range(1, 4)],
            dtype=float,
        )
        last_command = command.copy()

    return {
        "failed_fan": int(failed_fan),
        "steps": int(steps),
        "selected_probes": int(selected_probes),
        "rejected_candidate_count": int(rejected_candidates),
        "faulted_probe_candidates_skipped": int(faulted_probe_candidates_skipped),
        "no_safe_candidate_steps": int(no_safe_candidate_steps),
        "unsafe_accepted_probes": int(unsafe_accepted_probes),
        "temperature_violation_steps": int(temperature_violations),
        "maximum_temperature_degC": float(
            max(row["actual_maximum_temperature_degC"] for row in trace)
        ),
        "fan_energy_proxy": float(sum(row["fan_energy_proxy"] for row in trace)),
        "fault_detection_step": fault_detected_at,
        "trace": trace,
    }


def run_probe_safety_evaluation(
    *,
    seeds: list[int] = [2026, 2027, 2028],
    training_runs: int = 50,
    training_steps: int = 500,
    simulation_steps: int = 150,
    horizon: int = 4,
    temperature_limit: float = 40.0,
    engineering_margin: float = 1.0,
    minimum_headroom: float = 0.0,
    probe_increment: float = 10.0,
    sensor_noise_std: float = 0.12,
    output_dir: str | Path = "data/experiments/probe_safety",
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if training_runs < 12 or training_steps < 20 or simulation_steps < 10:
        raise ValueError("insufficient training or simulation data")
    if horizon < 1 or temperature_limit <= 0:
        raise ValueError("horizon and temperature_limit must be positive")
    if engineering_margin < 0 or minimum_headroom < 0 or probe_increment <= 0:
        raise ValueError("margins must be non-negative and probe_increment positive")
    if not np.isfinite(sensor_noise_std) or sensor_noise_std < 0:
        raise ValueError("sensor_noise_std must be finite and non-negative")

    rows: list[dict[str, Any]] = []
    trace_rows: list[dict[str, Any]] = []
    partition_manifest: dict[str, Any] = {}
    calibration_quantiles: dict[str, list[float]] = {}
    for seed in seeds:
        train, calibration, online_validation = _training_data(
            training_runs, training_steps, seed
        )
        scaler, model, quantiles, _ = _fit_dynamics(
            train, calibration, online_validation
        )
        partition_manifest[str(seed)] = {
            "training_run_ids": sorted(int(v) for v in train.run_id.unique()),
            "uncertainty_calibration_run_ids": sorted(
                int(v) for v in calibration.run_id.unique()
            ),
            "online_update_validation_run_ids": sorted(
                int(v) for v in online_validation.run_id.unique()
            ),
        }
        calibration_quantiles[str(seed)] = quantiles.tolist()
        for failed_fan in (-1, 0, 1, 2):
            result = _run_probe_scenario(
                seed=seed + 10000,
                failed_fan=failed_fan,
                steps=simulation_steps,
                horizon=horizon,
                scaler=scaler,
                model=model,
                uncertainty_quantiles=quantiles,
                temperature_limit=temperature_limit,
                engineering_margin=engineering_margin,
                minimum_headroom=minimum_headroom,
                probe_increment=probe_increment,
                sensor_noise_std=sensor_noise_std,
            )
            scenario_trace = result.pop("trace")
            result["seed"] = int(seed)
            rows.append(result)
            trace_rows.extend(
                {
                    "seed": int(seed),
                    **item,
                    "failed_fan": int(failed_fan),
                }
                for item in scenario_trace
            )

    summary: dict[str, Any] = {}
    for failed_fan in (-1, 0, 1, 2):
        name = "normal" if failed_fan < 0 else f"fan_{failed_fan + 1}_failed"
        subset = [row for row in rows if row["failed_fan"] == failed_fan]
        detected_steps = [
            row["fault_detection_step"]
            for row in subset
            if row["fault_detection_step"] is not None
        ]
        summary[name] = {
            "runs": len(subset),
            "mean_fault_detection_step": (
                float(np.mean(detected_steps)) if detected_steps else None
            ),
            "mean_selected_probes": float(np.mean([r["selected_probes"] for r in subset])),
            "mean_rejected_candidate_count": float(np.mean([r["rejected_candidate_count"] for r in subset])),
            "mean_faulted_probe_candidates_skipped": float(
                np.mean([r["faulted_probe_candidates_skipped"] for r in subset])
            ),
            "mean_no_safe_candidate_steps": float(np.mean([r["no_safe_candidate_steps"] for r in subset])),
            "mean_unsafe_accepted_probes": float(np.mean([r["unsafe_accepted_probes"] for r in subset])),
            "unsafe_accepted_probe_rate": float(
                sum(r["unsafe_accepted_probes"] for r in subset)
                / max(1, sum(r["selected_probes"] for r in subset))
            ),
            "mean_temperature_violation_steps": float(np.mean([r["temperature_violation_steps"] for r in subset])),
            "mean_maximum_temperature_degC": float(np.mean([r["maximum_temperature_degC"] for r in subset])),
            "mean_fan_energy_proxy": float(np.mean([r["fan_energy_proxy"] for r in subset])),
        }

    result = {
        "experiment": {
            "name": "uncertainty_aware_single_fan_probe_safety",
            "seeds": [int(seed) for seed in seeds],
            "training_runs_per_seed": int(training_runs),
            "training_steps_per_run": int(training_steps),
            "simulation_steps": int(simulation_steps),
            "horizon": int(horizon),
            "temperature_limit_degC": float(temperature_limit),
            "engineering_margin_degC": float(engineering_margin),
            "minimum_headroom_degC": float(minimum_headroom),
            "probe_increment_pwm_percentage_points": float(probe_increment),
            "probe_policy": "baseline plus one-fan-at-a-time positive PWM probe; fan order rotates by step",
            "counterfactual_scoring": "deep-copied simulator used only after the gate selects a candidate; never exposed to the gate",
            "code_revision": os.environ.get("GITHUB_SHA", "not_recorded"),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "pandas_version": pd.__version__,
            "scikit_learn_version": sklearn.__version__,
            "simulator_config": asdict(SimConfig(sensor_noise_std=sensor_noise_std)),
            "controller_config": {
                "baseline_pwm": 50.0,
                "probe_increment_pwm_percentage_points": float(probe_increment),
                "tachometer_fault_debounce": 3,
                "tachometer_recovery_debounce": 5,
                "candidate_order": "rotating fan order; baseline last",
            },
            "uncertainty_calibration_quantiles_by_seed": calibration_quantiles,
            "runwise_partitions_by_seed": partition_manifest,
            "simulator_only": True,
        },
        "scenario_summary": summary,
        "per_run_results": rows,
        "limitations": [
            "The thermal predictor is trained and evaluated on the same synthetic simulator family.",
            "The current workload is held constant over the prediction horizon.",
            "The additive horizon uncertainty margin is a heuristic, not a jointly calibrated trajectory confidence bound.",
            "The no-safe-candidate fallback holds the previous command; it is not a validated hardware-safe action.",
            "The counterfactual simulator is used only for offline scoring and is unavailable to the online decision.",
            "No physical hardware, real sensors, or validated equipment temperature limits are involved.",
        ],
    }

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    metrics_path = destination / "probe_safety_metrics.json"
    trace_path = destination / "probe_safety_trace.csv"
    result["artifacts"] = {
        "metrics_json": str(metrics_path),
        "trace_csv": str(trace_path),
    }
    metrics_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    pd.DataFrame(trace_rows).to_csv(trace_path, index=False)
    print(f"Saved probe safety metrics to {metrics_path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--training-runs", type=int, default=50)
    parser.add_argument("--training-steps", type=int, default=500)
    parser.add_argument("--simulation-steps", type=int, default=150)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--temperature-limit", type=float, default=40.0)
    parser.add_argument("--engineering-margin", type=float, default=1.0)
    parser.add_argument("--minimum-headroom", type=float, default=0.0)
    parser.add_argument("--probe-increment", type=float, default=10.0)
    parser.add_argument("--sensor-noise-std", type=float, default=0.12)
    parser.add_argument("--out", default="data/experiments/probe_safety")
    args = parser.parse_args()
    run_probe_safety_evaluation(
        seeds=args.seeds,
        training_runs=args.training_runs,
        training_steps=args.training_steps,
        simulation_steps=args.simulation_steps,
        horizon=args.horizon,
        temperature_limit=args.temperature_limit,
        engineering_margin=args.engineering_margin,
        minimum_headroom=args.minimum_headroom,
        probe_increment=args.probe_increment,
        sensor_noise_std=args.sensor_noise_std,
        output_dir=args.out,
    )


if __name__ == "__main__":
    main()
