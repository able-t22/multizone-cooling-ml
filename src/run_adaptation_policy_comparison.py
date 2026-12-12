"""Compare online RLS forgetting factors under repeated abrupt fan-effect shifts.

Training runs are nominal and independent of each shifted test run. Predictions
are always recorded before revealing the current target to the online learner.
This is a simulator-only adaptation-policy comparison.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

from online_rls import MultiOutputRLS
from run_research_evaluation import FEATURES, TARGETS, build_experiment_frame
from run_online_adaptation import _make_shifted_run

FORGETTING_FACTORS = (0.98, 0.995, 0.999, 1.0)


def _metrics(y: np.ndarray, p: np.ndarray) -> dict:
    return {
        "mae_degC_per_step": float(mean_absolute_error(y, p)),
        "rmse_degC_per_step": float(mean_squared_error(y, p) ** 0.5),
    }


def run_study(*, runs: int = 30, training_steps: int = 300,
              test_steps: int = 300, seeds: tuple[int, ...] = (2026, 2027, 2028),
              shift_fraction: float = 0.5, fan_effect_scale: float = 0.6,
              output_dir: str = "data/experiments/adaptation_policy"):
    if runs < 12 or training_steps < 20 or test_steps < 20:
        raise ValueError("runs must be >=12 and step counts >=20")
    if not seeds:
        raise ValueError("at least one seed is required")
    per_seed = []
    for seed in seeds:
        training = build_experiment_frame(runs, training_steps, seed)
        x_train = training[FEATURES].to_numpy(float)
        y_train = training[TARGETS].to_numpy(float)
        scaler = StandardScaler().fit(x_train)
        x_scaled = scaler.transform(x_train)
        ridge = Ridge(alpha=1.0).fit(x_scaled, y_train)
        baseline_rls = MultiOutputRLS(x_scaled.shape[1], len(TARGETS),
                                      forgetting_factor=1.0, delta=1000.0).fit(x_scaled, y_train)
        test = _make_shifted_run(run_id=runs, seed=seed + 100000,
                                 steps=test_steps, shift_fraction=shift_fraction,
                                 fan_effect_scale=fan_effect_scale)
        x_test = scaler.transform(test[FEATURES].to_numpy(float))
        y_test = test[TARGETS].to_numpy(float)
        phase = test["phase"].to_numpy()
        predictions = {
            "ridge_frozen": ridge.predict(x_test),
            "rls_frozen": baseline_rls.predict(x_test),
        }
        for factor in FORGETTING_FACTORS:
            model = MultiOutputRLS(x_scaled.shape[1], len(TARGETS),
                                   forgetting_factor=factor, delta=1000.0).fit(x_scaled, y_train)
            pred = np.empty_like(y_test)
            for i in range(len(x_test)):
                pred[i] = model.predict(x_test[i])[0]
                model.partial_fit(x_test[i], y_test[i])
            predictions[f"rls_online_lambda_{factor}"] = pred
        seed_result = {"seed": int(seed), "phase_metrics": {}}
        for phase_name in ("pre_shift", "post_shift"):
            mask = phase == phase_name
            seed_result["phase_metrics"][phase_name] = {
                name: _metrics(y_test[mask], pred[mask])
                for name, pred in predictions.items()
            }
        per_seed.append(seed_result)

    aggregate = {}
    for phase_name in ("pre_shift", "post_shift"):
        names = per_seed[0]["phase_metrics"][phase_name]
        aggregate[phase_name] = {}
        for model_name in names:
            maes = [item["phase_metrics"][phase_name][model_name]["mae_degC_per_step"] for item in per_seed]
            rmses = [item["phase_metrics"][phase_name][model_name]["rmse_degC_per_step"] for item in per_seed]
            aggregate[phase_name][model_name] = {
                "mean_mae_degC_per_step": float(np.mean(maes)),
                "std_mae_across_seeds": float(np.std(maes)),
                "mean_rmse_degC_per_step": float(np.mean(rmses)),
            }
    result = {
        "experiment": {
            "name": "online_rls_forgetting_factor_policy_comparison",
            "seeds": list(seeds), "training_runs_per_seed": runs,
            "training_steps_per_run": training_steps, "test_steps": test_steps,
            "shift_fraction": shift_fraction, "fan_effect_scale_after_shift": fan_effect_scale,
            "forgetting_factors": list(FORGETTING_FACTORS),
            "prediction_before_update": True, "simulator_only": True,
            "training_test_runs_disjoint": True,
        },
        "aggregate_phase_metrics": aggregate,
        "per_seed": per_seed,
        "limitations": [
            "Synthetic simulator only; no hardware or production telemetry.",
            "Only abrupt fan-effect reduction is tested in this study.",
            "Online updates receive each target after prediction; real deployments may have delayed or missing labels.",
            "Forgetting-factor performance may depend on the shift magnitude and operating regime.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "adaptation_policy_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = ["# Online adaptation policy comparison", "", "Synthetic simulator evidence only.", ""]
    for phase_name, models in aggregate.items():
        lines += [f"## {phase_name.replace('_', ' ').title()}", "",
                  "| Model | Mean MAE | MAE SD across seeds | Mean RMSE |",
                  "|---|---:|---:|---:|"]
        for name, item in models.items():
            lines.append(f"| {name} | {item['mean_mae_degC_per_step']:.6f} | {item['std_mae_across_seeds']:.6f} | {item['mean_rmse_degC_per_step']:.6f} |")
        lines.append("")
    lines += ["## Limitations", *[f"- {x}" for x in result["limitations"]], ""]
    (out / "adaptation_policy_report.md").write_text("\n".join(lines))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--test-steps", type=int, default=300)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--shift-fraction", type=float, default=0.5)
    parser.add_argument("--fan-effect-scale", type=float, default=0.6)
    parser.add_argument("--out", default="data/experiments/adaptation_policy")
    args = parser.parse_args()
    result = run_study(runs=args.runs, training_steps=args.training_steps,
                       test_steps=args.test_steps, seeds=tuple(args.seeds),
                       shift_fraction=args.shift_fraction,
                       fan_effect_scale=args.fan_effect_scale, output_dir=args.out)
    print(json.dumps(result["aggregate_phase_metrics"], indent=2))


if __name__ == "__main__":
    main()
