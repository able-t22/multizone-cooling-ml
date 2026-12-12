"""Stress-test transactional online RLS under drift and corrupted observations.

This is a controlled regression stress test of the existing update guard, not
thermal-hardware validation. It compares unconditional RLS updates with the
fixed-validation transactional guard under an abrupt coefficient shift and
intermittent target corruption.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.preprocessing import StandardScaler

from adaptive_thermal_model import GuardedOnlineThermalModel
from online_rls import MultiOutputRLS


def _make_data(seed: int, n_features: int = 8, n_outputs: int = 3):
    rng = np.random.default_rng(seed)
    weights = rng.normal(0.0, 0.35, size=(n_features, n_outputs))
    x_train = rng.normal(size=(500, n_features))
    y_train = x_train @ weights + rng.normal(0.0, 0.05, (500, n_outputs))
    x_validation = rng.normal(size=(200, n_features))
    y_validation = x_validation @ weights + rng.normal(0.0, 0.05, (200, n_outputs))
    x_stream = rng.normal(size=(400, n_features))
    shifted_weights = weights.copy()
    shifted_weights[:4] += rng.normal(0.0, 0.45, size=(4, n_outputs))
    y_stream = np.empty((400, n_outputs))
    for i, x in enumerate(x_stream):
        active = shifted_weights if i >= 200 else weights
        y_stream[i] = x @ active + rng.normal(0.0, 0.05, n_outputs)
    corrupted = np.zeros(400, dtype=bool)
    corrupted_indices = rng.choice(np.arange(400), size=20, replace=False)
    corrupted[corrupted_indices] = True
    y_stream[corrupted] += rng.normal(0.0, 3.0, size=(corrupted.sum(), n_outputs))
    return x_train, y_train, x_validation, y_validation, x_stream, y_stream, corrupted


def run_guard_stress(*, seeds: list[int] | None = None, output_dir: str | Path = "data/experiments/guard_stress") -> dict[str, Any]:
    seeds = [2026, 2027, 2028] if seeds is None else list(seeds)
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    results = []
    for seed in seeds:
        xtr, ytr, xv, yv, xs, ys, corrupted = _make_data(seed)
        scaler = StandardScaler().fit(xtr)
        xtr_s, xv_s, xs_s = scaler.transform(xtr), scaler.transform(xv), scaler.transform(xs)
        initial = MultiOutputRLS(xtr.shape[1], ytr.shape[1], forgetting_factor=0.995, delta=100.0)
        initial.fit(xtr_s, ytr)
        frozen_state = initial.get_state()

        unconditional = MultiOutputRLS(xtr.shape[1], ytr.shape[1], forgetting_factor=0.995, delta=100.0)
        unconditional.set_state(frozen_state)
        guarded_estimator = MultiOutputRLS(xtr.shape[1], ytr.shape[1], forgetting_factor=0.995, delta=100.0)
        guarded_estimator.set_state(frozen_state)
        guarded = GuardedOnlineThermalModel(
            guarded_estimator, scaler, xv_s, yv,
            max_relative_degradation=0.02,
            absolute_tolerance=1e-5,
            residual_window=100,
            minimum_residual_samples=20,
        )
        errors = {"frozen": [], "unconditional": [], "guarded": []}
        accepted_corrupt = 0
        rejected_corrupt = 0
        for i, (x, y) in enumerate(zip(xs, ys)):
            x_scaled = xs_s[i:i+1]
            errors["frozen"].append(float(np.mean(np.abs(y - initial.predict(x_scaled)[0]))))
            errors["unconditional"].append(float(np.mean(np.abs(y - unconditional.predict(x_scaled)[0]))))
            errors["guarded"].append(float(np.mean(np.abs(y - guarded.predict(x_scaled)[0]))))
            unconditional.partial_fit(x_scaled, y.reshape(1, -1))
            update = guarded.observe(x, y)
            if corrupted[i]:
                accepted_corrupt += int(update.accepted)
                rejected_corrupt += int(not update.accepted)

        def phase_mean(values, start, end):
            return float(np.mean(values[start:end]))
        results.append({
            "seed": int(seed),
            "corrupted_observations": int(corrupted.sum()),
            "accepted_corrupted_updates": accepted_corrupt,
            "rejected_corrupted_updates": rejected_corrupt,
            "unconditional": {
                "pre_shift_mae": phase_mean(errors["unconditional"], 0, 200),
                "post_shift_mae": phase_mean(errors["unconditional"], 200, 400),
            },
            "guarded": {
                "pre_shift_mae": phase_mean(errors["guarded"], 0, 200),
                "post_shift_mae": phase_mean(errors["guarded"], 200, 400),
                **guarded.summary(),
            },
            "frozen": {
                "pre_shift_mae": phase_mean(errors["frozen"], 0, 200),
                "post_shift_mae": phase_mean(errors["frozen"], 200, 400),
            },
        })
    aggregate = {}
    for policy in ("frozen", "unconditional", "guarded"):
        aggregate[policy] = {
            phase: float(np.mean([row[policy][phase] for row in results]))
            for phase in ("pre_shift_mae", "post_shift_mae")
        }
    report = {
        "experiment": "transactional_rls_guard_drift_and_corruption_stress",
        "seeds": seeds,
        "stream_steps_per_seed": 400,
        "shift_step": 200,
        "corruption_count_per_seed": 20,
        "aggregate": aggregate,
        "per_seed": results,
        "limitations": [
            "Controlled synthetic regression stress test, not a thermal simulator or hardware experiment.",
            "The fixed validation set represents nominal operation; a guard may reject useful adaptation when the operating regime changes.",
            "Intermittent target corruption is injected synthetically and does not represent a validated sensor-fault model.",
            "The guard checks validation prediction error only and is not a thermal safety proof.",
        ],
    }
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "guard_stress_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (destination / "guard_stress_report.md").write_text(
        "# Transactional RLS guard stress test\n\n"
        "Controlled synthetic regression study; not hardware validation.\n\n"
        + "\n".join(f"- **{name}**: pre-shift MAE {values['pre_shift_mae']:.5f}; post-shift MAE {values['post_shift_mae']:.5f}"
                    for name, values in aggregate.items())
        + "\n\n## Limitations\n" + "\n".join(f"- {item}" for item in report["limitations"]) + "\n",
        encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--out", default="data/experiments/guard_stress")
    args = parser.parse_args()
    result = run_guard_stress(seeds=args.seeds, output_dir=args.out)
    print(json.dumps(result["aggregate"], indent=2))


if __name__ == "__main__":
    main()
