"""Paired multi-seed closed-loop MPC evaluation with bootstrap intervals.

Uses the existing synthetic simulator/controller evaluation. Not hardware validation.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from run_closed_loop_evaluation import run_closed_loop_evaluation


SCENARIOS = (-1, 0, 1, 2)
POLICIES = ("fixed", "mpc", "mpc_online_rls")
METRICS = ("maximum_temperature_degC", "temperature_violation_steps", "fan_energy_proxy")


def _bootstrap_interval(values, *, rng, draws=2000):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("bootstrap values must be a finite vector with at least two entries")
    samples = rng.choice(values, size=(draws, len(values)), replace=True)
    means = samples.mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def run_multiseed_mpc_evaluation(*, seeds=None, training_runs=20, training_steps=300,
                                  simulation_steps=150, temperature_limit=45.0,
                                  horizon=4, bootstrap_draws=2000,
                                  output_dir="data/experiments/stage12_multiseed_mpc"):
    seeds = [2026, 2027, 2028, 2029, 2030] if seeds is None else list(seeds)
    if len(seeds) < 2 or len(set(seeds)) != len(seeds):
        raise ValueError("at least two unique seeds are required for paired intervals")
    if bootstrap_draws < 100:
        raise ValueError("bootstrap_draws must be at least 100")

    with tempfile.TemporaryDirectory() as temp:
        base = run_closed_loop_evaluation(
            seeds=seeds, training_runs=training_runs, training_steps=training_steps,
            simulation_steps=simulation_steps, temperature_limit=temperature_limit,
            horizon=horizon, output_dir=temp,
        )
    per_run = base["per_run_results"]
    expected = len(seeds) * len(SCENARIOS) * len(POLICIES)
    if len(per_run) != expected:
        raise RuntimeError(f"expected {expected} per-run rows, got {len(per_run)}")

    # The underlying evaluator emits each seed as a contiguous block:
    # four fault scenarios, each with fixed, frozen MPC, and online-RLS MPC.
    keyed = {}
    cursor = 0
    for seed in seeds:
        for failed in SCENARIOS:
            scenario = "normal" if failed == -1 else f"fan_{failed + 1}_failed"
            for policy in POLICIES:
                row = per_run[cursor]
                cursor += 1
                if row["failed_fan"] != failed or row["policy"] != policy:
                    raise RuntimeError("unexpected per-run result ordering; refusing to mis-pair seeds")
                keyed[(seed, scenario, policy)] = row

    rng = np.random.default_rng(9122026)
    summary = {}
    for failed in SCENARIOS:
        scenario = "normal" if failed == -1 else f"fan_{failed + 1}_failed"
        summary[scenario] = {}
        for policy in POLICIES:
            metric_summary = {}
            for metric in METRICS:
                values = [keyed[(seed, scenario, policy)][metric] for seed in seeds]
                metric_summary[metric] = {
                    "mean": float(np.mean(values)),
                    "seed_standard_deviation": float(np.std(values, ddof=1)),
                    "bootstrap_95pct_mean_interval": _bootstrap_interval(values, rng=rng, draws=bootstrap_draws),
                }
                if policy != "fixed":
                    deltas = [
                        keyed[(seed, scenario, policy)][metric]
                        - keyed[(seed, scenario, "fixed")][metric]
                        for seed in seeds
                    ]
                    metric_summary[metric]["paired_delta_vs_fixed"] = {
                        "mean": float(np.mean(deltas)),
                        "bootstrap_95pct_mean_interval": _bootstrap_interval(deltas, rng=rng, draws=bootstrap_draws),
                        "interpretation": "negative means lower metric than fixed policy",
                    }
            metric_summary["fallback_steps_mean"] = float(np.mean([
                keyed[(seed, scenario, policy)]["fallback_steps"] for seed in seeds
            ]))
            metric_summary["no_safe_action_steps_mean"] = float(np.mean([
                keyed[(seed, scenario, policy)]["no_safe_action_steps"] for seed in seeds
            ]))
            summary[scenario][policy] = metric_summary

    report = {
        "experiment": "paired_multiseed_closed_loop_mpc_evaluation",
        "seeds": seeds,
        "training_runs": training_runs,
        "training_steps": training_steps,
        "simulation_steps": simulation_steps,
        "temperature_limit_degC": temperature_limit,
        "temperature_limit_scope": "synthetic benchmark assumption only; not a hardware safety limit",
        "horizon": horizon,
        "bootstrap_draws": bootstrap_draws,
        "bootstrap_seed": 9122026,
        "scenario_summary": summary,
        "source_experiment": base["experiment"],
        "limitations": base["limitations"] + [
            "Bootstrap intervals are descriptive with only the configured number of independent seeds.",
            "Intervals do not account for simulator-family misspecification or real-world domain shift.",
            "Per-seed policy comparisons are paired on the same simulation seed and workload profile.",
        ],
    }
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "multiseed_mpc_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Paired multi-seed closed-loop MPC evaluation", "",
        f"Seeds: {', '.join(map(str, seeds))}. Bootstrap draws: {bootstrap_draws}.",
        "All temperature limits are synthetic benchmark assumptions.", "",
    ]
    for scenario, policies in summary.items():
        lines += [f"## {scenario}", "",
                  "| Policy | Metric | Mean | 95% bootstrap interval | Paired delta vs fixed | Delta interval |",
                  "|---|---|---:|---:|---:|---:|"]
        for policy, metrics in policies.items():
            for metric in METRICS:
                item = metrics[metric]
                ci = item["bootstrap_95pct_mean_interval"]
                delta = item.get("paired_delta_vs_fixed")
                delta_mean = "—" if delta is None else f'{delta["mean"]:.4f}'
                delta_ci = "—" if delta is None else f'[{delta["bootstrap_95pct_mean_interval"][0]:.4f}, {delta["bootstrap_95pct_mean_interval"][1]:.4f}]'
                lines.append(f'| {policy} | {metric} | {item["mean"]:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] | {delta_mean} | {delta_ci} |')
        lines.append("")
    lines += ["## Limitations"] + ["- " + item for item in report["limitations"]]
    (out / "multiseed_mpc_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029, 2030])
    parser.add_argument("--training-runs", type=int, default=20)
    parser.add_argument("--training-steps", type=int, default=300)
    parser.add_argument("--simulation-steps", type=int, default=150)
    parser.add_argument("--temperature-limit", type=float, default=45.0)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--bootstrap-draws", type=int, default=2000)
    parser.add_argument("--out", default="data/experiments/stage12_multiseed_mpc")
    args = parser.parse_args()
    result = run_multiseed_mpc_evaluation(
        seeds=args.seeds, training_runs=args.training_runs, training_steps=args.training_steps,
        simulation_steps=args.simulation_steps, temperature_limit=args.temperature_limit,
        horizon=args.horizon, bootstrap_draws=args.bootstrap_draws, output_dir=args.out,
    )
    print(json.dumps({"seeds": result["seeds"], "scenarios": list(result["scenario_summary"])}, indent=2))


if __name__ == "__main__":
    main()
