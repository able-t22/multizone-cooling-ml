"""Repeat the run-wise benchmark across independent random seeds.

Example:
  python src/run_seed_sweep.py --seeds 2026 2027 2028 --runs 50 --steps 500
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from run_research_evaluation import run_benchmark


def run_seed_sweep(
    *,
    seeds: list[int],
    runs: int = 50,
    steps: int = 500,
    output_dir: str | Path = "data/experiments/seed_sweep",
) -> dict[str, Any]:
    if len(seeds) < 2:
        raise ValueError("at least two independent seeds are required")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be unique")

    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results = []
    for seed in seeds:
        result = run_benchmark(
            runs=runs,
            steps=steps,
            seed=int(seed),
            output_dir=destination / f"seed_{seed}",
        )
        results.append(result)

    model_names = sorted(results[0]["models"])
    summary: dict[str, Any] = {}
    for model_name in model_names:
        mae = np.asarray([
            item["models"][model_name]["mae_mean_degC_per_step"]
            for item in results
        ], dtype=float)
        rmse = np.asarray([
            item["models"][model_name]["rmse_mean_degC_per_step"]
            for item in results
        ], dtype=float)
        summary[model_name] = {
            "mae_mean": float(np.mean(mae)),
            "mae_std_population": float(np.std(mae)),
            "rmse_mean": float(np.mean(rmse)),
            "rmse_std_population": float(np.std(rmse)),
            "per_seed_mae": mae.tolist(),
            "per_seed_rmse": rmse.tolist(),
        }

    manifest = {
        "experiment": {
            "name": "multi_zone_cooling_multi_seed_sweep",
            "seeds": [int(seed) for seed in seeds],
            "runs_per_seed": int(runs),
            "steps_per_run": int(steps),
            "simulator_only": True,
            "aggregation": "mean and population standard deviation across independent seeds",
        },
        "models": summary,
        "seed_results": [
            {
                "seed": item["experiment"]["seed"],
                "test_run_ids": item["experiment"]["test_run_ids"],
                "metrics_path": item["artifacts"]["metrics_json"],
            }
            for item in results
        ],
        "limitations": [
            "Seed variability is not a substitute for confidence intervals over a broader experimental design.",
            "All runs use the same synthetic simulator structure.",
            "Do not interpret results as physical hardware performance.",
        ],
    }
    path = destination / "seed_sweep_summary.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["summary_path"] = str(path)
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(path), "models": summary}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028])
    parser.add_argument("--runs", type=int, default=50)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--out", default="data/experiments/seed_sweep")
    args = parser.parse_args()
    run_seed_sweep(
        seeds=args.seeds, runs=args.runs, steps=args.steps, output_dir=args.out
    )


if __name__ == "__main__":
    main()
