"""Stage 1 diagnostics for reproducible run-wise Ridge benchmark artifacts.

Example:
  python src/analyze_stage1.py --input data/experiments/scheduled_research --out data/experiments/scheduled_research/stage1_analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

from run_research_evaluation import FEATURES, TARGETS, _fit_predict


def summarize_residuals(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Any]:
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape or actual.ndim != 2 or actual.shape[1] != len(TARGETS):
        raise ValueError("actual and predicted must be matching (n_samples, 3) arrays")
    if actual.shape[0] == 0 or not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("diagnostic arrays must be non-empty and finite")
    residual = actual - predicted
    per_zone: dict[str, Any] = {}
    for index, target in enumerate(TARGETS):
        values = residual[:, index]
        per_zone[target] = {
            "bias_degC_per_step": float(np.mean(values)),
            "residual_std_degC_per_step": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "mae_degC_per_step": float(mean_absolute_error(actual[:, index], predicted[:, index])),
            "rmse_degC_per_step": float(mean_squared_error(actual[:, index], predicted[:, index]) ** 0.5),
            "median_absolute_error_degC_per_step": float(np.median(np.abs(values))),
            "p95_absolute_error_degC_per_step": float(np.quantile(np.abs(values), 0.95)),
            "p99_absolute_error_degC_per_step": float(np.quantile(np.abs(values), 0.99)),
        }
    return {
        "samples": int(actual.shape[0]),
        "aggregate_mae_degC_per_step": float(mean_absolute_error(actual, predicted)),
        "aggregate_rmse_degC_per_step": float(mean_squared_error(actual, predicted) ** 0.5),
        "per_zone": per_zone,
    }


def _validate_partitions(experiment: dict[str, Any]) -> None:
    groups = [
        set(experiment.get("train_run_ids", [])),
        set(experiment.get("calibration_run_ids", [])),
        set(experiment.get("test_run_ids", [])),
    ]
    if any(not group for group in groups):
        raise ValueError("train, calibration and test run partitions must all be non-empty")
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError("run-wise train/calibration/test partitions overlap")


def _render_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Stage 1 — Model evaluation and residual diagnostics",
        "",
        "> Synthetic simulator evidence only; not physical hardware validation.",
        "",
        "## Per-seed held-out Ridge diagnostics",
        "",
        "| Seed | Test samples | Aggregate MAE | Aggregate RMSE |",
        "|---:|---:|---:|---:|",
    ]
    for item in results:
        scores = item["residual_diagnostics"]
        lines.append(
            f"| {item['seed']} | {scores['samples']} | "
            f"{scores['aggregate_mae_degC_per_step']:.6f} | "
            f"{scores['aggregate_rmse_degC_per_step']:.6f} |"
        )
    lines.extend(["", "## Per-zone residual diagnostics", ""])
    for item in results:
        lines.extend([f"### Seed {item['seed']}", "",
                      "| Zone | Bias | Residual SD | MAE | RMSE | P95 absolute error |",
                      "|---|---:|---:|---:|---:|---:|"])
        for name, values in item["residual_diagnostics"]["per_zone"].items():
            zone = name.replace("target_delta_temperature_", "").replace("_", " ")
            lines.append(
                f"| {zone} | {values['bias_degC_per_step']:.6f} | "
                f"{values['residual_std_degC_per_step']:.6f} | "
                f"{values['mae_degC_per_step']:.6f} | "
                f"{values['rmse_degC_per_step']:.6f} | "
                f"{values['p95_absolute_error_degC_per_step']:.6f} |"
            )
        lines.append("")
    if len(results) >= 2:
        maes = np.asarray([r["residual_diagnostics"]["aggregate_mae_degC_per_step"] for r in results])
        rmses = np.asarray([r["residual_diagnostics"]["aggregate_rmse_degC_per_step"] for r in results])
        lines.extend([
            "## Across-seed summary",
            "",
            f"- Mean MAE: {np.mean(maes):.6f} ± {np.std(maes):.6f} °C/step (population SD across seeds).",
            f"- Mean RMSE: {np.mean(rmses):.6f} ± {np.std(rmses):.6f} °C/step (population SD across seeds).",
            f"- {len(results)} seeds provide an initial repeatability check, not a broad confidence interval.",
            "",
        ])
    lines.extend([
        "## Interpretation checklist",
        "",
        "- Inspect signed bias to identify systematic over- or under-prediction.",
        "- Compare residual spread and tail errors across zones; aggregate scores can hide a weak zone.",
        "- Treat the 95th/99th percentile absolute errors as empirical test-set diagnostics, not guaranteed bounds.",
        "- Review parity and residual-distribution plots alongside the numeric metrics.",
        "- Compare faulted and non-faulted subsets and the fan-lag ablation before making claims about feature value.",
        "",
        "## Scope and limitations",
        "",
        "- The model predicts next-step temperature change using the recorded simulator features.",
        "- Test sets are held out by independent run IDs; calibration data are not used to fit the Ridge model.",
        "- Results depend on this synthetic simulator family and do not establish cross-device generalisation.",
        "- No real-world safety or deployment claim follows from prediction error alone.",
        "",
    ])
    return "\n".join(lines)


def analyze_seed_sweep(input_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    source = Path(input_dir)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    seed_dirs = sorted(
        (p for p in source.glob("seed_*") if p.is_dir()
         and (p / "benchmark_metrics.json").is_file()
         and (p / "benchmark_dataset.csv").is_file()),
        key=lambda p: p.name,
    )
    if not seed_dirs:
        raise FileNotFoundError(f"No seed_* benchmark directories found in {source}")

    results: list[dict[str, Any]] = []
    for seed_dir in seed_dirs:
        metrics_path = seed_dir / "benchmark_metrics.json"
        dataset_path = seed_dir / "benchmark_dataset.csv"
        if not metrics_path.exists() or not dataset_path.exists():
            raise FileNotFoundError(f"Missing benchmark metrics or dataset in {seed_dir}")
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        experiment = metrics.get("experiment", {})
        _validate_partitions(experiment)
        seed = int(experiment["seed"])
        frame = pd.read_csv(dataset_path)
        if not set(FEATURES + TARGETS + ["run_id"]).issubset(frame.columns):
            raise ValueError(f"Dataset in {seed_dir} is missing required benchmark columns")
        train_ids = experiment["train_run_ids"]
        test_ids = experiment["test_run_ids"]
        train = frame[frame.run_id.isin(train_ids)]
        test = frame[frame.run_id.isin(test_ids)]
        if set(test.run_id.unique()) != set(test_ids):
            raise ValueError(f"Test run IDs in {seed_dir} do not match its manifest")
        prediction, _ = _fit_predict("ridge", FEATURES, train, test)
        actual = test[TARGETS].to_numpy(dtype=float)
        residuals = actual - prediction
        diagnostics = summarize_residuals(actual, prediction)
        residual_frame = pd.DataFrame({"run_id": test["run_id"].to_numpy(),
                                       "timestamp": test["timestamp"].to_numpy()})
        for index, target in enumerate(TARGETS):
            zone = target.replace("target_delta_temperature_", "")
            residual_frame[f"actual_{zone}"] = actual[:, index]
            residual_frame[f"predicted_{zone}"] = prediction[:, index]
            residual_frame[f"residual_{zone}"] = residuals[:, index]
        residual_path = destination / f"seed_{seed}_residuals.csv"
        residual_frame.to_csv(residual_path, index=False)

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        for index, axis in enumerate(axes):
            axis.hist(residuals[:, index], bins=40)
            axis.axvline(0.0, linestyle="--")
            axis.set_title(f"Zone {index + 1}")
            axis.set_xlabel("Actual − predicted ΔT (°C/step)")
            axis.set_ylabel("Samples")
        fig.tight_layout()
        plot_path = destination / f"seed_{seed}_residual_histograms.png"
        fig.savefig(plot_path, dpi=150)
        plt.close(fig)
        results.append({
            "seed": seed,
            "test_run_ids": test_ids,
            "residual_diagnostics": diagnostics,
            "residual_csv": str(residual_path),
            "residual_plot": str(plot_path),
            "source_metrics": str(metrics_path),
        })

    manifest = {
        "experiment": {
            "name": "stage1_runwise_residual_diagnostics",
            "source_directory": str(source),
            "seeds": [item["seed"] for item in results],
            "simulator_only": True,
            "model": "Ridge alpha=1.0; scaler fitted on training runs only",
        },
        "seed_results": results,
        "limitations": [
            "All data are synthetic and generated from the same simulator family.",
            "Empirical tail errors are not guaranteed safety bounds.",
            f"{len(results)} seeds are an initial repeatability check, not broad statistical validation.",
        ],
    }
    json_path = destination / "stage1_diagnostics.json"
    report_path = destination / "stage1_evaluation_report.md"
    manifest["report_path"] = str(report_path)
    json_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    report_path.write_text(_render_report(results), encoding="utf-8")
    print(json.dumps({"metrics": str(json_path), "report": str(report_path),
                      "seeds": manifest["experiment"]["seeds"]}, indent=2))
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/experiments/scheduled_research")
    parser.add_argument("--out", default="data/experiments/scheduled_research/stage1_analysis")
    args = parser.parse_args()
    analyze_seed_sweep(args.input, args.out)


if __name__ == "__main__":
    main()
