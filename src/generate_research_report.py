"""Render a concise Markdown report from benchmark metrics JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_report(metrics: dict[str, Any]) -> str:
    experiment = metrics.get("experiment", {})
    models = metrics.get("models", {})
    if not experiment or not models:
        raise ValueError("metrics must contain experiment metadata and model results")

    lines = [
        "# Multi-Zone Cooling ML — Research Evaluation Report",
        "",
        "> **Scope:** synthetic simulation only. This report is not evidence of physical hardware performance or safety.",
        "",
        "## Experiment design",
        "",
        f"- Random seed: {experiment.get('seed', 'not recorded')}",
        f"- Requested independent runs: {experiment.get('runs_requested', 'not recorded')}",
        f"- Steps per run: {experiment.get('steps_per_run', 'not recorded')}",
        f"- Aligned samples: {experiment.get('rows_after_target_alignment', 'not recorded')}",
        f"- Split method: {experiment.get('split_method', 'not recorded')}",
        f"- Training run IDs: {experiment.get('train_run_ids', [])}",
        f"- Calibration run IDs: {experiment.get('calibration_run_ids', [])}",
        f"- Test run IDs: {experiment.get('test_run_ids', [])}",
        "",
        "## One-step prediction results",
        "",
        "| Model | MAE (°C/step) | RMSE (°C/step) |",
        "|---|---:|---:|",
    ]
    for name, result in models.items():
        lines.append(
            f"| {name} | {result['mae_mean_degC_per_step']:.6f} | "
            f"{result['rmse_mean_degC_per_step']:.6f} |"
        )

    lines.extend(["", "## Recursive prediction by horizon", ""])
    horizon_results = metrics.get("recursive_horizon_metrics", {})
    if horizon_results:
        lines.extend([
            "| Model | Horizon (steps) | MAE (°C) | RMSE (°C) | Coverage | Samples |",
            "|---|---:|---:|---:|---:|---:|",
        ])
        for model_name, horizons in horizon_results.items():
            for horizon, values in horizons.items():
                # Horizon dictionaries also contain scalar metadata such as
                # calibration/test origin counts and nominal coverage.
                if not isinstance(values, dict) or "mae_degC" not in values:
                    continue
                lines.append(
                    f"| {model_name} | {horizon} | {values['mae_degC']:.6f} | "
                    f"{values['rmse_degC']:.6f} | "
                    f"{values.get('uncertainty', {}).get('empirical_coverage_mean', float('nan')):.1%} | "
                    f"{values['samples']} |"
                )
    else:
        lines.append("No recursive horizon metrics were recorded.")

    lines.extend(["", "## Uncertainty calibration", ""])
    uncertainty = models.get("ridge_full", {}).get("uncertainty")
    if uncertainty:
        lines.extend([
            f"- Nominal marginal coverage: {uncertainty['nominal_coverage']:.1%}",
            f"- Empirical mean coverage: {uncertainty['empirical_coverage_mean']:.1%}",
            f"- Mean interval width: {uncertainty['mean_interval_width_degC_per_step']:.6f} °C/step",
            f"- Calibration samples: {uncertainty['calibration_samples']}",
            f"- Qualification: {uncertainty.get('note', 'See experiment methodology.')}",
        ])
    else:
        lines.append("No uncertainty calibration metrics were recorded.")

    ablations = metrics.get("ablations", {})
    if ablations:
        lines.extend(["", "## Ablation results", ""])
        lag = ablations.get("fan_lag_features", {})
        if lag:
            lines.append(
                "- Change in MAE after removing fan-lag features: "
                f"Ridge {lag.get('ridge_mae_change_without_lags', float('nan')):.6f}, "
                f"RLS {lag.get('rls_mae_change_without_lags', float('nan')):.6f} °C/step."
            )
            lines.append(f"- Interpretation: {lag.get('interpretation', 'Not recorded')}")

    faults = metrics.get("fault_condition_metrics_ridge_full", {})
    if faults:
        lines.extend(["", "## Fault-condition evaluation (Ridge full)", ""])
        for label, result in faults.items():
            lines.append(
                f"- {label}: {result['samples']} samples, "
                f"MAE {result['mae_mean_degC_per_step']:.6f}, "
                f"RMSE {result['rmse_mean_degC_per_step']:.6f} °C/step."
            )

    delays = metrics.get("fan_delay_identification", {})
    if delays:
        lines.extend([
            "",
            "## Exploratory fan-delay identification",
            "",
            f"- Estimated sample delays: {delays.get('estimated_sample_delays', [])}",
            f"- Independent training runs used: {delays.get('runs_used', 'not recorded')}",
            f"- Aggregation: {delays.get('aggregation', 'not recorded')}",
            f"- Qualification: {delays.get('interpretation', 'Exploratory only.')}",
        ])

    lines.extend(["", "## Limitations and interpretation", ""])
    for limitation in metrics.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.extend([
        "- A lower prediction error does not by itself establish a safer controller.",
        "- Results should be repeated across more independent seeds and operating conditions.",
        "- Hardware deployment requires validated plant models, sensor/actuator checks, fail-safe controls and independent engineering review.",
        "",
        "## Reproducibility artifacts",
        "",
    ])
    for name, path in metrics.get("artifacts", {}).items():
        lines.append(f"- {name}: {path}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/experiments/research_evaluation/benchmark_metrics.json")
    parser.add_argument("--out", default="data/experiments/research_evaluation/research_report.md")
    args = parser.parse_args()
    metrics = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = render_report(metrics)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(f"Saved report to {destination}")


if __name__ == "__main__":
    main()
