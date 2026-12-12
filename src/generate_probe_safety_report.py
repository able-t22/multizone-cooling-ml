"""Generate a factual Markdown report from fan-probe safety metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_probe_report(metrics: dict[str, Any]) -> str:
    experiment = metrics.get("experiment", {})
    scenarios = metrics.get("scenario_summary", {})
    if experiment.get("name") != "uncertainty_aware_single_fan_probe_safety" or not scenarios:
        raise ValueError("metrics are not a recognized probe-safety evaluation")

    lines = [
        "# Uncertainty-Aware Fan Probe Safety Evaluation",
        "",
        "> Synthetic simulation only. Not hardware safety validation.",
        "",
        "## Configuration",
        "",
        f"- Seeds: {experiment.get('seeds', [])}",
        f"- Training runs per seed: {experiment.get('training_runs_per_seed', 'n/a')}",
        f"- Training steps per run: {experiment.get('training_steps_per_run', 'n/a')}",
        f"- Simulation steps: {experiment.get('simulation_steps', 'n/a')}",
        f"- Probe horizon: {experiment.get('horizon', 'n/a')}",
        f"- Synthetic temperature limit: {experiment.get('temperature_limit_degC', 'n/a')} °C",
        f"- Engineering margin: {experiment.get('engineering_margin_degC', 'n/a')} °C",
        f"- Sensor-noise standard deviation: {experiment.get('simulator_config', {}).get('sensor_noise_std', 'n/a')} °C",
        "",
        "## Results by scenario",
        "",
        "| Scenario | Selected probes | Rejected candidates | Faulted probes skipped | Unsafe accepted probes | Unsafe accepted rate | Fault detection step | Violation steps | Max temperature (°C) | Fan-energy proxy |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario, values in scenarios.items():
        detection_step = values.get("mean_fault_detection_step")
        detection_label = (
            "n/a" if detection_step is None else f"{detection_step:.2f}"
        )
        lines.append(
            f"| {scenario} | {values['mean_selected_probes']:.2f} | "
            f"{values['mean_rejected_candidate_count']:.2f} | "
            f"{values['mean_faulted_probe_candidates_skipped']:.2f} | "
            f"{values['mean_unsafe_accepted_probes']:.2f} | "
            f"{values['unsafe_accepted_probe_rate']:.3f} | "
            f"{detection_label} | "
            f"{values['mean_temperature_violation_steps']:.2f} | "
            f"{values['mean_maximum_temperature_degC']:.3f} | "
            f"{values['mean_fan_energy_proxy']:.3f} |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in metrics.get("limitations", []))
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="data/experiments/probe_safety/probe_safety_metrics.json",
    )
    parser.add_argument(
        "--out",
        default="data/experiments/probe_safety/probe_safety_report.md",
    )
    args = parser.parse_args()
    metrics = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = render_probe_report(metrics)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(f"Saved probe safety report to {destination}")


if __name__ == "__main__":
    main()
