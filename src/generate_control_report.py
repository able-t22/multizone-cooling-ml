"""Render a Markdown summary of closed-loop controller simulation metrics."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_control_report(metrics: dict[str, Any]) -> str:
    experiment = metrics.get("experiment", {})
    scenarios = metrics.get("scenario_summary", {})
    if not experiment or not scenarios:
        raise ValueError("metrics must contain experiment and scenario_summary")

    lines = [
        "# Closed-Loop Cooling Controller Evaluation",
        "",
        "> Simulation-only evidence. Not hardware validation or a safety certification.",
        "",
        "## Experiment configuration",
        "",
        f"- Seeds: {experiment.get('seeds', [])}",
        f"- Training runs per seed: {experiment.get('training_runs_per_seed', 'not recorded')}",
        f"- Training steps per run: {experiment.get('training_steps_per_run', 'not recorded')}",
        f"- Simulation steps: {experiment.get('simulation_steps', 'not recorded')}",
        f"- MPC horizon: {experiment.get('horizon', 'not recorded')}",
        f"- Synthetic temperature limit: {experiment.get('temperature_limit_degC', 'not recorded')} °C",
        f"- Sensor-noise standard deviation: {experiment.get('simulator_config', {}).get('sensor_noise_std', 'not recorded')} °C",
        "",
        "## Results by scenario",
        "",
        "| Scenario | Policy | Max temperature (°C) | Violation steps | Fan-energy proxy | Fallback steps | Fault detection step | Accepted RLS updates | Rejected RLS updates | Rolling residual samples |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for scenario, policies in scenarios.items():
        for policy, values in policies.items():
            detection_step = values.get("mean_fault_detection_step")
            detection_label = (
                "n/a" if detection_step is None else f"{detection_step:.2f}"
            )
            lines.append(
                f"| {scenario} | {policy} | "
                f"{values['mean_maximum_temperature_degC']:.3f} | "
                f"{values['mean_temperature_violation_steps']:.2f} | "
                f"{values['mean_fan_energy_proxy']:.3f} | "
                f"{values['mean_fallback_steps']:.2f} | "
                f"{detection_label} | "
                f"{values.get('mean_accepted_updates', 0.0):.2f} | "
                f"{values.get('mean_rejected_updates', 0.0):.2f} | "
                f"{values.get('mean_rolling_residual_samples', 0.0):.2f} |"
            )
    lines.extend(["", "## Controller change versus fixed policy", ""])
    for scenario, policies in scenarios.items():
        for policy in ("mpc", "mpc_online_rls"):
            change = policies.get(policy, {}).get("change_vs_fixed", {})
            if change:
                lines.append(
                    f"- {scenario}, {policy}: maximum temperature {change['maximum_temperature_degC']:+.3f} °C; "
                    f"violation steps {change['temperature_violation_steps']:+.2f}; "
                    f"fan-energy proxy {change['fan_energy_proxy']:+.3f}."
                )
    lines.extend(["", "## Limitations", ""])
    for limitation in metrics.get("limitations", []):
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="data/experiments/closed_loop_evaluation/closed_loop_metrics.json")
    parser.add_argument("--out", default="data/experiments/closed_loop_evaluation/closed_loop_report.md")
    args = parser.parse_args()
    metrics = json.loads(Path(args.input).read_text(encoding="utf-8"))
    report = render_control_report(metrics)
    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(report, encoding="utf-8")
    print(f"Saved report to {destination}")


if __name__ == "__main__":
    main()
