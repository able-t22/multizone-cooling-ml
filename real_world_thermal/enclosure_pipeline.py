"""Train grouped models from actual three-zone enclosure telemetry CSV logs.

Example:
    python -m real_world_thermal.enclosure_pipeline enclosure_telemetry.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .enclosure_telemetry import (
    AMBIENT,
    FAN_COMMANDS,
    FAN_RPMS,
    HEAT_INPUTS,
    SENSOR_FEATURE_COLUMNS,
    ZONES,
    prepare_enclosure_telemetry,
)
from .pipeline import run_grouped_benchmark

DEFAULT_SEEDS = (42, 7, 21, 84, 123)


def _feature_columns() -> list[str]:
    history = ["previous_interval_seconds", "previous_two_step_interval_seconds"]
    for column in SENSOR_FEATURE_COLUMNS:
        history.extend([
            f"previous_delta_{column}",
            f"previous_slope_{column}",
            f"previous_two_step_delta_{column}",
            f"previous_two_step_slope_{column}",
        ])
    return list(dict.fromkeys(
        SENSOR_FEATURE_COLUMNS
        + history
    ))


def _write_report(metrics: dict[str, Any], path: Path, horizon_label: str) -> None:
    persistence = metrics["persistence_baseline"]
    model = metrics["heldout_test"]
    improvement = metrics.get("heldout_mae_improvement_vs_persistence_percent")
    lines = [
        f"# Three-zone enclosure measured-data benchmark — {horizon_label}",
        "",
        f"- Selected model: {metrics['selected_model']}",
        f"- Independent runs: {metrics['independent_runs']}",
        f"- Train/test run overlap: {metrics['run_overlap']}",
        f"- Evidence: {metrics['evidence_type']}",
        "",
        "## Held-out results",
        "",
        "| Metric | Selected model | Zero-change persistence |",
        "|---|---:|---:|",
        f"| MAE | {model['mae']:.6f} °C/transition | {persistence['mae']:.6f} °C/transition |",
        f"| RMSE | {model['rmse']:.6f} °C/transition | {persistence['rmse']:.6f} °C/transition |",
        f"| R² (uniform average) | {model['r2_uniform_average']:.6f} | {persistence['r2_uniform_average']:.6f} |",
        "",
        "## Grouped cross-validation candidates",
        "",
        "| Candidate | Mean grouped-CV MAE | Standard deviation |",
        "|---|---:|---:|",
    ]
    for row in metrics["cv"]:
        lines.append(
            f"| {row['model']} | {row['cv_mae_mean']:.6f} | {row['cv_mae_std']:.6f} |"
        )
    lines += [
        "",
        f"- Selected model MAE improvement versus persistence: "
        f"{improvement:.2f}%." if improvement is not None else
        "- Relative MAE versus persistence: not available.",
        "",
        "## Interpretation limits",
        "",
        "- This benchmark uses the specified enclosure CSV schema and independent run IDs.",
        "- It is offline prediction evaluation, not autonomous control or physical safety validation.",
        "- Fan commands are treated as the command active over the interval beginning at the row timestamp.",
        "- Unit correctness depends on the calibration and command mapping recorded by the experiment owner.",
        "- Do not connect the model to MPC until independent run-wise tests, residual/uncertainty calibration, and supervised safety testing are complete.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_enclosure_pipeline(
    source_csv: Path,
    *,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Prepare and train one-step and ~60-second models from enclosure data."""
    output_dir = Path(output_dir)
    preparation_dir = output_dir / "prepared"
    frame, audit = prepare_enclosure_telemetry(
        source_csv,
        output_dir=preparation_dir,
    )
    feature_columns = _feature_columns()
    categorical_columns = [
        "test_case",
        "hardware_revision",
        "controller_policy",
        "fault_state",
    ]
    evidence = (
        "measured telemetry from the specified three-zone/three-fan enclosure; "
        "not general hardware validation or a safety certification"
    )

    target_columns = [f"target_delta_{zone}" for zone in ZONES]
    one_step = run_grouped_benchmark(
        frame,
        target_cols=target_columns,
        numeric_candidates=feature_columns,
        categorical_candidates=categorical_columns,
        dataset_name="Three-zone enclosure measured telemetry",
        output_dir=output_dir / "one_step",
        include_rls=False,
        seed=seed,
        evidence_type=evidence,
    )
    one_step["status"] = "trained_and_evaluated"
    (output_dir / "one_step" / "metrics.json").write_text(
        json.dumps(one_step, indent=2, default=str), encoding="utf-8"
    )
    _write_report(one_step, output_dir / "one_step" / "report.md", "next observation")

    horizon_targets = [f"target_delta_60s_{zone}" for zone in ZONES]
    horizon_frame = frame.dropna(subset=horizon_targets).copy()
    horizon_result: dict[str, Any]
    if horizon_frame["run_id"].nunique() < 5:
        horizon_result = {
            "status": "insufficient_runs",
            "independent_runs": int(horizon_frame["run_id"].nunique()),
            "rows": int(len(horizon_frame)),
            "reason": "At least five independent runs with valid 60-second targets are required.",
        }
    else:
        horizon_result = run_grouped_benchmark(
            horizon_frame,
            target_cols=horizon_targets,
            numeric_candidates=feature_columns,
            categorical_candidates=categorical_columns,
            dataset_name="Three-zone enclosure measured telemetry (~60-second horizon)",
            output_dir=output_dir / "horizon_60s",
            include_rls=False,
            seed=seed,
            evidence_type=evidence,
        )
        horizon_result["status"] = "trained_and_evaluated"
        (output_dir / "horizon_60s" / "metrics.json").write_text(
            json.dumps(horizon_result, indent=2, default=str), encoding="utf-8"
        )
        _write_report(
            horizon_result,
            output_dir / "horizon_60s" / "report.md",
            "approximately 60 seconds",
        )

    summary = {
        "pipeline": "three_zone_enclosure_measured_telemetry",
        "source_file": Path(source_csv).name,
        "source_sha256": audit["source_sha256"],
        "prepared_rows": int(len(frame)),
        "independent_runs": int(frame["run_id"].nunique()),
        "numeric_features": feature_columns,
        "categorical_features": [
            column for column in categorical_columns if column in frame.columns
        ],
        "model_selection_includes_zero_change_persistence": True,
        "one_step": {
            "status": one_step["status"],
            "selected_model": one_step["selected_model"],
            "heldout_test": one_step["heldout_test"],
            "persistence_baseline": one_step["persistence_baseline"],
            "heldout_mae_improvement_vs_persistence_percent": (
                one_step.get("heldout_mae_improvement_vs_persistence_percent")
            ),
            "run_overlap": one_step["run_overlap"],
        },
        "horizon_60s": {
            "status": horizon_result["status"],
            **(
                {
                    "selected_model": horizon_result["selected_model"],
                    "heldout_test": horizon_result["heldout_test"],
                    "persistence_baseline": horizon_result["persistence_baseline"],
                    "run_overlap": horizon_result["run_overlap"],
                }
                if horizon_result["status"] == "trained_and_evaluated"
                else {
                    "independent_runs": horizon_result["independent_runs"],
                    "rows": horizon_result["rows"],
                    "reason": horizon_result["reason"],
                }
            ),
        },
        "preparation_audit": audit,
        "evidence_type": evidence,
        "control_ready": False,
        "control_readiness_note": (
            "Do not connect to MPC based on this offline benchmark alone. "
            "Require multi-seed physical holdouts, uncertainty calibration, "
            "fault recovery tests and supervised safety approval."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Prepared canonical three-zone enclosure telemetry CSV")
    parser.add_argument("--output-dir", type=Path, default=Path("real_world_thermal/outputs/enclosure"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    result = run_enclosure_pipeline(
        args.csv, output_dir=args.output_dir, seed=args.seed,
    )
    print(json.dumps({
        "status": result["one_step"]["status"],
        "selected_model": result["one_step"]["selected_model"],
        "independent_runs": result["independent_runs"],
        "control_ready": result["control_ready"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
