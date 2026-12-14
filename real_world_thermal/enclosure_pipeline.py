"""Train multi-seed grouped models from actual three-zone enclosure CSV logs.

Example:
    python -m real_world_thermal.enclosure_pipeline enclosure_telemetry.csv
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .enclosure_telemetry import (
    SENSOR_FEATURE_COLUMNS,
    ZONES,
    prepare_enclosure_telemetry,
)
from .pipeline import run_grouped_benchmark

DEFAULT_SEEDS = (42, 7, 21, 84, 123)


def _feature_columns() -> list[str]:
    """Current/past sensor, heat-input and actuator values; never future targets."""
    history = ["previous_interval_seconds", "previous_two_step_interval_seconds"]
    for column in SENSOR_FEATURE_COLUMNS:
        history.extend([
            f"previous_delta_{column}",
            f"previous_slope_{column}",
            f"previous_two_step_delta_{column}",
            f"previous_two_step_slope_{column}",
        ])
    return list(dict.fromkeys(SENSOR_FEATURE_COLUMNS + history))


def _write_seed_report(metrics: dict[str, Any], path: Path, horizon_label: str) -> None:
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
        (
            f"- Selected model MAE improvement versus persistence: {improvement:.2f}%."
            if improvement is not None
            else "- Relative MAE versus persistence: not available."
        ),
        "",
        "## Interpretation limits",
        "",
        "- This benchmark uses the specified enclosure CSV schema and independent run IDs.",
        "- It is offline prediction evaluation, not autonomous control or physical safety validation.",
        "- Fan commands are treated as the command active over the interval beginning at the row timestamp.",
        "- Unit correctness depends on the calibration and command mapping recorded by the experiment owner.",
        "- Do not connect the model to MPC until multi-seed physical holdouts, residual/uncertainty calibration, and supervised safety testing are complete.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _seed_record(seed: int, metrics: dict[str, Any]) -> dict[str, Any]:
    """Keep the results needed for paired multi-seed aggregation."""
    return {
        "seed": int(seed),
        "selected_model": metrics["selected_model"],
        "heldout_test": metrics["heldout_test"],
        "persistence_baseline": metrics["persistence_baseline"],
        "heldout_mae_improvement_vs_persistence_percent": (
            metrics.get("heldout_mae_improvement_vs_persistence_percent")
        ),
        "train_runs": metrics["train_runs"],
        "test_runs": metrics["test_runs"],
        "run_overlap": metrics["run_overlap"],
    }


def _aggregate_seed_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        raise ValueError("No completed seed evaluations to aggregate")
    fields = ("mae", "rmse", "r2_uniform_average")
    result: dict[str, Any] = {
        "evaluations": int(len(records)),
        "model_selection_counts": dict(Counter(row["selected_model"] for row in records)),
        "all_splits_run_disjoint": all(not row["run_overlap"] for row in records),
        "improvement_vs_persistence_mean_pct": (
            sum(
                row["heldout_mae_improvement_vs_persistence_percent"]
                for row in records
                if row["heldout_mae_improvement_vs_persistence_percent"] is not None
            )
            / max(
                1,
                sum(
                    row["heldout_mae_improvement_vs_persistence_percent"] is not None
                    for row in records
                ),
            )
        ),
        "evaluations_beating_persistence": sum(
            row["heldout_mae_improvement_vs_persistence_percent"] is not None
            and row["heldout_mae_improvement_vs_persistence_percent"] > 0
            for row in records
        ),
    }
    for label, key in (
        ("selected_model", "heldout_test"),
        ("persistence", "persistence_baseline"),
    ):
        result[label] = {}
        for field in fields:
            values = [float(row[key][field]) for row in records]
            mean_value = sum(values) / len(values)
            variance = (
                sum((value - mean_value) ** 2 for value in values) / (len(values) - 1)
                if len(values) > 1 else 0.0
            )
            result[label][f"{field}_mean"] = mean_value
            result[label][f"{field}_std"] = variance ** 0.5
    return result


def _write_multi_seed_report(
    records: list[dict[str, Any]],
    aggregate: dict[str, Any],
    path: Path,
    horizon_label: str,
) -> None:
    lines = [
        f"# Three-zone enclosure multi-seed benchmark — {horizon_label}",
        "",
        f"- Independent run-disjoint split seeds: {', '.join(str(row['seed']) for row in records)}.",
        f"- Evaluations: {aggregate['evaluations']}.",
        f"- All train/test splits run-disjoint: {aggregate['all_splits_run_disjoint']}.",
        f"- Model selection counts: {json.dumps(aggregate['model_selection_counts'], sort_keys=True)}.",
        "",
        "## Aggregate held-out performance",
        "",
        "| Model | MAE mean ± SD | RMSE mean ± SD | R² mean ± SD |",
        "|---|---:|---:|---:|",
        (
            "| Selected models | "
            f"{aggregate['selected_model']['mae_mean']:.6f} ± {aggregate['selected_model']['mae_std']:.6f} | "
            f"{aggregate['selected_model']['rmse_mean']:.6f} ± {aggregate['selected_model']['rmse_std']:.6f} | "
            f"{aggregate['selected_model']['r2_uniform_average_mean']:.4f} ± "
            f"{aggregate['selected_model']['r2_uniform_average_std']:.4f} |"
        ),
        (
            "| Zero-change persistence | "
            f"{aggregate['persistence']['mae_mean']:.6f} ± {aggregate['persistence']['mae_std']:.6f} | "
            f"{aggregate['persistence']['rmse_mean']:.6f} ± {aggregate['persistence']['rmse_std']:.6f} | "
            f"{aggregate['persistence']['r2_uniform_average_mean']:.4f} ± "
            f"{aggregate['persistence']['r2_uniform_average_std']:.4f} |"
        ),
        "",
        f"- Mean MAE improvement versus persistence: {aggregate['improvement_vs_persistence_mean_pct']:.2f}%.",
        f"- Splits beating persistence: {aggregate['evaluations_beating_persistence']}/{aggregate['evaluations']}.",
        "",
        "## Per-seed results",
        "",
        "| Seed | Selected candidate | Test runs | ML/persist MAE | Improvement | Run overlap |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for row in records:
        improvement = row["heldout_mae_improvement_vs_persistence_percent"]
        lines.append(
            f"| {row['seed']} | {row['selected_model']} | {len(row['test_runs'])} | "
            f"{row['heldout_test']['mae']:.6f} / {row['persistence_baseline']['mae']:.6f} | "
            f"{improvement:.2f}% | {len(row['run_overlap'])} |"
            if improvement is not None else
            f"| {row['seed']} | {row['selected_model']} | {len(row['test_runs'])} | "
            f"{row['heldout_test']['mae']:.6f} / {row['persistence_baseline']['mae']:.6f} | n/a | "
            f"{len(row['run_overlap'])} |"
        )
    lines += [
        "",
        "## Interpretation limits",
        "",
        "- Model selection is performed only within grouped cross-validation on the training runs.",
        "- Each held-out test uses complete independent run IDs; no run is split across train/test.",
        "- The persistence baseline is eligible for model selection and remains a mandatory comparison.",
        "- These scores do not demonstrate safe MPC integration, calibrated multi-step uncertainty or N−1 recovery.",
        "- Hardware calibration and controlled physical safety experiments remain separate acceptance gates.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _run_seed_group(
    frame,
    *,
    seeds: list[int],
    target_columns: list[str],
    numeric_features: list[str],
    categorical_columns: list[str],
    dataset_name: str,
    output_root: Path,
    evidence: str,
    horizon_label: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for seed in seeds:
        seed_output = output_root / f"seed_{seed}"
        metrics = run_grouped_benchmark(
            frame,
            target_cols=target_columns,
            numeric_candidates=numeric_features,
            categorical_candidates=categorical_columns,
            dataset_name=dataset_name,
            output_dir=seed_output,
            include_rls=False,
            seed=seed,
            evidence_type=evidence,
        )
        metrics["status"] = "trained_and_evaluated"
        (seed_output / "metrics.json").write_text(
            json.dumps(metrics, indent=2, default=str), encoding="utf-8"
        )
        _write_seed_report(metrics, seed_output / "report.md", horizon_label)
        records.append(_seed_record(seed, metrics))
    aggregate = _aggregate_seed_records(records)
    (output_root / "summary.json").write_text(
        json.dumps({"per_seed": records, "aggregate": aggregate}, indent=2, default=str),
        encoding="utf-8",
    )
    _write_multi_seed_report(
        records, aggregate, output_root / "report.md", horizon_label
    )
    return records, aggregate


def run_enclosure_pipeline(
    source_csv: Path,
    *,
    output_dir: Path,
    seeds: list[int] | tuple[int, ...] = DEFAULT_SEEDS,
) -> dict[str, Any]:
    """Prepare and evaluate one-step/~60s models across independent run splits."""
    seeds = [int(value) for value in seeds]
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least three distinct split seeds")
    output_dir = Path(output_dir)
    preparation_dir = output_dir / "prepared"
    frame, audit = prepare_enclosure_telemetry(
        source_csv,
        output_dir=preparation_dir,
    )
    independent_runs = int(frame["run_id"].nunique())
    if independent_runs < 5:
        raise ValueError(
            "At least five independent enclosure run_id values are required; "
            f"found {independent_runs}. Keep each physical experiment in its own run."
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
    one_step_records, one_step_aggregate = _run_seed_group(
        frame,
        seeds=seeds,
        target_columns=target_columns,
        numeric_features=feature_columns,
        categorical_columns=categorical_columns,
        dataset_name="Three-zone enclosure measured telemetry",
        output_root=output_dir / "one_step",
        evidence=evidence,
        horizon_label="next observation",
    )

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
        horizon_records, horizon_aggregate = _run_seed_group(
            horizon_frame,
            seeds=seeds,
            target_columns=horizon_targets,
            numeric_features=feature_columns,
            categorical_columns=categorical_columns,
            dataset_name="Three-zone enclosure measured telemetry (~60-second horizon)",
            output_root=output_dir / "horizon_60s",
            evidence=evidence,
            horizon_label="approximately 60 seconds",
        )
        horizon_result = {
            "status": "trained_and_evaluated",
            "independent_runs": int(horizon_frame["run_id"].nunique()),
            "rows": int(len(horizon_frame)),
            "per_seed": horizon_records,
            "aggregate": horizon_aggregate,
        }

    summary = {
        "pipeline": "three_zone_enclosure_measured_telemetry",
        "source_file": Path(source_csv).name,
        "source_sha256": audit["source_sha256"],
        "prepared_rows": int(len(frame)),
        "independent_runs": independent_runs,
        "seeds": seeds,
        "numeric_features": feature_columns,
        "categorical_features": [
            column for column in categorical_columns if column in frame.columns
        ],
        "model_selection_includes_zero_change_persistence": True,
        "one_step": {
            "status": "trained_and_evaluated",
            "per_seed": one_step_records,
            "aggregate": one_step_aggregate,
        },
        "horizon_60s": horizon_result,
        "preparation_audit": audit,
        "evidence_type": evidence,
        "control_ready": False,
        "control_readiness_note": (
            "Do not connect to MPC based on this offline benchmark alone. "
            "Require additional physical operating-condition holdouts, calibrated "
            "multi-step uncertainty, controlled fault recovery tests and supervised "
            "safety approval."
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "csv", type=Path,
        help="CSV file containing at least five independent enclosure run IDs",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("real_world_thermal/outputs/enclosure"),
    )
    parser.add_argument(
        "--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS),
    )
    args = parser.parse_args()
    result = run_enclosure_pipeline(
        args.csv, output_dir=args.output_dir, seeds=args.seeds,
    )
    print(json.dumps({
        "status": result["one_step"]["status"],
        "seeds": result["seeds"],
        "independent_runs": result["independent_runs"],
        "mean_heldout_mae": result["one_step"]["aggregate"]["selected_model"]["mae_mean"],
        "mean_persistence_mae": result["one_step"]["aggregate"]["persistence"]["mae_mean"],
        "splits_beating_persistence": (
            f"{result['one_step']['aggregate']['evaluations_beating_persistence']}/"
            f"{result['one_step']['aggregate']['evaluations']}"
        ),
        "control_ready": result["control_ready"],
        "output_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
