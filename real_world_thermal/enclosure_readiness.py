"""Preflight an intended three-zone enclosure telemetry CSV.

This report checks dataset structure, within-run input variation and sampling
coverage. It does not certify calibration, identify causal thermal coupling,
or validate physical safety/N-1 recovery.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from .enclosure_telemetry import (
    FAN_COMMANDS,
    FAN_RPMS,
    HEAT_INPUTS,
    prepare_enclosure_telemetry,
)

DEFAULT_OUTPUT = Path("real_world_thermal/outputs/enclosure_readiness")
MINIMUM_RUNS_FOR_OFFLINE_TRAINING = 5
IRREGULAR_CADENCE_RATIO_WARNING = 3.0


def _channel_coverage(
    runs: list[dict[str, Any]],
    columns: list[str],
) -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for column in columns:
        profiles = [
            run.get("quality", {}).get("channels", {}).get(column, {})
            for run in runs
        ]
        result[column] = {
            "runs_within_run_variation": sum(
                int(profile.get("within_run_change_count", 0)) > 0
                for profile in profiles
            ),
            "total_within_run_changes": sum(
                int(profile.get("within_run_change_count", 0))
                for profile in profiles
            ),
            "minimum_observed": (
                min(profile["minimum"] for profile in profiles if "minimum" in profile)
                if any("minimum" in profile for profile in profiles) else None
            ),
            "maximum_observed": (
                max(profile["maximum"] for profile in profiles if "maximum" in profile)
                if any("maximum" in profile for profile in profiles) else None
            ),
        }
    return result


def assess_enclosure_readiness(
    source_csv: Path,
    *,
    output_dir: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Run importer validation and produce an offline-data readiness report."""
    source_csv = Path(source_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _, audit = prepare_enclosure_telemetry(
        source_csv,
        output_dir=output_dir / "prepared",
    )
    included_runs = [
        run for run in audit["runs"] if run.get("status") == "included"
    ]
    independent_runs = len(included_runs)
    training_eligible = independent_runs >= MINIMUM_RUNS_FOR_OFFLINE_TRAINING

    heat_coverage = _channel_coverage(included_runs, HEAT_INPUTS)
    command_coverage = _channel_coverage(included_runs, FAN_COMMANDS)
    rpm_coverage = _channel_coverage(included_runs, FAN_RPMS)

    cadence_warnings = []
    for run in included_runs:
        intervals = run.get("quality", {}).get("sample_interval_seconds", {})
        median = intervals.get("median")
        maximum = intervals.get("maximum")
        if median and maximum and maximum / median >= IRREGULAR_CADENCE_RATIO_WARNING:
            cadence_warnings.append({
                "run_id": run["run_id"],
                "median_interval_seconds": median,
                "maximum_interval_seconds": maximum,
                "max_to_median_ratio": maximum / median,
                "interpretation": (
                    "Heuristic warning only; inspect the raw run and decide whether "
                    "the longest gap is acceptable for the experiment."
                ),
            })

    optional_columns = [
        "test_case",
        "operator",
        "hardware_revision",
        "sensor_calibration_id",
        "tachometer_calibration_id",
        "calibration_manifest_sha256",
        "fan_command_mapping_id",
        "fault_state",
        "fault_event",
    ]
    source_columns = set(
        pd.read_csv(source_csv, nrows=0).columns.astype(str).str.strip().str.lower()
    )
    present_optional = [column for column in optional_columns if column in source_columns]
    calibration_columns = [
        column for column in (
            "sensor_calibration_id",
            "tachometer_calibration_id",
            "calibration_manifest_sha256",
            "fan_command_mapping_id",
        )
        if column in source_columns
    ]

    warnings: list[str] = []
    if not training_eligible:
        warnings.append(
            f"Only {independent_runs} eligible independent runs were found; "
            f"at least {MINIMUM_RUNS_FOR_OFFLINE_TRAINING} are required by the "
            "current multi-seed training pipeline."
        )
    for label, coverage in (
        ("heat-input", heat_coverage),
        ("fan-command", command_coverage),
    ):
        unchanged = [
            channel for channel, values in coverage.items()
            if values["total_within_run_changes"] == 0
        ]
        if unchanged:
            warnings.append(
                f"No within-run variation was recorded for these {label} channels: "
                + ", ".join(unchanged)
                + ". This limits identification of their dynamic influence."
            )
    if cadence_warnings:
        warnings.append(
            "One or more runs contain a maximum sample interval at least three times "
            "their median interval. Inspect the cadence warning table."
        )
    if not calibration_columns:
        warnings.append(
            "No calibration or command-mapping provenance columns were found. "
            "The CSV values cannot be treated as calibration-verified from this report."
        )

    result = {
        "report": "three_zone_enclosure_data_readiness",
        "source_file": source_csv.name,
        "source_sha256": audit["source_sha256"],
        "prepared_transitions": audit["prepared_transitions"],
        "independent_runs": independent_runs,
        "minimum_independent_runs_for_offline_training": (
            MINIMUM_RUNS_FOR_OFFLINE_TRAINING
        ),
        "eligible_for_offline_training_by_run_count": training_eligible,
        "heat_input_within_run_coverage": heat_coverage,
        "fan_command_within_run_coverage": command_coverage,
        "fan_rpm_within_run_coverage": rpm_coverage,
        "sampling_cadence_warnings": cadence_warnings,
        "rows_rejected_missing_explicit_timezone": (
            audit["rows_rejected_missing_explicit_timezone"]
        ),
        "optional_provenance_columns_present": present_optional,
        "calibration_provenance_columns_present": calibration_columns,
        "calibration_status": (
            "metadata_columns_present_but_not_verified"
            if calibration_columns else "not_provided"
        ),
        "n_minus_1_status": "not_validated_by_csv_preflight",
        "thermal_coupling_status": (
            "not_identified; controlled isolated heat-step tests are required"
        ),
        "fan_response_status": (
            "not_identified; controlled isolated fan-command steps are required"
        ),
        "control_ready": False,
        "warnings": warnings,
        "run_audit": audit["runs"],
    }

    json_path = output_dir / "enclosure_readiness_report.json"
    markdown_path = output_dir / "enclosure_readiness_report.md"
    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "# Three-zone enclosure data-readiness report",
        "",
        f"- Source: {result['source_file']}",
        f"- SHA-256: {result['source_sha256']}",
        f"- Prepared transitions: {result['prepared_transitions']}",
        f"- Independent usable runs: {independent_runs}",
        f"- Eligible for offline model training by run count: {training_eligible}",
        "- Physical control ready: **No**",
        "",
        "## Within-run excitation coverage",
        "",
        "| Signal | Runs with variation | Total changes |",
        "|---|---:|---:|",
    ]
    for group in (heat_coverage, command_coverage, rpm_coverage):
        for channel, values in group.items():
            lines.append(
                f"| {channel} | {values['runs_within_run_variation']} | "
                f"{values['total_within_run_changes']} |"
            )
    lines += [
        "",
        "## Sampling cadence warnings",
        "",
    ]
    if cadence_warnings:
        for warning in cadence_warnings:
            lines.append(
                f"- {warning['run_id']}: maximum/median interval ratio "
                f"{warning['max_to_median_ratio']:.2f}."
            )
    else:
        lines.append("- None detected by the configured heuristic.")
    lines += [
        "",
        "## Evidence gaps",
        "",
        f"- Calibration provenance: {result['calibration_status']}.",
        f"- Thermal coupling: {result['thermal_coupling_status']}.",
        f"- Fan response: {result['fan_response_status']}.",
        f"- N−1: {result['n_minus_1_status']}.",
        "",
        "## Warnings",
        "",
    ]
    lines.extend(f"- {warning}" for warning in warnings)
    if not warnings:
        lines.append("- No data-readiness warnings were triggered by these checks.")
    lines += [
        "",
        "This is a dataset preflight, not a calibration certificate, causal system "
        "identification result, safety case, or hardware acceptance test. The "
        "three-zone controller remains disconnected from actuators.",
        "",
    ]
    markdown_path.write_text("\n".join(lines), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Three-zone/three-fan telemetry CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = assess_enclosure_readiness(args.csv, output_dir=args.output_dir)
    print(json.dumps({
        "independent_runs": result["independent_runs"],
        "eligible_for_offline_training_by_run_count": (
            result["eligible_for_offline_training_by_run_count"]
        ),
        "control_ready": result["control_ready"],
        "warnings": result["warnings"],
        "report_dir": str(args.output_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
