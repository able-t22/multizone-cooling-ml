"""Validate and prepare telemetry exported by the intended 3-zone/3-fan enclosure.

The importer does not communicate with hardware. It accepts supervised CSV logs,
checks their schema/units, constructs past-only features, and creates run-local
temperature-delta targets for later model training.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .pipeline import add_future_horizon_targets

ZONES = [
    "zone_1_temperature_c",
    "zone_2_temperature_c",
    "zone_3_temperature_c",
]
HEAT_INPUTS = [
    "zone_1_heat_input_w",
    "zone_2_heat_input_w",
    "zone_3_heat_input_w",
]
FAN_COMMANDS = [
    "fan_1_command_pct",
    "fan_2_command_pct",
    "fan_3_command_pct",
]
FAN_RPMS = [
    "fan_1_rpm",
    "fan_2_rpm",
    "fan_3_rpm",
]
AMBIENT = "ambient_temperature_c"
TIMESTAMP = "timestamp_utc"
RUN_ID = "run_id"
REQUIRED_NUMERIC_COLUMNS = [AMBIENT] + ZONES + HEAT_INPUTS + FAN_COMMANDS + FAN_RPMS
SENSOR_FEATURE_COLUMNS = REQUIRED_NUMERIC_COLUMNS
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "outputs" / "enclosure"


def _history_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create only backward-looking values within one already-separated run."""
    result = frame.copy()
    result["previous_interval_seconds"] = (
        result[TIMESTAMP] - result[TIMESTAMP].shift(1)
    ).dt.total_seconds()
    result["previous_two_step_interval_seconds"] = (
        result[TIMESTAMP] - result[TIMESTAMP].shift(2)
    ).dt.total_seconds()
    dt1 = result["previous_interval_seconds"].where(
        result["previous_interval_seconds"] > 0
    )
    dt2 = result["previous_two_step_interval_seconds"].where(
        result["previous_two_step_interval_seconds"] > 0
    )
    for column in SENSOR_FEATURE_COLUMNS:
        delta1 = result[column].diff()
        delta2 = result[column].diff(2)
        result[f"previous_delta_{column}"] = delta1
        result[f"previous_slope_{column}"] = delta1 / dt1
        result[f"previous_two_step_delta_{column}"] = delta2
        result[f"previous_two_step_slope_{column}"] = delta2 / dt2
    return result


def _prepare_one_run(run: pd.DataFrame) -> pd.DataFrame:
    run = run.sort_values(TIMESTAMP).reset_index(drop=True)
    run = _history_features(run)
    for zone in ZONES:
        run[f"target_delta_{zone}"] = run[zone].shift(-1) - run[zone]
    run["target_interval_seconds"] = (
        run[TIMESTAMP].shift(-1) - run[TIMESTAMP]
    ).dt.total_seconds()
    # The shared horizon helper expects a column named timestamp.
    run["timestamp"] = run[TIMESTAMP]
    run = add_future_horizon_targets(
        run,
        ZONES,
        horizon_seconds=60.0,
        tolerance_seconds=30.0,
    )
    run = run.drop(columns=["timestamp"])
    return run.dropna(
        subset=[f"target_delta_{zone}" for zone in ZONES]
        + ["target_interval_seconds"]
    ).copy()


def prepare_enclosure_telemetry(
    source_csv: Path,
    *,
    output_dir: Path = DEFAULT_OUTPUT,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate and prepare one or more independent enclosure runs from CSV."""
    source_csv = Path(source_csv)
    if not source_csv.is_file():
        raise FileNotFoundError(f"Enclosure telemetry CSV not found: {source_csv}")
    raw = pd.read_csv(source_csv)
    raw.columns = [str(column).strip().lower() for column in raw.columns]
    if len(set(raw.columns)) != len(raw.columns):
        raise ValueError("Input CSV has duplicate column names after normalization")
    required = [TIMESTAMP] + REQUIRED_NUMERIC_COLUMNS
    missing = [column for column in required if column not in raw.columns]
    if missing:
        raise ValueError(
            "Input does not match the canonical 3-zone/3-fan schema. "
            f"Missing columns: {missing}"
        )

    raw_rows = len(raw)
    raw[RUN_ID] = (
        raw[RUN_ID].astype("string").str.strip()
        if RUN_ID in raw.columns else source_csv.stem
    )
    raw[TIMESTAMP] = pd.to_datetime(raw[TIMESTAMP], utc=True, errors="coerce")
    for column in REQUIRED_NUMERIC_COLUMNS:
        raw[column] = pd.to_numeric(raw[column], errors="coerce")

    invalid_run_ids = raw[RUN_ID].isna() | raw[RUN_ID].astype(str).str.len().eq(0)
    numeric_matrix = raw[REQUIRED_NUMERIC_COLUMNS].to_numpy(dtype=float)
    complete_numeric = np.isfinite(numeric_matrix).all(axis=1)
    valid = raw[TIMESTAMP].notna().to_numpy() & (~invalid_run_ids).to_numpy() & complete_numeric
    rejected_rows = int((~valid).sum())
    frame = raw.loc[valid].copy()
    if frame.empty:
        raise ValueError("No rows remain with valid timestamp, run ID and numeric telemetry")

    command_values = frame[FAN_COMMANDS].to_numpy(dtype=float)
    if ((command_values < 0) | (command_values > 100)).any():
        raise ValueError("Fan command values must be percentages in the inclusive range 0–100")
    if (frame[FAN_RPMS].to_numpy(dtype=float) < 0).any():
        raise ValueError("Fan RPM values must be non-negative")
    if (frame[HEAT_INPUTS].to_numpy(dtype=float) < 0).any():
        raise ValueError("Zone heat-input power values must be non-negative")

    prepared_runs: list[pd.DataFrame] = []
    run_audit: list[dict[str, Any]] = []
    for run_id, group in frame.groupby(RUN_ID, sort=True):
        group = group.sort_values(TIMESTAMP).reset_index(drop=True)
        duplicate_count = int(group[TIMESTAMP].duplicated().sum())
        if duplicate_count:
            raise ValueError(
                f"Run {run_id!r} contains {duplicate_count} duplicate timestamps"
            )
        intervals = group[TIMESTAMP].diff().dt.total_seconds().dropna()
        if not intervals.empty and (intervals <= 0).any():
            raise ValueError(f"Run {run_id!r} has a non-positive timestamp interval")
        if len(group) < 4:
            run_audit.append({
                "run_id": str(run_id),
                "status": "skipped",
                "rows": int(len(group)),
                "reason": "fewer than four valid telemetry samples",
            })
            continue
        prepared = _prepare_one_run(group)
        if prepared.empty:
            run_audit.append({
                "run_id": str(run_id),
                "status": "skipped",
                "rows": int(len(group)),
                "reason": "no adjacent valid samples remained for target generation",
            })
            continue
        prepared_runs.append(prepared)
        run_audit.append({
            "run_id": str(run_id),
            "status": "included",
            "samples": int(len(group)),
            "transitions": int(len(prepared)),
            "median_sample_interval_seconds": (
                float(intervals.median()) if not intervals.empty else None
            ),
        })
    if not prepared_runs:
        raise ValueError("No enclosure runs had enough valid samples to prepare transitions")

    processed = (
        pd.concat(prepared_runs, ignore_index=True)
        .sort_values([RUN_ID, TIMESTAMP])
        .reset_index(drop=True)
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_csv = output_dir / "enclosure_temperature_transitions.csv"
    output_audit = output_dir / "enclosure_preparation_audit.json"
    processed.to_csv(output_csv, index=False)

    digest = hashlib.sha256(source_csv.read_bytes()).hexdigest()
    audit = {
        "source_file": source_csv.name,
        "source_sha256": digest,
        "raw_rows": int(raw_rows),
        "rows_rejected_for_missing_or_invalid_required_values": rejected_rows,
        "prepared_transitions": int(len(processed)),
        "independent_runs": int(processed[RUN_ID].nunique()),
        "runs": run_audit,
        "schema": {
            "timestamp": "UTC timestamp",
            "temperature": "degrees Celsius",
            "heat_input": "watts",
            "fan_command": "percent 0–100",
            "fan_speed": "RPM",
        },
        "target_definition": (
            "next observed temperature minus current temperature within the same run"
        ),
        "history_features": (
            "v2 previous deltas/slopes and two-observation deltas/slopes; "
            "strictly past/current observations"
        ),
        "future_horizon": (
            "first observation at or after 60 seconds, accepted through 90 seconds; "
            "target columns are labels, not predictors"
        ),
        "hardware_validation": False,
        "note": (
            "This is a CSV preparation utility only. It does not validate sensor "
            "calibration, fan curves, airflow, safe thermal limits, or controller safety."
        ),
        "output_csv": str(output_csv),
    }
    output_audit.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return processed, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="CSV file using the documented enclosure schema")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    frame, audit = prepare_enclosure_telemetry(
        args.csv,
        output_dir=args.output_dir,
    )
    print(json.dumps({
        "prepared_rows": len(frame),
        "independent_runs": audit["independent_runs"],
        "source_sha256": audit["source_sha256"],
        "output_dir": str(args.output_dir),
        "hardware_validation": False,
    }, indent=2))


if __name__ == "__main__":
    main()
