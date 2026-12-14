from __future__ import annotations

from pathlib import Path

import pandas as pd

from real_world_thermal.enclosure_telemetry import prepare_enclosure_telemetry
from real_world_thermal.enclosure_readiness import assess_enclosure_readiness


def _make_enclosure_rows(run_count: int = 5, sample_count: int = 8):
    rows = []
    for run_index in range(run_count):
        run_id = f"run-{run_index + 1}"
        for sample in range(sample_count):
            second = sample * 10
            minute, second_in_minute = divmod(second, 60)
            row = {
                "timestamp_utc": (
                    f"2025-01-{run_index + 1:02d}T00:{minute:02d}:"
                    f"{second_in_minute:02d}Z"
                ),
                "run_id": run_id,
                "ambient_temperature_c": 24.0,
                "zone_1_temperature_c": 35.0 + sample * 0.12,
                "zone_2_temperature_c": 36.0 + sample * 0.08,
                "zone_3_temperature_c": 37.0 + sample * 0.05,
                "zone_1_heat_input_w": 80.0 + (15.0 if sample >= 3 else 0.0),
                "zone_2_heat_input_w": 90.0 + (10.0 if sample >= 4 else 0.0),
                "zone_3_heat_input_w": 100.0 + (12.0 if sample >= 5 else 0.0),
                "fan_1_command_pct": 35.0 + (5.0 if sample >= 3 else 0.0),
                "fan_2_command_pct": 40.0 + (5.0 if sample >= 4 else 0.0),
                "fan_3_command_pct": 45.0 + (5.0 if sample >= 5 else 0.0),
                "fan_1_rpm": 1000.0 + (120.0 if sample >= 3 else 0.0),
                "fan_2_rpm": 1100.0 + (120.0 if sample >= 4 else 0.0),
                "fan_3_rpm": 1200.0 + (120.0 if sample >= 5 else 0.0),
            }
            rows.append(row)
    return rows


def test_importer_rejects_naive_timestamps_instead_of_assuming_utc(tmp_path: Path):
    rows = _make_enclosure_rows(run_count=1, sample_count=5)
    rows[0]["timestamp_utc"] = "2025-01-01T00:00:00"
    source = tmp_path / "naive_timestamp.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    prepared, audit = prepare_enclosure_telemetry(
        source, output_dir=tmp_path / "prepared",
    )

    assert len(prepared) == 3
    assert audit["rows_rejected_missing_explicit_timezone"] == 1
    assert audit["rows_rejected_for_missing_or_invalid_required_values"] == 1


def test_readiness_preflight_reports_excitation_and_keeps_control_blocked(tmp_path: Path):
    source = tmp_path / "enclosure.csv"
    pd.DataFrame(_make_enclosure_rows()).to_csv(source, index=False)

    result = assess_enclosure_readiness(
        source, output_dir=tmp_path / "readiness",
    )

    assert result["independent_runs"] == 5
    assert result["eligible_for_offline_training_by_run_count"] is True
    assert result["heat_input_within_run_coverage"]["zone_1_heat_input_w"][
        "runs_within_run_variation"
    ] == 5
    assert result["fan_command_within_run_coverage"]["fan_3_command_pct"][
        "runs_within_run_variation"
    ] == 5
    assert result["control_ready"] is False
    assert result["n_minus_1_status"] == "not_validated_by_csv_preflight"
    assert (tmp_path / "readiness" / "enclosure_readiness_report.json").is_file()
    assert (tmp_path / "readiness" / "enclosure_readiness_report.md").is_file()


def test_readiness_does_not_count_between_run_differences_as_excitation(tmp_path: Path):
    rows = _make_enclosure_rows()
    for row in rows:
        row["fan_2_command_pct"] = 40.0
    source = tmp_path / "no_fan2_excitation.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    result = assess_enclosure_readiness(
        source, output_dir=tmp_path / "readiness",
    )

    assert result["fan_command_within_run_coverage"]["fan_2_command_pct"][
        "runs_within_run_variation"
    ] == 0
    assert any("fan_2_command_pct" in warning for warning in result["warnings"])
