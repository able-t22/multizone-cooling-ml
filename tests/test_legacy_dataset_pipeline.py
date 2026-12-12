import pandas as pd

from src.generate_dataset import generate_run


REQUIRED_COLUMNS = {
    "timestamp",
    "run_id",
    "temperature_zone_1",
    "temperature_zone_2",
    "temperature_zone_3",
    "fan_1_rpm",
    "fan_2_rpm",
    "fan_3_rpm",
    "fan_1_rpm_lag1",
    "fan_2_rpm_lag1",
    "fan_3_rpm_lag1",
    "workload_zone_1",
    "workload_zone_2",
    "workload_zone_3",
    "ambient_temperature",
    "fan_power",
    "fault_status",
}


def test_generator_preserves_legacy_dataset_schema():
    rows = generate_run(run_id=1, seed=123, steps=8)
    frame = pd.DataFrame(rows)

    assert REQUIRED_COLUMNS.issubset(frame.columns)
    assert len(frame) == 8
    assert frame["run_id"].eq(1).all()
    assert frame["timestamp"].is_monotonic_increasing


def test_generator_uses_new_fault_api_and_marks_failed_runs():
    rows = generate_run(run_id=0, seed=123, steps=8)
    frame = pd.DataFrame(rows)

    assert frame["fault_status"].eq(1).all()
    assert frame["failed_fan"].nunique() == 1
    assert frame["failed_fan"].iloc[0] in (0, 1, 2)
