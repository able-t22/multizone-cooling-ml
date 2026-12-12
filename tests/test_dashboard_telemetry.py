import pandas as pd

from dashboard.telemetry import (\n    coerce_telemetry_numeric, fan_control_series, telemetry_series_columns,\n)


def test_telemetry_series_columns_reports_numeric_series_and_malformed_fields():
    frame = pd.DataFrame({
        "temperature_zone_1": [30.0, 31.0],
        "temperature_zone_2": ["bad", "also-bad"],
        "fan_1_pwm": [40, 50],
        "fan_1_rpm": [1200, 1500],
        "unrelated": ["x", "y"],
    })
    assert telemetry_series_columns(frame) == {
        "zones": ["temperature_zone_1"],
        "pwm": ["fan_1_pwm"],
        "rpm": ["fan_1_rpm"],
        "invalid": ["temperature_zone_2"],
    }


def test_fan_control_series_keeps_pwm_rpm_and_timestamp_alignment():
    frame = pd.DataFrame({
        "timestamp": [0.0, 1.0],
        "fan_2_pwm": [45.0, 55.0],
        "fan_2_rpm": [900.0, 1400.0],
        "fan_1_pwm": [30.0, 30.0],
    })
    result = fan_control_series(frame, 2)
    assert list(result.columns) == ["fan_2_pwm", "fan_2_rpm"]
    assert list(result.index) == [0.0, 1.0]
    assert result.iloc[-1].to_dict() == {"fan_2_pwm": 55.0, "fan_2_rpm": 1400.0}


def test_fan_control_series_rejects_unknown_fan():
    import pytest
    with pytest.raises(ValueError, match="fan_number"):
        fan_control_series(pd.DataFrame(), 4)


def test_coerce_telemetry_numeric_converts_mixed_samples_without_mutating_source():
    frame = pd.DataFrame({
        "temperature_zone_1": ["30.5", "invalid", "31.0"],
        "fan_1_pwm": ["40", "50", "bad"],
    })
    cleaned, invalid = coerce_telemetry_numeric(
        frame, ["temperature_zone_1", "fan_1_pwm"]
    )
    assert invalid == {"temperature_zone_1": 1, "fan_1_pwm": 1}
    assert cleaned["temperature_zone_1"].iloc[0] == 30.5
    assert pd.isna(cleaned["temperature_zone_1"].iloc[1])
    assert frame["temperature_zone_1"].iloc[1] == "invalid"
