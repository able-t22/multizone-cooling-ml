"""Pure helpers for validating and selecting simulation telemetry series."""

import pandas as pd

ZONE_COLUMNS = [f"temperature_zone_{i}" for i in range(1, 4)]
FAN_PWM_COLUMNS = [f"fan_{i}_pwm" for i in range(1, 4)]
FAN_RPM_COLUMNS = [f"fan_{i}_rpm" for i in range(1, 4)]


def telemetry_series_columns(frame):
    """Return available numeric telemetry columns and any malformed columns."""
    candidates = ZONE_COLUMNS + FAN_PWM_COLUMNS + FAN_RPM_COLUMNS
    available = [column for column in candidates if column in frame.columns]
    numeric = []
    invalid = []
    for column in available:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if frame[column].notna().any() and converted.notna().sum() == 0:
            invalid.append(column)
        else:
            numeric.append(column)
    zones = [column for column in numeric if column in ZONE_COLUMNS]
    pwm = [column for column in numeric if column in FAN_PWM_COLUMNS]
    rpm = [column for column in numeric if column in FAN_RPM_COLUMNS]
    return {"zones": zones, "pwm": pwm, "rpm": rpm, "invalid": invalid}


def fan_control_series(frame, fan_number):
    """Return one fan's command and measured-speed series when available."""
    if fan_number not in (1, 2, 3):
        raise ValueError("fan_number must be 1, 2, or 3")
    columns = [f"fan_{fan_number}_pwm", f"fan_{fan_number}_rpm"]
    available = [column for column in columns if column in frame.columns]
    result = frame[available].copy()
    if "timestamp" in frame.columns:
        result.index = frame["timestamp"]
        result.index.name = "timestamp"
    return result


def coerce_telemetry_numeric(frame, columns):
    """Return a copy with selected telemetry columns numeric and invalid counts."""
    result = frame.copy()
    invalid_counts = {}
    for column in columns:
        original = result[column]
        converted = pd.to_numeric(original, errors="coerce")
        invalid_count = int((original.notna() & converted.isna()).sum())
        if invalid_count:
            invalid_counts[column] = invalid_count
        result[column] = converted
    return result, invalid_counts
