
"""Preprocess versioned thermal experiments and construct next-step targets."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "data/processed/experiment_versions/1.0.0/combined_dataset.csv"
)

OUTPUT_DIR = Path(
    "data/processed/experiment_versions/1.0.0"
)

TARGET_COLUMNS = [
    "true_temperature_zone_1",
    "true_temperature_zone_2",
    "true_temperature_zone_3",
]

MEASURED_TEMPERATURE_COLUMNS = [
    "temperature_zone_1",
    "temperature_zone_2",
    "temperature_zone_3",
]

FAULT_MODES = [
    "none",
    "stall",
    "coastdown",
    "degradation",
]


def validate_dataset(df):
    required = [
        "scenario_name",
        "run_id",
        "step",
        "time",
        "ambient_temperature",
        *TARGET_COLUMNS,
        *MEASURED_TEMPERATURE_COLUMNS,
    ]

    for zone in range(1, 4):
        required.append(f"workload_zone_{zone}")

    for fan in range(1, 4):
        required.extend([
            f"fan_{fan}_pwm",
            f"measured_fan_{fan}_rpm",
            f"fan_{fan}_fault",
        ])

    missing_columns = set(required) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("Input dataset is empty.")

    if df[required].isna().any().any():
        raise ValueError("Missing values found in required columns.")

    numeric_columns = df[required].select_dtypes(
        include="number"
    )

    if not np.isfinite(numeric_columns.to_numpy()).all():
        raise ValueError("Non-finite numerical values found.")

    for fan in range(1, 4):
        column = f"fan_{fan}_fault"
        invalid = set(df[column].unique()) - set(FAULT_MODES)

        if invalid:
            raise ValueError(
                f"Unexpected fault modes in {column}: {invalid}"
            )


def validate_continuity(df):
    groups = df.groupby(
        ["scenario_name", "run_id"],
        sort=False,
    )

    for (scenario, run_id), group in groups:
        group = group.sort_values("step")

        steps = group["step"].to_numpy()
        times = group["time"].to_numpy()

        if len(steps) < 2:
            raise ValueError(
                f"Insufficient observations in {scenario}/{run_id}"
            )

        if not np.all(np.diff(steps) == 1):
            raise ValueError(
                f"Step discontinuity in {scenario}/{run_id}"
            )

        time_differences = np.diff(times)

        if np.any(time_differences <= 0):
            raise ValueError(
                f"Non-increasing time values in {scenario}/{run_id}"
            )

        if not np.allclose(
            time_differences,
            time_differences[0],
        ):
            raise ValueError(
                f"Inconsistent time intervals in {scenario}/{run_id}"
            )


def construct_features(df):
    result = df.copy()

    # Encode fan fault states using fixed binary columns.
    for fan in range(1, 4):
        fault_column = f"fan_{fan}_fault"

        for mode in FAULT_MODES:
            result[f"fan_{fan}_fault_{mode}"] = (
                result[fault_column] == mode
            ).astype("int8")

    # Create next-step targets independently within each run.
    grouped = result.groupby(
        ["scenario_name", "run_id"],
        sort=False,
    )

    for zone, target in enumerate(TARGET_COLUMNS, start=1):
        result[f"target_temperature_zone_{zone}"] = (
            grouped[target].shift(-1)
        )

    # True temperatures are targets only, never input features.
    result = result.drop(columns=TARGET_COLUMNS)

    # Original categorical fault columns are replaced by binary flags.
    result = result.drop(
        columns=[f"fan_{fan}_fault" for fan in range(1, 4)]
    )

    # Drop the final observation of each run because t+1 is unavailable.
    result = result.dropna().reset_index(drop=True)

    return result


def main():
    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    print("Loading dataset...")
    df = pd.read_csv(INPUT_PATH)

    print("Input shape:", df.shape)

    validate_dataset(df)
    print("Input validation: PASS")

    validate_continuity(df)
    print("Temporal continuity: PASS")

    prepared = construct_features(df)

    if prepared.isna().any().any():
        raise ValueError("Missing values found after preprocessing.")

    numeric = prepared.select_dtypes(include="number")

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Non-finite values in prepared dataset.")

    feature_columns = [
        column
        for column in prepared.columns
        if column not in [
            "scenario_name",
            "run_id",
            "step",
            "time",
            "target_temperature_zone_1",
            "target_temperature_zone_2",
            "target_temperature_zone_3",
        ]
    ]

    target_columns = [
        "target_temperature_zone_1",
        "target_temperature_zone_2",
        "target_temperature_zone_3",
    ]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_path = OUTPUT_DIR / "prepared_dataset.csv"
    prepared.to_csv(output_path, index=False)

    manifest = {
        "source": str(INPUT_PATH),
        "output": str(output_path),
        "input_rows": len(df),
        "output_rows": len(prepared),
        "number_of_scenarios": int(
            prepared["scenario_name"].nunique()
        ),
        "number_of_runs": int(
            prepared[["scenario_name", "run_id"]]
            .drop_duplicates()
            .shape[0]
        ),
        "feature_count": len(feature_columns),
        "target_count": len(target_columns),
        "feature_columns": feature_columns,
        "target_columns": target_columns,
        "missing_values": int(
            prepared.isna().sum().sum()
        ),
        "target_definition": (
            "True zone temperatures at the next time step (t+1)"
        ),
    }

    manifest_path = OUTPUT_DIR / "preprocessing_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nPreprocessing completed successfully.")
    print("Input rows:", len(df))
    print("Output rows:", len(prepared))
    print("Scenarios:", manifest["number_of_scenarios"])
    print("Runs:", manifest["number_of_runs"])
    print("Features:", len(feature_columns))
    print("Targets:", len(target_columns))
    print("Missing values:", manifest["missing_values"])
    print("Dataset:", output_path)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    main()
