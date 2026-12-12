
"""Build a versioned dataset from all scenario experiment CSVs."""

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


SCENARIO_DIR = Path("data/experiments/scenarios")
OUTPUT_DIR = Path("data/processed/experiment_versions")


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    version = args.version.strip()

    if not version or any(
        c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-"
        for c in version
    ):
        raise ValueError("Invalid version name.")

    output_dir = OUTPUT_DIR / version

    if output_dir.exists():
        raise FileExistsError(
            f"Version already exists: {output_dir}. "
            "Choose a new version."
        )

    scenario_files = sorted(
        SCENARIO_DIR.glob("*.csv")
    )

    if not scenario_files:
        raise FileNotFoundError("No scenario CSV files found.")

    frames = []
    source_metadata = []
    expected_columns = None

    for path in scenario_files:
        print(f"Validating {path.name}...")

        df = pd.read_csv(path)

        if df.empty:
            raise ValueError(f"Empty dataset: {path}")

        if df.isna().any().any():
            raise ValueError(f"Missing values found in {path}")

        numeric_df = df.select_dtypes(include="number")

        if not np.isfinite(numeric_df.to_numpy()).all():
            raise ValueError(f"Non-finite numerical values in {path}")

        if expected_columns is None:
            expected_columns = list(df.columns)
        elif list(df.columns) != expected_columns:
            raise ValueError(
                f"Column mismatch detected in {path}"
            )

        frames.append(df)

        source_metadata.append({
            "file": path.name,
            "rows": len(df),
            "columns": len(df.columns),
            "sha256": sha256_file(path),
        })

    combined = pd.concat(frames, ignore_index=True)

    output_dir.mkdir(parents=True, exist_ok=False)

    dataset_path = output_dir / "combined_dataset.csv"
    combined.to_csv(dataset_path, index=False)

    manifest = {
        "version": version,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "number_of_scenarios": len(source_metadata),
        "total_rows": len(combined),
        "total_columns": len(combined.columns),
        "columns": list(combined.columns),
        "sources": source_metadata,
        "combined_dataset_sha256": sha256_file(dataset_path),
    }

    with open(output_dir / "manifest.json", "w", encoding="utf-8") as file:
        json.dump(manifest, file, indent=4)

    print("\nDataset version created successfully.")
    print(f"Version: {version}")
    print(f"Scenarios: {len(source_metadata)}")
    print(f"Total rows: {len(combined)}")
    print(f"Total columns: {len(combined.columns)}")
    print(f"Dataset: {dataset_path}")
    print(f"Manifest: {output_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
