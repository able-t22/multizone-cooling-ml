"""Validate, clean and create next-step prediction targets."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
HEAT = [f"workload_zone_{i}" for i in range(1, 4)]
REQUIRED = ["timestamp", "run_id", *TEMP, *RPM, *HEAT,
            "ambient_temperature", "fan_power", "fault_status"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/raw/simulation_dataset.csv")
    parser.add_argument("--out", default="data/processed/clean_dataset.csv")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    missing = sorted(set(REQUIRED) - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # Convert relevant fields to numeric and mark invalid values as missing.
    numeric = [c for c in df.columns if c != "run_id"]
    for col in numeric:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna(subset=REQUIRED).copy()
    df = df.sort_values(["run_id", "timestamp"]).reset_index(drop=True)

    # Physical sanity filters. These are simulation-specific screening limits,
    # not universal operating limits for real equipment.
    df = df[df[TEMP].apply(lambda s: s.between(-10, 120)).all(axis=1)]
    df = df[df[RPM].apply(lambda s: s.between(0, 4000)).all(axis=1)]
    df = df[df[HEAT].apply(lambda s: s.between(0, 2)).all(axis=1)]

    # Remove duplicate timestamps within an experimental run.
    df = df.drop_duplicates(subset=["run_id", "timestamp"], keep="last")

    # Predict next-step temperature change. Never shift across run boundaries.
    for col in TEMP:
        df[f"next_{col}"] = df.groupby("run_id")[col].shift(-1)
        df[f"target_delta_{col}"] = df[f"next_{col}"] - df[col]
    df = df.dropna(subset=[f"target_delta_{c}" for c in TEMP])

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Clean dataset: {len(df):,} rows")
    print(f"Runs: {df.run_id.nunique()}")
    print(f"Saved to {args.out}")

if __name__ == "__main__":
    main()
