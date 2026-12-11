"""Generate independent simulated experimental runs and save a CSV."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from thermal_sim import ThermalSimulator

def generate_run(run_id, seed, steps=600):
    sim = ThermalSimulator(seed=seed)
    # A subset of runs includes one fan outage, for fault-aware evaluation.
    if run_id % 5 == 0:
        sim.fault_fan = int(np.random.default_rng(seed + 900).integers(0, 3))
        sim.fault_status = 1

    rows = []
    rng = np.random.default_rng(seed + 100)
    pwm = rng.uniform(35, 65, size=3)
    heat = rng.uniform(0.25, 0.8, size=3)

    for k in range(steps):
        # Change one or more fan commands occasionally to provide excitation.
        if k % 25 == 0:
            pwm = np.clip(pwm + rng.uniform(-12, 12, size=3), 20, 95)
        # Workloads change more slowly than fan commands.
        if k % 70 == 0:
            heat = rng.uniform(0.2, 1.2, size=3)
        row = sim.step(pwm, heat)
        row["run_id"] = run_id
        rows.append(row)
    return rows

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=60)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--out", default="data/raw/simulation_dataset.csv")
    args = parser.parse_args()

    all_rows = []
    for run_id in range(args.runs):
        all_rows.extend(generate_run(run_id, seed=1000 + run_id, steps=args.steps))
    df = pd.DataFrame(all_rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Saved {len(df):,} rows from {args.runs} independent runs to {args.out}")
    print(df.head())

if __name__ == "__main__":
    main()
