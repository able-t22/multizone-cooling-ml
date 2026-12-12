# Multi-zone cooling ML simulation starter

This repository generates a synthetic 3-zone / 3-fan thermal time-series dataset,
cleans it, and trains a multi-output Ridge regression predictor for next-step
temperature changes. It is a development baseline for the State-Space + RLS + MPC
project, not a validated physical model or a safety-certified controller.

## 1. Create the Codespace

1. Create a new GitHub repository, for example `multizone-cooling-ml`.
2. Add these project files to the repository.
3. Open the repository and choose **Code -> Codespaces -> Create codespace on main**.
4. Open the terminal in VS Code.

## 2. Set up Python

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If the environment uses `python3`, replace `python` with `python3`.

## 3. Generate data

```bash
python src/generate_dataset.py --runs 60 --steps 600
```

This creates `data/raw/simulation_dataset.csv`. Each run uses a different random
seed and operating profile. Some runs include a simulated fan outage.

## 4. Clean and prepare data

```bash
python src/prepare_data.py
```

This checks required columns, converts numeric fields, removes invalid rows,
sorts each run, removes duplicate timestamps and creates next-step temperature
change targets. It does not randomly shuffle time-series rows.

## 5. Train and evaluate the baseline

```bash
python src/train_model.py
```

The script holds out entire runs for testing, reports per-zone MAE and RMSE, and
saves `models/thermal_ridge.joblib`.

## 6. Suggested next development stages

1. Plot measured and predicted temperatures on held-out runs.
2. Add multi-step recursive prediction and compare error growth over the horizon.
3. Implement multi-output RLS, initialised from the offline fit.
4. Estimate prediction uncertainty from held-out residuals and calibration data.
5. Add candidate fan probes and upper-confidence temperature checks.
6. Add selected N-1 fan-outage simulations and recovery feasibility checks.
7. Implement MPC only after the predictor is stable and validated.

## Important modelling notes

- The simulator coefficients are illustrative starting assumptions. Calibrate them
  against a physical testbed or a defensible thermal model before making engineering
  performance claims.
- A negative cross-zone fan effect is included to represent possible recirculation.
  Do not impose a universal "all fans only cool all zones" assumption.
- `Ridge` is an offline initial identification baseline. The intended adaptive
  component is online RLS; MPC is the controller, not an ML model.
- Split by `run_id`, not random rows, to avoid leakage between adjacent time steps.
- The current generated dataset is synthetic. Report results as simulation results.
\n## 7. Run the research benchmark and ablations\n\nThe development branch includes a reproducible run-wise benchmark that compares\nRidge and online RLS, removes fan-lag features for an ablation, calibrates\nprediction intervals on a separate calibration-run partition, and estimates\nexploratory fan-specific delays.\n\n```bash\npython src/run_research_evaluation.py --runs 50 --steps 500 --seed 2026\n```\n\nOutputs are written to `data/experiments/research_evaluation/`:\n- `benchmark_dataset.csv`: generated and target-aligned simulation dataset.\n- `benchmark_metrics.json`: run IDs for each split, per-zone and aggregate\n  metrics, uncertainty coverage, fan-lag ablation, fault-subset metrics,\n  delay estimates, and explicit limitations.\n\nThe script requires at least 12 independent runs. It keeps training,\ncalibration and test run IDs disjoint. The default 50-run benchmark is a\nstarting experiment, not a final statistical study; repeat across multiple\nseeds and report variability before drawing conclusions.\n\n## 8. Development components\n\nThe `development/15-stage-roadmap` branch contains the online RLS, delay\nidentification, recursive forecasting, uncertainty calibration, thermal\nheadroom/safety gate, N−1 evaluation, tachometer monitor, transactional\nupdates, finite-candidate MPC, integrated fault-aware control step and a\nStreamlit CSV replay dashboard.\n\nInstall the optional dashboard dependency and launch it with:\n\n```bash\npip install -r requirements-dashboard.txt\nstreamlit run dashboard/app.py\n```\n\nThe dashboard currently replays uploaded CSV files; it is not connected to\nlive hardware telemetry. See [the 15-stage acceptance roadmap](docs/15_stage_roadmap.md)\nfor remaining evidence and safety requirements.\nFor a repeatability check across independent seeds:\n\n```bash\npython src/run_seed_sweep.py --seeds 2026 2027 2028 --runs 50 --steps 500\n```\n\nThis writes per-seed benchmark artifacts plus `seed_sweep_summary.json` with\nmean and population standard deviation for Ridge/RLS MAE and RMSE. Use several\nseeds and inspect per-seed results rather than reporting only the aggregate.\nAfter a benchmark completes, render its Markdown report:\n\n```bash\npython src/generate_research_report.py\n```\n\nThe report includes actual recorded metrics, recursive horizon errors, calibration\ncoverage, ablation results, fault-subset metrics and the experiment's limitations.\n## 9. Closed-loop MPC simulation comparison\n\n```bash\npython src/run_closed_loop_evaluation.py --seeds 2026 2027 --training-runs 20 --training-steps 300 --simulation-steps 150 --temperature-limit 45 --horizon 4\n```\n\nThis compares a fixed 70% fan policy with the finite-candidate MPC controller\nunder normal operation and each single-fan outage. It records temperature\nviolations, maximum temperatures, fan-energy proxy, fallback usage and fault\ndetection. The 45 °C threshold is only a configurable synthetic benchmark\nassumption; it is not a recommended real-hardware limit. The predictor assumes\nthe workload is known over the planning horizon, and uncertainty margins are\nheuristic rather than a joint trajectory guarantee.\nGenerate a Markdown summary of the closed-loop results:\n\n```bash\npython src/generate_control_report.py\n```\n\nThe report compares MPC against the fixed policy by normal and single-fan-outage\nscenario, including temperature violations, energy proxy and fallback behavior.