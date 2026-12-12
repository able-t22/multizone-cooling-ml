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

## 6. Recursive multi-step forecast evaluation

After training the Ridge model, evaluate how prediction error grows over longer
horizons:

```bash
python src/evaluate_horizons.py --horizons 1 5 10 20 30
```

The evaluator uses the same run-wise holdout strategy and random seed as
`train_model.py`. It recursively feeds predicted temperatures back into the
model while using recorded future fan RPM, lagged RPM, workloads and ambient
temperature as known inputs. This is a known-input forecast evaluation, not a
closed-loop controller test. It writes:

- `data/experiments/multi_step/horizon_metrics.json`
- `data/experiments/multi_step/horizon_predictions.csv`

Use `--max-starts-per-run` to limit forecast origins and reduce runtime on
resource-constrained environments.

## 7. Online RLS adaptation evaluation

After the offline Ridge model has been trained, evaluate online multi-output
recursive least squares (RLS):

```bash
python src/evaluate_rls.py
```

RLS starts from the offline Ridge coefficients and intercept. For each held-out
run, it predicts the next-step temperature changes before updating from the
observed target (prequential evaluation). Its covariance is reset at the start
of each independent run. The script compares static Ridge and adapting RLS,
including sequential learning-curve bins, and writes:

- `data/experiments/rls/rls_metrics.json`
- `data/experiments/rls/rls_predictions.csv`

The forgetting factor and initial covariance can be adjusted with
`--forgetting-factor` and `--initial-covariance`. These are tunable algorithm
parameters; compare them on validation runs before selecting final values.

## 8. Suggested next development stages

1. Plot measured and predicted temperatures on held-out runs.
2. Estimate prediction uncertainty from held-out residuals and calibration data.
3. Add candidate fan probes and upper-confidence temperature checks.
4. Add selected N-1 fan-outage simulations and recovery feasibility checks.
5. Implement MPC only after the predictor is stable and validated.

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

## 7. Run the research benchmark and ablations

The development branch includes a reproducible run-wise benchmark that compares
Ridge and online RLS, removes fan-lag features for an ablation, calibrates
prediction intervals on a separate calibration-run partition, and estimates
exploratory fan-specific delays.

```bash
python src/run_research_evaluation.py --runs 50 --steps 500 --seed 2026
```

Outputs are written to `data/experiments/research_evaluation/`:
- `benchmark_dataset.csv`: generated and target-aligned simulation dataset.
- `benchmark_metrics.json`: run IDs for each split, per-zone and aggregate
  metrics, uncertainty coverage, fan-lag ablation, fault-subset metrics,
  delay estimates, and explicit limitations.

The script requires at least 12 independent runs. It keeps training,
calibration and test run IDs disjoint. The default 50-run benchmark is a
starting experiment, not a final statistical study; repeat across multiple
seeds and report variability before drawing conclusions.

## 8. Development components

The `development/15-stage-roadmap` branch contains the online RLS, delay
identification, recursive forecasting, uncertainty calibration, thermal
headroom/safety gate, N−1 evaluation, tachometer monitor, transactional
updates, finite-candidate MPC, integrated fault-aware control step and a
Streamlit CSV replay dashboard.

Install the optional dashboard dependency and launch it with:

```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py
```

The dashboard replays uploaded telemetry CSV files and visualizes benchmark,
multi-seed and closed-loop metrics JSON; it is not connected to live hardware
telemetry. See [the 15-stage acceptance roadmap](docs/15_stage_roadmap.md)
for remaining evidence and safety requirements.
For a repeatability check across independent seeds:

```bash
python src/run_seed_sweep.py --seeds 2026 2027 2028 --runs 50 --steps 500
```

This writes per-seed benchmark artifacts plus `seed_sweep_summary.json` with
mean and population standard deviation for Ridge/RLS MAE and RMSE. Use several
seeds and inspect per-seed results rather than reporting only the aggregate.
After a benchmark completes, render its Markdown report:

```bash
python src/generate_research_report.py
```

The report includes actual recorded metrics, recursive horizon errors, calibration
coverage, ablation results, fault-subset metrics and the experiment's limitations.
## 9. Closed-loop MPC simulation comparison

```bash
python src/run_closed_loop_evaluation.py --seeds 2026 2027 --training-runs 20 --training-steps 300 --simulation-steps 150 --temperature-limit 45 --horizon 4
```

This compares a fixed 70% fan policy with the finite-candidate MPC controller
under normal operation and each single-fan outage. It records temperature
violations, maximum temperatures, fan-energy proxy, fallback usage and fault
detection. The 45 °C threshold is only a configurable synthetic benchmark
assumption; it is not a recommended real-hardware limit. The predictor assumes
the workload is known over the planning horizon, and uncertainty margins are
heuristic rather than a joint trajectory guarantee.
Generate a Markdown summary of the closed-loop results:

```bash
python src/generate_control_report.py
```

The report compares MPC against the fixed policy by normal and single-fan-outage
scenario, including temperature violations, energy proxy and fallback behavior.
The scheduled research workflow is prepared on the development branch. GitHub
only activates scheduled workflows from the default branch, so its daily schedule
will begin after this draft PR is reviewed and merged. It is not running yet.