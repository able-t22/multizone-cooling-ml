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
