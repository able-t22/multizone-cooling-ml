# Multi-Zone Cooling ML — 15-stage roadmap

This roadmap is the acceptance plan for a simulation- and graph-focused research prototype. A stage is complete only when its implementation, tests, reproducible evidence, and limitations are documented. Synthetic simulation results must never be described as hardware validation. Real-hardware integration, hardware-in-the-loop testing and sensor/actuator commissioning are explicitly out of scope for the current project goal.

| Stage | Workstream | Minimum completion evidence |
|---:|---|---|
| 1 | Baseline/model evaluation | Run-wise holdout metrics, residual plots, saved evaluation manifest |
| 2 | Thermal simulator refinement | Configurable zones/fans, heat loads, ambient conditions, coupling and faults; invariant tests |
| 3 | Multi-output online RLS | NumPy implementation, numerical-stability tests, batch/offline comparison |
| 4 | Fan-specific delays | Identified per-fan response delays and delayed-input tests |
| 5 | Multi-step prediction | Recursive or state-space horizon predictions with horizon-wise metrics |
| 6 | Prediction uncertainty | Calibrated residual/variance estimates and coverage evaluation |
| 7 | Thermal headroom | Explicit limits, uncertainty margin and per-zone headroom tests |
| 8 | Safety-gated fan probing | Candidate probes rejected when predicted upper bounds violate safety constraints |
| 9 | N−1 validation | Each single-fan outage evaluated for safety and recovery feasibility |
| 10 | Tachometer monitoring | Command/RPM mismatch detection, debounce and fault-state tests |
| 11 | Transactional RLS | Candidate update, validation, commit/rollback and state-integrity tests |
| 12 | Model Predictive Control | Constrained optimization, fallback controller and feasibility tests |
| 13 | System integration | End-to-end simulator → estimator → safety gate → controller loop |
| 14 | Interactive simulation/research dashboard | Upload and replay simulator CSVs; inspect temperatures, predictions, fan telemetry, faults, controller decisions, benchmark metrics and final multi-seed comparisons with graphs |
| 15 | Final evaluation/ablations | Reproducible comparisons, ablations, limitations and final report |

## Research and safety rules

- Keep the offline Ridge baseline available as a comparison model.
- Split evaluation data by independent run, never by randomly shuffled time rows.
- Fit preprocessing and calibration only on training/calibration partitions.
- Record random seeds, simulator configuration, dataset version and code revision.
- Do not silently discard failed runs or difficult operating conditions.
- Treat safety limits as explicit configuration inputs; do not invent universal
  temperature limits for real hardware.
- The simulator is a development plant, not proof of physical safety or performance.
- Any real-hardware deployment requires independent engineering review, validated
  sensors/actuators, fail-safe controls and hardware-in-the-loop testing.

## Completion policy

For every stage, retain:
1. implementation and unit/integration tests;
2. a command or script that reproduces the experiment;
3. machine-readable metrics and configuration/manifest;
4. plots where they improve interpretation;
5. a short interpretation covering failure cases and limitations.


## Development branch implementation inventory

The following reusable components have been added with focused unit tests. Their
presence is implementation progress, not automatic completion of the corresponding
roadmap stage; the experiment evidence in the acceptance table is still required.

- `src/online_rls.py`: NumPy multi-output RLS with state snapshots.
- `src/fan_delays.py`: per-input integer delay alignment and coordinate-search identification.
- `src/multi_step.py`: recursive rollout of a one-step predictor.
- `src/uncertainty.py`: split-conformal absolute-residual interval calibration.
- `src/thermal_safety.py`: uncertainty-aware headroom and candidate probe rejection.
- `src/fault_tolerance.py`: per-fan N−1 trajectory headroom summaries.
- `src/tachometer.py`: debounced command/RPM fault detection; recovery requires
  consecutive commanded-and-healthy RPM responses. An uncommanded fan is not
  treated as evidence of recovery.
- `src/transactional_rls.py`: candidate-copy RLS update with validator-gated commit; numerical candidate failures are rejected without mutating the live estimator.
- `src/adaptive_thermal_model.py`: online thermal predictor that accepts RLS updates only when a separate run-wise validation set passes its fixed error-degradation gate.
- `src/mpc.py`: finite-candidate constrained MPC with a separately checked fallback.
- `src/control_loop.py`: tachometer fault isolation combined with the MPC selector.
- `dashboard/app.py`: Streamlit simulation/research dashboard for CSV telemetry replay and JSON result inspection, including closed-loop policy comparisons, online-adaptation metrics, final multi-seed summaries and plots. It is intentionally not a live hardware telemetry adapter. Install optional UI dependencies from `requirements-dashboard.txt`.

Before claiming stage completion, connect these utilities to the project's actual
versioned experiment pipeline, run reproducible multi-seed evaluations and ablations,
and publish metrics/manifests. The current GitHub Actions workflow checks unit tests
on Python 3.12, 3.13 and 3.14; CI success alone is not research validation.


## Reproducible benchmark entry points

- `python src/run_research_evaluation.py --runs 50 --steps 500 --seed 2026`
  creates a run-wise train/calibration/test benchmark, Ridge/RLS comparison,
  fan-lag ablation, residual interval calibration, fault-subset metrics and
  exploratory fan-delay estimates.
- `python src/run_seed_sweep.py --seeds 2026 2027 2028 --runs 50 --steps 500`
  repeats the benchmark and aggregates mean and population standard deviation.
- `python src/run_online_adaptation.py --runs 30 --training-steps 300 --test-steps 300 --seed 2026`
  trains on independent nominal runs, then compares frozen Ridge, frozen RLS
  and predict-before-update streaming RLS on a separate run with a synthetic
  reduction in fan-cooling effectiveness. It reports pre-/post-shift metrics
  and a per-step trace; it is not evidence of real hardware adaptation.
- The tests verify disjoint run partitions and output manifests on small
  deterministic smoke-test configurations.

These are baseline reproducibility tools. Stage 15 still requires a broader
multi-seed study, uncertainty and horizon-wise calibration analysis, controller
closed-loop evaluation, plots, comparison against all relevant ablations, and
a final interpretation of failures and limitations.


The benchmark aligns each row's workload feature to the workload applied
during the next temperature transition, then predicts that transition's
temperature delta. The same alignment is used by the closed-loop training
pipeline and the online drift experiment. Drift-phase metrics label the target
transition: the first transition affected by the changed plant is counted as
post-shift, even though its starting observation is from the preceding step. The benchmark also records recursive
temperature-prediction errors at 1-, 3-, 5- and 10-step horizons for both Ridge
and RLS. Future fan RPM,
workload and ambient inputs are taken from the held-out recorded run while
predicted temperatures are fed back recursively; this is a conditional
forecast evaluation, not autonomous closed-loop control. Diagnostic parity
and residual-distribution plots are saved with each benchmark run.

Generate a Markdown report from the saved metrics with:

```bash
python src/generate_research_report.py
```

The report generator formats recorded results only; it does not invent missing
metrics or turn simulation findings into hardware claims.


## Safety-gated fan probing evaluation

`python src/run_probe_safety_evaluation.py --seeds 2026 2027 2028 --training-runs 50 --training-steps 500 --simulation-steps 150 --horizon 4 --temperature-limit 40 --engineering-margin 1 --sensor-noise-std 0.12`

This evaluates a baseline fan command and one-fan-at-a-time positive PWM
perturbations. The gate sees only learned-model upper trajectories, a residual
uncertainty margin, an engineering margin, and tachometer-confirmed faults.
Fault labels stored inside the simulator are not supplied to the gate. Once a
fan is tachometer-confirmed as failed, every candidate (including the baseline)
sets its PWM to zero for that fan; the no-safe-candidate hold path also zeros
latched-fault fans. Fault recovery requires consecutive commanded-and-healthy
RPM evidence, so a fan left uncommanded does not silently clear its fault. A
deep-copied simulator is used only after selection to score the selected
candidate's counterfactual trajectory offline; it is not available to the
decision logic. The experiment records rejected candidates, selected probes,
unsafe probes accepted under the counterfactual simulator, temperature
violations, and energy proxy. The no-safe-candidate behavior holds the previous
command and is not a validated hardware-safe fallback.

Generate a report with:

```bash
python src/generate_probe_safety_report.py
```

## Closed-loop evaluation entry point

`python src/run_closed_loop_evaluation.py --seeds 2026 2027 --training-runs 20 --training-steps 300 --simulation-steps 150 --temperature-limit 45 --horizon 4 --sensor-noise-std 0.12`

This runs three paired controller policies in normal operation and each
single-fan outage: fixed 70% fan control, frozen-Ridge MPC, and MPC using a
transactionally updated online-RLS predictor. All policies use matching
simulation seeds and workloads. The model-training, uncertainty-calibration,
and online-update acceptance partitions are separated by independent run IDs.
Each online transition is used only after its next observation arrives, and an
update is committed only if validation MAE on the separate online-validation
partition remains within 2% of its pre-update baseline (plus a small absolute
tolerance). The experiment records accepted/rejected updates, temperature
violations, maximum temperatures, fan-energy proxy, fallback usage, and
tachometer fault-detection timing.

The temperature limit is an explicit synthetic experiment setting, not a real
equipment limit. Both closed-loop and probe experiments default to a sensor-noise
standard deviation of 0.12 °C, matching the simulator's training-data default.
The MPC rollout starts from the latest sensor measurement rather than reading
the simulator's hidden internal temperature state. If tachometer filtering
removes every MPC candidate, the controller evaluates its separate fallback
instead of relabeling that fallback as an ordinary candidate; fallback usage is
therefore reported accurately. The current workload is held
constant over the MPC horizon.
Online RLS updates the point predictor; after a 20-residual warm-up, the
uncertainty margin is updated using a rolling window of causal one-step RLS
residuals. This is not a calibrated multi-step trajectory confidence bound.
The fixed validation gate is repeatedly reused and may itself be overfit. None of these mechanisms constitutes hardware safety evidence.

The Stage 15 five-seed evaluation now exercises this pipeline across normal operation and each single-fan outage. See `reports/stage15_final_evaluation_interpretation.md` for the recorded simulation results and trade-off interpretation.


A report renderer is available for the closed-loop comparison:

```bash
python src/generate_control_report.py
```

It presents measured simulation outcomes and both frozen-MPC and online-RLS-MPC
deltas versus fixed control, including online update acceptance counts, without
asserting that either controller is safer unless the recorded violation metrics
support that conclusion.


## Project scope clarification (simulation-first)

The target deliverable is a reproducible software research prototype with a
thermal simulator, ML estimators, fault scenarios, safety-aware control
experiments, a dashboard, and publication-quality graphs. A real hardware
telemetry adapter, physical fan integration, hardware-in-the-loop tests, and
sensor calibration are not required for this project scope. Hardware-related
limitations remain documented so simulation findings are not misrepresented.

Stage 14 is implemented for this scope as a Streamlit dashboard that replays
generated CSV telemetry and visualizes uploaded experiment JSON. The telemetry
view supports selectable multi-zone temperature traces and per-fan command /
response charts (PWM and RPM separated to preserve their units), with entirely
non-numeric series reported and skipped and isolated invalid samples counted
and converted to missing values. The research view includes model accuracy,
fan-lag ablation, closed-loop policy comparison, and across-seed population
standard-deviation visualisations. Focused unit tests cover telemetry
selection/validation and Stage 15 chart transformations; a headless Streamlit
startup test covers application launch.

## Final acceptance and validation record

The simulation-first software scope defined in this roadmap has completed its
implementation, documentation and automated validation. The latest pull-request
validation ran against PR head `a8937b8ef7ad63caf62bd07fd42df1dfc6307b0e`:

- Stage 1 Diagnostics Validation: run `48994529048` — **success**.
- Stage 15 Final Evaluation and Ablations: run `48994529054` — **success**.
- Stage 15 passed source/dashboard compilation, dashboard dependency checks,
  the complete pytest suite, the smoke evaluation, the full five-seed evaluation,
  output verification and artifact upload.

The uploaded Stage 15 artifact was independently audited (artifact
`16625845009`, 28 files, approximately 14 MB). It contains the aggregate
metrics JSON, Markdown report, experiment manifest, and per-seed benchmark
datasets, metrics, closed-loop metrics and diagnostic plots for seeds 2026–2030.
Each seed contains 24,950 benchmark data rows; all ten PNG diagnostic plots
were verified as readable images. Aggregate summaries report five observations
per metric and do not include experiment metadata as performance metrics.
The metrics, manifest and report consistently record the checked-out workflow
revision `253d8ef635bd40b699539dd9ef300454752ca832` (the GitHub pull-request
merge ref used by that workflow).

The README provides setup, evaluation and dashboard instructions, and
`docs/demo_guide.md` provides the demonstration sequence and research handoff
checklist. The final interpretation is in
`reports/stage15_final_evaluation_interpretation.md`.

This acceptance applies only to the documented software/research prototype
and synthetic simulator scope. It does not establish physical cooling
performance, measured electrical power, real-world generalisation, or hardware
safety. Physical hardware, HIL, sensor calibration and actuator commissioning
remain out of scope. PR #16 remains open and draft against
`development/15-stage-roadmap`; it has not been merged into `main`.
