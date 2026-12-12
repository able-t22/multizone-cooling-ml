# Demonstration and research handoff guide

## Recommended 7–10 minute demonstration

### 1. State the problem and scope (1 minute)

Explain that the prototype studies multi-zone temperature prediction and fan-control decisions in a synthetic 3-zone/3-fan thermal simulator. Emphasise that the deliverable is simulation-first software research, not a hardware controller.

### 2. Explain the system architecture (1–2 minutes)

Walk through the pipeline:

1. Simulator generates zone temperatures, workload, ambient conditions, fan commands/responses and synthetic faults.
2. Ridge provides an offline baseline; multi-output RLS supports online parameter updates.
3. Prediction horizons and residual-based uncertainty estimates inform thermal headroom checks.
4. Tachometer monitoring identifies simulated fan-response faults.
5. The control path evaluates constrained MPC candidates and a separate fallback.
6. Evaluation scripts compare policies across normal operation and individual fan outages.

Use the source modules listed in the roadmap when showing implementation details.

### 3. Show the dashboard (2–3 minutes)

Launch it from the repository root:

```bash
streamlit run dashboard/app.py
```

In **Telemetry replay**:
- Upload a CSV from one of the generated benchmark or simulation runs.
- Select zone traces to compare.
- Select a fan and inspect commanded PWM and measured RPM in separate charts.
- Show prediction columns, fault rows and controller decisions when present.

In **Research results**:
- Upload `final_evaluation_metrics.json` from `data/experiments/stage15_final/`.
- Compare Ridge and RLS MAE/RMSE.
- Show the fan-lag ablation and explain the sign convention: a negative change means removing fan-lag features reduced MAE.
- Switch the closed-loop graph between mean and population standard deviation.
- Compare fixed control, frozen MPC and online-RLS MPC across normal and single-fan-outage scenarios.
- Open the limitations list rather than presenting synthetic results as physical proof.

### 4. Present the final evaluation (2 minutes)

The documented study uses five seeds (2026–2030), 50 model-training runs × 500 steps per seed, and 150 closed-loop simulation steps per seed. The artifact includes per-seed benchmark metrics, datasets, closed-loop metrics, diagnostic plots, aggregate metrics, a report and a manifest.

Key interpretation:
- Ridge and RLS have nearly identical mean one-step prediction accuracy in the current simulator.
- The current fan-lag features do not show a useful accuracy improvement in the recorded ablation.
- MPC reduces the simulated fan-energy proxy relative to fixed control in tested cases, but typically permits higher maximum temperatures.
- Online-RLS MPC does not consistently beat frozen MPC.
- The tested runs recorded no violations under the configured synthetic temperature limit; this does not establish hardware safety.

### 5. Close with limitations and next research questions (1 minute)

Be explicit:
- The model is trained and evaluated within one synthetic simulator family.
- The energy value is a proxy, not electrical power.
- MPC assumes constant workload over its planning horizon and uses heuristic uncertainty margins.
- There is no hardware-in-the-loop, measured airflow, real fan, calibrated sensor or actuator validation.

Possible next research directions, clearly outside the validated claims of this version, include testing on a different simulator family, workload forecasts that vary across the MPC horizon, better-calibrated multi-step uncertainty, and more principled controller optimisation.

## Reproducibility handoff checklist

- [ ] Record the repository commit used for the run.
- [ ] Install dependencies from `requirements.txt` and `requirements-dashboard.txt`.
- [ ] Run `python -m compileall -q src dashboard tests`.
- [ ] Run `python -m pytest -q`.
- [ ] Run `python src/run_final_evaluation.py`.
- [ ] Archive `final_evaluation_metrics.json`, `final_evaluation_report.md`, `experiment_manifest.json`, all five seed folders and plots together.
- [ ] Confirm the manifest's `git_revision` matches the intended source revision.
- [ ] Preserve the synthetic-only evidence label and limitations in slides, reports and demonstrations.

## Suggested submission structure

1. Problem statement and objectives.
2. Simulator design and assumptions.
3. ML estimation methods: Ridge baseline and online RLS.
4. Prediction horizon, uncertainty and thermal headroom.
5. Fault monitoring, N−1 scenarios and safety-gated control.
6. MPC design and fallback behaviour.
7. Dashboard and experiment workflow.
8. Results and ablations across five seeds.
9. Limitations, validity boundary and future work.
10. Reproducibility appendix with commit, commands, manifest and test evidence.

The repository's [README](../README.md), [15-stage roadmap](15_stage_roadmap.md), and [Stage 15 interpretation](../reports/stage15_final_evaluation_interpretation.md) are the canonical supporting documents.
