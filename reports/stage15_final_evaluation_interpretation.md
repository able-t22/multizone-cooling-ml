# Stage 15 final evaluation — interpretation

**Source commit checked out by the recorded Stage 15 run:** `cd772d37d2e93d21ec75e2c5ce8d6645e9153b04`  
**Successful Stage 15 Actions run:** `48991905577`  
**Evidence type:** synthetic simulation only  
**Evaluation:** five independent seeds (2026–2030), 50 training runs × 500 steps per seed, and 150 closed-loop steps per policy/scenario/seed.

## Reproducibility and outputs

The successful GitHub Actions run `48991905577` checked out commit `cd772d3` and generated and verified the five-seed artifact. The archived artifact from that run records five seeds (2026–2030), 50 runs × 500 steps per seed, and 150 closed-loop steps per seed. Its original JSON manifest did not itself embed the Git revision; the workflow run metadata identifies the checked-out commit. The final-evaluation runner has since been improved to write `git_revision` into both the metrics JSON and experiment manifest, and into the generated report. A fresh successful Stage 15 run on the updated code is required to archive that enhanced provenance field. The recorded run passed the complete test suite, dashboard dependency check, final-evaluation smoke test, full multi-seed evaluation, output verification and artifact upload.

The run generated and verified:
- `final_evaluation_metrics.json` — per-seed and aggregate model/controller metrics.
- `final_evaluation_report.md` — generated report.
- `experiment_manifest.json` — command, seeds, configuration, per-seed output paths and (in the updated runner) exact Git revision.
- Per-seed benchmark datasets, closed-loop metrics and prediction diagnostic plots (parity and residual distributions).

The final artifact contains all five seeds. Each model benchmark uses run-wise train/calibration/test partitions. The closed-loop experiment compares fixed fan control, frozen-model MPC, and MPC with transactional online RLS across normal operation and each single-fan outage.

## Model benchmark

Five-seed aggregate one-step temperature-delta prediction:

| Model | Mean MAE (°C/step) | Across-seed population SD | Mean RMSE (°C/step) |
|---|---:|---:|---:|
| Ridge full | 0.133970 | 0.000606 | 0.168061 |
| RLS full | 0.134092 | 0.000600 | 0.168220 |

The Ridge and RLS errors are very close in this simulator experiment; RLS does not show a meaningful average accuracy advantage over Ridge here.

### Fan-lag ablation

The recorded change in MAE when fan-lag features are removed was:
- Ridge: −0.00000481 °C/step on average.
- RLS: −0.00004701 °C/step on average.

Negative values mean the no-lag variant had slightly lower MAE. The differences are very small, so this experiment does not establish a useful predictive benefit from the current fan-lag features. This is a useful negative result rather than a reason to claim the features improve accuracy.

## Closed-loop simulation

The synthetic temperature limit was 45 °C. Across the five seeds, the mean maximum temperatures and mean fan-energy proxy were:

| Scenario | Policy | Mean maximum temperature (°C) | Mean violation steps | Mean fan-energy proxy |
|---|---|---:|---:|---:|
| Normal | Fixed | 32.50 | 0 | 1398.15 |
| Normal | Frozen MPC | 37.36 | 0 | 550.74 |
| Normal | Online-RLS MPC | 37.27 | 0 | 833.32 |
| Fan 1 failed | Fixed | 36.21 | 0 | 1052.10 |
| Fan 1 failed | Frozen MPC | 38.01 | 0 | 492.12 |
| Fan 1 failed | Online-RLS MPC | 38.25 | 0 | 603.97 |
| Fan 2 failed | Fixed | 34.92 | 0 | 1052.10 |
| Fan 2 failed | Frozen MPC | 37.64 | 0 | 557.75 |
| Fan 2 failed | Online-RLS MPC | 37.68 | 0 | 771.22 |
| Fan 3 failed | Fixed | 37.11 | 0 | 1052.10 |
| Fan 3 failed | Frozen MPC | 38.63 | 0 | 441.41 |
| Fan 3 failed | Online-RLS MPC | 38.27 | 0 | 681.08 |

### Interpretation

- In these synthetic scenarios, both MPC variants used a lower fan-energy proxy than fixed control.
- That reduction came with higher mean maximum temperatures than fixed control. The fixed policy is therefore not dominated on every metric.
- No temperature-limit violation steps were recorded under the configured 45 °C synthetic threshold in these tested scenarios.
- Online-RLS MPC accepted approximately 147.8–148.8 updates per 150-step run on average, with a small number of rejected updates depending on the fault scenario.
- Online-RLS MPC did not consistently outperform frozen MPC. In the normal scenario it used more energy for a similar maximum temperature; under fan outages the results varied.
- These results are evidence about this simulator and chosen configuration only, not general cooling-system performance.

## Important limitations

1. The predictor and controller are evaluated on the same synthetic simulator family; external validity is unknown.
2. The 45 °C limit is an experiment parameter, not a real equipment limit.
3. The MPC workload is held constant across its prediction horizon.
4. The uncertainty margin used by MPC is heuristic and is not a calibrated joint multi-step trajectory confidence bound.
5. The MPC candidate set is finite and does not solve a globally optimal continuous control problem.
6. The energy measure is a simulator proxy, not measured electrical power.
7. Fault detection timing and fan response are simulated.
8. No physical hardware, measured airflow, real sensors, or hardware-in-the-loop evidence is included.

## Conclusion

The simulation-first software pipeline now has reproducible five-seed model and closed-loop evidence, machine-readable outputs, per-seed diagnostics and a documented interpretation. The results show a clear simulated energy/temperature trade-off for MPC, near-equal Ridge/RLS prediction accuracy, and little evidence that the current fan-lag features improve one-step prediction.

For the stated project scope, the dashboard now exposes across-seed variability alongside means, the README and demonstration guide describe how to reproduce and present the work, and the final-evaluation runner records the exact Git revision in its outputs. The latest changes still require a fresh successful CI run and artifact audit before the research handoff can be considered validated. Hardware integration is not part of this scope.
