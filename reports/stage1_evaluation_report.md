# Stage 1 — Run-wise evaluation and residual diagnostics

## Scope

This report evaluates the Stage 1 Ridge baseline using the reproducible benchmark artifacts from GitHub Actions run `48965845231`. The benchmark used three independent seeds (2026, 2027, 2028), 50 simulated runs per seed, and 500 steps per run. Each seed used 30 training runs, 10 calibration runs, and 10 held-out test runs. The consolidated residual diagnostics were independently recomputed from the archived datasets using the documented feature set, StandardScaler fitted on training runs only, and Ridge(alpha=1.0).

**All results are synthetic simulator evidence. They are not hardware measurements, deployment validation, or safety guarantees.**

## Aggregate held-out results

| Seed | Held-out samples | MAE (°C/step) | RMSE (°C/step) |
|---:|---:|---:|---:|
| 2026 | 4,990 | 0.133701 | 0.167750 |
| 2027 | 4,990 | 0.132956 | 0.166892 |
| 2028 | 4,990 | 0.134097 | 0.168551 |
| **Mean ± population SD** | **14,970 total** | **0.133585 ± 0.000473** | **0.167731 ± 0.000677** |

The close seed-level results indicate repeatability within this simulator and experimental design. Three seeds are still a limited sample and do not establish broad generalisation.

## Per-zone held-out residual diagnostics

Residual is defined as actual minus predicted next-step temperature change.

| Seed | Zone | Bias | Residual SD | MAE | RMSE | P95 abs. | P99 abs. |
|---:|---|---:|---:|---:|---:|---:|---:|
| 2026 | 1 | 0.001590 | 0.167062 | 0.132410 | 0.167053 | 0.329864 | 0.428219 |
| 2026 | 2 | -0.000508 | 0.168660 | 0.135074 | 0.168644 | 0.323313 | 0.430377 |
| 2026 | 3 | -0.002087 | 0.167552 | 0.133618 | 0.167548 | 0.327191 | 0.423535 |
| 2027 | 1 | 0.002276 | 0.166400 | 0.132441 | 0.166399 | 0.323404 | 0.436946 |
| 2027 | 2 | 0.000053 | 0.165442 | 0.131857 | 0.165426 | 0.321161 | 0.431978 |
| 2027 | 3 | -0.001641 | 0.168841 | 0.134572 | 0.168832 | 0.331224 | 0.444907 |
| 2028 | 1 | 0.000831 | 0.171110 | 0.136056 | 0.171095 | 0.333577 | 0.451158 |
| 2028 | 2 | -0.000070 | 0.163817 | 0.129338 | 0.163800 | 0.325100 | 0.429873 |
| 2028 | 3 | 0.001761 | 0.170666 | 0.136896 | 0.170658 | 0.331277 | 0.443624 |

Bias is small across all zones and seeds. Zone-level tail errors remain materially larger than mean absolute errors; P95/P99 values are empirical diagnostics, not guaranteed bounds.

## Initial fan-lag ablation

Three-seed benchmark means:

| Model | Fan lags included MAE | Fan lags removed MAE | Change after removal |
|---|---:|---:|---:|
| Ridge | 0.13358463 | 0.13357851 | -0.00000612 |
| RLS | 0.13372025 | 0.13364893 | -0.00007133 |

Negative change means MAE decreased slightly after removing fan-lag features. The differences are extremely small relative to the overall error and seed-to-seed variation. This initial experiment did **not** show a meaningful predictive benefit from the tested fan-lag features.

## Follow-on fan RPM history experiment — completed

The full follow-on study was completed in GitHub Actions run `48981317219` using three independent seeds (2026, 2027, 2028), 50 runs per seed, and 500 steps per run. Ten test runs per seed were held out by run ID. After common alignment to the maximum history offset of eight samples, each seed contributed 4,910 test samples (14,730 total across seeds).

| Configuration | Mean MAE | MAE SD | Mean RMSE | RMSE SD |
|---|---:|---:|---:|---:|
| No fan feature | 0.134998 | 0.000303 | 0.169562 | 0.000508 |
| Current fan RPM | 0.133474 | 0.000425 | 0.167633 | 0.000628 |
| Fan RPM lag 1 | 0.133472 | 0.000428 | 0.167633 | 0.000629 |
| Fan RPM lag 2 | 0.133473 | 0.000430 | 0.167636 | 0.000629 |
| Fan RPM lag 4 | 0.133476 | 0.000432 | 0.167643 | 0.000629 |
| Fan RPM lag 8 | 0.133514 | 0.000445 | 0.167683 | 0.000639 |
| Current RPM + lags 1, 2, 4, 8 | 0.133479 | 0.000419 | 0.167643 | 0.000622 |

The current fan RPM feature reduces mean MAE by approximately 0.001524 °C/step (about 1.13%) and mean RMSE by approximately 0.001929 °C/step (about 1.14%) relative to the no-fan configuration. This direction is consistent across all three seeds. However, adding lagged RPM values provides essentially no further improvement: lag 1 is numerically similar to current RPM, while longer lags and the combined history do not outperform the simpler current-RPM configuration in a practically meaningful way.

This is evidence that current fan telemetry carries a small predictive signal in this simulator. It is **not** evidence of a physical fan actuator delay, and the small score differences should not be overinterpreted.

## Reproducibility and leakage checks

- Benchmark splits are by independent run IDs, not random rows.
- For every seed, train, calibration, and test run IDs are non-empty and pairwise disjoint.
- The Ridge scaler and model are fitted on training runs only.
- Calibration runs are not used to fit the Ridge point predictor.
- The held-out test run IDs match the run IDs present in each benchmark dataset.
- Fan-history configurations use a common aligned window so comparisons use identical samples; candidate lags were fixed a priori.

## Recommendations

1. Retain Ridge as the current simple reference baseline.
2. Keep current fan RPM as a candidate input feature: it produced a small, consistent improvement over the no-fan configuration in this simulator.
3. Do not add a long fan-history feature set by default; the tested lags added negligible value beyond current RPM.
4. Investigate fan dynamics with controlled fan step/PRBS experiments and physically motivated delay identification rather than inferring delay from small prediction-score differences.
5. Add more independent seeds and scenario families before making generalisation claims.
6. Keep recursive-horizon uncertainty coverage and closed-loop controller metrics as separate evaluations; one-step residual quality alone is not a controller safety argument.
7. Do not describe these synthetic results as validated performance on a physical cooling system.

## Source artifacts

- Stage 1 benchmark run: `48965845231`
- Full fan-history study run: `48981317219`
- Benchmark commit: `63ecebbe2f92f7e0368c9ccdff378957aa4ed467`
- Seeds: `2026`, `2027`, `2028`
- Runs per seed: `50`; steps per run: `500`
- Full fan-history study script: `src/run_fan_lag_study.py`
