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

## Fan-lag ablation

Three-seed benchmark means:

| Model | Fan lags included MAE | Fan lags removed MAE | Change after removal |
|---|---:|---:|---:|
| Ridge | 0.13358463 | 0.13357851 | -0.00000612 |
| RLS | 0.13372025 | 0.13364893 | -0.00007133 |

Negative change means MAE decreased slightly after removing fan-lag features. The differences are extremely small relative to the overall error and seed-to-seed variation. This experiment does **not** show a meaningful predictive benefit from the fan-lag features under the current simulator and split. It also does not establish that fan dynamics are unimportant: the current features, lag specification, simulator, and operating scenarios may not sufficiently expose their value. Follow-up work should test richer lag structures and controlled fan transients, with feature selection confined to training data.

## Reproducibility and leakage checks

- Benchmark splits are by independent run IDs, not random rows.
- For every seed, train, calibration, and test run IDs are non-empty and pairwise disjoint.
- The Ridge scaler and model are fitted on training runs only.
- Calibration runs are not used to fit the Ridge point predictor.
- The held-out test run IDs match the run IDs present in each benchmark dataset.

## Recommendations

1. Retain Ridge as the current simple reference baseline; this evaluation does not demonstrate a material gain from RLS or fan-lag features.
2. Investigate the feature design with controlled fan step/PRBS experiments and longer or physically motivated lag features.
3. Add more independent seeds and scenario families before making generalisation claims.
4. Keep recursive-horizon uncertainty coverage and closed-loop controller metrics as separate evaluations; one-step residual quality alone is not a controller safety argument.
5. Do not describe these synthetic results as validated performance on a physical cooling system.

## Source artifacts

- GitHub Actions run: `48965845231`
- Benchmark commit: `63ecebbe2f92f7e0368c9ccdff378957aa4ed467`
- Seeds: `2026`, `2027`, `2028`
- Runs per seed: `50`; steps per run: `500`


## Follow-on fan-history experiment

A separate reproducible study has been added in `src/run_fan_lag_study.py`. It compares no fan telemetry, current RPM, individual history offsets (1, 2, 4 and 8 samples), and a combined history feature set. All configurations share the same common aligned samples and run-wise partitions; preprocessing is fitted on training runs only. The full three-seed run is pending automated validation, so no results from this follow-on experiment are included in the Stage 1 conclusions above.
