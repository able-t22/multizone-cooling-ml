# Initial integrated controller findings

> These findings are from synthetic simulation only. They are not hardware
> validation, a safety certification, or evidence that the configured 45 °C
> limit is appropriate for any physical equipment.

## Reproducibility record

- GitHub Actions research run: [48952459462](https://github.com/able-t22/multizone-cooling-ml/actions/runs/48952459462)
- Source commit: `95154f41357eec5be932f07a44299338a0960b95`
- Seeds: 2026, 2027, 2028
- Training: 50 independent runs per seed, 500 steps per run
- Closed-loop simulation: 150 steps per seed and scenario
- Scenarios: normal operation and one outage for each of the three fans
- Controllers: fixed 70% PWM, frozen Ridge MPC, transactional online-RLS MPC
- MPC horizon: 4 steps
- Synthetic temperature limit: 45 °C
- Run-wise partitions: 30 training runs, 10 uncertainty-calibration runs, and
  10 separate online-update validation runs per seed
- All metrics and plots were uploaded as the workflow artifact
  `multizone-cooling-research-11`.

## Closed-loop results

Mean values across the three seeds:

| Scenario | Policy | Maximum temperature (°C) | Violation steps | Fan-energy proxy |
|---|---|---:|---:|---:|
| Normal | Fixed | 32.617 | 0 | 1398.150 |
| Normal | Frozen Ridge MPC | 36.993 | 0 | 607.136 |
| Normal | Online-RLS MPC | 36.994 | 0 | 590.608 |
| Fan 1 failed | Fixed | 36.840 | 0 | 1052.100 |
| Fan 1 failed | Frozen Ridge MPC | 37.868 | 0 | 569.999 |
| Fan 1 failed | Online-RLS MPC | 37.830 | 0 | 515.482 |
| Fan 2 failed | Fixed | 34.903 | 0 | 1052.100 |
| Fan 2 failed | Frozen Ridge MPC | 37.557 | 0 | 585.795 |
| Fan 2 failed | Online-RLS MPC | 37.518 | 0 | 570.233 |
| Fan 3 failed | Fixed | 36.699 | 0 | 1052.100 |
| Fan 3 failed | Frozen Ridge MPC | 38.089 | 0 | 505.204 |
| Fan 3 failed | Online-RLS MPC | 37.994 | 0 | 529.371 |

### Interpretation

- No controller recorded a temperature-limit violation in these 12 scenario-policy
  groups. The result is conditional on the simulator, scenario set, seeds and
  synthetic 45 °C limit.
- Compared with fixed control, frozen MPC reduced the fan-energy proxy by about
  44% to 58%, depending on the scenario, but increased mean maximum temperature
  by about 1.0 °C to 4.4 °C. This is an energy/temperature trade-off, not proof
  that MPC is safer.
- Online-RLS MPC behaved similarly to frozen MPC. Relative to frozen MPC, its
  maximum temperature changed by approximately +0.001 °C (normal), -0.039 °C
  (fan 1 failed), -0.039 °C (fan 2 failed), and -0.096 °C (fan 3 failed).
  Its fan-energy proxy was lower in three scenarios and higher in the fan-3
  outage scenario. These differences are small and based on only three seeds.
- Online RLS accepted 149 updates and rejected zero updates in every run. The
  accuracy gate therefore did not face a rejected-update case in this study;
  its rollback behavior is supported by unit tests, not demonstrated by this
  controller experiment.
- The online RLS point predictor used uncertainty margins calibrated from the
  frozen Ridge predictor. Uncertainty was not recalibrated after online updates.

## Separate online-adaptation experiment

The same workflow evaluated a synthetic reduction in fan-cooling effectiveness
on a held-out run. Mean one-step delta-temperature MAE across three seeds was:

| Phase | Frozen Ridge | Frozen RLS | Streaming online RLS |
|---|---:|---:|---:|
| Before shift | 0.13876 | 0.15512 | 0.14431 |
| After shift | 0.13891 | 0.14368 | 0.14003 |

Online RLS improved over frozen RLS after the shift, but did not outperform
Ridge on mean MAE. It should therefore be described as partial adaptation
evidence, not a demonstrated best-performing model. Per-seed results are in
the workflow artifact.

## Offline benchmark context

The three-seed run-wise benchmark produced mean one-step MAE:

| Model | Mean MAE (°C/step) | Population standard deviation |
|---|---:|---:|
| Ridge, full features | 0.13375 | 0.00052 |
| Ridge, without fan lags | 0.13375 | 0.00052 |
| RLS, full features | 0.13393 | 0.00053 |
| RLS, without fan lags | 0.13385 | 0.00054 |

This benchmark does not show an offline RLS accuracy advantage over Ridge.
Fan-lag ablation also shows negligible change in this simulator and feature
configuration. These are useful negative findings and should guide the next
experiments.

## Limitations and next experiments

1. Increase the number of independent seeds and include broader heat-load,
   ambient, thermal-parameter and actuator-response shifts.
2. Construct explicit harmful online updates and verify the validation gate
   rejects them without changing the live estimator.
3. Recalibrate or otherwise track uncertainty after online model updates;
   frozen Ridge residual margins are not an adaptive uncertainty guarantee.
4. Compare energy/temperature trade-offs using multiple temperature targets
   and synthetic limits rather than relying on a single 45 °C setting.
5. Test delayed fault detection, noisy tachometer signals, sensor faults,
   multiple simultaneous failures and recovery transitions.
6. Add a workload forecast or explicitly evaluate forecast error over the MPC
   horizon.
7. Validate the simulator against physical measurements before making hardware
   performance or safety claims.


## Initial fan-probing gate result and follow-up

- GitHub Actions run: [48953273803](https://github.com/able-t22/multizone-cooling-ml/actions/runs/48953273803)
- Source commit: `50f64aec2bc14ecb1d68e35dcec6c317f7bd530a`
- Same three seeds, 50 training runs per seed, 500 training steps, and 150
  probe-decision steps per scenario.
- At the initial synthetic 45 °C limit, the gate selected a probe on every step
  in every scenario: 150 selected probes per run, zero rejected candidates,
  zero counterfactually unsafe accepted probes, and zero actual temperature
  violations.
- Mean peak temperature ranged from 33.82 °C in normal operation to 37.08 °C
  with fan 3 failed.

This is a useful negative finding: the 45 °C limit was too permissive to
exercise candidate rejection in this probe experiment. It does **not** validate
the safety gate under challenging conditions. The scheduled probe experiment
has therefore been changed to a 40 °C synthetic stress threshold to increase
the chance of observing candidate rejection. This is an experiment setting,
not a proposed hardware limit. The next run must be inspected before claiming
that the gate is effective.
