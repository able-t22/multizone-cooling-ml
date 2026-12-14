# Physical prototype validation protocol and readiness checklist

**Status:** protocol drafted; no physical hardware test is claimed as complete.

This document is the hand-off specification for validating the simulation-first controller on the intended multi-zone enclosure. It deliberately does not invent sensor tolerances, thermal limits, fan curves, airflow geometry, or safety margins. Those values must come from the actual component datasheets, calibrated instruments, and project requirements.

## 1. Evidence boundary

The repository contains a configurable 3-zone/3-fan simulator and offline controller experiments. The separate measured-data pipeline currently uses:
- BMC telemetry from a dual-socket Phytium S2500 server, with four component-temperature targets and four measured fan-RPM channels;
- a separate server-room field dataset with inlet/outlet, cooling supply/return and facility power data, but no individual fan-RPM inputs.

Neither source is a direct measurement of the intended enclosure. Neither provides the controlled, per-fan N−1 failure campaign needed to validate the patent controller. The measured-data models must not be described as an enclosure-calibrated plant until the tests below are completed.

## 2. Required system definition before connecting actuators

Record and approve the following configuration for the exact physical build.

| Item | Required record |
|---|---|
| Zone layout | Mechanical drawing, zone IDs, sensor positions, airflow paths and heat-source locations |
| Thermal limits | Per-component and per-zone maximum allowable temperatures, source datasheet and derating rule |
| Temperature sensors | Manufacturer/model, range, accuracy, calibration certificate, response time and mounting method |
| Fan hardware | Manufacturer/model, airflow-pressure curve, PWM/voltage interface, safe minimum/maximum command and tachometer pulses per revolution |
| Power and workload | Heater/component power range, measurement method, operating workload levels and worst-case sustained load |
| Ambient boundary | Inlet-air temperature range, humidity if relevant, and test-room conditions |
| Controller interfaces | Signal polarity, command units, update frequency, actuator slew limits, sensor-fault representation and communication-loss response |
| Independent safety | Hardwired thermal cutoff or equivalent independent protection, emergency stop and manual override |

No software default temperature limit may be substituted for the actual equipment limit.

## 3. Instrumentation calibration

1. Compare every temperature sensor against a traceable reference at multiple points spanning the intended operating range.
2. Record offset, gain, repeatability, response delay and uncertainty for each sensor. Preserve both raw and corrected readings.
3. Verify fan tachometer readings against an independent RPM reference at several operating points, including the minimum stable speed.
4. Verify command-to-fan behaviour, including minimum start duty, deadband, saturation, slew and restart behaviour.
5. Verify power measurements against a calibrated meter if energy efficiency is to be evaluated.
6. Store the calibration record and its revision in every experiment manifest.

A sensor or tachometer that fails calibration must be excluded from control feedback until repaired or explicitly handled by a verified degraded-mode policy.

## 4. Baseline thermal characterization

With the control algorithm disconnected and an independent safety mechanism active:

1. Record ambient and all zone temperatures with fans off only if the hardware safety engineer permits this test; otherwise begin at the approved minimum safe fan setting.
2. Sweep each fan individually through approved command levels while holding other commands constant.
3. Record steady and transient RPM, airflow where instrumented, temperature response and fan electrical power.
4. Repeat each sweep enough times to quantify run-to-run variation.
5. Repeat under representative and worst-case heat loads.

The result is a measured fan-response map. Do not assume PWM percentage is proportional to airflow or cooling power.

## 5. Thermal-coupling identification

Use a controlled heat-load step in one zone at a time, while keeping fan commands fixed at a pre-approved stable point.

For zone (j), apply a measured heat-input change ΔQ_j and record the response of every zone (i). Estimate cross-zone response terms from repeated experiments, for example:

[
S_{ij}(t) = \frac{\Delta T_i(t)}{\Delta Q_j}
]

Also identify the fan-to-zone response for each fan (f):

[
B_{if}(t) = \frac{\Delta T_i(t)}{\Delta u_f}
]

where (u_f) is the documented actuator command, not a proxy inferred from fan mode labels. Record time constants, transport delays, steady-state gains, confidence intervals and operating-condition dependence. If the relationship is nonlinear, retain a validated operating envelope rather than forcing one global linear coefficient.

## 6. Headroom-gated dynamic probing

The probing test must run in shadow mode first: the algorithm may recommend a probe but must not actuate a fan.

For every candidate probe:
- use only currently available sensor data and past observations;
- propagate prediction uncertainty over the full evaluation horizon;
- enforce per-zone thermal limits, actuator limits, slew limits and fan-health constraints;
- reject the probe when any zone's predicted upper temperature bound plus the documented engineering margin reaches its approved limit;
- record the reason for every accepted and rejected probe.

A conceptual headroom condition is:

[
T_{i,\text{upper}}(t+h) + M_i < T_{i,\text{limit}}
]

where (M_i) must be set from the project safety case and measurement/model uncertainty. It must not be guessed from the synthetic simulator.

Only after shadow-mode acceptance and independent review may a limited, supervised actuation test be conducted. Begin with the smallest approved perturbation and restore the prior safe command immediately on unexpected response, sensor fault or communication loss.

## 7. Tachometer fault and N−1 test matrix

For each installed fan (f), test a single-fan outage separately. Do not intentionally combine faults during initial validation.

| Test | Fault injection | Evidence to capture |
|---|---|---|
| Normal operation | None | Zone temperatures, all fan commands/RPM, power, model residuals |
| Fan 1 outage | Disable or safely isolate fan 1 using approved method | Detection delay, isolation, remaining fan response, zone peak temperatures, recovery time |
| Fan 2 outage | Disable or safely isolate fan 2 | Same measures |
| Fan 3 outage | Disable or safely isolate fan 3 | Same measures |
| Sensor fault | Disconnect or bias one sensor under controlled procedure | Fault detection, safe degraded response, alarm and recovery |
| Tachometer fault | Safely simulate missing/implausible RPM feedback | Fault detection and no false healthy-state recovery |
| Communication loss | Interrupt controller-to-actuator feedback/command channel | Independent fallback and manual recovery |
| Workload transition | Step each approved heat-load profile | Transient peaks and settling time |

For a system with a different number of fans, expand the matrix to every single fan; do not test only a representative fan.

### Recoverability measures

For each outage, record:
- peak temperature in each zone and its margin to the approved limit;
- time to detect the fault;
- time to reach a stable operating condition after fault isolation;
- whether a feasible command allocation exists for the remaining fans;
- fan saturation, slew-limit events and fan power;
- any safety-gate rejection, fallback action, sensor fault or thermal-limit excursion.

A successful software N−1 simulation is not a substitute for these physical measurements.

## 8. Closed-loop acceptance sequence

Progress through these gates in order:

1. **Offline replay:** recorded hardware data is replayed through the estimator and safety gate; no actuators are connected.
2. **Shadow control:** live measurements feed the controller, but outputs are logged only.
3. **Supervised bounded control:** an operator approves each limited operating envelope; a separate safety circuit remains authoritative.
4. **Controlled single-fan outage tests:** only after the normal supervised envelope is accepted.
5. **Long-duration soak test:** representative load cycles, ambient variation and fault monitoring.

At each stage, compare against at least:
- a fixed conservative fan policy;
- a simple rule-based baseline;
- the proposed adaptive estimator + safety gate + MPC policy.

Use matched workloads and ambient conditions. Split training, calibration and test experiments by complete independent runs, not randomly shuffled time rows.

## 9. Required experiment data schema

Store one timestamped record per sample, retaining raw sensor values and corrected values separately.

| Field | Meaning |
|---|---|
| `timestamp_utc` | Monotonic/UTC-aligned sample timestamp |
| `run_id`, `test_case`, `operator`, `hardware_revision` | Experiment provenance |
| `ambient_temperature` | Measured inlet/ambient condition |
| `zone_1_temperature` ... `zone_N_temperature` | Raw and corrected zone temperatures |
| `fan_1_command` ... `fan_M_command` | Exact command in documented units |
| `fan_1_rpm` ... `fan_M_rpm` | Measured tachometer speed |
| `zone_heat_input` or `component_power` | Measured heat/workload input by zone |
| `fan_power` and `system_power` | Metered electrical power where available |
| `fault_state` and `fault_injection_event` | Ground-truth test events |
| `controller_policy` and `controller_action` | Chosen policy, action and fallback state |
| `prediction`, `uncertainty`, `headroom` | Model output and safety-gate values |
| `alarm`, `emergency_stop` | Protection events |

Also archive the calibration file, system configuration, controller commit, model hash, experiment protocol, raw data checksum and operator notes.

## 10. Release gates

The physical controller must not be marked validated until all of the following are signed off:

- [ ] Sensor calibration and uncertainty budget are documented.
- [ ] Fan command/RPM curves and minimum stable operating points are measured.
- [ ] Cross-zone thermal coupling and fan-to-zone response are identified from the actual enclosure.
- [ ] Model performance beats the appropriate persistence and rule-based baselines on held-out physical runs.
- [ ] Per-zone prediction uncertainty is calibrated on independent physical runs.
- [ ] Shadow-mode probing satisfies the approved headroom rule.
- [ ] Every single-fan outage has a documented physical recovery result.
- [ ] Sensor, tachometer and communication failure behaviour is tested.
- [ ] Independent hardwired protection and manual override are verified.
- [ ] A qualified reviewer approves the operating envelope and residual risks.

**Current status:** all items above remain hardware-dependent acceptance tests. The repository prepares the software and experiment analysis; it does not claim any item is physically passed.
