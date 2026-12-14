# Three-zone enclosure telemetry hand-off

Use [the CSV template](../templates/three_zone_enclosure_telemetry_template.csv) when logging measurements from the actual enclosure.

## Required columns

The importer currently expects these canonical fields:

- `timestamp_utc`: timestamp with an explicit UTC offset or `Z`.
- `run_id`: independent experiment identifier. Use the same ID for all rows from one continuous experiment.
- `ambient_temperature_c`.
- `zone_1_temperature_c`, `zone_2_temperature_c`, `zone_3_temperature_c`.
- `zone_1_heat_input_w`, `zone_2_heat_input_w`, `zone_3_heat_input_w`.
- `fan_1_command_pct`, `fan_2_command_pct`, `fan_3_command_pct`.
- `fan_1_rpm`, `fan_2_rpm`, `fan_3_rpm`.

Optional columns such as `test_case`, `operator`, `hardware_revision`, fan/system power, fault labels, and controller actions are retained in the processed data when present.

**Command alignment:** each fan command and zone heat-input value must describe the command/load active over the interval beginning at that row's timestamp and ending at the next row in the same run. Do not log a command change only after the corresponding temperature response; that would misalign cause and effect. Record actual measured RPM separately from commanded percentage.

Use calibrated sensor outputs in degrees Celsius, measured power in watts, tachometer speed in RPM and fan command in percent from 0 to 100. Do not convert an actuator's native command units to percent without documenting the mapping.

## Validate and prepare

From the repository root:

```bash
python -m real_world_thermal.enclosure_telemetry path/to/enclosure_telemetry.csv
```

Or specify another output folder:

```bash
python -m real_world_thermal.enclosure_telemetry path/to/enclosure_telemetry.csv --output-dir real_world_thermal/outputs/enclosure
```

The importer rejects missing required columns, invalid timestamps, timestamps without an explicit UTC offset or `Z`, missing required numeric samples, duplicate timestamps within a run, negative heat input/RPM and fan commands outside 0–100%. Naive timestamps are not silently interpreted as UTC. It keeps each `run_id` isolated, then creates one-step and approximately 60-second temperature-delta labels plus history-v2 features using past/current observations only.

Outputs:
- `enclosure_temperature_transitions.csv` — prepared transition rows;
- `enclosure_preparation_audit.json` — source SHA-256, row/run counts, excluded rows, sample intervals and evidence limitations.

## Run a data-readiness preflight

Before fitting models, run:

```bash
python -m real_world_thermal.enclosure_readiness path/to/enclosure_telemetry.csv
```

The preflight writes a JSON and Markdown report with independent-run counts, within-run heat/fan-command variation, RPM coverage and sampling-gap warnings. It distinguishes variation observed in the logs from proof of isolated experiments. It also keeps calibration, thermal-coupling, fan-response and N−1 status explicitly unverified. A dataset with five runs is only eligible by run count; this is not a physical acceptance result.

## Train a measured-enclosure baseline

After collecting at least five independent, calibrated runs with sufficient samples, run:

```bash
python -m real_world_thermal.enclosure_pipeline path/to/enclosure_telemetry.csv --seeds 42 7 21 84 123
```

Use `--output-dir` to choose an output folder. The training pipeline evaluates the next-observation and (when enough 60-second labels exist) approximately 60-second targets over five run-disjoint seeds. Each seed uses GroupShuffleSplit for its held-out runs and GroupKFold for model selection on training runs only. Zero-change persistence competes against Ridge, ExtraTrees, Random Forest and gradient boosting during grouped CV. Each seed retains its own metrics, report and model bundle; aggregate reports include mean and standard deviation, model-selection counts and the number of splits beating persistence.

The five seeded 80:20 grouped holdouts are still an initial offline baseline, not sufficient acceptance for control. Before MPC integration, evaluate additional unseen operating conditions, calibrate multi-step uncertainty on independent physical runs, and complete the independent safety protocol.

This prepares actual enclosure telemetry for subsequent model training. It does **not** verify calibration, write to actuators, or validate safety. The three-zone CSV must be collected, calibrated and reviewed before the measured-enclosure model can be considered for controller integration.
