# Research dashboard guide

The dashboard is a local Streamlit viewer for exported experiment data. It is
not a live hardware telemetry adapter and does not connect to fans, sensors,
building-management systems, MQTT brokers, or control actuators.

## Install and launch

From the repository root:

```bash
python -m pip install -r requirements-dashboard.txt
streamlit run dashboard/app.py
```

Open the local Streamlit URL printed by the command, then use the tabs to
inspect telemetry replays or research result JSON files.

## Telemetry replay CSV

Upload a CSV in the **Telemetry replay** tab. At least one column named
`temperature_zone_1`, `temperature_zone_2`, or `temperature_zone_3` is
required. Other columns are optional and are shown when present:

| Column pattern | Dashboard use |
|---|---|
| `timestamp` | X-axis for time-series charts |
| `temperature_zone_N` | Measured/simulated zone temperature |
| `fan_N_pwm` | Fan command/PWM chart |
| `fan_N_rpm` | Fan tachometer/RPM chart |
| `prediction_zone_N` | Model prediction series |
| `fault_status` | Fault sample count and fault-event table |
| `controller_*` | Controller decision table |

The dashboard does not infer missing sensor values, reconstruct actuator
commands, or claim that uploaded values are from physical equipment.

## Research results JSON

Upload a generated JSON file in the **Research results** tab. The viewer
recognizes the benchmark, multi-seed summary, online adaptation, fan-probing,
closed-loop policy comparison, and final Stage 15 evaluation result structures
emitted by the repository's experiment scripts. Unrecognized structures are
reported rather than silently interpreted.

For the Stage 15 final evaluation, the page plots Ridge/RLS MAE and RMSE,
shows the fan-lag ablation, and provides a selectable closed-loop comparison
graph for maximum temperature, temperature-violation steps, and fan-energy
proxy across normal and single-fan-outage scenarios. Aggregate means and
population standard deviations are shown alongside the graphs. Per-seed and
raw metric details remain available in the uploaded JSON.

## Evidence boundary

All current repository simulator results are synthetic. A real-time deployment
would require a separately implemented and reviewed telemetry adapter, sensor
identity/calibration, timestamp and missing-data handling, authenticated
transport, actuator command isolation, and hardware fail-safe design. The
dashboard must remain read-only until those interfaces and safety controls are
independently validated.


## Measured-data lab (latest real-world pipeline)

The **Measured-data lab** tab accepts:
- `real_world_pipeline_summary.json` from the real-world pipeline artifact;
- one or more individual `metrics.json` files from `outputs/bmc/`, `outputs/bmc_60s/`, and `outputs/aau/`;
- `outputs/feature_ablation/summary.json` and `outputs/horizon_analysis/summary.json`;
- processed BMC, AAU, or three-zone enclosure telemetry CSVs.

It presents training-fit, grouped-CV and held-out MAE, held-out RMSE/R², improvement versus zero-change persistence, and regression error-tolerance rates. It explicitly labels tolerance rates as **not classification accuracy**. A fit-gap heuristic flags baseline-dominated tasks and possible overfitting using training, grouped-CV and held-out results.

For a CSV with multiple `run_id` values, select one independent run before plotting. The viewer recognises BMC component-temperature and fan-RPM columns, AAU server-room temperature columns, and the canonical three-zone enclosure temperature/fan command/RPM schema. Command percentages and measured RPM are plotted separately.

Install using both dependency sets:

```bash
python -m pip install -r requirements-real-world.txt -r requirements-dashboard.txt
streamlit run dashboard/app.py
```

The measured-data tab is read-only. It does not connect to data sources, sensors, or actuators.
