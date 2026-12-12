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
