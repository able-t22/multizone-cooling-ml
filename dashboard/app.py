"""Interactive telemetry replay and research-results dashboard.

Run with: streamlit run dashboard/app.py
Install the optional UI dependency with: pip install -r requirements-dashboard.txt
"""
from __future__ import annotations

import json
import pandas as pd
import streamlit as st


ZONE_COLUMNS = [f"temperature_zone_{i}" for i in range(1, 4)]
FAN_PWM_COLUMNS = [f"fan_{i}_pwm" for i in range(1, 4)]
FAN_RPM_COLUMNS = [f"fan_{i}_rpm" for i in range(1, 4)]


st.set_page_config(page_title="Multi-Zone Cooling Research Dashboard", layout="wide")
st.title("Multi-Zone Cooling Research Dashboard")
st.caption("Synthetic experiment replay and evaluation inspection · not live hardware telemetry")

telemetry_tab, research_tab = st.tabs(["Telemetry replay", "Research results"])

with telemetry_tab:
    st.subheader("Upload an experiment telemetry CSV")
    uploaded = st.file_uploader("Telemetry CSV", type=["csv"], key="telemetry_csv")
    if uploaded is None:
        st.info("Upload a generated experiment CSV to inspect temperatures, fan telemetry and fault flags.")
    else:
        frame = pd.read_csv(uploaded)
        available_zones = [column for column in ZONE_COLUMNS if column in frame.columns]
        available_pwm = [column for column in FAN_PWM_COLUMNS if column in frame.columns]
        available_rpm = [column for column in FAN_RPM_COLUMNS if column in frame.columns]

        if not available_zones:
            st.error("The CSV must contain at least one temperature_zone_N column.")
        else:
            time_column = "timestamp" if "timestamp" in frame.columns else None
            left, middle, right = st.columns(3)
            with left:
                st.metric("Samples", f"{len(frame):,}")
            with middle:
                st.metric("Temperature sensors", len(available_zones))
            with right:
                fault_count = int((frame["fault_status"] != 0).sum()) if "fault_status" in frame else 0
                st.metric("Fault samples", f"{fault_count:,}")

            st.subheader("Zone temperatures")
            temperature_view = frame.set_index(time_column)[available_zones] if time_column else frame[available_zones]
            st.line_chart(temperature_view)

            if available_pwm or available_rpm:
                st.subheader("Fan telemetry")
                fan_columns = available_pwm + available_rpm
                fan_view = frame.set_index(time_column)[fan_columns] if time_column else frame[fan_columns]
                st.line_chart(fan_view)

            prediction_columns = [
                column for column in frame.columns
                if column.startswith("prediction_zone_")
            ]
            if prediction_columns:
                st.subheader("Model predictions")
                selected_prediction = st.selectbox("Prediction series", prediction_columns)
                matching_zone = selected_prediction.replace("prediction_", "")
                if matching_zone in frame:
                    st.line_chart(frame[[matching_zone, selected_prediction]])
                else:
                    st.line_chart(frame[[selected_prediction]])

            if "fault_status" in frame:
                st.subheader("Fault events")
                st.dataframe(frame.loc[frame["fault_status"] != 0], use_container_width=True)

            decision_columns = [
                column for column in frame.columns
                if column.startswith("controller_")
            ]
            if decision_columns:
                st.subheader("Controller decisions")
                st.dataframe(frame[decision_columns], use_container_width=True)

            st.subheader("Raw telemetry")
            st.dataframe(frame, use_container_width=True)

with research_tab:
    st.subheader("Upload benchmark or closed-loop metrics JSON")
    metrics_upload = st.file_uploader(
        "Research metrics JSON",
        type=["json"],
        key="research_metrics_json",
    )
    if metrics_upload is None:
        st.info("Upload benchmark_metrics.json, seed_sweep_summary.json or closed_loop_metrics.json.")
    else:
        metrics = json.load(metrics_upload)
        if "scenario_summary" in metrics:
            st.markdown("### Closed-loop MPC versus fixed policy")
            config = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seeds={config.get('seeds', [])} · "
                f"limit={config.get('temperature_limit_degC', 'n/a')} °C"
            )
            rows = []
            for scenario, policies in metrics["scenario_summary"].items():
                for policy, values in policies.items():
                    rows.append({
                        "scenario": scenario,
                        "policy": policy,
                        "max_temperature_degC": values["mean_maximum_temperature_degC"],
                        "violation_steps": values["mean_temperature_violation_steps"],
                        "fan_energy_proxy": values["mean_fan_energy_proxy"],
                        "fallback_steps": values["mean_fallback_steps"],
                    })
            results = pd.DataFrame(rows)
            st.dataframe(results, use_container_width=True)
            st.bar_chart(
                results.pivot(index="scenario", columns="policy", values="max_temperature_degC")
            )
            st.subheader("MPC changes versus fixed policy")
            changes = []
            for scenario, policies in metrics["scenario_summary"].items():
                delta = policies.get("mpc", {}).get("change_vs_fixed", {})
                if delta:
                    changes.append({"scenario": scenario, **delta})
            if changes:
                st.dataframe(pd.DataFrame(changes), use_container_width=True)
        elif "models" in metrics and "seed_results" not in metrics:
            st.markdown("### Run-wise model benchmark")
            experiment = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seed={experiment.get('seed', 'n/a')} · "
                f"train runs={experiment.get('train_run_ids', [])} · "
                f"calibration runs={experiment.get('calibration_run_ids', [])} · "
                f"test runs={experiment.get('test_run_ids', [])}"
            )
            model_rows = []
            for name, values in metrics["models"].items():
                model_rows.append({
                    "model": name,
                    "MAE °C/step": values["mae_mean_degC_per_step"],
                    "RMSE °C/step": values["rmse_mean_degC_per_step"],
                })
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True)

            horizons = metrics.get("recursive_horizon_metrics", {})
            horizon_rows = []
            for model_name, values_by_horizon in horizons.items():
                for horizon, values in values_by_horizon.items():
                    if horizon == "forecast_origins":
                        continue
                    uncertainty = values.get("uncertainty", {})
                    horizon_rows.append({
                        "model": model_name,
                        "horizon": int(horizon),
                        "MAE °C": values["mae_degC"],
                        "RMSE °C": values["rmse_degC"],
                        "coverage": uncertainty.get("empirical_coverage_mean"),
                        "interval width °C": uncertainty.get("mean_interval_width_degC"),
                    })
            if horizon_rows:
                st.subheader("Recursive prediction by horizon")
                st.dataframe(pd.DataFrame(horizon_rows), use_container_width=True)

            uncertainty = metrics.get("models", {}).get("ridge_full", {}).get("uncertainty")
            if uncertainty:
                st.subheader("One-step uncertainty calibration")
                a, b, c = st.columns(3)
                a.metric("Nominal coverage", f"{uncertainty['nominal_coverage']:.0%}")
                b.metric("Empirical coverage", f"{uncertainty['empirical_coverage_mean']:.1%}")
                c.metric("Mean interval width", f"{uncertainty['mean_interval_width_degC_per_step']:.4f}")

            ablation = metrics.get("ablations", {}).get("fan_lag_features")
            if ablation:
                st.subheader("Fan-lag feature ablation")
                st.json(ablation)
        elif "seed_results" in metrics:
            st.markdown("### Multi-seed evaluation summary")
            model_rows = []
            for name, values in metrics.get("models", {}).items():
                model_rows.append({
                    "model": name,
                    "mean MAE": values["mae_mean"],
                    "MAE standard deviation": values["mae_std_population"],
                    "mean RMSE": values["rmse_mean"],
                    "RMSE standard deviation": values["rmse_std_population"],
                })
            st.dataframe(pd.DataFrame(model_rows), use_container_width=True)
            st.json(metrics.get("seed_results", []))
        else:
            st.error("Unrecognized metrics JSON structure.")
        with st.expander("Raw metrics JSON"):
            st.json(metrics)
