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
        if metrics.get("experiment", {}).get("name") == "uncertainty_aware_single_fan_probe_safety":
            st.markdown("### Uncertainty-aware fan probing safety evaluation")
            config = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seeds={config.get('seeds', [])} · "
                f"limit={config.get('temperature_limit_degC', 'n/a')} °C · "
                f"horizon={config.get('horizon', 'n/a')}"
            )
            probe_rows = [
                {"scenario": scenario, **values}
                for scenario, values in metrics.get("scenario_summary", {}).items()
            ]
            probe_frame = pd.DataFrame(probe_rows)
            st.dataframe(probe_frame, use_container_width=True)
            if not probe_frame.empty:
                st.bar_chart(
                    probe_frame.set_index("scenario")[
                        ["mean_selected_probes", "mean_rejected_candidate_count",
                         "mean_unsafe_accepted_probes"]
                    ]
                )
            st.subheader("Limitations")
            st.write(metrics.get("limitations", []))
        elif "scenario_summary" in metrics:
            st.markdown("### Fixed control versus frozen MPC versus online-RLS MPC")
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
                        "accepted_RLS_updates": values.get("mean_accepted_updates"),
                        "rejected_RLS_updates": values.get("mean_rejected_updates"),
                        "rolling_residual_samples": values.get("mean_rolling_residual_samples"),
                    })
            results = pd.DataFrame(rows)
            st.dataframe(results, use_container_width=True)
            st.bar_chart(
                results.pivot(index="scenario", columns="policy", values="max_temperature_degC")
            )
            st.subheader("Controller changes versus fixed policy")
            changes = []
            for scenario, policies in metrics["scenario_summary"].items():
                for policy in ("mpc", "mpc_online_rls"):
                    delta = policies.get(policy, {}).get("change_vs_fixed", {})
                    if delta:
                        changes.append({"scenario": scenario, "policy": policy, **delta})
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
                    if not isinstance(values, dict) or "mae_degC" not in values:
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
        elif "phase_metrics" in metrics:
            st.markdown("### Online RLS adaptation under synthetic thermal drift")
            experiment = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seed={experiment.get('seed', 'n/a')} · "
                f"fan-effect scale after shift={experiment.get('fan_effect_scale_after_shift', 'n/a')} · "
                f"forgetting factor={experiment.get('forgetting_factor', 'n/a')}"
            )
            phase_rows = []
            for phase, values in metrics["phase_metrics"].items():
                for model_name, scores in values.items():
                    if model_name == "samples":
                        continue
                    phase_rows.append({
                        "phase": phase,
                        "model": model_name,
                        "samples": values["samples"],
                        "MAE °C/step": scores["mae_degC_per_step"],
                        "RMSE °C/step": scores["rmse_degC_per_step"],
                    })
            if phase_rows:
                phase_frame = pd.DataFrame(phase_rows)
                st.dataframe(phase_frame, use_container_width=True)
                st.bar_chart(
                    phase_frame.pivot(index="phase", columns="model", values="MAE °C/step")
                )
        elif metrics.get("experiment", {}).get("name") == "fan_rpm_history_lag_ablation":
            st.markdown("### Fan RPM history ablation")
            experiment = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seeds={experiment.get('seeds', [])} · "
                f"runs/seed={experiment.get('runs_per_seed', 'n/a')} · "
                f"steps/run={experiment.get('steps_per_run', 'n/a')}"
            )
            summary = metrics.get("summary", {})
            summary_rows = []
            for configuration, values in summary.items():
                summary_rows.append({
                    "configuration": configuration,
                    "mean MAE °C/step": values.get("mae_mean"),
                    "MAE population SD": values.get("mae_std_population"),
                    "mean RMSE °C/step": values.get("rmse_mean"),
                    "RMSE population SD": values.get("rmse_std_population"),
                })
            if summary_rows:
                summary_frame = pd.DataFrame(summary_rows).sort_values("mean MAE °C/step")
                st.dataframe(summary_frame, use_container_width=True)
                st.subheader("Mean held-out MAE by fan feature set")
                st.bar_chart(summary_frame.set_index("configuration")[["mean MAE °C/step"]])
                baseline = summary.get("no_fan", {})
                if baseline:
                    baseline_mae = baseline.get("mae_mean")
                    current = summary.get("fan_current", {})
                    if baseline_mae is not None and current.get("mae_mean") is not None:
                        improvement = baseline_mae - current["mae_mean"]
                        st.metric(
                            "MAE improvement from current fan RPM",
                            f"{improvement:.6f} °C/step",
                            delta=f"{(improvement / baseline_mae * 100):.2f}% vs no-fan baseline",
                        )
            seed_rows = []
            for seed_result in metrics.get("seed_results", []):
                seed = seed_result.get("seed")
                for configuration, values in seed_result.get("configurations", {}).items():
                    seed_rows.append({
                        "seed": seed,
                        "configuration": configuration,
                        "MAE °C/step": values.get("mae_degC_per_step"),
                        "RMSE °C/step": values.get("rmse_degC_per_step"),
                        "test samples": values.get("test_samples"),
                    })
            if seed_rows:
                st.subheader("Per-seed results")
                st.dataframe(pd.DataFrame(seed_rows), use_container_width=True)
            st.subheader("Interpretation and limitations")
            st.write(metrics.get("limitations", []))
        elif metrics.get("experiment", {}).get("name") == "stage1_runwise_residual_diagnostics":
            st.markdown("### Stage 1 run-wise residual diagnostics")
            experiment = metrics.get("experiment", {})
            seeds = experiment.get("seeds", [])
            st.caption(
                f"Simulation-only · seeds={seeds} · model={experiment.get('model', 'n/a')}"
            )
            seed_rows = []
            zone_rows = []
            for item in metrics.get("seed_results", []):
                scores = item.get("residual_diagnostics", {})
                seed_rows.append({
                    "seed": item.get("seed"),
                    "test samples": scores.get("samples"),
                    "MAE °C/step": scores.get("aggregate_mae_degC_per_step"),
                    "RMSE °C/step": scores.get("aggregate_rmse_degC_per_step"),
                })
                for zone, values in scores.get("per_zone", {}).items():
                    zone_rows.append({
                        "seed": item.get("seed"),
                        "zone": zone.replace("target_delta_temperature_", ""),
                        "bias °C/step": values.get("bias_degC_per_step"),
                        "residual SD": values.get("residual_std_degC_per_step"),
                        "MAE": values.get("mae_degC_per_step"),
                        "RMSE": values.get("rmse_degC_per_step"),
                        "P95 absolute error": values.get("p95_absolute_error_degC_per_step"),
                        "P99 absolute error": values.get("p99_absolute_error_degC_per_step"),
                    })
            if seed_rows:
                seed_frame = pd.DataFrame(seed_rows)
                st.dataframe(seed_frame, use_container_width=True)
                a, b = st.columns(2)
                a.metric("Mean held-out MAE", f"{seed_frame['MAE °C/step'].mean():.5f} °C/step")
                b.metric("Mean held-out RMSE", f"{seed_frame['RMSE °C/step'].mean():.5f} °C/step")
                st.bar_chart(seed_frame.set_index("seed")[["MAE °C/step", "RMSE °C/step"]])
            if zone_rows:
                st.subheader("Per-zone residual diagnostics")
                zone_frame = pd.DataFrame(zone_rows)
                st.dataframe(zone_frame, use_container_width=True)
                st.bar_chart(zone_frame.pivot(index="zone", columns="seed", values="P95 absolute error"))
            st.subheader("Interpretation and limitations")
            st.write(metrics.get("limitations", []))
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
