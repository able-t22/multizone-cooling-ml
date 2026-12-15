"""Interactive telemetry replay and research-results dashboard.

Run with: streamlit run dashboard/app.py
Install the optional UI dependency with: pip install -r requirements-dashboard.txt
"""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd
import streamlit as st

from dashboard.telemetry import (
    coerce_telemetry_numeric, fan_control_series, telemetry_series_columns,
)

from dashboard.metrics import (
    stage15_ablation_rows,
    stage15_control_rows,
    stage15_model_rows,
)
from dashboard.real_world import (
    build_real_world_performance_rows,
    iter_dataset_metrics,
    measured_fan_columns,
    measured_temperature_columns,
    tolerance_rate_rows,
)
from dashboard.improved_models import (
    load_release_metrics,
    predict_with_released_model,
)


st.set_page_config(page_title="Multi-Zone Cooling Research Dashboard", layout="wide")
st.title("Multi-Zone Cooling Research Dashboard")
st.caption("Synthetic experiment replay and evaluation inspection · not live hardware telemetry")

telemetry_tab, research_tab, measured_tab = st.tabs(
    ["Telemetry replay", "Research results", "Measured-data lab"]
)

with telemetry_tab:
    st.subheader("Upload an experiment telemetry CSV")
    uploaded = st.file_uploader("Telemetry CSV", type=["csv"], key="telemetry_csv")
    if uploaded is None:
        st.info("Upload a generated experiment CSV to inspect temperatures, fan telemetry and fault flags.")
    else:
        frame = pd.read_csv(uploaded)
        telemetry = telemetry_series_columns(frame)
        available_zones = telemetry["zones"]
        available_pwm = telemetry["pwm"]
        available_rpm = telemetry["rpm"]
        if telemetry["invalid"]:
            st.warning(
                "These telemetry columns contain no usable numeric values and were skipped: "
                + ", ".join(telemetry["invalid"])
            )
        numeric_columns = available_zones + available_pwm + available_rpm
        frame, coerced_invalid = coerce_telemetry_numeric(frame, numeric_columns)
        if coerced_invalid:
            details = ", ".join(
                f"{column} ({count} invalid samples)"
                for column, count in coerced_invalid.items()
            )
            st.warning("Non-numeric samples were treated as missing values: " + details)

        if not available_zones:
            st.error("The CSV must contain at least one numeric temperature_zone_N column.")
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

            st.subheader("Multi-zone temperatures")
            selected_zones = st.multiselect(
                "Temperature zones to compare", available_zones,
                default=available_zones, key="telemetry_zones",
            )
            if selected_zones:
                temperature_view = frame.set_index(time_column)[selected_zones] if time_column else frame[selected_zones]
                st.line_chart(temperature_view)
            else:
                st.info("Select at least one zone to display its temperature trace.")

            if available_pwm or available_rpm:
                st.subheader("Fan command and response")
                fan_numbers = sorted({int(column.split("_")[1]) for column in available_pwm + available_rpm})
                selected_fan = st.selectbox(
                    "Fan", fan_numbers, format_func=lambda value: f"Fan {value}",
                    key="telemetry_fan",
                )
                fan_view = fan_control_series(frame, selected_fan)
                if not fan_view.empty:
                    if time_column:
                        fan_view.index = frame[time_column]
                        fan_view.index.name = "timestamp"
                    command_column = f"fan_{selected_fan}_pwm"
                    response_column = f"fan_{selected_fan}_rpm"
                    left, right = st.columns(2)
                    if command_column in fan_view:
                        with left:
                            st.caption("Commanded PWM (%)")
                            st.line_chart(fan_view[[command_column]])
                    if response_column in fan_view:
                        with right:
                            st.caption("Measured fan speed (RPM)")
                            st.line_chart(fan_view[[response_column]])
                    if command_column in fan_view and response_column in fan_view:
                        st.caption("Aligned command/response samples")
                        st.dataframe(fan_view, use_container_width=True)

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
        elif "model_benchmark_numeric_summary" in metrics and "closed_loop_numeric_summary" in metrics:
            st.markdown("### Final multi-seed evaluation")
            config = metrics.get("experiment", {})
            st.caption(
                f"Simulation-only · seeds={config.get('seeds', [])} · "
                f"model runs/seed={config.get('runs_per_seed', 'n/a')} · "
                f"steps/run={config.get('steps_per_run', 'n/a')}"
            )

            model_summary = metrics["model_benchmark_numeric_summary"]
            st.subheader("Model prediction accuracy across seeds")
            model_rows = stage15_model_rows(model_summary)
            if model_rows:
                model_frame = pd.DataFrame(model_rows)
                st.bar_chart(model_frame.pivot(index="metric", columns="model", values="mean"))
                st.caption("Across-seed variability (population standard deviation)")
                st.bar_chart(
                    model_frame.pivot(
                        index="metric", columns="model", values="population_sd"
                    )
                )
                st.dataframe(model_frame, use_container_width=True)

            ablation_rows = stage15_ablation_rows(model_summary)
            if ablation_rows:
                st.subheader("Fan-lag ablation")
                st.caption("Negative change means removing fan-lag features reduced MAE.")
                ablation_frame = pd.DataFrame(ablation_rows).set_index("model")
                st.bar_chart(ablation_frame[["MAE change without fan lags"]])
                st.caption("Across-seed variability (population standard deviation)")
                st.bar_chart(ablation_frame[["population_sd"]])
                st.dataframe(ablation_frame, use_container_width=True)

            st.subheader("Closed-loop policy comparison across seeds")
            control_summary = metrics["closed_loop_numeric_summary"]
            scenario_rows = stage15_control_rows(control_summary)
            if scenario_rows:
                control_frame = pd.DataFrame(scenario_rows)
                metric_labels = {
                    "mean_maximum_temperature_degC": "Maximum temperature (°C)",
                    "mean_temperature_violation_steps": "Temperature violation steps",
                    "mean_fan_energy_proxy": "Fan-energy proxy",
                }
                selected_metric = st.selectbox(
                    "Closed-loop graph metric",
                    options=list(metric_labels),
                    format_func=lambda value: metric_labels[value],
                    key="stage15_control_metric",
                )
                selected_stat = st.selectbox(
                    "Statistic to plot",
                    options=["mean", "population_sd"],
                    format_func=lambda value: (
                        "Mean across seeds" if value == "mean"
                        else "Population standard deviation across seeds"
                    ),
                    key="stage15_control_statistic",
                )
                selected_frame = control_frame[
                    control_frame["metric"] == selected_metric
                ]
                st.bar_chart(
                    selected_frame.pivot(
                        index="scenario", columns="policy", values=selected_stat
                    )
                )
                st.dataframe(selected_frame, use_container_width=True)

            st.subheader("Evidence limitations")
            st.write(metrics.get("limitations", []))
        else:
            st.error("Unrecognized metrics JSON structure.")
        with st.expander("Raw metrics JSON"):
            st.json(metrics)


with measured_tab:
    st.subheader("Public measured-data model evaluation")
    st.caption(
        "Read-only results from measured public datasets. These are not synthetic simulator scores "
        "and are not measurements from the proposed three-zone enclosure."
    )
    st.info(
        "BMC contains four server-component temperatures and measured fan RPM; it does not provide "
        "a timestamped commanded-PWM history. AAU is a server-room inlet-temperature dataset and "
        "does not contain individual fan RPM. Keep these benchmarks separate."
    )

    release_metrics = load_release_metrics()
    if release_metrics:
        st.markdown("### Improved measured-data model release")
        st.caption(
            "Five repeated run-disjoint outer holdouts. Model selection used grouped cross-validation "
            "inside training runs only. The two datasets are separate tasks; do not compare their raw "
            "error magnitudes directly."
        )
        score_rows = []
        for key, item in release_metrics.get("datasets", {}).items():
            outer = item.get("heldout_outer_splits", {})
            score_rows.append({
                "dataset": item.get("label", key),
                "forecast horizon": item.get("horizon", "n/a"),
                "model": item.get("model", "n/a"),
                "held-out MAE": outer.get("mae_mean"),
                "MAE split SD": outer.get("mae_population_sd"),
                "held-out RMSE": outer.get("rmse_mean"),
                "RMSE split SD": outer.get("rmse_population_sd"),
                "held-out R²": outer.get("r2_mean"),
                "R² split SD": outer.get("r2_population_sd"),
                "MAE reduction vs persistence (%)": outer.get("mae_reduction_vs_persistence_percent"),
                "wins vs persistence": f"{outer.get('wins_vs_persistence', 0)}/{outer.get('split_count', 0)}",
                "error units": item.get("error_unit", "source units"),
            })
        if score_rows:
            st.dataframe(pd.DataFrame(score_rows), use_container_width=True, hide_index=True)
        for key, item in release_metrics.get("datasets", {}).items():
            outer = item.get("heldout_outer_splits", {})
            previous = item.get("previous_model", {})
            st.markdown(f"**{item.get('label', key)} — fit assessment:** {item.get('fit_assessment', 'not recorded')}")
            if previous:
                st.caption(
                    f"Previous model ({previous.get('name', 'baseline')}): "
                    f"MAE {previous.get('mae_mean', float('nan')):.4f}, "
                    f"RMSE {previous.get('rmse_mean', float('nan')):.4f}, "
                    f"R² {previous.get('r2_mean', float('nan')):.3f}. "
                    f"Current model: MAE {outer.get('mae_mean', float('nan')):.4f}, "
                    f"RMSE {outer.get('rmse_mean', float('nan')):.4f}, "
                    f"R² {outer.get('r2_mean', float('nan')):.3f}."
                )
        st.caption(
            "R² is explained variation, not classification accuracy. Standard deviations show variation "
            "across repeated splits, not independent-sample confidence intervals."
        )

    st.subheader("Run the released model on prepared measured telemetry")
    task = st.selectbox(
        "Forecasting task",
        ["BMC ~60 seconds", "AAU next observation"],
        key="improved_measured_task",
    )
    artifact_name = (
        "bmc60_blended_final_model.joblib"
        if task == "BMC ~60 seconds"
        else "aau_extratrees_final_model.joblib"
    )
    model_directory = Path(__file__).resolve().parents[1] / "real_world_thermal" / "model_release"
    model_path = model_directory / artifact_name
    if not model_path.is_file():
        st.info(
            f"To enable live inference, place the released model artifact at "
            f"`real_world_thermal/model_release/{artifact_name}`. "
            "The model files are provided in the improved model evidence package."
        )
    inference_csv = st.file_uploader(
        "Prepared measured transition CSV (not a raw source CSV)",
        type=["csv"],
        key="improved_model_inference_csv",
    )
    st.caption(
        "Use the pipeline's processed BMC component-temperature transitions or AAU inlet-temperature "
        "transitions. The adapter uses current/past measurements within each run and ignores target columns."
    )
    if inference_csv is not None and model_path.is_file():
        if st.button("Run released model", key="run_improved_measured_model"):
            try:
                inference_frame = pd.read_csv(inference_csv)
                prediction_frame = predict_with_released_model(inference_frame, task)
                st.success(f"Generated {len(prediction_frame):,} forecast rows.")
                st.dataframe(prediction_frame, use_container_width=True, hide_index=True)
                st.download_button(
                    "Download forecast CSV",
                    data=prediction_frame.to_csv(index=False).encode("utf-8"),
                    file_name=("bmc60_forecasts.csv" if task == "BMC ~60 seconds" else "aau_next_observation_forecasts.csv"),
                    mime="text/csv",
                    key="download_improved_measured_forecasts",
                )
            except Exception as exc:
                st.error(f"Could not run the released model: {exc}")

    metrics_uploads = st.file_uploader(
        "Upload real_world_pipeline_summary.json or individual dataset metrics.json files",
        type=["json"],
        accept_multiple_files=True,
        key="measured_metrics_json",
    )
    if metrics_uploads:
        documents = []
        all_rows = []
        for uploaded_json in metrics_uploads:
            try:
                document = json.load(uploaded_json)
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                st.error(f"Could not read {uploaded_json.name}: {exc}")
                continue
            documents.append((uploaded_json.name, document))
            all_rows.extend(build_real_world_performance_rows(document, uploaded_json.name))

        if all_rows:
            st.markdown("### Train / grouped-CV / held-out comparison")
            st.dataframe(pd.DataFrame(all_rows), use_container_width=True, hide_index=True)
            st.caption(
                "MAE/RMSE units are dataset-specific: BMC uses processed source units (not calibrated °C), while AAU uses °C. R² measures explained target variation. "
                "For regression there is no single classification-style accuracy percentage."
            )

        for filename, document in documents:
            dataset_items = iter_dataset_metrics(document, filename)
            if dataset_items:
                with st.expander(f"Detailed metrics: {filename}", expanded=len(documents) == 1):
                    for label, metrics_doc in dataset_items:
                        st.markdown(f"#### {label}")
                        test = metrics_doc.get("heldout_test", {})
                        generalization = metrics_doc.get("generalization_analysis", {})
                        diagnosis = generalization.get("fit_diagnosis", {})
                        if not diagnosis:
                            matching = [
                                row for row in all_rows if row["dataset"] == label
                            ]
                            diagnosis_text = matching[0]["diagnosis"] if matching else "not available"
                        else:
                            diagnosis_text = diagnosis.get("classification", "not available")
                        a, b, c, d = st.columns(4)
                        a.metric("Selected model", str(metrics_doc.get("selected_model", "n/a")))
                        b.metric("Held-out MAE", f"{test.get('mae', float('nan')):.4f} °C")
                        c.metric("Held-out RMSE", f"{test.get('rmse', float('nan')):.4f} °C")
                        d.metric("Held-out R²", f"{test.get('r2_uniform_average', float('nan')):.3f}")
                        improvement = metrics_doc.get("heldout_mae_improvement_vs_persistence_percent")
                        if improvement is not None:
                            st.metric("MAE improvement vs zero-change persistence", f"{improvement:.2f}%")
                        st.write(f"**Fit assessment:** {diagnosis_text}")
                        if diagnosis.get("explanation"):
                            st.caption(diagnosis["explanation"])

                        train_mae = metrics_doc.get("train_fit", {}).get("mae")
                        cv_rows = metrics_doc.get("cv", [])
                        best_cv = min(
                            (float(row.get("cv_mae_mean", float("inf"))) for row in cv_rows),
                            default=None,
                        )
                        if train_mae is not None and best_cv is not None and test.get("mae") is not None:
                            compare = pd.DataFrame([
                                {"split": "Training fit (in-sample)", "MAE °C": train_mae},
                                {"split": "Grouped CV (training runs)", "MAE °C": best_cv},
                                {"split": "Held-out runs", "MAE °C": test["mae"]},
                            ]).set_index("split")
                            st.bar_chart(compare)
                        tolerance_rows = tolerance_rate_rows(metrics_doc)
                        if tolerance_rows:
                            st.markdown("**Regression error-tolerance rates (not accuracy):**")
                            tolerance_frame = pd.DataFrame(tolerance_rows)
                            tolerance_frame["within tolerance (%)"] = (
                                100 * tolerance_frame.pop("fraction_within_tolerance")
                            )
                            st.dataframe(tolerance_frame, use_container_width=True, hide_index=True)
                        if cv_rows:
                            st.markdown("**Grouped cross-validation candidate comparison**")
                            st.dataframe(pd.DataFrame(cv_rows), use_container_width=True, hide_index=True)

            elif "horizons_seconds" in document and "results" in document:
                with st.expander(f"Multi-horizon summary: {filename}"):
                    st.dataframe(pd.DataFrame(document.get("results", [])), use_container_width=True, hide_index=True)
            elif "results" in document and "seeds" in document:
                with st.expander(f"Feature-ablation summary: {filename}"):
                    st.caption("Fixed-estimator feature sensitivity; this is not model selection.")
                    st.dataframe(pd.DataFrame(document.get("results", [])), use_container_width=True, hide_index=True)
            else:
                st.warning(f"{filename}: unrecognized measured-data JSON structure.")

    st.divider()
    st.subheader("Explore processed measured telemetry")
    csv_upload = st.file_uploader(
        "Upload a processed BMC, AAU, or enclosure telemetry CSV",
        type=["csv"],
        key="measured_telemetry_csv",
    )
    if csv_upload is None:
        st.caption(
            "Upload bmc_component_temperature_transitions.csv or "
            "aau_inlet_temperature_transitions.csv from the pipeline artifact to inspect a run."
        )
    else:
        measured = pd.read_csv(csv_upload)
        if measured.empty:
            st.warning("The uploaded CSV contains no rows.")
        else:
            run_column = "run_id" if "run_id" in measured.columns else None
            if run_column:
                run_values = sorted(measured[run_column].dropna().astype(str).unique().tolist())
                if run_values:
                    selected_run = st.selectbox(
                        "Independent experiment run",
                        run_values,
                        key="measured_run_selection",
                    )
                    measured = measured[measured[run_column].astype(str) == selected_run].copy()
            time_column = next(
                (column for column in ("timestamp", "timestamp_utc") if column in measured.columns),
                None,
            )
            if time_column:
                measured[time_column] = pd.to_datetime(measured[time_column], errors="coerce", utc=True)
                measured = measured.sort_values(time_column).set_index(time_column)
            temp_columns = measured_temperature_columns(measured.reset_index() if time_column else measured)
            command_columns, rpm_columns = measured_fan_columns(measured.reset_index() if time_column else measured)

            left, middle, right = st.columns(3)
            left.metric("Samples in selected run", f"{len(measured):,}")
            middle.metric("Temperature channels", len(temp_columns))
            right.metric("Measured fan RPM channels", len(rpm_columns))

            selected_temps = st.multiselect(
                "Temperature channels",
                temp_columns,
                default=temp_columns,
                key="measured_temperature_selection",
            )
            if selected_temps:
                st.line_chart(measured[selected_temps])
            if command_columns:
                st.markdown("**Fan command (%)**")
                st.line_chart(measured[command_columns])
            if rpm_columns:
                st.markdown("**Measured fan speed (RPM)**")
                st.line_chart(measured[rpm_columns])
            if not command_columns and rpm_columns:
                st.caption(
                    "This dataset records fan RPM but does not include timestamp-aligned fan commands."
                )
            st.dataframe(measured.reset_index() if time_column else measured, use_container_width=True)
