from __future__ import annotations
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from simulation_engine import SimulationConfig, ThermalSimulator

TEMP = [f"temperature_zone_{i}" for i in range(1, 4)]
RPM = [f"fan_{i}_rpm" for i in range(1, 4)]
LAG = [f"fan_{i}_rpm_lag1" for i in range(1, 4)]
LOAD = [f"workload_zone_{i}" for i in range(1, 4)]
TARGETS = [f"target_delta_temperature_zone_{i}" for i in range(1, 4)]
FEATURES = TEMP + RPM + LAG + LOAD + ["ambient_temperature"]


def _model_path(app_dir: Path, data_root: Path):
    # Prefer the audited, noise-aware filtered model. Retain the original Ridge
    # model as a compatibility fallback for users without the newer artifact.
    choices = [
        app_dir / "dashboard_data/model_audit/thermal_filtered_best.joblib",
        app_dir / "dashboard_data/core/models/thermal_ridge.joblib",
        data_root.parent / "models/thermal_ridge.joblib",
        app_dir / "models/thermal_ridge.joblib",
        app_dir.parent / "models/thermal_ridge.joblib",
    ]
    return next((p for p in choices if p.is_file()), None)


@st.cache_resource(show_spinner=False)
def _load_saved(path: str, modified_ns: int):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bundle = joblib.load(path)
    return bundle, [str(w.message) for w in caught]


@st.cache_resource(show_spinner=False)
def _train_same_ridge(path: str, modified_ns: int):
    df = pd.read_csv(path)
    required = FEATURES + TARGETS + ["run_id"]
    missing = sorted(set(required) - set(df.columns))
    if missing:
        raise ValueError(f"Prepared dataset is missing columns: {missing}")
    df = df.dropna(subset=required)
    if df.run_id.nunique() < 2:
        raise ValueError("At least two independent run_id groups are required.")
    split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, _ = next(split.split(df[FEATURES], df[TARGETS], df.run_id))
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=1.0))])
    model.fit(df.iloc[train_idx][FEATURES], df.iloc[train_idx][TARGETS])
    return {
        "model": model,
        "features": FEATURES,
        "targets": TARGETS,
        "model_name": "legacy_ridge_retrained_from_clean_dataset",
        "temperature_filter_window": 1,
        "workload_alignment": "current_step",
    }, []


def load_model(app_dir: Path, data_root: Path):
    path = _model_path(app_dir, data_root)
    if path:
        bundle, notes = _load_saved(str(path), path.stat().st_mtime_ns)
        model_name = bundle.get("model_name", "legacy Ridge model")
        return bundle, f"{model_name} · {path}", notes
    clean = data_root / "processed/clean_dataset.csv"
    if clean.is_file():
        bundle, notes = _train_same_ridge(str(clean), clean.stat().st_mtime_ns)
        return bundle, f"Ridge retrained from prepared dataset: {clean}", notes
    raise FileNotFoundError(
        "No trained model is available. Download the five-seed model-generalization "
        "artifact so dashboard_data/model_audit/thermal_filtered_best.joblib is present."
    )


def _inputs(step, steps, base_pwm, base_load, fan_profile, load_profile, event_step, magnitude):
    pwm, load = np.array(base_pwm, float), np.array(base_load, float)
    phase = step / max(steps - 1, 1)
    if fan_profile.startswith("Fan ") and "step" in fan_profile and step >= event_step:
        fan = int(fan_profile[4]) - 1
        pwm[fan] = np.clip(pwm[fan] + magnitude, 0, 100)
    elif fan_profile == "All-fan ramp":
        pwm = np.clip(pwm + magnitude * phase, 0, 100)
    elif fan_profile == "Sinusoidal fan modulation":
        pwm = np.clip(pwm + magnitude * np.sin(2*np.pi*phase), 0, 100)

    if load_profile.startswith("Zone ") and "step" in load_profile and step >= event_step:
        zone = int(load_profile[5]) - 1
        load[zone] = np.clip(load[zone] + magnitude/100, 0, 1.5)
    elif load_profile == "All-zone workload ramp":
        load = np.clip(load + magnitude/100 * phase, 0, 1.5)
    elif load_profile == "Sinusoidal workload":
        load = np.clip(load + magnitude/100 * np.sin(2*np.pi*phase), 0, 1.5)
    return pwm, load


def run_model_loop(bundle, steps, seed, ambient, noise, fan_pwm, workloads,
                   failed_fan, fan_profile, load_profile, event_step, magnitude):
    features = list(bundle["features"])
    missing = sorted(set(FEATURES) - set(features))
    if missing:
        raise ValueError(f"Model is missing simulator features: {missing}")

    window = int(bundle.get("temperature_filter_window", 1))
    if window < 1:
        raise ValueError("Model temperature_filter_window must be >= 1.")
    workload_alignment = bundle.get("workload_alignment", "current_step")

    plant = ThermalSimulator(
        seed=int(seed),
        ambient_temperature=float(ambient),
        config=SimulationConfig(sensor_noise_std=float(noise)),
    )
    plant.fault_fan = int(failed_fan) - 1
    plant.fault_status = int(bool(failed_fan))
    history: list[np.ndarray] = []
    records: list[dict] = []

    for step in range(int(steps)):
        pwm, load = _inputs(
            step, int(steps), fan_pwm, workloads, fan_profile, load_profile,
            int(event_step), float(magnitude)
        )
        forecast = [np.nan] * 3
        persistence = [np.nan] * 3

        if len(history) >= window:
            smoothed_current = np.mean(np.vstack(history[-window:]), axis=0)
            previous = records[-1]
            input_load = load if workload_alignment == "next_step" else np.array(
                [previous[f"workload_zone_{i}"] for i in range(1, 4)], dtype=float
            )
            x_values = {}
            for i in range(1, 4):
                x_values[f"temperature_zone_{i}"] = float(smoothed_current[i-1])
                x_values[f"fan_{i}_rpm"] = previous[f"fan_{i}_rpm"]
                x_values[f"fan_{i}_rpm_lag1"] = previous[f"fan_{i}_rpm_lag1"]
                x_values[f"workload_zone_{i}"] = float(input_load[i-1])
            x_values["ambient_temperature"] = float(ambient)
            x = pd.DataFrame([{name: x_values[name] for name in features}], columns=features)
            delta = np.asarray(bundle["model"].predict(x), dtype=float).reshape(-1)
            if delta.size != 3 or not np.all(np.isfinite(delta)):
                raise ValueError("Model must return three finite zone temperature deltas.")
            forecast = [float(smoothed_current[i] + delta[i]) for i in range(3)]
            persistence = [float(smoothed_current[i]) for i in range(3)]

        row = plant.step(pwm, load, requested_pwm=pwm)
        raw_sensor = np.array([row[f"temperature_zone_{i}"] for i in range(1, 4)], dtype=float)
        history.append(raw_sensor)
        smoothed_next = (
            np.mean(np.vstack(history[-window:]), axis=0)
            if len(history) >= window else np.full(3, np.nan)
        )

        for z in range(1, 4):
            row[f"smoothed_temperature_zone_{z}"] = float(smoothed_next[z-1])
            row[f"predicted_temperature_zone_{z}"] = forecast[z-1]
            row[f"persistence_temperature_zone_{z}"] = persistence[z-1]
            row[f"prediction_error_zone_{z}"] = (
                forecast[z-1] - smoothed_next[z-1]
                if np.isfinite(forecast[z-1]) and np.isfinite(smoothed_next[z-1])
                else np.nan
            )
            row[f"persistence_error_zone_{z}"] = (
                persistence[z-1] - smoothed_next[z-1]
                if np.isfinite(persistence[z-1]) and np.isfinite(smoothed_next[z-1])
                else np.nan
            )
        row["model_filter_window"] = window
        row["model_prediction_target"] = (
            "filtered_sensor_temperature" if window > 1 else "raw_sensor_temperature"
        )
        records.append(row)

    frame = pd.DataFrame(records)
    scored = frame.dropna(subset=["predicted_temperature_zone_1"])
    if scored.empty:
        raise RuntimeError(
            f"No forecasts were produced. Run at least {window + 2} steps for a {window}-sample filter."
        )
    errors = np.concatenate([
        scored[f"prediction_error_zone_{z}"].to_numpy(float) for z in range(1, 4)
    ])
    persistence_errors = np.concatenate([
        scored[f"persistence_error_zone_{z}"].to_numpy(float) for z in range(1, 4)
    ])
    metrics = {
        "samples": int(len(scored)),
        "filter_window_samples": window,
        "prediction_target": (
            "next filtered sensor temperature" if window > 1 else "next raw sensor temperature"
        ),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "max_error": float(np.max(np.abs(errors))),
        "persistence_mae": float(np.mean(np.abs(persistence_errors))),
        "tolerance_accuracy": {
            f"within_{tol:.2f}_degC": float(np.mean(np.abs(errors) <= tol))
            for tol in (0.01, 0.02, 0.03, 0.05, 0.10)
        },
        "per_zone": {},
    }
    for z in range(1, 4):
        e = scored[f"prediction_error_zone_{z}"].to_numpy(float)
        metrics["per_zone"][f"Zone {z}"] = {
            "MAE °C": float(np.mean(np.abs(e))),
            "RMSE °C": float(np.sqrt(np.mean(e**2))),
        }
    return frame, plant.fan_effect.copy(), metrics


def render_live_model_lab(app_dir: Path, data_root: Path):
    st.markdown(
        "Change fan commands, zone workloads, ambient temperature and fan faults. "
        "The fitted model forecasts the next temperature state; an independent "
        "simulator supplies the next observation for comparison."
    )
    try:
        bundle, source, notes = load_model(Path(app_dir), Path(data_root))
    except Exception as exc:
        st.error(f"Model unavailable: {exc}")
        st.info(
            "On Windows, install GitHub CLI, run gh auth login, then run "
            "Download_Model_Audit.ps1 from the dashboard folder. The filtered "
            "model is downloaded from the successful five-seed audit workflow."
        )
        return

    window = int(bundle.get("temperature_filter_window", 1))
    model_name = bundle.get("model_name", "Saved Ridge model")
    st.success(f"Model loaded: {model_name}")
    st.caption(source)
    if window > 1:
        st.warning(
            f"This model forecasts the next value of a causal {window}-sample moving-average "
            "temperature signal. Keep hard safety trips and fan interlocks on raw sensor "
            "readings; the smoothing filter can delay detection of abrupt transients."
        )
    for note in notes[:2]:
        st.warning(f"Model compatibility warning: {note}")

    with st.form("live_model_loop_controls"):
        c1, c2, c3 = st.columns(3)
        with c1:
            steps = st.slider("Simulation steps", max(50, window + 2), 1200, 300, 25)
            seed = st.number_input("Random seed", 0, 999999, 42, 1)
            ambient = st.slider("Ambient temperature (°C)", 18.0, 40.0, 26.0, 0.5)
            noise = st.slider("Sensor noise σ (°C)", 0.0, 0.5, 0.12, 0.01)
        with c2:
            pwm = [st.slider(f"Fan {i} PWM (%)", 0, 100, 55, 1, key=f"ml_pwm_{i}") for i in range(1,4)]
            fault = st.selectbox("Injected fan failure", ["None", "Fan 1", "Fan 2", "Fan 3"])
            fan_profile = st.selectbox("Fan profile", [
                "Constant fan commands", "Fan 1 step probe", "Fan 2 step probe",
                "Fan 3 step probe", "All-fan ramp", "Sinusoidal fan modulation"
            ])
        with c3:
            workloads = [st.slider(f"Zone {i} workload", 0.0, 1.5, 0.65, 0.05, key=f"ml_load_{i}") for i in range(1,4)]
            load_profile = st.selectbox("Workload profile", [
                "Constant workloads", "Zone 1 workload step", "Zone 2 workload step",
                "Zone 3 workload step", "All-zone workload ramp", "Sinusoidal workload"
            ])
            event_step = st.slider("Event start step", 0, max(steps-1, 1), min(steps//2, steps-1), 1)
            magnitude = st.slider("Event magnitude", 0.0, 40.0, 15.0, 1.0)
        submitted = st.form_submit_button("Run model-in-the-loop simulation", type="primary")

    if submitted:
        failed = 0 if fault == "None" else int(fault[-1])
        try:
            with st.spinner("Running plant and model inference..."):
                frame, coupling, metrics = run_model_loop(
                    bundle, steps, seed, ambient, noise, pwm, workloads, failed,
                    fan_profile, load_profile, event_step, magnitude
                )
            st.session_state["ml_frame"] = frame
            st.session_state["ml_metrics"] = metrics
            st.session_state["ml_coupling"] = coupling
            st.session_state["ml_window"] = window
            st.session_state["ml_model_name"] = model_name
        except Exception as exc:
            st.error(f"Simulation failed: {exc}")
            return

    frame = st.session_state.get("ml_frame")
    metrics = st.session_state.get("ml_metrics")
    coupling = st.session_state.get("ml_coupling")
    if frame is None or metrics is None:
        st.info("Configure an experiment and select Run model-in-the-loop simulation.")
        return

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Forecast samples", f"{metrics['samples']:,}")
    k2.metric("Model MAE", f"{metrics['mae']:.4f} °C")
    k3.metric("Model RMSE", f"{metrics['rmse']:.4f} °C")
    k4.metric("Maximum error", f"{metrics['max_error']:.4f} °C")
    st.caption(
        f"Persistence baseline MAE: {metrics['persistence_mae']:.4f} °C · "
        f"target: {metrics['prediction_target']} · trailing window: {metrics['filter_window_samples']}"
    )

    series = []
    for z in range(1, 4):
        for prefix, label in (
            ("true_temperature", "Simulator latent plant state"),
            ("temperature", "Raw noisy sensor"),
            ("smoothed_temperature", "Trailing filtered sensor"),
            ("predicted_temperature", "Model forecast"),
            ("persistence_temperature", "Persistence baseline"),
        ):
            col = f"{prefix}_zone_{z}"
            if col in frame:
                series.append(frame[["step", col]].rename(columns={col: "Temperature (°C)"}).assign(
                    Zone=f"Zone {z}", Source=label
                ))
    melted = pd.concat(series, ignore_index=True)
    fig = px.line(
        melted, x="step", y="Temperature (°C)", color="Zone", line_dash="Source",
        title="Forecast of filtered temperature trend vs independent plant response"
    )
    fig.update_layout(template="plotly_dark", height=490)
    st.plotly_chart(fig, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["Forecast errors", "Fan and workload", "Thermal maps"])
    with tab1:
        err = frame.melt(
            id_vars="step",
            value_vars=[f"prediction_error_zone_{z}" for z in range(1, 4)],
            var_name="Zone", value_name="Error (°C)"
        )
        err["Zone"] = err["Zone"].str.extract(r"zone_(\d+)").astype(int).map(lambda n: f"Zone {n}")
        fig = px.line(err, x="step", y="Error (°C)", color="Zone", title="One-step filtered forecast residuals")
        fig.add_hline(y=0, line_dash="dash")
        fig.update_layout(template="plotly_dark", height=350)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(metrics["per_zone"]).T, use_container_width=True)
        st.subheader("Tolerance-based regression accuracy")
        accuracy = pd.DataFrame([
            {"Error tolerance": key.replace("within_", "±").replace("_degC", " °C"),
             "Accuracy (%)": 100 * value}
            for key, value in metrics["tolerance_accuracy"].items()
        ])
        st.dataframe(accuracy, hide_index=True, use_container_width=True)
        at = st.slider("Inspect forecast step", 0, len(frame)-1, min(window + 20, len(frame)-1), key="ml_step_inspect")
        sample = frame.iloc[int(at)]
        for z in range(1, 4):
            st.write(
                f"Zone {z}: model {sample[f'predicted_temperature_zone_{z}']:.3f} °C | "
                f"filtered sensor {sample[f'smoothed_temperature_zone_{z}']:.3f} °C | "
                f"raw sensor {sample[f'temperature_zone_{z}']:.3f} °C | "
                f"latent plant {sample[f'true_temperature_zone_{z}']:.3f} °C"
            )
    with tab2:
        for columns, title in [
            ([f"fan_{i}_pwm" for i in range(1,4)], "Fan PWM commands (%)"),
            ([f"fan_{i}_rpm" for i in range(1,4)], "Fan RPM response"),
            ([f"workload_zone_{i}" for i in range(1,4)], "Zone workloads"),
        ]:
            fig = px.line(frame, x="step", y=columns, title=title)
            fig.update_layout(template="plotly_dark", height=320)
            st.plotly_chart(fig, use_container_width=True)
        fig = px.line(frame, x="step", y="fan_power", title="Simulated fan-power proxy (not measured watts)")
        fig.update_layout(template="plotly_dark", height=290)
        st.plotly_chart(fig, use_container_width=True)
    with tab3:
        heat = frame[[f"true_temperature_zone_{i}" for i in range(1,4)]].T
        heat.index = [f"Zone {i}" for i in range(1,4)]
        fig = px.imshow(heat, aspect="auto", color_continuous_scale="Turbo", title="Plant temperature heatmap")
        fig.update_layout(template="plotly_dark", height=300)
        st.plotly_chart(fig, use_container_width=True)
        coupling_df = pd.DataFrame(coupling, index=[f"Zone {i}" for i in range(1,4)], columns=[f"Fan {i}" for i in range(1,4)])
        fig = px.imshow(coupling_df, text_auto=".3f", color_continuous_scale="RdBu_r", title="Simulator fan-to-zone coupling")
        fig.update_layout(template="plotly_dark", height=320)
        st.plotly_chart(fig, use_container_width=True)

    st.download_button(
        "Download model-in-the-loop run as CSV",
        frame.to_csv(index=False).encode(),
        "cooling_model_in_loop_run.csv",
        "text/csv",
    )
    st.caption(
        "One-step-ahead synthetic model evaluation, not physical hardware telemetry, "
        "MPC actuation or safety certification."
    )
