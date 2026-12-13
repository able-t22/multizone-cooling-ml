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
    choices = [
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
    return {"model": model, "features": FEATURES, "targets": TARGETS}, []


def load_model(app_dir: Path, data_root: Path):
    path = _model_path(app_dir, data_root)
    if path:
        bundle, notes = _load_saved(str(path), path.stat().st_mtime_ns)
        return bundle, f"Saved Ridge model: {path}", notes
    clean = data_root / "processed/clean_dataset.csv"
    if clean.is_file():
        bundle, notes = _train_same_ridge(str(clean), clean.stat().st_mtime_ns)
        return bundle, f"Ridge model retrained from prepared dataset: {clean}", notes
    raise FileNotFoundError(
        "thermal_ridge.joblib was not found. Download the Nightly Research Validation "
        "core artifact; the model should be in dashboard_data/core/models/."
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
    plant = ThermalSimulator(seed=int(seed), ambient_temperature=float(ambient),
                             config=SimulationConfig(sensor_noise_std=float(noise)))
    plant.fault_fan = int(failed_fan) - 1
    plant.fault_status = int(bool(failed_fan))
    records, previous = [], None
    for step in range(int(steps)):
        pwm, load = _inputs(step, int(steps), fan_pwm, workloads,
                            fan_profile, load_profile, int(event_step), float(magnitude))
        forecast = [np.nan] * 3
        persistence = [np.nan] * 3
        if previous is not None:
            x = pd.DataFrame([{name: previous[name] for name in features}], columns=features)
            delta = np.asarray(bundle["model"].predict(x), dtype=float).reshape(-1)
            if delta.size != 3:
                raise ValueError(f"Model returned {delta.size} outputs; expected 3.")
            forecast = [float(previous[TEMP[i]] + delta[i]) for i in range(3)]
            persistence = [float(previous[TEMP[i]]) for i in range(3)]
        row = plant.step(pwm, load, requested_pwm=pwm)
        for z in range(1, 4):
            row[f"predicted_temperature_zone_{z}"] = forecast[z-1]
            row[f"persistence_temperature_zone_{z}"] = persistence[z-1]
            # Training targets are next-step changes in the noisy sensor columns.
            row[f"prediction_error_zone_{z}"] = (
                forecast[z-1] - row[f"temperature_zone_{z}"]
                if np.isfinite(forecast[z-1]) else np.nan
            )
            row[f"persistence_error_zone_{z}"] = (
                persistence[z-1] - row[f"temperature_zone_{z}"]
                if np.isfinite(persistence[z-1]) else np.nan
            )
        records.append(row)
        previous = row
    df = pd.DataFrame(records)
    scored = df.dropna(subset=["predicted_temperature_zone_1"])
    if scored.empty:
        raise RuntimeError("No one-step predictions were produced.")
    errs = np.concatenate([scored[f"prediction_error_zone_{z}"].to_numpy() for z in range(1, 4)])
    persistence_errs = np.concatenate([scored[f"persistence_error_zone_{z}"].to_numpy() for z in range(1, 4)])
    metrics = {
        "samples": len(scored),
        "mae": float(np.mean(np.abs(errs))),
        "rmse": float(np.sqrt(np.mean(errs**2))),
        "max_error": float(np.max(np.abs(errs))),
        "persistence_mae": float(np.mean(np.abs(persistence_errs))),
        "per_zone": {},
    }
    for z in range(1, 4):
        e = scored[f"prediction_error_zone_{z}"].to_numpy()
        metrics["per_zone"][f"Zone {z}"] = {
            "MAE °C": float(np.mean(np.abs(e))),
            "RMSE °C": float(np.sqrt(np.mean(e**2))),
        }
    return df, plant.fan_effect.copy(), metrics


def render_live_model_lab(app_dir: Path, data_root: Path):
    st.markdown(
        "Change fan commands, zone workloads, ambient temperature and fan faults. "
        "The saved Ridge model predicts the next temperature state; an independent "
        "simulator supplies ground truth for comparison."
    )
    try:
        bundle, source, notes = load_model(Path(app_dir), Path(data_root))
    except Exception as exc:
        st.error(f"Model unavailable: {exc}")
        st.info("On Windows, install GitHub CLI, run gh auth login, then execute Download_Research_Data.ps1 from the dashboard folder.")
        return
    st.success("Model loaded and ready for inference.")
    st.caption(source)
    for note in notes[:2]:
        st.warning(f"Model compatibility warning: {note}")

    with st.form("live_model_loop_controls"):
        c1, c2, c3 = st.columns(3)
        with c1:
            steps = st.slider("Simulation steps", 50, 1200, 300, 25)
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
    st.caption(f"Persistence baseline MAE: {metrics['persistence_mae']:.4f} °C")

    melted = frame.melt(
        id_vars="step",
        value_vars=[f"{p}_temperature_zone_{z}" for z in range(1,4) for p in ("true","temperature","predicted","persistence")],
        var_name="Series", value_name="Temperature (°C)"
    )
    melted["Zone"] = melted["Series"].str.extract(r"zone_(\d+)").astype(int).map(lambda n: f"Zone {n}")
    melted["Source"] = melted["Series"].str.extract(r"^(true|temperature|predicted|persistence)")
    melted["Source"] = melted["Source"].map({"true": "Plant truth", "temperature": "Sensor observation", "predicted": "Ridge model forecast", "persistence": "Persistence baseline"})
    fig = px.line(melted, x="step", y="Temperature (°C)", color="Zone", line_dash="Source",
                  title="Model forecast vs independent plant temperature")
    fig.update_layout(template="plotly_dark", height=460)
    st.plotly_chart(fig, use_container_width=True)

    tab1, tab2, tab3 = st.tabs(["Forecast errors", "Fan and workload", "Thermal maps"])
    with tab1:
        err = frame.melt(id_vars="step", value_vars=[f"prediction_error_zone_{z}" for z in range(1,4)],
                         var_name="Zone", value_name="Error (°C)")
        err["Zone"] = err["Zone"].str.extract(r"zone_(\d+)").astype(int).map(lambda n: f"Zone {n}")
        fig = px.line(err, x="step", y="Error (°C)", color="Zone", title="One-step prediction residuals")
        fig.add_hline(y=0, line_dash="dash")
        fig.update_layout(template="plotly_dark", height=350)
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(pd.DataFrame(metrics["per_zone"]).T, use_container_width=True)
        at = st.slider("Inspect forecast step", 0, len(frame)-1, min(100, len(frame)-1), key="ml_step_inspect")
        r = frame.iloc[int(at)]
        for z in range(1,4):
            st.write(f"Zone {z}: forecast {r[f'predicted_temperature_zone_{z}']:.3f} °C | plant {r[f'true_temperature_zone_{z}']:.3f} °C | sensor {r[f'temperature_zone_{z}']:.3f} °C")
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

    st.download_button("Download model-in-the-loop run as CSV", frame.to_csv(index=False).encode(),
                       "cooling_model_in_loop_run.csv", "text/csv")
    st.caption("One-step-ahead synthetic model evaluation, not physical hardware telemetry, MPC actuation or safety certification.")
