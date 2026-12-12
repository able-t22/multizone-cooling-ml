"""Streamlit telemetry-replay dashboard for multi-zone cooling experiments.

Run with: streamlit run dashboard/app.py
Install the optional UI dependency with: pip install -r requirements-dashboard.txt
"""
from __future__ import annotations

import pandas as pd
import streamlit as st


ZONE_COLUMNS = [f"temperature_zone_{i}" for i in range(1, 4)]
FAN_PWM_COLUMNS = [f"fan_{i}_pwm" for i in range(1, 4)]
FAN_RPM_COLUMNS = [f"fan_{i}_rpm" for i in range(1, 4)]


st.set_page_config(page_title="Multi-Zone Cooling Monitor", layout="wide")
st.title("Multi-Zone Cooling Monitor")
st.caption("Experiment telemetry replay · simulation and recorded-data inspection")

uploaded = st.file_uploader("Upload an experiment CSV", type=["csv"])
if uploaded is None:
    st.info("Upload a generated experiment CSV to inspect temperatures, fan telemetry and fault flags.")
    st.stop()

frame = pd.read_csv(uploaded)
available_zones = [column for column in ZONE_COLUMNS if column in frame.columns]
available_pwm = [column for column in FAN_PWM_COLUMNS if column in frame.columns]
available_rpm = [column for column in FAN_RPM_COLUMNS if column in frame.columns]

if not available_zones:
    st.error("The CSV must contain at least one temperature_zone_N column.")
    st.stop()

left, middle, right = st.columns(3)
with left:
    st.metric("Samples", f"{len(frame):,}")
with middle:
    st.metric("Temperature sensors", len(available_zones))
with right:
    fault_count = int((frame["fault_status"] != 0).sum()) if "fault_status" in frame else 0
    st.metric("Fault samples", f"{fault_count:,}")

st.subheader("Zone temperatures")
time_column = "timestamp" if "timestamp" in frame.columns else None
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
        comparison = frame[[matching_zone, selected_prediction]]
        st.line_chart(comparison)
    else:
        st.line_chart(frame[[selected_prediction]])

if "fault_status" in frame:
    st.subheader("Fault events")
    faults = frame.loc[frame["fault_status"] != 0]
    st.dataframe(faults, use_container_width=True)

decision_columns = [column for column in frame.columns if column.startswith("controller_")]
if decision_columns:
    st.subheader("Controller decisions")
    st.dataframe(frame[decision_columns], use_container_width=True)

st.subheader("Raw telemetry")
st.dataframe(frame, use_container_width=True)
