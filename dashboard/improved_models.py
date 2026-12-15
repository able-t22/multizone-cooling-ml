"""Helpers for the improved measured-data model release in the Streamlit dashboard."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRICS_PATH = ROOT / "real_world_thermal" / "improved_model_metrics.json"


def load_release_metrics() -> dict[str, Any]:
    """Load the checked-in scorecard for the improved measured-data models."""
    if not METRICS_PATH.is_file():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def predict_with_released_model(frame: pd.DataFrame, task: str) -> pd.DataFrame:
    """Run a released model on prepared measured transition rows.

    The model artifacts are deliberately loaded from the local model_release folder;
    the dashboard does not unpickle arbitrary user uploads.
    """
    if task == "BMC ~60 seconds":
        from real_world_thermal.model_inference import predict_bmc60
        return predict_bmc60(frame)
    if task == "AAU next observation":
        from real_world_thermal.model_inference import predict_aau_next_observation
        return predict_aau_next_observation(frame)
    raise ValueError("Unknown measured-data model task.")
