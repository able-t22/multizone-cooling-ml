"""Automated real-world thermal telemetry ingestion, training and evaluation.

Run from the repository root:
    python -m real_world_thermal.pipeline --all

Raw third-party datasets are downloaded at runtime and are never committed.
The BMC benchmark uses measured server component temperatures and fan RPM.
The AAU benchmark is a separate facility-level thermal/power dataset without fan RPM.
"""
from __future__ import annotations

import argparse
import copy
import csv
import io
import json
import hashlib
import math
import re
import sys
import tarfile
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.multioutput import MultiOutputRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "outputs"
RAW = Path(__file__).resolve().parent / "data" / "raw"
PROCESSED = Path(__file__).resolve().parent / "data" / "processed"
BMC_FILE_MANIFEST_PATH = Path(__file__).resolve().parent / "bmc_file_manifest.json"

# Pin the BMC repository revision so repeated runs use a stable upstream snapshot.
BMC_REPO = "arealuser/bmcdata"
BMC_COMMIT = "24904fa9a9bac49a3f6f3198bb04e1be5e2707ea"
BMC_README = f"https://raw.githubusercontent.com/{BMC_REPO}/{BMC_COMMIT}/README.md"
BMC_COLLECTOR_PATH = "scripts/controller/fetchbmc.py"
BMC_COLLECTOR_BLOB_SHA = "f5e0318a1c2cf547c2205f6255a761707455e826"
BMC_SCALE_TRANSFORM = "round(Value * 10**Scale, 2)"
AAU_RECORD_ID = "24831920"
AAU_RECORD_URL = f"https://zenodo.org/api/records/{AAU_RECORD_ID}"
# The official Zenodo landing page identifies the current v2 AAU archive and
# publishes this MD5 checksum. It permits integrity-checked download even when
# the record-metadata API is temporarily unavailable.
AAU_RECORD_VERSION_FALLBACK = "v2"
AAU_RECORD_TITLE_FALLBACK = (
    "Dataset for Field Validation of KPI-Informed Energy Efficiency "
    "Improvements in Two Small Data Centers"
)
AAU_ARCHIVE_NAME = "AAU.tar.xz"
AAU_ARCHIVE_MD5 = "e5b90aaaee89edcc7c7382937e5ad66e"
AAU_ARCHIVE_URLS = (
    f"https://zenodo.org/records/{AAU_RECORD_ID}/files/{AAU_ARCHIVE_NAME}?download=1",
    f"https://zenodo.org/api/records/{AAU_RECORD_ID}/files/{AAU_ARCHIVE_NAME}/content",
)

BMC_ZONES = ["Cpu1_Temp", "Cpu2_Temp", "Chipset_Temp", "Chipset2_Temp"]
BMC_FANS = ["FAN1", "FAN2", "FAN3", "FAN4"]
BMC_TEMPERATURE_COLUMNS = (
    BMC_ZONES + ["Inlet_Temp", "Outlet_Temp", "IO_Outlet_Temp", "PSU1_Inlet", "PSU2_Inlet"]
)
BMC_POWER_COLUMNS = ["PSU1_Total_Power", "PSU2_Total_Power"]
BMC_VOLTAGE_COLUMNS = ["PSU1_VIN", "PSU2_VIN"]
BMC_CURRENT_COLUMNS = ["PSU1_CIN", "PSU2_CIN"]
BMC_UNIT_AUDIT_COLUMNS = (
    BMC_TEMPERATURE_COLUMNS + BMC_POWER_COLUMNS + BMC_VOLTAGE_COLUMNS + BMC_CURRENT_COLUMNS
)
BMC_HISTORY_FEATURES = (
    ["previous_interval_seconds"] +
    [f"previous_delta_{column}" for column in BMC_ZONES]
)
BMC_EXTENDED_HISTORY_FEATURES = (
    ["previous_two_step_interval_seconds"] +
    [f"previous_delta_{column}" for column in BMC_FANS] +
    [f"previous_slope_{column}" for column in BMC_ZONES + BMC_FANS] +
    [f"previous_two_step_delta_{column}" for column in BMC_ZONES + BMC_FANS] +
    [f"previous_two_step_slope_{column}" for column in BMC_ZONES + BMC_FANS]
)
BMC_NUMERIC_CANDIDATES = (
    BMC_ZONES + BMC_FANS + [f"{c}_lag1" for c in BMC_FANS] +
    ["Inlet_Temp", "Outlet_Temp", "IO_Outlet_Temp",
     "PSU1_FAN", "PSU2_FAN", "PSU1_Inlet", "PSU2_Inlet",
     "PSU1_Total_Power", "PSU2_Total_Power", "PSU1_VIN", "PSU2_VIN",
     "PSU1_CIN", "PSU2_CIN", "workload_vm_count"] +
    BMC_HISTORY_FEATURES + BMC_EXTENDED_HISTORY_FEATURES
)
BMC_CATEGORICAL = ["fan_mode", "governor", "workload_label"]
AAU_FEATURES = [
    "Inlet Temp. Avg.", "Outlet Temp. Avg.", "Cooling Supply Avg.",
    "Cooling Return Avg.", "PIT", "PDC"
]
AAU_HISTORY_FEATURES = (
    ["previous_interval_seconds"] +
    [f"previous_delta_{column}" for column in AAU_FEATURES]
)
AAU_EXTENDED_HISTORY_FEATURES = (
    ["previous_two_step_interval_seconds"] +
    [f"previous_slope_{column}" for column in AAU_FEATURES] +
    [f"previous_two_step_delta_{column}" for column in AAU_FEATURES] +
    [f"previous_two_step_slope_{column}" for column in AAU_FEATURES]
)
AAU_TARGET = ["target_delta_inlet_temperature"]

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "multizone-cooling-real-world-research/1.0"})


def _get(url: str, *, timeout: int = 90, attempts: int = 4) -> requests.Response:
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            response = SESSION.get(url, timeout=timeout)
            response.raise_for_status()
            return response
        except requests.HTTPError as exc:
            # A missing file in a pinned source manifest is definitive; do not
            # retry it four times. The caller records and skips only 404s.
            if exc.response is not None and exc.response.status_code == 404:
                raise
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
        except Exception as exc:
            last_error = exc
            if attempt + 1 < attempts:
                time.sleep(2 ** attempt)
    raise RuntimeError(f"Download failed after {attempts} attempts: {url}: {last_error}")


def parse_bmc_inventory(readme_text: str) -> dict[str, dict[str, str]]:
    """Read run-level fan/workload metadata from the upstream README table."""
    metadata: dict[str, dict[str, str]] = {}
    in_inventory = False
    for line in readme_text.splitlines():
        if "Dataset Inventory" in line:
            in_inventory = True
            continue
        if in_inventory and line.startswith("## ") and "Dataset Inventory" not in line:
            break
        if not in_inventory or ".csv" not in line or not line.strip().startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if len(cells) < 4 or not re.fullmatch(r"\d{12}\.csv", cells[0]):
            continue
        metadata[cells[0]] = {
            "fan_mode": cells[1] or "unknown",
            "governor": cells[2] or "unknown",
            "workload_label": cells[3] or "unknown",
        }
    return metadata


def _git_blob_sha1(content: bytes) -> str:
    """Return the canonical Git blob SHA-1 for a file payload."""
    header = f"blob {len(content)}\0".encode("ascii")
    return hashlib.sha1(header + content).hexdigest()


def download_bmc_dataset(*, max_files: int = 0, refresh: bool = False) -> tuple[Path, dict[str, Any]]:
    """Download the exact CSV file set pinned by the upstream Git tree manifest."""
    target = RAW / "bmc"
    target.mkdir(parents=True, exist_ok=True)
    readme = _get(BMC_README).text
    inventory = parse_bmc_inventory(readme)

    manifest = json.loads(BMC_FILE_MANIFEST_PATH.read_text(encoding="utf-8"))
    if manifest.get("source_commit") != BMC_COMMIT:
        raise RuntimeError(
            "BMC file manifest source_commit does not match BMC_COMMIT; "
            "refusing to mix upstream revisions."
        )
    if manifest.get("source_repository") != f"https://github.com/{BMC_REPO}":
        raise RuntimeError("BMC file manifest belongs to an unexpected repository.")
    entries = manifest.get("files", [])
    if not entries:
        raise RuntimeError("Pinned BMC Git-tree file manifest contains no CSV files.")
    if len({entry.get("name") for entry in entries}) != len(entries):
        raise RuntimeError("Pinned BMC Git-tree file manifest contains duplicate names.")
    if any(
        not re.fullmatch(r"\d{12}\.csv", str(entry.get("name", "")))
        or not isinstance(entry.get("size_bytes"), int)
        or entry["size_bytes"] <= 0
        or not re.fullmatch(r"[0-9a-f]{40}", str(entry.get("git_blob_sha", "")))
        for entry in entries
    ):
        raise RuntimeError("Pinned BMC Git-tree manifest contains invalid file metadata.")

    if max_files > 0:
        entries = entries[:max_files]

    downloaded, skipped, bytes_total = [], [], 0
    file_manifest = []
    for entry in entries:
        name = entry["name"]
        expected_size = int(entry["size_bytes"])
        expected_sha = entry["git_blob_sha"]
        destination = target / name

        cached_ok = False
        if destination.exists() and not refresh:
            cached = destination.read_bytes()
            cached_ok = (
                len(cached) == expected_size
                and _git_blob_sha1(cached) == expected_sha
            )
            if cached_ok:
                skipped.append(name)
                bytes_total += len(cached)

        if not cached_ok:
            url = f"https://raw.githubusercontent.com/{BMC_REPO}/{BMC_COMMIT}/data/{name}"
            response = _get(url)
            payload = response.content
            if len(payload) != expected_size:
                raise RuntimeError(
                    f"Pinned BMC file size mismatch for {name}: "
                    f"expected {expected_size}, received {len(payload)}."
                )
            actual_sha = _git_blob_sha1(payload)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"Pinned BMC Git blob SHA mismatch for {name}: "
                    f"expected {expected_sha}, received {actual_sha}."
                )
            destination.write_bytes(payload)
            downloaded.append(name)
            bytes_total += len(payload)

        file_manifest.append(name)

    metadata_path = target / "upstream_inventory.json"
    metadata_path.write_text(json.dumps({
        "source_repository": f"https://github.com/{BMC_REPO}",
        "source_commit": BMC_COMMIT,
        "license": "MIT (upstream repository license; retain attribution)",
        "readme_inventory": inventory,
        "files": file_manifest,
        "file_manifest_source": BMC_FILE_MANIFEST_PATH.name,
        "file_manifest_git_tree": manifest.get("manifest_source"),
        "readme_inventory_count": manifest.get("readme_inventory_count"),
        "readme_entries_not_in_tree": manifest.get("readme_entries_not_in_tree", []),
        "tree_entries_missing_readme_metadata": manifest.get(
            "tree_entries_missing_readme_metadata", []
        ),
        "file_sha_and_size_verified": True,
        "github_contents_api_used": False,
    }, indent=2), encoding="utf-8")

    return target, {
        "source": f"https://github.com/{BMC_REPO}",
        "commit": BMC_COMMIT,
        "files_available_at_pinned_commit": len(file_manifest),
        "files_downloaded_this_run": len(downloaded),
        "files_reused_from_verified_cache": len(skipped),
        "downloaded_bytes_or_cached_bytes": bytes_total,
        "readme_inventory_entries": len(inventory),
        "readme_entries_not_in_tree": manifest.get("readme_entries_not_in_tree", []),
        "tree_entries_missing_readme_metadata": manifest.get(
            "tree_entries_missing_readme_metadata", []
        ),
        "manifest_source": BMC_FILE_MANIFEST_PATH.name,
        "manifest_file_count": int(manifest.get("file_count", len(entries))),
        "github_contents_api_used": False,
        "collector_source": f"https://github.com/{BMC_REPO}/blob/{BMC_COMMIT}/{BMC_COLLECTOR_PATH}",
        "collector_blob_sha": BMC_COLLECTOR_BLOB_SHA,
        "collector_scale_transform": BMC_SCALE_TRANSFORM,
        "collector_persists_original_scale_metadata": False,
        "license": "MIT; cite the upstream repository and dataset paper in research outputs",
    }

def _workload_vm_count(label: str) -> float:
    match = re.search(r"(\d+)\s*VMs?", label, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    if "idle" in label.lower():
        return 0.0
    return float("nan")


def _fan_mode_value(label: str) -> float:
    """Return the recorded numeric setting; the categorical mode stays separate."""
    match = re.search(r"(\d+(?:\.\d+)?)\s*/\s*255", label)
    if match:
        return 100.0 * float(match.group(1)) / 255.0
    match = re.search(r"\bPID\s+(\d+(?:\.\d+)?)", label, flags=re.IGNORECASE)
    if match:
        return float(match.group(1))
    return float("nan")


def read_bmc_export(path: Path) -> pd.DataFrame:
    """Read only BMC rows from mixed InfluxDB exports.

    Some exports contain host/VM records whose row widths differ from the
    BMC schema. Filter BMC rows with csv.reader before constructing a
    DataFrame, so unrelated telemetry row shapes cannot invalidate BMC data.
    """
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for _ in range(3):
            next(reader, None)
        header = next(reader, None)
        if not header:
            raise ValueError(f"{path.name}: missing InfluxDB CSV header")
        header = [str(column).strip() for column in header]
        if "device_id" not in header or "_time" not in header:
            raise ValueError(f"{path.name}: expected InfluxDB device_id and _time columns")
        device_index = header.index("device_id")
        rows = []
        short_rows = 0
        long_rows = 0
        for row in reader:
            if not row or device_index >= len(row):
                continue
            if str(row[device_index]).strip().lower() != "bmc":
                continue
            if len(row) < len(header):
                short_rows += 1
                row = row + [""] * (len(header) - len(row))
            elif len(row) > len(header):
                long_rows += 1
                row = row[:len(header)]
            rows.append(row)
    frame = pd.DataFrame(rows, columns=header)
    frame.attrs["bmc_short_rows_padded"] = short_rows
    frame.attrs["bmc_long_rows_truncated"] = long_rows
    if frame.empty:
        return frame
    frame["timestamp"] = pd.to_datetime(frame["_time"], errors="coerce", utc=True)
    frame = frame.dropna(subset=["timestamp"]).sort_values("timestamp")
    frame = frame.drop_duplicates(subset=["timestamp"], keep="last")
    return frame.reset_index(drop=True)


def _normalise_bmc_sensor_scales(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Apply an auditable magnitude heuristic to already-scaled BMC exports.

    The pinned upstream collector reads OpenBMC /xyz/openbmc_project/sensors/enumerate
    and stores round(Value * 10**Scale, 2) in InfluxDB. It does not store the original
    per-reading Scale in the Influx line protocol, so the exported CSV cannot exactly
    reconstruct it. Run-wise divisors below are inferred from the exported magnitude
    and broad engineering ranges. They are not a substitute for original BMC metadata.
    """
    normalised = frame.copy()
    scales: dict[str, Any] = {
        "source_collector": f"https://github.com/{BMC_REPO}/blob/{BMC_COMMIT}/{BMC_COLLECTOR_PATH}",
        "source_collector_blob_sha": BMC_COLLECTOR_BLOB_SHA,
        "source_scale_transform_before_export": BMC_SCALE_TRANSFORM,
        "original_scale_metadata_in_csv": False,
        "divisors_are_inferred": True,
    }

    core = normalised[[c for c in BMC_ZONES if c in normalised]].apply(
        pd.to_numeric, errors="coerce"
    )
    core_median = float(core.stack().median()) if not core.empty else float("nan")
    temperature_divisor = 1000.0 if np.isfinite(core_median) and core_median > 1000.0 else 1.0
    for column in BMC_TEMPERATURE_COLUMNS:
        if column in normalised.columns:
            normalised[column] = pd.to_numeric(normalised[column], errors="coerce") / temperature_divisor
    scales["temperature_divisor"] = temperature_divisor

    for column in BMC_POWER_COLUMNS:
        if column in normalised.columns:
            median = pd.to_numeric(normalised[column], errors="coerce").median()
            divisor = 1_000_000.0 if pd.notna(median) and median > 100_000.0 else 1.0
            normalised[column] = pd.to_numeric(normalised[column], errors="coerce") / divisor
            scales[f"{column}_divisor"] = divisor
    for column in BMC_VOLTAGE_COLUMNS:
        if column in normalised.columns:
            median = pd.to_numeric(normalised[column], errors="coerce").median()
            divisor = 1000.0 if pd.notna(median) and median > 1000.0 else 1.0
            normalised[column] = pd.to_numeric(normalised[column], errors="coerce") / divisor
            scales[f"{column}_divisor"] = divisor
    for column in BMC_CURRENT_COLUMNS:
        if column in normalised.columns:
            median = pd.to_numeric(normalised[column], errors="coerce").median()
            divisor = 1000.0 if pd.notna(median) and median > 10.0 else 1.0
            normalised[column] = pd.to_numeric(normalised[column], errors="coerce") / divisor
            scales[f"{column}_divisor"] = divisor

    return normalised, scales


def add_future_horizon_targets(
    frame: pd.DataFrame,
    zones: list[str],
    *,
    horizon_seconds: float,
    tolerance_seconds: float,
) -> pd.DataFrame:
    """Add first-observation-after-horizon targets without datetime-unit assumptions."""
    result = frame.copy()
    time_index = pd.DatetimeIndex(result["timestamp"])
    target_times = time_index + pd.to_timedelta(horizon_seconds, unit="s")
    future_index = np.asarray(time_index.searchsorted(target_times, side="left"), dtype=int)
    positions = np.arange(len(result))
    future_exists = future_index < len(result)
    actual_horizon = np.full(len(result), np.nan, dtype=float)
    valid_positions = positions[future_exists]
    if len(valid_positions):
        actual_horizon[valid_positions] = (
            time_index.take(future_index[valid_positions])
            - time_index.take(valid_positions)
        ).total_seconds()
    maximum_horizon = float(horizon_seconds) + float(tolerance_seconds)
    horizon_valid = (
        future_exists
        & (actual_horizon >= float(horizon_seconds))
        & (actual_horizon <= maximum_horizon)
    )
    result[f"target_{int(horizon_seconds)}s_actual_interval_seconds"] = actual_horizon
    for zone in zones:
        target = np.full(len(result), np.nan, dtype=float)
        valid = positions[horizon_valid]
        values = result[zone].to_numpy(dtype=float)
        target[valid] = values[future_index[valid]] - values[valid]
        result[f"target_delta_{int(horizon_seconds)}s_{zone}"] = target
    return result


def prepare_bmc_run(path: Path, metadata: dict[str, str]) -> pd.DataFrame:
    """Create one file/run of real measured component-temperature transitions."""
    frame = read_bmc_export(path)
    if frame.empty:
        return pd.DataFrame()
    missing = [c for c in BMC_ZONES + BMC_FANS + ["Inlet_Temp"] if c not in frame.columns]
    if missing:
        raise ValueError(f"{path.name}: required BMC measurements absent: {missing}")

    numeric_sources = list(dict.fromkeys(BMC_NUMERIC_CANDIDATES + ["IO_Outlet_Temp"]))
    for column in numeric_sources:
        if column not in frame.columns:
            frame[column] = np.nan
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    # Preserve the numeric values exactly as exported by InfluxDB before
    # applying inferred engineering-unit divisors. These columns are audit-only
    # and are deliberately excluded from model feature lists.
    raw_export_columns = []
    for column in BMC_UNIT_AUDIT_COLUMNS:
        if column in frame.columns:
            audit_column = f"source_export_{column}"
            frame[audit_column] = frame[column].copy()
            raw_export_columns.append(audit_column)

    frame, unit_scales = _normalise_bmc_sensor_scales(frame)
    frame = frame.dropna(subset=BMC_ZONES + BMC_FANS + ["Inlet_Temp"]).copy()
    if len(frame) < 4:
        return pd.DataFrame()

    # History features use only measurements already observed at the current
    # timestamp. The forward target interval is deliberately not a predictor.
    frame["previous_interval_seconds"] = (
        frame["timestamp"] - frame["timestamp"].shift(1)
    ).dt.total_seconds()
    frame["previous_two_step_interval_seconds"] = (
        frame["timestamp"] - frame["timestamp"].shift(2)
    ).dt.total_seconds()
    valid_previous_interval = frame["previous_interval_seconds"].where(
        frame["previous_interval_seconds"] > 0
    )
    valid_two_step_interval = frame["previous_two_step_interval_seconds"].where(
        frame["previous_two_step_interval_seconds"] > 0
    )
    for sensor in BMC_ZONES + BMC_FANS:
        previous_delta = frame[sensor].diff()
        if sensor in BMC_ZONES:
            frame[f"previous_delta_{sensor}"] = previous_delta
        else:
            frame[f"previous_delta_{sensor}"] = previous_delta
        frame[f"previous_slope_{sensor}"] = previous_delta / valid_previous_interval
        previous_two_step_delta = frame[sensor].diff(2)
        frame[f"previous_two_step_delta_{sensor}"] = previous_two_step_delta
        frame[f"previous_two_step_slope_{sensor}"] = (
            previous_two_step_delta / valid_two_step_interval
        )

    run_meta = metadata.get(path.name, {})
    fan_mode = run_meta.get("fan_mode", "unknown")
    workload = run_meta.get("workload_label", "unknown")
    governor = run_meta.get("governor", "unknown")
    frame["run_id"] = path.stem
    frame["source_file"] = path.name
    frame["fan_mode"] = fan_mode
    frame["governor"] = governor
    frame["workload_label"] = workload
    frame["workload_vm_count"] = _workload_vm_count(workload)
    # PWM percentages and PID set-points have different physical meanings.
    # Keep fan_mode categorical; do not collapse them into one numeric feature.
    frame["temperature_export_divisor"] = unit_scales["temperature_divisor"]
    frame["unit_normalization_json"] = json.dumps(unit_scales, sort_keys=True)

    for fan in BMC_FANS:
        frame[f"{fan}_lag1"] = frame[fan].shift(1)

    next_times = frame["timestamp"].shift(-1)
    frame["target_interval_seconds"] = (next_times - frame["timestamp"]).dt.total_seconds()
    for zone in BMC_ZONES:
        frame[f"target_delta_{zone}"] = frame[zone].shift(-1) - frame[zone]

    frame = add_future_horizon_targets(frame, BMC_ZONES, horizon_seconds=60.0, tolerance_seconds=30.0)

    target_columns = [f"target_delta_{zone}" for zone in BMC_ZONES]
    frame = frame.dropna(subset=target_columns + [f"{fan}_lag1" for fan in BMC_FANS])
    # Keep transitions comparable: long telemetry gaps are not the same
    # prediction horizon as the normal ~10–13 second BMC sampling cadence.
    frame = frame[frame["target_interval_seconds"].between(0.1, 60.0)]
    keep = list(dict.fromkeys(
        ["timestamp", "run_id", "source_file", "fan_mode", "governor",
         "workload_label", "workload_vm_count", "temperature_export_divisor",
         "unit_normalization_json", "target_interval_seconds",
         "target_60s_actual_interval_seconds"] +
        [c for c in BMC_NUMERIC_CANDIDATES if c in frame.columns] +
        raw_export_columns +
        target_columns + [f"target_delta_60s_{zone}" for zone in BMC_ZONES]
    ))
    result = frame[keep].reset_index(drop=True)
    if not result.columns.is_unique:
        raise RuntimeError(f"{path.name}: duplicate column names remain after preparation")
    return result


def prepare_bmc_dataset(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    inventory_path = raw_dir / "upstream_inventory.json"
    inventory_metadata = json.loads(inventory_path.read_text(encoding="utf-8")) if inventory_path.exists() else {}
    inventory = inventory_metadata.get("readme_inventory", inventory_metadata.get("inventory", {}))
    all_runs, skipped, file_audit = [], [], []
    source_files = sorted(raw_dir.glob("*.csv"))
    for path in source_files:
        try:
            raw_bmc = read_bmc_export(path)
            run = prepare_bmc_run(path, inventory)
            row = {
                "file": path.name,
                "raw_bmc_rows": int(len(raw_bmc)),
                "prepared_transitions": int(len(run)),
                "status": "included" if len(run) else "skipped",
            }
            if len(run):
                all_runs.append(run)
            else:
                row["reason"] = "no usable transitions after required-sensor and adjacent-sample filtering"
                skipped.append({"file": path.name, "reason": row["reason"]})
            file_audit.append(row)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            skipped.append({"file": path.name, "reason": reason})
            file_audit.append({
                "file": path.name, "raw_bmc_rows": None,
                "prepared_transitions": 0, "status": "error", "reason": reason,
            })
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "source_files_seen": len(source_files),
        "files_included": len(all_runs),
        "files_skipped_or_failed": len(skipped),
        "file_audit": file_audit,
        "skipped_files": skipped,
    }
    (processed_dir / "bmc_preparation_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if not all_runs:
        raise RuntimeError(
            "No usable BMC runs were prepared. See bmc_preparation_audit.json for per-file reasons."
        )
    dataset = pd.concat(all_runs, ignore_index=True)
    dataset = dataset.sort_values(["run_id", "timestamp"]).reset_index(drop=True)
    dataset.to_csv(processed_dir / "bmc_component_temperature_transitions.csv", index=False)
    run_summary = dataset.groupby("run_id").size()
    intervals = dataset["target_interval_seconds"].dropna()
    unit_scales_by_run = {
        str(run_id): json.loads(group["unit_normalization_json"].iloc[0])
        for run_id, group in dataset.groupby("run_id", sort=True)
    }
    temperature_divisor_counts = {
        str(key): int(value)
        for key, value in dataset.groupby("run_id")["temperature_export_divisor"].first().value_counts().sort_index().items()
    }
    metadata = {
        "source_files_seen": len(source_files),
        "rows": int(len(dataset)),
        "independent_runs": int(dataset["run_id"].nunique()),
        "files_included": int(len(all_runs)),
        "unit_normalization_method": "run-wise magnitude heuristic; original OpenBMC Scale is not present in exported CSV",
        "unit_scale_provenance": {
            "collector_source": f"https://github.com/{BMC_REPO}/blob/{BMC_COMMIT}/{BMC_COLLECTOR_PATH}",
            "collector_blob_sha": BMC_COLLECTOR_BLOB_SHA,
            "collector_transform": BMC_SCALE_TRANSFORM,
            "scale_metadata_retained_in_export": False,
            "normalization_divisors_are_inferred": True,
            "raw_export_columns_preserved": [f"source_export_{column}" for column in BMC_UNIT_AUDIT_COLUMNS],
            "engineering_note": "Confirm original per-sensor Scale and ReadingUnits against the BMC before using these inferred values for hardware engineering.",
        },
        "temperature_export_divisor_run_counts": temperature_divisor_counts,
        "unit_scales_by_run": unit_scales_by_run,
        "files_skipped": skipped,
        "median_sample_interval_seconds": float(intervals.median()),
        "p10_sample_interval_seconds": float(intervals.quantile(0.10)),
        "p90_sample_interval_seconds": float(intervals.quantile(0.90)),
        "rows_per_run_min": int(run_summary.min()),
        "rows_per_run_median": float(run_summary.median()),
        "rows_per_run_max": int(run_summary.max()),
        "zones": BMC_ZONES,
        "fan_sensors": BMC_FANS,
        "target_definition": "next observed BMC sample temperature minus current BMC sample temperature; °C per recorded transition",
        "additional_horizon_target": "first observed temperature at or after 60 seconds from current sample, accepted only for actual horizons between 60 and 90 seconds; °C",
        "rows_with_valid_60s_horizon": int(dataset.dropna(subset=[f"target_delta_60s_{zone}" for zone in BMC_ZONES]).shape[0]),
        "zone_interpretation": "CPU/chipset component sensors within one measured server, not three independent enclosure zones",
        "preparation_audit": str(processed_dir / "bmc_preparation_audit.json"),
    }
    return dataset, metadata


def download_aau_dataset(*, refresh: bool = False) -> tuple[Path, dict[str, Any]]:
    """Download, checksum-verify and safely unpack the AAU field archive.

    Zenodo's record API can intermittently return gateway errors. In that case
    the current v2 landing-page metadata provides a pinned MD5 fallback, so a
    direct archive download can still be verified instead of silently skipped.
    """
    target = RAW / "aau_field"
    target.mkdir(parents=True, exist_ok=True)
    archive = target / AAU_ARCHIVE_NAME

    record: dict[str, Any] = {}
    metadata_error: str | None = None
    metadata_source = "Zenodo record API"
    file_info: dict[str, Any] = {}
    try:
        record = _get(AAU_RECORD_URL, timeout=45, attempts=2).json()
        file_info = next(
            (item for item in record.get("files", [])
             if item.get("key") == AAU_ARCHIVE_NAME),
            {},
        )
        if not file_info:
            raise RuntimeError(
                f"Zenodo record {AAU_RECORD_ID} does not list {AAU_ARCHIVE_NAME}"
            )
    except Exception as exc:
        metadata_error = f"{type(exc).__name__}: {exc}"
        metadata_source = "pinned Zenodo v2 landing-page metadata fallback"
        file_info = {
            "key": AAU_ARCHIVE_NAME,
            "checksum": f"md5:{AAU_ARCHIVE_MD5}",
            "size": None,
        }

    checksum_text = str(file_info.get("checksum") or "")
    if ":" in checksum_text:
        checksum_algorithm, expected_checksum = checksum_text.split(":", 1)
        checksum_algorithm = checksum_algorithm.lower().strip()
        expected_checksum = expected_checksum.lower().strip()
    else:
        checksum_algorithm, expected_checksum = "md5", AAU_ARCHIVE_MD5
    if checksum_algorithm not in {"md5", "sha256"}:
        raise RuntimeError(
            f"Unsupported Zenodo checksum algorithm: {checksum_algorithm!r}"
        )

    def archive_matches(path: Path) -> bool:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        digest = hashlib.new(checksum_algorithm, path.read_bytes()).hexdigest()
        return digest.lower() == expected_checksum

    cache_valid = archive_matches(archive)
    downloaded_from: str | None = None
    if refresh or not cache_valid:
        download_errors: list[str] = []
        downloaded = False
        for url in AAU_ARCHIVE_URLS:
            try:
                response = _get(url, timeout=180, attempts=2)
                payload = response.content
                digest = hashlib.new(checksum_algorithm, payload).hexdigest()
                if digest.lower() != expected_checksum:
                    raise RuntimeError(
                        f"checksum mismatch ({checksum_algorithm}): "
                        f"expected {expected_checksum}, received {digest}"
                    )
                temporary = archive.with_suffix(archive.suffix + ".part")
                temporary.write_bytes(payload)
                temporary.replace(archive)
                downloaded_from = url
                downloaded = True
                break
            except Exception as exc:
                download_errors.append(f"{url}: {type(exc).__name__}: {exc}")
        if not downloaded:
            raise RuntimeError(
                "Unable to obtain an integrity-verified AAU archive. "
                + " | ".join(download_errors)
            )
    elif not checksum_text:
        # The fallback checksum is always populated above; this branch is kept
        # defensive so provenance cannot claim a checksum that was not checked.
        raise RuntimeError("AAU archive checksum was not available")

    if not archive_matches(archive):
        raise RuntimeError("AAU archive failed its post-download checksum verification")

    extracted = target / "extracted"
    extracted.mkdir(exist_ok=True)
    # Clear only this generated extraction directory to prevent stale files.
    for existing in extracted.iterdir():
        if existing.is_file():
            existing.unlink()
        elif existing.is_dir():
            import shutil
            shutil.rmtree(existing)

    archive_members: list[str] = []
    extracted_files: list[str] = []
    seen_basenames: set[str] = set()
    total_unpacked = 0
    # Dataset documentation describes CSV files, but file extensions are not
    # guaranteed by archive packaging; inspect/extract regular files safely.
    with tarfile.open(archive, mode="r:xz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            archive_members.append(member.name)
            basename = Path(member.name).name
            if not basename or basename in {".", ".."}:
                continue
            if basename in seen_basenames:
                raise RuntimeError(
                    f"AAU archive contains duplicate basenames: {basename}"
                )
            seen_basenames.add(basename)
            total_unpacked += int(member.size)
            if total_unpacked > 256 * 1024 * 1024:
                raise RuntimeError("AAU archive exceeds the 256 MiB extraction safety limit")
            suffix = Path(basename).suffix.lower()
            if suffix not in {".csv", ".txt"}:
                basename = basename + ".csv"
            source = tar.extractfile(member)
            if source is None:
                continue
            destination = extracted / basename
            destination.write_bytes(source.read())
            extracted_files.append(basename)

    if not extracted_files:
        raise RuntimeError("Verified AAU archive contained no extractable CSV/TXT files")

    metadata = record.get("metadata", {})
    return extracted, {
        "source": f"https://zenodo.org/records/{AAU_RECORD_ID}",
        "doi": record.get("doi", "10.5281/zenodo.24831920"),
        "record_title": metadata.get("title", AAU_RECORD_TITLE_FALLBACK),
        "version": metadata.get("version", AAU_RECORD_VERSION_FALLBACK),
        "archive": AAU_ARCHIVE_NAME,
        "archive_size_bytes": int(archive.stat().st_size),
        "license": metadata.get("license", {}).get("id", "CC-BY-4.0"),
        "archive_members": archive_members,
        "extracted_files": extracted_files,
        "checksum_algorithm": checksum_algorithm,
        "expected_checksum": expected_checksum,
        "checksum_verified": True,
        "metadata_source": metadata_source,
        "metadata_error": metadata_error,
        "downloaded_from": downloaded_from,
        "cache_reused": bool(cache_valid and not refresh),
        "measurements": (
            "server inlet/outlet, cooling supply/return temperatures and "
            "IT/data-centre power; no individual fan RPM"
        ),
    }

def _normalise_aau_column_name(value: Any) -> str:
    import unicodedata
    text = unicodedata.normalize("NFKC", str(value)).replace(chr(160), " ").replace(chr(65279), "")
    return " ".join(text.strip().split())


def prepare_aau_dataset(raw_dir: Path, processed_dir: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Create a separate field-level benchmark for next-step server inlet temperature."""
    runs = []
    skipped = []
    audit_files = []
    candidates = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in {".csv", ".txt"}
    )
    aliases = {name.casefold(): name for name in ["Time"] + AAU_FEATURES}
    aliases.update({
        "inlet temp avg": "Inlet Temp. Avg.",
        "outlet avg temp": "Outlet Temp. Avg.",
        "cooling supply average": "Cooling Supply Avg.",
        "cooling return average": "Cooling Return Avg.",
        "p_it": "PIT",
        "p_dc": "PDC",
    })
    for path in candidates:
        file_record = {
            "file": path.name,
            "path": str(path),
            "size_bytes": int(path.stat().st_size) if path.exists() else None,
            "status": "processing",
        }
        audit_files.append(file_record)
        try:
            # sep=None lets the Python engine infer comma, semicolon or tab exports.
            frame = pd.read_csv(path, sep=None, engine="python", comment="#")
            frame.columns = [_normalise_aau_column_name(c) for c in frame.columns]
            file_record["raw_rows"] = int(len(frame))
            file_record["observed_columns"] = [str(column) for column in frame.columns[:40]]
            time_column = frame["Time"] if "Time" in frame.columns else None
            file_record["sample_time_values"] = (
                [str(value) for value in time_column.head(5).tolist()]
                if time_column is not None else []
            )
            rename = {}
            for column in frame.columns:
                canonical = aliases.get(column.casefold())
                if canonical:
                    rename[column] = canonical
            frame = frame.rename(columns=rename)
            required = ["Time"] + AAU_FEATURES
            missing = [c for c in required if c not in frame.columns]
            if missing:
                skipped_record = {
                    "file": path.name, "reason": f"missing columns: {missing}",
                    "observed_columns": [str(c) for c in frame.columns[:30]],
                }
                skipped.append(skipped_record)
                file_record.update({"status": "skipped", "reason": skipped_record["reason"],
                                    "observed_columns": [str(c) for c in frame.columns[:30]]})
                continue
            numeric_time = pd.to_numeric(frame["Time"], errors="coerce")
            numeric_time_ratio = float(numeric_time.notna().mean()) if len(frame) else 0.0
            if numeric_time_ratio >= 0.95:
                # AAU files store elapsed experiment time as numeric seconds.
                # Convert using seconds (not pandas' default nanoseconds).
                frame["timestamp"] = pd.to_datetime(
                    numeric_time, unit="s", origin="unix", errors="coerce", utc=True
                )
                file_record["time_encoding"] = "numeric elapsed seconds from experiment start"
            else:
                frame["timestamp"] = pd.to_datetime(
                    frame["Time"], errors="coerce", utc=True, dayfirst=True
                )
                file_record["time_encoding"] = "formatted timestamp"
            file_record["raw_time_numeric_ratio"] = numeric_time_ratio
            file_record["raw_time_values"] = [str(value) for value in frame["Time"].head(5).tolist()]
            file_record["parsed_timestamp_rows"] = int(frame["timestamp"].notna().sum())
            file_record["parsed_timestamp_examples"] = [
                str(value) for value in frame["timestamp"].dropna().head(5).tolist()
            ]
            for column in AAU_FEATURES:
                frame[column] = pd.to_numeric(frame[column], errors="coerce")
            file_record["numeric_inlet_rows"] = int(frame["Inlet Temp. Avg."].notna().sum())
            file_record["inlet_temperature_examples"] = [
                float(value) for value in frame["Inlet Temp. Avg."].dropna().head(5).tolist()
            ]
            frame = frame.dropna(subset=["timestamp", "Inlet Temp. Avg."]).sort_values("timestamp")
            file_record["rows_after_timestamp_and_inlet_filter"] = int(len(frame))
            frame = frame.drop_duplicates(subset=["timestamp"], keep="last")
            # Add only backward-looking telemetry. The next-observation target
            # and its interval remain labels/metadata, never model features.
            frame["previous_interval_seconds"] = (
                frame["timestamp"] - frame["timestamp"].shift(1)
            ).dt.total_seconds()
            frame["previous_two_step_interval_seconds"] = (
                frame["timestamp"] - frame["timestamp"].shift(2)
            ).dt.total_seconds()
            valid_previous_interval = frame["previous_interval_seconds"].where(
                frame["previous_interval_seconds"] > 0
            )
            valid_two_step_interval = frame["previous_two_step_interval_seconds"].where(
                frame["previous_two_step_interval_seconds"] > 0
            )
            for feature in AAU_FEATURES:
                previous_delta = frame[feature].diff()
                frame[f"previous_delta_{feature}"] = previous_delta
                frame[f"previous_slope_{feature}"] = (
                    previous_delta / valid_previous_interval
                )
                previous_two_step_delta = frame[feature].diff(2)
                frame[f"previous_two_step_delta_{feature}"] = previous_two_step_delta
                frame[f"previous_two_step_slope_{feature}"] = (
                    previous_two_step_delta / valid_two_step_interval
                )
            if len(frame) < 4:
                reason = "fewer than four valid timestamped measurements"
                skipped.append({"file": path.name, "reason": reason})
                file_record.update({"status": "skipped", "reason": reason})
                continue
            frame["run_id"] = path.stem
            frame[AAU_TARGET[0]] = frame["Inlet Temp. Avg."].shift(-1) - frame["Inlet Temp. Avg."]
            frame["target_interval_seconds"] = (
                frame["timestamp"].shift(-1) - frame["timestamp"]
            ).dt.total_seconds()
            frame = frame.dropna(subset=AAU_TARGET + ["target_interval_seconds"])
            file_record["rows_with_adjacent_target"] = int(len(frame))
            if len(frame):
                file_record["target_interval_min_seconds_before_filter"] = float(frame["target_interval_seconds"].min())
                file_record["target_interval_median_seconds_before_filter"] = float(frame["target_interval_seconds"].median())
                file_record["target_interval_max_seconds_before_filter"] = float(frame["target_interval_seconds"].max())
            frame = frame[frame["target_interval_seconds"].between(0.1, 86400)]
            file_record["rows_after_interval_filter"] = int(len(frame))
            if len(frame):
                selected = (
                    ["timestamp", "run_id"] + AAU_FEATURES + AAU_HISTORY_FEATURES
                    + AAU_EXTENDED_HISTORY_FEATURES + AAU_TARGET + ["target_interval_seconds"]
                )
                runs.append(frame[selected])
                file_record.update({"status": "included", "rows": int(len(frame)),
                                    "observed_columns": [str(c) for c in frame.columns[:30]]})
            else:
                file_record.update({"status": "skipped", "reason": "no rows remained after target/interval filtering"})
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            skipped.append({"file": path.name, "reason": reason})
            file_record.update({"status": "error", "reason": reason})
    processed_dir.mkdir(parents=True, exist_ok=True)
    audit = {
        "files_seen": len(candidates),
        "files_included": len(runs),
        "files_skipped_or_failed": len(skipped),
        "file_audit": audit_files,
        "skipped_files": skipped,
    }
    (processed_dir / "aau_preparation_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    if not runs:
        raise RuntimeError(
            "No usable AAU field-validation CSV files were found. See aau_preparation_audit.json for headers and skip reasons."
        )
    dataset = pd.concat(runs, ignore_index=True).sort_values(["run_id", "timestamp"])
    dataset.to_csv(processed_dir / "aau_inlet_temperature_transitions.csv", index=False)
    intervals = dataset["target_interval_seconds"]
    return dataset, {
        "rows": int(len(dataset)),
        "independent_runs": int(dataset["run_id"].nunique()),
        "files_included": int(len(runs)),
        "files_skipped": skipped,
        "median_sample_interval_seconds": float(intervals.median()),
        "target_definition": "next observed server inlet temperature minus current inlet temperature; °C per recorded transition",
        "sensor_scope": "facility/server-room level; no individual fan RPM input, so this benchmark is not a fan-control model",
    }


def build_preprocessor(numeric_features: list[str], categorical_features: list[str]) -> ColumnTransformer:
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
        ("scaler", StandardScaler()),
    ])
    transformers: list[tuple[str, Any, list[str]]] = []
    if numeric_features:
        transformers.append(("numeric", numeric, numeric_features))
    if categorical_features:
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ])
        transformers.append(("categorical", categorical, categorical_features))
    return ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.0)


class ZeroChangePersistence(BaseEstimator, RegressorMixin):
    """Predict zero temperature change, independent of the feature matrix."""

    def fit(self, X: Any, y: np.ndarray) -> "ZeroChangePersistence":
        targets = np.asarray(y)
        self.n_outputs_ = 1 if targets.ndim == 1 else int(targets.shape[1])
        self.single_output_ = targets.ndim == 1
        return self

    def predict(self, X: Any) -> np.ndarray:
        predictions = np.zeros((len(X), self.n_outputs_), dtype=float)
        return predictions[:, 0] if self.single_output_ else predictions


def build_candidates(seed: int = 42) -> dict[str, Any]:
    """Build a compact candidate set with explicit regularisation alternatives.

    The higher-leaf-size tree variants are included to reduce the severe
    train/test optimism observed on small run-grouped field datasets. Model
    choice is still made only by GroupKFold on training runs.
    """
    HistGradientBoostingRegressor = __import__(
        "sklearn.ensemble", fromlist=["HistGradientBoostingRegressor"]
    ).HistGradientBoostingRegressor
    return {
        "zero_change_persistence": ZeroChangePersistence(),
        "ridge_alpha_0.1": Ridge(alpha=0.1),
        "ridge_alpha_1.0": Ridge(alpha=1.0),
        "ridge_alpha_10.0": Ridge(alpha=10.0),
        "extra_trees_leaf2": ExtraTreesRegressor(
            n_estimators=180, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=seed,
        ),
        "extra_trees_leaf8": ExtraTreesRegressor(
            n_estimators=180, min_samples_leaf=8, max_features=0.9,
            n_jobs=-1, random_state=seed,
        ),
        "random_forest_leaf2": RandomForestRegressor(
            n_estimators=160, min_samples_leaf=2, max_features=0.9,
            n_jobs=-1, random_state=seed,
        ),
        "random_forest_leaf8": RandomForestRegressor(
            n_estimators=160, min_samples_leaf=8, max_features=0.9,
            n_jobs=-1, random_state=seed,
        ),
        "hist_gradient_boosting": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=15, l2_regularization=1.0,
                random_state=seed,
            )
        ),
        "hist_gradient_boosting_regularized": MultiOutputRegressor(
            HistGradientBoostingRegressor(
                max_iter=100, max_leaf_nodes=7, min_samples_leaf=30,
                l2_regularization=5.0, random_state=seed,
            )
        ),
    }


def diagnose_generalization(
    *,
    selected_model: str,
    train_mae: float,
    cv_mae: float,
    test_mae: float,
    test_r2: float,
    improvement_vs_persistence_percent: float | None,
) -> dict[str, Any]:
    """Provide a cautious train/CV/test fit diagnosis for a regression model."""
    train_gap = (
        100.0 * (test_mae - train_mae) / train_mae
        if train_mae > 0 else None
    )
    cv_test_gap = (
        100.0 * (test_mae - cv_mae) / cv_mae
        if cv_mae > 0 else None
    )

    if selected_model == "zero_change_persistence" or (
        improvement_vs_persistence_percent is not None
        and improvement_vs_persistence_percent <= 0.0
        and test_r2 <= 0.0
    ):
        classification = "baseline_dominated_weak_predictive_fit"
        explanation = (
            "Zero-change persistence is selected or learned models fail to beat it. "
            "This is not evidence of overfitting in the selected baseline; the task "
            "has weak incremental predictive signal under the available features."
        )
    elif train_gap is not None and train_gap >= 100.0:
        classification = "strong_in_sample_overfit"
        explanation = (
            "Training MAE is at least twice as good as held-out MAE. This indicates "
            "strong in-sample overfitting/optimism. Compare grouped-CV and test MAE "
            "to estimate out-of-sample behaviour; this label is not a causal diagnosis."
        )
    elif train_gap is not None and train_gap >= 35.0:
        classification = "moderate_in_sample_fit_gap"
        explanation = (
            "Training MAE is materially lower than held-out MAE, indicating some "
            "in-sample fit optimism. Grouped-CV versus held-out performance should "
            "be used to judge whether the model also has unstable generalization."
        )
    elif test_r2 <= 0.0:
        classification = "weak_predictive_fit"
        explanation = (
            "Held-out R² is non-positive, so the model does not explain held-out "
            "target variation better than a constant-mean reference. Treat its "
            "predictions as weak even if a tolerance rate appears high."
        )
    else:
        classification = "no_strong_overfit_signal"
        explanation = (
            "The recorded train/CV/test errors do not show a large fit gap by the "
            "configured heuristic. This is not proof of generalization to a new system."
        )

    return {
        "classification": classification,
        "explanation": explanation,
        "train_to_test_mae_gap_percent": train_gap,
        "cv_to_test_mae_gap_percent": cv_test_gap,
        "heuristic_only": True,
    }


def _metric_bundle(y_true: np.ndarray, y_pred: np.ndarray, target_names: list[str]) -> dict[str, Any]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)
    per_target = {}
    for index, name in enumerate(target_names):
        yt, yp = y_true[:, index], y_pred[:, index]
        per_target[name] = {
            "mae": float(mean_absolute_error(yt, yp)),
            "rmse": float(np.sqrt(mean_squared_error(yt, yp))),
            "r2": float(r2_score(yt, yp)) if len(yt) > 1 else None,
        }
    flat_true, flat_pred = y_true.ravel(), y_pred.ravel()
    return {
        "mae": float(mean_absolute_error(flat_true, flat_pred)),
        "rmse": float(np.sqrt(mean_squared_error(flat_true, flat_pred))),
        "r2_uniform_average": float(r2_score(y_true, y_pred, multioutput="uniform_average")),
        "per_target": per_target,
        "tolerance_scores_not_classification_accuracy": {
            f"within_±{tol:g}_degC_per_transition": float(np.mean(np.abs(flat_true-flat_pred) <= tol))
            for tol in (0.25, 0.5, 1.0)
        },
    }


def _save_bmc_plots(
    frame: pd.DataFrame, test: pd.DataFrame, y_true: np.ndarray, y_pred: np.ndarray,
    target_names: list[str], cv_rows: list[dict[str, Any]], output: Path,
) -> list[str]:
    plots = output / "plots"
    plots.mkdir(parents=True, exist_ok=True)
    files: list[str] = []
    def save(fig: Any, filename: str) -> None:
        fig.tight_layout()
        fig.savefig(plots / filename, dpi=150, bbox_inches="tight")
        plt.close(fig)
        files.append(filename)

    # 1: sampled BMC component temperature traces.
    sample_run = frame.groupby("run_id").size().sort_values(ascending=False).index[0]
    trace = frame[frame.run_id == sample_run].sort_values("timestamp").head(250)
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in BMC_ZONES:
        ax.plot(trace["timestamp"], trace[col], label=col)
    ax.set_title(f"Measured component temperatures — run {sample_run}")
    ax.set_ylabel("Temperature (°C)")
    ax.legend()
    save(fig, "01_measured_component_temperatures.png")

    # 2: four fan RPM traces.
    fig, ax = plt.subplots(figsize=(10, 4))
    for col in BMC_FANS:
        ax.plot(trace["timestamp"], trace[col], label=col)
    ax.set_title(f"Measured fan RPM — run {sample_run}")
    ax.set_ylabel("RPM")
    ax.legend()
    save(fig, "02_measured_fan_rpm.png")

    # 3: parity.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.ravel()):
        ax.scatter(y_true[:, i], y_pred[:, i], s=9, alpha=0.45)
        low = min(np.min(y_true[:, i]), np.min(y_pred[:, i]))
        high = max(np.max(y_true[:, i]), np.max(y_pred[:, i]))
        ax.plot([low, high], [low, high], linestyle="--")
        ax.set_title(target_names[i])
        ax.set_xlabel("Actual ΔT (°C)")
        ax.set_ylabel("Predicted ΔT (°C)")
    save(fig, "03_prediction_parity_by_component.png")

    # 4: residual histograms.
    residual = y_true - y_pred
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.ravel()):
        ax.hist(residual[:, i], bins=35)
        ax.set_title(target_names[i])
        ax.set_xlabel("Residual (°C)")
    save(fig, "04_residual_distributions.png")

    # 5: residual versus prediction.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.ravel()):
        ax.scatter(y_pred[:, i], residual[:, i], s=8, alpha=0.35)
        ax.axhline(0, linestyle="--")
        ax.set_title(target_names[i])
        ax.set_xlabel("Predicted ΔT")
        ax.set_ylabel("Residual")
    save(fig, "05_residuals_vs_predictions.png")

    # 6: per-component MAE.
    metrics = _metric_bundle(y_true, y_pred, target_names)
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(list(target_names), [metrics["per_target"][n]["mae"] for n in target_names])
    ax.set_ylabel("MAE (°C per transition)")
    ax.set_title("Held-out test MAE by component")
    ax.tick_params(axis="x", rotation=20)
    save(fig, "06_test_mae_by_component.png")

    # 7: grouped CV model comparison.
    fig, ax = plt.subplots(figsize=(10, 4))
    if cv_rows:
        labels = [r["model"] for r in cv_rows]
        values = [r["cv_mae_mean"] for r in cv_rows]
        errors = [r["cv_mae_std"] for r in cv_rows]
        ax.bar(labels, values, yerr=errors, capsize=3)
        ax.tick_params(axis="x", rotation=25)
    ax.set_ylabel("Grouped CV MAE (°C per transition)")
    ax.set_title("Model selection on training runs only")
    save(fig, "07_grouped_cv_model_comparison.png")

    # 8: MAE for each independent held-out run.
    run_errors = []
    for run_id, indexes in test.groupby("run_id").groups.items():
        positions = test.index.get_indexer(indexes)
        if len(positions):
            run_errors.append((run_id, float(np.mean(np.abs(y_true[positions] - y_pred[positions])))))
    fig, ax = plt.subplots(figsize=(11, 4))
    if run_errors:
        labels, vals = zip(*run_errors)
        ax.bar(range(len(vals)), vals)
        ax.set_xticks(range(len(vals)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_ylabel("MAE (°C per transition)")
    ax.set_title("Held-out error by independent experiment run")
    save(fig, "08_heldout_error_by_run.png")

    # 9: target distributions.
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for i, ax in enumerate(axes.ravel()):
        ax.hist(frame[f"target_delta_{BMC_ZONES[i]}"].dropna(), bins=40)
        ax.set_title(target_names[i])
        ax.set_xlabel("Next-sample ΔT (°C)")
    save(fig, "09_target_distributions.png")

    # 10: recorded inter-sample intervals.
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(frame["target_interval_seconds"].dropna(), bins=40)
    ax.set_xlabel("Seconds between observations")
    ax.set_ylabel("Count")
    ax.set_title("BMC sampling interval distribution")
    save(fig, "10_sampling_intervals.png")

    # 11: feature correlations for numeric telemetry.
    corr_cols = [c for c in BMC_ZONES + BMC_FANS + ["Inlet_Temp", "Outlet_Temp", "PSU1_Total_Power", "PSU2_Total_Power"] if c in frame and frame[c].notna().any()]
    corr = frame[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(corr.to_numpy(), aspect="auto", interpolation="nearest")
    ax.set_xticks(range(len(corr_cols))); ax.set_xticklabels(corr_cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(corr_cols))); ax.set_yticklabels(corr_cols, fontsize=7)
    ax.set_title("Measured telemetry correlation (exploratory, not causal)")
    fig.colorbar(image, ax=ax, fraction=0.046)
    save(fig, "11_measured_feature_correlation.png")

    # 12: recorded run/workload coverage.
    counts = frame.groupby("workload_label")["run_id"].nunique().sort_values(ascending=False)
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(counts.index.astype(str), counts.values)
    ax.set_ylabel("Independent runs")
    ax.set_title("Workload labels represented in BMC telemetry")
    ax.tick_params(axis="x", rotation=55, labelsize=7)
    save(fig, "12_workload_coverage.png")
    return files


def run_grouped_benchmark(
    frame: pd.DataFrame, *, target_cols: list[str], numeric_candidates: list[str],
    categorical_candidates: list[str], dataset_name: str, output_dir: Path,
    include_rls: bool = False, seed: int = 42,
    evidence_type: str | None = None,
) -> dict[str, Any]:
    """Group-held-out benchmark with CV only on training runs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_label = evidence_type or (
        f"measured public telemetry; benchmark is specific to {dataset_name}"
    )
    groups = frame["run_id"].astype(str)
    n_groups = groups.nunique()
    if n_groups < 5:
        raise ValueError(f"{dataset_name}: need at least five independent runs; found {n_groups}")
    # Start with schema-available columns; feature availability is decided
    # from training runs only, never from held-out test values.
    numeric_features = [c for c in numeric_candidates if c in frame.columns]
    categorical_features = [c for c in categorical_candidates if c in frame.columns]
    feature_cols = numeric_features + categorical_features
    if not feature_cols:
        raise ValueError(f"{dataset_name}: no usable model features found")
    target_frame = frame[target_cols].apply(pd.to_numeric, errors="coerce")
    auxiliary = [c for c in ["timestamp", "source_file", "target_interval_seconds"] if c in frame.columns]
    usable_cols = list(dict.fromkeys(feature_cols + ["run_id"] + auxiliary))
    usable = frame[usable_cols].copy()
    usable[target_cols] = target_frame
    usable = usable.dropna(subset=target_cols + ["run_id"]).reset_index(drop=True)
    groups = usable["run_id"].astype(str)
    if groups.nunique() < 5:
        raise ValueError(f"{dataset_name}: fewer than five runs remain after target cleaning")
    X = usable[feature_cols]
    y = usable[target_cols].to_numpy(dtype=float)

    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
    train_idx, test_idx = next(splitter.split(X, y, groups))
    train = usable.iloc[train_idx].reset_index(drop=True)
    test = usable.iloc[test_idx].reset_index(drop=True)
    numeric_features = [
        c for c in numeric_features
        if pd.to_numeric(train[c], errors="coerce").notna().any()
    ]
    categorical_features = [
        c for c in categorical_features if train[c].notna().any()
    ]
    feature_cols = numeric_features + categorical_features
    if not feature_cols:
        raise ValueError(f"{dataset_name}: all candidate features are missing in training runs")
    X_train, X_test = train[feature_cols], test[feature_cols]
    y_train, y_test = y[train_idx], y[test_idx]
    g_train = train["run_id"].astype(str).to_numpy()
    train_groups = np.unique(g_train)
    n_splits = min(4, len(train_groups))
    if n_splits < 2:
        raise ValueError("Insufficient independent training runs for grouped cross-validation")

    candidates = build_candidates(seed)
    cv_rows = []
    for model_name, estimator in candidates.items():
        fold_scores = []
        splitter_cv = GroupKFold(n_splits=n_splits)
        for fold_train, fold_valid in splitter_cv.split(X_train, y_train, g_train):
            fold_preprocessor = build_preprocessor(numeric_features, categorical_features)
            fold_pipeline = Pipeline([
                ("preprocess", fold_preprocessor),
                ("model", copy.deepcopy(estimator)),
            ])
            fold_pipeline.fit(X_train.iloc[fold_train], y_train[fold_train])
            prediction = fold_pipeline.predict(X_train.iloc[fold_valid])
            fold_scores.append(float(mean_absolute_error(y_train[fold_valid].ravel(), prediction.ravel())))
        cv_rows.append({
            "model": model_name,
            "cv_mae_mean": float(np.mean(fold_scores)),
            "cv_mae_std": float(np.std(fold_scores)),
            "fold_mae": fold_scores,
            "selection_basis": "mean grouped cross-validation MAE on training runs only",
        })
    cv_rows.sort(key=lambda row: row["cv_mae_mean"])
    best_name = cv_rows[0]["model"]
    best_pipeline = Pipeline([
        ("preprocess", build_preprocessor(numeric_features, categorical_features)),
        ("model", copy.deepcopy(candidates[best_name])),
    ])
    best_pipeline.fit(X_train, y_train)
    best_pred = np.asarray(best_pipeline.predict(X_test), dtype=float)
    # Single-output estimators may return shape (n_samples,) rather than
    # (n_samples, 1). Keep all downstream export/indexing code two-dimensional.
    if best_pred.ndim == 1:
        best_pred = best_pred.reshape(-1, 1)
    if best_pred.ndim != 2 or best_pred.shape[1] != len(target_cols):
        raise ValueError(
            f"{dataset_name}: prediction shape {best_pred.shape} is incompatible "
            f"with {len(target_cols)} target columns"
        )
    best_metrics = _metric_bundle(y_test, best_pred, target_cols)
    train_pred = np.asarray(best_pipeline.predict(X_train), dtype=float)
    train_metrics = _metric_bundle(y_train, train_pred, target_cols)

    # Delta=0 is the persistence baseline for a next-step temperature-change task.
    persistence_pred = np.zeros_like(y_test)
    persistence_metrics = _metric_bundle(y_test, persistence_pred, target_cols)

    results: dict[str, Any] = {
        "dataset": dataset_name,
        "rows": int(len(usable)),
        "independent_runs": int(groups.nunique()),
        "train_rows": int(len(train)),
        "test_rows": int(len(test)),
        "train_runs": sorted(train["run_id"].unique().tolist()),
        "test_runs": sorted(test["run_id"].unique().tolist()),
        "run_overlap": sorted(set(train["run_id"]) & set(test["run_id"])),
        "numeric_features_used": numeric_features,
        "categorical_features_used": categorical_features,
        "targets": target_cols,
        "cv": cv_rows,
        "selected_model": best_name,
        "train_fit": train_metrics,
        "heldout_test": best_metrics,
        "generalization_analysis": {
            "train_mae": train_metrics["mae"],
            "heldout_test_mae": best_metrics["mae"],
            "absolute_train_test_mae_gap": float(best_metrics["mae"] - train_metrics["mae"]),
            "relative_train_test_mae_gap_percent": (
                float(100.0 * (best_metrics["mae"] - train_metrics["mae"]) / train_metrics["mae"])
                if train_metrics["mae"] > 0 else None
            ),
            "best_grouped_cv_mae_mean": float(cv_rows[0]["cv_mae_mean"]),
            "best_grouped_cv_mae_std": float(cv_rows[0]["cv_mae_std"]),
            "fit_diagnosis": diagnose_generalization(
                selected_model=best_name,
                train_mae=train_metrics["mae"],
                cv_mae=float(cv_rows[0]["cv_mae_mean"]),
                test_mae=best_metrics["mae"],
                test_r2=best_metrics["r2_uniform_average"],
                improvement_vs_persistence_percent=(
                    100.0 * (persistence_metrics["mae"] - best_metrics["mae"])
                    / persistence_metrics["mae"]
                    if persistence_metrics["mae"] > 0 else None
                ),
            ),
            "interpretation_note": "Heuristic fit diagnosis compares in-sample train, grouped CV and held-out test errors; it is not a formal statistical test.",
        },
        "persistence_baseline": persistence_metrics,
        "heldout_mae_improvement_vs_persistence_percent": (
            100.0 * (persistence_metrics["mae"] - best_metrics["mae"]) / persistence_metrics["mae"]
            if persistence_metrics["mae"] > 0 else None
        ),
        "evidence_type": evidence_label,
    }

    # RLS is benchmarked on the same BMC data as a sequential linear estimator.
    if include_rls:
        try:
            sys.path.insert(0, str(ROOT / "src"))
            from online_rls import MultiOutputRLS
            rls_preprocessor = build_preprocessor(numeric_features, categorical_features)
            xtr = np.asarray(rls_preprocessor.fit_transform(X_train), dtype=float)
            xte = np.asarray(rls_preprocessor.transform(X_test), dtype=float)
            # A near-unity forgetting factor and small prior covariance are
            # substantially more stable for this collinear, one-hot telemetry
            # design than the high-delta 0.995 configuration.
            rls_forgetting_factor = 0.9999
            rls_delta = 0.1
            rls = MultiOutputRLS(
                xtr.shape[1], y_train.shape[1],
                forgetting_factor=rls_forgetting_factor, delta=rls_delta
            ).fit(xtr, y_train)
            rls_frozen_pred = rls.predict(xte)
            rls_frozen_metrics = _metric_bundle(y_test, rls_frozen_pred, target_cols)

            # Prequential test: predict first, then update after the target is observed.
            # Each held-out run starts from the same training-only estimator state.
            initial_state = rls.get_state()
            online_predictions = np.full_like(y_test, np.nan)
            for run_id, group_indices in test.groupby("run_id", sort=True).groups.items():
                positions = np.asarray(list(group_indices), dtype=int)
                run_model = MultiOutputRLS(
                    xtr.shape[1], y_train.shape[1],
                    forgetting_factor=rls_forgetting_factor, delta=rls_delta,
                )
                run_model.set_state(initial_state)
                for pos in positions:
                    x_one = xte[pos:pos+1]
                    online_predictions[pos] = run_model.predict(x_one)[0]
                    run_model.partial_fit(x_one, y_test[pos:pos+1])
            results["rls_frozen_test"] = rls_frozen_metrics
            results["rls_prequential_test"] = _metric_bundle(y_test, online_predictions, target_cols)
            results["rls_parameters"] = {
                "forgetting_factor": rls_forgetting_factor,
                "delta": rls_delta,
                "evaluation": "training-only initialization; held-out runs reset independently; predict-then-update prequential scoring",
            }
            joblib.dump({
                "preprocessor": rls_preprocessor,
                "rls_state": initial_state,
                "forgetting_factor": rls_forgetting_factor,
                "delta": rls_delta,
                "features_numeric": numeric_features,
                "features_categorical": categorical_features,
                "targets": target_cols,
                "evidence_type": evidence_label,
            }, output_dir / "bmc_rls_model.joblib")
        except Exception as exc:
            results["rls_benchmark_error"] = str(exc)

    joblib.dump({
        "pipeline": best_pipeline,
        "selected_model": best_name,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "targets": target_cols,
        "dataset": dataset_name,
        "evidence_type": evidence_label,
    }, output_dir / "best_measured_model.joblib")

    prediction_frame = test[["run_id"] + (["timestamp"] if "timestamp" in test else [])].copy()
    for i, target in enumerate(target_cols):
        prediction_frame[f"actual_{target}"] = y_test[:, i]
        prediction_frame[f"predicted_{target}"] = best_pred[:, i]
        prediction_frame[f"residual_{target}"] = y_test[:, i] - best_pred[:, i]
    prediction_frame.to_csv(output_dir / "heldout_predictions.csv", index=False)
    pd.DataFrame(cv_rows).drop(columns=["fold_mae"]).to_csv(output_dir / "candidate_comparison.csv", index=False)

    if dataset_name == "BMC measured server telemetry":
        plots = _save_bmc_plots(usable, test, y_test, best_pred, target_cols, cv_rows, output_dir)
        results["diagnostic_plots"] = plots
    return results


def write_markdown_report(metrics: dict[str, Any], output: Path) -> None:
    persistence = metrics.get("persistence_baseline", {})
    persistence_mae = persistence.get("mae")
    improvement = metrics.get("heldout_mae_improvement_vs_persistence_percent")
    if improvement is None:
        persistence_comparison = "- Relative MAE versus persistence: not available."
    else:
        direction = "lower" if improvement >= 0 else "higher"
        persistence_comparison = (
            f"- Selected-model MAE is {abs(improvement):.2f}% {direction} than "
            "the zero-change persistence baseline."
        )
    lines = [
        f"# Real-world thermal ML report — {metrics.get('dataset', 'dataset')}",
        "",
        f"- Evidence: {metrics.get('evidence_type', 'measured public telemetry')}",
        f"- Rows: {metrics.get('rows', 'n/a')}",
        f"- Independent runs: {metrics.get('independent_runs', 'n/a')}",
        f"- Selected model: {metrics.get('selected_model', 'n/a')}",
        f"- Group overlap between train and test: {metrics.get('run_overlap', [])}",
        *(
            [
                f"- Requested prediction horizon: approximately {metrics['preparation']['target_horizon_requested_seconds']:.0f} seconds",
                f"- Actual horizon range/median: {metrics['preparation']['actual_horizon_min_seconds']:.1f} / {metrics['preparation']['actual_horizon_median_seconds']:.1f} / {metrics['preparation']['actual_horizon_max_seconds']:.1f} seconds",
            ] if metrics.get("preparation", {}).get("target_horizon_requested_seconds") is not None else []
        ),
        f"- Train-fit MAE: {metrics.get('train_fit', {}).get('mae', float('nan')):.6f} °C/transition",
        f"- Best grouped-CV MAE: {metrics.get('generalization_analysis', {}).get('best_grouped_cv_mae_mean', float('nan')):.6f} ± {metrics.get('generalization_analysis', {}).get('best_grouped_cv_mae_std', float('nan')):.6f} °C/transition",
        f"- Fit diagnosis: {metrics.get('generalization_analysis', {}).get('fit_diagnosis', {}).get('classification', 'not available')}",

        "",
        "## Held-out test performance",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| MAE | {metrics.get('heldout_test', {}).get('mae', float('nan')):.6f} °C/transition |",
        f"| RMSE | {metrics.get('heldout_test', {}).get('rmse', float('nan')):.6f} °C/transition |",
        f"| R² (uniform average) | {metrics.get('heldout_test', {}).get('r2_uniform_average', float('nan')):.6f} |",
        "",
        "## Zero-change persistence baseline",
        "",
        f"- Persistence MAE: {persistence_mae if persistence_mae is not None else float('nan'):.6f} °C per transition",
        f"- Persistence RMSE: {persistence.get('rmse', float('nan')):.6f} °C per transition",
        persistence_comparison,
        "",
        "The tolerance scores below are regression tolerance rates, **not classification accuracy**.",
        "",
        "| Tolerance | Fraction of held-out zone transitions |",
        "|---|---:|",
    ]
    for label, value in metrics.get("heldout_test", {}).get("tolerance_scores_not_classification_accuracy", {}).items():
        lines.append(f"| {label} | {value:.4%} |")
    lines += ["", "## Per-target metrics", "", "| Target | MAE | RMSE | R² |", "|---|---:|---:|---:|"]
    for target, values in metrics.get("heldout_test", {}).get("per_target", {}).items():
        lines.append(f"| {target} | {values['mae']:.6f} | {values['rmse']:.6f} | {values['r2'] if values['r2'] is not None else 'n/a'} |")
    lines += [
        "", "## Grouped cross-validation", "",
        "| Model | Mean grouped CV MAE | CV standard deviation |",
        "|---|---:|---:|",
    ]
    for row in metrics.get("cv", []):
        lines.append(f"| {row['model']} | {row['cv_mae_mean']:.6f} | {row['cv_mae_std']:.6f} |")
    if "rls_frozen_test" in metrics:
        lines += [
            "", "## Online RLS comparison", "",
            f"- Frozen RLS test MAE: {metrics['rls_frozen_test']['mae']:.6f} °C per target transition",
            f"- Prequential RLS test MAE: {metrics['rls_prequential_test']['mae']:.6f} °C per target transition",
            f"- Forgetting factor: {metrics.get('rls_parameters', {}).get('forgetting_factor', 'see saved model')}",
            "- Prequential evaluation predicts before updating from each observed test target; each test run resets to the training-only RLS state.",
        ]
    lines += [
        "", "## Train / grouped-CV / held-out fit diagnosis",
        "",
        f"- Diagnosis: {metrics.get('generalization_analysis', {}).get('fit_diagnosis', {}).get('classification', 'not available')}",
        f"- Explanation: {metrics.get('generalization_analysis', {}).get('fit_diagnosis', {}).get('explanation', 'not available')}",
        f"- Train-to-test MAE gap: {metrics.get('generalization_analysis', {}).get('fit_diagnosis', {}).get('train_to_test_mae_gap_percent', float('nan')):.2f}%",
        f"- Grouped-CV-to-test MAE gap: {metrics.get('generalization_analysis', {}).get('fit_diagnosis', {}).get('cv_to_test_mae_gap_percent', float('nan')):.2f}%",
        "- This is a diagnostic heuristic, not a formal proof of underfitting or overfitting.",
        "", "## Interpretation and limitations",
        "",
        "- These measurements come from the specific source server or server-room environment; they are not observations from the proposed three-zone enclosure.",
        "- CPU and chipset sensors are component locations, not interchangeable with three independently instrumented thermal zones.",
        "- BMC fan RPM is measured, but the public dataset does not provide a controlled N−1 failure experiment for every fan.",
        "- The dataset's file-level fan/workload labels are metadata from the upstream inventory, not direct measured workload telemetry for every row.",
        "- The next-observation target uses the source sampling interval; it is not a fixed one-second temperature rate.",
        "- The pinned upstream collector reads OpenBMC /xyz/openbmc_project/sensors/enumerate and writes round(Value * 10**Scale, 2) to InfluxDB. The CSV export does not preserve the original per-sensor Scale or ReadingUnits, so exact reconstruction is impossible from this export alone. This pipeline preserves source_export_* columns and records its inferred divisors; verify them against original BMC sensor metadata before hardware engineering.",
        "- PWM fan settings and PID temperature set-points are kept categorical because they are not the same physical quantity.",
        "- A model trained on one server should not be represented as universally transferable to other enclosures without external validation.",
        "- The AAU field dataset is evaluated separately because it has facility-level temperatures and power but no individual fan RPM inputs.",
        "- This is offline prediction evaluation, not proof that an autonomous cooling controller is safe or effective on physical hardware.",
        "",
        "## Provenance",
        "",
        json.dumps(metrics.get("provenance", {}), indent=2),
    ]
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_pipeline(*, include_bmc: bool = True, include_aau: bool = True,
                 max_bmc_files: int = 0, refresh: bool = False, seed: int = 42) -> dict[str, Any]:
    OUT.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    overall: dict[str, Any] = {
        "pipeline": "real_world_thermal_ml",
        "run_timestamp_utc": pd.Timestamp.now(tz="UTC").isoformat(),
        "synthetic_data_used_for_real_data_model_training": False,
        "evidence_note": "Real measured datasets are benchmarked separately. No synthetic rows are mixed into real-data training.",
        "datasets": {},
    }

    if include_bmc:
        print("[1/4] Downloading measured BMC server telemetry...")
        raw_dir, provenance = download_bmc_dataset(max_files=max_bmc_files, refresh=refresh)
        print("[2/4] Preparing BMC component temperatures, fan RPM and workload labels...")
        frame, preparation = prepare_bmc_dataset(raw_dir, PROCESSED)
        print(f"      Prepared {len(frame):,} transitions from {frame.run_id.nunique()} independent runs.")
        print("[3/4] Training and evaluating grouped BMC models...")
        try:
            metrics = run_grouped_benchmark(
                frame,
                target_cols=[f"target_delta_{zone}" for zone in BMC_ZONES],
                numeric_candidates=list(BMC_NUMERIC_CANDIDATES),
                categorical_candidates=BMC_CATEGORICAL,
                dataset_name="BMC measured server telemetry",
                output_dir=OUT / "bmc",
                include_rls=True,
                seed=seed,
            )
            metrics["status"] = "trained_and_evaluated"
            metrics["preparation"] = preparation
            metrics["provenance"] = provenance
            (OUT / "bmc" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
            write_markdown_report(metrics, OUT / "bmc" / "report.md")
            overall["datasets"]["bmc"] = metrics

            # Train a separate model for a roughly 60-second cooling horizon.
            horizon_targets = [f"target_delta_60s_{zone}" for zone in BMC_ZONES]
            horizon_frame = frame.dropna(
                subset=horizon_targets + ["target_60s_actual_interval_seconds"]
            ).copy()
            print(
                f"      Training ~60-second benchmark on {len(horizon_frame):,} transitions "
                f"from {horizon_frame['run_id'].nunique()} runs."
            )
            horizon_metrics = run_grouped_benchmark(
                horizon_frame,
                target_cols=horizon_targets,
                numeric_candidates=list(BMC_NUMERIC_CANDIDATES),
                categorical_candidates=BMC_CATEGORICAL,
                dataset_name="BMC measured server telemetry (~60-second horizon)",
                output_dir=OUT / "bmc_60s",
                include_rls=True,
                seed=seed,
            )
            horizon_metrics["status"] = "trained_and_evaluated"
            horizon_metrics["preparation"] = {
                "target_horizon_requested_seconds": 60.0,
                "actual_horizon_min_seconds": float(horizon_frame["target_60s_actual_interval_seconds"].min()),
                "actual_horizon_median_seconds": float(horizon_frame["target_60s_actual_interval_seconds"].median()),
                "actual_horizon_max_seconds": float(horizon_frame["target_60s_actual_interval_seconds"].max()),
                "rows": int(len(horizon_frame)),
                "independent_runs": int(horizon_frame["run_id"].nunique()),
                "unit_normalization": preparation.get("unit_normalization_method"),
            }
            horizon_metrics["provenance"] = provenance
            (OUT / "bmc_60s" / "metrics.json").write_text(
                json.dumps(horizon_metrics, indent=2, default=str), encoding="utf-8"
            )
            write_markdown_report(horizon_metrics, OUT / "bmc_60s" / "report.md")
            overall["datasets"]["bmc_60s"] = horizon_metrics
        except Exception as exc:
            overall["datasets"]["bmc"] = {
                "status": "training_or_evaluation_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "preparation": preparation,
                "provenance": provenance,
                "prepared_rows": int(len(frame)),
                "independent_runs": int(frame["run_id"].nunique()),
                "note": "Inspect bmc_preparation_audit.json before drawing conclusions.",
            }

    if include_aau:
        print("[4/4] Downloading and evaluating the separate AAU measured field dataset...")
        provenance: dict[str, Any] = {}
        try:
            raw_dir, provenance = download_aau_dataset(refresh=refresh)
            frame, preparation = prepare_aau_dataset(raw_dir, PROCESSED)
            metrics = run_grouped_benchmark(
                frame,
                target_cols=AAU_TARGET,
                numeric_candidates=(
                    AAU_FEATURES + AAU_HISTORY_FEATURES + AAU_EXTENDED_HISTORY_FEATURES
                ),
                categorical_candidates=[],
                dataset_name="AAU measured server-room field data",
                output_dir=OUT / "aau",
                include_rls=False,
                seed=seed,
            )
            metrics["status"] = "trained_and_evaluated"
            metrics["preparation"] = preparation
            metrics["provenance"] = provenance
            (OUT / "aau" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
            write_markdown_report(metrics, OUT / "aau" / "report.md")
            overall["datasets"]["aau"] = metrics
        except Exception as exc:
            overall["datasets"]["aau"] = {
                "status": "download_or_processing_failed",
                "error": f"{type(exc).__name__}: {exc}",
                "provenance": provenance,
                "note": "The BMC measured-server benchmark is independent; inspect aau_preparation_audit.json for the field-data parsing reason.",
            }

    summary_path = OUT / "real_world_pipeline_summary.json"
    summary_path.write_text(json.dumps(overall, indent=2, default=str), encoding="utf-8")
    report = OUT / "REAL_WORLD_PIPELINE_REPORT.md"
    report_lines = [
        "# Real-world thermal ML pipeline",
        "",
        f"Run: {overall['run_timestamp_utc']}",
        "",
        "No synthetic rows were mixed into the real-data model training.",
        "",
    ]
    for key, value in overall["datasets"].items():
        report_lines += [f"## {key.upper()}", ""]
        if "heldout_test" in value:
            report_lines += [
                f"- Selected model: {value['selected_model']}",
                f"- Held-out MAE: {value['heldout_test']['mae']:.6f} °C per transition",
                f"- Held-out RMSE: {value['heldout_test']['rmse']:.6f} °C per transition",
                f"- Held-out R²: {value['heldout_test']['r2_uniform_average']:.6f}",
                f"- Independent runs: {value['independent_runs']}",
                f"- Train/test run overlap: {value['run_overlap']}",
                f"- Detailed report: {key}/report.md",
            ]
        else:
            report_lines += [f"- Status: {value.get('status', 'unknown')}", f"- Detail: {value.get('error', '')}"]
        report_lines.append("")
    report_lines += [
        "## Evidence boundary",
        "",
        "These are measured public telemetry results for the source server/server-room systems. They do not establish transfer to the patent's three-zone enclosure, nor N−1 safety. Hardware-specific transfer requires independent measurements and testing.",
    ]
    report.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Pipeline finished. Reports and artifacts: {OUT}")
    return overall


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Run both BMC and AAU datasets (default).")
    parser.add_argument("--bmc-only", action="store_true", help="Run only measured BMC server telemetry.")
    parser.add_argument("--aau-only", action="store_true", help="Run only the AAU field dataset.")
    parser.add_argument("--max-bmc-files", type=int, default=0, help="Limit BMC files for a quick smoke run; 0 means all files.")
    parser.add_argument("--refresh", action="store_true", help="Redownload source files instead of reusing cached copies.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.bmc_only and args.aau_only:
        parser.error("choose only one of --bmc-only or --aau-only")
    include_bmc = not args.aau_only
    include_aau = not args.bmc_only
    result = run_pipeline(
        include_bmc=include_bmc, include_aau=include_aau,
        max_bmc_files=args.max_bmc_files, refresh=args.refresh, seed=args.seed,
    )
    if include_bmc and "heldout_test" not in result["datasets"].get("bmc", {}):
        raise SystemExit("BMC measured-data training did not complete; inspect REAL_WORLD_PIPELINE_REPORT.md and the dataset audits.")


if __name__ == "__main__":
    main()
