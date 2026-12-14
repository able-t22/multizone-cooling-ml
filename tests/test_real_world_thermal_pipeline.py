from __future__ import annotations

from pathlib import Path
import pandas as pd

from real_world_thermal.pipeline import (
    parse_bmc_inventory, prepare_bmc_run, _workload_vm_count, _fan_mode_value,
    _normalise_bmc_sensor_scales, add_future_horizon_targets,
    BMC_COLLECTOR_PATH, BMC_COLLECTOR_BLOB_SHA, BMC_SCALE_TRANSFORM,
    BMC_FILE_MANIFEST_PATH, BMC_COMMIT, ZeroChangePersistence, build_candidates, diagnose_generalization,
)
from real_world_thermal.feature_ablation import (
    canonical_workload_family, canonical_fan_family, _fit_predict,
)

def test_parse_bmc_inventory_extracts_run_metadata():
    readme = '''
## Dataset Inventory
| File Name | Fan Mode | Method(Linux Governor) | Workload Description |
|---|---|---|---|
| 202304261725.csv | PWM 30/255 | performance | For-And-Join & 1 VMs |
| 202304281641.csv | PID 35 | performance | For-And-Join & 16 VMs |
'''
    metadata = parse_bmc_inventory(readme)
    assert metadata['202304261725.csv']['fan_mode'] == 'PWM 30/255'
    assert metadata['202304281641.csv']['workload_label'] == 'For-And-Join & 16 VMs'

def test_metadata_numeric_features_are_not_mislabelled():
    assert _workload_vm_count('For-And-Join & 16 VMs') == 16.0
    assert _workload_vm_count('Idle') == 0.0
    assert abs(_fan_mode_value('PWM 30/255') - (100.0 * 30.0 / 255.0)) < 1e-9
    assert _fan_mode_value('TEAP') != _fan_mode_value('PID 35')

def test_bmc_run_filters_non_bmc_rows_and_aligns_next_sample(tmp_path: Path):
    columns = [
        'result','table','_start','_stop','_time','_measurement','device_id',
        'Cpu1_Temp','Cpu2_Temp','Chipset_Temp','Chipset2_Temp',
        'FAN1','FAN2','FAN3','FAN4','Inlet_Temp','Outlet_Temp',
        'PSU1_FAN','PSU2_FAN','PSU1_Inlet','PSU2_Inlet','PSU1_Total_Power','PSU2_Total_Power',
    ]
    rows = []
    for i in range(5):
        rows.append([
            '',0,'2023-01-01T00:00:00Z','2023-01-01T00:05:00Z',
            f'2023-01-01T00:0{i}:00Z','sdgp','bmc',
            40+i,41+i,42+i,43+i,1500+i,1510+i,1520+i,1530+i,
            25+i*0.1,35+i*0.1,2000,2100,24,25,110,112,
        ])
    rows.append([
        '',0,'2023-01-01T00:00:00Z','2023-01-01T00:05:00Z',
        '2023-01-01T00:04:30Z','host','host',
        999,999,999,999,999,999,999,999,999,999,999,999,999,999,999,999,
    ])
    path = tmp_path / '202301010000.csv'
    with path.open('w', encoding='utf-8') as handle:
        handle.write('#group,false\n#datatype,string\n#default,_result\n')
        pd.DataFrame(rows, columns=columns).to_csv(handle, index=False)
    run = prepare_bmc_run(path, {
        '202301010000.csv': {
            'fan_mode':'PWM 30/255','governor':'performance','workload_label':'Idle'
        }
    })
    assert len(run) == 3
    assert set(run['run_id']) == {'202301010000'}
    assert (run['Cpu1_Temp'] < 100).all()
    assert run.iloc[0]['target_delta_Cpu1_Temp'] == 1.0
    assert run.iloc[0]['FAN1_lag1'] == 1500
    assert run.iloc[0]['previous_delta_Cpu1_Temp'] == 1.0
    assert run.iloc[0]['previous_interval_seconds'] == 60.0
    assert abs(run.iloc[0]['previous_slope_Cpu1_Temp'] - (1.0 / 60.0)) < 1e-12
    assert run.iloc[0]['previous_delta_FAN1'] == 1.0
    assert abs(run.iloc[0]['previous_slope_FAN1'] - (1.0 / 60.0)) < 1e-12
    assert pd.isna(run.iloc[0]['previous_two_step_interval_seconds'])
    assert pd.isna(run.iloc[0]['previous_two_step_delta_Cpu1_Temp'])
    assert run.iloc[1]['previous_two_step_interval_seconds'] == 120.0
    assert run.iloc[1]['previous_two_step_delta_Cpu1_Temp'] == 2.0
    assert abs(run.iloc[1]['previous_two_step_slope_Cpu1_Temp'] - (2.0 / 120.0)) < 1e-12
    assert run.iloc[1]['previous_two_step_delta_FAN1'] == 2.0
    assert run.iloc[1]['previous_two_step_interval_seconds'] > 0
    assert run.iloc[0]['source_export_Cpu1_Temp'] == 41
    assert run.iloc[0]['Cpu1_Temp'] == 41
    unit_audit = __import__('json').loads(run.iloc[0]['unit_normalization_json'])
    assert unit_audit['original_scale_metadata_in_csv'] is False
    assert unit_audit['source_collector_blob_sha'] == BMC_COLLECTOR_BLOB_SHA
    assert BMC_COLLECTOR_PATH.endswith('fetchbmc.py')
    assert BMC_SCALE_TRANSFORM == 'round(Value * 10**Scale, 2)'
    assert (run['target_interval_seconds'] > 0).all()
    assert run.columns.is_unique


def test_aau_preparation_detects_delimiter_and_normalizes_headers(tmp_path: Path):
    from real_world_thermal.pipeline import prepare_aau_dataset

    path = tmp_path / "BaselineTest_25percent.csv"
    header = ";".join([
        "Time", "Inlet Temp Avg" + chr(160), "Outlet Avg Temp",
        "Cooling Supply Average", "Cooling Return Average", "P_IT", "P_DC",
    ])
    rows = [
        "2025-01-01 00:00:00;24.0;30.0;18.0;25.0;10.0;15.0",
        "2025-01-01 00:01:00;24.2;30.2;18.0;25.1;10.2;15.2",
        "2025-01-01 00:02:00;24.4;30.3;18.1;25.2;10.3;15.3",
        "2025-01-01 00:03:00;24.5;30.4;18.1;25.2;10.4;15.4",
    ]
    path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")
    processed, metadata = prepare_aau_dataset(tmp_path, tmp_path / "processed")
    assert len(processed) == 3
    assert metadata["independent_runs"] == 1
    assert abs(processed.iloc[0]["target_delta_inlet_temperature"] - 0.2) < 1e-9
    assert pd.isna(processed.iloc[0]["previous_delta_Inlet Temp. Avg."])
    assert abs(processed.iloc[1]["previous_delta_Inlet Temp. Avg."] - 0.2) < 1e-9
    assert processed.iloc[1]["previous_interval_seconds"] == 60.0
    assert abs(processed.iloc[1]["previous_slope_Inlet Temp. Avg."] - (0.2 / 60.0)) < 1e-12
    assert pd.isna(processed.iloc[1]["previous_two_step_interval_seconds"])
    assert processed.iloc[2]["previous_two_step_interval_seconds"] == 120.0
    assert abs(processed.iloc[2]["previous_two_step_delta_Inlet Temp. Avg."] - 0.4) < 1e-9
    assert abs(processed.iloc[2]["previous_two_step_slope_Inlet Temp. Avg."] - (0.4 / 120.0)) < 1e-12


def test_bmc_sensor_scale_normalization_is_recorded_and_converts_units():
    raw = pd.DataFrame({
        "Cpu1_Temp": [54000.0, 54100.0],
        "Cpu2_Temp": [52000.0, 52100.0],
        "Chipset_Temp": [49000.0, 49100.0],
        "Chipset2_Temp": [50000.0, 50100.0],
        "Inlet_Temp": [39000.0, 39100.0],
        "Outlet_Temp": [41000.0, 41100.0],
        "PSU1_Inlet": [38000.0, 38100.0],
        "PSU2_Inlet": [38000.0, 38100.0],
        "PSU1_Total_Power": [151000000.0, 152000000.0],
        "PSU2_Total_Power": [149000000.0, 150000000.0],
        "PSU1_VIN": [230000.0, 231000.0],
        "PSU2_VIN": [230000.0, 231000.0],
        "PSU1_CIN": [600.0, 610.0],
        "PSU2_CIN": [590.0, 600.0],
    })
    normalized, divisors = _normalise_bmc_sensor_scales(raw)
    assert normalized["Cpu1_Temp"].iloc[0] == 54.0
    assert normalized["Inlet_Temp"].iloc[0] == 39.0
    assert normalized["PSU1_Total_Power"].iloc[0] == 151.0
    assert normalized["PSU1_VIN"].iloc[0] == 230.0
    assert normalized["PSU1_CIN"].iloc[0] == 0.6
    assert divisors["temperature_divisor"] == 1000.0
    assert divisors["PSU1_Total_Power_divisor"] == 1000000.0
    assert divisors["original_scale_metadata_in_csv"] is False
    assert divisors["divisors_are_inferred"] is True
    assert divisors["source_scale_transform_before_export"] == BMC_SCALE_TRANSFORM



def test_sixty_second_targets_use_datetime_timedelta_not_raw_integer_units():
    times = pd.date_range("2025-01-01T00:00:00Z", periods=10, freq="10s")
    frame = pd.DataFrame({
        "timestamp": times,
        "Cpu1_Temp": [40.0 + i for i in range(10)],
        "Cpu2_Temp": [41.0 + i for i in range(10)],
    })
    result = add_future_horizon_targets(
        frame, ["Cpu1_Temp", "Cpu2_Temp"],
        horizon_seconds=60.0, tolerance_seconds=30.0,
    )
    assert result["target_60s_actual_interval_seconds"].notna().sum() == 4
    assert result.loc[0, "target_60s_actual_interval_seconds"] == 60.0
    assert result.loc[0, "target_delta_60s_Cpu1_Temp"] == 6.0
    assert result.loc[0, "target_delta_60s_Cpu2_Temp"] == 6.0



def test_aau_numeric_time_is_interpreted_as_elapsed_seconds(tmp_path: Path):
    from real_world_thermal.pipeline import prepare_aau_dataset

    path = tmp_path / "PlateTest_50percent.csv"
    header = "time;Inlet Temp Avg;Outlet Avg Temp;Cooling Supply Average;Cooling Return Average;P_IT;P_DC"
    rows = [
        "0;24.0;30.0;18.0;25.0;10.0;15.0",
        "2;24.2;30.2;18.0;25.1;10.2;15.2",
        "4;24.4;30.3;18.1;25.2;10.3;15.3",
        "6;24.5;30.4;18.1;25.2;10.4;15.4",
    ]
    path.write_text("\n".join([header] + rows) + "\n", encoding="utf-8")
    processed, metadata = prepare_aau_dataset(tmp_path, tmp_path / "processed")
    assert len(processed) == 3
    assert metadata["independent_runs"] == 1
    assert metadata["median_sample_interval_seconds"] == 2.0
    assert abs(processed.iloc[0]["target_delta_inlet_temperature"] - 0.2) < 1e-9
    assert pd.isna(processed.iloc[0]["previous_delta_Inlet Temp. Avg."])
    assert processed.iloc[1]["previous_interval_seconds"] == 2.0
    assert abs(processed.iloc[1]["previous_delta_Inlet Temp. Avg."] - 0.2) < 1e-9
    assert abs(processed.iloc[1]["previous_slope_Inlet Temp. Avg."] - 0.1) < 1e-12
    assert processed.iloc[2]["previous_two_step_interval_seconds"] == 4.0
    assert abs(processed.iloc[2]["previous_two_step_delta_Inlet Temp. Avg."] - 0.4) < 1e-9
    assert abs(processed.iloc[2]["previous_two_step_slope_Inlet Temp. Avg."] - 0.1) < 1e-12



def test_workload_and_fan_family_normalization_preserves_broad_groups():
    assert canonical_workload_family("For-And-Join & 16 VMs") == "for_and_join"
    assert canonical_workload_family("SPECInt2006") == "specint2006"
    assert canonical_workload_family("llama-bench Qwen3-8B") == "llamabench"
    assert canonical_fan_family("PWM 30/255") == "pwm"
    assert canonical_fan_family("PID 35") == "pid"
    assert canonical_fan_family("PPID 35") == "pid"
    assert canonical_fan_family("TEAP") == "teap"



def test_checked_in_bmc_tree_manifest_contains_all_pinned_csv_files():
    import json

    manifest = json.loads(BMC_FILE_MANIFEST_PATH.read_text(encoding="utf-8"))
    names = {entry["name"] for entry in manifest["files"]}
    assert manifest["source_commit"] == BMC_COMMIT
    assert manifest["file_count"] == 124
    assert len(names) == 124
    assert "202410282006.csv" in names
    assert "202410282212.csv" in names
    assert "202410241952.csv" not in names
    assert "202411010058.csv" not in names


def test_bmc_downloader_uses_tree_manifest_and_verifies_git_blob_sha(tmp_path: Path, monkeypatch):
    import hashlib
    import json
    from types import SimpleNamespace
    import real_world_thermal.pipeline as pipeline

    payload = b"example-export"
    blob_sha = hashlib.sha1(
        f"blob {len(payload)}\0".encode("ascii") + payload
    ).hexdigest()
    readme = """## Dataset Inventory
| File Name | Fan Mode | Method(Linux Governor) | Workload Description |
|---|---|---|---|
| 202301010000.csv | PWM 30/255 | performance | Idle |
"""
    manifest_path = tmp_path / "bmc_file_manifest.json"
    manifest_path.write_text(json.dumps({
        "source_repository": f"https://github.com/{pipeline.BMC_REPO}",
        "source_commit": pipeline.BMC_COMMIT,
        "manifest_source": "unit-test pinned tree listing",
        "readme_inventory_count": 1,
        "readme_entries_not_in_tree": [],
        "tree_entries_missing_readme_metadata": [],
        "file_count": 1,
        "files": [{
            "name": "202301010000.csv",
            "git_blob_sha": blob_sha,
            "size_bytes": len(payload),
        }],
    }), encoding="utf-8")

    def fake_get(url: str, **kwargs):
        if url == pipeline.BMC_README:
            return SimpleNamespace(text=readme)
        if url.endswith("/202301010000.csv"):
            return SimpleNamespace(content=payload)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(pipeline, "RAW", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "BMC_FILE_MANIFEST_PATH", manifest_path)
    monkeypatch.setattr(pipeline, "_get", fake_get)

    target, provenance = pipeline.download_bmc_dataset()
    metadata = json.loads((target / "upstream_inventory.json").read_text(encoding="utf-8"))

    assert (target / "202301010000.csv").read_bytes() == payload
    assert metadata["files"] == ["202301010000.csv"]
    assert metadata["readme_inventory"]["202301010000.csv"]["fan_mode"] == "PWM 30/255"
    assert metadata["file_sha_and_size_verified"] is True
    assert provenance["files_available_at_pinned_commit"] == 1
    assert provenance["github_contents_api_used"] is False


def test_ablation_prediction_keeps_test_metadata_aligned_after_target_filtering():
    train = pd.DataFrame({
        "run_id": ["train-a", "train-b", "train-c"],
        "feature": [0.0, 1.0, 2.0],
        "target": [0.0, 1.0, 2.0],
    })
    test = pd.DataFrame({
        "run_id": ["heldout-a", "target-missing", "heldout-b"],
        "feature": [0.5, 1.5, 2.5],
        "target": [0.5, float("nan"), 2.5],
    })

    y_true, prediction, scored_train, scored_test = _fit_predict(
        train, test, ["target"], ["feature"], [],
    )

    assert len(y_true) == len(prediction) == 2
    assert scored_train["run_id"].tolist() == ["train-a", "train-b", "train-c"]
    assert scored_test["run_id"].tolist() == ["heldout-a", "heldout-b"]


def _make_test_aau_tar() -> bytes:
    import io
    import tarfile

    csv_data = (
        "Time;Inlet Temp Avg;Outlet Avg Temp;Cooling Supply Average;"
        "Cooling Return Average;P_IT;P_DC\n"
        "0;24.0;30.0;18.0;25.0;10.0;15.0\n"
        "60;24.2;30.2;18.0;25.1;10.2;15.2\n"
        "120;24.4;30.3;18.1;25.2;10.3;15.3\n"
        "180;24.5;30.4;18.1;25.2;10.4;15.4\n"
    ).encode("utf-8")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as archive:
        member = tarfile.TarInfo("BaselineTest_25percent.csv")
        member.size = len(csv_data)
        archive.addfile(member, io.BytesIO(csv_data))
    return buffer.getvalue()


def test_aau_download_uses_pinned_checksum_fallback_when_zenodo_api_is_unavailable(
    tmp_path: Path, monkeypatch,
):
    import hashlib
    from types import SimpleNamespace
    import real_world_thermal.pipeline as pipeline

    payload = _make_test_aau_tar()
    expected_md5 = hashlib.md5(payload).hexdigest()
    download_url = "https://example.test/AAU.tar.xz"

    monkeypatch.setattr(pipeline, "RAW", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "AAU_ARCHIVE_MD5", expected_md5)
    monkeypatch.setattr(pipeline, "AAU_ARCHIVE_URLS", (download_url,))

    target = tmp_path / "raw" / "aau_field"
    target.mkdir(parents=True)
    # A corrupt cache must not be trusted just because the file exists.
    (target / "AAU.tar.xz").write_bytes(b"corrupt-cache")

    calls = []

    def fake_get(url: str, **kwargs):
        calls.append(url)
        if url == pipeline.AAU_RECORD_URL:
            raise RuntimeError("504 Gateway Timeout")
        if url == download_url:
            return SimpleNamespace(content=payload)
        raise AssertionError(f"Unexpected URL requested: {url}")

    monkeypatch.setattr(pipeline, "_get", fake_get)
    extracted, provenance = pipeline.download_aau_dataset()

    assert (extracted / "BaselineTest_25percent.csv").is_file()
    assert provenance["checksum_verified"] is True
    assert provenance["checksum_algorithm"] == "md5"
    assert provenance["expected_checksum"] == expected_md5
    assert provenance["metadata_source"] == "pinned Zenodo v2 landing-page metadata fallback"
    assert provenance["metadata_error"].startswith("RuntimeError: 504")
    assert provenance["version"] == "v2"
    assert provenance["cache_reused"] is False
    assert calls == [pipeline.AAU_RECORD_URL, download_url]

    # A verified cache is reused without another archive transfer.
    calls.clear()

    def metadata_only_get(url: str, **kwargs):
        calls.append(url)
        if url == pipeline.AAU_RECORD_URL:
            raise RuntimeError("504 Gateway Timeout")
        raise AssertionError("A verified cached archive should not be downloaded")

    monkeypatch.setattr(pipeline, "_get", metadata_only_get)
    _, cached_provenance = pipeline.download_aau_dataset()
    assert cached_provenance["checksum_verified"] is True
    assert cached_provenance["cache_reused"] is True
    assert calls == [pipeline.AAU_RECORD_URL]


def test_aau_download_rejects_archive_with_wrong_checksum(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import real_world_thermal.pipeline as pipeline

    payload = _make_test_aau_tar()
    monkeypatch.setattr(pipeline, "RAW", tmp_path / "raw")
    monkeypatch.setattr(pipeline, "AAU_ARCHIVE_MD5", "0" * 32)
    monkeypatch.setattr(pipeline, "AAU_ARCHIVE_URLS", ("https://example.test/AAU.tar.xz",))

    def fake_get(url: str, **kwargs):
        if url == pipeline.AAU_RECORD_URL:
            raise RuntimeError("504 Gateway Timeout")
        return SimpleNamespace(content=payload)

    monkeypatch.setattr(pipeline, "_get", fake_get)
    import pytest
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        pipeline.download_aau_dataset()
    assert not (tmp_path / "raw" / "aau_field" / "AAU.tar.xz").exists()


def test_multi_horizon_targets_never_cross_independent_run_boundaries():
    import numpy as np
    from real_world_thermal.horizon_analysis import add_runwise_horizon_targets
    from real_world_thermal.pipeline import BMC_ZONES

    timestamps_a = pd.to_datetime([
        "2025-01-01T00:00:00Z",
        "2025-01-01T00:00:30Z",
        "2025-01-01T00:01:00Z",
        "2025-01-01T00:01:30Z",
    ])
    timestamps_b = pd.to_datetime([
        "2025-01-01T00:02:00Z",
        "2025-01-01T00:02:30Z",
        "2025-01-01T00:03:00Z",
    ])
    frame = pd.DataFrame({
        "run_id": ["run-a"] * 4 + ["run-b"] * 3,
        "timestamp": list(timestamps_a) + list(timestamps_b),
        **{
            zone: [40.0, 41.0, 42.0, 43.0, 30.0, 31.0, 33.0]
            for zone in BMC_ZONES
        },
    })

    result = add_runwise_horizon_targets(
        frame, horizons_seconds=[60], tolerance_seconds=0,
    )
    run_a_last = result[(result["run_id"] == "run-a")].iloc[-1]
    run_b_first = result[(result["run_id"] == "run-b")].iloc[0]

    # The last observation in run-a must not use a future value from run-b.
    assert np.isnan(run_a_last["target_delta_60s_Cpu1_Temp"])
    # The first observation in run-b can use only run-b's own future row.
    assert run_b_first["target_delta_60s_Cpu1_Temp"] == 3.0


def test_zero_change_persistence_is_a_valid_multioutput_model_candidate():
    import numpy as np

    model = ZeroChangePersistence().fit(
        np.asarray([[1.0, 2.0], [3.0, 4.0]]),
        np.asarray([[0.1, -0.2], [0.3, 0.4]]),
    )
    prediction = model.predict(np.asarray([[10.0, 20.0], [30.0, 40.0]]))

    assert prediction.shape == (2, 2)
    assert np.array_equal(prediction, np.zeros((2, 2)))
    assert "zero_change_persistence" in build_candidates()


def test_enclosure_importer_creates_causal_features_and_runlocal_targets(tmp_path: Path):
    import numpy as np
    from real_world_thermal.enclosure_telemetry import prepare_enclosure_telemetry

    rows = []
    run_profiles = {
        "run-a": (["40", "41", "42", "43"], "2025-01-01"),
        "run-b": (["30", "31", "33", "36"], "2025-01-02"),
    }
    for run_id, (temperatures, date) in run_profiles.items():
        for index, temperature in enumerate(temperatures):
            row = {
                "timestamp_utc": f"{date}T00:{index // 2:02d}:{(index % 2) * 30:02d}Z",
                "run_id": run_id,
                "ambient_temperature_c": 24.0,
                "zone_1_temperature_c": float(temperature),
                "zone_2_temperature_c": float(temperature) + 1.0,
                "zone_3_temperature_c": float(temperature) + 2.0,
                "zone_1_heat_input_w": 100.0,
                "zone_2_heat_input_w": 110.0,
                "zone_3_heat_input_w": 120.0,
                "fan_1_command_pct": 40.0,
                "fan_2_command_pct": 45.0,
                "fan_3_command_pct": 50.0,
                "fan_1_rpm": 1200.0 + index,
                "fan_2_rpm": 1300.0 + index,
                "fan_3_rpm": 1400.0 + index,
            }
            rows.append(row)
    source = tmp_path / "enclosure.csv"
    pd.DataFrame(rows).to_csv(source, index=False)

    prepared, audit = prepare_enclosure_telemetry(
        source, output_dir=tmp_path / "prepared",
    )

    assert audit["independent_runs"] == 2
    assert audit["prepared_transitions"] == 6
    assert audit["hardware_validation"] is False
    assert (tmp_path / "prepared" / "enclosure_temperature_transitions.csv").is_file()
    assert (tmp_path / "prepared" / "enclosure_preparation_audit.json").is_file()

    run_a = prepared[prepared["run_id"] == "run-a"].reset_index(drop=True)
    run_b = prepared[prepared["run_id"] == "run-b"].reset_index(drop=True)
    assert run_a.loc[0, "target_delta_zone_1_temperature_c"] == 1.0
    assert run_a.loc[0, "target_interval_seconds"] == 30.0
    assert pd.isna(run_a.loc[0, "previous_delta_zone_1_temperature_c"])
    assert run_a.loc[1, "previous_delta_zone_1_temperature_c"] == 1.0
    assert abs(run_a.loc[1, "previous_slope_zone_1_temperature_c"] - (1.0 / 30.0)) < 1e-12
    assert run_a.loc[2, "previous_two_step_interval_seconds"] == 60.0
    assert run_a.loc[2, "previous_two_step_delta_zone_1_temperature_c"] == 2.0
    # Last transition in run-a must not reach forward into run-b.
    assert np.isnan(run_a.loc[2, "target_delta_60s_zone_1_temperature_c"])
    # First observation in run-b uses only a future value from run-b.
    assert run_b.loc[0, "target_delta_60s_zone_1_temperature_c"] == 3.0


def test_enclosure_training_features_exclude_future_targets_and_ids():
    from real_world_thermal.enclosure_pipeline import _feature_columns
    from real_world_thermal.enclosure_telemetry import (
        SENSOR_FEATURE_COLUMNS,
    )

    features = _feature_columns()
    assert set(SENSOR_FEATURE_COLUMNS).issubset(features)
    assert "previous_interval_seconds" in features
    assert "previous_two_step_interval_seconds" in features
    assert any(column.startswith("previous_slope_") for column in features)
    assert not any(column.startswith("target_") for column in features)
    assert "run_id" not in features
    assert "timestamp_utc" not in features


def test_enclosure_multi_seed_aggregation_reports_variability_and_persistence_wins():
    from real_world_thermal.enclosure_pipeline import _aggregate_seed_records

    records = []
    for seed, mae, persistence_mae in [
        (42, 0.10, 0.12),
        (7, 0.13, 0.12),
        (21, 0.11, 0.12),
    ]:
        records.append({
            "seed": seed,
            "selected_model": "ridge",
            "heldout_test": {
                "mae": mae,
                "rmse": mae * 1.4,
                "r2_uniform_average": 0.4,
            },
            "persistence_baseline": {
                "mae": persistence_mae,
                "rmse": persistence_mae * 1.4,
                "r2_uniform_average": 0.2,
            },
            "heldout_mae_improvement_vs_persistence_percent": (
                100.0 * (persistence_mae - mae) / persistence_mae
            ),
            "train_runs": ["run-a", "run-b", "run-c", "run-d"],
            "test_runs": ["run-e"],
            "run_overlap": [],
        })

    aggregate = _aggregate_seed_records(records)

    assert aggregate["evaluations"] == 3
    assert aggregate["all_splits_run_disjoint"] is True
    assert aggregate["evaluations_beating_persistence"] == 2
    assert aggregate["model_selection_counts"] == {"ridge": 3}
    assert abs(aggregate["selected_model"]["mae_mean"] - (0.10 + 0.13 + 0.11) / 3) < 1e-12
    assert aggregate["selected_model"]["mae_std"] > 0
    assert aggregate["persistence"]["mae_mean"] == 0.12


def test_enclosure_pipeline_orchestrates_five_seeds_for_both_horizons(tmp_path: Path, monkeypatch):
    import real_world_thermal.enclosure_pipeline as enclosure_pipeline
    from real_world_thermal.enclosure_telemetry import ZONES

    run_ids = ["run-a", "run-b", "run-c", "run-d", "run-e"]
    frame_data = {"run_id": run_ids}
    for zone in ZONES:
        frame_data[f"target_delta_{zone}"] = [0.1, 0.2, 0.1, -0.1, 0.0]
        frame_data[f"target_delta_60s_{zone}"] = [0.4, 0.3, 0.2, -0.1, 0.0]
    fake_frame = pd.DataFrame(frame_data)
    calls = []

    def fake_prepare(source_csv, *, output_dir):
        return fake_frame.copy(), {"source_sha256": "test-sha256", "independent_runs": 5}

    def fake_benchmark(frame, **kwargs):
        calls.append((kwargs["dataset_name"], kwargs["seed"]))
        kwargs["output_dir"].mkdir(parents=True, exist_ok=True)
        return {
            "selected_model": "ridge_alpha_1.0",
            "evidence_type": "test enclosure telemetry",
            "independent_runs": 5,
            "train_runs": run_ids[:4],
            "test_runs": run_ids[4:],
            "run_overlap": [],
            "heldout_test": {
                "mae": 0.10 + kwargs["seed"] / 100000.0,
                "rmse": 0.14,
                "r2_uniform_average": 0.4,
            },
            "persistence_baseline": {
                "mae": 0.12,
                "rmse": 0.16,
                "r2_uniform_average": 0.2,
            },
            "heldout_mae_improvement_vs_persistence_percent": 10.0,
            "cv": [{
                "model": "ridge_alpha_1.0",
                "cv_mae_mean": 0.11,
                "cv_mae_std": 0.01,
            }],
        }

    monkeypatch.setattr(
        enclosure_pipeline, "prepare_enclosure_telemetry", fake_prepare,
    )
    monkeypatch.setattr(
        enclosure_pipeline, "run_grouped_benchmark", fake_benchmark,
    )
    output_dir = tmp_path / "enclosure-results"

    result = enclosure_pipeline.run_enclosure_pipeline(
        tmp_path / "source.csv",
        output_dir=output_dir,
        seeds=[42, 7, 21, 84, 123],
    )

    assert len(calls) == 10
    assert {seed for name, seed in calls} == {42, 7, 21, 84, 123}
    assert sum("~60-second" in name for name, _ in calls) == 5
    assert result["one_step"]["aggregate"]["evaluations"] == 5
    assert result["horizon_60s"]["aggregate"]["evaluations"] == 5
    assert result["one_step"]["aggregate"]["all_splits_run_disjoint"] is True
    assert result["control_ready"] is False
    for seed in [42, 7, 21, 84, 123]:
        assert (output_dir / "one_step" / f"seed_{seed}" / "metrics.json").is_file()
        assert (output_dir / "horizon_60s" / f"seed_{seed}" / "report.md").is_file()
    assert (output_dir / "one_step" / "summary.json").is_file()
    assert (output_dir / "horizon_60s" / "report.md").is_file()
    assert (output_dir / "summary.json").is_file()


def test_regularized_tree_candidates_are_available_for_grouped_selection():
    candidates = build_candidates(seed=7)
    assert "extra_trees_leaf8" in candidates
    assert "random_forest_leaf8" in candidates
    assert "hist_gradient_boosting_regularized" in candidates
    assert "zero_change_persistence" in candidates


def test_generalization_diagnosis_distinguishes_baseline_weak_fit_and_overfitting():
    baseline = diagnose_generalization(
        selected_model="zero_change_persistence",
        train_mae=0.0965,
        cv_mae=0.0965,
        test_mae=0.0989,
        test_r2=-0.01,
        improvement_vs_persistence_percent=0.0,
    )
    assert baseline["classification"] == "baseline_dominated_weak_predictive_fit"

    temporal = diagnose_generalization(
        selected_model="hist_gradient_boosting",
        train_mae=0.1676,
        cv_mae=0.2260,
        test_mae=0.2509,
        test_r2=0.57,
        improvement_vs_persistence_percent=24.5,
    )
    assert temporal["classification"] == "moderate_in_sample_fit_gap"
    assert temporal["cv_to_test_mae_gap_percent"] < 20

    aau = diagnose_generalization(
        selected_model="extra_trees_leaf2",
        train_mae=0.2508,
        cv_mae=1.7471,
        test_mae=1.9574,
        test_r2=0.426,
        improvement_vs_persistence_percent=17.96,
    )
    assert aau["classification"] == "strong_in_sample_overfit"
