from __future__ import annotations

from pathlib import Path
import pandas as pd

from real_world_thermal.pipeline import (
    parse_bmc_inventory, prepare_bmc_run, _workload_vm_count, _fan_mode_value,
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
    assert (run['target_interval_seconds'] > 0).all()
