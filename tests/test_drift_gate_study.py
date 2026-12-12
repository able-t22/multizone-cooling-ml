import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from run_drift_gate_study import run_drift_gate_study

def test_drift_gate_study_writes_outputs(tmp_path):
    result=run_drift_gate_study(seeds=[2026],output_dir=tmp_path)
    assert set(result["aggregate"])=={"frozen","unconditional","static_guard","drift_aware"}
    assert (tmp_path/"drift_gate_metrics.json").is_file()
    assert result["per_seed"][0]["drift_detection_step"] is not None

def test_drift_gate_rejects_invalid_seeds(tmp_path):
    with pytest.raises(ValueError): run_drift_gate_study(seeds=[],output_dir=tmp_path)
    with pytest.raises(ValueError): run_drift_gate_study(seeds=[1,1],output_dir=tmp_path)
