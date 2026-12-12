import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from run_gradual_drift_study import run_gradual_drift_study

def test_gradual_drift_outputs(tmp_path):
    r=run_gradual_drift_study(seeds=[2026],output_dir=tmp_path)
    assert len(r["summary"])==9
    assert (tmp_path/"gradual_drift_metrics.json").is_file()
    assert (tmp_path/"gradual_drift_report.md").is_file()

def test_invalid_seeds(tmp_path):
    with pytest.raises(ValueError): run_gradual_drift_study(seeds=[],output_dir=tmp_path)
    with pytest.raises(ValueError): run_gradual_drift_study(seeds=[1,1],output_dir=tmp_path)
