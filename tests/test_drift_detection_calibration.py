import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from run_drift_detection_calibration import run_calibration_study

def test_calibration_study_outputs_and_grid(tmp_path):
    result=run_calibration_study(seeds=[2026],output_dir=tmp_path)
    assert len(result["configurations"])==9
    assert (tmp_path/"drift_calibration_metrics.json").is_file()
    assert (tmp_path/"drift_calibration_report.md").is_file()

def test_calibration_rejects_invalid_seeds(tmp_path):
    with pytest.raises(ValueError): run_calibration_study(seeds=[],output_dir=tmp_path)
    with pytest.raises(ValueError): run_calibration_study(seeds=[1,1],output_dir=tmp_path)
