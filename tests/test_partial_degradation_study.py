import sys
from pathlib import Path
import pytest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from run_partial_degradation_study import run_partial_degradation_study


def test_partial_degradation_smoke(tmp_path):
    result=run_partial_degradation_study(
      seeds=[2026,2027],training_runs=4,training_steps=30,
      test_steps=35,onset=15,persistence=2,output_dir=tmp_path)
    assert len(result["summary"])==3
    assert all(x["runs"]==2 for x in result["summary"])
    assert (tmp_path/"partial_degradation_metrics.json").is_file()
    assert (tmp_path/"partial_degradation_report.md").is_file()


def test_invalid_seeds_rejected(tmp_path):
    with pytest.raises(ValueError):
      run_partial_degradation_study(seeds=[1],output_dir=tmp_path)
