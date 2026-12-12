import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from run_workload_forecast import build_frame
import pytest
def test_lagged_workload_frame():
 f=build_frame(12,60,2026)
 assert all(f"workload_zone_{i}_lag{l}" in f for i in range(1,4) for l in (1,2,4,8))
 assert all(f"workload_zone_{i}_target" in f for i in range(1,4))
def test_reject_small_run_count():
 with pytest.raises(ValueError):build_frame(5,60,2026)
