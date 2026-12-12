import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from run_windowed_residual_study import study
def test_smoke(tmp_path):
 r=study([2026,2027],4,30,35,15,out=tmp_path)
 assert len(r["summary"])==12
 assert (tmp_path/"windowed_residual_metrics.json").is_file()
