import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_seed_sweep import run_seed_sweep  # noqa: E402


def test_multi_seed_sweep_aggregates_reproducible_metrics(tmp_path):
    result = run_seed_sweep(
        seeds=[11, 22], runs=12, steps=25, output_dir=tmp_path
    )
    summary_path = tmp_path / "seed_sweep_summary.json"
    assert summary_path.exists()
    saved = json.loads(summary_path.read_text(encoding="utf-8"))

    assert saved["experiment"]["seeds"] == [11, 22]
    assert len(saved["seed_results"]) == 2
    for model in saved["models"].values():
        assert len(model["per_seed_mae"]) == 2
        assert model["mae_std_population"] >= 0
    assert result["experiment"]["simulator_only"] is True
