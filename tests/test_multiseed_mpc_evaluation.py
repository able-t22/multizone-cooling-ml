import sys
from pathlib import Path
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_multiseed_mpc_evaluation import _bootstrap_interval, run_multiseed_mpc_evaluation


def test_bootstrap_interval_is_deterministic_and_ordered():
    import numpy as np
    a = _bootstrap_interval([1, 2, 3], rng=np.random.default_rng(7), draws=200)
    b = _bootstrap_interval([1, 2, 3], rng=np.random.default_rng(7), draws=200)
    assert a == b
    assert a[0] <= a[1]


def test_multiseed_smoke_writes_all_scenarios(tmp_path):
    result = run_multiseed_mpc_evaluation(
        seeds=[2026, 2027], training_runs=12, training_steps=30,
        simulation_steps=10, bootstrap_draws=100, output_dir=tmp_path,
    )
    assert len(result["scenario_summary"]) == 4
    assert set(result["scenario_summary"]) == {
        "normal", "fan_1_failed", "fan_2_failed", "fan_3_failed"
    }
    assert (tmp_path / "multiseed_mpc_metrics.json").is_file()
    assert (tmp_path / "multiseed_mpc_report.md").is_file()


def test_requires_two_unique_seeds(tmp_path):
    with pytest.raises(ValueError):
        run_multiseed_mpc_evaluation(seeds=[1], output_dir=tmp_path)
    with pytest.raises(ValueError):
        run_multiseed_mpc_evaluation(seeds=[1, 1], output_dir=tmp_path)
