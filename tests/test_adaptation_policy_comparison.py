import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from run_adaptation_policy_comparison import FORGETTING_FACTORS, run_study


def test_policy_comparison_produces_pre_and_post_shift_metrics(tmp_path):
    result = run_study(runs=12, training_steps=60, test_steps=80,
                       seeds=(2026,), output_dir=str(tmp_path))
    assert set(result["aggregate_phase_metrics"]) == {"pre_shift", "post_shift"}
    names = result["aggregate_phase_metrics"]["post_shift"]
    assert "ridge_frozen" in names and "rls_frozen" in names
    assert all(f"rls_online_lambda_{v}" in names for v in FORGETTING_FACTORS)
    assert (tmp_path / "adaptation_policy_metrics.json").is_file()
    assert (tmp_path / "adaptation_policy_report.md").is_file()
    assert all(np.isfinite(v["mean_mae_degC_per_step"]) for v in names.values())


def test_rejects_invalid_run_count(tmp_path):
    with pytest.raises(ValueError):
        run_study(runs=5, training_steps=60, test_steps=80,
                  seeds=(2026,), output_dir=str(tmp_path))
