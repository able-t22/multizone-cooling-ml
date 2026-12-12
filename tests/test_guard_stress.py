import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_guard_stress import _make_data, run_guard_stress


def test_stress_data_has_expected_shift_and_corruption_shape():
    data = _make_data(2026)
    x_train, y_train, x_val, y_val, x_stream, y_stream, corrupted = data
    assert x_train.shape == (500, 8)
    assert y_train.shape == (500, 3)
    assert x_val.shape == (200, 8)
    assert y_val.shape == (200, 3)
    assert x_stream.shape == (400, 8)
    assert y_stream.shape == (400, 3)
    assert corrupted.sum() == 20


def test_guard_stress_writes_reproducible_outputs(tmp_path):
    result = run_guard_stress(seeds=[2026], output_dir=tmp_path)
    assert result["experiment"] == "transactional_rls_guard_drift_and_corruption_stress"
    assert (tmp_path / "guard_stress_metrics.json").is_file()
    assert (tmp_path / "guard_stress_report.md").is_file()
    assert set(result["aggregate"]) == {"frozen", "unconditional", "guarded"}


def test_guard_stress_rejects_empty_or_duplicate_seeds(tmp_path):
    with pytest.raises(ValueError):
        run_guard_stress(seeds=[], output_dir=tmp_path)
    with pytest.raises(ValueError):
        run_guard_stress(seeds=[1, 1], output_dir=tmp_path)
