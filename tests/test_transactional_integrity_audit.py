import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_transactional_integrity_audit import run_integrity_audit


def test_integrity_audit_outputs_and_invariants(tmp_path):
    result = run_integrity_audit(seeds=[2026], output_dir=tmp_path)
    assert result["all_invariants_pass"]
    assert len(result["cases"]) == 4
    assert (tmp_path / "transactional_integrity_metrics.json").is_file()
    assert (tmp_path / "transactional_integrity_report.md").is_file()


def test_invalid_seed_list_rejected(tmp_path):
    with pytest.raises(ValueError):
        run_integrity_audit(seeds=[], output_dir=tmp_path)
    with pytest.raises(ValueError):
        run_integrity_audit(seeds=[1, 1], output_dir=tmp_path)
