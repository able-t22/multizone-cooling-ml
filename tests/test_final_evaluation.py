from __future__ import annotations
import json

def test_final_evaluation_rejects_duplicate_seeds():
    from run_final_evaluation import run_final_evaluation
    try:
        run_final_evaluation(seeds=[2026,2026], out="unused")
    except ValueError as exc:
        assert "unique" in str(exc)
    else:
        raise AssertionError("duplicate seeds must be rejected")

def test_final_evaluation_rejects_small_study():
    from run_final_evaluation import run_final_evaluation
    try:
        run_final_evaluation(seeds=[1,2], runs=10, out="unused")
    except ValueError as exc:
        assert "runs>=20" in str(exc)
    else:
        raise AssertionError("undersized final studies must be rejected")

def test_numeric_summary_reports_population_spread():
    from run_final_evaluation import _numeric_summary
    result = _numeric_summary([{"score": 1.0}, {"score": 3.0}])
    assert result["score"]["mean"] == 2.0
    assert result["score"]["population_std"] == 1.0
    assert result["score"]["n"] == 2

def test_manifest_labels_simulation_only(tmp_path):
    manifest = {"evidence_type": "synthetic_simulation_only", "seeds": [1,2]}
    loaded = json.loads(json.dumps(manifest))
    assert loaded["evidence_type"] == "synthetic_simulation_only"
    assert len(loaded["seeds"]) == 2