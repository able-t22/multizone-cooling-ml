import ast
from pathlib import Path


def test_streamlit_dashboard_source_is_valid_python():
    dashboard = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    ast.parse(dashboard.read_text(encoding="utf-8"), filename=str(dashboard))


def test_dashboard_supports_stage1_residual_diagnostics():
    dashboard = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    source = dashboard.read_text(encoding="utf-8")
    assert "stage1_runwise_residual_diagnostics" in source
    assert "p95_absolute_error_degC_per_step" in source
    assert "p99_absolute_error_degC_per_step" in source
