import ast
from pathlib import Path


def test_streamlit_dashboard_source_is_valid_python():
    dashboard = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    ast.parse(dashboard.read_text(encoding="utf-8"), filename=str(dashboard))
