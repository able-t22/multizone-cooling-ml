"""Headless startup smoke test for the Streamlit research dashboard."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_dashboard_starts_without_streamlit_exceptions():
    app_path = Path(__file__).resolve().parents[1] / "dashboard" / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=15).run()

    assert not app.exception, [exception.message for exception in app.exception]
    assert any("Multi-Zone Cooling Research Dashboard" in title.value for title in app.title)
