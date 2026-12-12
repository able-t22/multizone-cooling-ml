import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from run_final_evaluation import _flatten_numeric, _git_revision  # noqa: E402


def test_git_revision_returns_checked_out_commit(monkeypatch):
    class Completed:
        stdout = "abc123def456\n"

    def fake_run(command, **kwargs):
        assert command == ["git", "rev-parse", "HEAD"]
        assert kwargs["check"] is True
        return Completed()

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert _git_revision() == "abc123def456"


def test_git_revision_uses_explicit_fallback_when_git_is_unavailable(monkeypatch):
    def fake_run(*args, **kwargs):
        raise subprocess.CalledProcessError(1, ["git", "rev-parse", "HEAD"])

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert _git_revision() == "unavailable"


def test_numeric_summary_flattener_excludes_experiment_metadata():
    flattened = _flatten_numeric({
        "experiment": {"seed": 2026, "runs_requested": 50},
        "models": {"ridge": {"mae": 0.12}},
    })
    assert flattened == {"models.ridge.mae": 0.12}
