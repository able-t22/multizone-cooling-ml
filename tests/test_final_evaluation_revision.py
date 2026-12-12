import subprocess

from src.run_final_evaluation import _git_revision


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
