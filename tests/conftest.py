"""Shared test setup."""
import os

# Routes in tests use the plain map, not what this PC has learned from walking (state/).
os.environ.setdefault("MOGUS_NO_LEARNED_FLOOR", "1")


import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _private_ai_switches(tmp_path, monkeypatch):
    """Tests never touch the real AI switch files in state/ (they once cleared an Impostor's
    automatic switch-off, so that account stayed off for good)."""
    from core import ai_switch
    monkeypatch.setattr(ai_switch, "STATE", tmp_path / "ai_enabled.json")
    monkeypatch.setattr(ai_switch, "AUTO", tmp_path / "ai_auto_off.json")


@pytest.fixture(autouse=True)
def _private_practice_options(tmp_path, monkeypatch):
    """Tests use their own practice options (defaults), never state/practice_options.json."""
    from core import options
    monkeypatch.setattr(options, "PATH", tmp_path / "practice_options.json")
    monkeypatch.delenv("MOGUS_REPORT_BODIES", raising=False)
    options._cache["at"] = 0.0
